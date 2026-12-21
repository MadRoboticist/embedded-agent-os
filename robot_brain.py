#!/usr/bin/env python3
"""
Robot brain for Jetson TX1 / embedded Linux.
Observe -> plan -> act loop with local TinyLLM, motion planner, and hardware.
Falls back gracefully when torch or sensors are missing.
Python 3.5+. Run: python3 robot_brain.py
"""
from __future__ import print_function
import os, sys, time, math, json, threading, subprocess
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

def sh(cmd):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate()
        return p.returncode, (o + e).decode("utf-8", "ignore").strip()
    except Exception as ex:
        return 1, str(ex)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k: return k
    p = os.path.expanduser("~/.xai_key")
    return open(p).read().strip() if os.path.exists(p) else ""

def ask_grok(prompt):
    key = get_key()
    if not key:
        return None
    data = json.dumps({
        "model": os.environ.get("XAI_MODEL", "grok-4"),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 400
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        return json.loads(urlopen(req, timeout=25).read().decode())["choices"][0]["message"]["content"]
    except Exception:
        return None

class TinyLLM:
    def __init__(self):
        self.ready = False
        self.device = "cpu"
        self.model = None
        try:
            import torch
            import torch.nn as nn
            self.torch = torch
            self.nn = nn
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = nn.Sequential(
                nn.Embedding(256, 64),
                nn.Flatten(),
                nn.Linear(64 * 32, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 32)
            ).to(self.device)
            self.model.eval()
            self.ready = True
            print("[brain] local model on", self.device)
        except Exception as e:
            print("[brain] no torch:", e)

    def generate(self, text, max_new=16):
        if not self.ready:
            return "no-local-model"
        try:
            ids = self.torch.tensor([[min(ord(c), 255) for c in (text + " " * 32)[:32]]],
                                    dtype=self.torch.long, device=self.device)
            with self.torch.no_grad():
                out = self.model(ids)
            return "local:" + str(float(out.mean()))[:6]
        except Exception as e:
            return "err:" + str(e)[:40]

class MotionPlanner:
    def __init__(self):
        self.traj = []
        self.idx = 0
        self.safety = 0.4

    def reactive(self, ranges, pose):
        if not ranges:
            return None
        front = ranges[:len(ranges)//3] + ranges[-len(ranges)//3:]
        if min(front or [10]) < self.safety:
            left = sum(ranges[:len(ranges)//2])
            right = sum(ranges[len(ranges)//2:])
            turn = 0.8 if left > right else -0.8
            return {"linear": 0.0, "angular": turn, "mode": "reactive"}
        return None

    def plan(self, start, goal):
        sx, sy = start.get("x", 0), start.get("y", 0)
        gx, gy = goal.get("x", 1), goal.get("y", 1)
        steps = max(4, int(math.hypot(gx-sx, gy-sy) / 0.3))
        self.traj = []
        for i in range(steps + 1):
            t = i / float(steps)
            self.traj.append({"x": sx + t*(gx-sx), "y": sy + t*(gy-sy),
                               "theta": math.atan2(gy-sy, gx-sx)})
        self.idx = 0
        return self.traj

    def next_cmd(self, pose, ranges):
        r = self.reactive(ranges, pose)
        if r:
            return r
        if self.idx >= len(self.traj):
            return {"linear": 0.0, "angular": 0.0, "mode": "idle"}
        t = self.traj[self.idx]
        dx = t["x"] - pose.get("x", 0)
        dy = t["y"] - pose.get("y", 0)
        dist = math.hypot(dx, dy)
        if dist < 0.15:
            self.idx += 1
            return self.next_cmd(pose, ranges)
        err = math.atan2(dy, dx) - pose.get("theta", 0)
        err = (err + math.pi) % (2 * math.pi) - math.pi
        lin = 0.3 if abs(err) < 0.5 else 0.05
        ang = max(-1.0, min(1.0, err * 2.0))
        return {"linear": lin, "angular": ang, "mode": "planned"}

class Hardware:
    def __init__(self):
        self.real = False
        self.drivers = None
        try:
            sys.path.insert(0, "/opt/agent")
            from hardware.drivers import HardwareDrivers
            from hardware.pwm_motor import DifferentialPWM
            self.drivers = HardwareDrivers()
            try:
                self.drivers.motors = DifferentialPWM()
            except Exception:
                pass
            self.real = True
            print("[hw] real drivers:", self.drivers.status())
        except Exception as e:
            print("[hw] mock mode:", e)

    def observe(self):
        obs = {
            "time": time.time(),
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "lidar_ranges": [1.5] * 36,
            "imu": {"accel": [0, 0, 9.8], "gyro": [0, 0, 0]},
            "gps": {"lat": 0, "lon": 0, "fix": False}
        }
        if self.drivers:
            try:
                s = self.drivers.observe()
                obs.update(s)
            except Exception:
                pass
        try:
            t = int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
            obs["temp"] = t
        except Exception:
            obs["temp"] = -1
        return obs

    def execute(self, cmd):
        mode = cmd.get("mode", "")
        print("[act]", mode, "lin=%.2f ang=%.2f" % (cmd.get("linear", 0), cmd.get("angular", 0)))
        if self.drivers and getattr(self.drivers, "motors", None):
            try:
                m = self.drivers.motors
                if mode == "idle" or (cmd.get("linear", 0) == 0 and cmd.get("angular", 0) == 0):
                    m.stop()
                else:
                    base = cmd.get("linear", 0)
                    turn = cmd.get("angular", 0) * 0.3
                    m.set_speeds(base + turn, base - turn)
            except Exception as e:
                print("[act] motor err:", e)
        return True

class RobotBrain:
    def __init__(self):
        self.brain = TinyLLM()
        self.planner = MotionPlanner()
        self.hw = Hardware()
        self.goal = None
        self.running = True
        self.pose = {"x": 0.0, "y": 0.0, "theta": 0.0}
        self.lock = threading.Lock()

    def say(self, msg):
        print(time.strftime("%H:%M:%S"), msg)

    def set_goal(self, text):
        with self.lock:
            self.goal = text
            goal_pose = {"x": 2.0, "y": 1.0}
            self.planner.plan(self.pose, goal_pose)
            self.say("Goal set: " + text)
            local = self.brain.generate("goal: " + text)
            self.say("local: " + local)
            if "no-local" in local or "err" in local:
                g = ask_grok("Robot goal: " + text + ". List 3 short actions.")
                if g:
                    self.say("grok plan: " + g[:150].replace("\n", " | "))

    def loop(self):
        while self.running:
            obs = self.hw.observe()
            with self.lock:
                goal = self.goal
            if goal:
                cmd = self.planner.next_cmd(self.pose, obs.get("lidar_ranges"))
                self.hw.execute(cmd)
                dt = 0.5
                self.pose["x"] += cmd.get("linear", 0) * math.cos(self.pose["theta"]) * dt
                self.pose["y"] += cmd.get("linear", 0) * math.sin(self.pose["theta"]) * dt
                self.pose["theta"] += cmd.get("angular", 0) * dt
                if cmd.get("mode") == "idle":
                    self.say("Reached / idle. pose=(%.2f,%.2f)" % (self.pose["x"], self.pose["y"]))
            else:
                self.say("waiting for goal  temp=%s" % obs.get("temp", "?"))
            time.sleep(1.0)

    def cli(self):
        self.say("Robot brain ready.")
        self.say("Commands: goal <text> | status | quit")
        while self.running:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.running = False
                break
            if not line:
                continue
            if line in ("q", "quit", "exit"):
                self.running = False
                break
            if line == "status":
                self.say("goal=%s pose=(%.2f,%.2f) model=%s" % (
                    self.goal or "none", self.pose["x"], self.pose["y"],
                    "yes" if self.brain.ready else "no"))
                continue
            if line.startswith("goal "):
                self.set_goal(line[5:].strip())
                continue
            self.set_goal(line)

    def run(self):
        threading.Thread(target=self.loop).start()
        self.cli()
        self.say("stopped")

if __name__ == "__main__":
    RobotBrain().run()
