#!/usr/bin/env python3
"""
What he does with a question that comes before he can answer it: says so, tells what is still loading, and keeps the question in the chat.

There are three such times:
  - his language model loads, a minute or more after a start. Nothing of the agent runs yet, so start_agent.sh starts this file as a program
    of its own. It has his page's port and the microphone until agent_server.py takes over, see main() and hand_over().
  - his hearing loads, after that. The page works already, but nobody writes down what is said. See Ears, used by speech.py.
  - the language model loads again, because he has learned something. See agent_server.py.

His voice may not be loaded then either. So he records these sentences once, in his own voice (voice.py, Voice.keep), and plays the recordings.

Without his hearing he can't tell what was said, or to whom. He only notices that somebody talked, so he says it seldom. What he heard
meanwhile is written down once he can. If his name was in it, it goes into the chat. It is never carried out: an order to drive that is
a minute old would surprise everybody. The sound stays in memory and is thrown away then.

Python 3.6 compatible. Test: test_not_yet.py
"""
import base64
import json
import os
import random
import signal
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

WHAT = {"model": "language model", "hearing": "hearing", "software": "software"}
WAYS = ("I can't answer that yet. Try again in a minute, after my %s is loaded.",
        "Not yet, sorry. My %s is still loading. Please ask me again in a minute.",
        "Give me another minute, please. My %s is still loading, and then I can answer.")
NOT_RUNNING = "I can't answer that, because my language model isn't running. Restarting me in Settings should help."
NOTHING = "I have no answer to that. Try asking me in another way."
FAILED = "Something went wrong while I worked on that, so I have no answer. Please ask me again."
AWAY = "I didn't get this when you sent it, because I was off or still starting. Please ask me again."

EVERY_S = 15.0          # he says it at most this often
TIMES = 3               # and at most so many times while the same thing loads: it may be the TV that talks
LOUD_BITS = 5           # tenths of a second that have to be clearly louder than the room. A door is shorter
LONGEST_S = 12.0        # of one sentence
FINISH_S = 5.0          # so long the agent waits at most for the end of what he says just then
MOST = 3                # sentences that are kept
FILE = os.path.join("/dev/shm", "twisty-early-%d.json" % os.getuid())       # in memory. From this program to the agent

EARLY = "X-Not-Yet"

_said = [None]


def lines():
    """All that has to be recorded. The last three because they come without warning: made only then, they would have a pause after the first words."""
    return [w % WHAT[k] for k in ("model", "hearing", "software") for w in WAYS] + [FAILED, NOTHING, NOT_RUNNING]


def answer(what, have=None):
    """One of the sentences, another one each time. have(sentence): only one that this is true for, or None."""
    all_ = [w % WHAT[what] for w in WAYS]
    some = [s for s in all_ if have is None or have(s)]
    if not some:
        return None
    _said[0] = random.choice([s for s in some if s != _said[0]] or some)
    return _said[0]


def result(reply):
    """As from the language model. no_answer: not used for training, and the model doesn't get to see it, or it would soon say the same."""
    return {"reply": reply, "index": None, "source": "not ready", "overlays": [], "no_answer": True}


def keep(text, reply, conversation_id=None, heard=None):
    """The question and this reply go into the chat. Returns what the page wants to know."""
    import conversation_store
    res = result(reply)
    try:
        conv = conversation_store.resolve(conversation_id or None) or conversation_store.resolve(None)
        saved, umsg, bmsg = conversation_store.append_turn(conv["id"], text, res, heard=heard, no_training=True)
        if saved is not None:
            res.update(conversation_id=saved["id"], conversation_version=saved["version"], user_message_id=umsg["id"], assistant_message_id=bmsg["id"],
                       conversation_title=saved.get("title"))
    except Exception as e:
        print("[chat] could not keep a question: %s" % e)
        res["conversation_save_error"] = str(e)
    return res


class Ears(object):
    """Notices that somebody says something, while nothing can write it down. told() is called after a sentence and returns what he says to it, or None."""

    def __init__(self, device, told, speaking=lambda: False):
        import speech
        self._told, self._speaking = told, speaking
        self._sentences, self._last, self._times = [], -99.0, 0
        self._end = False
        self._pause = speech.Pause()
        self._chunk = speech.CHUNK
        self._proc = speech.open_mic(device)
        self._thread = threading.Thread(target=self._run, name="early-ears")
        self._thread.daemon = True
        self._thread.start()

    def _run(self):
        audio, loud, himself = bytearray(), 0, False
        while not self._end:
            try:
                data = self._proc.stdout.read(self._chunk)
            except (OSError, IOError, ValueError):
                return
            if len(data) < self._chunk:
                return
            what = self._pause.feed(data)
            audio += data
            if what == "nothing":
                del audio[:-5 * self._chunk]
                loud, himself = 0, False
                continue
            himself = himself or self._speaking()
            loud += self._pause.loudness() > 3.0
            if what != "end":
                continue
            if loud >= LOUD_BITS and not himself:
                self._sentence(bytes(audio[-int(LONGEST_S * 10) * self._chunk:]))
            audio, loud, himself = bytearray(), 0, False

    def _sentence(self, audio):
        now, said = time.monotonic(), None
        if now - self._last > EVERY_S and self._times < TIMES:
            try:
                said = self._told()
            except Exception as e:
                print("[not yet] %s" % e)
            if said:
                self._last, self._times = now, self._times + 1
        self._sentences.append((audio, said, time.time()))
        del self._sentences[:-MOST]

    def stop(self):
        """Lets go of the microphone. Returns [(sound, what he said to it or None, when)]."""
        self._end = True
        try:
            self._proc.terminate()
            self._proc.wait(2)
        except Exception:
            self._proc.kill()
            self._proc.wait()
        self._thread.join(2)
        for f in (self._proc.stdout, self._proc.stderr):
            if f is not None and not self._thread.is_alive():
                f.close()
        return list(self._sentences)


# ------------------------------------------------------------- from this program to the agent

def leave(sentences):
    try:
        os.remove(FILE)
    except OSError:
        pass
    if not sentences:
        return
    try:
        with os.fdopen(os.open(FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump([[base64.b64encode(a).decode("ascii"), said, at] for a, said, at in sentences], f)
    except (OSError, IOError) as e:
        print("[not yet] %s" % e)


def fetch():
    """What was said before the agent ran. Only once."""
    try:
        if os.lstat(FILE).st_uid != os.getuid():
            return []
        with open(FILE) as f:
            got = json.load(f)
        os.remove(FILE)
        return [(base64.b64decode(a), str(said) if said else None, float(at)) for a, said, at in got][-MOST:]
    except (OSError, IOError, ValueError, TypeError):
        return []


def hand_over(wait_s=FINISH_S + 5.0):
    """The agent is about to open its page: the program that stood in for it ends, and lets go of port, microphone and speaker."""
    try:
        pid = int(os.environ.pop("AGENT_EARLY_PID", ""))
    except ValueError:
        return

    def runs():
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                return b"not_yet.py" in f.read()        # empty once it has ended
        except (OSError, IOError):
            return False
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not runs():
            return
        try:
            os.kill(pid, sig)
        except OSError:
            return
        end = time.monotonic() + wait_s
        while runs() and time.monotonic() < end:
            time.sleep(0.05)


# ------------------------------------------------------------- while the language model loads

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Starting</title><style>body{background:#0d1014;color:#e6edf3;font:15px sans-serif;margin:14px}</style></head>
<body><h3>He is starting</h3><p id="t">His language model is loading. This page opens by itself when he is there, usually within a few minutes.</p><script>
function go(){fetch('/api/update').then(function(r){if(r.ok)location.replace('/')}).catch(function(){}).then(function(){setTimeout(go,1500)})}
go()</script></body></html>"""


def loading():
    """What is missing now."""
    import weight_index
    return "software" if weight_index.llama_state(timeout=2) == "" else "model"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(EARLY, "1")            # robolink_door.py sees by it that the agent isn't there yet
        self.end_headers()
        self.wfile.write(body)

    def _not_yet(self):
        # No JSON: a page that is open, run.sh and update.py take it for an agent that isn't there yet.
        self._send(503, "text/plain", b"He is still starting.")

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        else:
            self._not_yet()

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if self.path.split("?", 1)[0] != "/api/chat" or size > 1 << 20:
            self.close_connection = True
            self._not_yet()
            return
        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            text = str(data.get("message") or data.get("text") or "").strip()
        except (ValueError, AttributeError):
            text = ""
        if not text or data.get("missed"):
            self._not_yet()
            return
        res = keep(text, answer(loading()), data.get("conversation_id"), data.get("heard"))
        self._send(200, "application/json", json.dumps(res).encode("utf-8"))


class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def listen(quit_):
    """Until quit_ is set: says that he isn't ready when somebody talks. Returns what he heard."""
    import speech
    import voice
    lis = speech.Listener(lambda text, heard: None)         # for its settings. It isn't started
    v, ears, heard = voice.Voice(lambda: lis.wake), None, []
    v.start()
    try:
        def told():
            text = answer(loading(), v.kept)
            return text if text and v.say(text) else None
        while not quit_.is_set():
            if ears is None and lis.on:
                mic = lis._find_mic() or speech.find_mic()
                if mic is not None:
                    if lis.volume is not None and lis.volume_mic in ("", mic[1]):
                        speech.set_volume(mic[0], lis.volume)
                    ears = Ears(mic[0], told, v.speaking)
            elif ears is not None and not ears._thread.is_alive():      # unplugged
                heard += ears.stop()
                ears = None
            quit_.wait(speech.SCAN_S)
        end = time.monotonic() + FINISH_S
        while v.busy() and time.monotonic() < end:
            time.sleep(0.05)
    finally:
        if ears is not None:
            heard += ears.stop()
        v.stop()
    return heard[-MOST:]


def main():
    quit_ = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: quit_.set())
    leave([])
    server = None
    for _ in range(20):
        try:
            server = Server(("0.0.0.0", int(os.environ.get("AGENT_PORT", "8888"))), Handler)
            break
        except OSError:
            if quit_.wait(0.5):                 # update.py is still letting go of the port
                return
    if server is not None:
        t = threading.Thread(target=server.serve_forever)
        t.daemon = True
        t.start()
    try:
        leave(listen(quit_))
    except Exception as e:                      # no numpy, no sound: the page is still worth it
        print("[not yet] %s" % e)
        quit_.wait()
    if server is not None:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
    sys.stdout.flush()
    os._exit(0)
