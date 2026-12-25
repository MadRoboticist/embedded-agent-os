#!/usr/bin/env python3
"""
System 1 real-time CPU perception tracker and temporal scene graph for Jetson TX1.

Runs in milliseconds on the TX1 CPU with kilobytes of RAM:
  - IoU + smoothed velocity tracker (stable track_id, vx/vy, approaching/receding)
  - Lightweight downscaled grayscale frame-diff motion detector (works even on
    non-COCO objects)
  - Calibrated pinhole ground-plane approximate distance & free-space corridor
    estimator (clear / caution / blocked)
  - Compact temporal scene graph with recent events (last 15s) and concise
    3-8 line text summary for SmolVLM-500M (System 2)

Python 3.6.9 compatible. Works with OpenCV+numpy, PIL, or pure-Python fallback.
"""
import io
import math
import os
import threading
import time

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None

try:
    from PIL import Image
except Exception:
    Image = None


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def box_iou(a, b):
    """IoU of two [x, y, w, h] boxes in 0..100 coordinates."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1 = ax1 if ax1 > bx1 else bx1
    iy1 = ay1 if ay1 > by1 else by1
    ix2 = ax2 if ax2 < bx2 else bx2
    iy2 = ay2 if ay2 < by2 else by2
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return inter / union if union > 1e-9 else 0.0


class CameraGeometry(object):
    """Rough pinhole ground-plane distance & bearing estimator.

    All distances are approximate (assuming objects rest on the floor plane).
    """

    def __init__(self, height_m=None, pitch_deg=None, vfov_deg=None, hfov_deg=None):
        self.height_m = float(height_m) if height_m is not None else _env_float("AGENT_CAM_HEIGHT_M", 0.35)
        self.pitch_deg = float(pitch_deg) if pitch_deg is not None else _env_float("AGENT_CAM_PITCH_DEG", 8.0)
        self.vfov_deg = float(vfov_deg) if vfov_deg is not None else _env_float("AGENT_CAM_VFOV_DEG", 48.0)
        self.hfov_deg = float(hfov_deg) if hfov_deg is not None else _env_float("AGENT_CAM_HFOV_DEG", 62.0)

    def estimate_distance_m(self, box):
        """Approximate ground-plane distance in meters from box bottom edge y2."""
        if not box or len(box) != 4:
            return None
        y_bottom = _clamp((float(box[1]) + float(box[3])) / 100.0, 0.0, 1.0)
        # Angle below horizontal optical axis (positive = looking downward at floor)
        alpha_deg = self.pitch_deg + (y_bottom - 0.5) * self.vfov_deg
        if alpha_deg <= 2.0:
            return None
        rad = math.radians(alpha_deg)
        t = math.tan(rad)
        if t <= 1e-5:
            return None
        dist = self.height_m / t
        return round(_clamp(dist, 0.25, 12.0), 2)

    def bearing_label(self, cx_pct):
        cx = _clamp(float(cx_pct), 0.0, 100.0)
        if cx < 20.0:
            return "left"
        if cx < 40.0:
            return "ahead-left"
        if cx <= 60.0:
            return "ahead"
        if cx <= 80.0:
            return "ahead-right"
        return "right"

    def free_space_corridor(self, tracks):
        """Estimate floor clearance in the central travel corridor (x in 30..70%)."""
        nearest_m = None
        nearest_track = None
        for t in tracks or []:
            box = t.get("box") or [0, 0, 0, 0]
            x1 = float(box[0])
            x2 = x1 + float(box[2])
            y2 = float(box[1]) + float(box[3])
            # Must overlap the central corridor [30%, 70%] and be below upper sky/ceiling
            if x2 < 30.0 or x1 > 70.0 or y2 < 40.0:
                continue
            d = t.get("distance_m")
            if d is None:
                d = self.estimate_distance_m(box)
            if d is None:
                continue
            if nearest_m is None or d < nearest_m:
                nearest_m = d
                nearest_track = t
        if nearest_m is None:
            return {"status": "clear", "nearest_m": None, "blocker": None}
        if nearest_m < 1.0:
            st = "blocked"
        elif nearest_m <= 2.2:
            st = "caution"
        else:
            st = "clear"
        blocker = None
        if nearest_track is not None:
            blocker = {
                "track_id": nearest_track.get("track_id"),
                "label": nearest_track.get("label"),
                "distance_m": round(float(nearest_m), 2),
                "bearing": nearest_track.get("bearing"),
            }
        return {"status": st, "nearest_m": round(float(nearest_m), 2), "blocker": blocker}


class MotionDetector(object):
    """Cheap downscaled grayscale frame-diff motion detector (64x48)."""

    def __init__(self, width=64, height=48, threshold=14.0):
        self.width = int(width)
        self.height = int(height)
        self.threshold = float(threshold)
        self._prev = None

    def _decode_gray(self, jpeg_bytes):
        if not jpeg_bytes or not isinstance(jpeg_bytes, (bytes, bytearray)):
            return None
        data = bytes(jpeg_bytes)
        if cv2 is not None and np is not None:
            try:
                img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None and getattr(img, "size", 0) > 0:
                    return cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA).astype(np.float32)
            except Exception:
                pass
        if Image is not None:
            try:
                im = Image.open(io.BytesIO(data)).convert("L")
                resample = getattr(Image, "BOX", 4)
                im = im.resize((self.width, self.height), resample)
                return list(im.getdata())
            except Exception:
                return None
        return None

    def update(self, jpeg_bytes):
        cur = self._decode_gray(jpeg_bytes)
        if cur is None:
            return {"level": 0.0, "moving": False, "regions": []}
        prev = self._prev
        self._prev = cur
        if prev is None:
            return {"level": 0.0, "moving": False, "regions": []}

        regions = []
        if np is not None and isinstance(cur, np.ndarray) and isinstance(prev, np.ndarray):
            diff = np.abs(cur - prev)
            mean_diff = float(np.mean(diff))
            level = round(_clamp(mean_diff / 40.0, 0.0, 1.0), 3)
            moving = mean_diff >= self.threshold
            w3 = max(1, self.width // 3)
            zones = (("left", diff[:, :w3]), ("center", diff[:, w3:2 * w3]), ("right", diff[:, 2 * w3:]))
            for name, sl in zones:
                if float(np.mean(sl)) >= self.threshold:
                    regions.append(name)
            return {"level": level, "moving": bool(moving), "regions": regions}

        # Pure-Python list fallback (PIL path)
        if isinstance(cur, list) and isinstance(prev, list) and len(cur) == len(prev) and len(cur) > 0:
            n = len(cur)
            diffs = [abs(cur[i] - prev[i]) for i in range(n)]
            mean_diff = sum(diffs) / float(n)
            level = round(_clamp(mean_diff / 40.0, 0.0, 1.0), 3)
            moving = mean_diff >= self.threshold
            w = self.width
            h = self.height
            w3 = max(1, w // 3)
            zone_sums = [0.0, 0.0, 0.0]
            zone_cnts = [0, 0, 0]
            for y in range(h):
                row_off = y * w
                for x in range(w):
                    zi = 0 if x < w3 else (1 if x < 2 * w3 else 2)
                    zone_sums[zi] += diffs[row_off + x]
                    zone_cnts[zi] += 1
            for zi, name in enumerate(("left", "center", "right")):
                if zone_cnts[zi] > 0 and (zone_sums[zi] / float(zone_cnts[zi])) >= self.threshold:
                    regions.append(name)
            return {"level": level, "moving": bool(moving), "regions": regions}
        return {"level": 0.0, "moving": False, "regions": []}


class SceneGraph(object):
    """Thread-safe temporal scene graph combining YOLO tracks, motion, and free space."""

    def __init__(self, geometry=None, iou_threshold=0.20, max_missed=5,
                 event_window_s=15.0, max_events=30):
        self.geometry = geometry or CameraGeometry()
        self.motion_detector = MotionDetector()
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.event_window_s = float(event_window_s)
        self.max_events = int(max_events)
        self._lock = threading.Lock()
        self._next_id = 1
        self._tracks = {}   # track_id -> dict
        self._events = []   # list of {"ts", "kind", "track_id", "label", "detail"}
        self._motion = {"level": 0.0, "moving": False, "regions": []}
        self._free_space = {"status": "clear", "nearest_m": None, "blocker": None}
        self._last_ts = 0.0
        self._fps = 0.0
        self._frames = 0

    def _add_event_locked(self, now, kind, track_id, label, detail=""):
        self._events.append({
            "ts": float(now),
            "kind": str(kind),
            "track_id": track_id,
            "label": str(label or ""),
            "detail": str(detail or ""),
        })
        cutoff = float(now) - self.event_window_s
        self._events = [e for e in self._events if e["ts"] >= cutoff][-self.max_events:]

    def _classify_motion(self, vx, vy, d_area):
        speed = math.hypot(vx, vy)
        if d_area >= 35.0:
            return "approaching"
        if d_area <= -35.0:
            return "receding"
        if speed >= 4.0:
            return "moving"
        return "stationary"

    def update(self, detections, frame_jpeg=None, now=None):
        """Ingest one frame's detections (and optional JPEG for frame-diff motion)."""
        now = time.time() if now is None else float(now)
        dets = []
        for d in detections or []:
            if not isinstance(d, dict):
                continue
            box = d.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                bx = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                conf = float(d.get("conf", 0.0))
            except (TypeError, ValueError):
                continue
            dets.append({
                "label": str(d.get("label") or "object").strip().lower(),
                "conf": conf,
                "box": bx,
                "custom_class": bool(d.get("custom_class")),
            })

        motion_info = self.motion_detector.update(frame_jpeg) if frame_jpeg else None

        with self._lock:
            dt = (now - self._last_ts) if self._last_ts > 0.0 else 0.0
            if dt > 0.005:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps <= 0.0 else (0.7 * self._fps + 0.3 * inst_fps)
            self._last_ts = now
            self._frames += 1
            if motion_info is not None:
                prev_moving = bool(self._motion.get("moving"))
                self._motion = motion_info
                if motion_info.get("moving") and not prev_moving:
                    reg = ", ".join(motion_info.get("regions") or ["view"])
                    self._add_event_locked(now, "motion", None, "motion", "motion in %s" % reg)

            # Build candidate pairs sorted by score (IoU + label bonus)
            track_ids = list(self._tracks.keys())
            candidates = []
            for ti, tid in enumerate(track_ids):
                tr = self._tracks[tid]
                for di, det in enumerate(dets):
                    iou = box_iou(tr["box"], det["box"])
                    if iou < self.iou_threshold:
                        continue
                    bonus = 0.15 if tr["label"] == det["label"] else 0.0
                    candidates.append((iou + bonus, tid, di))
            candidates.sort(key=lambda x: x[0], reverse=True)

            matched_tracks = set()
            matched_dets = set()
            for _score, tid, di in candidates:
                if tid in matched_tracks or di in matched_dets:
                    continue
                matched_tracks.add(tid)
                matched_dets.add(di)
                tr = self._tracks[tid]
                det = dets[di]
                bx = det["box"]
                cx = bx[0] + bx[2] * 0.5
                cy = bx[1] + bx[3] * 0.5
                area = max(0.0, bx[2] * bx[3])
                eff_dt = max(0.05, now - float(tr["last_seen"]))
                raw_vx = (cx - tr["cx"]) / eff_dt
                raw_vy = (cy - tr["cy"]) / eff_dt
                raw_da = (area - tr["area"]) / eff_dt
                alpha = 0.45
                vx = alpha * raw_vx + (1.0 - alpha) * tr["vx"]
                vy = alpha * raw_vy + (1.0 - alpha) * tr["vy"]
                da = alpha * raw_da + (1.0 - alpha) * tr["d_area"]
                prev_state = tr.get("motion_state", "stationary")
                new_state = self._classify_motion(vx, vy, da)
                dist = self.geometry.estimate_distance_m(bx)
                bearing = self.geometry.bearing_label(cx)

                tr["label"] = det["label"]
                tr["conf"] = round(det["conf"], 3)
                tr["box"] = [round(v, 1) for v in bx]
                tr["cx"] = round(cx, 2)
                tr["cy"] = round(cy, 2)
                tr["vx"] = round(vx, 2)
                tr["vy"] = round(vy, 2)
                tr["area"] = round(area, 2)
                tr["d_area"] = round(da, 2)
                tr["distance_m"] = dist
                tr["bearing"] = bearing
                tr["motion_state"] = new_state
                tr["age"] += 1
                tr["missed"] = 0
                tr["last_seen"] = now
                tr["custom_class"] = det["custom_class"]

                if new_state != prev_state and new_state in ("moving", "approaching", "receding"):
                    ev_kind = "moved" if new_state == "moving" else new_state
                    self._add_event_locked(now, ev_kind, tid, tr["label"],
                                           "%s %s" % (tr["label"], new_state))

            # New tracks for unmatched detections
            for di, det in enumerate(dets):
                if di in matched_dets:
                    continue
                tid = self._next_id
                self._next_id += 1
                bx = det["box"]
                cx = bx[0] + bx[2] * 0.5
                cy = bx[1] + bx[3] * 0.5
                area = max(0.0, bx[2] * bx[3])
                dist = self.geometry.estimate_distance_m(bx)
                bearing = self.geometry.bearing_label(cx)
                self._tracks[tid] = {
                    "track_id": tid,
                    "label": det["label"],
                    "conf": round(det["conf"], 3),
                    "box": [round(v, 1) for v in bx],
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "vx": 0.0,
                    "vy": 0.0,
                    "area": round(area, 2),
                    "d_area": 0.0,
                    "distance_m": dist,
                    "bearing": bearing,
                    "motion_state": "stationary",
                    "age": 1,
                    "missed": 0,
                    "first_seen": now,
                    "last_seen": now,
                    "custom_class": det["custom_class"],
                }
                self._add_event_locked(now, "appeared", tid, det["label"],
                                       "%s appeared %s" % (det["label"], bearing))

            # Age unmatched tracks
            to_drop = []
            for tid in track_ids:
                if tid in matched_tracks:
                    continue
                tr = self._tracks[tid]
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    to_drop.append(tid)
            for tid in to_drop:
                tr = self._tracks.pop(tid, None)
                if tr is not None:
                    self._add_event_locked(now, "disappeared", tid, tr["label"],
                                           "%s disappeared" % tr["label"])

            # Prune expired events & recompute free space
            cutoff = now - self.event_window_s
            self._events = [e for e in self._events if e["ts"] >= cutoff][-self.max_events:]
            active_tracks = [t for t in self._tracks.values() if t["missed"] == 0]
            self._free_space = self.geometry.free_space_corridor(active_tracks)

    def snapshot(self, now=None):
        now = time.time() if now is None else float(now)
        with self._lock:
            tracks = sorted(
                [dict(t) for t in self._tracks.values() if t["missed"] <= 2],
                key=lambda t: (t["distance_m"] if t["distance_m"] is not None else 999.0, -t["conf"]),
            )
            cutoff = now - self.event_window_s
            events = []
            for e in self._events:
                if e["ts"] >= cutoff:
                    ev = dict(e)
                    ev["age_s"] = round(max(0.0, now - e["ts"]), 1)
                    events.append(ev)
            return {
                "ok": True,
                "tracks": tracks,
                "track_count": len(tracks),
                "free_space": dict(self._free_space),
                "motion": dict(self._motion),
                "recent_events": events[-10:],
                "fps": round(self._fps, 2),
                "frames": self._frames,
                "updated_at": self._last_ts,
                "age_s": round(max(0.0, now - self._last_ts), 1) if self._last_ts > 0 else None,
            }

    def prompt_summary(self, now=None, max_tracks=6, max_events=4, max_stale_s=10.0):
        """Concise 3-8 line live scene graph summary for SmolVLM-500M."""
        now = time.time() if now is None else float(now)
        snap = self.snapshot(now=now)
        if not snap.get("updated_at") or (snap.get("age_s") is not None and snap["age_s"] > max_stale_s):
            return ""
        lines = ["[Live scene graph (approx ground-plane distances)]"]
        tracks = snap.get("tracks") or []
        if tracks:
            for t in tracks[:max_tracks]:
                dist_s = ("~%.1fm " % t["distance_m"]) if t.get("distance_m") is not None else ""
                star = "*" if t.get("custom_class") else ""
                lines.append("Track #%d: %s%s, %s%s, %s" % (
                    t["track_id"], t["label"], star, dist_s, t.get("bearing") or "ahead",
                    t.get("motion_state") or "stationary"))
        else:
            lines.append("No tracked objects currently.")
        fs = snap.get("free_space") or {}
        st = fs.get("status") or "clear"
        if fs.get("nearest_m") is not None and st != "clear":
            blk = (fs.get("blocker") or {}).get("label") or "obstacle"
            lines.append("Floor ahead: %s (%s ~%.1fm)" % (st, blk, fs["nearest_m"]))
        else:
            lines.append("Floor ahead: %s" % st)
        mot = snap.get("motion") or {}
        if mot.get("moving"):
            reg = ", ".join(mot.get("regions") or ["view"])
            lines.append("Frame motion: active in %s (level %.2f)" % (reg, float(mot.get("level") or 0.0)))
        events = snap.get("recent_events") or []
        if events:
            ev_parts = []
            for e in events[-max_events:]:
                who = ("Track #%d %s" % (e["track_id"], e["label"])) if e.get("track_id") else e.get("detail") or e.get("kind")
                ev_parts.append("%s %s %ds ago" % (who, e["kind"], int(round(e.get("age_s") or 0))))
            lines.append("Recent: " + "; ".join(ev_parts))
        return "\n".join(lines)
