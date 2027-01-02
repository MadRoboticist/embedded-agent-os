#!/usr/bin/env python3
"""
Single-owner CSI camera reader + TensorRT GPU object detector for Jetson TX1.

- Camera: one background thread owns nvarguscamerasrc through OpenCV GStreamer,
  or a USB camera (V4L2); see VisionSystem.choose(). A second thread runs detection on the
  newest frame so the MJPEG stream stays smooth even if inference is slower.
- TensorRT 8.2 Python API, CUDA memory via ctypes on libcudart (no pycuda).
- If ~/ssd-weights/vision/detector.engine is missing or fails to load, the
  camera stream still runs and status explains how to build the engine.

Python 3.6 compatible.
"""
import json
import os
import re
import time
import threading

import motion_priority
import rest
import rs_reset

WEIGHTS_ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", "~/ssd-weights"))
ENGINE_PATH = os.environ.get("DETECTOR_ENGINE", os.path.join(WEIGHTS_ROOT, "vision", "detector.engine"))

NO_ENGINE_MSG = "Camera live - run setup_vision_model.sh for GPU object detection"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

CSI_PIPELINE = (
    "nvarguscamerasrc ! "
    "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1,format=NV12 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=1 max-buffers=1 sync=false"
)

ENABLE_YOLO = os.environ.get("ENABLE_YOLO", "0") == "1"
CONF_THRESH = float(os.environ.get("DETECTOR_CONF", "0.35"))
NMS_THRESH = float(os.environ.get("DETECTOR_NMS", "0.45"))


CHOICE_PATH = os.path.join(WEIGHTS_ROOT, "camera.json")
LAST_PATH = os.path.join(WEIGHTS_ROOT, "camera_last.json")      # which one was in front, if nobody chose
SECOND_PATH = os.path.join(WEIGHTS_ROOT, "camera2.json")
THIRD_PATH = os.path.join(WEIGHTS_ROOT, "camera3.json")
SECOND_RETRY_S = 20.0
FRESH_S = 1.5                   # an older picture is not live any more: the camera has stalled
EXPOSE_S = 0.03                 # a camera begins to send a picture about so long after it was taken
LATE_S = 0.08                   # and so old it is when it has come, if its driver doesn't tell when it began
OLD_S = 0.15                    # older ones have waited in line, because this program was busy: a newer one is behind them
KEEP = 6                        # pictures to choose from, for two cameras of the same moment, see Film
SYS_VIDEO = "/sys/class/video4linux"
REALSENSE = "8086"
REAL_NAMES = {"0ad3": "D415", "0ad4": "D430", "0b07": "D435", "0b3a": "D435i", "0b5b": "D405", "0b5c": "D455", "0b64": "L515", "0b48": "SR305"}


def _sys_text(*parts):
    try:
        with open(os.path.join(*parts), encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except (OSError, IOError):
        return ""


def _video_nodes():
    """[(number, folder, is USB)] in the order of their numbers"""
    try:
        names = os.listdir(SYS_VIDEO)
    except OSError:
        return []
    out = []
    for n in names:
        m = re.match(r"video(\d+)$", n)
        if m:
            path = os.path.join(SYS_VIDEO, n)
            out.append((int(m.group(1)), path, "/usb" in os.path.realpath(path)))
    return sorted(out)


def has_csi():
    return any(not usb for _, _, usb in _video_nodes())


def usb_cameras():
    """[{id, name, device}]. The id is maker, model and serial number, so it stays the same on any port, and two alike aren't mixed up. Only
    two alike that both have no number of their own, or the same, are told apart by their ports. A RealSense has more to it: "model" (of
    the product), "nodes" (the numbers of all its video streams) and "usb2" (whether it is on a slow connection). See depth.py."""
    out, ids, models, nodes, all_ = [], {}, {}, [], {}
    for number, path, usb in _video_nodes():
        if not usb:
            continue
        part = os.path.realpath(os.path.join(path, "device"))
        port = os.path.dirname(part)
        all_.setdefault(port, []).append(number)
        # one camera can have more nodes; the picture is on the first
        if _sys_text(path, "index") in ("", "0"):
            nodes.append((port, _sys_text(part, "bInterfaceNumber"), path, number))
    colors = set(p for p, part, _, _ in nodes if part not in ("", "00"))
    for port, part, path, number in sorted(nodes):
        maker, product = _sys_text(port, "idVendor"), _sys_text(port, "idProduct")
        deep = maker == REALSENSE and product in REAL_NAMES
        if deep and part == "00" and port in colors:
            continue                                # these are its depth and infrared pictures; the color picture is another part of it
        model, serial = maker + ":" + product, _sys_text(port, "serial")
        key = model + (":" + serial if re.match(r"[\w.-]{3,40}$", serial) else "")
        ids[key], models[model] = ids.get(key, 0) + 1, models.get(model, 0) + 1
        name = "RealSense " + REAL_NAMES[product] if deep else _sys_text(path, "name").split(":")[0].strip() or "USB camera"
        c = {"id": "usb:" + key + ("" if ids[key] == 1 else "#%d" % ids[key]), "name": name + ("" if models[model] == 1 else " %d" % models[model]), "device": number,
             "old": "usb:" + model + ("" if models[model] == 1 else "#%d" % models[model])}
        if deep:
            c.update(model=product, nodes=sorted(all_[port]), usb2=_sys_text(port, "speed") in ("12", "480"))
        out.append(c)
    return sorted(out, key=lambda c: c["device"])


def same_camera(camera, found):
    """The id of today for one that was chosen when ids had no serial number in them."""
    if camera and camera not in [c["id"] for c in found]:
        return next((c["id"] for c in found if c.get("old") == camera), camera)
    return camera


# ------------------------------------------------------------------ CUDA ctypes

class CudaRuntime(object):
    """Minimal libcudart wrapper: malloc, memcpy, free, streams."""

    H2D = 1
    D2H = 2

    def __init__(self):
        import ctypes
        self.ctypes = ctypes
        lib = None
        errors = []
        for name in ("libcudart.so", "libcudart.so.10.2",
                     "/usr/local/cuda/lib64/libcudart.so.10.2",
                     "/usr/local/cuda/lib64/libcudart.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as e:
                errors.append("%s: %s" % (name, e))
        if lib is None:
            raise RuntimeError("libcudart not found: " + "; ".join(errors))
        self.lib = lib
        c = ctypes
        lib.cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        lib.cudaMalloc.restype = c.c_int
        lib.cudaFree.argtypes = [c.c_void_p]
        lib.cudaFree.restype = c.c_int
        lib.cudaMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
        lib.cudaMemcpy.restype = c.c_int
        lib.cudaMemcpyAsync.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int, c.c_void_p]
        lib.cudaMemcpyAsync.restype = c.c_int
        lib.cudaStreamCreate.argtypes = [c.POINTER(c.c_void_p)]
        lib.cudaStreamCreate.restype = c.c_int
        lib.cudaStreamSynchronize.argtypes = [c.c_void_p]
        lib.cudaStreamSynchronize.restype = c.c_int
        lib.cudaStreamDestroy.argtypes = [c.c_void_p]
        lib.cudaStreamDestroy.restype = c.c_int

    def _check(self, err, what):
        if err != 0:
            raise RuntimeError("%s failed, cuda error %d" % (what, err))

    def malloc(self, nbytes):
        ptr = self.ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(self.ctypes.byref(ptr), max(int(nbytes), 1)), "cudaMalloc")
        return ptr

    def free(self, ptr):
        if ptr:
            self.lib.cudaFree(ptr)

    def memcpy_async(self, dst, src, nbytes, kind, stream):
        self._check(self.lib.cudaMemcpyAsync(dst, src, int(nbytes), kind, stream), "cudaMemcpyAsync")

    def stream_create(self):
        s = self.ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(self.ctypes.byref(s)), "cudaStreamCreate")
        return s

    def stream_sync(self, s):
        self._check(self.lib.cudaStreamSynchronize(s), "cudaStreamSynchronize")

    def stream_destroy(self, s):
        if s:
            self.lib.cudaStreamDestroy(s)


# ------------------------------------------------------------------ TensorRT

class TrtDetector(object):
    def __init__(self, engine_path):
        import numpy as np
        import tensorrt as trt
        self.np = np
        self.trt = trt
        self.cuda = CudaRuntime()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            blob = f.read()
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError("could not deserialize engine %s" % engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = self.cuda.stream_create()

        self.input_index = None
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                self.input_index = i
                break
        if self.input_index is None:
            raise RuntimeError("engine has no input binding")

        shape = list(self.engine.get_binding_shape(self.input_index))
        # Expect NCHW. Dynamic dims are -1.
        if len(shape) != 4:
            raise RuntimeError("unexpected input rank %d" % len(shape))
        self.in_h = shape[2] if shape[2] > 0 else 640
        self.in_w = shape[3] if shape[3] > 0 else 640
        if any(d < 0 for d in shape):
            ok = self.context.set_binding_shape(self.input_index, (1, 3, self.in_h, self.in_w))
            if ok is False:
                raise RuntimeError("could not set input shape")

        self.bindings = [0] * self.engine.num_bindings
        self.device_ptrs = []
        self.host = {}
        for i in range(self.engine.num_bindings):
            shp = tuple(int(d) for d in self.context.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            count = 1
            for d in shp:
                count *= max(d, 1)
            host = np.empty(count, dtype=dtype)
            dev = self.cuda.malloc(host.nbytes)
            self.device_ptrs.append(dev)
            self.bindings[i] = int(dev.value)
            self.host[i] = (host, shp, dtype)
        self.input_dtype = self.host[self.input_index][2]

    def close(self):
        for p in self.device_ptrs:
            self.cuda.free(p)
        self.device_ptrs = []
        self.cuda.stream_destroy(self.stream)
        self.stream = None

    def letterbox(self, frame):
        import cv2
        np = self.np
        h, w = frame.shape[:2]
        r = min(float(self.in_w) / w, float(self.in_h) / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        dx = (self.in_w - nw) // 2
        dy = (self.in_h - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        return np.ascontiguousarray(blob), r, dx, dy

    def infer(self, blob):
        np = self.np
        inp = np.ascontiguousarray(blob.astype(self.input_dtype, copy=False))
        self.cuda.memcpy_async(self.ctypes_ptr(self.bindings[self.input_index]),
                               self.ctypes_ptr(inp.ctypes.data), inp.nbytes,
                               self.cuda.H2D, self.stream)
        ok = self.context.execute_async_v2(bindings=self.bindings, stream_handle=int(self.stream.value or 0))
        if ok is False:
            raise RuntimeError("TensorRT execute_async_v2 failed")
        outputs = []
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                continue
            host, shp, dtype = self.host[i]
            self.cuda.memcpy_async(self.ctypes_ptr(host.ctypes.data),
                                   self.ctypes_ptr(self.bindings[i]), host.nbytes,
                                   self.cuda.D2H, self.stream)
            outputs.append(i)
        self.cuda.stream_sync(self.stream)
        result = []
        for i in outputs:
            host, shp, dtype = self.host[i]
            shp = tuple(int(d) for d in self.context.get_binding_shape(i))
            arr = host.reshape(-1)[:int(np.prod([max(d, 1) for d in shp]))]
            result.append(arr.reshape(shp).astype(np.float32))
        return result

    def ctypes_ptr(self, value):
        return self.cuda.ctypes.c_void_p(int(value))

    def detect(self, frame):
        blob, r, dx, dy = self.letterbox(frame)
        outputs = self.infer(blob)
        preds = pick_yolo_output(outputs)
        if preds is None:
            return []
        boxes = decode_yolo(preds, CONF_THRESH, self.np)
        boxes = nms(boxes, NMS_THRESH, self.np)
        h, w = frame.shape[:2]
        dets = []
        for x1, y1, x2, y2, score, cls in boxes:
            x1 = (x1 - dx) / r
            x2 = (x2 - dx) / r
            y1 = (y1 - dy) / r
            y2 = (y2 - dy) / r
            x1 = int(max(0, min(w - 1, x1)))
            x2 = int(max(0, min(w - 1, x2)))
            y1 = int(max(0, min(h - 1, y1)))
            y2 = int(max(0, min(h - 1, y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            cls = int(cls)
            label = COCO_CLASSES[cls] if 0 <= cls < len(COCO_CLASSES) else str(cls)
            dets.append({
                "label": label,
                "confidence": round(float(score), 3),
                "box": [x1, y1, x2, y2],
            })
        return dets


def pick_yolo_output(outputs):
    """Find the decoded YOLO tensor: [1, N, 85] or [1, 85, N] (also 84 for no objectness)."""
    best = None
    for arr in outputs:
        if arr.ndim == 3 and arr.shape[0] == 1:
            a = arr[0]
            if a.shape[-1] in (85, 84, 6) and a.shape[0] > a.shape[-1]:
                return a
            if a.shape[0] in (85, 84, 6) and a.shape[1] != a.shape[0]:
                return a.T
            if best is None and a.shape[-1] >= 6:
                best = a
        elif arr.ndim == 2 and arr.shape[-1] >= 6:
            best = arr
    return best


def decode_yolo(preds, conf, np):
    """preds: [N, 85] (xywh, obj, 80 cls) or [N, 84] (xywh, 80 cls) or [N, 6] (xyxy, score, cls)."""
    if preds.shape[1] == 6:
        out = []
        for row in preds:
            if row[4] >= conf:
                out.append([float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(row[5])])
        return out
    xywh = preds[:, :4]
    if preds.shape[1] >= 85:
        obj = preds[:, 4]
        cls_scores = preds[:, 5:]
    else:
        obj = np.ones((preds.shape[0],), dtype=preds.dtype)
        cls_scores = preds[:, 4:]
    cls = np.argmax(cls_scores, axis=1)
    scores = obj * cls_scores[np.arange(cls_scores.shape[0]), cls]
    keep = scores >= conf
    xywh = xywh[keep]
    scores = scores[keep]
    cls = cls[keep]
    out = []
    for (cx, cy, w, h), s, c in zip(xywh, scores, cls):
        out.append([float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2), float(s), int(c)])
    return out


def nms(boxes, iou_thresh, np):
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    # class-aware NMS by offsetting boxes per class
    offset = b[:, 5] * 4096.0
    x1 = b[:, 0] + offset
    y1 = b[:, 1] + offset
    x2 = b[:, 2] + offset
    y2 = b[:, 3] + offset
    scores = b[:, 4]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thresh]
    return [boxes[i] for i in keep[:50]]


# ------------------------------------------------------------------ camera owner

GARBLED = 40            # a normal picture has 2 to 10, a garbled one well over 100
GARBLED_CLOSED_S = 3.0  # long enough for USB to put the camera to sleep, so that it starts afresh


def garbled(frame):
    """Some USB cameras now and then start with the colors scrambled into small stripes, until
    they are closed and opened again. The color then jumps every few rows, all over the picture."""
    try:
        if frame.ndim != 3 or frame.shape[0] < 60:
            return False
        a, b = frame[:-4:5, ::7].astype("int16"), frame[4::5, ::7].astype("int16")
        jump = sum(abs((a[..., c] - a[..., 1]) - (b[..., c] - b[..., 1])).mean() for c in (0, 2)) / 2
        return bool(jump > GARBLED)
    except (AttributeError, TypeError, ValueError):
        return False


def open_camera(label, device=None):
    """(capture, first picture, "") or (None, None, why). device: the number of a USB camera, None for the built-in one."""
    import cv2
    cap = None
    try:
        if device is None:
            cap = cv2.VideoCapture(CSI_PIPELINE, cv2.CAP_GSTREAMER)
        else:
            cap = cv2.VideoCapture(cv2.CAP_V4L2 + device)
            # Compressed: a raw picture takes most of the USB bandwidth, which the microphone shares.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 15)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, frame, ""
        why = "gives no picture"
    except Exception as e:
        why = str(e)
    if cap is not None:
        cap.release()
    return None, None, "%s: %s" % (label, why)


class Shot(tuple):
    """(number, picture) of a camera. at: when it was taken, on time.monotonic(). off: how many seconds that may be wrong."""

    def __new__(cls, number, picture, at, off=0.0):
        self = tuple.__new__(cls, (number, picture))
        self.at, self.off = at, off
        return self


def taken(got, now=None):
    """When a picture was taken. One without a time is from now."""
    at = getattr(got, "at", None)
    return at if at is not None else time.monotonic() if now is None else now


def began(cap, now):
    """When the picture that was grabbed last was taken, by the clock of the driver, or None if it doesn't tell. Linux stamps a picture of a USB camera when
    its first bytes come, on the clock of time.monotonic()."""
    try:
        at = float(cap.get(0)) / 1000.0         # cv2.CAP_PROP_POS_MSEC. The built-in camera counts from its start: that is no such time
    except Exception:
        return None
    return min(now, at - EXPOSE_S) if -0.05 < now - at < 3.0 else None


def read_picture(cap, skip=0):
    """(picture or None, when it was taken, how far off that may be). skip: so many pictures are left out. The driver keeps some in line, and while the TX1
    is busy the first of them is an old one: those are passed over, without unpacking them."""
    for _ in range(skip):
        cap.grab()
    if not hasattr(cap, "retrieve"):
        ok, frame = cap.read()
        return frame if ok else None, time.monotonic() - LATE_S, 0.06
    for left in (4, 3, 2, 1, 0):                # OpenCV has 4 of them in line
        begun = time.monotonic()
        if not cap.grab():
            return None, begun, 0.0
        now = time.monotonic()
        at = began(cap, now)
        if at is None or now - at < OLD_S or now - begun > 0.01:        # it had to wait for this one, so there is none behind it
            break
    ok, frame = cap.retrieve()
    return frame if ok else None, now - LATE_S if at is None else at, 0.06 if at is None else 0.02


class Film(object):
    """The last pictures of a camera, for whoever wants those of two cameras from the same moment. They are only kept while somebody does."""

    def __init__(self):
        self._shots, self._until = [], 0.0

    def add(self, shot):
        self._shots = (self._shots + [shot])[-KEEP:] if self.wanted() else []

    def wanted(self):
        return time.monotonic() < self._until

    def want(self):
        self._until = time.monotonic() + 2.0

    def near(self, at, newest):
        """The one that was taken closest to that moment. newest: of the camera, or None if it gives nothing now."""
        return min(self._shots + [newest], key=lambda s: abs(s.at - at)) if newest is not None else None


def together(cams, newest):
    """The pictures of these cameras that were taken closest to the same moment. That is the newest one of which all have a picture."""
    for c in cams:
        c.film.want()
    live = [s.at for s in newest if s is not None]
    return [c.film.near(min(live), s) for c, s in zip(cams, newest)] if live else [None] * len(cams)


def draw_faces(img, faces):
    """Write the names on the picture. faces: (when, [(box, name)])"""
    import cv2
    at, marks = faces
    for box, name in marks if time.monotonic() - at < 3.5 else []:
        x, y, w, h = [int(v) for v in box]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 180, 80), 2)
        name = name.encode("ascii", "replace").decode()     # the letters OpenCV has
        for color, thick in (((0, 0, 0), 4), ((255, 200, 120), 2)):
            cv2.putText(img, name, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)


class Jpeg(bytes):
    """A picture as a file. at: when it was taken, or None."""
    at = None


def dated(jpg, got):
    """The same with the time of the Shot that it was made of."""
    if jpg is None:
        return None
    out = Jpeg(jpg)
    out.at = getattr(got, "at", None)
    return out


def small_jpeg(frame, max_width=512, quality=80):
    try:
        import cv2
    except Exception:
        return None
    h, w = frame.shape[:2]
    if max_width and w > int(max_width):
        scale = float(max_width) / float(w)
        nh = max(1, int(round(h * scale)))
        frame = cv2.resize(frame, (int(max_width), nh), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return jpg.tobytes() if ok else None


class VisionSystem(object):
    def __init__(self, engine_path=ENGINE_PATH):
        self.engine_path = engine_path
        self.lock = threading.Lock()
        self.latest_frame, self.film = None, Film()
        self._pair = None, None             # what pair() gave last
        self._moments = {}                  # see same_moment()
        self._jpeg, self._jpeg_lock = (None, None), threading.Lock()        # (number, JPEG) of the last picture that somebody looked at
        self.frame_at, self.frame_off = 0.0, 0.0       # when it was taken, see Shot
        self.detections = []
        self.frame_seq = 0
        self.camera_ok = False
        self.camera_source = None
        self.camera_error = ""
        self.yolo_enabled = ENABLE_YOLO
        self.detector_ok = False
        self.detector_status = "YOLO disabled (VLM vision mode)" if not self.yolo_enabled else "not started"
        self.capture_fps = 0.0
        self.detect_fps = 0.0
        self.running = False
        self._threads = []
        self._stop_evt = threading.Event()
        self._cap = None
        self._cap_lock = threading.Lock()
        self._switch = False
        self.faces = (0.0, [])              # when, [(box, name)], see faces.py
        self.second = self.third = None                  # the SecondCamera, if there is one
        self._wake = threading.Event()      # ends a wait early: stop, or another camera
        try:
            saved = json.loads(_sys_text(CHOICE_PATH) or "{}")
            self.choice, self.choice_name = saved.get("id") or None, saved.get("name") or ""
            self.csi_seen = bool(saved.get("csi"))      # it has worked; not every driver lists it
        except (ValueError, AttributeError):
            self.choice, self.choice_name, self.csi_seen = None, "", False
        try:
            self.last = json.loads(_sys_text(LAST_PATH) or "{}").get("id")
        except (ValueError, AttributeError):
            self.last = None

    def start(self):
        self.running = True
        t1 = threading.Thread(target=self._capture_loop, name="camera")
        t1.daemon = True
        t1.start()
        threads = [t1]
        if self.yolo_enabled:
            t2 = threading.Thread(target=self._detect_loop, name="detect")
            t2.daemon = True
            t2.start()
            threads.append(t2)
        else:
            self.detector_ok = False
            self.detector_status = "YOLO disabled (VLM vision mode)"
        self._threads = threads

    def woken(self):
        """He slept: open the cameras again now."""
        self._wake.set()
        for other in (self.second, self.third):
            if other is not None:
                other._wake.set()

    def _release_cap(self, cap):
        """Release cap exactly once, even if stop() races with the capture thread."""
        if cap is None:
            return
        with self._cap_lock:
            owned = self._cap is cap
            if owned:
                self._cap = None
        if owned:
            try:
                cap.release()
            except Exception:
                pass

    def stop(self):
        """Stop capture/detect threads and release the camera (frees nvargus/CSI)."""
        self.running = False
        self._stop_evt.set()
        self._wake.set()
        for t in list(self._threads):
            if t is not threading.current_thread() and t.is_alive():
                t.join(3.0)
        # If the capture thread is still blocked inside cap.read(), release from
        # here so nvargus-daemon does not keep the CSI camera locked.
        with self._cap_lock:
            cap = self._cap
        if cap is not None:
            self._release_cap(cap)
            for t in list(self._threads):
                if t is not threading.current_thread() and t.is_alive():
                    t.join(1.0)
        self.camera_ok = False

    def cameras(self):
        """The cameras to choose from, and the one in use: {cameras, camera}"""
        found = usb_cameras()
        self.choice = same_camera(self.choice, found)
        csi = self.csi_seen or self.choice == "csi" or has_csi()
        out = ([{"id": "csi", "name": "Built-in camera"}] if csi else []) + [{"id": c["id"], "name": c["name"]} for c in found]
        now = self.choice or (self.camera_source if self.camera_ok else None)
        if self.choice and self.choice not in [c["id"] for c in out]:
            out.append({"id": self.choice, "name": (self.choice_name or "USB camera") + " (not connected)"})
        return {"cameras": out, "camera": now}

    def choose(self, camera):
        """Switch to one of cameras(), now and after a restart."""
        found = [c for c in self.cameras()["cameras"] if c["id"] == camera]
        if not found:
            return {"ok": False, "error": "That camera is not connected."}
        if camera != self.choice:
            self.choice, self.choice_name = camera, found[0]["name"]
            for other in (self.second, self.third):
                if other is not None:
                    other.let_go(camera)
            self._switch = True
            self._wake.set()
        try:
            with open(CHOICE_PATH + ".tmp", "w") as f:
                json.dump({"id": self.choice, "name": self.choice_name, "csi": self.csi_seen}, f)
            os.replace(CHOICE_PATH + ".tmp", CHOICE_PATH)
        except (OSError, IOError) as e:
            return {"ok": False, "error": "Switched, but not remembered for the next start: %s" % e}
        return {"ok": True}

    def _open_camera(self):
        """(capture, id, first frame). The chosen camera only, or without a choice the first that works."""
        found = usb_cameras()
        choice = self.choice = same_camera(self.choice, found)
        if choice and choice != "csi":
            found = [c for c in found if c["id"] == choice]
            if not found:
                self.camera_error = "%s is not connected" % (self.choice_name or "The USB camera")
                return None, None, None
        elif choice == "csi":
            found = []
        elif not found and not has_csi():
            found = [{"id": "v4l2", "device": 0}]
        # Nobody has chosen: the one of last time, whatever number it has now, and a RealSense last
        found = sorted(found, key=lambda c: (c["id"] != self.last, bool(c.get("model"))))
        self.camera_error = ""
        if choice is None and self.last and any(c.get("model") and c["id"] != self.last for c in found):
            found = [c for c in found if not c.get("model") or c["id"] == self.last]      # that one sits elsewhere on him and looks elsewhere
            if not found:
                self.camera_error = "The %s is not connected" % __import__("simulator").called("front")
        if choice in (None, "csi"):
            got = self._try_camera("csi", "CSI")
            if got[0] is not None:
                return got
        for c in found:
            got = self._try_camera(c["id"], "USB camera", c["device"])
            if got[0] is not None:
                if choice is None and c["id"] != "v4l2" and c["id"] != self.last:
                    self.last = c["id"]
                    try:
                        with open(LAST_PATH + ".tmp", "w") as f:
                            json.dump({"id": self.last}, f)
                        os.replace(LAST_PATH + ".tmp", LAST_PATH)
                    except (OSError, IOError):
                        pass
                return got
        return None, None, None

    def _try_camera(self, camera, label, device=None):
        cap, frame, why = open_camera(label, device)
        if cap is None:
            self.camera_error = (self.camera_error + ", " if self.camera_error else "") + why
            return None, None, None
        return cap, camera, frame

    def _no_picture(self):
        """Never show or use an old frame as if it were live."""
        self.camera_ok = False
        self.capture_fps = 0.0
        with self.lock:
            self.latest_frame = None
            self.detections = []

    def fresh_frame(self):
        """Shot as it came from the camera, or None. Never an old one. Not to be written to."""
        with self.lock:
            return Shot(self.frame_seq, self.latest_frame, self.frame_at, self.frame_off) if self.latest_frame is not None and time.monotonic() - self.frame_at < FRESH_S else None

    def _capture_loop(self):
        """Whatever goes wrong with the camera, try again."""
        while self.running:
            try:
                self._capture()
                return
            except Exception as e:
                print("[camera] stopped by an error, starting it again: %s" % e)
                self._release_cap(self._cap)
                self._no_picture()
                self.camera_error = "The camera stopped: %s. Starting it again..." % str(e)[:120]
                self._wake.wait(1.0)
                self._wake.clear()

    def _capture(self):
        try:
            import cv2
        except Exception as e:
            self.camera_error = "cv2 import failed: %s" % e
            self.detector_status = self.detector_status
            return
        cap = None
        bad = restarts = 0
        last_t = time.time()
        frames = 0
        while self.running:
            if self._switch:
                self._release_cap(cap)
                cap = None
                self._no_picture()
            if rest.asleep():
                if cap is not None:
                    self._release_cap(cap)
                    cap = None
                self._no_picture()
                self.camera_error = rest.NOTE
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            if cap is None:
                self._switch = False
                self._wake.clear()
                if not self.running:
                    break
                cap, source, frame = self._open_camera()
                at, off = time.monotonic() - LATE_S, 0.06
                if cap is None:
                    self._no_picture()
                    if not self.camera_error:
                        self.camera_error = "camera not available"
                    self._wake.wait(2.0)
                    continue
                if not self.running:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    break
                with self._cap_lock:
                    self._cap = cap
                self.camera_source = source
                self.csi_seen = self.csi_seen or source == "csi"
                bad = 0
            else:
                frame, at, off = read_picture(cap)
                if frame is None:
                    self.camera_ok = False
                    self.camera_error = "camera read failed; reopening"
                    self._release_cap(cap)
                    cap = None
                    self._wake.wait(0.5)
                    continue
            if garbled(frame):          # never shown, and nothing is learned from it
                rs_reset.saw_color(self.camera_source)    # it came, though broken
                bad += 1
                self._no_picture()
                self.camera_error = "The camera sent a garbled picture. Restarting it..."
                if bad >= 3:
                    restarts += 1
                    print("[camera] garbled picture, restarting the camera (%d)" % restarts)
                    self._release_cap(cap)
                    cap = None
                    self._wake.wait(GARBLED_CLOSED_S if restarts <= 5 else 10.0)
                continue
            bad = restarts = 0
            rs_reset.saw_color(self.camera_source)    # the main view may be the RealSense that looks ahead
            self.camera_ok = True
            self.camera_error = ""
            frames += 1
            now = time.time()
            if now - last_t >= 1.0:
                self.capture_fps = frames / (now - last_t)
                frames = 0
                last_t = now
            with self.lock:
                self.latest_frame, self.frame_at, self.frame_off = frame, at, off
                self.frame_seq += 1
                self.film.add(Shot(self.frame_seq, frame, at, off))
        self._release_cap(cap)
        self.camera_ok = False

    def show_faces(self, marks):
        self.faces = (time.monotonic(), marks)

    def _draw(self, frame, dets):
        import cv2
        img = frame.copy()
        draw_faces(img, self.faces)
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (80, 220, 80), 2)
            text = "%s %.2f" % (d["label"], d["confidence"])
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(0, y1 - th - 4)
            cv2.rectangle(img, (x1, ty), (x1 + tw + 4, ty + th + 4), (80, 220, 80), -1)
            cv2.putText(img, text, (x1 + 2, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        fps = "cam %.1f fps" % self.capture_fps
        if self.detector_ok:
            fps += "  det %.1f fps" % self.detect_fps
        cv2.putText(img, fps, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, fps, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _detect_loop(self):
        detector = None
        if not os.path.isfile(self.engine_path):
            self.detector_ok = False
            self.detector_status = NO_ENGINE_MSG
        else:
            try:
                detector = TrtDetector(self.engine_path)
                self.detector_ok = True
                self.detector_status = "ok"
            except Exception as e:
                detector = None
                self.detector_ok = False
                self.detector_status = "detector failed to load: %s" % e
        if detector is None:
            return
        last_seq_seen = -1
        count = 0
        t0 = time.time()
        while self.running:
            if motion_priority.held():
                time.sleep(0.1)
                continue
            with self.lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()
                seq = self.frame_seq
            if frame is None or seq == last_seq_seen:
                time.sleep(0.02)
                continue
            last_seq_seen = seq
            try:
                dets = detector.detect(frame)
            except Exception as e:
                self.detector_ok = False
                self.detector_status = "detector error: %s" % e
                time.sleep(1.0)
                continue
            with self.lock:
                self.detections = dets
            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.detect_fps = count / (now - t0)
                count = 0
                t0 = now

    def get_latest_jpeg(self):
        """The newest picture with boxes and names on it, for the page. Made when somebody asks, once for all who look."""
        got = self.fresh_frame()
        if got is None:
            return None
        import cv2
        with self._jpeg_lock:
            if self._jpeg[0] != got[0]:
                with self.lock:
                    dets = list(self.detections)
                ok, jpg = cv2.imencode(".jpg", self._draw(got[1], dets), [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if not ok:
                    return None
                self._jpeg = got[0], jpg.tobytes()
            return self._jpeg[1]

    def pair(self, extra, after=0.0, width=640, quality=70, wait=0.4, names=True):
        """The picture of another camera ("second" or "third") and the main one from the same moment, for the page that shows both: told apart, one of them
        would turn before the other. {"at", "apart", "sizes"} as JSON with its length before it in 4 bytes, then both JPEGs. Waits until there is one that was
        taken after that moment. None: one of the two gives nothing."""
        import cv2
        cam, end = getattr(self, extra, None), time.monotonic() + wait
        if cam is None:
            return None
        while True:
            top, main = together((cam, self), (cam.frame(), self.fresh_frame()))
            if top is None or main is None:
                return None
            if top.at > after + 0.001 or time.monotonic() > end:
                break
            time.sleep(0.01)
        key = extra, top[0], main[0], width, names
        had = self._pair
        if had[0] == key:
            return had[1]
        img = top[1]
        if names and cam.faces[1]:
            img = img.copy()
            draw_faces(img, cam.faces)
        with self.lock:
            dets = list(self.detections)
        below = small_jpeg(self._draw(main[1], dets) if names else main[1], width, quality)
        above = small_jpeg(img, width, quality)
        if above is None or below is None:
            return None
        head = json.dumps({"at": round(top.at, 4), "apart": round(main.at - top.at, 3), "sizes": [len(above), len(below)]}).encode("ascii")
        out = len(head).to_bytes(4, "little") + head + above + below
        self._pair = key, out
        return out

    def same_moment(self, which, key):
        """The Shot of a camera ("" the main one, "second", "third") from the moment that belongs to key: whoever asks for each camera by itself, with the same
        key, gets pictures that belong together."""
        cams = [("", self)] + [(k, getattr(self, k)) for k in ("second", "third") if getattr(self, k) is not None]
        newest = [c.frame() if k else c.fresh_frame() for k, c in cams]
        for _, c in cams:
            c.film.want()
        with self._jpeg_lock:
            if key not in self._moments:
                live = [s.at for s in newest if s is not None]
                self._moments = dict(list(self._moments.items())[-7:])
                self._moments[key] = min(live) if live else 0.0
            at = self._moments[key]
        return next((c.film.near(at, s) for (k, c), s in zip(cams, newest) if k == which), None)

    def get_latest_raw_jpeg(self, max_width=512, quality=80):
        """Return a clean, resized JPEG of the newest raw camera frame for VLM input."""
        got = self.fresh_frame()
        return dated(small_jpeg(got[1], max_width, quality), got) if got else None

    def get_latest_detections(self):
        with self.lock:
            dets = list(self.detections)
        return {
            "detections": dets,
            "status": self.detector_status if self.camera_ok or self.detector_ok else (self.camera_error or self.detector_status),
            "yolo_enabled": self.yolo_enabled,
            "detector_ok": self.detector_ok,
            "camera_ok": self.camera_ok,
            "camera_source": self.camera_source,
            "camera_fps": round(self.capture_fps, 1),
            "detect_fps": round(self.detect_fps, 1),
        }

    def placeholder_jpeg(self):
        try:
            import cv2
            import numpy as np
        except Exception:
            return None
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = self.camera_error or "Waiting for camera..."
        cv2.putText(img, msg[:60], (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img)
        return jpg.tobytes() if ok else None


class SecondCamera(object):
    """Every picture but the main one: a camera that the main view does not use, usually looking backward.
    It only opens what the main view leaves free, and lets go when the main view wants it."""

    PATH, NAME, LABEL, SKIP, POINTS = SECOND_PATH, "second-camera", "Second camera", 0, ("", "back")
    START = {"camera": "auto", "points": "back", "flip": False}     # points: "back", as on the tray of the TX1, or "" for elsewhere

    def __init__(self, main):
        self.main = main
        self.lock = threading.Lock()
        self.latest_frame, self.frame_seq, self.film = None, 0, Film()
        self.camera, self.error, self.at, self.off = None, "", 0.0, 0.0       # at: when the picture was taken
        self.faces = (0.0, [])
        self._quit, self._wake, self._let_go = threading.Event(), threading.Event(), threading.Event()
        self._busy, self._refused = threading.Lock(), {}
        self._thread = None
        self._born = None
        self.set = dict(self.START)
        try:
            got = json.loads(_sys_text(self.PATH) or "{}")
            self.set.update((k, got[k]) for k in self.set if k in got and type(got[k]) is type(self.set[k]))
        except (ValueError, TypeError):
            pass

    def start(self):
        self._thread = threading.Thread(target=self._run, name=self.NAME)
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._quit.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(3.0)

    def change(self, data):
        """{"camera": id, "auto" or "off", "points": "" | "back", "flip": bool}. None or what is wrong."""
        new = dict(self.set)
        if "camera" in data:
            if data["camera"] not in ["auto", "off"] + [c["id"] for c in self.main.cameras()["cameras"]]:
                return "That camera is not connected."
            new["camera"] = data["camera"]
        if "points" in data:
            if data["points"] not in self.POINTS:
                return "Unknown direction."
            new["points"] = data["points"]
        if "flip" in data:
            new["flip"] = data["flip"] is True
        self.set = new
        self._refused.clear()
        self._wake.set()
        try:
            with open(self.PATH + ".tmp", "w") as f:
                json.dump(new, f)
            os.replace(self.PATH + ".tmp", self.PATH)
        except (OSError, IOError) as e:
            return "Changed, but not remembered for the next start: %s" % e
        return None

    def state(self):
        live = self.frame() is not None
        name = [c["name"] for c in self.main.cameras()["cameras"] if c["id"] == self.camera]
        return dict(self.set, live=live, using=self.camera if live else None, name=name[0] if live and name else "", error=self.error)

    def _others(self):
        """What is kept for the other extra camera: the third one has only what somebody chose for it."""
        third = self.main.third
        return [third.set["camera"]] if third is not None else []

    def _wanted(self):
        """The camera to use now, or None."""
        main = self.main
        if self.set["camera"] == "off" or not main.running or rest.asleep():
            return None
        if main.choice is None and not main.camera_ok:
            return None                 # the main view is still looking for one, it comes first
        found = usb_cameras()
        self.set["camera"] = same_camera(self.set["camera"], found)
        taken = [same_camera(c, found) for c in [main.choice or main.camera_source] + self._others()]
        ids = [c["id"] for c in found if self.set["camera"] != "auto" or not c.get("model")] + (["csi"] if main.csi_seen or has_csi() else [])      # a RealSense is there for a purpose, so somebody says for what
        if self.set["camera"] != "auto":
            ids = [c for c in ids if c == self.set["camera"]]
        now = time.monotonic()
        ids = sorted((c for c in ids if c not in taken and self._refused.get(c, 0) < now), key=lambda c: c != "csi")
        return self.camera if self.camera in ids else ids[0] if ids else None

    def let_go(self, camera):
        """The main view is about to open this one."""
        if self.camera == camera and self._thread is not None:
            self._let_go.clear()
            self._wake.set()
            self._let_go.wait(3.0)

    def _run(self):
        cap, bad = None, 0
        try:
            while not self._quit.is_set():
                want = self._wanted()
                if cap is not None and (want != self.camera or self._born is not None and rs_reset.wants_reopen(self._born)):
                    cap.release()
                    cap = None
                    self._nothing()
                self._let_go.set()
                if cap is None:
                    if want is not None:
                        device = [c["device"] for c in usb_cameras() if c["id"] == want]
                        got, frame, self.error = open_camera(self.LABEL, device[0] if device else None) if device or want == "csi" else (None, None, "")
                        at, off = time.monotonic() - LATE_S, 0.06
                        if got is None:
                            self._refused[want] = time.monotonic() + SECOND_RETRY_S
                        else:
                            cap, self.camera = got, want
                            self._born = rs_reset.opened("color") if self._is_front(want) else None
                    if cap is None:
                        self._wake.wait(2.0)
                        self._wake.clear()
                        continue
                else:
                    # To unpack a picture is the work, and not every one is needed. While somebody watches it beside another one, a few more
                    frame, at, off = read_picture(cap, min(1, self.SKIP) if self.film.wanted() else self.SKIP)
                    if frame is None:
                        cap.release()
                        cap = None
                        self._refused[self.camera] = time.monotonic() + 2.0
                        self._nothing()
                        continue
                if garbled(frame):          # the main view restarts a camera for this; here a pause does
                    rs_reset.saw_color(self.camera)
                    bad += 1
                    if bad >= 3:
                        bad = 0
                        cap.release()
                        cap = None
                        self._refused[self.camera] = time.monotonic() + GARBLED_CLOSED_S
                        self._nothing()
                    continue
                bad = 0
                rs_reset.saw_color(self.camera)
                if self.set["flip"]:
                    frame = frame[::-1, ::-1].copy()
                with self.lock:
                    self.latest_frame, self.at, self.off = frame, at, off
                    self.frame_seq += 1
                    self.film.add(Shot(self.frame_seq, frame, at, off))
        except Exception as e:
            self.error = "%s: %s" % (self.LABEL, e)
            print("[camera] %s" % self.error)
        finally:
            if cap is not None:
                cap.release()
            self._nothing()
            self._let_go.set()

    def _is_front(self, camera):
        """Whether this is the RealSense that looks ahead: its color picture is the front camera's."""
        return self.NAME == "third-camera" and any(c["id"] == camera and c.get("model") for c in usb_cameras())

    def _nothing(self):
        if getattr(self, "_born", None) is not None:
            rs_reset.closed("color")
            self._born = None
        self.camera = None
        with self.lock:
            self.latest_frame = None

    def frame(self):
        """Shot, or None. Never an old one."""
        with self.lock:
            return Shot(self.frame_seq, self.latest_frame, self.at, self.off) if self.latest_frame is not None and time.monotonic() - self.at < 2.0 else None

    def behind(self):
        """The same, but only if it is known to look backward."""
        return self.frame() if self.set["points"] == "back" else None

    def face_frame(self):
        """The same, with where it looks, for faces.py."""
        got = self.frame()
        return got + (self.set["points"] or "second",) if got else None

    def show_faces(self, marks):
        self.faces = (time.monotonic(), marks)

    def jpeg(self, max_width=512, quality=80, names=False):
        """names: write who it is on the picture. For people only, never for a model."""
        got = self.frame()
        if not got:
            return None
        img = got[1]
        if names and self.faces[1]:
            img = img.copy()
            draw_faces(img, self.faces)
        return dated(small_jpeg(img, max_width, quality), got)


class ThirdCamera(SecondCamera):
    """The one that looks up in front of him, at faces. There is none until somebody adds it, see sensors.py.
    Only a RealSense beside another front camera is taken for it unasked, as long as nobody has decided anything about this one."""
    PATH, NAME, LABEL, SKIP, POINTS = THIRD_PATH, "third-camera", "Front camera", 2, ("up",)
    START = {"camera": "off", "points": "up", "flip": False}

    def _others(self):
        return []

    def _wanted(self):
        if self.set["camera"] == "off" and not os.path.exists(self.PATH) and self.main.camera_ok:
            found, second = usb_cameras(), self.main.second
            front = same_camera(self.main.choice or self.main.camera_source, found)
            free = [c["id"] for c in found if c.get("model") and c["id"] != front and (second is None or c["id"] not in (second.camera, second.set["camera"]))]
            if front and free:
                self.change({"camera": free[0]})
        return SecondCamera._wanted(self)


def unused():
    """[(id, name)] of the cameras that are connected and do nothing yet, for the page."""
    if _VISION is None:
        return []
    used = [_VISION.choice or _VISION.camera_source] + [c.camera or c.set["camera"] for c in (_VISION.second, _VISION.third) if c is not None]
    return [{"id": c["id"], "name": c["name"]} for c in usb_cameras() if c["id"] not in used]


_VISION = _SECOND = _THIRD = None


def get_third():
    global _THIRD
    if _THIRD is None:
        _THIRD = get_vision().third = ThirdCamera(get_vision())
    return _THIRD


def get_second():
    global _SECOND
    if _SECOND is None:
        _SECOND = get_vision().second = SecondCamera(get_vision())
    return _SECOND


def get_vision():
    global _VISION
    if _VISION is None:
        _VISION = VisionSystem()
    return _VISION
