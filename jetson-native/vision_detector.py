#!/usr/bin/env python3
"""
Single-owner CSI camera reader + TensorRT GPU object detector for Jetson TX1.

- Camera: one background thread owns nvarguscamerasrc through OpenCV GStreamer,
  falling back to /dev/video0 (V4L2). A second thread runs detection on the
  newest frame so the MJPEG stream stays smooth even if inference is slower.
- TensorRT 8.2 Python API, CUDA memory via ctypes on libcudart (no pycuda).
- If ~/ssd-weights/vision/detector.engine is missing or fails to load, the
  camera stream still runs and status explains how to build the engine.

Python 3.6 compatible.
"""
import os
import time
import threading

import motion_priority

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

class VisionSystem(object):
    def __init__(self, engine_path=ENGINE_PATH):
        self.engine_path = engine_path
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_jpeg = None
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

    def start(self):
        self.running = True
        t1 = threading.Thread(target=self._capture_loop)
        t1.daemon = True
        t1.start()
        threads = [t1]
        if self.yolo_enabled:
            t2 = threading.Thread(target=self._detect_loop)
            t2.daemon = True
            t2.start()
            threads.append(t2)
        else:
            self.detector_ok = False
            self.detector_status = "YOLO disabled (VLM vision mode)"
        self._threads = threads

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

    def _open_camera(self):
        import cv2
        cap = None
        try:
            cap = cv2.VideoCapture(CSI_PIPELINE, cv2.CAP_GSTREAMER)
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap, "csi", frame
            if cap is not None:
                cap.release()
        except Exception as e:
            self.camera_error = "CSI: %s" % e
        try:
            cap = cv2.VideoCapture(0)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap, "v4l2", frame
            if cap is not None:
                cap.release()
        except Exception as e:
            self.camera_error = (self.camera_error + " " if self.camera_error else "") + "V4L2: %s" % e
        return None, None, None

    def _capture_loop(self):
        try:
            import cv2
        except Exception as e:
            self.camera_error = "cv2 import failed: %s" % e
            self.detector_status = self.detector_status
            return
        cap = None
        last_t = time.time()
        frames = 0
        while self.running:
            if cap is None:
                cap, source, frame = self._open_camera()
                if cap is None:
                    self.camera_ok = False
                    if not self.camera_error:
                        self.camera_error = "camera not available"
                    self._stop_evt.wait(2.0)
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
                self.camera_ok = True
                self.camera_error = ""
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.camera_ok = False
                    self.camera_error = "camera read failed; reopening"
                    self._release_cap(cap)
                    cap = None
                    self._stop_evt.wait(0.5)
                    continue
            frames += 1
            now = time.time()
            if now - last_t >= 1.0:
                self.capture_fps = frames / (now - last_t)
                frames = 0
                last_t = now
            with self.lock:
                self.latest_frame = frame
                dets = list(self.detections)
                seq = self.frame_seq + 1
            annotated = self._draw(frame, dets)
            ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self.lock:
                    self.latest_jpeg = jpg.tobytes()
                    self.frame_seq = seq
        self._release_cap(cap)
        self.camera_ok = False

    def _draw(self, frame, dets):
        import cv2
        img = frame.copy()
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
        with self.lock:
            return self.latest_jpeg

    def get_latest_raw_jpeg(self, max_width=512, quality=80):
        """Return a clean, resized JPEG of the newest raw camera frame for VLM input."""
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            return None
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


_VISION = None


def get_vision():
    global _VISION
    if _VISION is None:
        _VISION = VisionSystem()
    return _VISION
