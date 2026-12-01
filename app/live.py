"""
Live inference endpoints for the new frontend.

This module is purely additive: it does not modify the trained model or the
original PredictionPipeline / /predict route. It loads the same weights
(model/best.pt) and applies the same decision rule (probs[1] >= 0.5 -> smoking),
but additionally exposes the confidence scores, and adds support for
server-side RTSP / network streams (browsers cannot open RTSP directly).
"""
import base64
import os
import threading
import time

import cv2
import numpy as np
import ultralytics
from flask import Blueprint, Response, jsonify, request

live = Blueprint("live", __name__)

MODEL_PATH = os.path.join("model", "best.pt")
_model = None
_model_lock = threading.Lock()


def get_model():
    global _model
    with _model_lock:
        if _model is None:
            _model = ultralytics.YOLO(MODEL_PATH)
        return _model


def classify(image_rgb):
    """Run the classifier on an RGB numpy array, return label + confidences."""
    model = get_model()
    start = time.perf_counter()
    with _model_lock:
        result = model(image_rgb, verbose=False)
    elapsed_ms = (time.perf_counter() - start) * 1000

    probs = result[0].probs.data.tolist()
    names = result[0].names
    # Same decision rule as app/predict.py
    label = "smoking" if probs[1] >= 0.5 else "not_smoking"
    confidence = probs[1] if label == "smoking" else probs[0]
    return {
        "label": label,
        "confidence": round(float(confidence), 4),
        "probs": {names[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "latency_ms": round(elapsed_ms, 1),
        "timestamp": time.time(),
    }


def _decode_request_image():
    """Accept a multipart file ('image') or JSON {'image': base64 / dataURL}."""
    if "image" in request.files:
        data = request.files["image"].read()
    else:
        payload = request.get_json(silent=True) or {}
        b64 = payload.get("image", "")
        if "," in b64[:100]:
            b64 = b64.split(",", 1)[1]
        data = base64.b64decode(b64) if b64 else b""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@live.route("/api/classify", methods=["POST"])
def api_classify():
    image = _decode_request_image()
    if image is None:
        return jsonify({"error": "No valid image provided"}), 400
    return jsonify(classify(image))


# --------------------------------------------------------------------------
# RTSP / network stream support
# --------------------------------------------------------------------------
class StreamWorker:
    """Reads frames from an RTSP/HTTP/file source and classifies them."""

    def __init__(self, source, interval=0.25):
        self.source = int(source) if str(source).isdigit() else source
        self.interval = interval
        self.frame_jpeg = None
        self.result = None
        self.error = None
        self.fps = 0.0
        self.running = False
        self.connected = False
        self._lock = threading.Lock()
        self._thread = None

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    OPEN_TIMEOUT_MS = 10000
    READ_TIMEOUT_MS = 5000
    FIRST_FRAME_TIMEOUT = 15     # seconds to wait for the first decodable frame
    MAX_RECONNECTS = 5

    def _open(self):
        """Open the source. Network URLs use FFmpeg with short timeouts (works the
        same on macOS, Windows and Linux with the FFmpeg bundled in opencv-python)."""
        if isinstance(self.source, int):
            return cv2.VideoCapture(self.source)
        if self.source.lower().startswith("rtsp"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        return cv2.VideoCapture(
            self.source, cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.OPEN_TIMEOUT_MS,
             cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.READ_TIMEOUT_MS],
        )

    def _run(self):
        self.connected = False
        cap = self._open()
        if not cap.isOpened():
            self.error = ("Could not connect to the stream. Check the IP address, port, "
                          "path and username/password, and that this computer can reach the camera.")
            self.running = False
            return

        # Local video files decode faster than real time; pace them to their fps.
        is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_delay = 1.0 / file_fps if is_file else 0.0

        opened_at = time.time()
        last_infer = 0.0
        frames, fps_t0 = 0, time.time()
        failures = 0
        reconnects = 0
        while self.running:
            if frame_delay:
                time.sleep(frame_delay)
            ok, frame = cap.read()
            if not ok:
                if not self.connected:
                    # Connected, but nothing decodable is coming through.
                    if time.time() - opened_at > self.FIRST_FRAME_TIMEOUT:
                        self.error = (
                            "Connected to the camera, but its video could not be decoded. "
                            "If this is a Hikvision/EZVIZ camera, turn off 'Video Encryption' / "
                            "'Stream Encryption' (Hik-Connect app or camera web page). "
                            "Setting the stream's encoding to H.264 also helps.")
                        break
                    continue
                if is_file:
                    self.error = "Video file finished."
                    break
                failures += 1
                if failures >= 3:
                    # Stream dropped: reconnect, like a typical NVR client.
                    if reconnects >= self.MAX_RECONNECTS:
                        self.error = "Lost connection to the stream and could not reconnect."
                        break
                    reconnects += 1
                    self.error = None
                    cap.release()
                    time.sleep(1)
                    if not self.running:
                        break
                    cap = self._open()
                    failures = 0
                continue
            failures = 0
            reconnects = 0
            self.connected = True

            frames += 1
            now = time.time()
            if now - fps_t0 >= 1.0:
                self.fps = frames / (now - fps_t0)
                frames, fps_t0 = 0, now

            ok_enc, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_enc:
                with self._lock:
                    self.frame_jpeg = jpeg.tobytes()

            if now - last_infer >= self.interval:
                last_infer = now
                try:
                    res = classify(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    with self._lock:
                        self.result = res
                except Exception as exc:  # keep the stream alive
                    self.error = str(exc)

        cap.release()
        self.running = False

    def latest_frame(self):
        with self._lock:
            return self.frame_jpeg

    def status(self):
        with self._lock:
            return {
                "running": self.running,
                "connected": self.connected,
                "error": self.error,
                "fps": round(self.fps, 1),
                "result": self.result,
            }


_worker = None
_worker_lock = threading.Lock()


@live.route("/api/stream/start", methods=["POST"])
def stream_start():
    global _worker
    payload = request.get_json(silent=True) or {}
    url = (payload.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Stream URL is required"}), 400
    interval = max(0.05, float(payload.get("interval", 0.25)))
    get_model()  # warm up before streaming
    with _worker_lock:
        if _worker:
            _worker.stop()
        _worker = StreamWorker(url, interval)
        _worker.start()
    return jsonify({"started": True})


@live.route("/api/stream/stop", methods=["POST"])
def stream_stop():
    global _worker
    with _worker_lock:
        if _worker:
            _worker.stop()
            _worker = None
    return jsonify({"stopped": True})


@live.route("/api/stream/status", methods=["GET"])
def stream_status():
    with _worker_lock:
        worker = _worker
    if worker is None:
        return jsonify({"running": False, "connected": False, "error": None, "fps": 0, "result": None})
    return jsonify(worker.status())


@live.route("/api/stream/feed")
def stream_feed():
    def generate():
        while True:
            with _worker_lock:
                worker = _worker
            if worker is None or (not worker.running and worker.latest_frame() is None):
                break
            frame = worker.latest_frame()
            if frame is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            if not worker.running:
                break
            time.sleep(0.04)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
