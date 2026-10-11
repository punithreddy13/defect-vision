"""Reads frames from an RTSP camera (or a video file, or a webcam) with OpenCV.

A background thread reads as fast as the camera sends and keeps only the newest frame. Detection is slower
than the camera, and without this the stream buffer fills up and you end up inspecting frames from
seconds ago, which on a moving line means the wrong vehicle."""

import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# RTSP over TCP: slower to start than UDP but does not drop packets (smeared frames) on a busy plant network.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class CameraStream:
    def __init__(self, source: str, reconnect_delay: float = 2.0, max_delay: float = 30.0):
        self.source: int | str = int(source) if source.isdigit() else source
        self.is_file = isinstance(self.source, str) and Path(self.source).is_file()
        self._reconnect_delay, self._max_delay = reconnect_delay, max_delay
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self.ended = False

    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def read(self) -> tuple[int, np.ndarray | None]:
        """(frame number, newest frame). The number only changes when a new frame has arrived."""
        with self._lock:
            return self._seq, None if self._frame is None else self._frame.copy()

    def _open(self) -> cv2.VideoCapture | None:
        backend = cv2.CAP_FFMPEG if isinstance(self.source, str) else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.source, backend)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            capture.release()
            return None
        return capture

    def _run(self) -> None:
        delay = self._reconnect_delay
        while not self._stop.is_set():
            capture = self._open()
            if capture is None:
                log.warning("Cannot open camera %s; retrying in %.0fs", self.source, delay)
                self._stop.wait(delay)
                delay = min(delay * 2, self._max_delay)  # back off so a dead camera is not hammered
                continue
            log.info("Camera %s connected", self.source)
            delay = self._reconnect_delay
            frame_gap = 1.0 / (capture.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with self._lock:
                    self._frame, self._seq = frame, self._seq + 1
                if frame_gap:
                    time.sleep(frame_gap)  # play files at real speed, like a live camera
            capture.release()
            if self.is_file:
                self.ended = True
                return
            log.warning("Camera %s dropped; reconnecting", self.source)
