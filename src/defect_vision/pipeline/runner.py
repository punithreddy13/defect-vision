"""The camera side: camera -> OpenCV -> detector -> part lookup -> JSON -> FastAPI.

Run one per camera:  python -m defect_vision.pipeline --source rtsp://camera-01/stream1"""

import argparse
import base64
import logging
import time
from datetime import datetime, timezone

import cv2
import httpx
import numpy as np

from ..config import Settings, get_settings
from ..detection import Detection, make_detector
from ..ingest.camera import CameraStream
from ..ingest.identify import VehicleIdentifier
from ..ingest.zones import ZoneMap

log = logging.getLogger("pipeline")


def snapshot(frame: np.ndarray, det: Detection, pad: float = 0.5, max_side: int = 640) -> bytes:
    """A JPEG of the defect with some surroundings and a box drawn on it, small enough to send quickly."""
    height, width = frame.shape[:2]
    px, py = int(det.w * pad), int(det.h * pad)
    x0, y0 = max(0, det.x - px), max(0, det.y - py)
    x1, y1 = min(width, det.x + det.w + px), min(height, det.y + det.h + py)
    crop = frame[y0:y1, x0:x1].copy()
    cv2.rectangle(crop, (det.x - x0, det.y - y0), (det.x - x0 + det.w, det.y - y0 + det.h), (0, 0, 255), 2)
    scale = max_side / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buffer.tobytes() if ok else b""


class DefectClient:
    """Posts defects to the API, retrying when the API is briefly unreachable or overloaded."""

    def __init__(self, api_url: str, timeout: float = 5.0, attempts: int = 3):
        self._client = httpx.Client(base_url=api_url, timeout=timeout)
        self._attempts = attempts

    def send(self, payload: dict) -> dict | None:
        for attempt in range(1, self._attempts + 1):
            try:
                response = self._client.post("/defects", json=payload)
                if response.status_code < 500:
                    if response.is_error:  # 4xx: our request was wrong, retrying will not help
                        log.warning("API rejected defect: %s %s", response.status_code, response.text[:200])
                        return None
                    return response.json()
                problem = f"HTTP {response.status_code}"
            except httpx.HTTPError as e:
                problem = str(e) or type(e).__name__
            log.warning("Sending defect failed (%s), attempt %d of %d", problem, attempt, self._attempts)
            if attempt < self._attempts:
                time.sleep(min(2 ** attempt, 10))
        log.error("Gave up on defect for vehicle %s: %s on %s", payload["vehicle_id"], payload["defect_type"],
                  payload["part"])
        return None


def run(settings: Settings, source: str, fixed_vehicle: str | None = None, max_frames: int | None = None) -> None:
    detector = make_detector(settings)
    zones = ZoneMap.load(settings.zones_file)
    identifier = VehicleIdentifier()
    client = DefectClient(settings.api_url)
    stream = CameraStream(source).start()
    interval = 1.0 / settings.process_fps if settings.process_fps > 0 else 0
    last_seq, processed = 0, 0
    log.info("Watching %s for station %s (%d part zones)", source, settings.station_id, len(zones.zones))
    try:
        while max_frames is None or processed < max_frames:
            seq, frame = stream.read()
            if frame is None or seq == last_seq:
                if stream.ended:
                    break
                time.sleep(0.02)
                continue
            last_seq, processed = seq, processed + 1
            started = time.monotonic()

            vehicle_id = fixed_vehicle or identifier.update(frame)
            for det in detector.detect(frame):
                if det.confidence < settings.min_confidence:
                    continue
                part = zones.part_for(det.x, det.y, det.w, det.h, frame.shape)
                if part is None:  # inside an ignore region
                    continue
                result = client.send({
                    "station_id": settings.station_id,
                    "camera_id": settings.camera_id,
                    "vehicle_id": vehicle_id,
                    "part": part,
                    "defect_type": det.label,
                    "confidence": det.confidence,
                    "bbox": {"x": det.x, "y": det.y, "w": det.w, "h": det.h},
                    "detected_at": datetime.now(timezone.utc).isoformat(),
                    "image_b64": base64.b64encode(snapshot(frame, det)).decode(),
                })
                if result and not result["duplicate"]:
                    log.info("Reported %s on %s, vehicle %s (%s)", det.label, part, vehicle_id, result["severity"])

            time.sleep(max(0.0, interval - (time.monotonic() - started)))  # hold the processing rate
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Watch a camera and report defects to the API.")
    parser.add_argument("--source", help="rtsp:// URL, video file or webcam index (default: CAMERA_SOURCE)")
    parser.add_argument("--vehicle-id", help="use this VIN instead of reading QR tags (for testing)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is too much at frame rate
    settings = get_settings()
    run(settings, args.source or settings.camera_source, args.vehicle_id, args.max_frames)


if __name__ == "__main__":
    main()
