import json

import cv2
import numpy as np

from defect_vision.detection.classic import ReferenceDiffDetector
from defect_vision.ingest.identify import VehicleIdentifier
from defect_vision.ingest.zones import ZoneMap
from defect_vision.pipeline.runner import snapshot


def panel() -> np.ndarray:
    gradient = np.tile(np.linspace(90, 200, 640, dtype=np.uint8), (480, 1))
    return cv2.merge([gradient, gradient, gradient])


def test_identical_frame_has_no_defects():
    assert ReferenceDiffDetector(panel()).detect(panel()) == []


def test_dent_shows_up_where_it_is():
    frame = panel()
    cv2.circle(frame, (400, 300), 25, (20, 20, 20), -1)
    detections = ReferenceDiffDetector(panel()).detect(frame)
    assert len(detections) == 1
    d = detections[0]
    assert d.label == "surface_anomaly" and d.confidence > 0.5
    assert d.x <= 400 <= d.x + d.w and d.y <= 300 <= d.y + d.h


def test_detector_handles_a_different_resolution():
    frame = panel()
    cv2.circle(frame, (400, 300), 25, (20, 20, 20), -1)
    big = cv2.resize(frame, (1280, 960))
    d = ReferenceDiffDetector(panel()).detect(big)[0]
    assert d.x <= 800 <= d.x + d.w and d.y <= 600 <= d.y + d.h


def test_zones_map_boxes_to_parts_and_scale(tmp_path):
    path = tmp_path / "zones.json"
    zones = [{"part": "hood", "x": 0, "y": 0, "w": 640, "h": 360}]
    path.write_text(json.dumps({"frame_size": [1280, 720], "zones": zones}))
    zones = ZoneMap.load(str(path))
    assert zones.part_for(100, 100, 20, 20, (720, 1280, 3)) == "hood"
    assert zones.part_for(100, 100, 20, 20, (360, 640, 3)) == "hood"   # half-resolution camera
    assert zones.part_for(1000, 600, 20, 20, (720, 1280, 3)) == "unmapped"
    assert ZoneMap.load(str(tmp_path / "missing.json")).zones == []


def test_ignore_regions_drop_detections(tmp_path):
    path = tmp_path / "zones.json"
    path.write_text(json.dumps({"zones": [{"part": "hood", "x": 0, "y": 0, "w": 640, "h": 360}],
                                "ignore": [{"name": "vin_tag", "x": 500, "y": 0, "w": 140, "h": 140}]}))
    zones = ZoneMap.load(str(path))
    assert zones.part_for(550, 50, 20, 20, (360, 640, 3)) is None
    assert zones.part_for(100, 100, 20, 20, (360, 640, 3)) == "hood"


def test_vin_read_from_qr_tag():
    encoder = cv2.QRCodeEncoder.create()
    tag = cv2.resize(encoder.encode("1FTEW1EP5NKD12345"), (240, 240), interpolation=cv2.INTER_NEAREST)
    frame = np.full((480, 640, 3), 255, np.uint8)
    frame[100:340, 200:440] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
    identifier = VehicleIdentifier()
    assert identifier.update(frame) == "1FTEW1EP5NKD12345"
    assert identifier.update(np.full((480, 640, 3), 255, np.uint8)) == "1FTEW1EP5NKD12345"  # tag out of view


def test_snapshot_is_a_jpeg():
    from defect_vision.detection import Detection

    data = snapshot(panel(), Detection("dent", 0.9, 380, 280, 40, 40))
    assert data[:2] == b"\xff\xd8"
