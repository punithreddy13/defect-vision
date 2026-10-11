"""Sends a made-up defect to the API, so you can watch the alert arrive without a camera.

    python scripts/send_sample_defect.py
    python scripts/send_sample_defect.py --type crack --part brake_caliper   # a critical one
"""

import argparse
import base64
import random

import cv2
import httpx
import numpy as np


def fake_photo(defect_type: str) -> bytes:
    image = np.full((360, 480, 3), (172, 160, 148), np.uint8)  # grey-blue painted panel
    cv2.GaussianBlur(image, (0, 0), 3, dst=image)
    if defect_type == "scratch":
        cv2.line(image, (90, 250), (390, 140), (225, 225, 225), 2)
    elif defect_type == "crack":
        points = np.array([[150, 120], [190, 170], [175, 210], [240, 260], [300, 300]], np.int32)
        cv2.polylines(image, [points], False, (40, 40, 40), 2)
    else:
        cv2.circle(image, (240, 180), 45, (120, 112, 104), -1)
    cv2.rectangle(image, (70, 100), (410, 320), (0, 0, 255), 2)
    return cv2.imencode(".jpg", image)[1].tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--station", default="STATION-01")
    parser.add_argument("--vehicle", default=f"1FTSAMPLE{random.randint(10000000, 99999999)}")
    parser.add_argument("--part", default="front_bumper")
    parser.add_argument("--type", default="dent", help="scratch, dent, crack, paint_run, missing_part...")
    parser.add_argument("--confidence", type=float, default=0.91)
    args = parser.parse_args()

    payload = {
        "station_id": args.station, "camera_id": "CAM-01", "vehicle_id": args.vehicle, "part": args.part,
        "defect_type": args.type, "confidence": args.confidence, "bbox": {"x": 70, "y": 100, "w": 340, "h": 220},
        "image_b64": base64.b64encode(fake_photo(args.type)).decode(),
    }
    response = httpx.post(f"{args.api}/defects", json=payload, timeout=10)
    print(response.status_code, response.json())


if __name__ == "__main__":
    main()
