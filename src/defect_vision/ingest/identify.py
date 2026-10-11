"""Which vehicle is in front of the camera. Here: a QR tag carrying the VIN, read with OpenCV's built-in
QR detector. Many lines get this from the MES or PLC instead; swap this class out if yours does."""

import cv2
import numpy as np


class VehicleIdentifier:
    def __init__(self, fallback: str = "UNKNOWN"):
        self._qr = cv2.QRCodeDetector()
        self.current = fallback

    def update(self, frame: np.ndarray) -> str:
        """Returns the VIN on the tag in this frame, or the last one seen if the tag is not visible."""
        text, _, _ = self._qr.detectAndDecode(frame)
        if text and text.strip():
            self.current = text.strip()[:64]
        return self.current
