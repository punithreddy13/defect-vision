"""Defect detection with no training data: compare each frame with a known-good ("golden") image.

Anything that differs enough from the golden image becomes a "surface_anomaly". It is the usual first
version on a line, before enough labelled defects exist to train a model. It needs a fixed camera, the
vehicle stopped in the same place, and steady lighting; shadows and reflections will show up as anomalies."""

import cv2
import numpy as np

from .base import Detection


class ReferenceDiffDetector:
    def __init__(self, reference: np.ndarray, threshold: int = 35, min_area: int = 150, blur: int = 5):
        self.threshold, self.min_area, self.blur = threshold, min_area, blur
        self.reference = self._prepare(reference)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    @classmethod
    def from_file(cls, path: str, **kwargs) -> "ReferenceDiffDetector":
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"cannot read reference image {path}")
        return cls(image, **kwargs)

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return cv2.GaussianBlur(gray, (self.blur, self.blur), 0)  # blur away sensor noise

    def detect(self, frame: np.ndarray) -> list[Detection]:
        current = self._prepare(frame)
        ref_h, ref_w = self.reference.shape
        scale_x, scale_y = current.shape[1] / ref_w, current.shape[0] / ref_h
        if current.shape != self.reference.shape:
            current = cv2.resize(current, (ref_w, ref_h))

        diff = cv2.absdiff(self.reference, current)
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)   # drop specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)  # join broken edges of one defect
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            region = mask[y:y + h, x:x + w] > 0
            strength = float(diff[y:y + h, x:x + w][region].mean())  # how different, on average
            confidence = round(min(1.0, strength / (self.threshold * 3)), 3)
            detections.append(Detection("surface_anomaly", confidence, int(x * scale_x), int(y * scale_y),
                                        max(1, int(w * scale_x)), max(1, int(h * scale_y))))
        return sorted(detections, key=lambda d: d.confidence, reverse=True)
