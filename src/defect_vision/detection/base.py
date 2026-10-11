from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x: int
    y: int
    w: int
    h: int


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def make_detector(settings) -> Detector:
    if settings.detector == "torch":
        if not settings.model_path:
            raise ValueError("DETECTOR=torch needs MODEL_PATH (trained weights)")
        from .torch_detector import TorchDetector

        return TorchDetector(settings.model_path, settings.labels, settings.min_confidence)
    if not settings.reference_image:
        raise ValueError("DETECTOR=classic needs REFERENCE_IMAGE: a photo of a defect-free vehicle from this camera")
    from .classic import ReferenceDiffDetector

    return ReferenceDiffDetector.from_file(settings.reference_image)
