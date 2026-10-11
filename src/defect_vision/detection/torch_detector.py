"""A trained PyTorch detector: torchvision's Faster R-CNN with one class per defect type.

Train it on labelled images from your own line (boxes around scratches, dents, cracks...), save the weights
with torch.save(model.state_dict(), "defects.pt"), and point MODEL_PATH at that file. MODEL_LABELS must list
the classes in the same order as during training."""

import cv2
import numpy as np

from .base import Detection


class TorchDetector:
    def __init__(self, model_path: str, labels: list[str], score_threshold: float = 0.5, device: str | None = None):
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

        self._torch = torch
        self.labels = labels
        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=len(labels) + 1)
        model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model = model.eval().to(self.device)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        torch = self._torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        with torch.inference_mode():
            output = self.model([tensor])[0]
        detections = []
        for box, label, score in zip(output["boxes"], output["labels"], output["scores"], strict=True):
            if score < self.score_threshold:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.tolist())
            name = self.labels[int(label) - 1] if 0 < int(label) <= len(self.labels) else "unknown"
            detections.append(Detection(name, round(float(score), 3), x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
        return detections
