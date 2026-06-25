"""YOLO person detector configuration and model ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from ultralytics import YOLO


@dataclass(frozen=True)
class DetectorSettings:
    weights: str = "yolo11n.pt"
    device: str | int = 0
    image_size: int = 640
    confidence: float = 0.30
    iou_threshold: float = 0.50
    half_precision: bool = True


class YOLOPersonDetector:
    """Owns a YOLO model and the person-only inference settings."""

    PERSON_CLASS_ID = 0

    def __init__(self, settings: DetectorSettings) -> None:
        self.settings = settings
        self.device = self._resolve_device(settings.device)
        self.use_half = bool(settings.half_precision and self.device != "cpu")
        self.model = YOLO(settings.weights)

    @staticmethod
    def _resolve_device(requested: str | int | None) -> str | int:
        if requested in (None, "auto"):
            return 0 if torch.cuda.is_available() else "cpu"
        wants_cuda = isinstance(requested, int) or str(requested).lower() not in {"cpu", "mps"}
        if wants_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or set model.device to cpu."
            )
        return requested

    def tracking_arguments(self) -> dict[str, Any]:
        """Arguments shared by YOLO detection and BoT-SORT tracking."""
        return {
            "classes": [self.PERSON_CLASS_ID],
            "imgsz": self.settings.image_size,
            "conf": self.settings.confidence,
            "iou": self.settings.iou_threshold,
            "device": self.device,
            "half": self.use_half,
            "verbose": False,
        }

