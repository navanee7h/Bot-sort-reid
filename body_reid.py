"""Optional OSNet body ReID feature extraction.

The app can still use BoT-SORT's built-in ReID embedding. This module adds a
stronger standalone body embedding path using Torchreid's OSNet-AIN models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch


class BodyReIDExtractor(Protocol):
    def extract(self, frame: np.ndarray, bbox_xyxy: tuple[int, int, int, int]) -> np.ndarray | None:
        """Return a normalized body embedding for one person crop."""


class NoOpBodyReIDExtractor:
    def extract(self, frame: np.ndarray, bbox_xyxy: tuple[int, int, int, int]) -> np.ndarray | None:
        del frame, bbox_xyxy
        return None


@dataclass(frozen=True)
class OSNetSettings:
    model_name: str = "osnet_ain_x1_0"
    device: str = "auto"
    image_height: int = 256
    image_width: int = 128


class OSNetBodyReIDExtractor:
    """Torchreid OSNet wrapper.

    The default model, ``osnet_ain_x1_0``, is a good CCTV starting point because
    AIN-style normalization usually handles camera/lighting shifts better than a
    plain tiny tracker ReID model.
    """

    def __init__(self, settings: OSNetSettings) -> None:
        try:
            import torchreid
        except ImportError as exc:
            raise RuntimeError(
                "OSNet ReID is enabled but torchreid is not installed. Install it with:\n"
                "python -m pip install git+https://github.com/KaiyangZhou/deep-person-reid.git"
            ) from exc

        self.device = self._resolve_device(settings.device)
        self.image_size = (int(settings.image_width), int(settings.image_height))
        self.model = torchreid.models.build_model(
            name=settings.model_name,
            num_classes=1000,
            pretrained=True,
            use_gpu=self.device.type == "cuda",
        )
        self.model.eval().to(self.device)

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested in {"auto", "cuda"}:
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return torch.device(requested)

    def extract(self, frame: np.ndarray, bbox_xyxy: tuple[int, int, int, int]) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, self.image_size, interpolation=cv2.INTER_LINEAR)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(1, 3, 1, 1)
        tensor = ((tensor - mean) / std).to(self.device)

        with torch.inference_mode():
            embedding = self.model(tensor)
        vector = embedding.detach().float().cpu().numpy().reshape(-1)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else None

