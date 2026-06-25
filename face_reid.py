"""Optional InsightFace face embedding extraction for persistent identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch


class FaceReIDExtractor(Protocol):
    def extract(
        self,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> tuple[np.ndarray | None, float, str | None, int | None]:
        """Return ``(embedding, quality, gender_hint, age_hint)`` for the best face."""


class NoOpFaceReIDExtractor:
    def extract(
        self,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> tuple[np.ndarray | None, float, str | None, int | None]:
        del frame, bbox_xyxy
        return None, 0.0, None, None


@dataclass(frozen=True)
class InsightFaceSettings:
    model_pack: str = "buffalo_s"
    device: str = "auto"
    detection_size: int = 320
    min_face_size: int = 36
    min_detection_score: float = 0.55
    run_interval: int = 10


class InsightFaceExtractor:
    """InsightFace wrapper.

    It runs on the person crop, chooses the largest detected face, and returns
    the ArcFace-style embedding when the face is large/confident enough.
    """

    def __init__(self, settings: InsightFaceSettings) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is enabled but not installed. Install it with:\n"
                "python -m pip install insightface"
            ) from exc

        self.settings = settings
        providers = ["CPUExecutionProvider"]
        ctx_id = -1
        if settings.device in {"auto", "cuda"} and torch.cuda.is_available():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0

        self.app = FaceAnalysis(name=settings.model_pack, providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_size=(settings.detection_size, settings.detection_size))

    def extract(
        self,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> tuple[np.ndarray | None, float, str | None, int | None]:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None, 0.0, None, None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, 0.0, None, None

        faces = self.app.get(crop)
        if not faces:
            return None, 0.0, None, None

        crop_h, crop_w = crop.shape[:2]

        def plausible_owner_face(face: object) -> bool:
            fx1, fy1, fx2, fy2 = [float(v) for v in getattr(face, "bbox")]
            face_w, face_h = fx2 - fx1, fy2 - fy1
            if min(face_w, face_h) < self.settings.min_face_size:
                return False
            if float(getattr(face, "det_score", 0.0)) < self.settings.min_detection_score:
                return False
            cx = (fx1 + fx2) / 2.0
            cy = (fy1 + fy2) / 2.0
            # In a person crop, the owner's face should usually be in the
            # upper part of the crop and not pressed against the side. Wide
            # CCTV boxes often include neighbors; this filter prevents using a
            # nearby person's face as evidence for the current body box.
            if not (0.15 * crop_w <= cx <= 0.85 * crop_w):
                return False
            if cy > 0.60 * crop_h:
                return False
            return True

        faces = [face for face in faces if plausible_owner_face(face)]
        if not faces:
            return None, 0.0, None, None

        def face_area(face: object) -> float:
            fx1, fy1, fx2, fy2 = getattr(face, "bbox")
            return max(0.0, float(fx2 - fx1)) * max(0.0, float(fy2 - fy1))

        best = max(faces, key=face_area)
        fx1, fy1, fx2, fy2 = [float(v) for v in getattr(best, "bbox")]
        face_w, face_h = fx2 - fx1, fy2 - fy1
        det_score = float(getattr(best, "det_score", 0.0))
        if min(face_w, face_h) < self.settings.min_face_size:
            return None, 0.0, None, None
        if det_score < self.settings.min_detection_score:
            return None, 0.0, None, None

        embedding = np.asarray(getattr(best, "embedding", None), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            return None, 0.0, None, None

        # Simple useful quality signal: detection confidence weighted by size.
        quality = det_score * min(1.0, min(face_w, face_h) / max(float(self.settings.min_face_size), 1.0))
        raw_gender = getattr(best, "gender", None)
        gender_hint = None
        if raw_gender is not None:
            gender_hint = "male" if int(raw_gender) == 1 else "female"
        raw_age = getattr(best, "age", None)
        age_hint = int(raw_age) if raw_age is not None else None
        return embedding / norm, float(quality), gender_hint, age_hint
