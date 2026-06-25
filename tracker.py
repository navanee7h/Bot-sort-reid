"""BoT-SORT adapter around Ultralytics persistent tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from body_reid import BodyReIDExtractor, NoOpBodyReIDExtractor
from detector import YOLOPersonDetector
from face_reid import FaceReIDExtractor, NoOpFaceReIDExtractor
from reid import IdentityResolver


def _patch_ultralytics_reid_cuda_device() -> None:
    """Work around Ultralytics 8.4.75 passing ONNX device_id=None.

    The pinned version constructs ``torch.device('cuda')``, whose index is
    None. ONNX Runtime requires an integer device ID and otherwise falls back
    to CPU. Supplying cuda:0 keeps the dedicated ReID encoder on the GPU.
    """
    if not torch.cuda.is_available():
        return
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            # On Windows, ONNX Runtime often cannot find CUDA/cuDNN DLLs even
            # when PyTorch can. Loading them before Ultralytics creates the
            # ReID ONNX session lets CUDAExecutionProvider become available
            # after the correct onnxruntime-gpu package is installed.
            ort.preload_dlls(directory="")
    except Exception as exc:
        print(f"WARNING: ONNX Runtime CUDA DLL preload failed: {exc}")

    from ultralytics.trackers.utils import reid as ultralytics_reid

    if getattr(ultralytics_reid.ReID, "_botsort_poc_cuda_patch", False):
        return
    original_init = ultralytics_reid.ReID.__init__

    def patched_init(self, model, imgsz=224, device=None, fp16=False):
        if device is None:
            device = torch.device("cuda:0")
        original_init(self, model, imgsz=imgsz, device=device, fp16=fp16)

    ultralytics_reid.ReID.__init__ = patched_init
    ultralytics_reid.ReID._botsort_poc_cuda_patch = True


@dataclass(frozen=True)
class PersonTrack:
    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    person_id: Optional[str] = None
    gender_hint: Optional[str] = None
    is_memory: bool = False


@dataclass(frozen=True)
class TrackQualitySettings:
    """Conservative gates for tracks exposed to the UI and CSV."""

    min_hits: int = 3
    max_missed_frames: int = 90
    min_confidence: float = 0.20
    min_box_width: int = 24
    min_box_height: int = 72
    min_aspect_ratio: float = 1.15
    max_aspect_ratio: float = 5.0
    min_frame_area_ratio: float = 0.0005
    duplicate_iou_threshold: float = 0.70
    duplicate_containment_threshold: float = 0.80
    duplicate_center_distance_ratio: float = 0.08
    show_all_tracks: bool = True
    display_memory_frames: int = 30


class BoTSORTTracker:
    """Runs person detection and persistent BoT-SORT state for one camera."""

    def __init__(
        self,
        detector: YOLOPersonDetector,
        tracker_config: Path,
        identity_resolver: IdentityResolver,
        camera_id: str,
        quality: TrackQualitySettings | None = None,
        body_reid_extractor: BodyReIDExtractor | None = None,
        face_reid_extractor: FaceReIDExtractor | None = None,
        body_reid_interval: int = 10,
        face_reid_interval: int = 10,
    ) -> None:
        _patch_ultralytics_reid_cuda_device()
        if not tracker_config.is_file():
            raise FileNotFoundError(f"Tracker config not found: {tracker_config}")
        self.detector = detector
        self.tracker_config = str(tracker_config.resolve())
        self.identity_resolver = identity_resolver
        self.camera_id = camera_id
        self.quality = quality or TrackQualitySettings()
        self.body_reid_extractor = body_reid_extractor or NoOpBodyReIDExtractor()
        self.face_reid_extractor = face_reid_extractor or NoOpFaceReIDExtractor()
        self.uses_external_body_reid = not isinstance(self.body_reid_extractor, NoOpBodyReIDExtractor)
        self.body_reid_interval = max(1, int(body_reid_interval))
        self.face_reid_interval = max(1, int(face_reid_interval))
        self.frame_index = 0
        self.hit_counts: dict[int, int] = {}
        self.last_seen: dict[int, int] = {}
        self.last_tracks: dict[int, PersonTrack] = {}

    def update(self, frame: np.ndarray, timestamp_seconds: float) -> list[PersonTrack]:
        """Advance detection/tracking by one processed frame."""
        self.frame_index += 1
        results = self.detector.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            **self.detector.tracking_arguments(),
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []

        ids = boxes.id.int().cpu().tolist()
        coords = boxes.xyxy.round().int().cpu().tolist()
        confidences = boxes.conf.float().cpu().tolist()

        tracks: list[PersonTrack] = []
        for track_id, xyxy, confidence in zip(ids, coords, confidences):
            bbox = tuple(int(v) for v in xyxy)
            track_id = int(track_id)
            self.hit_counts[track_id] = self.hit_counts.get(track_id, 0) + 1
            self.last_seen[track_id] = self.frame_index
            if not self.quality.show_all_tracks and self.hit_counts[track_id] < self.quality.min_hits:
                continue
            if not self.quality.show_all_tracks and not self._is_plausible_person_box(bbox, float(confidence), frame.shape):
                continue
            tracks.append(
                PersonTrack(
                    track_id=track_id,
                    bbox_xyxy=bbox,
                    confidence=float(confidence),
                )
            )
        self._forget_stale_tracks()
        tracks = self._suppress_duplicates(tracks)
        self._release_non_visible_identity_tracks({track.track_id for track in tracks})
        embeddings = self._active_embeddings()
        resolved: list[PersonTrack] = []
        for track in tracks:
            if not self._is_plausible_person_box(track.bbox_xyxy, track.confidence, frame.shape):
                resolved.append(
                    PersonTrack(
                        track_id=track.track_id,
                        bbox_xyxy=track.bbox_xyxy,
                        confidence=track.confidence,
                        person_id=None,
                        gender_hint=None,
                        is_memory=False,
                    )
                )
                continue
            body_embedding = None
            if self.frame_index % self.body_reid_interval == 0:
                body_embedding = self.body_reid_extractor.extract(frame, track.bbox_xyxy)
            face_embedding, face_quality, face_gender, face_age = (None, 0.0, None, None)
            if self.frame_index % self.face_reid_interval == 0:
                face_embedding, face_quality, face_gender, face_age = self.face_reid_extractor.extract(frame, track.bbox_xyxy)
            person_id = self.identity_resolver.resolve(
                camera_id=self.camera_id,
                track_id=track.track_id,
                frame=frame,
                bbox_xyxy=track.bbox_xyxy,
                timestamp_seconds=timestamp_seconds,
                embedding=None if self.uses_external_body_reid else embeddings.get(track.track_id),
                body_embedding=body_embedding,
                face_embedding=face_embedding,
                face_quality=face_quality,
                face_gender=face_gender,
                face_age=face_age,
            )
            gender_hint = self.identity_resolver.gender_hint(person_id)
            resolved.append(
                PersonTrack(
                    track_id=track.track_id,
                    bbox_xyxy=track.bbox_xyxy,
                    confidence=track.confidence,
                    person_id=person_id,
                    gender_hint=gender_hint,
                    is_memory=False,
                )
            )
        resolved = self._enforce_unique_person_ids(resolved)
        return self._enforce_unique_person_ids(self._with_display_memory(resolved))

    def _release_non_visible_identity_tracks(self, visible_track_ids: set[int]) -> None:
        """Release identity locks for tracks that are no longer displayed.

        The SQLite gallery is the long-term memory. A disappeared temporary
        BoT-SORT track should not keep a permanent Pxxxxx ID reserved, because
        the same person may re-enter as a new temporary track a few seconds
        later. Holding that lock was causing exit -> re-entry to create a new
        person ID.
        """
        hidden_track_ids = []
        for track_id in self.hit_counts:
            if track_id in visible_track_ids:
                continue
            last_frame = self.last_seen.get(track_id)
            if last_frame is None:
                continue
            if self.frame_index - last_frame > self.quality.display_memory_frames:
                hidden_track_ids.append(track_id)
        if hidden_track_ids:
            self.identity_resolver.forget_tracks(self.camera_id, hidden_track_ids)

    def _active_embeddings(self) -> dict[int, np.ndarray]:
        predictor = getattr(self.detector.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)
        if not trackers:
            return {}
        tracked = getattr(trackers[0], "tracked_stracks", [])
        return {
            int(track.track_id): np.asarray(track.smooth_feat, dtype=np.float32)
            for track in tracked
            if getattr(track, "smooth_feat", None) is not None
        }

    def close(self) -> None:
        self.identity_resolver.close()

    def _is_plausible_person_box(
        self,
        bbox: tuple[int, int, int, int],
        confidence: float,
        frame_shape: tuple[int, ...],
    ) -> bool:
        x1, y1, x2, y2 = bbox
        width, height = x2 - x1, y2 - y1
        if confidence < self.quality.min_confidence:
            return False
        if width < self.quality.min_box_width or height < self.quality.min_box_height:
            return False
        aspect_ratio = height / max(width, 1)
        if not self.quality.min_aspect_ratio <= aspect_ratio <= self.quality.max_aspect_ratio:
            return False
        frame_area = frame_shape[0] * frame_shape[1]
        return width * height >= frame_area * self.quality.min_frame_area_ratio

    @staticmethod
    def _overlap_metrics(a: PersonTrack, b: PersonTrack) -> tuple[float, float]:
        ax1, ay1, ax2, ay2 = a.bbox_xyxy
        bx1, by1, bx2, by2 = b.bbox_xyxy
        intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        union = area_a + area_b - intersection
        return intersection / max(union, 1), intersection / min(area_a, area_b)

    @staticmethod
    def _bottom_center_distance_ratio(a: PersonTrack, b: PersonTrack) -> float:
        ax1, ay1, ax2, ay2 = a.bbox_xyxy
        bx1, by1, bx2, by2 = b.bbox_xyxy
        acx, acy = (ax1 + ax2) / 2.0, ay2
        bcx, bcy = (bx1 + bx2) / 2.0, by2
        distance = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
        larger_height = max(max(1, ay2 - ay1), max(1, by2 - by1))
        return distance / larger_height

    def _suppress_duplicates(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        # Prefer the larger person box when a face/torso fragment is contained
        # inside another detection of the same person.
        tracks = sorted(
            tracks,
            key=lambda t: (t.bbox_xyxy[2] - t.bbox_xyxy[0]) * (t.bbox_xyxy[3] - t.bbox_xyxy[1]),
            reverse=True,
        )
        kept: list[PersonTrack] = []
        for candidate in tracks:
            duplicate = False
            for existing in kept:
                iou, containment = self._overlap_metrics(candidate, existing)
                center_distance = self._bottom_center_distance_ratio(candidate, existing)
                if (
                    iou >= self.quality.duplicate_iou_threshold
                    or containment >= self.quality.duplicate_containment_threshold
                    or (
                        center_distance <= self.quality.duplicate_center_distance_ratio
                        and containment >= 0.35
                    )
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return kept

    def _forget_stale_tracks(self) -> None:
        stale = [
            track_id
            for track_id, last_frame in self.last_seen.items()
            if self.frame_index - last_frame > self.quality.max_missed_frames
        ]
        for track_id in stale:
            self.last_seen.pop(track_id, None)
            self.hit_counts.pop(track_id, None)
            self.last_tracks.pop(track_id, None)
        if stale:
            self.identity_resolver.forget_tracks(self.camera_id, stale)

    def _enforce_unique_person_ids(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        """Never display one permanent person ID on multiple active tracks.

        If the gallery/face matcher tries to assign the same Pxxxxx to two
        boxes in the same frame, keep the most reliable/largest box and detach
        the others so they must be identified again later.
        """
        by_person: dict[str, list[PersonTrack]] = {}
        for track in tracks:
            if track.person_id:
                by_person.setdefault(track.person_id, []).append(track)
        duplicate_track_ids: set[int] = set()
        for same_person_tracks in by_person.values():
            if len(same_person_tracks) <= 1:
                continue
            keep = max(
                same_person_tracks,
                key=lambda t: (
                    t.confidence,
                    (t.bbox_xyxy[2] - t.bbox_xyxy[0]) * (t.bbox_xyxy[3] - t.bbox_xyxy[1]),
                ),
            )
            for track in same_person_tracks:
                if track.track_id != keep.track_id:
                    duplicate_track_ids.add(track.track_id)
                    self.identity_resolver.unassign_track(self.camera_id, track.track_id)

        if not duplicate_track_ids:
            return tracks
        return [
            PersonTrack(
                track_id=track.track_id,
                bbox_xyxy=track.bbox_xyxy,
                confidence=track.confidence,
                person_id=None if track.track_id in duplicate_track_ids else track.person_id,
                gender_hint=None if track.track_id in duplicate_track_ids else track.gender_hint,
                is_memory=track.is_memory,
            )
            for track in tracks
        ]

    def _with_display_memory(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        """Keep drawing recently lost boxes briefly to reduce visual dropout."""
        visible_ids = {track.track_id for track in tracks}
        for track in tracks:
            self.last_tracks[track.track_id] = track

        if self.quality.display_memory_frames <= 0:
            return tracks

        remembered: list[PersonTrack] = []
        for track_id, track in list(self.last_tracks.items()):
            if track_id in visible_ids:
                continue
            last_frame = self.last_seen.get(track_id)
            if last_frame is None:
                continue
            if self.frame_index - last_frame <= self.quality.display_memory_frames:
                overlaps_current_track = False
                for current in tracks:
                    iou, containment = self._overlap_metrics(track, current)
                    center_distance = self._bottom_center_distance_ratio(track, current)
                    if (
                        iou >= self.quality.duplicate_iou_threshold
                        or containment >= self.quality.duplicate_containment_threshold
                        or (
                            center_distance <= self.quality.duplicate_center_distance_ratio
                            and containment >= 0.25
                        )
                    ):
                        overlaps_current_track = True
                        break
                if overlaps_current_track:
                    continue
                remembered.append(
                    PersonTrack(
                        track_id=track.track_id,
                        bbox_xyxy=track.bbox_xyxy,
                        confidence=track.confidence,
                        # Keep the last known ID during short detector misses
                        # so a stable person does not flicker back to
                        # "identifying..." just because one frame was missed.
                        person_id=track.person_id,
                        gender_hint=track.gender_hint,
                        is_memory=True,
                    )
                )
        return tracks + remembered
