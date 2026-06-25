"""Run a short GPU/ID smoke test against locally downloaded MOT17 frames."""

from pathlib import Path

import cv2
import torch

from detector import DetectorSettings, YOLOPersonDetector
from reid import NoOpIdentityResolver
from tracker import BoTSORTTracker, TrackQualitySettings


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    frame_dir = project_dir.parent / "dataset" / "MOT17" / "test" / "MOT17-01-FRCNN" / "img1"
    frame_paths = sorted(frame_dir.glob("*.jpg"))[:12]
    if not frame_paths:
        raise FileNotFoundError(f"No MOT17 test frames found in {frame_dir}")

    detector = YOLOPersonDetector(
        DetectorSettings(
            weights="yolo11s.pt",
            device=0,
            image_size=640,
            confidence=0.30,
            half_precision=True,
        )
    )
    tracker = BoTSORTTracker(
        detector,
        project_dir / "trackers" / "botsort_reid.yaml",
        NoOpIdentityResolver(),
        "smoke-camera",
        TrackQualitySettings(min_hits=1),
    )

    seen_ids: set[int] = set()
    for index, path in enumerate(frame_paths):
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Could not read {path}")
        tracks = tracker.update(frame, index / 8.0)
        ids = sorted(track.track_id for track in tracks)
        seen_ids.update(ids)
        print(f"frame={index + 1:02d} tracks={len(tracks):02d} ids={ids[:12]}")

    if not seen_ids:
        raise RuntimeError("The smoke test ran but produced no person tracks")
    active_tracker = detector.model.predictor.trackers[0]
    reid_active = bool(active_tracker.args.with_reid and active_tracker.encoder is not None)
    if not reid_active:
        raise RuntimeError("BoT-SORT ran, but its ReID encoder was not active")
    print(f"CUDA: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0)})")
    print(f"BoT-SORT ReID active: {reid_active}")
    backend = getattr(active_tracker.encoder, "model", None)
    session = getattr(backend, "session", None)
    if session is not None:
        print(f"ReID execution providers: {session.get_providers()}")
    print(f"Unique IDs observed: {len(seen_ids)}")
    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()
