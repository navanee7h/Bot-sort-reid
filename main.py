"""Local YOLO + BoT-SORT + ReID person-tracking proof of concept."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import torch

from body_reid import NoOpBodyReIDExtractor, OSNetBodyReIDExtractor, OSNetSettings
from detector import DetectorSettings, YOLOPersonDetector
from face_reid import InsightFaceExtractor, InsightFaceSettings, NoOpFaceReIDExtractor
from reid import NoOpIdentityResolver, PersistentIdentityResolver
from tracker import BoTSORTTracker, TrackQualitySettings
from utils import OutputVideoWriter, TrackingCSVLogger, draw_tracks, load_config
from video_source import VideoSource


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track people in a video, webcam, or RTSP stream.")
    parser.add_argument("--source", required=True, help="Video path, webcam index, or RTSP URL")
    parser.add_argument("--camera-id", default="camera-01", help="Stable camera name stored in CSV")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    parser.add_argument("--output", type=Path, help="Override output MP4 path")
    parser.add_argument("--csv", type=Path, help="Override output CSV path")
    parser.add_argument("--no-display", action="store_true", help="Do not open the preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N processed frames (0 = unlimited)")
    return parser.parse_args()


def make_detector(config: dict) -> YOLOPersonDetector:
    model = config["model"]
    return YOLOPersonDetector(
        DetectorSettings(
            weights=str(model.get("weights", "yolo11n.pt")),
            device=model.get("device", "auto"),
            image_size=int(model.get("image_size", 640)),
            confidence=float(model.get("confidence", 0.30)),
            iou_threshold=float(model.get("iou_threshold", 0.50)),
            half_precision=bool(model.get("half_precision", True)),
        )
    )


def make_quality_settings(config: dict) -> TrackQualitySettings:
    quality = config.get("tracker", {}).get("quality", {})
    return TrackQualitySettings(
        min_hits=int(quality.get("min_hits", 3)),
        max_missed_frames=int(quality.get("max_missed_frames", 90)),
        min_confidence=float(quality.get("min_confidence", 0.20)),
        min_box_width=int(quality.get("min_box_width", 24)),
        min_box_height=int(quality.get("min_box_height", 72)),
        min_aspect_ratio=float(quality.get("min_aspect_ratio", 1.15)),
        max_aspect_ratio=float(quality.get("max_aspect_ratio", 5.0)),
        min_frame_area_ratio=float(quality.get("min_frame_area_ratio", 0.0005)),
        duplicate_iou_threshold=float(quality.get("duplicate_iou_threshold", 0.70)),
        duplicate_containment_threshold=float(quality.get("duplicate_containment_threshold", 0.80)),
        duplicate_center_distance_ratio=float(quality.get("duplicate_center_distance_ratio", 0.08)),
        show_all_tracks=bool(quality.get("show_all_tracks", True)),
        display_memory_frames=int(quality.get("display_memory_frames", 30)),
    )


def make_identity_resolver(config: dict, config_dir: Path):
    identity = config.get("identity", {})
    if not bool(identity.get("enabled", True)):
        return NoOpIdentityResolver()
    database_path = (config_dir / identity.get("database", "data/identity_gallery.sqlite3")).resolve()
    return PersistentIdentityResolver(
        database_path,
        min_observations=int(identity.get("min_observations", 5)),
        similarity_threshold=float(identity.get("similarity_threshold", 0.78)),
        face_similarity_threshold=float(identity.get("face_similarity_threshold", 0.42)),
        face_min_observations=int(identity.get("face_min_observations", 1)),
        face_min_quality=float(identity.get("face_min_quality", 0.55)),
        minimum_margin=float(identity.get("minimum_margin", 0.04)),
        update_interval=int(identity.get("update_interval", 10)),
        max_centroid_samples=int(identity.get("max_centroid_samples", 100)),
        max_prototypes_per_person=int(identity.get("max_prototypes_per_person", 20)),
        use_face_for_identity=bool(identity.get("use_face_for_identity", False)),
        auto_merge_threshold=float(identity.get("auto_merge_threshold", 0.84)),
        revalidate=bool(identity.get("revalidate", True)),
        body_revalidate_threshold=float(identity.get("body_revalidate_threshold", 0.50)),
        face_revalidate_threshold=float(identity.get("face_revalidate_threshold", 0.48)),
        max_mismatches=int(identity.get("max_mismatches", 2)),
    )


def make_body_reid_extractor(config: dict):
    body = config.get("body_reid", {})
    if not bool(body.get("enabled", False)):
        return NoOpBodyReIDExtractor(), int(body.get("run_interval", 10))
    try:
        return (
            OSNetBodyReIDExtractor(
                OSNetSettings(
                    model_name=str(body.get("model_name", "osnet_ain_x1_0")),
                    device=str(body.get("device", "auto")),
                    image_height=int(body.get("image_height", 256)),
                    image_width=int(body.get("image_width", 128)),
                )
            ),
            int(body.get("run_interval", 10)),
        )
    except RuntimeError as exc:
        print(f"WARNING: {exc}")
        print("WARNING: Falling back to BoT-SORT internal ReID embeddings.")
        return NoOpBodyReIDExtractor(), int(body.get("run_interval", 10))


def make_face_reid_extractor(config: dict):
    face = config.get("face_reid", {})
    if not bool(face.get("enabled", False)):
        return NoOpFaceReIDExtractor(), int(face.get("run_interval", 10))
    settings = InsightFaceSettings(
        model_pack=str(face.get("model_pack", "buffalo_s")),
        device=str(face.get("device", "auto")),
        detection_size=int(face.get("detection_size", 320)),
        min_face_size=int(face.get("min_face_size", 36)),
        min_detection_score=float(face.get("min_detection_score", 0.55)),
        run_interval=int(face.get("run_interval", 10)),
    )
    return InsightFaceExtractor(settings), settings.run_interval


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    config_dir = config_path.parent

    video_config = config["video"]
    output_dir = (config_dir / video_config.get("output_dir", "outputs")).resolve()
    output_path = args.output.resolve() if args.output else output_dir / f"{args.camera_id}_tracked.mp4"
    csv_path = args.csv.resolve() if args.csv else output_dir / f"{args.camera_id}_tracks.csv"
    tracker_path = (config_dir / config["tracker"]["config"]).resolve()
    display = bool(video_config.get("display", True)) and not args.no_display
    target_fps = float(video_config.get("target_fps", 8.0))

    detector = make_detector(config)
    body_reid_extractor, body_reid_interval = make_body_reid_extractor(config)
    face_reid_extractor, face_reid_interval = make_face_reid_extractor(config)
    tracker = BoTSORTTracker(
        detector=detector,
        tracker_config=tracker_path,
        identity_resolver=make_identity_resolver(config, config_dir),
        camera_id=args.camera_id,
        quality=make_quality_settings(config),
        body_reid_extractor=body_reid_extractor,
        face_reid_extractor=face_reid_extractor,
        body_reid_interval=body_reid_interval,
        face_reid_interval=face_reid_interval,
    )
    source = VideoSource(
        args.source,
        target_fps=target_fps,
        reconnect_delay_seconds=float(video_config.get("reconnect_delay_seconds", 2.0)),
    )
    video_writer = OutputVideoWriter(output_path, target_fps, str(video_config.get("codec", "mp4v")))

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Output video: {output_path}")
    print(f"Tracking CSV: {csv_path}")

    processed = 0
    started_at = time.perf_counter()
    csv_logger = TrackingCSVLogger(csv_path)
    try:
        with source:
            for packet in source.packets():
                tracks = tracker.update(packet.frame, packet.timestamp_seconds)
                rendered = draw_tracks(packet.frame, tracks)
                video_writer.write(rendered)
                csv_logger.write(packet.frame_number, packet.timestamp_seconds, args.camera_id, tracks)
                processed += 1

                if display:
                    cv2.imshow(f"Person tracking - {args.camera_id}", rendered)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                if args.max_frames and processed >= args.max_frames:
                    break
    finally:
        source.close()
        video_writer.close()
        csv_logger.close()
        tracker.close()
        cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - started_at, 1e-9)
    print(f"Processed {processed} frames in {elapsed:.1f}s ({processed / elapsed:.2f} FPS).")


if __name__ == "__main__":
    main()
