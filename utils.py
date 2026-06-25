"""Configuration, rendering, CSV, and output helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from tracker import PersonTrack


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a track ID."""
    return (
        int(80 + (track_id * 37) % 176),
        int(80 + (track_id * 17) % 176),
        int(80 + (track_id * 29) % 176),
    )


def draw_tracks(frame: np.ndarray, tracks: Iterable[PersonTrack]) -> np.ndarray:
    output = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = track.bbox_xyxy
        color = track_color(track.track_id)
        if track.person_id:
            gender = f" | {track.gender_hint}" if track.gender_hint else ""
            label = f"Person {track.person_id}{gender} | Track {track.track_id} | {track.confidence:.2f}"
        else:
            label = f"Track {track.track_id} | identifying... | {track.confidence:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(text_h + baseline + 2, y1)
        cv2.rectangle(output, (x1, label_y - text_h - baseline - 4), (x1 + text_w + 4, label_y), color, -1)
        cv2.putText(
            output,
            label,
            (x1 + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    return output


class TrackingCSVLogger:
    FIELDNAMES = (
        "frame_number",
        "timestamp_seconds",
        "camera_id",
        "track_id",
        "person_id",
        "gender_hint",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
    )

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDNAMES)
        self.writer.writeheader()

    def write(self, frame_number: int, timestamp: float, camera_id: str, tracks: Iterable[PersonTrack]) -> None:
        for track in tracks:
            x1, y1, x2, y2 = track.bbox_xyxy
            self.writer.writerow(
                {
                    "frame_number": frame_number,
                    "timestamp_seconds": f"{timestamp:.3f}",
                    "camera_id": camera_id,
                    "track_id": track.track_id,
                    "person_id": track.person_id or "",
                    "gender_hint": track.gender_hint or "",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": f"{track.confidence:.6f}",
                }
            )
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "TrackingCSVLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class OutputVideoWriter:
    def __init__(self, path: Path, fps: float, codec: str) -> None:
        if len(codec) != 4:
            raise ValueError("Video codec must be a four-character code such as mp4v")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self.codec = codec
        self.writer: cv2.VideoWriter | None = None

    def write(self, frame: np.ndarray) -> None:
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*self.codec),
                self.fps,
                (width, height),
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"Could not create output video: {self.path}")
        self.writer.write(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
