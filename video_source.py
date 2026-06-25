"""Video-file, webcam, and RTSP frame ingestion with FPS limiting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    frame_number: int
    timestamp_seconds: float
    frame: np.ndarray


class VideoSource:
    """Reads a source and yields frames sampled near the configured target FPS."""

    STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")

    def __init__(self, source: str, target_fps: float, reconnect_delay_seconds: float = 2.0) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be greater than zero")
        self.source_text = source
        self.target_fps = float(target_fps)
        self.reconnect_delay_seconds = float(reconnect_delay_seconds)
        self.is_stream = source.lower().startswith(self.STREAM_PREFIXES)
        self.capture_source: str | int = self._parse_source(source)
        self.capture: cv2.VideoCapture | None = None
        self.source_fps = 0.0
        self._stream_started_at = 0.0

    @staticmethod
    def _parse_source(source: str) -> str | int:
        if source.isdigit() and not Path(source).exists():
            return int(source)
        return source

    def open(self) -> None:
        backend = cv2.CAP_FFMPEG if self.is_stream else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(self.capture_source, backend)
        if self.is_stream:
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.capture.isOpened():
            raise RuntimeError("Could not open the video source. Check the path/URL and RTSP credentials.")
        self.source_fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if self._stream_started_at == 0.0:
            self._stream_started_at = time.monotonic()

    def packets(self) -> Iterator[FramePacket]:
        if self.capture is None:
            self.open()
        assert self.capture is not None

        frame_number = 0
        next_sample_time = 0.0
        sample_period = 1.0 / self.target_fps

        while True:
            ok, frame = self.capture.read()
            if not ok:
                if not self.is_stream:
                    break
                time.sleep(self.reconnect_delay_seconds)
                self.close()
                try:
                    self.open()
                except RuntimeError:
                    continue
                assert self.capture is not None
                continue

            frame_number += 1
            if self.is_stream:
                timestamp = time.monotonic() - self._stream_started_at
            else:
                timestamp = float(self.capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                if timestamp <= 0 and self.source_fps > 0:
                    timestamp = (frame_number - 1) / self.source_fps

            if timestamp + 1e-9 < next_sample_time:
                continue
            next_sample_time = timestamp + sample_period
            yield FramePacket(frame_number=frame_number, timestamp_seconds=timestamp, frame=frame)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
