"""Integration tests for offline video export."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stereo2height.processing.engine import ReconstructionConfig
from stereo2height.processing.export import VideoExportWorker


def test_export_reconstructs_every_frame_at_selected_resolution(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    destination = tmp_path / "depth.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (128, 64)
    )
    if not writer.isOpened():
        pytest.skip("MP4V encoder is unavailable")
    for value in (32, 96, 160):
        writer.write(np.full((64, 128, 3), value, dtype=np.uint8))
    writer.release()

    worker = VideoExportWorker(
        source,
        destination,
        ReconstructionConfig(period=16, disparity_range=4, max_scale=0.25),
    )
    completed: list[tuple[str, bool]] = []
    failures: list[str] = []
    worker.completed.connect(lambda path, success: completed.append((path, success)))
    worker.failed.connect(failures.append)
    worker.run()

    assert not failures
    assert completed == [(str(destination), True)]
    assert destination.is_file()
    assert not (tmp_path / ".depth.partial.mp4").exists()

    capture = cv2.VideoCapture(str(destination))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 32
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 16
    capture.release()


def test_failed_export_preserves_existing_destination(tmp_path) -> None:
    source = tmp_path / "missing.mp4"
    destination = tmp_path / "existing.mp4"
    destination.write_bytes(b"keep this file")

    worker = VideoExportWorker(
        source,
        destination,
        ReconstructionConfig(period=16, disparity_range=4, max_scale=0.5),
    )
    completed: list[tuple[str, bool]] = []
    worker.completed.connect(lambda path, success: completed.append((path, success)))
    worker.run()

    assert completed == [(str(destination), False)]
    assert destination.read_bytes() == b"keep this file"
