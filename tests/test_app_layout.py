"""Regression tests for preview-driven window geometry changes."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from stereo2height.app import MainWindow


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def test_output_image_dimensions_do_not_resize_window(qapp) -> None:
    """Changing the result aspect ratio must not change the top-level width."""
    window = MainWindow()
    window.resize(1100, 720)
    window.show()
    qapp.processEvents()
    expected_width = window.width()
    expected_size_hint = window.output_preview.sizeHint()
    expected_minimum_size_hint = window.output_preview.minimumSizeHint()

    for height, width in ((64, 128), (128, 256), (256, 512), (512, 1024)):
        image = np.zeros((height, width), dtype=np.uint8)
        window.output_preview.set_image(image)
        qapp.processEvents()
        assert window.output_preview.sizeHint() == expected_size_hint
        assert window.output_preview.minimumSizeHint() == expected_minimum_size_hint
        assert window.width() == expected_width, (
            f"Window width changed after displaying a {width}x{height} result: "
            f"{expected_width} -> {window.width()}"
        )

    window.close()
    qapp.processEvents()

def test_progress_text_does_not_steal_preview_width(qapp) -> None:
    """Long processing status messages must not resize the preview column."""
    window = MainWindow()
    window.resize(1100, 720)
    window.show()
    qapp.processEvents()
    expected_preview_width = window.output_preview.width()

    window.progress_label.setText(
        "Preview 100% · pass 4/4 · match 12.34s · total 56.78s"
    )
    qapp.processEvents()

    assert window.progress_label.wordWrap()
    assert (
        window.progress_label.sizePolicy().horizontalPolicy()
        == window.progress_label.sizePolicy().Policy.Ignored
    )
    assert window.output_preview.width() == expected_preview_width, (
        "A longer progress message changed output preview width: "
        f"{expected_preview_width} -> {window.output_preview.width()}"
    )

    window.close()
    qapp.processEvents()
