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

    for height, width in ((512, 1024), (1024, 512), (128, 2048), (2048, 128)):
        image = np.zeros((height, width), dtype=np.uint8)
        window.output_preview.set_image(image)
        qapp.processEvents()
        assert window.width() == expected_width, (
            f"Window width changed after displaying a {width}x{height} result: "
            f"{expected_width} -> {window.width()}"
        )

    window.close()
    qapp.processEvents()
