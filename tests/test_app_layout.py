"""Regression tests for preview-driven window geometry changes."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QSplitter, QSizePolicy, QToolButton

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
        == QSizePolicy.Policy.Ignored
    )
    assert window.output_preview.width() == expected_preview_width, (
        "A longer progress message changed output preview width: "
        f"{expected_preview_width} -> {window.output_preview.width()}"
    )

    window.close()
    qapp.processEvents()



def test_slider_changes_cascade_without_input_delay(qapp, monkeypatch) -> None:
    """Start immediately, then run only the newest request after cancellation."""
    import stereo2height.app as app_module

    created = []

    class FakeWorker(QObject):
        update_ready = Signal(object)
        failed = Signal(str)
        finished = Signal()

        def __init__(self, image, period, disparity_range, max_scale=1.0):
            super().__init__()
            self.image = image.copy()
            self.period = period
            self.disparity_range = disparity_range
            self.max_scale = max_scale
            self.cancelled = False
            self.running = False
            created.append(self)

        def start(self):
            self.running = True

        def cancel(self):
            self.cancelled = True

        def wait(self):
            self.running = False

        def deleteLater(self):
            super().deleteLater()

        def finish(self):
            self.running = False
            self.finished.emit()

    monkeypatch.setattr(app_module, "ProcessingWorker", FakeWorker)
    window = MainWindow()
    window.source = np.zeros((64, 512), dtype=np.uint8)

    first_value = window.period_slider.value() + 1
    window.period_slider.setValue(first_value)

    assert len(created) == 1
    first = created[0]
    assert first.period == first_value
    assert not first.cancelled

    second_value = first_value + 1
    third_value = first_value + 2
    window.period_slider.setValue(second_value)
    window.period_slider.setValue(third_value)

    assert first.cancelled
    assert len(created) == 1
    assert window.pending_request is not None
    assert window.pending_request[1] == third_value

    first.finish()

    assert len(created) == 2
    latest = created[1]
    assert latest.period == third_value
    assert latest.running
    assert window.pending_request is None

    latest.finish()
    window.close()
    qapp.processEvents()



def test_video_ui_uses_resizable_panel_and_media_controls(qapp) -> None:
    window = MainWindow()

    splitter = window.findChild(QSplitter)
    assert splitter is not None
    assert splitter.count() == 2
    assert isinstance(window.wait_full_resolution, QCheckBox)
    assert window.open_button.text() == "Open…"
    assert window.speed_combo.count() == 5
    assert [window.speed_combo.itemData(i) for i in range(5)] == [
        0.25, 0.5, 1.0, 1.5, 2.0
    ]
    assert all(
        isinstance(button, QToolButton)
        for button in (
            window.play_button,
            window.backward_button,
            window.forward_button,
            window.previous_frame_button,
            window.next_frame_button,
        )
    )

    window.close()
    qapp.processEvents()




def test_auto_detect_button_is_available_but_requires_source(qapp) -> None:
    window = MainWindow()
    assert window.auto_detect_button.text() == "Auto Detect"
    assert not window.auto_detect_button.isEnabled()

    window.source = np.zeros((64, 256), dtype=np.uint8)
    window.auto_detect_button.setEnabled(True)
    assert window.auto_detect_button.isEnabled()

    window.close()
    qapp.processEvents()



def test_video_auto_detect_timer_uses_100ms_interval(qapp) -> None:
    window = MainWindow()
    assert window.video_auto_detect_timer.interval() == 100
    assert not window.video_auto_detect_timer.isActive()
    window.close()
    qapp.processEvents()


def test_ctrl_c_closes_window_through_normal_shutdown(qapp, monkeypatch) -> None:
    import signal
    import stereo2height.app as app_module

    registered = {}
    monkeypatch.setattr(
        app_module.signal,
        "signal",
        lambda signum, handler: registered.update({signum: handler}),
    )
    window = MainWindow()
    closed = []
    monkeypatch.setattr(window, "close", lambda: closed.append(True))

    timer = app_module.install_sigint_handler(window)

    assert timer.isActive()
    assert timer.interval() == 200
    assert signal.SIGINT in registered
    registered[signal.SIGINT](signal.SIGINT, None)
    assert closed == [True]

    timer.stop()
    window.closeEvent = lambda event: None


def test_auto_detect_control_switches_between_image_and_video_modes(qapp) -> None:
    window = MainWindow()

    assert window.auto_detect_button.isVisible() is False
    assert window.auto_detect_video_checkbox.isVisible() is False
    window._set_auto_detect_mode(True)
    assert window.auto_detect_button.isHidden()
    assert not window.auto_detect_video_checkbox.isHidden()
    assert window.auto_detect_video_checkbox.isChecked()

    window._set_auto_detect_mode(False)
    assert not window.auto_detect_button.isHidden()
    assert window.auto_detect_video_checkbox.isHidden()

    window.close()
    qapp.processEvents()


def test_video_auto_detect_checkbox_controls_timer(qapp) -> None:
    window = MainWindow()

    class FakeReader:
        def is_playing(self):
            return True

    window.video_reader = FakeReader()
    window.toggle_video_auto_detection(True)
    assert window.video_auto_detect_timer.isActive()

    window.toggle_video_auto_detection(False)
    assert not window.video_auto_detect_timer.isActive()

    window.video_reader = None
    window.close()
    qapp.processEvents()
