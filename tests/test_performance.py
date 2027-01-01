"""Opt-in diagnostics for processing and Qt event-loop responsiveness.

Run with:
    RUN_PERF_TESTS=1 QT_QPA_PLATFORM=offscreen pytest -s tests/test_performance.py

These tests intentionally report timings instead of enforcing machine-specific
performance thresholds. Compare the output on the same machine and image size.
"""

from __future__ import annotations

import os
from time import perf_counter

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from stereo2height.app import ImagePreview, MainWindow
from stereo2height.processing.matching import estimate_disparity_field
from stereo2height.processing.worker import ProcessingWorker


pytestmark = [
    pytest.mark.performance,
    pytest.mark.skipif(
        os.environ.get("RUN_PERF_TESTS") != "1",
        reason="Set RUN_PERF_TESTS=1 to run machine-dependent performance diagnostics",
    ),
]


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def test_matching_thread_scaling() -> None:
    """Compare Python row workers against OpenCV's own internal thread pool."""
    image = np.random.default_rng(42).integers(
        0, 256, size=(384, 768), dtype=np.uint8
    )
    original_cv_threads = cv2.getNumThreads()
    timings: list[tuple[int, int, float]] = []

    try:
        for cv_threads in (1, original_cv_threads):
            cv2.setNumThreads(cv_threads)
            for workers in (1, 2, 4, 8):
                started = perf_counter()
                estimate_disparity_field(
                    image,
                    period=96,
                    disparity_range=16,
                    workers=workers,
                )
                elapsed = perf_counter() - started
                timings.append((cv_threads, workers, elapsed))
    finally:
        cv2.setNumThreads(original_cv_threads)

    print("\nMatching benchmark (OpenCV threads, Python workers, seconds):")
    for cv_threads, workers, elapsed in timings:
        print(f"  cv2={cv_threads:2d}, workers={workers}: {elapsed:.3f}s")


def test_preview_conversion_and_event_loop_latency(qapp) -> None:
    """Measure synchronous preview conversion and GUI heartbeat during a worker."""
    image = np.random.default_rng(7).integers(
        0, 256, size=(512, 1024), dtype=np.uint8
    )

    preview = ImagePreview("benchmark")
    preview.resize(520, 360)
    preview.show()
    conversion_times = []
    for _ in range(5):
        started = perf_counter()
        preview.set_image(image)
        qapp.processEvents()
        conversion_times.append(perf_counter() - started)
    preview.close()

    window = MainWindow()
    assert window.period_slider.hasTracking()
    slider_values: list[int] = []
    window.period_slider.valueChanged.connect(slider_values.append)
    window.period_slider.setSliderDown(True)
    window.period_slider.setValue(window.period_slider.value() + 1)
    window.period_slider.setSliderDown(False)
    assert slider_values, "Slider changes must be delivered while dragging"
    window.source = image
    worker = ProcessingWorker(image, period=96, disparity_range=16)
    window.workers.append(worker)
    window.worker = worker
    worker.update_ready.connect(lambda update: window.receive_update(update, 1))
    window.request_id = 1

    loop = QEventLoop()
    intervals: list[float] = []
    last_tick = perf_counter()

    def heartbeat() -> None:
        nonlocal last_tick
        now = perf_counter()
        intervals.append(now - last_tick)
        last_tick = now

    heartbeat_timer = QTimer()
    heartbeat_timer.setInterval(5)
    heartbeat_timer.timeout.connect(heartbeat)
    heartbeat_timer.start()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(120_000, loop.quit)

    started = perf_counter()
    worker.start()
    loop.exec()
    elapsed = perf_counter() - started
    heartbeat_timer.stop()
    worker.wait()
    window.cleanup_worker(worker)
    window.close()

    assert intervals, "Qt event loop did not process heartbeat events"
    print("\nPreview conversion (seconds):", [round(x, 4) for x in conversion_times])
    print(f"Worker wall time: {elapsed:.3f}s")
    print(f"Qt heartbeat max gap: {max(intervals):.4f}s")
    print(f"Qt heartbeat average gap: {sum(intervals) / len(intervals):.4f}s")
    print(f"Heartbeat count: {len(intervals)}")
