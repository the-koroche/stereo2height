"""PySide6 desktop application."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from stereo2height.processing.matching import as_grayscale
from stereo2height.processing.worker import ProcessingWorker


class ImagePreview(QLabel):
    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        # The source image's native dimensions must not participate in the
        # parent layout's size calculation. The preview always scales into
        # the space allocated by the window instead.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background: #202124; color: #b0b0b0; border-radius: 6px;")
        self._pixmap: QPixmap | None = None

    def sizeHint(self) -> QSize:
        # QLabel normally derives this from its pixmap. Progressive processing
        # emits several resolutions, so keep the layout's preferred size fixed.
        return QSize(320, 240)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 240)

    def set_image(self, image: np.ndarray) -> None:
        image = np.ascontiguousarray(image)
        height, width = image.shape[:2]
        if image.ndim == 2:
            qimage = QImage(image.data, width, height, width, QImage.Format.Format_Grayscale8)
        else:
            channels = image.shape[2]
            qimage = QImage(
                image.data, width, height, width * channels, QImage.Format.Format_RGB888
            )
        self._pixmap = QPixmap.fromImage(qimage.copy())
        self._update_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self._pixmap is not None:
            self.setPixmap(
                self._pixmap.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Stereo2Height")
        self.resize(1100, 720)
        self.source: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.worker: ProcessingWorker | None = None
        self.workers: list[ProcessingWorker] = []
        self.request_id = 0
        self.pending_request: tuple[int, int, int] | None = None

        self.input_preview = ImagePreview("Open an autostereogram to get started")
        self.output_preview = ImagePreview("Progressive depth preview")
        self.period_slider = self._make_slider(8, 400, 120)
        self.range_slider = self._make_slider(1, 100, 24)
        self.period_value = QLabel("120 px")
        self.range_value = QLabel("24 px")
        self.invert_button = QPushButton("Invert depth")
        self.invert_button.setCheckable(True)
        self.open_button = QPushButton("Open image…")
        self.save_button = QPushButton("Export depth map…")
        self.save_button.setEnabled(False)
        self.progress_label = QLabel("Ready")
        self.progress_label.setWordWrap(True)
        # Status text changes during progressive processing. Its natural
        # width must not steal space from the image previews.
        self.progress_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )

        controls = QVBoxLayout()
        controls.addWidget(self.open_button)
        controls.addWidget(QLabel("Pattern period"))
        controls.addWidget(self.period_slider)
        controls.addWidget(self.period_value)
        controls.addWidget(QLabel("Disparity range"))
        controls.addWidget(self.range_slider)
        controls.addWidget(self.range_value)
        controls.addWidget(self.invert_button)
        controls.addWidget(self.progress_label)
        controls.addStretch()
        controls.addWidget(self.save_button)

        previews = QHBoxLayout()
        previews.addWidget(self.input_preview, 1)
        previews.addWidget(self.output_preview, 1)
        root = QHBoxLayout()
        root.addLayout(previews, 1)
        root.addLayout(controls)

        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)

        self.open_button.clicked.connect(self.open_image)
        self.save_button.clicked.connect(self.save_image)

        # Keep live tracking: parameter changes should update the preview
        # while the user drags either slider.
        self.period_slider.setTracking(True)
        self.range_slider.setTracking(True)
        self.period_slider.valueChanged.connect(self.schedule_processing)
        self.range_slider.valueChanged.connect(self.schedule_processing)
        self.invert_button.toggled.connect(self.apply_inversion)

    def _trace_geometry(self, stage: str) -> None:
        """Print relevant widget geometry when opt-in layout tracing is enabled."""
        if os.environ.get("STEREO2HEIGHT_TRACE_GEOMETRY") != "1":
            return
        # Qt may deliver an early resize event before __init__ has built the UI.
        if not hasattr(self, "output_preview") or not hasattr(self, "progress_label"):
            return

        def describe(widget: QWidget | QLabel) -> str:
            geometry = widget.geometry()
            hint = widget.sizeHint()
            minimum_hint = widget.minimumSizeHint()
            return (
                f"geometry={geometry.getRect()} sizeHint={hint.width()}x{hint.height()} "
                f"minimumSizeHint={minimum_hint.width()}x{minimum_hint.height()}"
            )

        central = self.centralWidget()
        central_info = describe(central) if central is not None else "none"
        layout_info = "none"
        if central is not None and central.layout() is not None:
            rect = central.layout().geometry()
            layout_info = f"geometry={rect.getRect()}"

        print(
            "[geometry] "
            f"{stage}: window={self.size().width()}x{self.size().height()} "
            f"central=({central_info}) layout=({layout_info}) "
            f"output=({describe(self.output_preview)}) "
            f"progress=({describe(self.progress_label)}) "
            f"progress_text={self.progress_label.text()!r}",
            flush=True,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._trace_geometry("resizeEvent")

    @staticmethod
    def _make_slider(minimum: int, maximum: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        return slider

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open autostereogram",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not filename:
            return
        try:
            with Image.open(filename) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not open image: {error}", 5000)
            return

        self.source = as_grayscale(rgb)
        self.result = None
        self.input_preview.set_image(rgb)
        self.period_slider.setMaximum(max(8, self.source.shape[1] // 2 - 1))
        self.save_button.setEnabled(False)
        self.schedule_processing()

    def schedule_processing(self, *_args) -> None:
        self.period_value.setText(f"{self.period_slider.value()} px")
        self.range_value.setText(f"{self.range_slider.value()} px")
        if self.source is None:
            return
        self.request_id += 1
        period = self.period_slider.value()
        disparity_range = min(self.range_slider.value(), max(0, period - 1))
        disparity_range = min(disparity_range, max(0, self.source.shape[1] - period - 1))
        # Keep only the newest parameter snapshot. An active worker is asked to
        # stop; its finished handler will start this request immediately.
        self.pending_request = (self.request_id, period, disparity_range)
        if self.worker is not None:
            self.worker.cancel()
        self.save_button.setEnabled(False)
        self.progress_label.setText("Processing latest parameters…")
        self._trace_geometry("schedule_processing: after status update")
        if self.worker is None:
            self.start_processing()

    def start_processing(self) -> None:
        if self.source is None or self.pending_request is None or self.worker is not None:
            return
        request_id, period, disparity_range = self.pending_request
        self.pending_request = None
        worker = ProcessingWorker(self.source, period, disparity_range)
        self.worker = worker
        self.workers.append(worker)
        worker.update_ready.connect(
            lambda update, generation=request_id: self.receive_update(update, generation)
        )
        worker.failed.connect(
            lambda message, generation=request_id: self.processing_failed(message, generation)
        )
        worker.finished.connect(lambda w=worker: self.cleanup_worker(w))
        self._trace_geometry("start_processing: before worker.start")
        worker.start()
        self._trace_geometry("start_processing: after worker.start")
        self.progress_label.setText("Starting preview…")
        self._trace_geometry("start_processing: after status update")

    def receive_update(self, update, generation: int) -> None:
        if generation != self.request_id:
            return
        result = 255 - update.depth if self.invert_button.isChecked() else update.depth
        self._trace_geometry("receive_update: before set_image")
        self.result = result.copy()
        self.output_preview.set_image(result)
        self._trace_geometry("receive_update: after set_image")
        percent = round(update.scale * 100)
        self.progress_label.setText(
            f"Preview {percent}% · pass {update.pass_index}/{update.pass_count} · "
            f"match {update.matching_elapsed:.2f}s · total {update.elapsed:.2f}s"
        )
        self.save_button.setEnabled(update.scale == 1.0)
        self._trace_geometry("receive_update: after status update")

    def processing_failed(self, message: str, generation: int) -> None:
        if generation == self.request_id:
            self.progress_label.setText(f"Processing failed: {message}")
            self.save_button.setEnabled(False)

    def cleanup_worker(self, worker: ProcessingWorker) -> None:
        if worker in self.workers:
            self.workers.remove(worker)
        if self.worker is worker:
            self.worker = None
        # QThread.finished is emitted only after run() has returned, so it is
        # now safe to schedule destruction of the QObject wrapper.
        worker.deleteLater()
        # A burst of slider changes is coalesced into one pending request.
        # Start it only after the previous QThread has fully finished.
        self.start_processing()

    def apply_inversion(self, *_args) -> None:
        if self.result is not None:
            self.result = 255 - self.result
            self.output_preview.set_image(self.result)

    def save_image(self) -> None:
        if self.result is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export depth map", "depth-map.png", "PNG image (*.png)"
        )
        if filename:
            Image.fromarray(self.result).save(Path(filename))
            self.statusBar().showMessage("Depth map exported", 3000)

    def closeEvent(self, event) -> None:
        self.pending_request = None
        for worker in self.workers:
            worker.cancel()
        for worker in self.workers:
            worker.wait()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
