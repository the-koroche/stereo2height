"""PySide6 desktop application."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from stereo2height.processing.matching import estimate_disparity


class ImagePreview(QLabel):
    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background: #202124; color: #b0b0b0; border-radius: 6px;")
        self._pixmap: QPixmap | None = None

    def set_image(self, image: np.ndarray) -> None:
        if image.ndim == 2:
            height, width = image.shape
            qimage = QImage(image.data, width, height, width, QImage.Format.Format_Grayscale8)
        else:
            height, width, channels = image.shape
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

        self.input_preview = ImagePreview("Open an autostereogram to get started")
        self.output_preview = ImagePreview("Depth map preview")

        self.period_slider = self._make_slider(8, 400, 120)
        self.range_slider = self._make_slider(1, 100, 24)
        self.period_value = QLabel("120 px")
        self.range_value = QLabel("24 px")
        self.invert_button = QPushButton("Invert depth")
        self.invert_button.setCheckable(True)
        self.open_button = QPushButton("Open image…")
        self.save_button = QPushButton("Export depth map…")
        self.save_button.setEnabled(False)

        controls = QVBoxLayout()
        controls.addWidget(self.open_button)
        controls.addWidget(QLabel("Pattern period"))
        controls.addWidget(self.period_slider)
        controls.addWidget(self.period_value)
        controls.addWidget(QLabel("Disparity range"))
        controls.addWidget(self.range_slider)
        controls.addWidget(self.range_value)
        controls.addWidget(self.invert_button)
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
        self.period_slider.valueChanged.connect(self.update_result)
        self.range_slider.valueChanged.connect(self.update_result)
        self.invert_button.toggled.connect(self.update_result)

    @staticmethod
    def _make_slider(minimum: int, maximum: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        return slider

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open autostereogram", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not filename:
            return
        try:
            with Image.open(filename) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not open image: {error}", 5000)
            return

        self.source = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.input_preview.set_image(rgb)
        self.period_slider.setMaximum(max(8, self.source.shape[1] // 2))
        self.update_result()

    def update_result(self, *_args) -> None:
        self.period_value.setText(f"{self.period_slider.value()} px")
        self.range_value.setText(f"{self.range_slider.value()} px")
        if self.source is None:
            return
        try:
            result = estimate_disparity(
                self.source,
                self.period_slider.value(),
                self.range_slider.value(),
            )
        except ValueError as error:
            self.output_preview.setText(str(error))
            self.result = None
            self.save_button.setEnabled(False)
            return

        if self.invert_button.isChecked():
            result = 255 - result
        self.result = result
        self.output_preview.set_image(result)
        self.save_button.setEnabled(True)

    def save_image(self) -> None:
        if self.result is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export depth map", "depth-map.png", "PNG image (*.png)"
        )
        if filename:
            Image.fromarray(self.result).save(Path(filename))
            self.statusBar().showMessage("Depth map exported", 3000)


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
