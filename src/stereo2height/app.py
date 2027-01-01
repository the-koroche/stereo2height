"""PySide6 desktop application."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QSize, QTimer, QEvent
from PySide6.QtGui import QImage, QPixmap, QPainter, QIcon, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressDialog,
    QPushButton,
    QSlider,
    QSizePolicy,
    QSplitter,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from stereo2height.processing.autodetect_worker import AutoDetectWorker
from stereo2height.processing.engine import ReconstructionConfig
from stereo2height.processing.export import VideoExportWorker
from stereo2height.processing.matching import as_grayscale
from stereo2height.processing.worker import ProcessingWorker
from stereo2height.processing.video import AdaptiveResolutionController, VideoReader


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


class VideoExportDialog(QDialog):
    """Choose the reconstruction scale used for offline video export."""

    SCALES = (0.125, 0.25, 0.5, 1.0)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export depth video")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Every source frame will be reconstructed. Output dimensions "
            "will match the selected resolution."
        ))
        form = QFormLayout()
        self.scale_combo = QComboBox()
        for scale in self.SCALES:
            self.scale_combo.addItem(f"{scale * 100:g}%", scale)
        self.scale_combo.setCurrentIndex(3)
        form.addRow("Output resolution", self.scale_combo)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def scale(self) -> float:
        return float(self.scale_combo.currentData())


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
        self.video_reader: VideoReader | None = None
        self.video_frame_count = 0
        self.video_fps = 0.0
        self.current_video_frame = 0
        self.position_dragging = False
        self.export_worker: VideoExportWorker | None = None
        self.export_progress: QProgressDialog | None = None
        self.auto_detect_worker: AutoDetectWorker | None = None
        self.auto_detect_workers: list[AutoDetectWorker] = []
        self.auto_detect_worker_is_video = False
        self.source_generation = 0
        self.resolution_controller = AdaptiveResolutionController()
        self.video_poll_timer = QTimer(self)
        self.video_poll_timer.setInterval(15)
        self.video_poll_timer.timeout.connect(self.poll_video_frame)
        self.video_auto_detect_timer = QTimer(self)
        self.video_auto_detect_timer.setInterval(100)
        self.video_auto_detect_timer.timeout.connect(self.tick_video_auto_detect)

        self.input_preview = ImagePreview("Open an autostereogram to get started")
        self.output_preview = ImagePreview("Progressive depth preview")
        self.period_slider = self._make_slider(8, 400, 120)
        self.range_slider = self._make_slider(1, 100, 24)
        self.period_value = QLabel("120 px")
        self.range_value = QLabel("24 px")
        self.invert_button = QPushButton("Invert depth")
        self.invert_button.setCheckable(True)
        self.open_button = QPushButton("Open…")
        self.auto_detect_button = QPushButton("Auto Detect")
        self.auto_detect_button.setEnabled(False)
        self.auto_detect_button.setToolTip(
            "Estimate the pattern period and disparity search range automatically."
        )
        self.auto_detect_video_checkbox = QCheckBox("Auto Detect")
        self.auto_detect_video_checkbox.setChecked(True)
        self.auto_detect_video_checkbox.setToolTip(
            "Automatically update reconstruction parameters while video is playing."
        )
        self.auto_detect_video_checkbox.hide()
        self.save_button = QPushButton("Export depth map…")
        self.export_video_button = QPushButton("Export video…")
        self.wait_full_resolution = QCheckBox("Wait for 100% frame")
        self.wait_full_resolution.setToolTip(
            "Pause video decoding until the current frame has a 100% depth result."
        )
        self.wait_full_resolution.setEnabled(False)
        self.save_button.setEnabled(False)
        self.progress_label = QLabel("Ready")
        self.progress_label.setWordWrap(True)
        # Status text changes during progressive processing. Its natural
        # width must not steal space from the image previews.
        self.progress_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )

        controls_widget = QWidget()
        controls = QVBoxLayout(controls_widget)
        controls.addWidget(self.open_button)
        controls.addWidget(self.auto_detect_button)
        controls.addWidget(self.auto_detect_video_checkbox)
        controls.addWidget(QLabel("Pattern period"))
        controls.addWidget(self.period_slider)
        controls.addWidget(self.period_value)
        controls.addWidget(QLabel("Disparity range"))
        controls.addWidget(self.range_slider)
        controls.addWidget(self.range_value)
        controls.addWidget(self.invert_button)
        controls.addWidget(self.wait_full_resolution)
        controls.addWidget(self.progress_label)
        controls.addStretch()
        controls.addWidget(self.save_button)
        controls.addWidget(self.export_video_button)
        self.export_video_button.setEnabled(False)

        previews = QHBoxLayout()
        previews.addWidget(self.input_preview, 1)
        previews.addWidget(self.output_preview, 1)

        self.video_controls = QWidget()
        video_bar = QHBoxLayout(self.video_controls)
        video_bar.setContentsMargins(0, 0, 0, 0)
        self.play_button = self._make_tool_button(
            QStyle.StandardPixmap.SP_MediaPause, "Pause"
        )
        self.backward_button = self._make_tool_button(
            QStyle.StandardPixmap.SP_MediaSeekBackward, "Seek backward 5 seconds"
        )
        self.forward_button = self._make_tool_button(
            QStyle.StandardPixmap.SP_MediaSeekForward, "Seek forward 5 seconds"
        )
        self.previous_frame_button = self._make_tool_button(
            QStyle.StandardPixmap.SP_MediaSkipBackward, "Previous frame"
        )
        self.next_frame_button = self._make_tool_button(
            QStyle.StandardPixmap.SP_MediaSkipForward, "Next frame"
        )
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setRange(0, 0)
        self.position_label = QLabel("00:00 / 00:00")
        self.speed_combo = QComboBox()
        for label, speed in (
            ("0.25×", 0.25), ("0.5×", 0.5), ("1×", 1.0),
            ("1.5×", 1.5), ("2×", 2.0),
        ):
            self.speed_combo.addItem(label, speed)
        self.speed_combo.setCurrentIndex(2)
        for widget in (
            self.backward_button, self.previous_frame_button, self.play_button,
            self.next_frame_button, self.forward_button,
        ):
            video_bar.addWidget(widget)
        video_bar.addWidget(self.position_slider, 1)
        video_bar.addWidget(self.position_label)
        video_bar.addWidget(self.speed_combo)
        self.video_controls.hide()
        self.video_controls.setEnabled(False)

        preview_widget = QWidget()
        preview_column = QVBoxLayout(preview_widget)
        preview_column.addLayout(previews, 1)
        preview_column.addWidget(self.video_controls)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(preview_widget)
        splitter.addWidget(controls_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([820, 280])
        controls_widget.setMinimumWidth(220)

        container = QWidget()
        root = QHBoxLayout(container)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(splitter)
        self.setCentralWidget(container)

        self.open_button.clicked.connect(self.open_file)
        self.auto_detect_button.clicked.connect(self.start_auto_detection)
        self.auto_detect_video_checkbox.toggled.connect(
            self.toggle_video_auto_detection
        )
        self.wait_full_resolution.toggled.connect(self.change_wait_full_resolution)
        self.export_video_button.clicked.connect(self.export_video)
        self.play_button.clicked.connect(self.toggle_video_playback)
        self.backward_button.clicked.connect(lambda: self.seek_video_seconds(-5))
        self.forward_button.clicked.connect(lambda: self.seek_video_seconds(5))
        self.previous_frame_button.clicked.connect(lambda: self.step_video_frame(-1))
        self.next_frame_button.clicked.connect(lambda: self.step_video_frame(1))
        self.position_slider.sliderPressed.connect(self.begin_position_drag)
        self.position_slider.sliderReleased.connect(self.finish_position_drag)
        self.speed_combo.currentIndexChanged.connect(self.change_video_speed)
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

    def _tinted_standard_icon(self, standard_icon: QStyle.StandardPixmap) -> QIcon:
        source = self.style().standardIcon(standard_icon)
        pixmap = source.pixmap(QSize(20, 20))
        painter = QPainter(pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        foreground = self.palette().color(QPalette.ColorRole.WindowText)
        painter.fillRect(pixmap.rect(), foreground)
        painter.end()
        return QIcon(pixmap)

    def _set_transport_icon(
        self, button: QToolButton, standard_icon: QStyle.StandardPixmap
    ) -> None:
        button._standard_icon = standard_icon
        button.setIcon(self._tinted_standard_icon(standard_icon))

    def _refresh_transport_icons(self) -> None:
        for button in (
            self.play_button, self.backward_button, self.forward_button,
            self.previous_frame_button, self.next_frame_button,
        ):
            standard_icon = getattr(button, "_standard_icon", None)
            if standard_icon is not None:
                button.setIcon(self._tinted_standard_icon(standard_icon))

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
            QEvent.Type.StyleChange,
        ) and all(
            hasattr(self, name)
            for name in (
                "play_button", "backward_button", "forward_button",
                "previous_frame_button", "next_frame_button",
            )
        ):
            self._refresh_transport_icons()

    def _make_tool_button(self, icon: QStyle.StandardPixmap, tooltip: str) -> QToolButton:
        button = QToolButton()
        self._set_transport_icon(button, icon)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setAutoRaise(True)
        button.setIconSize(QSize(20, 20))
        return button

    @staticmethod
    def _make_slider(minimum: int, maximum: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        return slider

    def _set_auto_detect_mode(self, video: bool) -> None:
        self.auto_detect_button.setVisible(not video)
        self.auto_detect_video_checkbox.setVisible(video)

    def toggle_video_auto_detection(self, enabled: bool) -> None:
        if not enabled:
            self.video_auto_detect_timer.stop()
            if self.auto_detect_worker is not None and self.auto_detect_worker_is_video:
                self.auto_detect_worker.cancel()
            return
        if self.video_reader is not None and self.video_reader.is_playing():
            self.video_auto_detect_timer.start()

    def stop_video(self) -> None:
        self.video_poll_timer.stop()
        self.video_auto_detect_timer.stop()
        if self.auto_detect_worker is not None and self.auto_detect_worker_is_video:
            self.auto_detect_worker.cancel()
        self.request_id += 1
        self.pending_request = None
        if self.worker is not None:
            self.worker.cancel()
        reader = self.video_reader
        self.video_reader = None
        if reader is not None:
            reader.stop()
            reader.wait()
            reader.deleteLater()
        self.video_controls.hide()
        self.video_controls.setEnabled(False)
        self._set_auto_detect_mode(False)

    def open_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open autostereogram",
            "",
            "Supported media (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp "
            "*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.mpg *.mpeg);;"
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;"
            "Videos (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.mpg *.mpeg)",
        )
        if not filename:
            return
        suffix = Path(filename).suffix.lower()
        if suffix in {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg"}:
            self.open_video_path(filename)
        else:
            self.open_image_path(filename)

    def open_video_path(self, filename: str) -> None:
        self.stop_video()
        self.source = None
        self.source_generation += 1
        self._set_auto_detect_mode(True)
        self.auto_detect_button.setEnabled(False)
        if self.auto_detect_worker is not None:
            self.auto_detect_worker.cancel()
        self.result = None
        self.input_preview.clear()
        self.input_preview.setText("Opening video…")
        self.output_preview.clear()
        self.output_preview.setText("Progressive depth preview")
        self.speed_combo.setCurrentIndex(2)
        self.save_button.setEnabled(False)
        self.export_video_button.setEnabled(False)
        self.wait_full_resolution.setEnabled(True)
        self.progress_label.setText("Opening video…")
        reader = VideoReader(filename)
        self.video_reader = reader
        reader.opened.connect(self.video_opened)
        reader.failed.connect(self.video_failed)
        reader.ended.connect(self.video_ended)
        self.video_controls.show()
        self.video_controls.setEnabled(False)
        self._set_transport_icon(
            self.play_button, QStyle.StandardPixmap.SP_MediaPause
        )
        reader.set_wait_for_full_resolution(self.wait_full_resolution.isChecked())
        self.video_poll_timer.start()
        reader.start()

    def video_opened(self, frame_count: int, fps: float, width: int, height: int) -> None:
        if self.video_reader is None:
            return
        self.video_frame_count = frame_count
        self.video_fps = fps
        self.resolution_controller.reset()
        self.period_slider.setMaximum(max(8, width // 2 - 1))
        self.position_slider.setRange(0, max(0, frame_count - 1))
        self.video_controls.setEnabled(True)
        self.export_video_button.setEnabled(True)
        self.progress_label.setText(
            f"Video · {width}×{height} · {fps:.2f} source FPS"
        )
        self.statusBar().showMessage(
            "Video opened · automatic parameter detection active", 4000
        )
        if self.video_reader.is_playing() and self.auto_detect_video_checkbox.isChecked():
            self.video_auto_detect_timer.start()

    def video_failed(self, message: str) -> None:
        self.video_poll_timer.stop()
        self.video_auto_detect_timer.stop()
        self.video_controls.setEnabled(False)
        self.export_video_button.setEnabled(False)
        self.wait_full_resolution.setEnabled(False)
        self.progress_label.setText(message)
        self.statusBar().showMessage(message, 5000)

    def video_ended(self) -> None:
        self.video_auto_detect_timer.stop()
        if self.auto_detect_worker is not None and self.auto_detect_worker_is_video:
            self.auto_detect_worker.cancel()
        self._set_transport_icon(
            self.play_button, QStyle.StandardPixmap.SP_MediaPlay
        )
        if self.source is not None:
            self.schedule_processing(cancel_active=True)

    def poll_video_frame(self) -> None:
        reader = self.video_reader
        if reader is None:
            return
        item = reader.take_latest_frame()
        if item is None:
            return
        frame_index, bgr = item
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.current_video_frame = frame_index
        self.source = as_grayscale(rgb)
        self.source_generation += 1
        self.auto_detect_button.setEnabled(not reader.is_playing())
        self.input_preview.set_image(rgb)
        if not self.position_dragging:
            self.position_slider.blockSignals(True)
            self.position_slider.setValue(frame_index)
            self.position_slider.blockSignals(False)
        self.update_video_position_label(frame_index)
        self.schedule_processing(cancel_active=not reader.is_playing())

    def update_video_position_label(self, frame_index: int) -> None:
        fps = self.video_fps if self.video_fps > 0 else 25.0
        current = max(0, frame_index) / fps
        duration = self.video_frame_count / fps
        def stamp(seconds: float) -> str:
            total = int(seconds)
            return f"{total // 60:02d}:{total % 60:02d}"
        self.position_label.setText(f"{stamp(current)} / {stamp(duration)}")

    def begin_position_drag(self) -> None:
        self.position_dragging = True

    def finish_position_drag(self) -> None:
        self.position_dragging = False
        if self.video_reader is not None:
            self.video_reader.seek(self.position_slider.value())


    def seek_video_seconds(self, seconds: float) -> None:
        if self.video_reader is None:
            return
        fps = self.video_fps if self.video_fps > 0 else 25.0
        target = self.current_video_frame + round(seconds * fps)
        self.video_reader.seek(target)

    def step_video_frame(self, delta: int) -> None:
        if self.video_reader is not None:
            # Step relative to the frame currently shown, not the decoder's
            # potentially-ahead internal position.
            self.video_reader.step(delta, from_frame=self.current_video_frame)
            self._set_transport_icon(
                self.play_button, QStyle.StandardPixmap.SP_MediaPlay
            )

    def toggle_video_playback(self) -> None:
        if self.video_reader is None:
            return
        playing = not self.video_reader.is_playing()
        self.video_reader.set_playing(playing)
        self.auto_detect_button.setEnabled(not playing and self.source is not None)
        if playing and self.auto_detect_video_checkbox.isChecked():
            self.video_auto_detect_timer.start()
        else:
            self.video_auto_detect_timer.stop()
            if self.auto_detect_worker is not None and self.auto_detect_worker_is_video:
                self.auto_detect_worker.cancel()
        self._set_transport_icon(
            self.play_button,
            QStyle.StandardPixmap.SP_MediaPause if playing
            else QStyle.StandardPixmap.SP_MediaPlay,
        )
        if not playing and self.source is not None:
            # A paused frame is the inspection target: ensure it receives a
            # complete full-resolution reconstruction after playback stops.
            self.schedule_processing(cancel_active=True)

    def change_video_speed(self, index: int) -> None:
        if self.video_reader is not None:
            self.video_reader.set_speed(float(self.speed_combo.itemData(index)))

    def change_wait_full_resolution(self, enabled: bool) -> None:
        if self.video_reader is not None:
            self.video_reader.set_wait_for_full_resolution(enabled)
            if enabled and self.source is not None:
                self.schedule_processing(cancel_active=True)

    def open_image_path(self, filename: str) -> None:
        self.stop_video()
        self._set_auto_detect_mode(False)
        self.wait_full_resolution.setEnabled(False)
        self.wait_full_resolution.setChecked(False)
        self.export_video_button.setEnabled(False)
        try:
            with Image.open(filename) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Could not open image: {error}", 5000)
            return

        self.source = as_grayscale(rgb)
        self.source_generation += 1
        self.auto_detect_button.setEnabled(True)
        if self.auto_detect_worker is not None:
            self.auto_detect_worker.cancel()
        self.result = None
        self.input_preview.set_image(rgb)
        self.period_slider.setMaximum(max(8, self.source.shape[1] // 2 - 1))
        self.save_button.setEnabled(False)
        self.schedule_processing()

    def start_auto_detection(self) -> None:
        if self.source is None:
            return
        if self.video_reader is not None and self.video_reader.is_playing():
            self.statusBar().showMessage(
                "Video parameter detection runs automatically during playback", 4000
            )
            return
        if self.auto_detect_worker is not None:
            return
        self.launch_auto_detection(
            self.source,
            self.source_generation,
            video_continuous=False,
        )

    def tick_video_auto_detect(self) -> None:
        """Sample the latest displayed frame at up to 10 detections per second."""
        reader = self.video_reader
        if (
            reader is None
            or not reader.is_playing()
            or self.source is None
            or not self.auto_detect_video_checkbox.isChecked()
        ):
            return
        # Never queue detections: if analysis takes longer than 100 ms, this
        # tick is skipped and the next one will use the newest available frame.
        if self.auto_detect_worker is not None:
            return
        self.launch_auto_detection(
            self.source,
            self.source_generation,
            video_continuous=True,
        )

    def launch_auto_detection(
        self,
        image: np.ndarray,
        generation: int,
        video_continuous: bool,
    ) -> None:
        worker = AutoDetectWorker(image, fast=video_continuous)
        self.auto_detect_worker = worker
        self.auto_detect_worker_is_video = video_continuous
        self.auto_detect_workers.append(worker)
        worker.detected.connect(
            lambda result, source_generation=generation, continuous=video_continuous:
                self.apply_auto_detection(result, source_generation, continuous)
        )
        worker.failed.connect(
            lambda message, source_generation=generation, continuous=video_continuous:
                self.auto_detection_failed(message, source_generation, continuous)
        )
        worker.finished.connect(lambda w=worker: self.cleanup_auto_detect_worker(w))
        if not video_continuous:
            self.auto_detect_button.setEnabled(False)
            self.progress_label.setText("Analysing autostereogram…")
        worker.start()

    def apply_auto_detection(
        self,
        result,
        generation: int,
        video_continuous: bool = False,
    ) -> None:
        if video_continuous:
            if self.video_reader is None or not self.video_reader.is_playing():
                return
        elif generation != self.source_generation:
            return

        period = min(
            self.period_slider.maximum(),
            max(self.period_slider.minimum(), result.period),
        )
        disparity_range = min(
            self.range_slider.maximum(),
            max(self.range_slider.minimum(), result.disparity_range),
        )
        changed = (
            period != self.period_slider.value()
            or disparity_range != self.range_slider.value()
        )
        if not changed:
            return
        self.period_slider.blockSignals(True)
        self.range_slider.blockSignals(True)
        self.period_slider.setValue(period)
        self.range_slider.setValue(disparity_range)
        self.period_slider.blockSignals(False)
        self.range_slider.blockSignals(False)
        self.schedule_processing(cancel_active=not video_continuous)
        if not video_continuous:
            self.progress_label.setText(
                f"Auto detected · period {period} px · range {disparity_range} px · "
                f"confidence {result.confidence:.0%}"
            )

    def auto_detection_failed(
        self,
        message: str,
        generation: int,
        video_continuous: bool = False,
    ) -> None:
        if video_continuous:
            # A transient low-confidence frame is normal during playback.
            return
        if generation == self.source_generation:
            self.progress_label.setText(f"Auto Detect failed: {message}")

    def cleanup_auto_detect_worker(self, worker: AutoDetectWorker) -> None:
        if worker in self.auto_detect_workers:
            self.auto_detect_workers.remove(worker)
        if self.auto_detect_worker is worker:
            self.auto_detect_worker = None
            self.auto_detect_worker_is_video = False
        worker.deleteLater()
        self.auto_detect_button.setEnabled(
            self.source is not None
            and (self.video_reader is None or not self.video_reader.is_playing())
        )

    def schedule_processing(self, *_args, cancel_active: bool = True) -> None:
        self.period_value.setText(f"{self.period_slider.value()} px")
        self.range_value.setText(f"{self.range_slider.value()} px")
        if self.source is None:
            return
        if self.video_reader is not None and self.wait_full_resolution.isChecked():
            self.video_reader.invalidate_frame(self.current_video_frame)
        self.request_id += 1
        period = self.period_slider.value()
        disparity_range = min(self.range_slider.value(), max(0, period - 1))
        disparity_range = min(disparity_range, max(0, self.source.shape[1] - period - 1))
        # Keep only the newest parameter snapshot. An active worker is asked to
        # stop; its finished handler will start this request immediately.
        self.pending_request = (self.request_id, period, disparity_range)
        if self.worker is not None and cancel_active:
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
        max_scale = 1.0
        if self.video_reader is not None and self.video_reader.is_playing():
            if self.wait_full_resolution.isChecked():
                max_scale = 1.0
            else:
                max_scale = self.resolution_controller.max_scale
        worker = ProcessingWorker(self.source, period, disparity_range, max_scale=max_scale)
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
            # Playback intentionally lets an in-flight frame finish while the
            # mailbox keeps replacing pending frames. Its timing still informs
            # the adaptive-resolution controller even though its image is stale.
            if update.pass_index == update.pass_count:
                self.update_video_adaptive_resolution(update)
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
        if update.pass_index == update.pass_count:
            if (
                self.video_reader is not None
                and self.wait_full_resolution.isChecked()
                and update.scale == 1.0
            ):
                self.video_reader.frame_processed(self.current_video_frame)
            self.update_video_adaptive_resolution(update)
        self._trace_geometry("receive_update: after status update")

    def update_video_adaptive_resolution(self, update) -> None:
        reader = self.video_reader
        if reader is None or not reader.is_playing():
            return
        fps = self.video_fps if self.video_fps > 0 else 25.0
        speed = float(self.speed_combo.currentData())
        frame_budget = 1.0 / (fps * speed)
        if self.wait_full_resolution.isChecked():
            return
        self.resolution_controller.observe(update.elapsed, frame_budget)

        processing_fps = 1.0 / max(update.elapsed, 1e-6)
        self.progress_label.setText(
            f"Video playback · {processing_fps:.1f} processing FPS · "
            f"{self.video_fps:.1f} source FPS · "
            f"resolution {round(self.resolution_controller.max_scale * 100)}%"
        )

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

    def export_video(self) -> None:
        if self.video_reader is None or self.export_worker is not None:
            return
        settings = VideoExportDialog(self)
        if settings.exec() != QDialog.DialogCode.Accepted:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export depth video", "depth-video.mp4", "MP4 video (*.mp4)"
        )
        if not filename:
            return
        if Path(filename).suffix.lower() != ".mp4":
            filename += ".mp4"

        period = self.period_slider.value()
        disparity_range = min(self.range_slider.value(), max(0, period - 1))
        config = ReconstructionConfig(
            period=period,
            disparity_range=disparity_range,
            max_scale=settings.scale,
        )
        worker = VideoExportWorker(
            self.video_reader.filename,
            filename,
            config,
            invert=self.invert_button.isChecked(),
        )
        self.export_worker = worker
        progress = QProgressDialog(
            "Reconstructing every video frame…", "Cancel", 0,
            max(1, self.video_frame_count), self,
        )
        progress.setWindowTitle("Exporting depth video")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel)
        worker.progress.connect(
            lambda done, total: progress.setValue(done)
        )
        worker.failed.connect(
            lambda message: self.statusBar().showMessage(message, 10000)
        )
        worker.completed.connect(
            lambda path, success: self._video_export_completed(path, success, progress)
        )
        worker.finished.connect(lambda: self._cleanup_export_worker(worker))
        self.export_progress = progress
        worker.start()
        progress.show()

    def _video_export_completed(
        self, filename: str, success: bool, progress: QProgressDialog
    ) -> None:
        progress.setValue(progress.maximum())
        if success:
            self.statusBar().showMessage(f"Depth video exported: {filename}", 8000)
        elif self.export_worker is not None:
            self.statusBar().showMessage("Video export cancelled or failed", 8000)

    def _cleanup_export_worker(self, worker: VideoExportWorker) -> None:
        if self.export_worker is worker:
            self.export_worker = None
        if self.export_progress is not None:
            self.export_progress.close()
            self.export_progress = None
        worker.deleteLater()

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
        self.stop_video()
        if self.export_worker is not None:
            self.export_worker.cancel()
            self.export_worker.wait()
        for worker in self.workers:
            worker.cancel()
        for worker in self.workers:
            worker.wait()
        for worker in self.auto_detect_workers:
            worker.cancel()
        for worker in self.auto_detect_workers:
            worker.wait()
        super().closeEvent(event)


def install_sigint_handler(window: MainWindow) -> QTimer:
    """Make Ctrl+C close the window through the normal Qt shutdown path."""
    # A running Qt event loop is mostly inside C++; this timer periodically
    # returns control to Python so its SIGINT handler can be dispatched.
    signal_timer = QTimer(window)
    signal_timer.setInterval(200)
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    return signal_timer


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    install_sigint_handler(window)
    return app.exec()
