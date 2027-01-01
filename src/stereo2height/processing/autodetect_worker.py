"""Background worker for automatic autostereogram parameter detection."""

from __future__ import annotations

from threading import Event

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QThread, Signal

from stereo2height.processing.autodetect import AutoDetectionResult, detect_parameters


class AutoDetectWorker(QThread):
    """Estimate reconstruction parameters without blocking the GUI thread."""

    detected = Signal(object)
    failed = Signal(str)

    def __init__(self, image: NDArray[np.uint8], fast: bool = False) -> None:
        super().__init__()
        self.image = image.copy()
        self.fast = fast
        self.cancel_event = Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            result: AutoDetectionResult = detect_parameters(
                self.image,
                cancelled=self.cancel_event,
                fast=self.fast,
            )
            if not self.cancel_event.is_set():
                self.detected.emit(result)
        except InterruptedError:
            return
        except Exception as error:
            if not self.cancel_event.is_set():
                self.failed.emit(f"{type(error).__name__}: {error}")
