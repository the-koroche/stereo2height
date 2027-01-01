"""Background Qt worker for progressive reconstruction."""

from __future__ import annotations

from threading import Event

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QThread, Signal

from stereo2height.processing.engine import ReconstructionConfig, ReconstructionEngine


class ProcessingWorker(QThread):
    """Run one independent reconstruction request away from the GUI thread."""

    update_ready = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        image: NDArray[np.uint8],
        period: int,
        disparity_range: int,
        window_size: int = 5,
        max_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.image = image.copy()
        self.config = ReconstructionConfig(
            period=period,
            disparity_range=disparity_range,
            window_size=window_size,
            max_scale=max_scale,
        )
        self.cancel_event = Event()
        self.engine = ReconstructionEngine()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            for update in self.engine.iter_depth(
                self.image,
                self.config,
                cancelled=self.cancel_event,
            ):
                if self.cancel_event.is_set():
                    return
                self.update_ready.emit(update)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
