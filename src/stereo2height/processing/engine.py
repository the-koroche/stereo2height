"""Source-independent reconstruction engine and immutable processing settings."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from threading import Event

import numpy as np
from numpy.typing import NDArray

from stereo2height.processing.pipeline import ProcessingUpdate, iter_progressive_depth


@dataclass(frozen=True, slots=True)
class ReconstructionConfig:
    """All parameters that define one independent reconstruction request."""

    period: int
    disparity_range: int
    window_size: int = 5
    max_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.period < 1:
            raise ValueError("period must be positive")
        if self.disparity_range < 0:
            raise ValueError("disparity_range cannot be negative")
        if self.window_size < 1 or self.window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd number")
        if self.max_scale not in (0.125, 0.25, 0.5, 1.0):
            raise ValueError("max_scale must be one of 0.125, 0.25, 0.5, or 1.0")


class ReconstructionEngine:
    """Stateless entry point shared by still images and individual video frames.

    The engine deliberately retains no previous image, disparity field, or
    depth map. Every request is fully determined by its image and config.
    """

    def iter_depth(
        self,
        image: NDArray[np.uint8],
        config: ReconstructionConfig,
        cancelled: Event | None = None,
    ) -> Iterator[ProcessingUpdate]:
        """Yield progressive results for one image without cross-request state."""
        yield from iter_progressive_depth(
            image,
            period=config.period,
            disparity_range=config.disparity_range,
            window_size=config.window_size,
            max_scale=config.max_scale,
            cancelled=cancelled,
        )
