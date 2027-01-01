"""Progressive multi-resolution reconstruction pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from time import perf_counter
from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo2height.processing.matching import (
    estimate_disparity_field,
    normalize_disparity,
)


@dataclass(frozen=True)
class ProcessingUpdate:
    """One progressively refined depth-map result."""

    depth: NDArray[np.uint8]
    scale: float
    elapsed: float
    pass_index: int
    pass_count: int


def iter_progressive_depth(
    image: NDArray[np.uint8],
    period: int,
    disparity_range: int,
    window_size: int = 5,
    cancelled: Event | None = None,
) -> Iterator[ProcessingUpdate]:
    """Yield depth maps at 1/8, 1/4, 1/2, then full resolution."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 image")
    if period < 1 or disparity_range < 0:
        raise ValueError("Invalid period or disparity range")

    started = perf_counter()
    scales = (0.125, 0.25, 0.5, 1.0)
    previous: NDArray[np.float32] | None = None
    previous_scale = scales[0]

    for index, scale in enumerate(scales, start=1):
        if cancelled is not None and cancelled.is_set():
            return

        width = max(2, round(image.shape[1] * scale))
        height = max(2, round(image.shape[0] * scale))
        level = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        level_period = max(1, round(period * scale))
        level_range = max(0, round(disparity_range * scale))

        prior = None
        refinement = None
        if previous is not None:
            prior = cv2.resize(previous, (width, height), interpolation=cv2.INTER_LINEAR)
            prior *= scale / previous_scale
            refinement = max(2, round(level_range * 0.25))

        # Keep the search interval valid for narrow pyramid levels.
        level_range = min(level_range, max(0, min(level_period - 1, width - level_period - 1)))
        if prior is not None:
            prior = np.clip(prior, -level_range, level_range).astype(np.float32)

        field = estimate_disparity_field(
            level,
            level_period,
            level_range,
            window_size=window_size,
            prior=prior,
            refinement_radius=refinement,
            cancelled=cancelled,
        )
        if cancelled is not None and cancelled.is_set():
            return

        previous = field
        previous_scale = scale
        depth = normalize_disparity(field, level_range)
        yield ProcessingUpdate(depth, scale, perf_counter() - started, index, len(scales))
