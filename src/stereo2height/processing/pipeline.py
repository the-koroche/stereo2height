"""Progressive multi-resolution reconstruction pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from threading import Event
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo2height.processing.matching import (
    estimate_disparity_field,
    normalize_disparity,
)


@dataclass(frozen=True)
class ProcessingUpdate:
    """One progressively refined depth-map result and its basic timings."""

    depth: NDArray[np.uint8]
    scale: float
    elapsed: float
    resize_elapsed: float
    matching_elapsed: float
    pass_index: int
    pass_count: int


def iter_progressive_depth(
    image: NDArray[np.uint8],
    period: int,
    disparity_range: int,
    window_size: int = 5,
    cancelled: Event | None = None,
    max_scale: float = 1.0,
) -> Iterator[ProcessingUpdate]:
    """Yield progressive depth maps up to the requested maximum resolution."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 image")
    if period < 1 or disparity_range < 0:
        raise ValueError("Invalid period or disparity range")

    if max_scale not in (0.125, 0.25, 0.5, 1.0):
        raise ValueError("max_scale must be one of 0.125, 0.25, 0.5, or 1.0")

    started = perf_counter()
    scales = tuple(scale for scale in (0.125, 0.25, 0.5, 1.0) if scale <= max_scale)
    previous: NDArray[np.float32] | None = None
    previous_scale = scales[0]

    for index, scale in enumerate(scales, start=1):
        if cancelled is not None and cancelled.is_set():
            return

        resize_started = perf_counter()
        width = max(2, round(image.shape[1] * scale))
        height = max(2, round(image.shape[0] * scale))
        level = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        # Rounding a valid source-scale period can make it equal to or
        # wider than a coarse pyramid level. Clamp the period first, then
        # constrain disparity to the overlap that actually exists at this level.
        level_period = min(width - 1, max(1, round(period * scale)))
        level_range = max(0, round(disparity_range * scale))

        prior = None
        refinement = None
        if previous is not None:
            prior = cv2.resize(previous, (width, height), interpolation=cv2.INTER_LINEAR)
            prior *= scale / previous_scale
            refinement = max(2, round(level_range * 0.25))

        level_range = min(
            level_range,
            level_period - 1,
            width - level_period - 1,
        )
        if prior is not None:
            prior = np.clip(prior, -level_range, level_range).astype(np.float32)
        resize_elapsed = perf_counter() - resize_started

        matching_started = perf_counter()
        field = estimate_disparity_field(
            level,
            level_period,
            level_range,
            window_size=window_size,
            prior=prior,
            refinement_radius=refinement,
            cancelled=cancelled,
        )
        matching_elapsed = perf_counter() - matching_started
        if cancelled is not None and cancelled.is_set():
            return

        previous = field
        previous_scale = scale
        depth = normalize_disparity(field, level_range)
        yield ProcessingUpdate(
            depth=depth,
            scale=scale,
            elapsed=perf_counter() - started,
            resize_elapsed=resize_elapsed,
            matching_elapsed=matching_elapsed,
            pass_index=index,
            pass_count=len(scales),
        )
