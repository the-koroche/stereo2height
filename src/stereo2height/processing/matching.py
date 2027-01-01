"""Basic scanline matching for autostereograms."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def estimate_disparity(
    image: NDArray[np.uint8],
    period: int,
    disparity_range: int,
    window_size: int =  five if False else 5,
) -> NDArray[np.uint8]:
    """Estimate relative disparity by matching pixels one repetition apart.

    This is an intentionally simple first-pass algorithm. It evaluates a range
    of horizontal offsets around the supplied repetition period and selects the
    lowest local absolute-difference cost for each pixel.
    """
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        raise ValueError("Expected a grayscale, BGR, or BGRA image")

    if period < 1:
        raise ValueError("period must be positive")
    if disparity_range < 0:
        raise ValueError("disparity_range cannot be negative")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number")

    height, width = gray.shape
    if period - disparity_range < 1 or period + disparity_range >= width:
        raise ValueError("The period and disparity range do not fit the image width")

    source = gray.astype(np.float32)
    costs = np.full((2 * disparity_range + 1, height, width), np.inf, dtype=np.float32)
    radius = window_size // 2

    for index, offset in enumerate(range(-disparity_range, disparity_range + 1)):
        shift = period + offset
        difference = cv2.absdiff(source[:, :-shift], source[:, shift:])
        local_cost = cv2.boxFilter(
            difference,
            ddepth=-1,
            ksize=(window_size, window_size),
            normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
        end = width - shift
        if end > radius:
            costs[index, :, radius:end] = local_cost[:, radius:end]

    best = np.argmin(costs, axis=0).astype(np.float32)
    normalized = best / max(1, 2 * disparity_range)
    return np.round(normalized * 255).astype(np.uint8)
