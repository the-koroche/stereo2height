"""Vectorized, coarse-grained scanline matching for autostereograms."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import cv2
import numpy as np
from numpy.typing import NDArray


def as_grayscale(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return a contiguous grayscale uint8 image."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        code = cv2.COLOR_RGB2GRAY if image.shape[2] == 3 else cv2.COLOR_RGBA2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        raise ValueError("Expected a grayscale, RGB, or RGBA image")
    if gray.dtype != np.uint8:
        raise ValueError("Expected an 8-bit image")
    return np.ascontiguousarray(gray)


def _match_rows(
    gray: NDArray[np.uint8],
    period: int,
    search_radius: int,
    window_size: int,
    prior: NDArray[np.float32] | None,
    refinement_radius: int | None,
    y_start: int,
    y_end: int,
    cancelled: Event | None,
) -> tuple[int, NDArray[np.float32]]:
    height, width = gray.shape
    radius = window_size // 2
    best_cost = np.full((y_end - y_start, width), np.inf, dtype=np.float32)
    best_delta = np.zeros((y_end - y_start, width), dtype=np.float32)
    rows = slice(max(0, y_start - radius), min(height, y_end + radius))
    source_rows = gray[rows].astype(np.float32)

    for delta in range(-search_radius, search_radius + 1):
        if cancelled is not None and cancelled.is_set():
            break
        shift = period + delta
        if shift <= 0 or shift >= width:
            continue

        difference = cv2.absdiff(source_rows[:, :-shift], source_rows[:, shift:])
        local_cost = cv2.boxFilter(
            difference,
            ddepth=cv2.CV_32F,
            ksize=(window_size, window_size),
            normalize=True,
            borderType=cv2.BORDER_REPLICATE,
        )
        top = y_start - max(0, y_start - radius)
        local = local_cost[top : top + (y_end - y_start), :]
        end = width - shift
        if end <= radius:
            continue

        candidate = np.full((y_end - y_start, width), np.inf, dtype=np.float32)
        candidate[:, radius:end] = local[:, radius:end]
        if prior is not None and refinement_radius is not None:
            allowed = np.abs(prior[y_start:y_end] - delta) <= refinement_radius
            candidate[~allowed] = np.inf

        better = candidate < best_cost
        best_cost[better] = candidate[better]
        best_delta[better] = delta

    return y_start, best_delta


def estimate_disparity_field(
    image: NDArray[np.uint8],
    period: int,
    disparity_range: int,
    window_size: int = 5,
    prior: NDArray[np.float32] | None = None,
    refinement_radius: int | None = None,
    workers: int | None = None,
    cancelled: Event | None = None,
) -> NDArray[np.float32]:
    """Estimate horizontal disparity offsets using bounded parallel row bands."""
    gray = as_grayscale(image)
    if period < 1:
        raise ValueError("period must be positive")
    if disparity_range < 0:
        raise ValueError("disparity_range cannot be negative")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number")
    if period - disparity_range < 1 or period + disparity_range >= gray.shape[1]:
        raise ValueError("The period and disparity range do not fit the image width")
    if prior is not None and prior.shape != gray.shape:
        raise ValueError("prior must have the same shape as the image")

    height = gray.shape[0]
    worker_count = max(1, min(workers or (os.cpu_count() or 1), 8, height))
    edges = np.linspace(0, height, worker_count + 1, dtype=int)
    tasks = [
        (int(edges[i]), int(edges[i + 1]))
        for i in range(worker_count)
        if edges[i] < edges[i + 1]
    ]

    def run_band(bounds: tuple[int, int]) -> tuple[int, NDArray[np.float32]]:
        return _match_rows(
            gray, period, disparity_range, window_size, prior, refinement_radius,
            bounds[0], bounds[1], cancelled,
        )

    result = np.zeros(gray.shape, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="stereo-match") as pool:
        for start, band in pool.map(run_band, tasks):
            result[start : start + band.shape[0]] = band
            if cancelled is not None and cancelled.is_set():
                break
    return result


def normalize_disparity(
    field: NDArray[np.float32], disparity_range: int
) -> NDArray[np.uint8]:
    """Map signed disparity offsets to an 8-bit depth image."""
    if disparity_range <= 0:
        return np.full(field.shape, 127, dtype=np.uint8)
    normalized = (field + disparity_range) / (2 * disparity_range)
    return np.round(np.clip(normalized, 0.0, 1.0) * 255).astype(np.uint8)


def estimate_disparity(
    image: NDArray[np.uint8],
    period: int,
    disparity_range: int,
    window_size: int = 5,
) -> NDArray[np.uint8]:
    """Estimate a normalized relative depth map at the input resolution."""
    field = estimate_disparity_field(image, period, disparity_range, window_size)
    return normalize_disparity(field, disparity_range)
