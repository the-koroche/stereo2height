"""Automatic parameter estimation for single-image autostereograms."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event

import cv2
import numpy as np
from numpy.typing import NDArray

from stereo2height.processing.matching import as_grayscale, estimate_disparity_field


@dataclass(frozen=True, slots=True)
class AutoDetectionResult:
    """Estimated reconstruction parameters and a normalized confidence score."""

    period: int
    disparity_range: int
    confidence: float


def _horizontal_autocorrelation(
    gray: NDArray[np.uint8],
) -> NDArray[np.float32]:
    """Average normalized row-wise autocorrelation over horizontal offsets."""
    # Reduce the number of rows, but preserve horizontal pixel units so the
    # resulting lag remains directly comparable with the source period.
    height, width = gray.shape
    scale = min(1.0, 256 / height)
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (width, max(8, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    rows = gray.astype(np.float32)
    rows -= rows.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(rows, axis=1)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    correlation = np.fft.irfft(power, n=rows.shape[1], axis=1).mean(axis=0)
    zero_lag = float(correlation[0])
    if zero_lag <= 1e-8:
        return np.zeros(rows.shape[1] // 2, dtype=np.float32)
    return (correlation[: rows.shape[1] // 2] / zero_lag).astype(np.float32)


def estimate_period(
    image: NDArray[np.uint8],
    min_period: int = 8,
    max_period: int = 400,
) -> tuple[int, float]:
    """Estimate the horizontal repeat period and return its confidence.

    Confidence is based on the strength of the first prominent autocorrelation
    peak above the local background. The first peak is preferred over its
    multiples, which commonly have similarly strong correlation.
    """
    gray = as_grayscale(image)
    if min_period < 2 or max_period < min_period:
        raise ValueError("Invalid period search bounds")

    correlation = _horizontal_autocorrelation(gray)
    upper = min(max_period, correlation.size - 2)
    if upper < min_period + 1:
        raise ValueError("Image is too narrow for the requested period range")

    values = correlation[min_period : upper + 1]
    # Smooth only the scoring signal; retain the unsmoothed peak location.
    smooth = np.convolve(values, np.array([0.25, 0.5, 0.25]), mode="same")
    baseline = float(np.median(values))
    candidates = np.flatnonzero(
        (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])
    ) + 1
    if candidates.size == 0:
        offset = int(np.argmax(smooth))
    else:
        # The earliest peak with a meaningful signal avoids selecting 2P, 3P…
        threshold = max(baseline + 0.08, float(smooth.max()) * 0.35)
        prominent = candidates[smooth[candidates] >= threshold]
        if prominent.size:
            offset = int(prominent[0])
        else:
            offset = int(candidates[np.argmax(smooth[candidates])])

    period = min_period + offset
    peak = float(correlation[period])
    confidence = float(np.clip((peak - baseline) / max(1e-6, 1.0 - baseline), 0.0, 1.0))
    return period, confidence


def detect_parameters(
    image: NDArray[np.uint8],
    min_period: int = 8,
    max_period: int = 400,
    window_size: int = 5,
    cancelled: Event | None = None,
    fast: bool = False,
) -> AutoDetectionResult:
    """Estimate period and a practical disparity search radius."""
    gray = as_grayscale(image)
    period, confidence = estimate_period(gray, min_period, max_period)
    if confidence < 0.05:
        raise ValueError("No reliable repeating pattern was detected")

    # Estimate the disparity distribution on a bounded preview, then scale it
    # back to source pixels. Searching half a period covers the unambiguous
    # range while keeping the matching pass bounded.
    height, width = gray.shape
    max_width, max_height = (320, 180) if fast else (640, 360)
    scale = min(1.0, max_width / width, max_height / height)
    if scale < 1.0:
        analysis = cv2.resize(
            gray,
            (max(32, round(width * scale)), max(8, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        analysis = gray

    analysis_period = max(1, round(period * analysis.shape[1] / width))
    max_range = min(
        max(1, analysis_period // 2),
        analysis.shape[1] - analysis_period - 1,
    )
    if max_range < 1:
        raise ValueError("Image is too narrow for disparity estimation")

    field = estimate_disparity_field(
        analysis,
        period=analysis_period,
        disparity_range=max_range,
        window_size=window_size,
        cancelled=cancelled,
    )
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("Automatic detection was cancelled")
    # A high percentile ignores isolated mismatches while retaining most
    # meaningful offsets. Never return zero: the matcher needs a usable range.
    estimated = int(np.ceil(np.percentile(np.abs(field), 95)))
    disparity_range = max(1, round(estimated * width / analysis.shape[1]))
    disparity_range = min(disparity_range, max(1, period // 2))
    return AutoDetectionResult(period, disparity_range, confidence)
