from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CenterlineResult:
    found: bool
    top: tuple[int, int] | None = None
    bottom: tuple[int, int] | None = None
    length: float = 0.0


def _as_binary_u8(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("mask must be a single channel binary image")
    if mask.dtype == np.uint8:
        max_value = int(mask.max()) if mask.size > 0 else 0
        if max_value <= 1:
            return mask * np.uint8(255)
        return mask
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    return binary.astype(np.uint8, copy=False)


def _band_center(mask: np.ndarray, y_start: int, y_end: int) -> tuple[int, int] | None:
    y_start = max(0, min(mask.shape[0] - 1, int(y_start)))
    y_end = max(0, min(mask.shape[0], int(y_end)))
    if y_end <= y_start:
        return None

    centers_x: list[float] = []
    centers_y: list[float] = []
    for y in range(y_start, y_end):
        xs = np.flatnonzero(mask[y] > 0)
        if xs.size < 2:
            continue
        centers_x.append(float(xs[0] + xs[-1]) * 0.5)
        centers_y.append(float(y))

    if not centers_x:
        return None
    return int(round(float(np.median(centers_x)))), int(round(float(np.median(centers_y))))


def find_centerline(mask: np.ndarray) -> CenterlineResult:
    binary = _as_binary_u8(mask)
    ys, xs = np.where(binary > 0)
    if xs.size == 0 or ys.size == 0:
        return CenterlineResult(found=False)

    y_min = int(ys.min())
    y_max = int(ys.max())
    height = max(1, y_max - y_min + 1)
    band = max(3, min(8, height // 6))

    top = _band_center(binary, y_min, y_min + band)
    bottom = _band_center(binary, y_max - band + 1, y_max + 1)
    if top is None or bottom is None:
        return CenterlineResult(found=False)

    dx = float(bottom[0] - top[0])
    dy = float(bottom[1] - top[1])
    length = float((dx * dx + dy * dy) ** 0.5)
    return CenterlineResult(found=True, top=top, bottom=bottom, length=length)


def find_centerline_bottom_roi(mask: np.ndarray, bottom_ratio: float = 0.6) -> CenterlineResult:
    binary = _as_binary_u8(mask)
    if binary.size == 0:
        return CenterlineResult(found=False)

    h, _ = binary.shape
    y0 = int(round(h * (1.0 - float(np.clip(bottom_ratio, 0.05, 1.0)))))
    y0 = max(0, min(h - 1, y0))
    roi = binary[y0:, :]

    result = find_centerline(roi)
    if not result.found or result.top is None or result.bottom is None:
        return result
    top = (result.top[0], result.top[1] + y0)
    bottom = (result.bottom[0], result.bottom[1] + y0)
    return CenterlineResult(found=True, top=top, bottom=bottom, length=result.length)


def draw_centerline(frame: np.ndarray, centerline: CenterlineResult) -> np.ndarray:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return frame

    cv2.line(frame, centerline.top, centerline.bottom, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, centerline.top, 5, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, centerline.bottom, 5, (0, 255, 255), -1, cv2.LINE_AA)
    return frame
