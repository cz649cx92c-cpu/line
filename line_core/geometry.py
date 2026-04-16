from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LineModel:
    slope: float
    intercept: float

    def x_at(self, y: float) -> float:
        return self.slope * y + self.intercept


@dataclass
class CenterlineResult:
    found: bool
    bottom_mid: tuple[int, int] | None = None
    apex: tuple[int, int] | None = None
    centerline: tuple[tuple[int, int], tuple[int, int]] | None = None
    left_line: LineModel | None = None
    right_line: LineModel | None = None
    debug_mask: np.ndarray | None = None
    lateral_error_px: float | None = None


def _fit_line(points: np.ndarray) -> LineModel | None:
    if points.shape[0] < 2:
        return None
    ys = points[:, 1].astype(np.float32)
    xs = points[:, 0].astype(np.float32)
    slope, intercept = np.polyfit(ys, xs, 1)
    return LineModel(float(slope), float(intercept))


def _intersection(left_line: LineModel, right_line: LineModel) -> tuple[float, float] | None:
    denom = left_line.slope - right_line.slope
    if abs(denom) < 1e-6:
        return None
    y = (right_line.intercept - left_line.intercept) / denom
    x = left_line.x_at(y)
    return float(x), float(y)


def _collect_boundary_points(mask: np.ndarray, start_y: int) -> tuple[np.ndarray, np.ndarray]:
    left_points: list[tuple[int, int]] = []
    right_points: list[tuple[int, int]] = []
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    row_start = max(start_y, y_min)

    for y in range(row_start, y_max + 1):
        row = mask[y, x_min:x_max + 1]
        row_xs = np.flatnonzero(row)
        if row_xs.size < 4:
            continue
        left_x = x_min + int(row_xs[0])
        right_x = x_min + int(row_xs[-1])
        left_points.append((left_x, y))
        right_points.append((right_x, y))
    if not left_points or not right_points:
        return np.empty((0, 2), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    return np.asarray(left_points, dtype=np.int32), np.asarray(right_points, dtype=np.int32)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    best_index = 1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_index = idx
    return np.where(labels == best_index, 255, 0).astype(np.uint8)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("mask must be a single channel binary image")
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    return _largest_component(binary)


def extract_centerline(mask: np.ndarray, near_bottom_ratio: float = 0.45) -> CenterlineResult:
    if mask.ndim != 2:
        raise ValueError("mask must be a single channel binary image")

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)

    height, width = binary.shape
    start_y = max(0, min(height - 1, int(height * (1.0 - near_bottom_ratio))))
    left_points, right_points = _collect_boundary_points(binary, start_y)
    if left_points.shape[0] < 6 or right_points.shape[0] < 6:
        return CenterlineResult(found=False, debug_mask=binary)

    left_line = _fit_line(left_points)
    right_line = _fit_line(right_points)
    if left_line is None or right_line is None:
        return CenterlineResult(found=False, debug_mask=binary)

    bottom_y = height - 1
    left_bottom_x = left_line.x_at(bottom_y)
    right_bottom_x = right_line.x_at(bottom_y)
    bottom_mid_x = (left_bottom_x + right_bottom_x) * 0.5
    bottom_mid = (int(round(bottom_mid_x)), bottom_y)

    cross = _intersection(left_line, right_line)
    if cross is None:
        apex = (int(round(bottom_mid_x)), start_y)
    else:
        apex_x, apex_y = cross
        apex = (
            int(round(np.clip(apex_x, -width, width * 2))),
            int(round(np.clip(apex_y, -height, height * 2))),
        )

    image_center_x = width * 0.5
    lateral_error_px = float(bottom_mid_x - image_center_x)
    return CenterlineResult(
        found=True,
        bottom_mid=bottom_mid,
        apex=apex,
        centerline=(bottom_mid, apex),
        left_line=left_line,
        right_line=right_line,
        debug_mask=binary,
        lateral_error_px=lateral_error_px,
    )


def draw_centerline(frame: np.ndarray, result: CenterlineResult, near_top_y: int | None = None) -> np.ndarray:
    canvas = frame.copy()
    if not result.found or result.centerline is None or result.bottom_mid is None or result.apex is None:
        return canvas

    height, width = canvas.shape[:2]
    top_y = 0 if near_top_y is None else near_top_y
    bottom_y = height - 1

    if result.left_line is not None:
        p1 = (int(round(result.left_line.x_at(top_y))), top_y)
        p2 = (int(round(result.left_line.x_at(bottom_y))), bottom_y)
        cv2.line(canvas, p1, p2, (255, 120, 0), 2, cv2.LINE_AA)
    if result.right_line is not None:
        p1 = (int(round(result.right_line.x_at(top_y))), top_y)
        p2 = (int(round(result.right_line.x_at(bottom_y))), bottom_y)
        cv2.line(canvas, p1, p2, (0, 160, 255), 2, cv2.LINE_AA)

    cv2.line(canvas, result.centerline[0], result.centerline[1], (0, 0, 255), 3, cv2.LINE_AA)
    cv2.circle(canvas, result.bottom_mid, 6, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, result.apex, 6, (255, 0, 255), -1, cv2.LINE_AA)

    lateral = result.lateral_error_px if result.lateral_error_px is not None else 0.0
    cv2.putText(
        canvas,
        f"lateral_error_px={lateral:.1f}",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (width // 2, 0), (width // 2, height - 1), (180, 180, 180), 1, cv2.LINE_AA)
    return canvas
