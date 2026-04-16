from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CenterlineResult, draw_centerline, extract_centerline
from .yolo_seg_onnx import SegmentationDetection, YoloSegOnnx


@dataclass
class FrameResult:
    detections: list[SegmentationDetection]
    lane_mask: np.ndarray
    centerline: CenterlineResult
    overlay: np.ndarray


class CenterlinePipeline:
    def __init__(
        self,
        model_path: str,
        num_classes: int,
        target_class: int,
        conf_thres: float,
        iou_thres: float,
        mask_thres: float,
        near_bottom_ratio: float,
        debug: bool = False,
        draw_boxes: bool = False,
    ) -> None:
        self.model = YoloSegOnnx(
            model_path=model_path,
            num_classes=num_classes,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            mask_thres=mask_thres,
        )
        self.target_class = target_class
        self.near_bottom_ratio = near_bottom_ratio
        self.debug = bool(debug)
        self.draw_boxes = bool(draw_boxes)
        self.frame_index = 0

    def _merge_masks(self, detections: list[SegmentationDetection], frame_shape: tuple[int, int, int]) -> np.ndarray:
        height, width = frame_shape[:2]
        merged = np.zeros((height, width), dtype=np.uint8)
        for det in detections:
            merged = cv2.bitwise_or(merged, det.mask)
        return merged

    def _draw_mask(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        color_mask = np.zeros_like(frame)
        color_mask[:, :, 1] = mask
        color_mask[:, :, 2] = (mask > 0).astype(np.uint8) * 40
        overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.35, 0)
        return overlay

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        self.frame_index += 1
        detections = self.model.infer(frame_bgr, target_class=self.target_class)
        lane_mask = self._merge_masks(detections, frame_bgr.shape)
        centerline = extract_centerline(lane_mask, near_bottom_ratio=self.near_bottom_ratio)
        if self.debug:
            mask_pixels = int(np.count_nonzero(lane_mask))
            print(
                f"[debug] frame={self.frame_index} detections={len(detections)} "
                f"mask_pixels={mask_pixels} centerline_found={centerline.found}",
                flush=True,
            )

        overlay = self._draw_mask(frame_bgr, lane_mask)
        if centerline.debug_mask is not None:
            start_y = int(frame_bgr.shape[0] * (1.0 - self.near_bottom_ratio))
        else:
            start_y = None
        overlay = draw_centerline(overlay, centerline, near_top_y=start_y)

        if self.draw_boxes:
            for det in detections:
                x1, y1, x2, y2 = det.box.astype(int).tolist()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    overlay,
                    f"cls={det.class_id} conf={det.score:.2f}",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

        return FrameResult(
            detections=detections,
            lane_mask=lane_mask,
            centerline=centerline,
            overlay=overlay,
        )
