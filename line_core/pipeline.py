from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CenterlineResult, draw_centerline, extract_centerline, keep_largest_component
from .yolo_seg_onnx import SegmentationDetection, YoloSegOnnx


@dataclass
class FrameResult:
    detections: list[SegmentationDetection]
    lane_mask: np.ndarray
    centerline: CenterlineResult
    frame: np.ndarray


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
        segment_bottom_ratio: float = 1.0,
        npu_cores: str = "0_1_2",
        max_mask_candidates: int = 1,
        debug: bool = False,
        draw_boxes: bool = False,
        draw_mask: bool = False,
        infer_only: bool = False,
    ) -> None:
        self.model = YoloSegOnnx(
            model_path=model_path,
            num_classes=num_classes,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            mask_thres=mask_thres,
            npu_cores=npu_cores,
            max_mask_candidates=max_mask_candidates,
        )
        self.target_class = target_class
        self.near_bottom_ratio = near_bottom_ratio
        self.segment_bottom_ratio = float(np.clip(segment_bottom_ratio, 0.05, 1.0))
        self.debug = bool(debug)
        self.draw_boxes = bool(draw_boxes)
        self.draw_mask = bool(draw_mask)
        self.infer_only = bool(infer_only)
        self.frame_index = 0

    def _crop_for_segmentation(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int]:
        height = frame_bgr.shape[0]
        start_y = int(round(height * (1.0 - self.segment_bottom_ratio)))
        start_y = max(0, min(height - 1, start_y))
        return frame_bgr[start_y:, :], start_y

    def _restore_mask_to_full_frame(
        self,
        roi_mask: np.ndarray,
        frame_shape: tuple[int, int, int],
        start_y: int,
    ) -> np.ndarray:
        full_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        full_mask[start_y:start_y + roi_mask.shape[0], :roi_mask.shape[1]] = roi_mask
        return full_mask

    def _restore_detections_to_full_frame(
        self,
        detections: list[SegmentationDetection],
        frame_shape: tuple[int, int, int],
        start_y: int,
    ) -> list[SegmentationDetection]:
        if start_y <= 0:
            return detections

        restored: list[SegmentationDetection] = []
        for det in detections:
            full_mask = self._restore_mask_to_full_frame(det.mask, frame_shape, start_y)
            box = det.box.copy()
            box[1] += start_y
            box[3] += start_y
            restored.append(
                SegmentationDetection(
                    box=box,
                    score=det.score,
                    class_id=det.class_id,
                    mask=full_mask,
                )
            )
        return restored

    def _primary_mask(self, detections: list[SegmentationDetection], frame_shape: tuple[int, int, int]) -> np.ndarray:
        if not detections:
            return np.zeros(frame_shape[:2], dtype=np.uint8)

        best_det = max(detections, key=lambda det: int(np.count_nonzero(det.mask)))
        return best_det.mask

    def _draw_mask(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        color_mask = np.zeros_like(frame)
        color_mask[:, :, 1] = mask
        color_mask[:, :, 2] = (mask > 0).astype(np.uint8) * 40
        overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.35, 0)
        return overlay

    def render_result(self, result: FrameResult, infer_fps: float | None = None) -> np.ndarray:
        canvas = result.frame.copy()
        if self.draw_mask:
            canvas = self._draw_mask(canvas, result.lane_mask)

        if result.centerline.debug_mask is not None:
            start_y = int(result.frame.shape[0] * (1.0 - self.near_bottom_ratio))
        else:
            start_y = None
        canvas = draw_centerline(canvas, result.centerline, near_top_y=start_y)

        if self.draw_boxes:
            for det in result.detections:
                x1, y1, x2, y2 = det.box.astype(int).tolist()
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"cls={det.class_id} conf={det.score:.2f}",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

        if infer_fps is not None:
            cv2.putText(
                canvas,
                f"infer_fps={infer_fps:.1f}",
                (18, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        self.frame_index += 1
        infer_frame, seg_start_y = self._crop_for_segmentation(frame_bgr)
        if self.infer_only:
            _ = self.model.forward_only(infer_frame)
            empty_mask = np.zeros(infer_frame.shape[:2], dtype=np.uint8)
            centerline = CenterlineResult(found=False)
            if self.debug:
                print(
                    f"[debug] frame={self.frame_index} infer_only=True",
                    flush=True,
                )
            return FrameResult(
                detections=[],
                lane_mask=empty_mask,
                centerline=centerline,
                frame=frame_bgr,
            )

        detections = self.model.infer(infer_frame, target_class=self.target_class)
        detections = self._restore_detections_to_full_frame(detections, frame_bgr.shape, seg_start_y)
        lane_mask = self._primary_mask(detections, frame_bgr.shape)
        lane_mask = keep_largest_component(lane_mask)
        centerline = extract_centerline(lane_mask, near_bottom_ratio=self.near_bottom_ratio)
        if self.debug:
            mask_pixels = int(np.count_nonzero(lane_mask))
            print(
                f"[debug] frame={self.frame_index} detections={len(detections)} "
                f"mask_pixels={mask_pixels} centerline_found={centerline.found}",
                flush=True,
            )

        return FrameResult(
            detections=detections,
            lane_mask=lane_mask,
            centerline=centerline,
            frame=frame_bgr,
        )
