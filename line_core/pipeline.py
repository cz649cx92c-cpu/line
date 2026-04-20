from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .yolo_seg_onnx import SegmentationDetection, YoloSegOnnx


@dataclass
class FrameResult:
    detections: list[SegmentationDetection]
    masks_with_boxes: list[tuple[np.ndarray, np.ndarray]]
    frame_shape: tuple[int, int]
    timings_ms: dict[str, float]


class MaskPipeline:
    def __init__(
        self,
        model_path: str,
        num_classes: int,
        target_class: int,
        conf_thres: float,
        iou_thres: float,
        mask_thres: float,
        npu_cores: str = "0_1_2",
        center_width_ratio: float = 1.0,
        debug: bool = False,
    ) -> None:
        self.model = YoloSegOnnx(
            model_path=model_path,
            num_classes=num_classes,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            mask_thres=mask_thres,
            npu_cores=npu_cores,
        )
        self.target_class = int(target_class)
        self.center_width_ratio = float(np.clip(center_width_ratio, 0.1, 1.0))
        self.debug = bool(debug)
        self.frame_index = 0

    def _crop_center_region(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int]:
        h, w = frame_bgr.shape[:2]
        roi_w = max(1, int(round(w * self.center_width_ratio)))
        x0 = max(0, (w - roi_w) // 2)
        x1 = min(w, x0 + roi_w)
        return frame_bgr[:, x0:x1], x0

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        self.frame_index += 1
        tick = time.perf_counter()
        frame_roi, frame_x0 = self._crop_center_region(frame_bgr)
        detections = self.model.infer(frame_roi, target_class=self.target_class)
        infer_ms = (time.perf_counter() - tick) * 1000.0
        timings_ms = {
            "infer": infer_ms,
            "preprocess": float(self.model.last_timings_ms.get("preprocess", 0.0)),
            "session": float(self.model.last_timings_ms.get("session", 0.0)),
            "postprocess": float(self.model.last_timings_ms.get("postprocess", 0.0)),
        }

        masks_with_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        total_mask_pixels = 0
        for det in detections:
            box = det.box.astype(np.int32, copy=True)
            if box.size == 4:
                box[[0, 2]] += frame_x0
            masks_with_boxes.append((det.mask, box))
            total_mask_pixels += int(np.count_nonzero(det.mask))

        if self.debug:
            print(
                f"[debug] frame={self.frame_index} detections={len(detections)} "
                f"mask_pixels={total_mask_pixels} "
                f"infer_ms={timings_ms['infer']:.1f} "
                f"preprocess_ms={timings_ms['preprocess']:.1f} "
                f"session_ms={timings_ms['session']:.1f} "
                f"postprocess_ms={timings_ms['postprocess']:.1f}",
                flush=True,
            )

        return FrameResult(
            detections=detections,
            masks_with_boxes=masks_with_boxes,
            frame_shape=frame_bgr.shape[:2],
            timings_ms=timings_ms,
        )

    def render_result(self, result: FrameResult, infer_fps: float | None = None) -> np.ndarray:
        height, width = result.frame_shape
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        for lane_mask, lane_box in result.masks_with_boxes:
            if lane_mask.size == 0 or lane_box.size != 4:
                continue
            bx1, by1, bx2, by2 = lane_box.astype(int).tolist()
            if bx2 > bx1 and by2 > by1:
                roi = canvas[by1:by2, bx1:bx2]
                np.maximum(roi[:, :, 0], lane_mask, out=roi[:, :, 0])
                np.maximum(roi[:, :, 1], lane_mask, out=roi[:, :, 1])
                np.maximum(roi[:, :, 2], lane_mask, out=roi[:, :, 2])

        if infer_fps is not None:
            cv2.putText(
                canvas,
                f"infer_fps={infer_fps:.1f}",
                (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas
