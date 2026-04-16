#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from rknnlite.api import RKNNLite
except Exception:
    RKNNLite = None


@dataclass
class Detection:
    box: np.ndarray
    score: float
    class_id: int


class YoloV8DetectRunner:
    def __init__(self, model_path: str, num_classes: int) -> None:
        self.model_path = str(model_path)
        self.num_classes = int(num_classes)
        self.suffix = Path(self.model_path).suffix.lower()
        self.backend = ""
        self.session = None
        self.input_width = 640
        self.input_height = 640
        self.input_name = ""
        self.output_names: list[str] = []

        if self.suffix == ".onnx":
            if ort is None:
                raise RuntimeError("onnxruntime is not available")
            self.backend = "onnx"
            self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            input_meta = self.session.get_inputs()[0]
            self.input_name = input_meta.name
            self.output_names = [item.name for item in self.session.get_outputs()]
            shape = input_meta.shape
            self.input_height = int(shape[2])
            self.input_width = int(shape[3])
        elif self.suffix == ".rknn":
            if RKNNLite is None:
                raise RuntimeError("rknnlite is not available")
            self.backend = "rknn"
            self.session = RKNNLite()
            ret = self.session.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"load_rknn failed: {ret}")
            ret = self.session.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
            if ret != 0:
                raise RuntimeError(f"init_runtime failed: {ret}")
        else:
            raise RuntimeError(f"Unsupported model suffix: {self.suffix}")

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(image_rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        if self.backend == "onnx":
            tensor = resized.astype(np.float32) / 255.0
            tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
            return tensor, (width, height)
        tensor = np.expand_dims(resized.astype(np.uint8), axis=0)
        return tensor, (width, height)

    def _normalize_pred(self, outputs: list[np.ndarray]) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"Expected 1 output for detect model, got {len(outputs)}")
        pred = outputs[0]
        if pred.ndim == 4 and pred.shape[-1] == 1:
            pred = np.squeeze(pred, axis=-1)
        if pred.ndim != 3:
            raise RuntimeError(f"Unsupported detect output shape: {getattr(pred, 'shape', None)}")
        pred = np.squeeze(pred, axis=0)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        return pred

    def infer(self, image_bgr: np.ndarray, conf_thres: float, iou_thres: float) -> list[Detection]:
        tensor, image_size = self.preprocess(image_bgr)
        if self.backend == "onnx":
            outputs = self.session.run(self.output_names, {self.input_name: tensor})
        else:
            outputs = self.session.inference(inputs=[tensor])
        pred = self._normalize_pred(outputs)
        expected = 4 + self.num_classes
        if pred.shape[1] != expected:
            raise RuntimeError(f"Unexpected detect output shape {pred.shape}, expected second dim {expected}")

        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + self.num_classes]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]
        keep = scores >= conf_thres
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        boxes = self._xywh_to_xyxy(boxes_xywh, image_size)
        nms_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            nms_boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thres, iou_thres)
        if len(indices) == 0:
            return []
        indices = np.asarray(indices).reshape(-1)

        return [
            Detection(
                box=boxes[idx],
                score=float(scores[idx]),
                class_id=int(class_ids[idx]),
            )
            for idx in indices
        ]

    def _xywh_to_xyxy(self, boxes_xywh: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
        width, height = image_size
        boxes = boxes_xywh.copy().astype(np.float32)
        x_c = boxes[:, 0]
        y_c = boxes[:, 1]
        w = boxes[:, 2]
        h = boxes[:, 3]
        boxes[:, 0] = (x_c - w * 0.5) * (width / self.input_width)
        boxes[:, 1] = (y_c - h * 0.5) * (height / self.input_height)
        boxes[:, 2] = (x_c + w * 0.5) * (width / self.input_width)
        boxes[:, 3] = (y_c + h * 0.5) * (height / self.input_height)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height - 1)
        return boxes

    def release(self) -> None:
        if self.backend == "rknn" and self.session is not None:
            try:
                self.session.release()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 detect on a single image with ONNX or RKNN")
    parser.add_argument("--model", required=True, help="Path to .onnx or .rknn model")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--classes", type=int, required=True, help="Number of classes in the detect model")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--save", default="", help="Optional output image path")
    return parser.parse_args()


def draw(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas = image_bgr.copy()
    for det in detections:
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
    return canvas


def main() -> int:
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Failed to read image: {args.image}")

    runner = YoloV8DetectRunner(args.model, args.classes)
    try:
        detections = runner.infer(image, args.conf_thres, args.iou_thres)
        print(f"detections={len(detections)}")
        for idx, det in enumerate(detections, start=1):
            print(f"det#{idx}: cls={det.class_id} conf={det.score:.4f} box={det.box.tolist()}")

        canvas = draw(image, detections)
        if args.save:
            out = Path(args.save).expanduser().resolve()
            if out.parent and not out.parent.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out), canvas):
                raise SystemExit(f"Failed to save output image: {out}")
            print(f"saved={out}")
        return 0
    finally:
        runner.release()


if __name__ == "__main__":
    raise SystemExit(main())
