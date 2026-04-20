from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from contextlib import contextmanager
import time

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
class SegmentationDetection:
    box: np.ndarray
    score: float
    class_id: int
    mask: np.ndarray


class YoloSegOnnx:
    def __init__(
        self,
        model_path: str | Path,
        num_classes: int,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        mask_thres: float = 0.5,
        npu_cores: str = "0_1_2",
    ) -> None:
        self.model_path = str(model_path)
        self.model_suffix = Path(self.model_path).suffix.lower()
        self.num_classes = int(num_classes)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.mask_thres = float(mask_thres)
        self.npu_cores = str(npu_cores).lower()
        self.backend = ""
        self.session: Any = None
        self.input_name = ""
        self.output_names: list[str] = []
        self.input_height = 640
        self.input_width = 640
        self.last_timings_ms: dict[str, float] = {}

        if self.model_suffix == ".onnx":
            if ort is None:
                raise RuntimeError("onnxruntime is not available, cannot load .onnx model")
            self.backend = "onnx"
            providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            self.input_meta = self.session.get_inputs()[0]
            self.input_name = self.input_meta.name
            self.output_names = [item.name for item in self.session.get_outputs()]

            input_shape = self.input_meta.shape
            self.input_height = int(input_shape[2])
            self.input_width = int(input_shape[3])
        elif self.model_suffix == ".rknn":
            if RKNNLite is None:
                raise RuntimeError("rknnlite is not available, cannot load .rknn model")
            self.backend = "rknn"
            self.session = RKNNLite()
            with self._mute_native_output():
                load_code = self.session.load_rknn(self.model_path)
            if load_code != 0:
                raise RuntimeError(f"RKNN load_rknn failed with code {load_code}")
            with self._mute_native_output():
                init_code = self.session.init_runtime(core_mask=self._resolve_rknn_core_mask())
            if init_code != 0:
                raise RuntimeError(f"RKNN init_runtime failed with code {init_code}")
        else:
            raise RuntimeError(f"Unsupported model suffix: {self.model_suffix}")

    @contextmanager
    def _mute_native_output(self):
        if self.backend != "rknn":
            yield
            return

        stdout_fd = os.dup(1)
        stderr_fd = os.dup(2)
        try:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                os.dup2(devnull.fileno(), 1)
                os.dup2(devnull.fileno(), 2)
                yield
        finally:
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)

    def _resolve_rknn_core_mask(self) -> Any:
        if self.backend != "rknn" or RKNNLite is None:
            return None
        mapping = {
            "auto": "NPU_CORE_AUTO",
            "0": "NPU_CORE_0",
            "1": "NPU_CORE_1",
            "2": "NPU_CORE_2",
            "0_1": "NPU_CORE_0_1",
            "1_2": "NPU_CORE_1_2",
            "0_1_2": "NPU_CORE_0_1_2",
        }
        attr_name = mapping.get(self.npu_cores, "NPU_CORE_0_1_2")
        return getattr(RKNNLite, attr_name, RKNNLite.NPU_CORE_AUTO)

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(image_rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        if self.backend == "onnx":
            tensor = resized.astype(np.float32) / 255.0
            tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
            return tensor, (width, height)
        if self.backend == "rknn":
            tensor = np.expand_dims(resized.astype(np.uint8), axis=0)
            return tensor, (width, height)
        raise RuntimeError(f"Unsupported backend: {self.backend}")

    def _normalize_outputs(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        pred = None
        proto = None
        output_shapes: list[tuple[int, ...] | None] = []
        for output in outputs:
            if output.ndim == 4 and output.shape[-1] == 1:
                output = np.squeeze(output, axis=-1)
            output_shapes.append(getattr(output, "shape", None))
            if output.ndim == 3:
                pred = output
            elif output.ndim == 4:
                proto = output
        if pred is None or proto is None:
            raise RuntimeError(f"Unsupported model outputs, shapes={output_shapes}")
        pred = np.squeeze(pred, axis=0)
        proto = np.squeeze(proto, axis=0)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        return pred, proto

    def _boxes_from_xywh(self, boxes_xywh: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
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

    def _build_mask(
        self,
        coeff: np.ndarray,
        proto: np.ndarray,
        box_xyxy: np.ndarray,
        image_size: tuple[int, int],
    ) -> np.ndarray:
        mask_channels, proto_h, proto_w = proto.shape
        proto_flat = proto.reshape(mask_channels, -1)
        mask = coeff @ proto_flat
        mask = 1.0 / (1.0 + np.exp(-mask))
        mask = mask.reshape(proto_h, proto_w)
        mask = cv2.resize(mask, image_size, interpolation=cv2.INTER_LINEAR)

        x1, y1, x2, y2 = box_xyxy.astype(int)
        image_w, image_h = image_size
        x1 = int(np.clip(x1, 0, image_w - 1))
        x2 = int(np.clip(x2, 0, image_w - 1))
        y1 = int(np.clip(y1, 0, image_h - 1))
        y2 = int(np.clip(y2, 0, image_h - 1))
        crop = np.zeros_like(mask, dtype=np.uint8)
        if x2 > x1 and y2 > y1:
            crop[y1:y2, x1:x2] = 1
        binary = np.where((mask >= self.mask_thres) & (crop > 0), 255, 0).astype(np.uint8)
        return binary

    def _build_mask_fast(
        self,
        coeff: np.ndarray,
        proto_flat: np.ndarray,
        proto_shape: tuple[int, int, int],
        box_xyxy: np.ndarray,
        image_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        _, proto_h, proto_w = proto_shape
        image_w, image_h = image_size

        mask_small = coeff @ proto_flat
        mask_small = mask_small.astype(np.float32, copy=False)
        np.negative(mask_small, out=mask_small)
        np.exp(mask_small, out=mask_small)
        mask_small += 1.0
        np.reciprocal(mask_small, out=mask_small)
        mask_small = mask_small.reshape(proto_h, proto_w)

        x1, y1, x2, y2 = box_xyxy.astype(np.float32)
        x1 = float(np.clip(x1, 0, image_w - 1))
        x2 = float(np.clip(x2, 0, image_w - 1))
        y1 = float(np.clip(y1, 0, image_h - 1))
        y2 = float(np.clip(y2, 0, image_h - 1))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 0), dtype=np.uint8), np.zeros((4,), dtype=np.int32)

        sx = proto_w / image_w
        sy = proto_h / image_h

        px1 = int(np.clip(np.floor(x1 * sx), 0, proto_w - 1))
        px2 = int(np.clip(np.ceil(x2 * sx), px1 + 1, proto_w))
        py1 = int(np.clip(np.floor(y1 * sy), 0, proto_h - 1))
        py2 = int(np.clip(np.ceil(y2 * sy), py1 + 1, proto_h))

        crop_small = mask_small[py1:py2, px1:px2]
        if crop_small.size == 0:
            return np.zeros((0, 0), dtype=np.uint8), np.zeros((4,), dtype=np.int32)

        bx1, by1, bx2, by2 = map(int, map(round, [x1, y1, x2, y2]))
        bx1 = max(0, min(image_w - 1, bx1))
        bx2 = max(bx1 + 1, min(image_w, bx2))
        by1 = max(0, min(image_h - 1, by1))
        by2 = max(by1 + 1, min(image_h, by2))

        box_w = bx2 - bx1
        box_h = by2 - by1
        crop_resized = cv2.resize(crop_small, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
        crop_bin = cv2.compare(crop_resized, self.mask_thres, cv2.CMP_GE)
        box_int = np.asarray([bx1, by1, bx2, by2], dtype=np.int32)
        return crop_bin, box_int

    def raw_outputs(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tick = time.perf_counter()
        tensor, _image_size = self._preprocess(image_bgr)
        preprocess_ms = (time.perf_counter() - tick) * 1000.0

        tick = time.perf_counter()
        if self.backend == "onnx":
            raw_outputs = self.session.run(self.output_names, {self.input_name: tensor})
        elif self.backend == "rknn":
            with self._mute_native_output():
                raw_outputs = self.session.inference(inputs=[tensor])
        else:
            raise RuntimeError(f"Unsupported backend: {self.backend}")
        session_ms = (time.perf_counter() - tick) * 1000.0

        tick = time.perf_counter()
        pred, proto = self._normalize_outputs(raw_outputs)
        postprocess_ms = (time.perf_counter() - tick) * 1000.0
        self.last_timings_ms = {
            "preprocess": preprocess_ms,
            "session": session_ms,
            "postprocess": postprocess_ms,
        }
        return pred, proto

    def infer(self, image_bgr: np.ndarray, target_class: int | None = None) -> list[SegmentationDetection]:
        image_size = (image_bgr.shape[1], image_bgr.shape[0])
        pred, proto = self.raw_outputs(image_bgr)
        preprocess_ms = float(self.last_timings_ms.get("preprocess", 0.0))
        session_ms = float(self.last_timings_ms.get("session", 0.0))
        tick = time.perf_counter()

        nm = proto.shape[0]
        expected = 4 + self.num_classes + nm
        if pred.shape[1] != expected:
            raise RuntimeError(
                f"Model output shape mismatch: got {pred.shape[1]}, expected {expected} "
                f"(4 box + {self.num_classes} cls + {nm} mask coeff)"
            )

        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + self.num_classes]
        mask_coeffs = pred[:, 4 + self.num_classes:]

        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

        keep = scores >= self.conf_thres
        if target_class is not None:
            keep &= class_ids == int(target_class)
        if not np.any(keep):
            return []

        boxes = self._boxes_from_xywh(boxes_xywh[keep], image_size)
        scores = scores[keep]
        class_ids = class_ids[keep]
        coeffs = mask_coeffs[keep]

        nms_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            nms_boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf_thres, self.iou_thres)
        if len(indices) == 0:
            self.last_timings_ms = {
                "preprocess": preprocess_ms,
                "session": session_ms,
                "postprocess": (time.perf_counter() - tick) * 1000.0,
            }
            return []
        indices = np.asarray(indices).reshape(-1)
        indices = sorted(indices.tolist(), key=lambda i: float(scores[i]), reverse=True)
        indices = indices[:1]
        proto_flat = proto.reshape(proto.shape[0], -1)
        proto_shape = tuple(proto.shape)

        detections: list[SegmentationDetection] = []
        for idx in indices:
            mask, box = self._build_mask_fast(coeffs[idx], proto_flat, proto_shape, boxes[idx], image_size)
            if mask.size == 0:
                continue
            detections.append(
                SegmentationDetection(
                    box=box,
                    score=float(scores[idx]),
                    class_id=int(class_ids[idx]),
                    mask=mask,
                )
            )
        self.last_timings_ms = {
            "preprocess": preprocess_ms,
            "session": session_ms,
            "postprocess": (time.perf_counter() - tick) * 1000.0,
        }
        return detections

    def release(self) -> None:
        if self.backend == "rknn" and self.session is not None:
            try:
                self.session.release()
            except Exception:
                pass

    def __del__(self) -> None:
        self.release()
