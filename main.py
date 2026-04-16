#!/usr/bin/env python3
from __future__ import annotations

import argparse
import queue
from pathlib import Path
import threading
import time

import cv2

from line_core.pipeline import CenterlinePipeline


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ThreadedVideoReader:
    def __init__(self, source_text: str, max_queue_size: int = 2) -> None:
        self.capture = open_source(source_text)
        self.queue: queue.Queue[tuple[int, cv2.typing.MatLike] | None] = queue.Queue(maxsize=max_queue_size)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> "ThreadedVideoReader":
        if not self.capture.isOpened():
            raise RuntimeError("Failed to open source")
        self.thread = threading.Thread(target=self._worker, name="video-reader", daemon=True)
        self.thread.start()
        return self

    def _worker(self) -> None:
        frame_index = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    break
                frame_index += 1
                item = (frame_index, frame)
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        try:
                            self.queue.get_nowait()
                        except queue.Empty:
                            pass
        finally:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass

    def read(self, timeout: float = 0.5) -> tuple[int, cv2.typing.MatLike] | None:
        while True:
            try:
                item = self.queue.get(timeout=timeout)
                return item
            except queue.Empty:
                if self.stop_event.is_set():
                    return None

    def release(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.capture.release()


class InferenceWorker:
    def __init__(self, pipeline: CenterlinePipeline, max_input_size: int = 1, max_output_size: int = 2) -> None:
        self.pipeline = pipeline
        self.input_queue: queue.Queue[tuple[int, cv2.typing.MatLike] | None] = queue.Queue(maxsize=max_input_size)
        self.output_queue: queue.Queue[tuple[int, any, float] | None] = queue.Queue(maxsize=max_output_size)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> "InferenceWorker":
        self.thread = threading.Thread(target=self._worker, name="infer-worker", daemon=True)
        self.thread.start()
        return self

    def submit(self, frame_index: int, frame: cv2.typing.MatLike) -> None:
        item = (frame_index, frame)
        while not self.stop_event.is_set():
            try:
                self.input_queue.put(item, timeout=0.05)
                return
            except queue.Full:
                try:
                    self.input_queue.get_nowait()
                except queue.Empty:
                    pass

    def _worker(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    item = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                frame_index, frame = item
                tick = time.perf_counter()
                result = self.pipeline.process(frame)
                infer_fps = 0.0
                dt = time.perf_counter() - tick
                if dt > 1e-6:
                    infer_fps = 1.0 / dt
                output_item = (frame_index, result, infer_fps)
                while not self.stop_event.is_set():
                    try:
                        self.output_queue.put(output_item, timeout=0.05)
                        break
                    except queue.Full:
                        try:
                            self.output_queue.get_nowait()
                        except queue.Empty:
                            pass
        finally:
            try:
                self.output_queue.put_nowait(None)
            except queue.Full:
                pass

    def get(self, timeout: float = 0.5):
        while True:
            try:
                return self.output_queue.get(timeout=timeout)
            except queue.Empty:
                if self.stop_event.is_set():
                    return None

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.input_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.thread is not None:
            self.thread.join(timeout=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop-row centerline extraction with YOLOv8-seg ONNX")
    parser.add_argument("--model", required=True, help="Path to YOLOv8-seg ONNX model")
    parser.add_argument("--source", required=True, help="Camera index, image path, or video path")
    parser.add_argument("--classes", type=int, required=True, help="Number of segmentation classes in the model")
    parser.add_argument("--target-class", type=int, default=0, help="Target class id for the row corridor")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--mask-thres", type=float, default=0.5, help="Mask binarization threshold")
    parser.add_argument(
        "--near-bottom-ratio",
        type=float,
        default=0.45,
        help="Use only the bottom portion of the mask to fit near-field left/right boundaries",
    )
    parser.add_argument(
        "--segment-bottom-ratio",
        type=float,
        default=1.0,
        help="Only run segmentation on the bottom portion of the frame, e.g. 0.75 for bottom 3/4",
    )
    parser.add_argument(
        "--npu-cores",
        default="0_1_2",
        choices=["auto", "0", "1", "2", "0_1", "1_2", "0_1_2"],
        help="RKNN NPU core mask; ignored for ONNX models",
    )
    parser.add_argument(
        "--cv-threads",
        type=int,
        default=1,
        help="OpenCV CPU thread count to reduce CPU usage during preprocessing/postprocessing",
    )
    parser.add_argument("--debug", action="store_true", help="Print per-frame detection and centerline debug info")
    parser.add_argument("--draw-boxes", action="store_true", help="Draw detection boxes and cls/conf labels")
    parser.add_argument("--draw-mask", action="store_true", help="Draw the green segmentation mask overlay")
    parser.add_argument("--infer-only", action="store_true", help="Only run model forward inference without mask/centerline postprocessing")
    parser.add_argument("--save", default="", help="Optional output path for an image or video")
    parser.add_argument("--no-show", action="store_true", help="Run without cv2.imshow")
    return parser.parse_args()


def open_source(source_text: str) -> cv2.VideoCapture:
    if source_text.isdigit():
        return cv2.VideoCapture(int(source_text))
    return cv2.VideoCapture(source_text)


def is_image_path(path_text: str) -> bool:
    return Path(path_text).suffix.lower() in IMAGE_SUFFIXES


def ensure_parent(path_text: str) -> None:
    path = Path(path_text)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def run_image(
    pipeline: CenterlinePipeline,
    source: str,
    save_path: str,
    no_show: bool,
) -> int:
    frame = cv2.imread(source)
    if frame is None:
        raise RuntimeError(f"Failed to read image: {source}")
    result = pipeline.process(frame)

    if save_path:
        ensure_parent(save_path)
        if not cv2.imwrite(save_path, result.overlay):
            raise RuntimeError(f"Failed to save image to: {save_path}")

    if not no_show:
        cv2.imshow("line_center", result.overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_stream(
    pipeline: CenterlinePipeline,
    source: str,
    save_path: str,
    no_show: bool,
) -> int:
    reader = ThreadedVideoReader(source).start()
    if not reader.capture.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")
    worker = InferenceWorker(pipeline).start()

    writer = None
    try:
        width = int(reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps = reader.capture.get(cv2.CAP_PROP_FPS)
        if fps <= 1.0 or fps > 240.0:
            fps = 20.0

        if save_path:
            ensure_parent(save_path)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open video writer: {save_path}")

        while True:
            item = reader.read()
            if item is None:
                break
            frame_index, frame = item
            worker.submit(frame_index, frame)

            output = worker.get()
            if output is None:
                break
            _, result, infer_fps = output

            cv2.putText(
                result.overlay,
                f"infer_fps={infer_fps:.1f}",
                (18, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(result.overlay)

            if not no_show:
                cv2.imshow("line_center", result.overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        worker.stop()
        reader.release()
        if writer is not None:
            writer.release()
        if not no_show:
            cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = parse_args()
    cv_threads = max(1, int(args.cv_threads))
    cv2.setNumThreads(cv_threads)
    cv2.setUseOptimized(True)
    pipeline = CenterlinePipeline(
        model_path=args.model,
        num_classes=args.classes,
        target_class=args.target_class,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        mask_thres=args.mask_thres,
        near_bottom_ratio=args.near_bottom_ratio,
        segment_bottom_ratio=args.segment_bottom_ratio,
        npu_cores=args.npu_cores,
        debug=args.debug,
        draw_boxes=args.draw_boxes,
        draw_mask=args.draw_mask,
        infer_only=args.infer_only,
    )

    if is_image_path(args.source):
        return run_image(
            pipeline,
            args.source,
            args.save,
            args.no_show,
        )
    return run_stream(
        pipeline,
        args.source,
        args.save,
        args.no_show,
    )


if __name__ == "__main__":
    raise SystemExit(main())
