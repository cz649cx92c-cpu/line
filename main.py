#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from line_core.pipeline import MaskPipeline


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8-seg binary mask display on Orange Pi")
    parser.add_argument("--model", required=True, help="Path to .rknn or .onnx model")
    parser.add_argument("--source", required=True, help="Camera index, image path, or video path")
    parser.add_argument("--classes", type=int, required=True, help="Number of segmentation classes")
    parser.add_argument("--target-class", type=int, default=0, help="Target segmentation class id")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--mask-thres", type=float, default=0.5, help="Mask threshold")
    parser.add_argument("--center-width-ratio", type=float, default=1.0, help="Process only the center width ratio of image")
    parser.add_argument(
        "--npu-cores",
        default="0_1_2",
        choices=["auto", "0", "1", "2", "0_1", "1_2", "0_1_2"],
        help="RKNN NPU core mask",
    )
    parser.add_argument("--cv-threads", type=int, default=1, help="OpenCV CPU thread count")
    parser.add_argument("--max-fps", type=float, default=5.0, help="Limit processing rate to at most this many frames per second")
    parser.add_argument("--debug", action="store_true", help="Print per-frame debug info")
    parser.add_argument("--show", action="store_true", help="Show GUI window")
    parser.add_argument("--window-width", type=int, default=1280, help="GUI window width")
    parser.add_argument("--window-height", type=int, default=720, help="GUI window height")
    parser.add_argument("--save", default="", help="Optional output image/video path")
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


def setup_window(show: bool, width: int, height: int) -> None:
    if not show:
        return
    cv2.namedWindow("line_mask", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("line_mask", max(1, int(width)), max(1, int(height)))


def run_image(
    pipeline: MaskPipeline,
    source: str,
    save_path: str,
    show: bool,
    window_width: int,
    window_height: int,
) -> int:
    frame = cv2.imread(source)
    if frame is None:
        raise RuntimeError(f"Failed to read image: {source}")

    tick = time.perf_counter()
    result = pipeline.process(frame)
    process_ms = (time.perf_counter() - tick) * 1000.0
    infer_fps = 1000.0 / max(1e-6, process_ms)
    overlay = None
    render_ms = 0.0
    if save_path or show:
        render_tick = time.perf_counter()
        overlay = pipeline.render_result(result, infer_fps=infer_fps)
        render_ms = (time.perf_counter() - render_tick) * 1000.0

    if pipeline.debug:
        print(
            f"[profile] decode_ms=0.0 process_ms={process_ms:.1f} render_ms={render_ms:.1f} "
            f"infer_ms={result.timings_ms.get('infer', 0.0):.1f} "
            f"preprocess_ms={result.timings_ms.get('preprocess', 0.0):.1f} "
            f"session_ms={result.timings_ms.get('session', 0.0):.1f} "
            f"postprocess_ms={result.timings_ms.get('postprocess', 0.0):.1f}",
            flush=True,
        )

    if save_path:
        assert overlay is not None
        ensure_parent(save_path)
        if not cv2.imwrite(save_path, overlay):
            raise RuntimeError(f"Failed to save image to: {save_path}")

    if show:
        assert overlay is not None
        setup_window(show, window_width, window_height)
        cv2.imshow("line_mask", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_stream(
    pipeline: MaskPipeline,
    source: str,
    save_path: str,
    show: bool,
    window_width: int,
    window_height: int,
    max_fps: float,
) -> int:
    capture = open_source(source)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")

    writer = None
    try:
        setup_window(show, window_width, window_height)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 1.0 or fps > 240.0:
            fps = 20.0

        if save_path:
            ensure_parent(save_path)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open video writer: {save_path}")

        min_frame_interval = 0.0 if max_fps <= 0 else 1.0 / float(max_fps)
        next_deadline = 0.0
        last_frame_done = 0.0

        while True:
            if min_frame_interval > 0.0:
                now = time.perf_counter()
                if next_deadline == 0.0:
                    next_deadline = now
                wait_s = next_deadline - now
                if wait_s > 0.0:
                    time.sleep(wait_s)
                next_deadline += min_frame_interval

            decode_tick = time.perf_counter()
            ok, frame = capture.read()
            decode_ms = (time.perf_counter() - decode_tick) * 1000.0
            if not ok or frame is None:
                break

            tick = time.perf_counter()
            result = pipeline.process(frame)
            process_ms = (time.perf_counter() - tick) * 1000.0
            now_done = time.perf_counter()
            if last_frame_done > 0.0:
                actual_fps = 1.0 / max(1e-6, now_done - last_frame_done)
            else:
                actual_fps = 1000.0 / max(1e-6, process_ms)
            if max_fps > 0:
                actual_fps = min(actual_fps, float(max_fps))
            infer_fps = actual_fps
            overlay = None
            render_ms = 0.0
            if writer is not None or show:
                render_tick = time.perf_counter()
                overlay = pipeline.render_result(result, infer_fps=infer_fps)
                render_ms = (time.perf_counter() - render_tick) * 1000.0

            if pipeline.debug:
                print(
                    f"[profile] decode_ms={decode_ms:.1f} process_ms={process_ms:.1f} render_ms={render_ms:.1f} "
                    f"infer_ms={result.timings_ms.get('infer', 0.0):.1f} "
                    f"preprocess_ms={result.timings_ms.get('preprocess', 0.0):.1f} "
                    f"session_ms={result.timings_ms.get('session', 0.0):.1f} "
                    f"postprocess_ms={result.timings_ms.get('postprocess', 0.0):.1f}",
                    flush=True,
                )

            if writer is not None:
                assert overlay is not None
                writer.write(overlay)
            if show:
                assert overlay is not None
                cv2.imshow("line_mask", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            last_frame_done = time.perf_counter()
            if min_frame_interval > 0.0:
                now = time.perf_counter()
                if now - next_deadline > min_frame_interval:
                    next_deadline = now
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = parse_args()
    cv2.setNumThreads(max(1, int(args.cv_threads)))
    cv2.setUseOptimized(True)

    pipeline = MaskPipeline(
        model_path=args.model,
        num_classes=args.classes,
        target_class=args.target_class,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        mask_thres=args.mask_thres,
        npu_cores=args.npu_cores,
        center_width_ratio=args.center_width_ratio,
        debug=args.debug,
    )

    try:
        if is_image_path(args.source):
            return run_image(
                pipeline,
                args.source,
                args.save,
                args.show,
                args.window_width,
                args.window_height,
            )
        return run_stream(
            pipeline,
            args.source,
            args.save,
            args.show,
            args.window_width,
            args.window_height,
            args.max_fps,
        )
    except KeyboardInterrupt:
        if args.show:
            cv2.destroyAllWindows()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
