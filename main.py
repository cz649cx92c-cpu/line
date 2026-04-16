#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from line_core.pipeline import CenterlinePipeline


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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
    parser.add_argument("--debug", action="store_true", help="Print per-frame detection and centerline debug info")
    parser.add_argument("--draw-boxes", action="store_true", help="Draw detection boxes and cls/conf labels")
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
    capture = open_source(source)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")

    writer = None
    try:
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

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            result = pipeline.process(frame)
            if writer is not None:
                writer.write(result.overlay)

            if not no_show:
                cv2.imshow("line_center", result.overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not no_show:
            cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = parse_args()
    pipeline = CenterlinePipeline(
        model_path=args.model,
        num_classes=args.classes,
        target_class=args.target_class,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        mask_thres=args.mask_thres,
        near_bottom_ratio=args.near_bottom_ratio,
        debug=args.debug,
        draw_boxes=args.draw_boxes,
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
