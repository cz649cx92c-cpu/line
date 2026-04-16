#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLOv8-seg ONNX to RKNN for Orange Pi 5 Pro / RK3588"
    )
    parser.add_argument("--onnx", required=True, help="Input ONNX model path")
    parser.add_argument("--output", required=True, help="Output RKNN model path")
    parser.add_argument("--target", default="rk3588", help="Target platform, default: rk3588")
    parser.add_argument(
        "--toolkit-version",
        default="1.5.2",
        help="Human-readable toolkit version note printed in the summary",
    )
    parser.add_argument(
        "--input-size",
        nargs=2,
        type=int,
        default=[640, 640],
        metavar=("WIDTH", "HEIGHT"),
        help="Model input size, default: 640 640",
    )
    parser.add_argument(
        "--input-name",
        default="images",
        help="ONNX input tensor name, default: images",
    )
    parser.add_argument("--quantize", action="store_true", help="Enable quantization")
    parser.add_argument("--no-quantize", action="store_true", help="Disable quantization explicitly")
    parser.add_argument("--dataset", default="", help="Calibration dataset txt file when quantizing")
    parser.add_argument(
        "--mean-values",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("R", "G", "B"),
        help="Mean values for RGB input, default: 0 0 0",
    )
    parser.add_argument(
        "--std-values",
        nargs=3,
        type=float,
        default=[255.0, 255.0, 255.0],
        metavar=("R", "G", "B"),
        help="Std values for RGB input, default: 255 255 255",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose RKNN logs")
    return parser.parse_args()


def resolve_quantize(args: argparse.Namespace) -> bool:
    if args.quantize and args.no_quantize:
        raise SystemExit("Use either --quantize or --no-quantize, not both")
    if args.quantize:
        return True
    if args.no_quantize:
        return False
    return False


def ensure_inputs(args: argparse.Namespace, do_quantize: bool) -> tuple[Path, Path]:
    onnx_path = Path(args.onnx).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not onnx_path.exists():
        raise SystemExit(f"ONNX model not found: {onnx_path}")
    if output_path.parent and not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)

    if do_quantize:
        if not args.dataset:
            raise SystemExit("Quantization enabled, but --dataset was not provided")
        dataset_path = Path(args.dataset).expanduser().resolve()
        if not dataset_path.exists():
            raise SystemExit(f"Dataset txt not found: {dataset_path}")

    return onnx_path, output_path


def main() -> int:
    args = parse_args()
    do_quantize = resolve_quantize(args)
    onnx_path, output_path = ensure_inputs(args, do_quantize)

    width, height = args.input_size
    if width <= 0 or height <= 0:
        raise SystemExit("Input size must be positive")

    rknn = RKNN(verbose=args.verbose)
    try:
        print("[1/4] Configuring RKNN...")
        ret = rknn.config(
            target_platform=args.target,
            mean_values=[args.mean_values],
            std_values=[args.std_values],
        )
        if ret != 0:
            raise SystemExit(f"rknn.config failed: {ret}")

        print("[2/4] Loading ONNX...")
        ret = rknn.load_onnx(
            model=str(onnx_path),
            inputs=[args.input_name],
            input_size_list=[[3, height, width]],
        )
        if ret != 0:
            raise SystemExit(f"rknn.load_onnx failed: {ret}")

        print("[3/4] Building RKNN...")
        build_kwargs = {
            "do_quantization": do_quantize,
        }
        if do_quantize:
            build_kwargs["dataset"] = args.dataset
        ret = rknn.build(**build_kwargs)
        if ret != 0:
            raise SystemExit(f"rknn.build failed: {ret}")

        print("[4/4] Exporting RKNN...")
        ret = rknn.export_rknn(str(output_path))
        if ret != 0:
            raise SystemExit(f"rknn.export_rknn failed: {ret}")

        print("Export complete")
        print(f"  onnx            : {onnx_path}")
        print(f"  output          : {output_path}")
        print(f"  target          : {args.target}")
        print(f"  toolkit_version : {args.toolkit_version}")
        print(f"  input_name      : {args.input_name}")
        print(f"  input_size      : {width}x{height}")
        print(f"  quantized       : {do_quantize}")
        print(f"  mean_values     : {args.mean_values}")
        print(f"  std_values      : {args.std_values}")
        if do_quantize:
            print(f"  dataset         : {args.dataset}")
        return 0
    finally:
        rknn.release()


if __name__ == "__main__":
    raise SystemExit(main())
