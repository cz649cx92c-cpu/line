# RKNN Detect Validate

这个目录用于做最小化的 `detect onnx -> rknn` 验证，目标是快速判断：

- `RKNN/NPU` 链路本身是否正常
- 还是只有 `YOLOv8-seg` 在板端执行不稳定

推荐你先拿一个更简单的 `YOLOv8 detect` 模型来测试。只要 detect 模型在板端能稳定出框，就说明 NPU 环境基本可用，问题更可能集中在 `seg` 模型图本身。

## 文件

```text
rknn_detect_validate/
  README.md
  convert_yolov8_detect_to_rknn.py
  run_yolov8_detect_single_frame.py
```

## 步骤 1：在 Ubuntu PC 转换 detect ONNX

建议环境：

- `rknn-toolkit2 1.4.0`
- Python 3.8 / 3.10

先导出非量化 FP 版本：

```bash
python3 convert_yolov8_detect_to_rknn.py \
  --onnx /path/to/detect.onnx \
  --output /path/to/detect_fp.rknn \
  --target rk3588 \
  --input-size 640 640 \
  --no-quantize
```

## 步骤 2：在 Orange Pi 上做单帧对比

先用 ONNX 跑单帧：

```bash
python3 run_yolov8_detect_single_frame.py \
  --model /path/to/detect.onnx \
  --image /path/to/test.jpg \
  --classes 1 \
  --conf-thres 0.25 \
  --save /path/to/test_detect_onnx.jpg
```

再用 RKNN 跑同一张图：

```bash
python3 run_yolov8_detect_single_frame.py \
  --model /path/to/detect_fp.rknn \
  --image /path/to/test.jpg \
  --classes 1 \
  --conf-thres 0.25 \
  --save /path/to/test_detect_rknn.jpg
```

## 结果判断

如果出现下面这些情况：

- `onnx` 能出框
- `rknn` 能出框

说明：

- 板端 RKNN 链路基本正常
- 你之前的问题更可能是 `seg` 模型图兼容性差

如果出现：

- `onnx` 能出框
- `rknn` 不出框
- 或 `rknn` 报 `failed to submit`

说明：

- 问题不只是 `seg`
- 可能是当前 `runtime/driver`、模型导出方式、或 detect 模型本身也和板端不兼容

## 备注

1. 这个脚本只做最小验证，不追求完整工程化。
2. 推理后处理按常见 `YOLOv8 detect` 输出格式写，适合快速判断链路是否通。
3. 如果你的 detect 模型输出是特殊定制格式，我可以再帮你对接。
