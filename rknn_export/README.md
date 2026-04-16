# RKNN Export

这个目录用于在 Ubuntu PC 上把 `YOLOv8-seg ONNX` 转成给 Orange Pi 5 Pro / RK3588 使用的 `RKNN` 模型。

这版说明已经按我们当前验证过的环境重写：

- 板端 SoC：`rk3588`
- 板端 runtime：`librknnrt 1.5.2`
- 推荐 PC 端工具链：`rknn-toolkit2 1.5.2`
- 当前模型输入约定：`RGB + 640x640 + NCHW + image/255.0`

## 目录

```text
rknn_export/
  convert_yolov8_seg_to_rknn.py
  dataset_template.txt
  README.md
```

## 推荐环境

建议在 Ubuntu x86_64 电脑上使用：

- Ubuntu 20.04 / 22.04
- Python 3.8 或 3.10
- `rknn-toolkit2 1.5.2`

## 先转非量化 FP 模型

先验证功能，不要一开始就做 INT8。

```bash
python3 convert_yolov8_seg_to_rknn.py \
  --onnx /path/to/best.onnx \
  --output /path/to/best_fp_152_nchw.rknn \
  --target rk3588 \
  --toolkit-version 1.5.2 \
  --input-size 640 640 \
  --input-name images \
  --no-quantize
```

## 再转量化模型

先准备校准集文件，每行一张图片绝对路径：

```text
/data/calib/0001.jpg
/data/calib/0002.jpg
/data/calib/0003.jpg
```

然后执行：

```bash
python3 convert_yolov8_seg_to_rknn.py \
  --onnx /path/to/best.onnx \
  --output /path/to/best_int8_152_nchw.rknn \
  --target rk3588 \
  --toolkit-version 1.5.2 \
  --input-size 640 640 \
  --input-name images \
  --quantize \
  --dataset /path/to/dataset.txt
```

## 参数说明

- `--onnx`: 输入 ONNX 模型路径
- `--output`: 输出 RKNN 模型路径
- `--target`: 目标平台，默认 `rk3588`
- `--toolkit-version`: 仅用于写入导出备注，默认 `1.5.2`
- `--input-size`: 输入尺寸，默认 `640 640`
- `--input-name`: ONNX 输入名，默认 `images`
- `--quantize`: 开启量化
- `--no-quantize`: 显式关闭量化
- `--dataset`: 量化校准集文本文件
- `--mean-values`: 预处理均值，默认 `0 0 0`
- `--std-values`: 预处理标准差，默认 `255 255 255`
- `--verbose`: 打开 RKNN 构建日志

## 当前预处理约定

这版脚本是按你现在板端 Python 推理代码对齐的：

- 输入颜色：`RGB`
- 输入尺寸：`640x640`
- 输入布局：`NCHW`
- 归一化：`image / 255.0`

对应到 RKNN 配置就是：

- `mean_values=[[0, 0, 0]]`
- `std_values=[[255, 255, 255]]`

## 重要提醒

1. 这版脚本默认假设你的 ONNX 输入名就是 `images`。如果不是，就用 `--input-name` 改掉。
2. 我们已经验证过：`1.4.x` 生成的 `rknn` 在你板子上容易出现 `failed to submit`，当前建议统一使用 `1.5.2` 工具链。
3. 我们也验证过：即使 `rknn` 能跑起来，分割结果仍可能和 `onnx` 有明显偏差。这通常不是这份脚本单独造成的，还要继续检查：
   - 转换时是否做了额外预处理
   - ONNX 导出方式
   - `RGB/BGR`
   - `NCHW/NHWC`
   - 量化是否引入明显漂移
4. 先用 `FP` 非量化模型对齐 `onnx`，再考虑 INT8。

## 当前建议

推荐优先使用已经在板端 CPU 上验证过效果正常的 `best.onnx` 来转换。

如果后面你愿意，我们还可以继续把这套脚本扩展成：

- 自动输出带时间戳的文件名
- 自动记录本次转换参数到旁边的 `.json`
- 自动生成一份板端验证命令说明
