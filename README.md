# line

这个工程用于在小车行驶时，基于语义分割结果提取植株间通道的中线。

当前实现流程：

1. 读取 `YOLOv8-seg` 导出的 `ONNX` 模型。
2. 对摄像头、视频或图片做实时分割，提取目标通道掩膜。
3. 在图像下半部分统计左右边界点。
4. 分别拟合左右边界延长线。
5. 用图像底边中点和左右延长线交点定义中线。

你描述的规则里有两点：

- 点 1：梯形底部的中点。
- 点 2：梯形近处两条边的延长线交点。

本工程已经按这个思路实现，并提供可视化结果。

## 目录

```text
line/
  main.py
  requirements.txt
  models/
  line_core/
    __init__.py
    geometry.py
    pipeline.py
    yolo_seg_onnx.py
```

## 安装依赖

```bash
cd /root/ugv/line
pip install -r requirements.txt
```

## 运行示例

摄像头：

```bash
cd /root/ugv/line
python3 main.py \
  --model ./models/your_model.onnx \
  --source 0 \
  --classes 1 \
  --target-class 0
```

视频：

```bash
python3 main.py \
  --model ./models/your_model.onnx \
  --source ./demo.mp4 \
  --classes 1 \
  --target-class 0
```

图片：

```bash
python3 main.py \
  --model ./models/your_model.onnx \
  --source ./demo.jpg \
  --classes 1 \
  --target-class 0 \
  --save ./output.jpg
```

## 主要参数

- `--model`: ONNX 模型路径
- `--source`: 输入源，支持摄像头编号、视频路径、图片路径
- `--classes`: 模型类别数
- `--target-class`: 作为通道的目标类别 id
- `--conf-thres`: 置信度阈值
- `--iou-thres`: NMS 阈值
- `--mask-thres`: 掩膜二值化阈值
- `--near-bottom-ratio`: 只用图像底部多少比例去拟合近处两条边

## 输出说明

画面中会叠加：

- 绿色区域：语义分割后的通道掩膜
- 蓝色/橙色线：左右边界拟合线
- 红色线：求出的通道中线
- 黄色点：梯形底部中点
- 紫色点：近处两边延长线交点

## 注意

1. 这个版本假设分割目标就是“可通行路径”或“垄间通道”。
2. 如果你的模型输出类别不止 1 类，需要把 `--target-class` 改成通道类别对应的 id。
3. 不同 YOLOv8-seg 导出参数可能导致 ONNX 输出维度略有差异，这个工程已经兼容常见的两种张量排布，但如果你的模型导出方式特别特殊，我可以继续帮你对接。
