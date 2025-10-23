# 弯曲文本检测和矫正系统

这是一个完整的弯曲文本检测和矫正系统，专门用于处理印章、弧形文本等弯曲文本场景。

## 功能特点

- **智能检测**: 基于传统CV和深度学习的弯曲文本检测算法
- **精确矫正**: 使用空间变换技术将弯曲文本矫正为直线文本
- **多种模式**: 支持calibration和homography两种矫正模式
- **批量处理**: 支持单图像和批量图像处理
- **结果拼接**: 自动将多个矫正后的文本拼接成一张图像

## 系统架构

```
输入图像 → 文本检测 → 坐标点提取 → 文本矫正 → 结果拼接 → 输出
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 基本使用

```python
from complete_text_processing import CompleteTextProcessor

# 创建处理器
processor = CompleteTextProcessor()

# 处理单张图像
rectified_images, visualized_image, detected_points = processor.process_single_image(
    "input_image.jpg", 
    "output_dir"
)
```

### 2. 命令行使用

```bash
# 处理单张图像
python complete_text_processing.py --input image.jpg --output output_dir

# 批量处理
python complete_text_processing.py --input image_dir --output output_dir --batch

# 创建演示图像
python complete_text_processing.py --demo

# 使用简单检测方法
python complete_text_processing.py --input image.jpg --simple
```

### 3. 测试系统

```bash
# 运行基本测试
python test_system.py

# 使用自定义图像测试
python test_system.py your_image.jpg
```

## 核心组件

### 1. CurveTextDetector (文本检测器)

- **高级检测方法**: 专门针对印章等圆形文本优化
- **简化检测方法**: 基于传统CV的快速检测
- **输出格式**: `[x1,y1,x2,y2,x3,y3,...]` 顺时针多边形坐标

### 2. AutoRectifier (文本矫正器)

- **空间变换**: 使用虚拟相机参数进行3D到2D变换
- **多种策略**: 支持calibration和homography模式
- **鲁棒性**: 包含Plan B备用方案

### 3. CompleteTextProcessor (完整处理器)

- **端到端处理**: 整合检测和矫正流程
- **批量处理**: 支持目录级别的批量处理
- **结果管理**: 自动保存和组织输出结果

## 输入格式要求

检测算法输出的坐标点格式：
```
[x1, y1, x2, y2, x3, y3, x4, y4, ...]
```
- 按顺时针顺序排列
- (x1, y1) 必须是第一个字符的左上角
- 支持任意数量的顶点（至少3个）

## 输出结果

1. **矫正后的文本图像**: `rectified_text_*.jpg`
2. **检测可视化**: `detection_visualization.jpg`
3. **拼接结果**: `stitched_texts.jpg`

## 参数说明

### 检测参数
- `score_threshold`: 置信度阈值 (默认: 0.5)
- `nms_threshold`: NMS阈值 (默认: 0.3)
- `min_area`: 最小区域面积 (默认: 100)

### 矫正参数
- `mode`: 矫正模式 ('calibration' 或 'homography')
- `ratio_width`: 宽度扩展比例 (默认: 1.0)
- `ratio_height`: 高度扩展比例 (默认: 1.0)
- `loss_thresh`: 损失阈值 (默认: 5.0)

## 使用示例

### 处理印章图像

```python
from complete_text_processing import CompleteTextProcessor

# 创建处理器
processor = CompleteTextProcessor(use_advanced_detection=True)

# 处理印章图像
rectified_images, visualized_image, detected_points = processor.process_single_image(
    "seal_image.jpg",
    "seal_output",
    mode='calibration'
)

print(f"检测到 {len(detected_points)} 个文本区域")
print(f"矫正了 {len(rectified_images)} 个文本")
```

### 批量处理

```python
# 批量处理目录中的所有图像
processor.process_batch_images(
    "input_images/",
    "batch_output/",
    mode='calibration'
)
```

## 注意事项

1. **图像质量**: 建议使用高分辨率、清晰的图像
2. **文本方向**: 系统会自动检测水平和垂直文本
3. **内存使用**: 处理大图像时注意内存使用
4. **GPU支持**: 如有GPU，可修改device参数使用GPU加速

## 故障排除

### 常见问题

1. **检测不到文本**
   - 检查图像质量和对比度
   - 调整检测参数
   - 尝试不同的检测方法

2. **矫正效果不佳**
   - 检查检测到的坐标点是否正确
   - 尝试不同的矫正模式
   - 调整扩展比例参数

3. **内存不足**
   - 减小输入图像尺寸
   - 使用简化检测方法
   - 分批处理图像

## 扩展功能

系统支持以下扩展：

1. **自定义检测模型**: 提供模型路径参数
2. **参数调优**: 根据具体场景调整检测和矫正参数
3. **结果后处理**: 添加OCR识别等后续处理步骤

## 许可证

本项目采用MIT许可证，详见LICENSE文件。