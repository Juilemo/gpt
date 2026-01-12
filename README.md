# 数字图像处理入门示例

这是一个在本地 Python 环境即可运行的数字图像处理示例项目，包含：

- 用 `numpy`/`Pillow` 生成的小型合成数据集（4 张 PNG）。
- 一个从读入图像到生成处理效果图的完整流水线脚本。
- 运行步骤与可复现命令。

## 环境准备

```bash
pip install -r requirements.txt
```

## 生成示例数据集

```bash
python scripts/generate_dataset.py
```

运行后会在 `data/raw/` 下创建 4 张 256×256 的合成图像，用于演示后续处理流程。

## 运行图像处理流水线

```bash
python image_processing_demo.py
```

流水线对 `data/raw/` 下的每张图像依次执行以下步骤，并将结果写入 `data/processed/`：

1. 灰度化
2. 直方图均衡
3. 高斯模糊降噪
4. Sobel 边缘检测（纯 `numpy` 实现）
5. 二值化阈值分割

每一步都会输出单独的 PNG 文件，此外还会为每张原图生成一张包含 5 个步骤对比的总览图（`*_pipeline.png`）。

## 文件结构

- `requirements.txt`：依赖列表。
- `scripts/generate_dataset.py`：生成合成数据集。
- `image_processing_demo.py`：主处理脚本。
- `data/raw/`：原始合成数据（运行生成脚本后出现）。
- `data/processed/`：处理结果输出目录（运行主脚本后出现）。

## 参考提示

- 如果需要调整模糊程度，可修改 `image_processing_demo.py` 中 `gaussian_blur` 的 `radius` 参数。
- 阈值分割的敏感度由 `simple_threshold` 的 `threshold` 控制，数值越低得到的前景越多。
