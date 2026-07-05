# ViT for Land Cover Classification

用 Vision Transformer 对 UC Merced Land Use Dataset 做土地覆盖分类（21 类遥感影像）。

## 数据集

UC Merced Land Use Dataset，包含 21 类土地利用类型，每类 100 张 256×256 的 `.tif` 遥感影像。

数据划分：
- 训练集：每类 60 张（共 1260 张）
- 验证集：每类 20 张（共 420 张）
- 测试集：每类 20 张（共 420 张）

## 环境

```
Python >= 3.10
PyTorch >= 2.0
torchvision >= 0.15
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
python vit.py
```

默认使用 torchvision 预训练的 ViT-B/16，会自动下载权重然后 fine-tune。

如果想从零训练一个轻量 ViT，把 `vit.py` 里的 `USE_PRETRAINED` 改成 `False`。

## 训练策略

- 预训练 ViT-B/16 + fine-tune（效果最好）
- RandAugment + RandomErasing 数据增强
- Label Smoothing（0.1）
- AMP 混合精度加速
- CosineAnnealing 学习率调度

## 文件结构

```
vit_landcover/
├── vit.py           # 训练脚本
├── requirements.txt
├── README.md
└── data/
    └── LC_classification/
        ├── train_data_list.txt
        ├── val_data_list.txt
        ├── test_data_list.txt
        └── data/        # .tif 影像（需自行下载）
```

## 数据集下载

UC Merced Land Use Dataset 可从以下地址获取：
http://weegee.vision.ucmerced.edu/datasets/landuse.html

下载后把 `.tif` 文件放入 `data/LC_classification/data/` 目录即可。
