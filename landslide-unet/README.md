# 滑坡遥感语义分割 U-Net

基于 PyTorch 的二值语义分割训练脚本，适配课程 TIFF 数据布局。

## 数据目录

将数据保存在本地，并传入根目录路径。数据目录应包含：

```text
DATA_ROOT/
├── 训练样本/
│   ├── train_data/*.tif
│   └── train_label/*.tif
└── 测试数据/
    ├── data/*.tif
    └── label/*.tif
```

影像和标签按同名 TIFF 配对。标签第一波段中大于 0 的像素作为滑坡。影像默认读取前三个波段，并按每幅影像的 2%–98% 分位数缩放。若标签编码或波段顺序不同，请在 `PairSet` 中调整。

## 环境

Python 3.10+。先安装与本机 CUDA 版本匹配的 PyTorch，再安装其余依赖：

```powershell
pip install -r requirements.txt
```

## 运行

```powershell
python train.py --root "<DATA_ROOT 路径>" --epochs 60 --batch-size 8 --size 256 --lr 0.001 --loss bce_dice
```

训练样本随机划分 20% 作为验证集；验证 IoU 用于选择最佳权重，早停耐心为 10。模型确定后，脚本评估测试数据并将权重、训练曲线、指标和预测可视化写入 `runs/unet/`。

## 对照实验

分别运行 `--loss bce` 与 `--loss bce_dice`，比较 `test_metrics.json` 中的 IoU、F1 和 Recall。固定随机种子、数据划分及其它超参数，只改变损失函数。正式对比前先确定实验方案，避免根据测试结果反复调参。

## 数据与产物

本仓库只包含训练代码和依赖列表，不包含课程影像、标签、训练权重或运行结果。请勿将这些本地数据或产物提交到仓库。
