# MSGR-Net

本仓库提供 **模态尺度图校准 MSGC** 在 RGB-红外目标检测中的 PyTorch 实现。检测器基于 RT-DETRv2，并采用双流 ResNet-18-vd 主干。

仓库提供主模型、受控消融、主干适配、YOLO 接口及退化实验代码，不提供训练权重或数据。实验命令见 [消融说明](docs/ablation_options.md) 和 [YOLO 接口说明](experiments/yolo_rgbt/README.md)。

## 方法概览

MSGC 在 P3、P4 和 P5 三个尺度上校准 RGB 与红外特征。

1. 频率感知节点描述通过全局平均池化、全局最大池化以及基于 FFT 的低频和高频能量占比，构造六个紧凑的模态尺度节点。
2. 关系感知图推理使用单头图注意力，在自连接、同模态相邻尺度连接和同尺度跨模态连接上进行信息传播。
3. 分组残差校准预测 16 组 RGB 与红外权重，并通过有界残差路径稳定注入图引导融合特征。

校准后的三个特征图继续输入标准 RT-DETRv2 HybridEncoder 和 decoder。

## 环境安装

```bash
git clone https://github.com/rouyifan/MSGR-Net.git
cd MSGR-Net

conda create -n msgc python=3.10 -y
conda activate msgc
pip install -r requirements.txt
```

本项目基于官方 [RT-DETR](https://github.com/lyuwenyu/RT-DETR) PyTorch 代码实现。

## 数据组织

请将配准后的 RGB、红外图像和 YOLO 格式标签组织为：

```text
data/flir/
├── visible/
│   ├── train/
│   └── val/
├── infrared/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

同一样本的 RGB 图像、红外图像和标签必须具有相同文件名。每行标签格式为：

```text
class_id center_x center_y width height
```

坐标需要归一化到 `[0, 1]`。默认类别顺序为 `person`、`car` 和 `bicycle`。更换类别时，请同步修改数据配置中的 `class_names` 和 `num_classes`。

训练与评估使用配置的数据集划分。

## 预训练初始化

下载官方 RT-DETRv2 ResNet-18 COCO 预训练模型，并放到：

```text
weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth
```

也可以直接执行：

```bash
bash scripts/download_r18_coco_pretrained.sh
```

训练开始时，代码会将单主干预训练参数分别映射到 RGB 和红外主干。仓库本身不发布该文件或本文训练得到的权重。

## 训练

公开配置已经直接固化完整复现参数，包括 24 个 epoch、总 batch size 16、随机种子 3407、500 step warm-up、第 17 个 epoch 衰减学习率以及第 18 个 epoch 切换增强策略。

```bash
bash scripts/train_flir_r18.sh
```

对应完整命令为：

```bash
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  -d cuda \
  --seed 3407 \
  --use-amp
```

## 评估

```bash
bash scripts/eval_flir_r18.sh path/to/checkpoint.pth
```

评估使用配置中完整的验证集，输出 COCO 风格的边界框指标。

## 公开范围

仓库不包含训练权重和数据；实验配置与适用范围以各自的说明文件为准。

## 致谢与许可

RT-DETR 派生部分采用 Apache-2.0；YOLO-RGBT 接口及其派生配置采用 AGPL-3.0。详情见 [第三方说明](THIRD_PARTY_NOTICES.md)。

论文正式发表后将补充引用信息。
