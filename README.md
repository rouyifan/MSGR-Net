# MSGR-Net

**Heterogeneous Modality–Scale Graph Reasoning for RGB-Infrared Object Detection**

## Introduction

MSGR-Net is a dual-modal object detector that uses compact modality–scale nodes to guide RGB and infrared feature fusion. This repository provides the RT-DETRv2 implementation, controlled ablation options, backbone and YOLO integrations, and test-time corruption tools.

## Architecture

Two independent backbones extract RGB and IR features at P3, P4, and P5. MSGR constructs six nodes, reasons over their typed connections, and calibrates the three fused feature maps before the RT-DETRv2 encoder and decoder.

![Overall architecture of MSGR-Net](assets/overall.png)

## Key Components

### Spatial-Frequency Node Encoding (SFNE)

SFNE summarizes each modality–scale feature using global spatial statistics and low/high-frequency descriptors, then projects them to a compact node.

![Spatial-Frequency Node Encoding](assets/sfne.png)

### Relation-Aware Graph Transformer (RGT)

RGT performs relation-specific message passing over self, same-modality adjacent-scale, and same-scale cross-modal connections.

![Relation-Aware Graph Transformer](assets/rgt.png)

### Group-wise Residual Calibration (GRC)

GRC predicts group-wise modality weights and combines the weighted candidate with base fusion through a bounded residual interpolation.

## Main Results

The manuscript reports the following MSGR-Net results with a dual-stream ResNet-18 backbone (percent):

| Dataset | mAP50 | mAP75 | mAP |
| --- | ---: | ---: | ---: |
| FLIR | 84.3 | 45.6 | 47.4 |
| M3FD | 88.6 | — | 62.0 |
| LLVIP | 96.5 | — | 67.9 |

FLIR values are three-run means, with model selection on its test split. M3FD values use the `all` split (training and test images).

Controlled analyses include component removal, graph operators and topology, backbone transfer, and test-time modality corruption. Results from different data splits or model-selection protocols should not be directly compared.

## Getting Started

```bash
git clone https://github.com/rouyifan/MSGR-Net.git
cd MSGR-Net
conda create -n msgr python=3.10 -y
conda activate msgr
pip install -r requirements.txt
```

Prepare aligned images and YOLO-format labels with matching stems:

```text
data/flir/
├── visible/{train,val}/
├── infrared/{train,val}/
└── labels/{train,val}/
```

The default label order is `person`, `car`, `bicycle`; update the dataset configuration for other datasets. The provided training command initializes from COCO-pretrained RT-DETRv2 ResNet-18 detector weights, not solely ImageNet backbone weights; download them with `bash scripts/download_r18_coco_pretrained.sh`. Dataset files and model weights are not distributed in this repository.

## Training & Evaluation

```bash
# ResNet-18 + MSGR
bash scripts/train_flir_r18.sh

# Evaluate a trained checkpoint on the configured validation split
bash scripts/eval_flir_r18.sh path/to/checkpoint.pth

# Synthetic graph smoke tests
python -m unittest discover -s tests -v
```

See [ablation options](docs/ablation_options.md) for component, graph, backbone and corruption settings. [YOLO-RGBT integration](experiments/yolo_rgbt/README.md) describes the external-fork dependency and separate initialization policies. Real-data training and evaluation should be verified in the target environment; synthetic smoke tests do not establish training reproducibility.

For M3FD and LLVIP data layouts and training/evaluation commands, see [dataset reproduction](docs/dataset_reproduction.md).

## Citation

If you use this code, please cite *Heterogeneous Modality–Scale Graph Reasoning for RGB-Infrared Object Detection* by Rouyi Fan, Yongfang Li, Yuhong Zhang, and Muhammad Abdulrahman Darma. Publication details and BibTeX will be added when available.

## License

The RT-DETR-derived repository code is provided under [Apache License 2.0](LICENSE). The [YOLO-RGBT integration](experiments/yolo_rgbt/) is distributed under [AGPL-3.0](experiments/yolo_rgbt/LICENSE-AGPL-3.0.txt). See [third-party notices](THIRD_PARTY_NOTICES.md) and the license of each external dependency before use.
