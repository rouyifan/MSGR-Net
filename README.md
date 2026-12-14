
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

The manuscript reports the following MSGR-Net results with a dual-stream ResNet-18 backbone (%):

| Dataset | mAP50 | mAP75 | mAP |
| --- | ---: | ---: | ---: |
| FLIR | 84.3 | 45.6 | 47.4 |
| M3FD | 88.6 | — | 62.0 |
| LLVIP | 96.5 | — | 67.9 |


Additional experiments investigate component contributions, graph reasoning operators, graph topology, architectural generalization, hyperparameter sensitivity, and robustness under modality degradation.

## Getting Started

```bash
git clone https://github.com/rouyifan/MSGR-Net.git
cd MSGR-Net
conda create -n msgr python=3.10 -y
conda activate msgr
pip install -r requirements.txt
```

Prepare aligned RGB and IR images and YOLO-format labels with matching filenames:

```text
data/flir/
├── visible/{train,val}/
├── infrared/{train,val}/
└── labels/{train,val}/
```

The default FLIR label order is `person`, `car`, and `bicycle`. Dataset-specific label mappings and directory settings can be specified in the corresponding configuration files.

MSGR-Net is initialized from the official COCO-pretrained RT-DETRv2 ResNet-18 checkpoint. Download the pretrained weights using:

```bash
bash scripts/download_r18_coco_pretrained.sh
```

## Training & Evaluation

```bash
# Train ResNet-18 + MSGR
bash scripts/train_flir_r18.sh

# Evaluate a trained checkpoint
bash scripts/eval_flir_r18.sh path/to/checkpoint.pth

# Run graph and module tests
python -m unittest discover -s tests -v
```

Additional configurations and usage instructions are available in the following documents:

- [Dataset Preparation and Reproduction](docs/dataset_reproduction.md): dataset organization, training configurations, and evaluation commands for FLIR, M3FD, and LLVIP.
- [Ablation Options](docs/ablation_options.md): component configurations, reasoning operators, graph structures, backbone variants, and corruption experiments.
- [YOLO-RGBT Integration](experiments/yolo_rgbt/README.md): MSGR integration with YOLO-based detection architectures and corresponding training configurations.

## Citation

If you find this work useful in your research, please cite *Heterogeneous Modality–Scale Graph Reasoning for RGB-Infrared Object Detection* by Rouyi Fan, Yongfang Li, Yuhong Zhang, and Muhammad Abdulrahman Darma.

Publication details and BibTeX will be updated upon publication.

## Acknowledgements

This work builds upon [RT-DETR](https://github.com/lyuwenyu/RT-DETR) and related open-source RGB-IR detection implementations. We appreciate the contributions of the open-source research community.

## License

The RT-DETR-derived repository code is provided under the [Apache License 2.0](LICENSE). The [YOLO-RGBT integration](experiments/yolo_rgbt/) is distributed under [AGPL-3.0](experiments/yolo_rgbt/LICENSE-AGPL-3.0.txt).

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for additional licensing information.
