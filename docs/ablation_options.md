# RT-DETRv2 ablation options

These switches operate on the complete validation split configured in the dataset
YAML. Use a fresh output directory and train each configuration independently.
All unspecified options retain the main-model configuration.

Pass options after `-u` to `tools/train.py` (see its `--help`). For example:

```bash
python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth -d cuda --seed 3407 --use-amp \
  --output-dir output/spatial_only -u DualPResNetFusion.msgc_node_stats=avg_max
```

| Contrast | Configuration override |
| --- | --- |
| Concatenation baseline | `DualPResNetFusion.fusion_type=concat` |
| Spatial descriptors only | `DualPResNetFusion.msgc_node_stats=avg_max` |
| Dense tensor nodes, no SFNE | `DualPResNetFusion.msgc_node_mode=dense_tensor` |
| Spatial and low frequency | `DualPResNetFusion.msgc_node_stats=avg_max_freq_l` |
| Spatial and high frequency | `DualPResNetFusion.msgc_node_stats=avg_max_freq_h` |
| Two graph layers | `DualPResNetFusion.msgc_layers=2` |
| Three graph layers | `DualPResNetFusion.msgc_layers=3` |
| No graph propagation | `DualPResNetFusion.msgc_layers=0` |
| Direct candidate output | `DualPResNetFusion.msgc_grc_mode=direct` |
| Fully connected relation topology | `DualPResNetFusion.msgc_topology=full` |
| P3/P4 four-node graph | `DualPResNetFusion.msgc_graph_scales=p3p4` |
| P4/P5 four-node graph | `DualPResNetFusion.msgc_graph_scales=p4p5` |
| P2/P3/P4/P5 eight-node graph | `DualPResNetFusion.msgc_graph_scales=p2p3p4p5` |
| Global MLP | `DualPResNetFusion.msgc_graph_op=global_mlp` |
| Relation-specific uniform aggregation | `DualPResNetFusion.msgc_graph_op=rsm` |
| Six-node MHSA | `DualPResNetFusion.msgc_graph_op=mhsa` |
| GATv2 | `DualPResNetFusion.msgc_graph_op=gatv2` |
| Relation GCN | `DualPResNetFusion.msgc_graph_op=rgcn` |
| No self relation | `DualPResNetFusion.msgc_relations=[false,true,true]` |
| No scale relation | `DualPResNetFusion.msgc_relations=[true,false,true]` |
| No cross relation | `DualPResNetFusion.msgc_relations=[true,true,false]` |
| Self relation only | `DualPResNetFusion.msgc_relations=[true,false,false]` |

For a component ablation combine the relevant switches. `direct` retains the
grouped modality weights but removes the base fusion and rho paths entirely.
The output is mathematically identical to the original direct-output ablation,
but its parameter count and inference cost reflect the pruned implementation.
The `avg_max` setting is a compact spatial-only control, not the dense-node
ablation. `dense_tensor` aligns each feature map to the P4 spatial size by a
1x1 convolution and pooling/interpolation, applies RGT to the six aligned
tensor nodes, and averages spatially after graph reasoning. It supports the
original six-node graph operator only.

The released implementation removes unused base and rho modules in direct
mode. The original direct-output implementation still constructed those paths,
so its old parameter counts and random initialization sequence need not match.
The eight-node setting requires the ResNet-18 MSGC backbone and keeps the
detector inputs at P3/P4/P5. The P2 node provides graph context only.

## Component removal configurations

| Setting | Overrides |
| --- | --- |
| Full | defaults |
| Without SFNE (dense graph) | `DualPResNetFusion.msgc_node_mode=dense_tensor` |
| Without RGT | `DualPResNetFusion.msgc_layers=0` |
| Without GRC | `DualPResNetFusion.msgc_grc_mode=direct` |
| Without RGT and GRC | `DualPResNetFusion.msgc_layers=0 DualPResNetFusion.msgc_grc_mode=direct` |
| Without SFNE and GRC (dense graph) | `DualPResNetFusion.msgc_node_mode=dense_tensor DualPResNetFusion.msgc_grc_mode=direct` |
| Without all three | `DualPResNetFusion.fusion_type=concat` |

The dense-node settings and compact spatial-only settings are distinct
experiments and must not be associated with each other's reported results.

## Backbone variants

Use `configs/rtdetrv2/rtdetrv2_r50vd_flir.yml` for ResNet-50, or
`configs/rtdetrv2/rtdetrv2_convnextv2_nano_flir.yml` for ConvNeXt V2 Nano.
For Nano place the official ImageNet checkpoint at
`weights/convnextv2_nano_1k_224_ema.pt`; it is loaded into both streams. The
Nano config inherits the 24-epoch schedule. Override `fusion_type=concat` for
the corresponding baseline. Use the detector initialization appropriate to
each experiment and record all training settings when comparing results.

## Test-time corruption

Generate each condition in a new directory (images are saved as lossless PNG):

```bash
python tools/generate_corruption.py --data data/flir --output data/flir_noise_rgb_s1 \
  --split val --modality visible --corruption noise --severity 1
```

`--modality` accepts `visible` or `infrared`; corruption is `noise`, `blur`, or
`occlusion`. Noise uses standard deviations 0.02/0.05/0.10 in [0,1], and blur
uses kernels 3/5/7 with sigmas 0.8/1.5/2.2. Occlusion uses nested, nonoverlapping
32x32 patches: 16/32/48 per image. Fill is the source modality's per-channel
mean. Coordinates are paired across modalities and written to the manifest.
For evaluation set the dataset root to the generated directory and set the
validation image extension to `.png`. Do not use these corruptions for training.
For example, evaluate a checkpoint on the generated condition with:

```bash
python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_24e_flir3c_msgc.yml \
  -r /path/to/checkpoint.pt -d cuda --test-only \
  -u val_dataloader.dataset.root=data/flir_noise_rgb_s1 val_dataloader.dataset.image_ext=.png
```

Patch counts are fixed rather than image-area percentages. The manifest records
the actual covered fraction for each image.
