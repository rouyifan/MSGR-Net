# YOLOv11-RGBT midfusion experiments

The files in this directory are distributed under [AGPL-3.0](LICENSE-AGPL-3.0.txt); configurations are adapted from YOLOv11-RGBT.

These adapters require the upstream [YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT)
fork, rather than the standard single-modal Ultralytics package. Install its
dependencies in a separate environment and make that fork importable before
running this repository's training entry point. Prepare the fork's six-channel
RGBRGB6C dataset and YAML using the complete desired validation split.

```bash
export PYTHONPATH=/path/to/YOLOv11-RGBT:$PWD:$PYTHONPATH
python experiments/yolo_rgbt/train.py --family v5s --fusion msgr --data /path/to/data.yaml --seed 3407
python experiments/yolo_rgbt/train.py --family v11s --fusion msgr --data /path/to/data.yaml --seed 3407 --coco-weights /path/to/yolo11s.pt
```

Set `--fusion baseline` to run the corresponding unmodified midfusion layout;
use the same training settings and initialization for each paired comparison.
V5s is initialized from scratch; V11s transfers compatible COCO backbone and
neck/head tensors as in the experiment. The new adapter is integrated with the
compact public implementation, so old research checkpoints may need key
conversion and must not be assumed interchangeable.

The scripts use 300 epochs and can be changed via `--epochs`, with 16 image
batch size, SGD, linear decay and synchronized six-channel data augmentation as
implemented in the external fork. Evaluation is that fork's native validation.
