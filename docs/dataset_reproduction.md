# M3FD and LLVIP

The examples use COCO-pretrained RT-DETRv2 ResNet-18 initialization. Download
it with `bash scripts/download_r18_coco_pretrained.sh`. Model weights and
datasets are not included.

Each label file uses normalized YOLO rows `class cx cy width height`. Empty
label files represent images without objects. The loader obtains the split from
the label directory; the image directories can be flat or split into matching
subdirectories. Use the dataset's own source annotations and split definitions
to prepare the files; the repository does not include a conversion tool.

## M3FD

```text
data/M3FD/
├── Vis/                 # RGB PNG images
├── Ir/                  # infrared PNG images
└── labels_rtdetr/
    ├── train/           # training annotations
    ├── test/            # held-out annotations
    └── all/             # optional annotations for all images
```

Class order: `People`, `Car`, `Bus`, `Motorcycle`, `Lamp`, `Truck`.

```bash
python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_24e_m3fd_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth -d cuda --seed 3407 --use-amp

python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_24e_m3fd_msgc.yml \
  -r /path/to/m3fd_checkpoint.pth -d cuda --test-only
```

Both commands use `test` for evaluation by default. The historical manuscript
result used the optional `all` label directory, containing training and test
images. To evaluate that same scope explicitly, append
`-u val_dataloader.dataset.split=all` to the evaluation command. The `all`
scope is not an independent test set.

## LLVIP

```text
data/llvip/
├── visible/{train,test}/
├── infrared/{train,test}/
└── labels_rtdetr/{train,test}/
```

The single class is `person`; images use `.jpg`. Run:

```bash
python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_36e_llvip_msgc.yml \
  -t weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth -d cuda --seed 3407 --use-amp

python tools/train.py -c configs/rtdetrv2/rtdetrv2_r18vd_36e_llvip_msgc.yml \
  -r /path/to/llvip_checkpoint.pth -d cuda --test-only
```

The public 36-epoch configuration uses a learning-rate milestone of 26 and an
augmentation policy transition at 27. The archived LLVIP run ended after 21
epochs and its complete launch configuration was not preserved; these later
schedule settings are explicit reproduction defaults, not a verified record of
that run.
