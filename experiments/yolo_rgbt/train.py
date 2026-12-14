"""Train one YOLOv5s/v11s midfusion + MSGC experiment using YOLOv11-RGBT."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect.train import DetectionTrainer
from experiments.yolo_rgbt.bridge import attach_msgr


def transfer_coco(model, path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    source = (obj.get("ema") or obj["model"] if isinstance(obj, dict) else obj).float().state_dict()
    target = model.state_dict()
    copied = []
    for key, value in source.items():
        parts = key.split(".")
        if len(parts) < 3 or parts[0] != "model" or not parts[1].isdigit():
            continue
        i = int(parts[1])
        dests = (i + 2, i + 12) if i <= 8 else ((i + 15,) if i <= 23 else ())
        for dest in dests:
            new = ".".join(["model", str(dest)] + parts[2:])
            if new in target and target[new].shape == value.shape:
                target[new] = value
                copied.append(new)
    for lower, upper in ((2, 10), (12, 20)):
        if not all(any(k.startswith(f"model.{i}.") for k in copied) for i in range(lower, upper + 1)):
            raise RuntimeError(f"Incomplete COCO backbone transfer: {lower}-{upper}")
    model.load_state_dict(target)
    print(f"Transferred {len(copied)} COCO tensors.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("v5s", "v11s"), required=True)
    p.add_argument("--fusion", choices=("baseline", "msgr"), default="msgr")
    p.add_argument("--data", required=True)
    p.add_argument("--project", default="output/yolo_rgbt")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--coco-weights", help="Required for v11s; v5s trains from scratch")
    args = p.parse_args()
    if args.family == "v11s" and not args.coco_weights:
        p.error("v11s requires --coco-weights")
    if args.family == "v5s" and args.coco_weights:
        p.error("v5s is the scratch experiment; omit --coco-weights")
    model_yaml = ROOT / "experiments" / "yolo_rgbt" / f"yolo{args.family}-RGBRGB6C-midfusion.yaml"

    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is not None:
                raise RuntimeError("Unexpected automatic checkpoint initialization")
            model = DetectionModel(cfg, ch=6, nc=self.data["nc"], verbose=verbose)
            if args.coco_weights:
                transfer_coco(model, args.coco_weights)
            return attach_msgr(model, args.family) if args.fusion == "msgr" else model

    torch.set_autocast_cache_enabled(False)
    trainer = Trainer(overrides=dict(
        model=str(model_yaml), data=args.data, project=args.project, name=f"{args.family}_{args.fusion}_seed{args.seed}", exist_ok=False,
        seed=args.seed, channels=6, use_simotm="RGBRGB6C", imgsz=640, epochs=args.epochs, batch=16, workers=args.workers,
        cache=False, amp=True, patience=100, deterministic=True, pretrained=False, freeze=None, multi_scale=False, rect=False,
        optimizer="SGD", lr0=.01, lrf=.01, cos_lr=False, momentum=.937, weight_decay=.0005, nbs=64,
        warmup_epochs=3.0, warmup_momentum=.8, warmup_bias_lr=.1, box=7.5, cls=.5, dfl=1.5,
        mosaic=1., close_mosaic=0, mixup=0., copy_paste=0., degrees=0., translate=.1, scale=.5, shear=0., perspective=0.,
        fliplr=.5, flipud=0., hsv_h=.015, hsv_s=.7, hsv_v=.4, bgr=0., brightness=.2, val=True, iou=.7, max_det=300,
        plots=False, save=True, device=0))
    trainer.train()


if __name__ == "__main__":
    main()
