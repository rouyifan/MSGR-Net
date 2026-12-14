"""Generate one deterministic single-modality corruption of a paired split."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def seed_for(seed, *parts):
    key = "|".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & 0x7FFFFFFF


def corrupt(image, kind, severity, rng):
    x = np.asarray(image, dtype=np.float32) / 255.0
    metadata = {}
    if kind == "noise":
        sigma = (0.02, 0.05, 0.10)[severity - 1]
        x += rng.normal(0, sigma, x.shape).astype(np.float32)
    elif kind == "blur":
        kernel, sigma = ((3, 0.8), (5, 1.5), (7, 2.2))[severity - 1]
        x = cv2.GaussianBlur(x, (kernel, kernel), sigma)
    elif kind == "occlusion":
        height, width = x.shape[:2]
        if min(height, width) < 32:
            raise ValueError("Occlusion needs images at least 32x32.")
        # Generate the complete sequence so that S1 and S2 are subsets of S3.
        coords = []
        for _ in range(48):
            for _ in range(512):
                col = int(rng.integers(0, width - 31))
                y = int(rng.integers(0, height - 31))
                if all(col + 32 <= x0 or x0 + 32 <= col or y + 32 <= y0 or y0 + 32 <= y for y0, x0 in coords):
                    coords.append((y, col))
                    break
            else:
                raise ValueError("Cannot place 48 non-overlapping 32x32 patches.")
        count = (16, 32, 48)[severity - 1]
        coords = coords[:count]
        fill = x.mean(axis=(0, 1))
        for y, col in coords:
            x[y:y + 32, col:col + 32] = fill
        metadata = {"patches_yx": coords, "area_fraction": count * 1024 / (height * width)}
    return Image.fromarray(np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)), metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Dataset root with visible/infrared/labels")
    p.add_argument("--output", type=Path, required=True, help="New output dataset root")
    p.add_argument("--split", default="val")
    p.add_argument("--modality", choices=("visible", "infrared"), required=True)
    p.add_argument("--corruption", choices=("noise", "blur", "occlusion"), required=True)
    p.add_argument("--severity", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    roots = {m: args.data / m / args.split for m in ("visible", "infrared", "labels")}
    for root in roots.values():
        if not root.is_dir():
            raise FileNotFoundError(root)
    images = sorted(p for p in roots[args.modality].iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not images:
        raise ValueError("No source images found.")
    other = "infrared" if args.modality == "visible" else "visible"
    other_files = {p.stem: p for p in roots[other].iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    labels = {p.stem: p for p in roots["labels"].glob("*.txt")}
    if len(other_files) != len(images) or set(p.stem for p in images) != set(other_files) or set(p.stem for p in images) != set(labels):
        raise ValueError("Paired image and label stems do not match exactly.")
    for name in roots:
        (args.output / name / args.split).mkdir(parents=True)
    manifest = []
    for image in images:
        modality = "rgb" if args.modality == "visible" else "ir"
        seed = seed_for(args.seed, image.stem, "nested_fixed_32x32_v3") if args.corruption == "occlusion" else seed_for(args.seed, image.stem, modality, "gaussian_noise", args.severity)
        rng = np.random.default_rng(seed)
        with Image.open(image) as source:
            result, detail = corrupt(source.convert("RGB"), args.corruption, args.severity, rng)
        # PNG avoids JPEG recompression introducing an unrecorded corruption.
        result.save(args.output / args.modality / args.split / (image.stem + ".png"))
        with Image.open(other_files[image.stem]) as clean:
            clean.convert("RGB").save(args.output / other / args.split / (image.stem + ".png"))
        shutil.copy2(labels[image.stem], args.output / "labels" / args.split / labels[image.stem].name)
        manifest.append({"stem": image.stem, **detail})
    (args.output / "corruption_manifest.json").write_text(json.dumps({"modality": args.modality, "corruption": args.corruption, "severity": args.severity, "seed": args.seed, "images": manifest}, indent=2), encoding="utf-8")
    print(f"Wrote {len(images)} paired samples to {args.output}")


if __name__ == "__main__":
    main()
