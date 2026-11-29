"""Command-line entry point.

    python run_experiments.py                       # main study: Brain MRI + ResNet50
    python run_experiments.py --bonus               # + MobileNetV2 (extra CNN) + Chest X-Ray (extra dataset)
    python run_experiments.py --smoke               # 1-minute CPU test on synthetic images (no downloads)
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

from src.config import RunConfig

MAIN = ("brain_mri", "resnet50")
BONUS = [("brain_mri", "mobilenet_v2"),   # +1 mark: extra CNN, same dataset
         ("chest_xray", "resnet50")]      # +1 mark: primary CNN, second dataset


def make_synthetic_dataset(root, classes=("glioma", "meningioma", "notumor", "pituitary"), n=24):
    rng = np.random.default_rng(0)
    for ci, c in enumerate(classes):
        os.makedirs(os.path.join(root, "Training", c), exist_ok=True)
        for i in range(n):
            s = int(rng.integers(180, 320))
            a = rng.integers(0, 60, (s, s), dtype=np.uint8)
            yy, xx = np.mgrid[:s, :s]; cx, cy = rng.integers(s // 4, 3 * s // 4, 2)
            a[(xx - cx) ** 2 + (yy - cy) ** 2 < (s // (6 + 2 * ci)) ** 2] = 200 + ci * 15  # class-dependent blob
            Image.fromarray(a, "L" if i % 2 else None).convert("L" if i % 2 else "RGB").save(
                os.path.join(root, "Training", c, f"img_{i:03d}.jpg"))
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=MAIN[0]); ap.add_argument("--backbone", default=MAIN[1])
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data-path", default=""); ap.add_argument("--out-dir", default="results")
    ap.add_argument("--bonus", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    from src.pipeline import run_experiment
    if a.smoke:
        root = make_synthetic_dataset("/tmp/synthetic_mri")
        base = dict(data_path=root, pretrained=False, epochs=2, batch_size=8, num_workers=0,
                    out_dir=a.out_dir, ml_C_grid=(0.01, 1.0))
        runs = [RunConfig(dataset="brain_mri", backbone="resnet50", **base)]
        if a.bonus:
            runs.append(RunConfig(dataset="brain_mri", backbone="mobilenet_v2", **base))
    else:
        common = dict(epochs=a.epochs, batch_size=a.batch_size, out_dir=a.out_dir)
        runs = [RunConfig(dataset=a.dataset, backbone=a.backbone, data_path=a.data_path, **common)]
        if a.bonus:
            runs += [RunConfig(dataset=d, backbone=b, **common) for d, b in BONUS]
    for cfg in runs:
        run_experiment(cfg)
    print("\nAll runs finished. Next: python make_report.py && python make_poster.py")


if __name__ == "__main__":
    sys.exit(main())
