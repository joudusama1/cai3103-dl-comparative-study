"""Content-hash duplicate audit (report Section 4.3).

    python -m src.audit_duplicates                      # Brain MRI (downloads with kagglehub if needed)
    python -m src.audit_duplicates --dataset chest_xray

Hashes every image file the loader would use (same scan as the experiments), reports how many are byte-identical
copies, and - using the same stratified split and seed - how many test/validation images have an identical copy
in the training split.
"""
import argparse
import hashlib
from collections import defaultdict

from .config import SEED, RunConfig
from .data_preprocessing import get_dataset_root, scan_image_folder, stratified_split


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="brain_mri"); ap.add_argument("--data-path", default="")
    a = ap.parse_args()
    paths, y, classes = scan_image_folder(get_dataset_root(a.dataset, a.data_path), seed=SEED)
    hashes = [md5(p) for p in paths]
    groups = defaultdict(list)
    for i, hsh in enumerate(hashes):
        groups[hsh].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    print(f"files: {len(paths):,}   unique content hashes: {len(groups):,}   redundant copies: {len(paths) - len(groups):,}")
    print(f"hash groups with >1 file: {len(dup_groups):,}   "
          f"groups whose copies carry different labels: {sum(len({int(y[i]) for i in g}) > 1 for g in dup_groups)}")
    tr, va, te = stratified_split(y, RunConfig().split, SEED)
    train_hashes = {hashes[i] for i in tr}
    for name, idx in (("validation", va), ("test", te)):
        leak = sum(hashes[i] in train_hashes for i in idx)
        print(f"{name} images with an identical copy in training: {leak} of {len(idx)}")


if __name__ == "__main__":
    main()
