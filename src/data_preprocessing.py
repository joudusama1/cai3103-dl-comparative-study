"""Requirement 1 - dataset download, inspection, preprocessing, augmentation and splitting."""
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from .config import DATASETS, IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ------------------------------------------------------------------ download / locate
def get_dataset_root(dataset_key, data_path=""):
    if data_path:
        return data_path
    info = DATASETS[dataset_key]
    if info.get("path"):
        return info["path"]
    import kagglehub  # pip install kagglehub
    return kagglehub.dataset_download(info["kaggle"])


def scan_image_folder(root, max_per_class=0, seed=42):
    """Collect every image under `root`; the label is the name of the image's parent folder.

    The original train/val/test folders of a dataset are POOLED and re-split later so that we control
    the split ratio (e.g. the Chest X-Ray 'val' folder has only 16 images). Duplicate copies that some
    Kaggle uploads contain (nested chest_xray/chest_xray, __MACOSX) are removed by (class, filename).
    """
    seen, paths, labels = set(), [], []
    for dirpath, _, files in os.walk(root):
        if "__MACOSX" in dirpath or os.path.basename(dirpath).startswith("."):
            continue
        cls = os.path.basename(dirpath)
        for f in files:
            if os.path.splitext(f)[1].lower() not in IMG_EXTS or f.startswith("."):
                continue
            key = (cls.lower(), f)
            if key in seen:
                continue
            seen.add(key)
            paths.append(os.path.join(dirpath, f))
            labels.append(cls.lower())
    if not paths:
        raise RuntimeError(f"No images found under {root}")
    classes = sorted(set(labels))
    if max_per_class:
        rng = random.Random(seed)
        keep = []
        for c in classes:
            idx = [i for i, l in enumerate(labels) if l == c]
            rng.shuffle(idx)
            keep += idx[:max_per_class]
        keep.sort()
        paths, labels = [paths[i] for i in keep], [labels[i] for i in keep]
    y = np.array([classes.index(l) for l in labels])
    return paths, y, classes


def inspect_images(paths, sample=400, seed=42):
    """Technical specifications (Req 1.2): native resolution and colour channels."""
    rng = random.Random(seed)
    sub = rng.sample(paths, min(sample, len(paths)))
    sizes, modes, effectively_gray = [], Counter(), 0
    for p in sub:
        with Image.open(p) as im:
            sizes.append(im.size)
            modes[im.mode] += 1
            if im.mode in ("L", "I;16", "I"):
                effectively_gray += 1
            else:
                a = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.int16)
                if np.abs(a[..., 0] - a[..., 1]).max() <= 3 and np.abs(a[..., 1] - a[..., 2]).max() <= 3:
                    effectively_gray += 1
    w = np.array([s[0] for s in sizes]); h = np.array([s[1] for s in sizes])
    return dict(
        sampled=len(sub),
        width_min=int(w.min()), width_median=int(np.median(w)), width_max=int(w.max()),
        height_min=int(h.min()), height_median=int(np.median(h)), height_max=int(h.max()),
        file_modes=dict(modes),
        grayscale_fraction=round(effectively_gray / len(sub), 3),
    )


def stratified_split(y, split=(0.7, 0.15, 0.15), seed=42):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=split[0], stratify=y, random_state=seed)
    val_share = split[1] / (split[1] + split[2])
    va, te = train_test_split(rest, train_size=val_share, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


# ------------------------------------------------------------------ preprocessing
def _load_one(path, size):
    with Image.open(path) as im:
        im = im.convert("RGB")                              # grayscale -> 3 identical channels
        im = im.resize((size, size), Image.BILINEAR)        # resize to the CNN input size
        return np.asarray(im, dtype=np.uint8).copy()


def load_and_cache(paths, size=224, workers=8):
    """Decode + resize every image ONCE and keep it in RAM as uint8 (N, 3, H, W).

    ~1 GB for 7k images at 224x224; makes every epoch I/O-free on Colab.
    """
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(lambda p: _load_one(p, size), paths))
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()


def eval_transform():
    """Pixel normalisation: [0,255] -> [0,1] -> ImageNet mean/std (matches the pre-training)."""
    return T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(aug, size=224):
    ops = [T.RandomResizedCrop(size, scale=tuple(aug["crop_scale"]), ratio=(0.9, 1.1), antialias=True)]
    if aug.get("hflip"):
        ops.append(T.RandomHorizontalFlip(0.5))
    ops.append(T.RandomRotation(aug["rotation"]))
    ops.append(T.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"]))
    ops += [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class CachedImageDataset(Dataset):
    def __init__(self, images_u8, labels, transform):
        self.x, self.y, self.t = images_u8, torch.as_tensor(labels, dtype=torch.long), transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.t(self.x[i]), self.y[i]


def denormalize(t):
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1); s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t * s + m).clamp(0, 1)
