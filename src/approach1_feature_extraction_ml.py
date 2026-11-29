"""Requirement 3 / Approach-1 - DL-based feature learning + traditional ML classifier.

Step 1: the frozen pre-trained CNN converts every image into a numerical feature vector.
Step 2: a linear-kernel SVM (and Logistic Regression as a second baseline) is trained on those vectors.
"""
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_features(model, dataset, device, batch_size=64, num_workers=2):
    """Returns (X, y, seconds). X has shape (N, feat_dim)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    model = model.to(device).eval()
    feats, ys = [], []
    _sync(device); t0 = time.perf_counter()
    for xb, yb in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = model(xb.to(device, non_blocking=True))
        feats.append(f.float().cpu()); ys.append(yb)
    _sync(device)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy(), time.perf_counter() - t0


def make_classifier(kind, C, seed=42):
    if kind == "svm":   # Support Vector Machine with a LINEAR kernel (liblinear solver)
        clf = LinearSVC(C=C, class_weight="balanced", max_iter=20000, dual="auto", random_state=seed)
    elif kind == "logreg":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), clf)   # features are standardised before the classifier


def train_ml_classifier(kind, Xtr, ytr, Xva, yva, C_grid=(0.001, 0.01, 0.1, 1.0), seed=42):
    """Pick C on the VALIDATION set (macro-F1), then keep that model. Returns model + log."""
    best, log, t_total = None, [], 0.0
    for C in C_grid:
        t0 = time.perf_counter()
        m = make_classifier(kind, C, seed).fit(Xtr, ytr)
        dt = time.perf_counter() - t0; t_total += dt
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        log.append(dict(C=C, val_f1_macro=float(f1), fit_seconds=dt))
        if best is None or f1 > best[1]:
            best = (m, f1, C, dt)
    model, val_f1, C, fit_s = best
    return model, dict(best_C=C, val_f1_macro=float(val_f1), fit_seconds_best=fit_s,
                       fit_seconds_grid=t_total, grid=log)


def predict_timed(model, X):
    t0 = time.perf_counter(); p = model.predict(X); return p, time.perf_counter() - t0


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
