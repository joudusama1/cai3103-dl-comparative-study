"""Requirement 3 / Approach-2 - the same pre-trained CNN fine-tuned end-to-end as one classifier."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_end_to_end(model, train_ds, val_ds, y_train, n_classes, cfg, device, log=print):
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                              pin_memory=device.type == "cuda", drop_last=len(train_ds) > cfg.batch_size,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.num_workers,
                            pin_memory=device.type == "cuda")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, n_classes).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = dict(epoch=[], train_loss=[], train_acc=[], val_loss=[], val_acc=[], lr=[], epoch_seconds=[])
    best_state, best_loss, best_epoch, bad = None, float("inf"), 0, 0
    _sync(device); t_start = time.perf_counter()
    for ep in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train(); tl, tc, tn = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(xb); loss = criterion(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); tn += len(yb)
        vl, vacc = evaluate_loss_acc(model, val_loader, criterion, device)
        sched.step(); _sync(device)
        hist["epoch"].append(ep); hist["train_loss"].append(tl / tn); hist["train_acc"].append(tc / tn)
        hist["val_loss"].append(vl); hist["val_acc"].append(vacc)
        hist["lr"].append(opt.param_groups[0]["lr"]); hist["epoch_seconds"].append(time.perf_counter() - t0)
        log(f"  epoch {ep:02d}/{cfg.epochs}  train_loss={tl/tn:.4f} acc={tc/tn:.4f}  "
            f"val_loss={vl:.4f} acc={vacc:.4f}  ({hist['epoch_seconds'][-1]:.1f}s)")
        if vl < best_loss - 1e-4:
            best_loss, best_epoch, bad = vl, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"  early stopping (no val-loss improvement for {cfg.patience} epochs)")
                break
    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)          # restore best-validation checkpoint
    return model, hist, dict(train_seconds=train_seconds, best_epoch=best_epoch, epochs_run=len(hist["epoch"]))


@torch.no_grad()
def evaluate_loss_acc(model, loader, criterion, device):
    model.eval(); tl, tc, tn = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(xb); loss = criterion(out.float(), yb)
        tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); tn += len(yb)
    return tl / tn, tc / tn


@torch.no_grad()
def predict(model, dataset, device, batch_size=64, num_workers=2):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval(); preds = []
    _sync(device); t0 = time.perf_counter()
    for xb, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            preds.append(model(xb.to(device)).argmax(1).cpu())
    _sync(device)
    return torch.cat(preds).numpy(), time.perf_counter() - t0


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
