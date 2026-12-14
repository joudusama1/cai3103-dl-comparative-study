"""Runs one complete experiment (one dataset x one backbone): Req 1 -> Req 2 -> Req 3 -> Req 4 artefacts."""
import csv
import json
import os
import platform
import random
import time

import numpy as np
import torch

from . import plots
from .approach1_feature_extraction_ml import extract_features, predict_timed, train_ml_classifier
from .approach2_end_to_end import predict as e2e_predict
from .approach2_end_to_end import train_end_to_end
from .config import BACKBONE_INFO, DATASETS, RunConfig
from .data_preprocessing import (CachedImageDataset, eval_transform, get_dataset_root, inspect_images,
                                 load_and_cache, scan_image_folder, stratified_split, train_transform)
from .evaluation import compute_metrics, summary_line
from .models import build_end_to_end, build_feature_extractor, model_stats

_IMAGE_CACHE = {}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run_experiment(cfg: RunConfig, log=print):
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(cfg.out_dir, cfg.run_name); os.makedirs(out, exist_ok=True)
    fig = lambda n: os.path.join(out, n)
    ds_info = DATASETS[cfg.dataset]; bb_info = BACKBONE_INFO[cfg.backbone]
    log(f"\n=== {cfg.run_name} on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===")

    # ---------------------------------------------------------------- Requirement 1
    key = (cfg.dataset, cfg.img_size, cfg.data_path, cfg.max_per_class)
    if key not in _IMAGE_CACHE:
        root = get_dataset_root(cfg.dataset, cfg.data_path)
        paths, y, classes = scan_image_folder(root, cfg.max_per_class, cfg.seed)
        log(f"[Req1] {len(paths)} images, {len(classes)} classes {classes} - inspecting & caching ...")
        specs = inspect_images(paths, seed=cfg.seed)
        t0 = time.perf_counter(); imgs = load_and_cache(paths, cfg.img_size)
        specs["cache_seconds"] = time.perf_counter() - t0
        _IMAGE_CACHE[key] = (paths, y, classes, specs, imgs)
    paths, y, classes, specs, imgs = _IMAGE_CACHE[key]
    tr, va, te = stratified_split(y, cfg.split, cfg.seed)
    root_dir = os.path.commonpath(paths)
    with open(os.path.join(out, "split_manifest.csv"), "w", newline="") as fh:   # exact split, for later comparisons
        w = csv.writer(fh); w.writerow(["split", "label", "path"])
        for name, idx in (("train", tr), ("val", va), ("test", te)):
            w.writerows([name, classes[y[i]], os.path.relpath(paths[i], root_dir)] for i in idx)
    ev_tf, tr_tf = eval_transform(), train_transform(ds_info["augment"], cfg.img_size)
    ds = lambda idx, tf: CachedImageDataset(imgs[idx], y[idx], tf)
    train_aug, train_clean, val_ds, test_ds = ds(tr, tr_tf), ds(tr, ev_tf), ds(va, ev_tf), ds(te, ev_tf)

    plots.plot_class_distribution(classes, y, (tr, va, te), fig("fig_class_distribution.png"))
    plots.plot_split_pie((tr, va, te), cfg.split, fig("fig_split_pie.png"))
    ex = [int(np.where(y == c)[0][0]) for c in range(min(3, len(classes)))]
    plots.plot_augmentation_examples(imgs, ex, classes, y, tr_tf, fig("fig_augmentation_examples.png"))
    if cfg.backbone in ("resnet50", "mobilenet_v2"):
        plots.plot_architecture(cfg.backbone, len(classes), fig("fig_architecture.png"))

    # ---------------------------------------------------------------- Approach-1
    log(f"[Approach-1] frozen {bb_info['pretty']} feature extraction ...")
    fx, dim = build_feature_extractor(cfg.backbone, cfg.pretrained)
    bs = cfg.batch_size * 2
    Xtr, ytr, t_tr = extract_features(fx, train_clean, device, bs, cfg.num_workers)
    Xva, yva, t_va = extract_features(fx, val_ds, device, bs, cfg.num_workers)
    Xte, yte, t_te = extract_features(fx, test_ds, device, bs, cfg.num_workers)
    log(f"  features: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}  ({t_tr+t_va+t_te:.1f}s)")
    fx_stats = model_stats(fx); del fx
    a1 = {}
    for kind in cfg.ml_classifiers:
        clf, info = train_ml_classifier(kind, Xtr, ytr, Xva, yva, cfg.ml_C_grid, cfg.seed)
        p_te, t_pred = predict_timed(clf, Xte)
        m_te = compute_metrics(yte, p_te, classes); m_va = compute_metrics(yva, clf.predict(Xva), classes)
        lin = clf[-1]; n_ml_params = int(lin.coef_.size + lin.intercept_.size)
        a1[kind] = dict(test=m_te, val=m_va, **info, ml_params=n_ml_params,
                        train_seconds=t_tr + t_va + info["fit_seconds_grid"],
                        train_seconds_best_only=t_tr + info["fit_seconds_best"],
                        infer_ms_per_image=1000 * (t_te + t_pred) / len(yte))
        log("  " + summary_line(f"A1 {kind} (C={info['best_C']})", m_te))
        plots.plot_confusion_matrix(m_te["confusion_matrix"], classes,
                                    f"A1 - {'Linear SVM' if kind=='svm' else 'Logistic Regression'} (test)",
                                    fig(f"fig_cm_a1_{kind}.png"))

    # ---------------------------------------------------------------- Approach-2
    log(f"[Approach-2] end-to-end fine-tuning of {bb_info['pretty']} ...")
    model = build_end_to_end(cfg.backbone, len(classes), cfg.dropout, cfg.pretrained)
    model, hist, tinfo = train_end_to_end(model, train_aug, val_ds, y[tr], len(classes), cfg, device, log)
    p_te, t_inf = e2e_predict(model, test_ds, device, bs, cfg.num_workers)
    p_va, _ = e2e_predict(model, val_ds, device, bs, cfg.num_workers)
    m_te = compute_metrics(yte, p_te, classes); m_va = compute_metrics(yva, p_va, classes)
    a2 = dict(test=m_te, val=m_va, history=hist, **tinfo, **model_stats(model),
              infer_ms_per_image=1000 * t_inf / len(yte))
    log("  " + summary_line("A2 end-to-end", m_te))
    plots.plot_learning_curves(hist, fig("fig_learning_curves.png"), tinfo["best_epoch"])
    plots.plot_confusion_matrix(m_te["confusion_matrix"], classes, "A2 - End-to-end CNN (test)",
                                fig("fig_cm_a2.png"), cmap="Oranges")
    plots.plot_confusion_matrix(m_va["confusion_matrix"], classes, "A2 - End-to-end CNN (validation)",
                                fig("fig_cm_a2_val.png"), cmap="Oranges")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- Requirement 4 figures
    mk = {k: a1[k]["test"] for k in a1}; mk["a2"] = a2["test"]
    plots.plot_metric_comparison(mk, fig("fig_metrics_comparison.png"))
    times = {k: dict(train_s=a1[k]["train_seconds"], infer_ms=a1[k]["infer_ms_per_image"]) for k in a1}
    times["a2"] = dict(train_s=a2["train_seconds"], infer_ms=a2["infer_ms_per_image"])
    plots.plot_time_comparison(times, fig("fig_time_comparison.png"))

    results = dict(
        config=cfg.to_dict(), dataset=dict(key=cfg.dataset, **{k: v for k, v in ds_info.items()}),
        backbone=dict(key=cfg.backbone, **bb_info, feature_extractor=fx_stats),
        classes=classes, n_total=len(y),
        class_counts={c: int((y == i).sum()) for i, c in enumerate(classes)},
        split_sizes=dict(train=len(tr), val=len(va), test=len(te)), specs=specs,
        approach1=a1, approach2=a2,
        env=dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                 torch=torch.__version__, python=platform.python_version()),
    )
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"[done] saved to {out}/")
    return results
