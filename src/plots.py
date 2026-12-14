"""All figures used in the report and on the A3 poster (Req 1 & 4 infographics)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

# Fixed categorical order (validated default palette) - colour follows the entity, never rank.
C = dict(svm="#257de0", a2="#f47230", logreg="#00b894", train="#257de0", val="#f47230", test="#00b894",
         ink="#191919", ink2="#666666", grid="#e6e6e6", extra="#f2a600", extra2="#6a4ce2")
LABEL = dict(svm="Approach-1: features + Linear SVM", logreg="Approach-1: features + Log. Regression",
             a2="Approach-2: end-to-end fine-tuned CNN")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"],
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _save(fig, path):
    fig.savefig(path); plt.close(fig); return path


def plot_class_distribution(classes, y, splits, path):
    tr, va, te = splits
    x = np.arange(len(classes)); w = 0.26
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, (name, idx) in enumerate([("Train", tr), ("Validation", va), ("Test", te)]):
        cnt = np.bincount(y[idx], minlength=len(classes))
        bars = ax.bar(x + (k - 1) * w, cnt, w - 0.02, label=f"{name} (n={len(idx)})",
                      color=[C["train"], C["val"], C["test"]][k])
        ax.bar_label(bars, fontsize=7, color=C["ink2"], padding=1)
    ax.set_xticks(x, classes); ax.set_ylabel("Images"); ax.grid(axis="x", visible=False)
    ax.set_title("Class distribution per split (stratified)", loc="left", fontsize=11, color=C["ink"])
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, path)


def plot_split_pie(splits, ratios, path):
    sizes = [len(s) for s in splits]
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.pie(sizes, colors=[C["train"], C["val"], C["test"]], startangle=90, counterclock=False,
           wedgeprops=dict(edgecolor="white", linewidth=2),
           labels=[f"Train\n{int(ratios[0]*100)}% ({sizes[0]})", f"Val\n{int(ratios[1]*100)}% ({sizes[1]})",
                   f"Test\n{int(ratios[2]*100)}% ({sizes[2]})"], textprops=dict(fontsize=9, color=C["ink"]))
    return _save(fig, path)


def plot_augmentation_examples(images_u8, idxs, class_names, labels, aug_tf, path, n_aug=4, seed=0):
    import torch                                   # lazy: report/poster generation needs no PyTorch
    from .data_preprocessing import denormalize
    torch.manual_seed(seed)
    fig, axes = plt.subplots(len(idxs), n_aug + 1, figsize=(1.9 * (n_aug + 1), 1.95 * len(idxs)))
    for r, i in enumerate(idxs):
        axes[r, 0].imshow(images_u8[i].permute(1, 2, 0).numpy())
        axes[r, 0].set_title(f"Original ({class_names[labels[i]]})", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(denormalize(aug_tf(images_u8[i])).permute(1, 2, 0).numpy())
            axes[r, c].set_title(f"Augmented #{c}", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_learning_curves(hist, path, best_epoch=None):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, key, title in [(a1, "loss", "Loss"), (a2, "acc", "Accuracy")]:
        ax.plot(hist["epoch"], hist[f"train_{key}"], color=C["train"], lw=2, marker="o", ms=4, label="Train")
        ax.plot(hist["epoch"], hist[f"val_{key}"], color=C["val"], lw=2, marker="o", ms=4, label="Validation")
        if best_epoch:
            ax.axvline(best_epoch, color=C["ink2"], lw=1, ls="--")
            ax.text(best_epoch, ax.get_ylim()[1], " best", color=C["ink2"], fontsize=8, va="top")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Epoch"); ax.set_title(f"Approach-2 {title}", loc="left", fontsize=11)
        ax.legend(fontsize=8)
    return _save(fig, path)


def plot_confusion_matrix(cm, classes, title, path, cmap="Blues"):
    cm = np.asarray(cm); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.6 + 0.35 * len(classes), 3.2 + 0.3 * len(classes)))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]*100:.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else C["ink"])
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, path)


def plot_metric_comparison(metrics_by_key, path, keys=("svm", "logreg", "a2")):
    names = [("accuracy", "Accuracy"), ("precision_macro", "Precision"), ("recall_macro", "Recall"),
             ("f1_macro", "F1-score")]
    keys = [k for k in keys if k in metrics_by_key]
    x = np.arange(len(names)); w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lo = min(metrics_by_key[k][m] for k in keys for m, _ in names)
    for i, k in enumerate(keys):
        vals = [metrics_by_key[k][m] * 100 for m, _ in names]
        bars = ax.bar(x + (i - (len(keys) - 1) / 2) * w, vals, w - 0.03, color=C[k], label=LABEL[k])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=C["ink2"], padding=1)
    ax.set_xticks(x, [n for _, n in names]); ax.set_ylabel("Test score (%, macro)")
    ax.set_ylim(max(0, (lo * 100) - 10), 100.5); ax.grid(axis="x", visible=False)
    ax.set_title("Test-set performance: Approach-1 vs Approach-2", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(keys))
    return _save(fig, path)


def plot_time_comparison(times, path):
    """times: {key: dict(train_s=..., infer_ms=...)} - two panels, one axis each (no dual axis)."""
    keys = [k for k in ("svm", "logreg", "a2") if k in times]
    short = dict(svm="A1: SVM", logreg="A1: LR", a2="A2: End-to-end")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.0))
    fig.subplots_adjust(wspace=0.55)
    for ax, field, title, fmt in [(a1, "train_s", "Total training time (s)", "%.1f s"),
                                  (a2, "infer_ms", "Inference time per image (ms)", "%.2f ms")]:
        vals = [times[k][field] for k in keys]
        bars = ax.barh([short[k] for k in keys], vals, color=[C[k] for k in keys], height=0.55)
        ax.bar_label(bars, fmt=fmt, fontsize=8, color=C["ink2"], padding=3)
        ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(0, max(vals) * 1.4)
    return _save(fig, path)


def plot_bonus_comparison(rows, path):
    """rows: list of dict(label, a1_acc, a1_f1, a2_acc, a2_f1)."""
    x = np.arange(len(rows)); w = 0.2
    fig, ax = plt.subplots(figsize=(max(6, 2.4 * len(rows)), 3.6))
    series = [("a1_acc", "A1 (SVM) accuracy", C["svm"]), ("a1_f1", "A1 (SVM) macro-F1", C["logreg"]),
              ("a2_acc", "A2 (end-to-end) accuracy", C["a2"]), ("a2_f1", "A2 (end-to-end) macro-F1", C["extra"])]
    lo = min(r[k] for r in rows for k, _, _ in series)
    for i, (k, lab, col) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, [r[k] * 100 for r in rows], w - 0.02, color=col, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=C["ink2"], padding=1)
    ax.set_xticks(x, [r["label"] for r in rows], fontsize=9); ax.set_ylim(max(0, lo * 100 - 10), 100.5)
    ax.set_ylabel("Test score (%)"); ax.grid(axis="x", visible=False)
    ax.set_title("Bonus: comparison across backbones / datasets", loc="left", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, path)


def plot_architecture(backbone, n_classes, path):
    """Block diagram of the backbone and how BOTH approaches attach to it.
    ResNet50 stage layout follows He et al. (2016), Table 1; MobileNetV2 follows Sandler et al. (2018), Table 2."""
    from matplotlib.patches import FancyBboxPatch
    if backbone == "resnet50":
        blocks = [("Input", "224x224x3"), ("conv1\n7x7, 64, /2", "112x112x64"), ("max-pool\n3x3, /2", "56x56x64"),
                  ("conv2_x\nbottleneck x3", "56x56x256"), ("conv3_x\nbottleneck x4", "28x28x512"),
                  ("conv4_x\nbottleneck x6", "14x14x1024"), ("conv5_x\nbottleneck x3", "7x7x2048"),
                  ("Global Avg\nPool", "2048-d")]
        src = "Stage layout adapted from He et al., CVPR 2016 (Table 1)"
        inset = ["1x1 conv (reduce)", "3x3 conv", "1x1 conv (expand)"]
        inset_t = "Bottleneck residual block"
    else:
        blocks = [("Input", "224x224x3"), ("conv 3x3, 32, /2", "112x112x32"),
                  ("17 inverted\nresidual blocks", "7x7x320"), ("conv 1x1\n1280", "7x7x1280"),
                  ("Global Avg\nPool", "1280-d")]
        src = "Layout adapted from Sandler et al., CVPR 2018 (Table 2)"
        inset = ["1x1 conv (expand x6)", "3x3 depthwise conv", "1x1 conv (linear proj.)"]
        inset_t = "Inverted residual block"
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(13, 4.1)); ax.set_xlim(0, n * 1.55 + 3.2); ax.set_ylim(0, 4.05); ax.axis("off")
    for i, (name, shape) in enumerate(blocks):
        x = 0.2 + i * 1.55
        col = "#cce3fd" if i not in (0, n - 1) else ("#efefef" if i == 0 else "#9dc8f7")
        ax.add_patch(FancyBboxPatch((x, 2.3), 1.3, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec="#1757ac", lw=1))
        ax.text(x + 0.65, 3.05, name, ha="center", va="center", fontsize=7.8, color=C["ink"])
        ax.text(x + 0.65, 2.48, shape, ha="center", va="center", fontsize=7.5, color=C["ink2"])
        if i < n - 1:
            ax.annotate("", (x + 1.55, 2.92), (x + 1.3, 2.92), arrowprops=dict(arrowstyle="->", color=C["ink2"]))
    ax.text(0.2, 3.8, "Pre-trained on ImageNet (shared by both approaches)", fontsize=9, color="#1757ac",
            weight="bold")
    xe = 0.2 + n * 1.55
    for y0, lab, col, txt in [(3.35, "Approach-1", C["svm"], "FROZEN features\n-> StandardScaler\n-> Linear SVM / LR"),
                              (1.75, "Approach-2", C["a2"], f"Dropout(0.3)\n-> FC({n_classes}) + softmax\nall layers fine-tuned")]:
        ax.add_patch(FancyBboxPatch((xe, y0 - 0.55), 2.6, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=col, lw=1.8))
        ax.text(xe + 1.3, y0 + 0.33, lab, ha="center", fontsize=9, color=col, weight="bold")
        ax.text(xe + 1.3, y0 - 0.15, txt, ha="center", va="center", fontsize=7.8, color=C["ink"])
        ax.annotate("", (xe, y0), (xe - 0.25, 2.92), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
    # inset block
    ax.text(0.2, 1.9, inset_t + ":", fontsize=8.5, color=C["ink"], weight="bold")
    for k, t in enumerate(inset):
        x = 0.2 + k * 2.0
        ax.add_patch(FancyBboxPatch((x, 0.65), 1.7, 0.6, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#f6f6f6", ec=C["ink2"], lw=0.8))
        ax.text(x + 0.85, 0.95, t, ha="center", va="center", fontsize=7.5)
        if k < 2:
            ax.annotate("", (x + 2.0, 0.95), (x + 1.7, 0.95), arrowprops=dict(arrowstyle="->", color=C["ink2"]))
    ax.annotate("", (6.0, 1.3), (0.2, 1.3), arrowprops=dict(arrowstyle="->", color=C["ink2"],
                connectionstyle="arc3,rad=-0.12", ls="--"))
    ax.text(3.1, 1.43, "identity shortcut (+)", fontsize=7, color=C["ink2"], ha="center")
    ax.text(0.2, 0.2, src, fontsize=7.5, color=C["ink2"], style="italic")
    return _save(fig, path)
