"""Generates the A3 landscape poster (template layout: Req 1-4 panels) from the experiment results.

    python make_poster.py                       # -> poster/CAI3103_Poster_A3.pdf + .png (300 dpi)
"""
import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import DEPARTMENT, LECTURER, TEAM
from src.reporting import analyse, load_runs

BLUE, ORANGE, PURPLE, GREEN = "#1b4f9c", "#ef7d22", "#6b3fa0", "#2e8b3e"
TINT = {BLUE: "#e8f0fb", ORANGE: "#fdf0e4", PURPLE: "#f1ebf7", GREEN: "#e9f5eb"}
INK, INK2 = "#191919", "#555555"


def panel(fig, x, y, w, h, color, title):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=TINT[color], ec=color, lw=2.2, zorder=-2))
    fig.patches.append(FancyBboxPatch((x, y + h - 0.042), w, 0.042, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=color, ec=color, lw=2.2, zorder=-1))
    fig.text(x + 0.012, y + h - 0.021, title, color="white", fontsize=13.5, weight="bold", va="center")


def image(fig, path, rect, title=None):
    ax = fig.add_axes(rect); ax.axis("off")
    if os.path.exists(path):
        ax.imshow(mpimg.imread(path))
    if title:
        ax.set_title(title, fontsize=9, color=INK, weight="bold")
    return ax


def text_block(fig, x, y, items, width=62, size=9.6, gap=0.0045):
    """items: list of (bold_label, text). Draws top-down from y; returns the y where it stopped."""
    line_h = size / 72 / 11.69 * 1.32
    for label, body in items:
        lines = textwrap.wrap(f"{label}: {body}", width)
        first = True
        for ln in lines:
            if first and ln.startswith(label):
                t = fig.text(x, y, label + ":", fontsize=size, weight="bold", color=INK, va="top")
                off = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width + 0.003
                fig.text(x + off, y, ln[len(label) + 1:].lstrip(), fontsize=size, color=INK, va="top")
            else:
                fig.text(x + 0.008, y, ln, fontsize=size, color=INK, va="top")
            first = False; y -= line_h
        y -= gap
    return y


def mini_table(fig, rect, header, rows, color, size=8.6, col_w=None):
    ax = fig.add_axes(rect); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(size); t.scale(1, 1.32)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#9a9a9a"); cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(color); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("white")
            if c == 0:
                cell.get_text().set_weight("bold")
    return ax


def build(results_dir, out_dir):
    runs = load_runs(results_dir); R = runs[0]; A = analyse(R)
    d = os.path.join(results_dir, R["_run"]); f = lambda n: os.path.join(d, n)
    ds, bb, cfg, sp = R["dataset"], R["backbone"], R["config"], R["specs"]
    a1, a2 = R["approach1"], R["approach2"]; svm = a1["svm"]; lr = a1.get("logreg")
    P = lambda x: f"{x*100:.2f}%"
    from make_report import DUPLICATE_AUDIT
    dup_note = (f"Validity: {DUPLICATE_AUDIT['files'] - DUPLICATE_AUDIT['unique_hashes']} of the "
                f"{DUPLICATE_AUDIT['files']:,} files are exact duplicates, so image-level scores may be "
                "slightly optimistic." if DUPLICATE_AUDIT and ds["key"] == "brain_mri" else "")

    fig = plt.figure(figsize=(16.54, 11.69))                       # A3 landscape
    fig.patches.append(plt.Rectangle((0.004, 0.004), 0.992, 0.992, transform=fig.transFigure, fill=False,
                                     ec="#333333", lw=1.2))
    # ------------------------------------------------------------------ header
    image(fig, "assets/aast_logo.png", [0.022, 0.885, 0.075, 0.1])
    fig.text(0.06, 0.872, "College of Computing\nand Information Technology", ha="center", fontsize=9,
             weight="bold", va="top")
    fig.patches.append(FancyBboxPatch((0.14, 0.905), 0.70, 0.08, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, fc=BLUE, ec=BLUE))
    fig.text(0.49, 0.945, "COMPARATIVE STUDY: END-TO-END DEEP LEARNING\nVS. DL-BASED FEATURE LEARNING",
             ha="center", va="center", color="white", fontsize=22, weight="bold", linespacing=1.15)
    fig.text(0.86, 0.945, f"{ds['name']}\n+ {bb['pretty']}", ha="left", va="center", fontsize=10, color=BLUE,
             weight="bold")
    fig.text(0.14, 0.885, "Course: Deep Learning (CAI3103)", fontsize=12, weight="bold", va="top")
    fig.text(0.14, 0.862, f"Department: {DEPARTMENT}", fontsize=12, weight="bold", va="top")
    fig.add_artist(plt.Line2D([0.46, 0.46], [0.845, 0.89], transform=fig.transFigure, color=BLUE, lw=1.5))
    fig.text(0.475, 0.885, f"Lecturer: {LECTURER}", fontsize=12, weight="bold", va="top")
    fig.text(0.475, 0.862, ("Student: " if len(TEAM) == 1 else "Team Members: ") + ", ".join(TEAM), fontsize=12, weight="bold", va="top")

    L, Rx, W = 0.015, 0.508, 0.477
    # ------------------------------------------------------------------ REQ 1
    y0, h = 0.505, 0.33
    panel(fig, L, y0, W, h, BLUE, "REQUIREMENT 1: DATASET SELECTION & TECHNICAL SPECIFICATIONS")
    aug = ds["augment"]
    aug_txt = ", ".join(filter(None, ["H-flip" if aug.get("hflip") else None, f"rotation ±{aug['rotation']}°",
                                      f"crop {int(aug['crop_scale'][0]*100)}-100%",
                                      f"brightness/contrast ±{int(aug['brightness']*100)}%"]))
    why = ("mimics head tilt, framing & scanner-intensity differences; no vertical flip (anatomically impossible)"
           if ds["key"] == "brain_mri" else "mimics positioning & exposure differences; no flip (heart is on the left)")
    sz = R["split_sizes"]; sr = cfg["split"]
    text_block(fig, L + 0.01, y0 + h - 0.055, [
        ("Dataset Metadata", f"{ds['name']} - {ds['source'].split(',')[0]}; domain: {ds['domain']}; "
                             f"N = {R['n_total']:,} images"),
        ("Technical Specifications", f"native {sp['width_min']}-{sp['width_max']} px (median {sp['width_median']}), "
                                     f"{'grayscale' if sp['grayscale_fraction']>0.9 else 'mixed'} MRI -> 3-ch RGB; "
                                     f"{len(R['classes'])} classes: {', '.join(R['classes'])}"),
        ("Data Preprocessing", f"pool folders, drop repeated file names, RGB conversion, bilinear resize to {cfg['img_size']}x{cfg['img_size']}, "
                               "scale to [0,1], ImageNet mean/std normalisation"),
        ("Data Augmentation", f"{aug_txt} (training set only) - {why}"),
        ("Data Splitting", f"stratified {int(sr[0]*100)}/{int(sr[1]*100)}/{int(sr[2]*100)} train/val/test = "
                           f"{sz['train']:,} / {sz['val']:,} / {sz['test']:,} (seed {cfg['seed']})"),
    ], width=60, size=9.4)
    image(fig, f("fig_augmentation_examples.png"), [L + 0.30, y0 + 0.118, 0.172, 0.165])
    fig.text(L + 0.386, y0 + 0.108, "Augmentation examples (original + 4 augmented)", ha="center", fontsize=8.5, color=INK2, style="italic")
    image(fig, f("fig_split_pie.png"), [L + 0.335, y0 + 0.004, 0.1, 0.095])

    # ------------------------------------------------------------------ REQ 2
    panel(fig, Rx, y0, W, h, ORANGE, "REQUIREMENT 2: DL MODEL SELECTION")
    image(fig, f("fig_architecture.png"), [Rx + 0.008, y0 + 0.155, W - 0.016, 0.13])
    fig.text(Rx + 0.012, y0 + 0.155, f"Selected Model: {bb['pretty']} (ImageNet-1k, {bb['params_m']} M params)",
             fontsize=10.5, weight="bold", va="top")
    fig.text(Rx + 0.465, y0 + 0.155, f"Diagram adapted from {bb['short_cite']}", fontsize=8, style="italic",
             color=INK2, va="top", ha="right")
    text_block(fig, Rx + 0.012, y0 + 0.13, [
        ("Why", "residual shortcuts make a 50-layer net stable to fine-tune; 2048-d GAP features "
                "are a strong, widely-used transferable descriptor; 5x fewer params than VGG16; same "
                "backbone in both approaches -> fair comparison"),
    ], width=50, size=9)
    hp = [["LR / Optimizer", "-", f"{cfg['lr']} / AdamW"], ["Batch / Epochs", f"{cfg['batch_size']*2} (extract) / -",
          f"{cfg['batch_size']} / {cfg['epochs']} (ES {cfg['patience']})"],
          ["Classifier", f"Linear SVM C={svm['best_C']}", f"Dropout {cfg['dropout']}+FC"],
          ["Weights", "frozen", "all fine-tuned"]]
    fig.text(Rx + 0.29, y0 + 0.142, "Hyperparameters Table", fontsize=9.5, weight="bold", va="top")
    mini_table(fig, [Rx + 0.255, y0 + 0.008, 0.215, 0.12], ["", "Approach-1", "Approach-2"], hp, ORANGE, 7.8,
               col_w=[0.3, 0.35, 0.35])

    # ------------------------------------------------------------------ REQ 3
    y3, h3 = 0.015, 0.48
    panel(fig, L, y3, W, h3, PURPLE, "REQUIREMENT 3: IMPLEMENTATION FRAMEWORK")
    fig.add_artist(plt.Line2D([L + W / 2] * 2, [y3 + 0.01, y3 + h3 - 0.05], transform=fig.transFigure,
                              color=PURPLE, lw=1.2, ls="--"))
    mrow = lambda m, k: P(m[k])
    keys = [("Accuracy", "accuracy"), ("Precision", "precision_macro"), ("Recall", "recall_macro"),
            ("F1-score", "f1_macro")]
    for i, (title, hdr, rows, ims) in enumerate([
        ("APPROACH-1: DL-FEATURES + ML CLASSIFIER", ["Metric (test)", "Linear SVM", "Log. Reg."],
         [[n, mrow(svm["test"], k), mrow(lr["test"], k) if lr else "-"] for n, k in keys]
         + [["Train time", f"{svm['train_seconds']:.1f} s", f"{lr['train_seconds']:.1f} s" if lr else "-"]],
         [(f("fig_cm_a1_svm.png"), None), (f("fig_cm_a1_logreg.png"), None)]),
        ("APPROACH-2: END-TO-END DEEP LEARNING", ["Metric", "Validation", "Test"],
         [[n, mrow(a2["val"], k), mrow(a2["test"], k)] for n, k in keys]
         + [["Train time", f"{a2['epochs_run']} epochs", f"{a2['train_seconds']:.1f} s"]],
         [(f("fig_cm_a2.png"), None), (f("fig_learning_curves.png"), None)]),
    ]):
        x = L + 0.01 + i * W / 2
        fig.text(x, y3 + h3 - 0.058, title, fontsize=9.8, weight="bold", va="top", color=INK)
        mini_table(fig, [x, y3 + 0.245, W / 2 - 0.02, 0.14], hdr, rows, BLUE, 8.6, col_w=[0.34, 0.33, 0.33])
        if i == 0:
            image(fig, ims[0][0], [x - 0.004, y3 + 0.075, 0.115, 0.165])
            image(fig, ims[1][0], [x + 0.111, y3 + 0.075, 0.115, 0.165])
            c1 = A["confused_a1"]
            fig.text(x, y3 + 0.072, "\n".join(textwrap.wrap(
                f"Confusion matrices: SVM (left), LR (right). Most errors are '{c1[0]}' predicted as "
                f"'{c1[1]}' ({c1[2]} test images). C chosen on validation macro-F1 from "
                f"{list(cfg['ml_C_grid'])}.", 62)), fontsize=8.3, va="top", color=INK, linespacing=1.3)
            if dup_note:
                fig.text(x, y3 + 0.027, "\n".join(textwrap.wrap(dup_note, 68)), fontsize=7.6, va="top",
                         color=INK2, style="italic", linespacing=1.3)
        else:
            image(fig, ims[0][0], [x - 0.004, y3 + 0.075, 0.105, 0.165])
            image(fig, ims[1][0], [x + 0.098, y3 + 0.095, 0.128, 0.125])
            fig.text(x + 0.16, y3 + 0.09, "Learning curves (loss / accuracy)", ha="center", fontsize=7.5,
                     color=INK2, style="italic")
            fig.text(x, y3 + 0.072, "\n".join(textwrap.wrap(
                f"Confusion matrix (test). Best epoch {a2['best_epoch']} of {a2['epochs_run']} restored (lowest "
                f"validation loss). {a2['trainable_params']/1e6:.1f} M trainable parameters vs "
                f"{svm['ml_params']:,} in Approach-1.", 62)), fontsize=8.3, va="top", color=INK, linespacing=1.3)

    # ------------------------------------------------------------------ REQ 4
    panel(fig, Rx, y3, W, h3, GREEN, "REQUIREMENT 4: COMPARATIVE ANALYSIS & INSIGHTS")
    fig.text(Rx + 0.012, y3 + h3 - 0.058, f"PERFORMANCE COMPARISON  -  {A['short']}", fontsize=11.5,
             weight="bold", va="top")
    image(fig, f("fig_metrics_comparison.png"), [Rx + 0.006, y3 + 0.215, 0.235, 0.19])
    fig.text(Rx + 0.2405, y3 + 0.31, "VS", fontsize=13, weight="bold", ha="center", color=GREEN)
    image(fig, f("fig_time_comparison.png"), [Rx + 0.247, y3 + 0.235, 0.225, 0.15])
    fig.text(Rx + 0.012, y3 + 0.214, "CONCLUSION & INSIGHTS", fontsize=11.5, weight="bold", va="top")
    t1, t2 = svm["test"], a2["test"]
    lrr = a1.get("logreg")
    edge = next((r for r in runs[1:] if r["dataset"]["key"] == R["dataset"]["key"]), None)
    pts = [
        ("(i) Performance", f"A2 {P(t2['accuracy'])} vs A1 {P(t1['accuracy'])} accuracy (F1 {P(t2['f1_macro'])} vs "
                            f"{P(t1['f1_macro'])}). " + ("Fine-tuning adapts ImageNet filters to MRI and removes most "
                            f"{A['confused_a1'][0]}/{A['confused_a1'][1]} errors." if A["gap_pp"] > 1 else
                            "Frozen features already transfer well.")),
        ("(ii) Frozen vs end-to-end", f"A1: features cached once, {svm['ml_params']:,} params, convex, no GPU "
                                      f"training - but ImageNet features stay fixed. A2: features adapt and use "
                                      f"augmentation - but needs a GPU, {a2['trainable_params']/1e6:.1f} M params "
                                      "and more tuning."),
        ("(iii) Training time", f"As run: A2 {a2['train_seconds']:.0f} s vs SVM {svm['train_seconds']:.0f} s "
                                f"(4-value C grid; slow at large C). With C fixed: SVM "
                                f"{svm['train_seconds_best_only']:.1f} s"
                                + (f"; LR {lrr['train_seconds']:.1f} s incl. grid" if lrr else "")
                                + f". Inference ~equal ({svm['infer_ms_per_image']:.1f} vs "
                                f"{a2['infer_ms_per_image']:.1f} ms): same CNN."),
        ("(iv) Recommendation", ("Edge: small backbone - " + (f"fine-tuned {edge['backbone']['pretty']} "
                                 f"{P(edge['approach2']['test']['accuracy'])}, {edge['approach2']['size_mb']:.0f} MB "
                                 f"vs {a2['size_mb']:.0f} MB; " if edge else "")
                                 + "frozen features + LR if it must re-train on-device. Server: "
                                 + (f"fine-tuned {bb['pretty']} (best accuracy)." if A["gap_pp"] > 1 else
                                    "either; A1 is cheaper."))),
    ]
    bw, bh = 0.229, 0.083
    for k, (lab, txt) in enumerate(pts):
        bx = Rx + 0.008 + (k % 2) * (bw + 0.004); by = y3 + 0.094 - (k // 2) * (bh + 0.004)
        fig.patches.append(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.01",
                                          transform=fig.transFigure, fc="white", ec=GREEN, lw=1.3, zorder=-1))
        fig.text(bx + 0.006, by + bh - 0.008, lab, fontsize=9.5, weight="bold", color=GREEN, va="top")
        fig.text(bx + 0.006, by + bh - 0.025, "\n".join(textwrap.wrap(txt, 57)), fontsize=8.0, va="top",
                 color=INK, linespacing=1.25)
    if len(runs) > 1:
        bonus = "  |  ".join(f"{r['backbone']['pretty']} on {r['dataset']['name'].split('(')[0].strip()}: "
                             f"A1 {r['approach1']['svm']['test']['accuracy']*100:.1f}% / "
                             f"A2 {r['approach2']['test']['accuracy']*100:.1f}%" for r in runs[1:])
        fig.text(Rx + 0.012, y3 + 0.193, "Bonus - " + bonus, fontsize=8.2, va="top", color=INK2,
                 style="italic")

    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "CAI3103_Poster_A3.pdf"); png = pdf.replace(".pdf", ".png")
    fig.savefig(pdf); fig.savefig(png, dpi=300); plt.close(fig)
    print("saved", pdf, "and", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="poster")
    a = ap.parse_args()
    build(a.results, a.out)
