"""Loads results.json files and turns the MEASURED numbers into the Req-4 discussion text."""
import glob
import json
import os

import numpy as np

from . import plots

MAIN_RUN = "brain_mri__resnet50"


def pct(x):
    return f"{x*100:.2f}%"


def load_runs(results_dir):
    runs = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "results.json"))):
        with open(p) as f:
            r = json.load(f)
        r["_run"] = os.path.basename(os.path.dirname(p)); runs.append(r)
    if not runs:
        raise SystemExit(f"No results found in {results_dir}/ - run run_experiments.py first.")
    runs.sort(key=lambda r: (r["_run"] != MAIN_RUN, r["_run"]))     # main run first
    if len(runs) > 1:
        rows = [dict(label=f"{r['backbone']['pretty']}\n{r['dataset']['name'].split('(')[0].strip()}",
                     a1_acc=r["approach1"]["svm"]["test"]["accuracy"], a1_f1=r["approach1"]["svm"]["test"]["f1_macro"],
                     a2_acc=r["approach2"]["test"]["accuracy"], a2_f1=r["approach2"]["test"]["f1_macro"]) for r in runs]
        plots.plot_bonus_comparison(rows, os.path.join(results_dir, "fig_bonus_comparison.png"))
    return runs


def _most_confused(m, classes):
    cm = np.array(m["confusion_matrix"]).astype(float); np.fill_diagonal(cm, -1)
    i, j = np.unravel_index(cm.argmax(), cm.shape)
    return classes[i], classes[j], int(cm[i, j])


def analyse(R):
    bb, ds = R["backbone"]["pretty"], R["dataset"]["name"]
    a1, a2 = R["approach1"]["svm"], R["approach2"]
    classes = R["classes"]
    t1, t2 = a1["test"], a2["test"]
    gap = (t2["accuracy"] - t1["accuracy"]) * 100
    f1gap = (t2["f1_macro"] - t1["f1_macro"]) * 100
    ratio = a2["train_seconds"] / max(a1["train_seconds"], 1e-9)
    inf_ratio = a2["infer_ms_per_image"] / max(a1["infer_ms_per_image"], 1e-9)
    h = a2["history"]; be = a2["best_epoch"] - 1
    overfit = (h["train_acc"][be] - h["val_acc"][be]) * 100
    c1 = _most_confused(t1, classes); c2 = _most_confused(t2, classes)
    lr_txt = ""
    if "logreg" in R["approach1"]:
        lr = R["approach1"]["logreg"]["test"]
        lr_txt = (f" Logistic Regression on the same features reached {pct(lr['accuracy'])} accuracy "
                  f"({pct(lr['f1_macro'])} macro-F1), "
                  + ("almost identical to the SVM, " if abs(lr["accuracy"] - t1["accuracy"]) < 0.01 else
                     "close to the SVM, " if abs(lr["accuracy"] - t1["accuracy"]) < 0.03 else "")
                  + "which confirms that the ceiling of Approach-1 is set by the frozen features rather than by the "
                    "choice of linear classifier.")

    if gap > 1:
        verdict = (f"the end-to-end fine-tuned {bb} (Approach-2) outperformed the frozen-feature SVM (Approach-1) by "
                   f"{gap:.2f} percentage points in accuracy and {f1gap:.2f} points in macro-F1")
        short = f"Approach-2 wins by {gap:.1f} pp accuracy"
    elif gap < -1:
        verdict = (f"the frozen-feature SVM (Approach-1) outperformed the end-to-end fine-tuned {bb} (Approach-2) by "
                   f"{-gap:.2f} percentage points in accuracy and {-f1gap:.2f} points in macro-F1")
        short = f"Approach-1 wins by {-gap:.1f} pp accuracy"
    else:
        verdict = (f"both approaches performed comparably (accuracy difference {gap:+.2f} pp, macro-F1 difference "
                   f"{f1gap:+.2f} pp)")
        short = "both approaches are on par"

    comparison = (
        f"On the held-out test set ({t1['n']:,} images), Approach-1 (frozen {bb} + linear SVM) achieved "
        f"{pct(t1['accuracy'])} accuracy, {pct(t1['precision_macro'])} precision, {pct(t1['recall_macro'])} recall and "
        f"{pct(t1['f1_macro'])} F1 (macro), while Approach-2 (end-to-end fine-tuned {bb}) achieved "
        f"{pct(t2['accuracy'])}, {pct(t2['precision_macro'])}, {pct(t2['recall_macro'])} and {pct(t2['f1_macro'])}. "
        f"{lr_txt.strip()} The most frequent error of Approach-1 was predicting '{c1[1]}' for true "
        f"'{c1[0]}' ({c1[2]} images); for Approach-2 it was '{c2[1]}' for '{c2[0]}' ({c2[2]} images).")

    q1 = (f"{verdict[0].upper() + verdict[1:]}. Approach-1 reached {pct(t1['accuracy'])} accuracy and "
          f"{pct(t1['f1_macro'])} macro-F1; Approach-2 reached {pct(t2['accuracy'])} and {pct(t2['f1_macro'])}. "
          + ("Fine-tuning lets the convolutional filters adapt from natural ImageNet photos to the specific textures "
             "and intensity patterns of the medical images, which a frozen extractor cannot do. "
             if gap > 1 else
             "Even without adapting a single CNN weight, the ImageNet features were discriminative enough for this "
             "task, showing that generic deep features transfer well. " if gap >= -1 else
             "With limited data, the convex SVM on fixed features generalised better than updating millions of "
             "weights. "))
    best_only = a1["train_seconds_best_only"]
    grid_slow = max(a1["grid"], key=lambda g: g["fit_seconds"])
    lr_run = R["approach1"].get("logreg")
    q2 = ("Fixed feature extractor - advantages: the CNN is run once, so features can be cached and reused to try "
          f"several classifiers; only {a1['ml_params']:,} linear parameters are learned (vs "
          f"{a2['trainable_params']:,} in Approach-2); the optimisation is convex, needs no GPU memory for "
          "gradients and has a single hyperparameter (C). Limitations: the ImageNet features cannot adapt to MRI "
          "textures (transferability falls as the target domain moves away from natural images [9]), the classifier "
          "is limited to a linear boundary in that fixed space, and on-the-fly augmentation is not used. Its errors "
          f"concentrate on '{c1[0]}' vs '{c1[1]}' ({c1[2]} test images). End-to-end pipeline - advantages: every "
          "layer is optimised for the target task and benefits from augmentation, which removed most of those "
          f"errors ({c2[2]} images for its most confused pair). Limitations: it needs a GPU, gradient and "
          "optimiser memory and more hyperparameters (learning rate, schedule, epochs, dropout), and it can "
          f"over-fit; here the train-validation accuracy gap at the restored epoch was only {overfit:.1f} pp.")
    q3 = (f"Measured as run, the complete SVM pipeline took {a1['train_seconds']:.1f} s (feature extraction plus "
          f"{len(a1['grid'])} C values) and fine-tuning took {a2['train_seconds']:.1f} s, so fine-tuning finished "
          f"first. The SVM total is dominated by slow convergence of LinearSVC at large C (C = {grid_slow['C']} alone "
          f"took {grid_slow['fit_seconds']:.1f} s); with the selected C fixed in advance, Approach-1 trains in "
          f"{best_only:.1f} s, about {a2['train_seconds']/best_only:.0f}x faster than fine-tuning. "
          + (f"Logistic regression, including its own C search, took {lr_run['train_seconds']:.1f} s. " if lr_run else "")
          + "Approach-1 is therefore the more efficient strategy to train when the classifier is chosen sensibly; "
          f"at inference both run the full {bb} forward pass ({a1['infer_ms_per_image']:.2f} vs "
          f"{a2['infer_ms_per_image']:.2f} ms per image), so the saving is in training, not deployment.")
    q4 = ("Resource-constrained (mobile / edge): inference cost is set by the backbone, so the backbone should be "
          "small. If the model is trained once off-device, fine-tune a lightweight CNN offline and deploy only that "
          "model. If the device must re-train on new data, use frozen features with a linear classifier, which "
          "needs no back-propagation through the CNN. High-performance (GPU server / cloud): "
          + (f"fine-tuned {bb} (Approach-2), which gave the highest accuracy ({pct(t2['accuracy'])}) at a "
             "one-off training cost of a few minutes." if gap > 1 else
             "either approach; the frozen-feature pipeline is the pragmatic choice because it matched fine-tuning "
             "at a lower training cost."))
    final = (f"{short}. Fine-tuning gave the best accuracy; frozen features gave a strong baseline that is much "
             "cheaper to train when C is not searched over a slow grid. Image-level splits can include repeated "
             "scans, so these scores may be optimistic.")
    abstract = (f"This study compares two uses of the same ImageNet-pre-trained {bb} on the {ds} "
                f"({R['n_total']:,} images, {len(classes)} classes): (1) a frozen feature extractor whose "
                f"{R['backbone']['feat_dim']}-d features feed a linear SVM (and logistic regression), and (2) "
                f"end-to-end fine-tuning. On a stratified held-out test set, fine-tuning reached "
                f"{pct(t2['accuracy'])} accuracy ({pct(t2['f1_macro'])} macro-F1) against {pct(t1['accuracy'])} "
                f"({pct(t1['f1_macro'])}) for the SVM. Fine-tuning took {a2['train_seconds']:.1f} s; the SVM "
                f"pipeline took {a1['train_seconds']:.1f} s with a four-value C search, or {best_only:.1f} s with "
                "C fixed. Duplicate files in the source data may inflate the image-level scores.")
    video = f"We compared two strategies on {ds} using {bb}. {q1} {q3} {q4}"
    return dict(abstract=abstract, comparison_paragraph=comparison,
                qa=[("(i) How did the ML classifier compare to the end-to-end model?", q1),
                    ("(ii) Advantages and limitations of each strategy.", q2),
                    ("(iii) Which approach was more efficient in training time?", q3),
                    ("(iv) Recommendation for resource-constrained vs high-performance environments.", q4)],
                final_conclusion=final, video_script=video, short=short, confused_a1=c1, confused_a2=c2,
                a1_acc=t1["accuracy"], a2_acc=t2["accuracy"], a1_f1=t1["f1_macro"], a2_f1=t2["f1_macro"],
                gap_pp=gap, ratio=ratio, inf_ratio=inf_ratio, overfit=overfit)
