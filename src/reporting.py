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
        f"On the untouched test set ({t1['n']} images), Approach-1 (frozen {bb} + linear SVM) achieved "
        f"{pct(t1['accuracy'])} accuracy, {pct(t1['precision_macro'])} precision, {pct(t1['recall_macro'])} recall and "
        f"{pct(t1['f1_macro'])} F1 (macro), while Approach-2 (end-to-end fine-tuned {bb}) achieved "
        f"{pct(t2['accuracy'])}, {pct(t2['precision_macro'])}, {pct(t2['recall_macro'])} and {pct(t2['f1_macro'])}. "
        f"Overall, {verdict}.{lr_txt} The most frequent error of Approach-1 was predicting '{c1[1]}' for true "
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
    q2 = ("Fixed feature extractor - advantages: very cheap training (features are computed once and only "
          f"{a1['ml_params']:,} linear-classifier parameters are learned, versus {a2['trainable_params']:,} in "
          "Approach-2); a convex, deterministic optimisation that cannot get stuck or diverge; almost no "
          "hyperparameters (only C); low risk of over-fitting on small datasets; and the same features can be reused "
          "to try many classifiers in seconds. Limitations: the features were learned for ImageNet natural images "
          "and cannot adapt to the target domain (a domain gap for MRI / X-ray), the classifier is restricted to a "
          "linear decision boundary in that fixed space, and on-the-fly augmentation is not exploited. "
          "End-to-end pipeline - advantages: every layer is optimised jointly for the final objective, so features "
          "become domain-specific and augmentation improves robustness. Limitations: it needs a GPU, many more "
          "hyperparameters (learning rate, schedule, epochs, dropout), is sensitive to them, and can over-fit - at "
          f"the best epoch the train-validation accuracy gap was {overfit:.1f} pp"
          + (", which shows only mild over-fitting thanks to augmentation, weight decay and early stopping."
             if overfit < 5 else ", a sign of over-fitting that augmentation and early stopping only partly controlled."))
    q3 = (f"Approach-1 was clearly more efficient to train: {a1['train_seconds']:.1f} s in total (one forward pass "
          f"for feature extraction plus fitting the SVM for {len(a1['grid'])} C values) against "
          f"{a2['train_seconds']:.1f} s for {a2['epochs_run']} epochs of fine-tuning - about {ratio:.1f}x faster. "
          f"Fitting the best SVM alone took only {a1['fit_seconds_best']:.2f} s. At inference time, however, both "
          f"approaches must run the full {bb} forward pass, so the per-image cost was almost the same "
          f"({a1['infer_ms_per_image']:.2f} ms vs {a2['infer_ms_per_image']:.2f} ms): the efficiency advantage of "
          "Approach-1 is in training, not in deployment.")
    q4 = ("Resource-constrained (mobile / edge): when training or re-training must happen on limited hardware, "
          "Approach-1 is preferable because it needs no back-propagation through the CNN and adapts to new data in "
          "seconds. Since inference cost is dominated by the backbone, the backbone itself should be lightweight "
          "(e.g. MobileNetV2, 3.5 M parameters), ideally quantised. "
          + ("If the accuracy gain of fine-tuning is important (as here), the best edge strategy is to fine-tune a "
             "lightweight CNN once offline on a GPU and deploy only the resulting model. " if gap > 1 else "")
          + "High-performance environment (GPU server / cloud): "
          + (f"Approach-2 is recommended because it delivered the highest accuracy ({pct(t2['accuracy'])}) and the "
             "training cost is affordable and paid only once." if gap > 1 else
             f"either approach works; Approach-1 is the pragmatic choice since it matched the end-to-end model at a "
             f"{ratio:.0f}x lower training cost, while Approach-2 remains attractive if more data become available."))

    final = (f"Using {bb} on the {ds}, {short}. The frozen-feature pipeline is the fastest and simplest strong "
             f"baseline ({ratio:.1f}x less training time), while end-to-end fine-tuning "
             + ("delivers the best accuracy by adapting the features to the medical domain." if gap > 1 else
                "did not justify its extra cost on this dataset.")
             + " For safety-critical medical use, recall on the tumour/disease classes and the confusion between "
             f"'{c2[0]}' and '{c2[1]}' deserve the most attention in future work (more data, higher resolution, "
             "partial fine-tuning of only the last blocks as a middle ground).")

    abstract = (f"This study compares two ways of using the same ImageNet pre-trained {bb} for image "
                f"classification on the {ds} ({R['n_total']:,} images, {len(classes)} classes): (1) a fixed feature "
                f"extractor whose {R['backbone']['feat_dim']}-d features feed a linear SVM, and (2) end-to-end "
                f"fine-tuning of the whole network. On a stratified held-out test set, Approach-1 achieved "
                f"{pct(t1['accuracy'])} accuracy ({pct(t1['f1_macro'])} macro-F1) and Approach-2 achieved "
                f"{pct(t2['accuracy'])} ({pct(t2['f1_macro'])} macro-F1), while Approach-1 trained {ratio:.1f}x "
                f"faster ({a1['train_seconds']:.0f} s vs {a2['train_seconds']:.0f} s). We discuss the trade-off between "
                f"accuracy and computational cost and give recommendations for edge and high-performance settings.")

    video = f"""# 1-minute video script (~150 words)

**[0:00-0:15] Introduction**
"Hi, I'm Salma Madian. For my Deep Learning project I used the {ds} - {R['n_total']:,} images in {len(classes)} classes:
{', '.join(classes)}. My backbone is {bb}, pre-trained on ImageNet."

**[0:15-0:40] Comparative analysis**
"I compared two approaches with the same {bb}. In Approach-1 I froze the network, extracted
{R['backbone']['feat_dim']}-dimensional features and trained a linear SVM: {t1['accuracy']*100:.1f}% accuracy and
{t1['f1_macro']*100:.1f}% F1, trained in {a1['train_seconds']:.0f} seconds. In Approach-2 I fine-tuned the whole network
end-to-end: {t2['accuracy']*100:.1f}% accuracy and {t2['f1_macro']*100:.1f}% F1, but training took {a2['train_seconds']:.0f} seconds -
about {ratio:.0f} times longer."

**[0:40-1:00] Technical insights (personal evaluation - say it in your own words)**
"In my view, {'fine-tuning is worth it when accuracy matters most, because the features adapt to medical images' if gap > 1 else 'frozen pre-trained features are a surprisingly strong and cheap baseline'}.
But a fixed extractor trains in seconds and is ideal for constrained hardware - although inference still costs a full
CNN pass, so on the edge I would pair it with a lightweight model like MobileNetV2. Thank you!"
"""
    return dict(abstract=abstract, comparison_paragraph=comparison,
                qa=[("(i) How did the ML classifier compare to the end-to-end model?", q1),
                    ("(ii) Advantages and limitations of each strategy.", q2),
                    ("(iii) Which approach was more efficient in training time?", q3),
                    ("(iv) Recommendation for resource-constrained vs high-performance environments.", q4)],
                final_conclusion=final, video_script=video, short=short,
                a1_acc=t1["accuracy"], a2_acc=t2["accuracy"], a1_f1=t1["f1_macro"], a2_f1=t2["f1_macro"],
                gap_pp=gap, ratio=ratio, inf_ratio=inf_ratio, overfit=overfit)
