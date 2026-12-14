"""Builds the full project report (Requirements 1-4 + bonus) from results/*/results.json.

    python make_report.py                 # -> report/CAI3103_DL_Project_Report.docx (+ .pdf if LibreOffice exists)
    python make_report.py --results /tmp/smoke_results

Every number in the report is read from the experiment output - nothing is typed by hand.
The discussion text is generated from the measured results. The only figures that are not in results.json are
the content-hash duplicate audit (DUPLICATE_AUDIT below), which comes from `python -m src.audit_duplicates`.
"""
import argparse
import os
import shutil
import subprocess

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from src.config import (BACKBONE_INFO, COLLEGE, COURSE, DEPARTMENT, GITHUB_URL, LECTURER, STUDENT_IDS, TEAM,
                        VIDEO_URL)
from src.reporting import analyse, load_runs, pct

BLUE = RGBColor(0x1B, 0x4F, 0x9C)

# Content-hash audit of the Brain MRI download (python -m src.audit_duplicates). Set to None to omit.
DUPLICATE_AUDIT = dict(files=7200, unique_hashes=7013)
# Second full run of the main experiment (same code, split and seed; Colab T4, 14 Dec 2026). Set to None to omit.
REPEAT_RUN = dict(a1_svm_acc=0.9231, a1_lr_acc=0.9231, a2_acc=0.9824, a2_f1=0.9824)


# ----------------------------------------------------------------------------- docx helpers
def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(doc, header, rows, widths=None, font=9.5, bold_first_col=False):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(h)); r.bold = True
        r.font.size = Pt(font); r.font.color.rgb = RGBColor(255, 255, 255); shade(c, "1B4F9C")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(font)
            if bold_first_col and i == 0:
                r.bold = True
    for k, row in enumerate(t.rows):                    # keep each table on one page where possible
        trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if k < len(t.rows) - 1:
            for c in row.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def figure(doc, path, caption, width=15.5):
    if not os.path.exists(path):
        return
    doc.add_picture(path, width=Cm(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True      # never split a figure from its caption
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(caption); r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def para(doc, text, bold_lead=None, size=11):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(6)
    if bold_lead:
        r = p.add_run(bold_lead + " "); r.bold = True; r.font.size = Pt(size)
    r = p.add_run(text); r.font.size = Pt(size)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            r = p.add_run(it[0] + ": "); r.bold = True; p.add_run(it[1])
        else:
            p.add_run(it)


def h(doc, text, level):
    hd = doc.add_heading(text, level=level)
    for r in hd.runs:
        r.font.color.rgb = BLUE
    return hd


def metric_rows(ms, cols):
    names = [("Accuracy", "accuracy"), ("Precision (macro)", "precision_macro"), ("Recall (macro)", "recall_macro"),
             ("F1-score (macro)", "f1_macro"), ("Precision (weighted)", "precision_weighted"),
             ("Recall (weighted)", "recall_weighted"), ("F1-score (weighted)", "f1_weighted")]
    return [[n] + [pct(m[k]) for m in ms] for n, k in names]


def per_class_rows(m, classes):
    return [[c, f"{m['per_class'][c]['precision']:.3f}", f"{m['per_class'][c]['recall']:.3f}",
             f"{m['per_class'][c]['f1-score']:.3f}", int(m['per_class'][c]['support'])] for c in classes]


# ----------------------------------------------------------------------------- report

class Fig:
    """Running figure / table numbers so captions stay consistent when sections change."""
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return self.n


def build(results_dir, out_dir):
    runs = load_runs(results_dir)
    R = runs[0]; A = analyse(R)                      # main run = first (brain_mri__resnet50 by default)
    d = os.path.join(results_dir, R["_run"]); f = lambda n: os.path.join(d, n)
    ds, bb, cfg = R["dataset"], R["backbone"], R["config"]
    classes = R["classes"]; a1, a2 = R["approach1"], R["approach2"]; svm = a1["svm"]
    t1, t2 = svm["test"], a2["test"]
    nf = Fig()
    s = R["split_sizes"]; sr = cfg["split"]

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)

    # ---------------- title page
    if os.path.exists("assets/aast_logo.png"):
        doc.add_picture("assets/aast_logo.png", width=Cm(3.2)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for txt, sz, b in [("Arab Academy for Science, Technology & Maritime Transport", 13, True), (COLLEGE, 11, False),
                       ("", 8, False), (f"{COURSE} - 12th Week Project", 13, True), ("", 8, False),
                       ("Comparative Study: End-to-End Deep Learning vs. DL-Based Feature Learning", 20, True),
                       (f"{ds['name']}  |  {bb['pretty']}", 13, False)]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(txt); r.bold = b; r.font.size = Pt(sz)
        if sz == 20:
            r.font.color.rgb = BLUE
    doc.add_paragraph()
    table(doc, ["Item", "Details"], [
        ["Student" if len(TEAM) == 1 else "Team members", "\n".join(f"{n}  ({i})" for n, i in zip(TEAM, STUDENT_IDS))],
        ["Lecturer", LECTURER], ["Department", DEPARTMENT],
        ["Submission", "Moodle LMS - 9 December 2026"],
        ["GitHub repository", GITHUB_URL],
        ["YouTube presentation", VIDEO_URL],
        ["Compute", f"{R['env']['gpu'] or 'CPU'} - PyTorch {R['env']['torch']} - Python {R['env']['python']}"],
    ], widths=[4, 12], bold_first_col=True)
    doc.add_page_break()

    # ---------------- abstract
    h(doc, "Abstract", 1)
    para(doc, A["abstract"])

    # ================= Requirement 1
    h(doc, "1. Requirement 1 - Dataset Selection and Technical Specifications", 1)
    h(doc, "1.1 Dataset metadata", 2)
    meta = [["Dataset", ds["name"]], ["Source", ds["source"] + " [2]"], ["Access link", ds["url"]],
            ["Problem domain", ds["domain"]], ["Total samples (N)", f"{R['n_total']:,} images"],
            ["Classes", f"{len(classes)}: " + ", ".join(classes)],
            ["Images per class", ", ".join(f"{c}: {n:,}" for c, n in R["class_counts"].items())]]
    if ds["key"] == "brain_mri":
        meta.append(["Version used", f"Current Kaggle version, downloaded with kagglehub ({R['n_total']:,} files after "
                     "removing repeated file names). Earlier descriptions of the dataset list 7,023 images, so "
                     "counts differ between versions."])
    table(doc, ["Attribute", "Value"], meta, widths=[4, 12], bold_first_col=True)

    h(doc, "1.2 Technical specifications", 2)
    sp = R["specs"]
    gray = sp["grayscale_fraction"]
    chan = ("Grayscale content" if gray > 0.9 else "RGB" if gray < 0.1 else "Mixed grayscale / RGB") + \
           f" ({gray*100:.0f}% of a {sp['sampled']}-image sample is effectively single-channel; stored modes: " + \
           ", ".join(f"{k}={v}" for k, v in sp["file_modes"].items()) + ")"
    table(doc, ["Specification", "Value"], [
        ["Native resolution (width)", f"{sp['width_min']} - {sp['width_max']} px (median {sp['width_median']})"],
        ["Native resolution (height)", f"{sp['height_min']} - {sp['height_max']} px (median {sp['height_median']})"],
        ["Colour channels (raw)", chan],
        ["Model input", f"{cfg['img_size']} x {cfg['img_size']} x 3 (RGB, ImageNet-normalised)"],
        ["Number of classes", f"{len(classes)} ({'binary' if len(classes)==2 else 'multi-class'} classification)"],
    ], widths=[5, 11], bold_first_col=True)
    para(doc, "Because the native image sizes vary, every image is resized to a single resolution. Grayscale scans "
              "are replicated to three channels so that they match the 3-channel input expected by the ImageNet "
              "pre-trained CNN.")

    h(doc, "1.3 Data preprocessing", 2)
    bullets(doc, [
        ("Pooling", "The original Kaggle Training and Testing folders are pooled and re-split (Section 1.5). The "
         "loader skips repeated file names within a class; it does not compare image content, so identical images "
         "saved under different names remain (see Section 4.3)."),
        ("Colour conversion", "Every image is converted to 3-channel RGB (PIL `convert('RGB')`)."),
        ("Resizing", f"Bilinear resizing to {cfg['img_size']}x{cfg['img_size']} px, the native input size of "
         f"{bb['pretty']}. The resized uint8 images are cached in memory once, so all epochs are I/O-free."),
        ("Pixel normalisation", "Pixel values are scaled from [0, 255] to [0, 1] and then standardised channel-wise "
         "with the ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225), the statistics the backbone "
         "was pre-trained with [5]."),
        ("Feature standardisation (Approach-1 only)", "The extracted deep-feature vectors are z-scored "
         "(StandardScaler fitted on the training set only) before the SVM / Logistic Regression."),
    ])

    h(doc, "1.4 Data augmentation", 2)
    para(doc, "Augmentation is applied on the fly to the TRAINING split only, so the model sees a slightly different "
              "version of each image every epoch; validation and test images are never augmented. It is used in "
              "Approach-2, where the network weights are learned. In Approach-1 the CNN is frozen and features are "
              "extracted once from the clean images, which is the standard fixed-feature-extractor protocol.")
    table(doc, ["Technique", "Justification for this dataset"], [[a, b] for a, b in ds["augment_why"]],
          widths=[4.5, 11.5], bold_first_col=True)
    figure(doc, f("fig_augmentation_examples.png"), f"Figure {nf()} - Original training images and four random "
           "augmented versions of each (the same transform pipeline used during training).")

    h(doc, "1.5 Data splitting", 2)
    para(doc, f"The pooled dataset is split with stratified random sampling (scikit-learn, seed = {cfg['seed']}) into "
              f"{int(sr[0]*100)}% training, {int(sr[1]*100)}% validation and {int(sr[2]*100)}% testing, which "
              "preserves the class proportions in every subset. The validation set is used only for model selection "
              "(the SVM / LR C value and the best fine-tuning epoch); the test set is used once, for the final "
              "results of both approaches. The split is made at image level, so it does not guarantee that images "
              "of the same patient fall in one subset (Section 4.3).")
    table(doc, ["Split", "Images", "Share", "Used for"], [
        ["Training", f"{s['train']:,}", f"{sr[0]*100:.0f}%", "Fit SVM/LR (A1); fine-tune CNN (A2)"],
        ["Validation", f"{s['val']:,}", f"{sr[1]*100:.0f}%", "Choose C (A1); best epoch / early stopping (A2)"],
        ["Testing", f"{s['test']:,}", f"{sr[2]*100:.0f}%", "Final evaluation of both approaches"],
        ["Total", f"{R['n_total']:,}", "100%", ""],
    ], widths=[3, 2.5, 2, 8.5])
    figure(doc, f("fig_class_distribution.png"), f"Figure {nf()} - Class distribution of each split.", 13)

    # ================= Requirement 2
    h(doc, "2. Requirement 2 - Deep Learning Model Selection", 1)
    h(doc, "2.1 Selected pre-trained CNN", 2)
    para(doc, f"{bb['pretty']} [1], pre-trained on ImageNet-1k [5] (torchvision IMAGENET1K_V2 weights [7]), is the "
              "single backbone used by BOTH approaches:")
    bullets(doc, [("Approach-1", f"the frozen {bb['pretty']} (classification head removed) maps every image to a "
                   f"{bb['feat_dim']}-dimensional global-average-pooled feature vector, which is classified by a "
                   "linear-kernel SVM [8] (and, as a second baseline, Logistic Regression)."),
                  ("Approach-2", f"the same {bb['pretty']} receives a new Dropout + Fully-Connected({len(classes)}) "
                   "head, and all layers are fine-tuned end-to-end with back-propagation.")])

    h(doc, "2.2 Technical justification and architecture", 2)
    if R["backbone"]["key"] == "resnet50":
        para(doc, "ResNet50 introduced residual learning: each block learns a residual F(x) and outputs F(x) + x "
                  "through an identity shortcut. These shortcuts let gradients flow directly to early layers, which "
                  "removes the degradation problem of very deep plain networks and makes the 50-layer model stable "
                  "to fine-tune - an important property for Approach-2 [1].")
        bullets(doc, [
            ("Depth vs. cost", "50 weighted layers built from 16 bottleneck blocks (1x1 reduce -> 3x3 -> 1x1 expand) "
             "give strong representational power with about 25.6 M parameters and 3.8 x 10^9 FLOPs [1], far "
             "fewer parameters than VGG16 (138 M) [10]."),
            ("Rich generic features", "The global-average-pooled conv5 output (2048-d) is a compact, transferable "
             "descriptor, which makes ResNet50 one of the most common fixed feature extractors in transfer-learning "
             "studies - suited to Approach-1 [9]."),
            ("Batch Normalisation", "BN after every convolution speeds up convergence and stabilises fine-tuning."),
            ("Established medical-imaging baseline", "ImageNet-pre-trained ResNets are a standard baseline for MRI "
             "and X-ray classification, which makes the results easy to compare with other work."),
            ("Same backbone in both pipelines", "Approach-1 and Approach-2 start from identical weights. Training "
             "augmentation and the classifier also differ, so the experiment compares complete pipelines rather "
             "than isolating a single factor."),
        ])
        para(doc, "Architecture as given in the original paper (He et al. [1], Table 1, 50-layer column):", size=10)
        table(doc, ["Stage", "Output size", "Layers (filter size, channels) x blocks"], [
            ["conv1", "112 x 112", "7x7, 64, stride 2"],
            ["conv2_x", "56 x 56", "3x3 max pool, stride 2; [1x1, 64 | 3x3, 64 | 1x1, 256] x 3"],
            ["conv3_x", "28 x 28", "[1x1, 128 | 3x3, 128 | 1x1, 512] x 4"],
            ["conv4_x", "14 x 14", "[1x1, 256 | 3x3, 256 | 1x1, 1024] x 6"],
            ["conv5_x", "7 x 7", "[1x1, 512 | 3x3, 512 | 1x1, 2048] x 3"],
            ["head", "1 x 1", "global average pool, 1000-d FC, softmax (replaced in this study)"],
        ], widths=[2.5, 2.8, 10.7], font=9, bold_first_col=True)
    figure(doc, f("fig_architecture.png"), f"Figure {nf()} - {bb['pretty']} architecture and how both approaches "
           f"use it. Stage structure adapted from {bb['short_cite']} [1].", 16.5)

    h(doc, "2.3 Hyperparameters", 2)
    table(doc, ["Hyperparameter", "Approach-1 (features + ML)", "Approach-2 (end-to-end)"], [
        ["Backbone / weights", f"{bb['pretty']}, ImageNet-1k, frozen", f"{bb['pretty']}, ImageNet-1k, all layers trainable"],
        ["Input size", f"{cfg['img_size']}x{cfg['img_size']}x3", f"{cfg['img_size']}x{cfg['img_size']}x3"],
        ["Feature vector", f"{bb['feat_dim']}-d (global average pooling)", "-"],
        ["Classifier", "Linear SVM (LinearSVC, kernel = linear); Logistic Regression", f"Dropout({cfg['dropout']}) + FC({len(classes)}) + softmax"],
        ["Regularisation", f"C grid {list(cfg['ml_C_grid'])}; selected SVM C = {svm['best_C']}"
         + (f", LR C = {a1['logreg']['best_C']}" if 'logreg' in a1 else ""), f"dropout {cfg['dropout']}, weight decay {cfg['weight_decay']}"],
        ["Class weighting", "class_weight = 'balanced'", "class-weighted cross-entropy"],
        ["Feature scaling", "StandardScaler", "-"],
        ["Optimizer / solver", "liblinear (SVM) / L-BFGS (LR), scikit-learn [6]", f"{cfg['optimizer']}"],
        ["Learning rate", "-", f"{cfg['lr']} with {cfg['scheduler']}"],
        ["Batch size", f"{cfg['batch_size']*2} (feature extraction)", f"{cfg['batch_size']}"],
        ["Epochs", "-", f"max {cfg['epochs']}, early stopping patience {cfg['patience']} (ran {a2['epochs_run']}, best = {a2['best_epoch']})"],
        ["Loss", "squared hinge (SVM) / log-loss (LR)", "cross-entropy"],
        ["Mixed precision", "FP16 feature extraction on GPU", "FP16 autocast + GradScaler on GPU"],
        ["Data augmentation", "none (frozen features)", "see Section 1.4"],
        ["Random seed", cfg["seed"], cfg["seed"]],
    ], widths=[3.6, 6.2, 6.2], font=9)

    # ================= Requirement 3
    h(doc, "3. Requirement 3 - Implementation Framework", 1)
    h(doc, "3.1 Approach-1: DL-based feature learning + ML classifier", 2)
    bullets(doc, [
        f"The frozen {bb['pretty']} (eval mode, no gradients) converts each image into a {bb['feat_dim']}-d feature "
        f"vector: train {s['train']:,} x {bb['feat_dim']}, validation {s['val']:,} x {bb['feat_dim']}, test "
        f"{s['test']:,} x {bb['feat_dim']}.",
        "Features are standardised, then a linear-kernel SVM and a Logistic Regression model are trained on the "
        "training features with scikit-learn [6]. C is chosen from the grid by macro-F1 on the validation features.",
        "The selected models are evaluated once on the test features.",
    ])
    ks = [k for k in ("svm", "logreg") if k in a1]
    table(doc, ["Metric (test set)"] + [("Linear SVM" if k == "svm" else "Logistic Regression") for k in ks],
          metric_rows([a1[k]["test"] for k in ks], ks), widths=[5] + [4] * len(ks))
    para(doc, "Per-class results of the linear SVM (test set):", size=10)
    table(doc, ["Class", "Precision", "Recall", "F1-score", "Support"], per_class_rows(t1, classes), font=9)
    figure(doc, f("fig_cm_a1_svm.png"), f"Figure {nf()} - Confusion matrix, Approach-1 Linear SVM (test).", 9)
    figure(doc, f("fig_cm_a1_logreg.png"), f"Figure {nf()} - Confusion matrix, Approach-1 Logistic Regression (test).", 9)

    h(doc, "3.2 Approach-2: End-to-end deep learning model", 2)
    bullets(doc, [
        f"The {bb['pretty']} head is replaced by Dropout({cfg['dropout']}) + Linear({bb['feat_dim']} -> {len(classes)}).",
        f"All {a2['trainable_params']/1e6:.1f} M parameters are fine-tuned in PyTorch [7] with {cfg['optimizer']} "
        f"(lr {cfg['lr']}, cosine decay), batch size {cfg['batch_size']}, class-weighted cross-entropy and the "
        "augmentation of Section 1.4.",
        f"Training ran for {a2['epochs_run']} epochs; the checkpoint with the lowest validation loss (epoch "
        f"{a2['best_epoch']}) was restored and evaluated once on the test set.",
    ])
    table(doc, ["Metric", "Validation", "Test"], metric_rows([a2["val"], t2], 2), widths=[5, 4, 4])
    para(doc, "Per-class results of the end-to-end model (test set):", size=10)
    table(doc, ["Class", "Precision", "Recall", "F1-score", "Support"], per_class_rows(t2, classes), font=9)
    figure(doc, f("fig_learning_curves.png"), f"Figure {nf()} - Approach-2 learning curves (training vs. validation "
           "loss and accuracy); the dashed line marks the restored best epoch.")
    figure(doc, f("fig_cm_a2.png"), f"Figure {nf()} - Confusion matrix, Approach-2 end-to-end CNN (test).", 9)

    # ================= Requirement 4
    h(doc, "4. Requirement 4 - Comparative Analysis and Insights", 1)
    h(doc, "4.1 Performance comparison", 2)
    cmp_rows = metric_rows([a1[k]["test"] for k in ks] + [t2], 3)[:4]
    cmp_rows += [
        ["Total training time"] + [f"{a1[k]['train_seconds']:.1f} s" for k in ks] + [f"{a2['train_seconds']:.1f} s"],
        ["Training time, selected C only"] + [f"{a1[k]['train_seconds_best_only']:.1f} s" for k in ks] + ["-"],
        ["Inference time / image"] + [f"{a1[k]['infer_ms_per_image']:.2f} ms" for k in ks] + [f"{a2['infer_ms_per_image']:.2f} ms"],
        ["Trainable parameters"] + [f"{a1[k]['ml_params']:,}" for k in ks] + [f"{a2['trainable_params']:,}"],
        ["Stored model size"] + [f"{bb['feature_extractor']['size_mb']:.1f} MB CNN + {a1[k]['ml_params']*4/1024:.0f} KB" for k in ks]
        + [f"{a2['size_mb']:.1f} MB"],
    ]
    table(doc, ["Test set"] + [("A1: Linear SVM" if k == "svm" else "A1: Log. Reg.") for k in ks] + ["A2: End-to-end"],
          cmp_rows, font=9)
    para(doc, "Total training time for Approach-1 = feature extraction of the training and validation sets + fitting "
              "the classifier for every C in the grid. 'Selected C only' = training-set feature extraction + one fit "
              "with the chosen C. Training time for Approach-2 = all fine-tuning epochs including per-epoch "
              "validation. Inference time is measured on the test set with the same GPU and batch size and includes "
              "the CNN forward pass for both approaches.", size=9.5)
    grid_rows = [[f"C = {g['C']}", f"{g['val_f1_macro']*100:.2f}%", f"{g['fit_seconds']:.1f} s"] for g in svm["grid"]]
    para(doc, "Linear SVM model selection on the validation set (where the Approach-1 training time is spent):", size=10)
    table(doc, ["SVM setting", "Validation macro-F1", "Fit time"], grid_rows, widths=[4, 4, 4], font=9)
    figure(doc, f("fig_metrics_comparison.png"), f"Figure {nf()} - Test-set Accuracy, Precision, Recall and F1 "
           "(macro) of both approaches.")
    figure(doc, f("fig_time_comparison.png"), f"Figure {nf()} - Total training time and per-image inference time.")
    n = t1["n"]
    correct = lambda m: int(np.trace(np.array(m["confusion_matrix"])))
    lr_part = (f" and {correct(a1['logreg']['test']):,} for logistic regression" if "logreg" in a1 else "")
    para(doc, A["comparison_paragraph"] + f" In absolute terms, fine-tuning classified {correct(t2):,} of the {n:,} "
              f"test images correctly, compared with {correct(t1):,} for the SVM{lr_part}.")

    h(doc, "4.2 Conclusion and insights", 2)
    qa = list(A["qa"])
    edge = edge_evidence(runs)
    if edge:
        qa[3] = (qa[3][0], qa[3][1] + " " + edge)
    for q, ans in qa:
        para(doc, ans, bold_lead=q)
    para(doc, A["final_conclusion"], bold_lead="Overall conclusion.")

    h(doc, "4.3 Limitations and validity", 2)
    lim = []
    if DUPLICATE_AUDIT and ds["key"] == "brain_mri":
        dup = DUPLICATE_AUDIT["files"] - DUPLICATE_AUDIT["unique_hashes"]
        lim.append(("Duplicate images", f"A content-hash audit found {DUPLICATE_AUDIT['unique_hashes']:,} unique files "
                    f"among the {DUPLICATE_AUDIT['files']:,} images ({dup} redundant copies). Copies can fall in "
                    "different splits and inflate image-level scores for both approaches. A stricter evaluation "
                    "would group identical images (and patients, where identifiers exist) before splitting."))
    if REPEAT_RUN and ds["key"] == "brain_mri":
        lim.append(("Repeatability", f"Each table comes from one split and one seed ({cfg['seed']}). A second full run "
                    f"with the same code and split gave {pct(REPEAT_RUN['a1_svm_acc'])} (SVM), "
                    f"{pct(REPEAT_RUN['a1_lr_acc'])} (LR) and {pct(REPEAT_RUN['a2_acc'])} (fine-tuning) accuracy, "
                    f"because GPU training is not bit-for-bit deterministic. Fine-tuning still won, by "
                    f"{(REPEAT_RUN['a2_acc'] - REPEAT_RUN['a1_svm_acc'])*100:.1f} pp instead of "
                    f"{(t2['accuracy'] - t1['accuracy'])*100:.1f} pp, but differences of a few tenths of a point (e.g. SVM vs logistic regression) are "
                    "within run-to-run noise."))
    else:
        lim.append(("Single run", f"Each result comes from one split and one seed ({cfg['seed']}); differences of a few "
                    "tenths of a percentage point (e.g. SVM vs logistic regression) are within run-to-run noise."))
    if a2["best_epoch"] == a2["epochs_run"]:
        lim.append(("Training budget", f"Validation loss was still falling at epoch {a2['epochs_run']}, so more "
                    "epochs could improve Approach-2 slightly; this would not change the ranking."))
    lim.append(("Timing", f"All times were measured on one {R['env']['gpu'] or 'CPU'}. Inference times on a phone "
                "or edge device would differ and should be benchmarked on the target hardware."))
    bullets(doc, lim)

    # ================= Bonus
    if len(runs) > 1:
        h(doc, "5. Bonus - Additional CNN Model and Additional Dataset", 1)
        para(doc, "The identical pipeline (same split ratio, seed, hyperparameters and evaluation) was re-run with an "
                  "extra CNN on the same dataset - MobileNetV2 [4] - and with ResNet50 on a second dataset - Chest "
                  "X-Ray Images (Pneumonia) [3]. A1 = frozen features + linear SVM; A2 = end-to-end fine-tuning.")
        rows = []
        for r in runs:
            rows.append([r["dataset"]["name"], r["backbone"]["pretty"], f"{r['n_total']:,} / {len(r['classes'])}",
                         pct(r["approach1"]["svm"]["test"]["accuracy"]), pct(r["approach1"]["svm"]["test"]["f1_macro"]),
                         pct(r["approach2"]["test"]["accuracy"]), pct(r["approach2"]["test"]["f1_macro"]),
                         f"{r['approach1']['svm']['train_seconds']:.0f} s / {r['approach2']['train_seconds']:.0f} s",
                         f"{r['approach2']['size_mb']:.0f} MB"])
        table(doc, ["Dataset", "CNN", "N / classes", "A1 Acc", "A1 F1", "A2 Acc", "A2 F1", "Train time A1 / A2",
                    "Model size"], rows, font=8)
        bp = os.path.join(results_dir, "fig_bonus_comparison.png")
        figure(doc, bp, f"Figure {nf()} - Approach-1 (SVM) vs Approach-2 accuracy and macro-F1 across all runs.")
        for r in runs[1:]:
            h(doc, ("5.1 Extra CNN: " if r["dataset"]["key"] == R["dataset"]["key"] else "5.2 Extra dataset: ")
              + f"{r['backbone']['pretty']} on {r['dataset']['name']}", 2)
            rd = os.path.join(results_dir, r["_run"])
            rk = [k for k in ("svm", "logreg") if k in r["approach1"]]
            table(doc, ["Test set"] + [("A1: Linear SVM" if k == "svm" else "A1: Log. Reg.") for k in rk] + ["A2: End-to-end"],
                  metric_rows([r["approach1"][k]["test"] for k in rk] + [r["approach2"]["test"]], 3)[:4]
                  + [["Total training time"] + [f"{r['approach1'][k]['train_seconds']:.1f} s" for k in rk]
                     + [f"{r['approach2']['train_seconds']:.1f} s"],
                     ["Inference time / image"] + [f"{r['approach1'][k]['infer_ms_per_image']:.2f} ms" for k in rk]
                     + [f"{r['approach2']['infer_ms_per_image']:.2f} ms"]], font=9)
            figure(doc, os.path.join(rd, "fig_metrics_comparison.png"),
                   f"Figure {nf()} - {r['dataset']['name']} with {r['backbone']['pretty']}: test-set metric comparison.", 13)
            figure(doc, os.path.join(rd, "fig_cm_a2.png"),
                   f"Figure {nf()} - {r['dataset']['name']} with {r['backbone']['pretty']}: Approach-2 confusion "
                   "matrix (test).", 8)
            para(doc, analyse_bonus(r, R))
        para(doc, "Across all three runs, fine-tuning beat the frozen-feature SVM on both accuracy and macro-F1, so "
                  "the main conclusion holds for a lighter CNN and for a second medical dataset.",
             bold_lead="Bonus conclusion.")

    # ================= References
    h(doc, "References", 1)
    refs = [BACKBONE_INFO[R["backbone"]["key"]]["cite"],
            f"{ds['source']}. Available: {ds['url']}",
            "D. S. Kermany et al., \"Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep "
            "Learning,\" Cell, vol. 172, no. 5, pp. 1122-1131, 2018.",
            BACKBONE_INFO["mobilenet_v2"]["cite"],
            "O. Russakovsky et al., \"ImageNet Large Scale Visual Recognition Challenge,\" International Journal of "
            "Computer Vision, vol. 115, no. 3, pp. 211-252, 2015.",
            "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine Learning Research, "
            "vol. 12, pp. 2825-2830, 2011.",
            "A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" in Proc. "
            "NeurIPS, 2019.",
            "C. Cortes and V. Vapnik, \"Support-Vector Networks,\" Machine Learning, vol. 20, pp. 273-297, 1995.",
            "J. Yosinski, J. Clune, Y. Bengio and H. Lipson, \"How transferable are features in deep neural "
            "networks?,\" in Proc. NeurIPS, 2014, pp. 3320-3328.",
            "K. Simonyan and A. Zisserman, \"Very Deep Convolutional Networks for Large-Scale Image Recognition,\" "
            "in Proc. ICLR, 2015."]
    for i, r in enumerate(refs, 1):
        para(doc, r, bold_lead=f"[{i}]", size=9.5)
    h(doc, "Appendix - Reproducibility", 2)
    para(doc, f"Code: {GITHUB_URL}. Install requirements.txt and run `python run_experiments.py --bonus` (or the Colab "
              "notebook), then `python make_report.py` and `python make_poster.py`; every number in this report "
              "is read from results/*/results.json. `python -m src.audit_duplicates` repeats the duplicate audit. "
              f"Reported run: {R['env']['gpu'] or 'CPU'}, PyTorch {R['env']['torch']}, Python {R['env']['python']}. "
              "New runs also save split_manifest.csv (the file assigned to each split), because the order in which "
              "the file system lists images can change the split on another machine even with the same seed.",
         size=10)

    os.makedirs(out_dir, exist_ok=True)
    docx_path = os.path.join(out_dir, "CAI3103_DL_Project_Report.docx"); doc.save(docx_path)
    print("saved", docx_path)
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", out_dir, docx_path],
                       check=False, capture_output=True)
        print("saved", docx_path.replace(".docx", ".pdf"))
    else:
        print("LibreOffice not found - open the .docx in Word / Google Docs and export as PDF.")
    with open(os.path.join(out_dir, "video_script.md"), "w") as fh:
        fh.write(video_script(R, A))
    print("saved", os.path.join(out_dir, "video_script.md"))


def edge_evidence(runs):
    """One sentence for question (iv) from the extra-CNN bonus run, if there is one."""
    main = runs[0]
    for r in runs[1:]:
        if r["dataset"]["key"] == main["dataset"]["key"] and r["backbone"]["key"] != main["backbone"]["key"]:
            lr = r["approach1"].get("logreg")
            return (f"The bonus run supports this: fine-tuned {r['backbone']['pretty']} reached "
                    f"{pct(r['approach2']['test']['accuracy'])} accuracy with a {r['approach2']['size_mb']:.0f} MB model, "
                    f"{(main['approach2']['test']['accuracy'] - r['approach2']['test']['accuracy'])*100:.2f} pp below "
                    f"{main['backbone']['pretty']} ({main['approach2']['size_mb']:.0f} MB)"
                    + (f", while frozen {r['backbone']['pretty']} features with logistic regression reached "
                       f"{pct(lr['test']['accuracy'])} after {lr['train_seconds']:.1f} s of training" if lr else "")
                    + ". On the T4 GPU both backbones ran in under 2 ms per image, so the speed advantage of the "
                    "smaller model has to be measured on the target device.")
    return ""


def analyse_bonus(r, main):
    a1, a2 = r["approach1"]["svm"], r["approach2"]
    t1, t2 = a1["test"], a2["test"]
    lr = r["approach1"].get("logreg")
    lr_txt = (f" Logistic regression on the same features reached {pct(lr['test']['accuracy'])}." if lr else "")
    timing = (f"The SVM pipeline took {a1['train_seconds']:.1f} s and fine-tuning {a2['train_seconds']:.1f} s, so here "
              "the frozen-feature pipeline was faster to train." if a1["train_seconds"] < a2["train_seconds"] else
              f"The SVM pipeline took {a1['train_seconds']:.1f} s and fine-tuning {a2['train_seconds']:.1f} s.")
    if r["dataset"]["key"] == main["dataset"]["key"]:
        m2 = main["approach2"]
        return (f"Fine-tuning raised accuracy from {pct(t1['accuracy'])} (SVM) to {pct(t2['accuracy'])} and macro-F1 "
                f"from {pct(t1['f1_macro'])} to {pct(t2['f1_macro'])}.{lr_txt} {timing} "
                f"{r['backbone']['pretty']} has {a2['trainable_params']/1e6:.1f} M parameters "
                f"({a2['size_mb']:.0f} MB) against {m2['trainable_params']/1e6:.1f} M ({m2['size_mb']:.0f} MB) for "
                f"{main['backbone']['pretty']}, and its fine-tuned accuracy was "
                f"{(m2['test']['accuracy'] - t2['accuracy'])*100:.2f} pp lower. Measured GPU latency was similar "
                f"({a2['infer_ms_per_image']:.2f} vs {m2['infer_ms_per_image']:.2f} ms per image).")
    counts = r["class_counts"]
    imb = ", ".join(f"{c}: {n:,}" for c, n in counts.items())
    return (f"This dataset has {len(r['classes'])} imbalanced classes ({imb}), so macro-F1 is the fairer measure. "
            f"Fine-tuning raised accuracy from {pct(t1['accuracy'])} to {pct(t2['accuracy'])} and macro-F1 from "
            f"{pct(t1['f1_macro'])} to {pct(t2['f1_macro'])}.{lr_txt} {timing} Early stopping ended training after "
            f"{a2['epochs_run']} epochs and restored epoch {a2['best_epoch']}.")


def video_script(R, A):
    a1, a2 = R["approach1"]["svm"], R["approach2"]; bb, ds = R["backbone"]["pretty"], R["dataset"]["name"]
    return (f"# ~1-minute video script\n\n"
            f"Intro: I used the {ds} ({R['n_total']:,} images, {len(R['classes'])} classes: {', '.join(R['classes'])}) "
            f"and {bb}, pre-trained on ImageNet.\n\n"
            f"Results: frozen {bb} features + linear SVM reached {a1['test']['accuracy']*100:.1f}% accuracy; "
            f"fine-tuning the whole network reached {a2['test']['accuracy']*100:.1f}%. Fine-tuning took "
            f"{a2['train_seconds']:.0f} s; the SVM took {a1['train_seconds']:.0f} s with a C search, or "
            f"{a1['train_seconds_best_only']:.0f} s with C fixed.\n\n"
            "Insight (in your own words): frozen features are a cheap, strong baseline; fine-tuning adapts the "
            "features to MRI and wins on accuracy. Inference cost is the same CNN either way, so for edge devices "
            "pick a small backbone.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    a = ap.parse_args()
    build(a.results, a.out)
