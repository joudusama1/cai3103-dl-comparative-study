"""Builds the full project report (Requirements 1-4 + bonus) from results/*/results.json.

    python make_report.py                 # -> report/CAI3103_DL_Project_Report.docx (+ .pdf if LibreOffice exists)
    python make_report.py --results /tmp/smoke_results

Every number in the report is read from the experiment output - nothing is typed by hand.
The discussion text is generated from the measured results, so re-read it once and adjust wording if you wish.
"""
import argparse
import datetime
import glob
import json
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

from src.config import (BACKBONE_INFO, COLLEGE, COURSE, DEPARTMENT, GITHUB_URL, LECTURER, STUDENT_IDS, TEAM)
from src.reporting import analyse, load_runs, pct

BLUE = RGBColor(0x1B, 0x4F, 0x9C)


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
def build(results_dir, out_dir):
    runs = load_runs(results_dir)
    R = runs[0]; A = analyse(R)                      # main run = first (brain_mri__resnet50 by default)
    d = os.path.join(results_dir, R["_run"]); f = lambda n: os.path.join(d, n)
    ds, bb, cfg = R["dataset"], R["backbone"], R["config"]
    classes = R["classes"]; a1, a2 = R["approach1"], R["approach2"]; svm = a1["svm"]

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.0)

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
        ["Code repository", GITHUB_URL],
        ["Compute", f"{R['env']['gpu'] or 'CPU'} - PyTorch {R['env']['torch']}"],
    ], widths=[4, 12], bold_first_col=True)
    doc.add_page_break()

    # ---------------- abstract
    h(doc, "Abstract", 1)
    para(doc, A["abstract"])

    # ================= Requirement 1
    h(doc, "1. Requirement 1 - Dataset Selection and Technical Specifications", 1)
    h(doc, "1.1 Dataset metadata", 2)
    table(doc, ["Attribute", "Value"], [
        ["Dataset", ds["name"]], ["Source", ds["source"]], ["Access link", ds["url"]],
        ["Problem domain", ds["domain"]], ["Total samples (N)", f"{R['n_total']:,} images"],
        ["Classes", f"{len(classes)}: " + ", ".join(classes)],
        ["Images per class", ", ".join(f"{c}: {n:,}" for c, n in R["class_counts"].items())],
    ], widths=[4, 12], bold_first_col=True)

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
        ("Pooling and de-duplication", "All images in the original Kaggle sub-folders are pooled, and duplicate "
         "copies (same class and file name) are removed so that our own stratified split is fully controlled."),
        ("Colour conversion", "Every image is converted to 3-channel RGB (PIL `convert('RGB')`)."),
        ("Resizing", f"Bilinear resizing to {cfg['img_size']}x{cfg['img_size']} px, the native input size of "
         f"{bb['pretty']}. The resized uint8 images are cached in memory once, so all epochs are I/O-free."),
        ("Pixel normalisation", "Pixel values are scaled from [0, 255] to [0, 1] and then standardised channel-wise "
         "with the ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225), which are the statistics "
         "the backbone was pre-trained with."),
        ("Feature standardisation (Approach-1 only)", "The extracted deep-feature vectors are z-scored "
         "(StandardScaler fitted on the training set only) before the SVM / Logistic Regression."),
    ])

    h(doc, "1.4 Data augmentation", 2)
    para(doc, "Augmentation is applied on-the-fly to the TRAINING split only, so the model sees a slightly different "
              "version of each image every epoch; validation and test images are never augmented. It is used in "
              "Approach-2, where the network weights are learned. In Approach-1 the CNN is frozen and features are "
              "extracted once from the clean images, which is the standard fixed-feature-extractor protocol.")
    aug = ds["augment"]
    table(doc, ["Technique", "Justification for this dataset"], [[a, b] for a, b in ds["augment_why"]],
          widths=[4.5, 11.5], bold_first_col=True)
    figure(doc, f("fig_augmentation_examples.png"), "Figure 1 - Original training images and four random "
           "augmented versions of each (the same transform pipeline used during training).")

    h(doc, "1.5 Data splitting", 2)
    s = R["split_sizes"]; sr = cfg["split"]
    para(doc, f"The pooled dataset is split with stratified random sampling (scikit-learn, seed = {cfg['seed']}) "
              f"into {int(sr[0]*100)}% training, {int(sr[1]*100)}% validation and {int(sr[2]*100)}% testing, which "
              "preserves the class proportions in every subset. The validation set is used for model selection "
              "only (SVM C value, early stopping and the best epoch); the test set is used ONCE, for the final "
              "results of both approaches, so the comparison is fair.")
    table(doc, ["Split", "Images", "Share", "Used for"], [
        ["Training", f"{s['train']:,}", f"{sr[0]*100:.0f}%", "Fit SVM/LR (A1); fine-tune CNN (A2)"],
        ["Validation", f"{s['val']:,}", f"{sr[1]*100:.0f}%", "Choose C (A1); early stopping/best epoch (A2)"],
        ["Testing", f"{s['test']:,}", f"{sr[2]*100:.0f}%", "Final, untouched evaluation of both approaches"],
        ["Total", f"{R['n_total']:,}", "100%", ""],
    ], widths=[3, 2.5, 2, 8.5])
    figure(doc, f("fig_class_distribution.png"), "Figure 2 - Class distribution of each split.", 13)

    # ================= Requirement 2
    h(doc, "2. Requirement 2 - Deep Learning Model Selection", 1)
    h(doc, "2.1 Selected pre-trained CNN", 2)
    para(doc, f"{bb['pretty']} [1], pre-trained on ImageNet-1k [5] (torchvision weights), is the single backbone "
              "used by BOTH approaches:")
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
            ("Depth vs. cost", "50 layers built from 16 bottleneck blocks (1x1 reduce -> 3x3 -> 1x1 expand) give "
             "strong representational power at about 25.6 M parameters and 4.1 GFLOPs, far cheaper than VGG16 "
             "(138 M parameters, 15.5 GFLOPs)."),
            ("Rich generic features", "The global-average-pooled conv5 output (2048-d) is a compact, highly "
             "transferable descriptor, which makes ResNet50 one of the most common fixed feature extractors in "
             "transfer-learning studies - ideal for Approach-1."),
            ("Batch Normalisation", "BN after every convolution speeds up convergence and allows a relatively "
             "large learning rate during fine-tuning."),
            ("Proven in medical imaging", "ImageNet-pre-trained ResNets are a standard, well-documented baseline "
             "for MRI and X-ray classification, which makes our results easy to compare with the literature."),
            ("Fair comparison", "Because the same network is used in both pipelines, any performance difference is "
             "caused by the learning strategy (frozen vs. fine-tuned), not by the architecture."),
        ])
    figure(doc, f("fig_architecture.png"), f"Figure 3 - {bb['pretty']} architecture and how both approaches use it. "
           f"Stage structure adapted from {bb['short_cite']} [1].", 16.5)

    h(doc, "2.3 Hyperparameters", 2)
    table(doc, ["Hyperparameter", "Approach-1 (features + ML)", "Approach-2 (end-to-end)"], [
        ["Backbone / weights", f"{bb['pretty']}, ImageNet-1k, frozen", f"{bb['pretty']}, ImageNet-1k, all layers trainable"],
        ["Input size", f"{cfg['img_size']}x{cfg['img_size']}x3", f"{cfg['img_size']}x{cfg['img_size']}x3"],
        ["Feature vector", f"{bb['feat_dim']}-d (global average pooling)", "-"],
        ["Classifier", "Linear SVM (LinearSVC, kernel = linear); Logistic Regression", f"Dropout({cfg['dropout']}) + FC({len(classes)}) + softmax"],
        ["Regularisation C", f"grid {list(cfg['ml_C_grid'])}; selected SVM C = {svm['best_C']}"
         + (f", LR C = {a1['logreg']['best_C']}" if 'logreg' in a1 else ""), "-"],
        ["Class imbalance", "class_weight = 'balanced'", "class-weighted cross-entropy"],
        ["Feature scaling", "StandardScaler", "-"],
        ["Optimizer", "liblinear / L-BFGS (scikit-learn)", f"{cfg['optimizer']} (weight decay {cfg['weight_decay']})"],
        ["Learning rate", "-", f"{cfg['lr']} with {cfg['scheduler']}"],
        ["Batch size", f"{cfg['batch_size']*2} (feature extraction)", f"{cfg['batch_size']}"],
        ["Epochs", "-", f"max {cfg['epochs']}, early stopping patience {cfg['patience']} (ran {a2['epochs_run']}, best = {a2['best_epoch']})"],
        ["Loss", "hinge (SVM) / log-loss (LR)", "cross-entropy"],
        ["Mixed precision", "FP16 inference on GPU", "FP16 autocast + GradScaler on GPU"],
        ["Data augmentation", "none (frozen features)", "see Section 1.4"],
        ["Random seed", cfg["seed"], cfg["seed"]],
    ], widths=[3.6, 6.2, 6.2], font=9)

    # ================= Requirement 3
    h(doc, "3. Requirement 3 - Implementation Framework", 1)
    h(doc, "3.1 Approach-1: DL-based feature learning + ML classifier", 2)
    bullets(doc, [
        f"The frozen {bb['pretty']} (eval mode, no gradients) converts each image into a {bb['feat_dim']}-d feature "
        f"vector: train {s['train']}x{bb['feat_dim']}, validation {s['val']}x{bb['feat_dim']}, test {s['test']}x{bb['feat_dim']}.",
        "Features are standardised, then a linear-kernel SVM and a Logistic Regression model are trained on the "
        "training features. C is chosen from the grid by macro-F1 on the validation features.",
        "The selected models are evaluated once on the test features.",
    ])
    ks = [k for k in ("svm", "logreg") if k in a1]
    table(doc, ["Metric (test set)"] + [("Linear SVM" if k == "svm" else "Logistic Regression") for k in ks],
          metric_rows([a1[k]["test"] for k in ks], ks), widths=[5] + [4] * len(ks))
    para(doc, "Per-class results of the linear SVM (test set):", size=10)
    table(doc, ["Class", "Precision", "Recall", "F1-score", "Support"], per_class_rows(svm["test"], classes), font=9)
    figure(doc, f("fig_cm_a1_svm.png"), "Figure 4 - Confusion matrix, Approach-1 Linear SVM (test).", 9)
    figure(doc, f("fig_cm_a1_logreg.png"), "Figure 5 - Confusion matrix, Approach-1 Logistic Regression (test).", 9)

    h(doc, "3.2 Approach-2: End-to-end deep learning model", 2)
    bullets(doc, [
        f"The {bb['pretty']} head is replaced by Dropout({cfg['dropout']}) + Linear({bb['feat_dim']} -> {len(classes)}).",
        f"All {a2['trainable_params']/1e6:.1f} M parameters are fine-tuned with {cfg['optimizer']} (lr {cfg['lr']}, "
        f"cosine decay), batch size {cfg['batch_size']}, class-weighted cross-entropy and the augmentation of Section 1.4.",
        f"Training ran for {a2['epochs_run']} epochs; the checkpoint with the lowest validation loss (epoch "
        f"{a2['best_epoch']}) was restored and evaluated once on the test set.",
    ])
    table(doc, ["Metric", "Validation", "Test"], metric_rows([a2["val"], a2["test"]], 2), widths=[5, 4, 4])
    para(doc, "Per-class results of the end-to-end model (test set):", size=10)
    table(doc, ["Class", "Precision", "Recall", "F1-score", "Support"], per_class_rows(a2["test"], classes), font=9)
    figure(doc, f("fig_learning_curves.png"), "Figure 6 - Approach-2 learning curves (training vs. validation loss "
           "and accuracy); the dashed line marks the restored best epoch.")
    figure(doc, f("fig_cm_a2.png"), "Figure 7 - Confusion matrix, Approach-2 end-to-end CNN (test).", 9)

    # ================= Requirement 4
    h(doc, "4. Requirement 4 - Comparative Analysis and Insights", 1)
    h(doc, "4.1 Performance comparison", 2)
    cmp_rows = metric_rows([a1[k]["test"] for k in ks] + [a2["test"]], 3)[:4]
    cmp_rows += [
        ["Total training time"] + [f"{a1[k]['train_seconds']:.1f} s" for k in ks] + [f"{a2['train_seconds']:.1f} s"],
        ["Inference time / image"] + [f"{a1[k]['infer_ms_per_image']:.2f} ms" for k in ks] + [f"{a2['infer_ms_per_image']:.2f} ms"],
        ["Trainable parameters"] + [f"{a1[k]['ml_params']:,}" for k in ks] + [f"{a2['trainable_params']:,}"],
        ["Stored model size"] + [f"{bb['feature_extractor']['size_mb']:.1f} MB CNN + {a1[k]['ml_params']*4/1024:.0f} KB" for k in ks]
        + [f"{a2['size_mb']:.1f} MB"],
    ]
    table(doc, ["Test set"] + [("A1: Linear SVM" if k == "svm" else "A1: Log. Reg.") for k in ks] + ["A2: End-to-end"],
          cmp_rows, font=9)
    para(doc, "Training time for Approach-1 = feature extraction of the training and validation sets + fitting the "
              "classifier for every C in the grid. Training time for Approach-2 = all fine-tuning epochs including "
              "per-epoch validation. Inference time is measured on the test set with the same hardware and batch "
              "size, and includes the CNN forward pass for both approaches.", size=9.5)
    figure(doc, f("fig_metrics_comparison.png"), "Figure 8 - Test-set Accuracy, Precision, Recall and F1 (macro) "
           "of both approaches.")
    figure(doc, f("fig_time_comparison.png"), "Figure 9 - Training time and per-image inference time.")
    para(doc, A["comparison_paragraph"])

    h(doc, "4.2 Conclusion and insights", 2)
    for q, ans in A["qa"]:
        para(doc, ans, bold_lead=q)
    para(doc, A["final_conclusion"], bold_lead="Overall conclusion.")

    # ================= Bonus
    if len(runs) > 1:
        h(doc, "5. Bonus - Additional CNN Model and Additional Dataset", 1)
        para(doc, "To test whether the conclusions generalise, the identical pipeline (same splits ratio, "
                  "hyperparameters and evaluation) was re-run with an extra CNN architecture and/or on a second dataset.")
        rows = []
        for r in runs:
            x = analyse(r)
            rows.append([r["dataset"]["name"], r["backbone"]["pretty"], f"{r['n_total']:,} / {len(r['classes'])}",
                         pct(r["approach1"]["svm"]["test"]["accuracy"]), pct(r["approach1"]["svm"]["test"]["f1_macro"]),
                         pct(r["approach2"]["test"]["accuracy"]), pct(r["approach2"]["test"]["f1_macro"]),
                         f"{r['approach1']['svm']['train_seconds']:.0f} s / {r['approach2']['train_seconds']:.0f} s",
                         f"{r['approach2']['size_mb']:.0f} MB"])
        table(doc, ["Dataset", "CNN", "N / classes", "A1 Acc", "A1 F1", "A2 Acc", "A2 F1", "Train time A1 / A2", "Model size"],
              rows, font=8)
        bp = os.path.join(results_dir, "fig_bonus_comparison.png")
        figure(doc, bp, "Figure 10 - Approach-1 vs Approach-2 across all runs.")
        for r in runs[1:]:
            rd = os.path.join(results_dir, r["_run"])
            figure(doc, os.path.join(rd, "fig_metrics_comparison.png"),
                   f"{r['dataset']['name']} - {r['backbone']['pretty']}: metric comparison.", 13)
        para(doc, analyse_bonus(runs))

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
            "networks?,\" in Proc. NeurIPS, 2014, pp. 3320-3328."]
    for i, r in enumerate(refs, 1):
        para(doc, r, bold_lead=f"[{i}]", size=9.5)
    h(doc, "Appendix - Reproducibility", 2)
    para(doc, f"All code is available at {GITHUB_URL}. Run `python run_experiments.py --bonus` (or the Colab "
              f"notebook) to reproduce every number, then `python make_report.py` and `python make_poster.py`. "
              f"Environment: {R['env']['gpu'] or 'CPU'}, PyTorch {R['env']['torch']}, Python {R['env']['python']}. "
              f"Generated {datetime.date.today():%d %B %Y}.", size=10)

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
        fh.write(A["video_script"])
    print("saved", os.path.join(out_dir, "video_script.md"))


def analyse_bonus(runs):
    parts = []
    main = runs[0]
    for r in runs[1:]:
        x, m = analyse(r), analyse(main)
        if r["dataset"]["key"] == main["dataset"]["key"]:
            parts.append(
                f"Extra CNN ({r['backbone']['pretty']}, same dataset): Approach-1 reached {pct(x['a1_acc'])} and "
                f"Approach-2 {pct(x['a2_acc'])} accuracy, versus {pct(m['a1_acc'])} / {pct(m['a2_acc'])} for "
                f"{main['backbone']['pretty']}. {r['backbone']['pretty']} has {r['approach2']['trainable_params']/1e6:.1f} M "
                f"parameters ({r['approach2']['size_mb']:.0f} MB) against {main['approach2']['trainable_params']/1e6:.1f} M "
                f"({main['approach2']['size_mb']:.0f} MB), and its inference took {r['approach2']['infer_ms_per_image']:.2f} ms "
                f"per image vs {main['approach2']['infer_ms_per_image']:.2f} ms. "
                + ("The gap between the two approaches follows the same direction as with the main backbone. "
                   if np.sign(x['gap_pp']) == np.sign(m['gap_pp']) else
                   "Interestingly, the ranking of the two approaches differs from the main backbone. "))
        else:
            parts.append(
                f"Extra dataset ({r['dataset']['name']}, {r['backbone']['pretty']}): Approach-1 reached "
                f"{pct(x['a1_acc'])} accuracy / {pct(x['a1_f1'])} macro-F1 and Approach-2 {pct(x['a2_acc'])} / "
                f"{pct(x['a2_f1'])}. "
                + ("The same conclusion holds on this second dataset. " if np.sign(x['gap_pp']) == np.sign(m['gap_pp'])
                   else "On this dataset the ranking reverses, showing the result is dataset-dependent. "))
    return " ".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    a = ap.parse_args()
    build(a.results, a.out)
