# CAI3103 Deep Learning - Comparative Study
### End-to-End Deep Learning vs. DL-Based Feature Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joudusama1/cai3103-dl-comparative-study/blob/main/notebooks/CAI3103_DL_Project.ipynb)

**Dataset:** [Brain Tumor MRI](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (glioma / meningioma / no tumor / pituitary)  
**Backbone:** ResNet50, ImageNet pre-trained (He et al., CVPR 2016)  
**Bonus:** MobileNetV2 on the same dataset (extra CNN) and ResNet50 on [Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (extra dataset)

| | Approach-1: DL features + ML | Approach-2: End-to-end DL |
|---|---|---|
| CNN | ResNet50, **frozen** | ResNet50, **all layers fine-tuned** |
| Output | 2048-d global-average-pooled feature vector | Dropout(0.3) + FC(num_classes) |
| Classifier | **Linear-kernel SVM** (+ Logistic Regression) | softmax |
| Tuning | C chosen on the validation set | AdamW, lr 1e-4, cosine, early stopping |

## Run it (Google Colab, free T4 GPU, about 30 min)
Click the **Open in Colab** badge above, set **Runtime -> T4 GPU**, fill in your team names in cell 2 and **Run all**.

Or from a terminal with a GPU:
```bash
pip install -r requirements.txt
python run_experiments.py --bonus   # main study + both bonus runs
python make_report.py               # -> report/CAI3103_DL_Project_Report.docx (+ .pdf)
python make_poster.py               # -> poster/CAI3103_Poster_A3.pdf / .png
python run_experiments.py --smoke   # 1-minute CPU self-test on synthetic images, no downloads
```

## Repository structure
| File | What it does | Brief requirement |
|---|---|---|
| `src/config.py` | Team info, datasets, augmentation justification, hyperparameters | all |
| `src/data_preprocessing.py` | Download, inspection, resizing, normalisation, augmentation, stratified split | Req 1 |
| `src/models.py` | Pre-trained backbones: frozen feature extractor / end-to-end classifier | Req 2 |
| `src/approach1_feature_extraction_ml.py` | DL feature extraction + Linear SVM / Logistic Regression | Req 3, Approach-1 |
| `src/approach2_end_to_end.py` | End-to-end fine-tuning (AMP, class weights, early stopping) | Req 3, Approach-2 |
| `src/evaluation.py` | Accuracy, Precision, Recall, F1 (macro and weighted), confusion matrix | Req 3 |
| `src/plots.py` | Bar charts, learning curves, confusion matrices, timing, architecture diagram | Req 1, 2, 4 |
| `src/pipeline.py` | Runs one full experiment and saves `results/<dataset>__<cnn>/results.json` and figures | - |
| `src/reporting.py` | Turns the measured results into the Req-4 discussion | Req 4 |
| `src/audit_duplicates.py` | Content-hash duplicate audit and cross-split check (`python -m src.audit_duplicates`) | Req 4 (validity) |
| `make_report.py` / `make_poster.py` | Build the report (docx/pdf) and the A3 poster from the results | Submission |

All numbers in the report and poster are read from `results/*/results.json` (committed, with every figure). The only exception is the duplicate-audit count in `make_report.py` (`DUPLICATE_AUDIT`), which comes from `src/audit_duplicates.py`.

## Results (Brain Tumor MRI, ResNet50, held-out test set of 1,080 images)
| | Accuracy | Macro-F1 | Training time |
|---|---|---|---|
| A1: frozen ResNet50 + linear SVM | 92.22% | 92.17% | 493.5 s with C grid / 19.1 s with C fixed |
| A1: frozen ResNet50 + logistic regression | 92.13% | 92.14% | 35.1 s |
| A2: end-to-end fine-tuned ResNet50 | **98.52%** | **98.51%** | 292.3 s |

Bonus: MobileNetV2 on the same data (A1 91.57% / A2 96.94%), ResNet50 on Chest X-Ray Pneumonia (A1 93.97% / A2 96.47%). Report: `CAI3103_Report.pdf`; poster: `CAI3103_A3.pdf`.

## Reproducibility
Seed 42 for splitting, NumPy and PyTorch. The original Kaggle folders are pooled, repeated file names are dropped, and the images are re-split 70/15/15 with stratification. Test-set images are never used for any training or model-selection decision. Each run saves `split_manifest.csv` with the exact file in each split, because file-system listing order can change the split on another machine. The split is image-level, and the Brain MRI download contains byte-identical copies (see report Section 4.3).
