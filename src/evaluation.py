"""Performance measures shared by both approaches (Accuracy, Precision, Recall, F1, Confusion Matrix)."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def compute_metrics(y_true, y_pred, classes):
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(p_m), recall_macro=float(r_m), f1_macro=float(f_m),
        precision_weighted=float(p_w), recall_weighted=float(r_w), f1_weighted=float(f_w),
        per_class=classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                        target_names=classes, output_dict=True, zero_division=0),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
        n=int(len(y_true)),
    )


def summary_line(name, m):
    return (f"{name:<28} acc={m['accuracy']:.4f}  P={m['precision_macro']:.4f}  "
            f"R={m['recall_macro']:.4f}  F1={m['f1_macro']:.4f}")


def cm_array(m):
    return np.array(m["confusion_matrix"])
