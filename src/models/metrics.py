"""Klinik sınıflandırma ve kalibrasyon metrikleri."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """Temel klinik sınıflandırma metriklerini ve karışıklık matrisini hesaplar."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall for Pneumonia (1)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Recall for Normal (0)
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0

    return {
        "accuracy": round(float(accuracy), 4),
        "balanced_accuracy": round(float(balanced_accuracy), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1), 4),
        "auc": round(float(auc), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_ece(y_true, y_prob, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE, Guo et al., 2017) hesaplar.

    Args:
        y_true: Gerçek sınıf etiketleri (0 veya 1).
        y_prob: Pozitif sınıf olasılıkları [N] veya 2 sınıflı olasılık matrisi [N, 2].
        n_bins: Eşit genişlikli güven aralığı (bin) sayısı.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    probs_arr = np.asarray(y_prob, dtype=np.float64)

    if probs_arr.ndim == 2:
        confidences = np.max(probs_arr, axis=1)
        predictions = np.argmax(probs_arr, axis=1)
    else:
        predictions = (probs_arr >= 0.5).astype(np.int64)
        confidences = np.where(probs_arr >= 0.5, probs_arr, 1.0 - probs_arr)

    accuracies = (predictions == y_true_arr).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n_samples = len(y_true_arr)
    if n_samples == 0:
        return 0.0

    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        if bin_lower == 0.0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += abs(acc_in_bin - conf_in_bin) * prop_in_bin

    return round(float(ece), 4)
