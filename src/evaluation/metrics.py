"""
src/evaluation/metrics.py
=========================
Metriche di valutazione e funzioni di visualizzazione per l'analisi dei risultati.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # backend non interattivo per ambienti server
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from src.features.extractor import get_all_feature_names

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Analisi OOV
# ---------------------------------------------------------------------------

def analyze_oov(train_texts: list[str], test_texts: list[str]) -> set[str]:
    """Registra e restituisce i token presenti in ``test_texts`` ma assenti da ``train_texts``."""
    train_vocab = set(" ".join(train_texts).split())
    test_vocab  = set(" ".join(test_texts).split())
    oov         = test_vocab - train_vocab
    ratio       = len(oov) / len(test_vocab) if test_vocab else 0.0
    logger.info(
        "OOV tokens: %d / %d (%.1f%%)", len(oov), len(test_vocab), ratio * 100
    )
    if oov:
        logger.debug("OOV examples: %s", list(oov)[:10])
    return oov


# ---------------------------------------------------------------------------
# Matrice di confusione
# ---------------------------------------------------------------------------

def plot_confusion(
    y_true,
    y_pred,
    labels: Sequence[str],
    title: str,
    path: Path | str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Confusion matrix → %s", path)


# ---------------------------------------------------------------------------
# Grafico a barre F1
# ---------------------------------------------------------------------------

def plot_f1_bar(
    y_true,
    y_pred,
    labels: Sequence[str],
    title: str,
    path: Path | str,
) -> None:
    report: dict[str, Any] = classification_report(  # type: ignore[assignment]
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    f1s     = [report[lbl]["f1-score"] for lbl in labels]
    f1_mean = float(np.mean(f1s))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, f1s, color=sns.color_palette("husl", len(labels)))
    ax.axhline(f1_mean, color="black", linestyle="--", linewidth=1.2,
               label=f"F1 medio = {f1_mean:.2f}")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    for bar, val in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("F1 bar chart → %s", path)


# ---------------------------------------------------------------------------
# ROC-AUC (uno-contro-tutti)
# ---------------------------------------------------------------------------

def plot_roc_auc(
    y_true,
    y_pred_proba: np.ndarray,
    labels: Sequence[str],
    title: str,
    path: Path | str,
) -> None:
    """
    Plot ROC curves.

    Handles both binary (2 classes) and multiclass (OvR) cases.
    ``label_binarize`` returns shape (n, 1) for exactly 2 classes, so the
    binary case is treated separately using the positive-class column directly.
    """
    n_classes = len(labels)
    plt.figure(figsize=(8, 6))

    if n_classes == 2:
        # Binario: probabilità della seconda classe (positiva)
        pos_proba = y_pred_proba[:, 1]
        y_bin     = (np.asarray(y_true) == labels[1]).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, pos_proba)
        auc = roc_auc_score(y_bin, pos_proba)
        plt.plot(fpr, tpr, lw=2, label=f"{labels[1]} (AUC={auc:.2f})")
    else:
        # Multiclasse OvR
        y_bin_arr = np.asarray(label_binarize(y_true, classes=labels))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin_arr[:, i], y_pred_proba[:, i])
            auc = roc_auc_score(y_bin_arr[:, i], y_pred_proba[:, i])
            plt.plot(fpr, tpr, lw=2, label=f"{labels[i]} (AUC={auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("ROC curves → %s", path)


# ---------------------------------------------------------------------------
# Importanza delle feature
# ---------------------------------------------------------------------------

def plot_feature_importance(
    pipeline: Pipeline,
    top_n: int      = 20,
    title: str      = "",
    path: Path | str = "featimp.png",
) -> None:
    """Traccia le top-N feature per coefficiente assoluto o importanza dell'albero."""
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        coef = coef[0] if coef.ndim > 1 else coef
        importances = coef
        xlabel = "Coefficient"
        color  = "steelblue"

    elif hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        xlabel = "Importance"
        color  = "forestgreen"

    else:
        logger.warning("Classifier has no coef_ or feature_importances_; skipping plot.")
        return

    feature_names = get_all_feature_names(pipeline)
    indices = np.argsort(np.abs(importances))[::-1][:top_n]

    plt.figure(figsize=(10, 6))
    plt.barh(
        range(top_n),
        importances[indices],
        color=color,
    )
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel(xlabel)
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info("Feature importance → %s", path)


# ---------------------------------------------------------------------------
# Ispezione degli errori
# ---------------------------------------------------------------------------

def show_errors(
    texts: list[str],
    y_true,
    y_pred,
    n: int = 10,
) -> None:
    """Stampa i primi ``n`` esempi classificati erroneamente."""
    errors = [
        (i, txt, true, pred)
        for i, (txt, true, pred) in enumerate(zip(texts, y_true, y_pred))
        if true != pred
    ]
    logger.info("Misclassified: %d total. Showing first %d:", len(errors), n)
    for idx, txt, true, pred in errors[:n]:
        logger.info(
            "  [%3d] True=%-15s Pred=%-15s | '%s…'",
            idx, true, pred, txt[:80],
        )


# ---------------------------------------------------------------------------
# Grafici combinati (entrambi i task in un unico PNG)
# ---------------------------------------------------------------------------

def plot_combined_confusion(
    y_true_a, y_pred_a, labels_a: Sequence[str], title_a: str,
    y_true_b, y_pred_b, labels_b: Sequence[str], title_b: str,
    path: Path | str,
) -> None:
    """Affianca le due matrici di confusione (reparto + sentiment) in un unico PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, y_true, y_pred, labels, title in [
        (axes[0], y_true_a, y_pred_a, labels_a, title_a),
        (axes[1], y_true_b, y_pred_b, labels_b, title_b),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predetto")
        ax.set_ylabel("Reale")
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix combinata → %s", path)


def plot_combined_f1_bar(
    y_true_a, y_pred_a, labels_a: Sequence[str], title_a: str,
    y_true_b, y_pred_b, labels_b: Sequence[str], title_b: str,
    path: Path | str,
) -> None:
    """Affianca i due grafici F1 per classe (reparto + sentiment) in un unico PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = sns.color_palette("husl", 6)

    for ax, y_true, y_pred, labels, title in [
        (axes[0], y_true_a, y_pred_a, labels_a, title_a),
        (axes[1], y_true_b, y_pred_b, labels_b, title_b),
    ]:
        report: dict[str, Any] = classification_report(  # type: ignore[assignment]
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        )
        f1s     = [report[lbl]["f1-score"] for lbl in labels]
        f1_mean = float(np.mean(f1s))
        bars = ax.bar(labels, f1s, color=palette[:len(labels)])
        ax.axhline(f1_mean, color="black", linestyle="--", linewidth=1.2,
                   label=f"F1 medio = {f1_mean:.2f}")
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("F1-score")
        ax.set_title(title)
        for bar, val in zip(bars, f1s):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.2f}",
                ha="center",
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("F1 combinato → %s", path)
