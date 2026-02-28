"""
scripts/train_pipeline.py
=========================
Addestra i modelli di classificazione per dipartimento e sentiment, valuta le prestazioni, genera grafici di analisi e salva i risultati.
Utilizza i dataset generati da `scripts/generate_dataset.py` e i modelli vengono salvati in `outputs/` per l'uso in `src/serving/predictor.py` 
e nella dashboard.

Eseguire dalla root del progetto:
    python scripts/train_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import (
    DEPT_MODEL_FILE,
    OUTPUTS_DIR,
    SENT_MODEL_FILE,
    TEST_FILE,
    TRAIN_FILE,
)
from src.data.splitter import DatasetSplitter
from src.evaluation.metrics import (
    analyze_oov,
    plot_combined_confusion,
    plot_combined_f1_bar,
    plot_confusion,
    plot_f1_bar,
    plot_feature_importance,
    plot_roc_auc,
    show_errors,
)
from src.models.registry import CLASSIFIERS
from src.models.trainer import ModelTrainer
_SENTIMENT_CLASSIFIERS = {"LogisticRegression": CLASSIFIERS["LogisticRegression"]}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")   # sopprime i FutureWarning di sklearn a livello globale


# ---------------------------------------------------------------------------
# Runner per singolo task (department o sentiment)
# ---------------------------------------------------------------------------

def run_task(
    task: str,
    X_train: list[str],
    y_train: pd.Series,
    X_test: list[str],
    y_test: pd.Series,
    labels: list[str],
    trainer: ModelTrainer,
    classifiers: dict | None = None,
) -> tuple:
    """Addestra, valuta, genera grafici e restituisce (model, name, accuracy, f1_macro)."""
    sep = "=" * 60
    logger.info("%s", sep)
    logger.info(" TASK: %s  (%d train / %d test samples)", task.upper(), len(X_train), len(X_test))
    if classifiers is not None:
        logger.info(" Classifiers: %s", ", ".join(classifiers))
    logger.info("%s", sep)

    t0 = time.perf_counter()
    model, name, _ = trainer.run_grid_search(X_train, y_train, classifiers=classifiers)
    logger.info("  Grid search done in %.1fs — winner: %s", time.perf_counter() - t0, name)

    logger.info("  Evaluating on test set …")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
    logger.info("  Accuracy=%.4f | F1-macro=%.4f", acc, f1)
    logger.info("\n%s", classification_report(y_test, y_pred, zero_division=0))

    logger.info("  Saving plots …")
    plot_confusion(
        y_test, y_pred, labels,
        title=f"Confusion Matrix - {task} ({name})",
        path=OUTPUTS_DIR / f"cm_{task}.png",
    )
    plot_f1_bar(
        y_test, y_pred, labels,
        title=f"F1 per class - {task} ({name})",
        path=OUTPUTS_DIR / f"f1_{task}.png",
    )
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
        plot_roc_auc(
            y_test, y_proba, labels,
            title=f"ROC - {task} ({name})",
            path=OUTPUTS_DIR / f"roc_{task}.png",
        )
    plot_feature_importance(
        model,
        top_n=20,
        title=f"Feature Importance - {task} ({name})",
        path=OUTPUTS_DIR / f"featimp_{task}.png",
    )
    show_errors(X_test, y_test, y_pred)

    logger.info("  Task '%s' completed in %.1fs", task, time.perf_counter() - t0)
    return model, name, acc, f1, y_pred, y_test, labels


# ---------------------------------------------------------------------------
# Avvio principale
# ---------------------------------------------------------------------------

def main() -> None:
    pipeline_start = time.perf_counter()
    logger.info("━" * 60)
    logger.info(" Hotel Review ML Pipeline — starting")
    logger.info("━" * 60)

    logger.info("Step 1/5  Loading train/test splits …")
    train_df = DatasetSplitter.load(TRAIN_FILE)
    test_df  = DatasetSplitter.load(TEST_FILE)
    logger.info("          Train=%d rows | Test=%d rows", len(train_df), len(test_df))

    X_train = train_df["text"].tolist()
    X_test  = test_df["text"].tolist()
    all_df  = pd.concat([train_df, test_df], ignore_index=True)

    logger.info("Step 2/5  OOV analysis …")
    analyze_oov(X_train, X_test)

    trainer     = ModelTrainer()
    dept_labels = sorted(all_df["department"].dropna().unique())
    sent_labels = sorted(all_df["sentiment"].dropna().unique())
    logger.info("          Department labels: %s", dept_labels)
    logger.info("          Sentiment labels:  %s", sent_labels)

    logger.info("Step 3/5  Training — department classifier …")
    dept_model, dept_name, acc_d, f1_d, dept_pred, dept_true, dept_labels = run_task(
        "department",
        X_train, train_df["department"],
        X_test,  test_df["department"],
        dept_labels, trainer,
    )

    logger.info("Step 4/5  Training — sentiment classifier (Logistic Regression only) …")
    sent_model, sent_name, acc_s, f1_s, sent_pred, sent_true, sent_labels = run_task(
        "sentiment",
        X_train, train_df["sentiment"],
        X_test,  test_df["sentiment"],
        sent_labels, trainer,
        classifiers=_SENTIMENT_CLASSIFIERS,
    )

    logger.info("Step 5/5  Persisting models & batch predictions …")
    trainer.save(dept_model, DEPT_MODEL_FILE)
    trainer.save(sent_model, SENT_MODEL_FILE)

    # Grafici combinati
    plot_combined_confusion(
        dept_true, dept_pred, dept_labels, f"Reparto ({dept_name})",
        sent_true, sent_pred, sent_labels, f"Sentiment ({sent_name})",
        path=OUTPUTS_DIR / "cm_combined.png",
    )
    plot_combined_f1_bar(
        dept_true, dept_pred, dept_labels, f"F1 per classe – Reparto ({dept_name})",
        sent_true, sent_pred, sent_labels, f"F1 per classe – Sentiment ({sent_name})",
        path=OUTPUTS_DIR / "f1_combined.png",
    )

    # Salva il riepilogo dei risultati
    summary = pd.DataFrame(
        [
            {"task": "department", "model": dept_name, "accuracy": acc_d, "f1_macro": f1_d},
            {"task": "sentiment",  "model": sent_name, "accuracy": acc_s, "f1_macro": f1_s},
        ]
    )
    summary.to_csv(OUTPUTS_DIR / "results_summary.csv", index=False)
    logger.info("          Results summary → %s", OUTPUTS_DIR / "results_summary.csv")

    # Previsioni batch sull'intero dataset
    preds_df = all_df[["department", "sentiment", "text"]].copy()
    results  = pd.DataFrame(
        {
            "pred_department": dept_model.predict(all_df["text"].tolist()),
            "pred_sentiment":  sent_model.predict(all_df["text"].tolist()),
        }
    )
    if hasattr(dept_model, "predict_proba"):
        results["dept_confidence"] = np.max(
            dept_model.predict_proba(all_df["text"].tolist()), axis=1
        )
    if hasattr(sent_model, "predict_proba"):
        results["sent_confidence"] = np.max(
            sent_model.predict_proba(all_df["text"].tolist()), axis=1
        )

    preds_df = pd.concat([preds_df, results], axis=1)
    preds_df.to_csv(OUTPUTS_DIR / "predictions_batch.csv", index=False)
    logger.info("          Batch predictions → %s", OUTPUTS_DIR / "predictions_batch.csv")

    total = time.perf_counter() - pipeline_start
    logger.info("━" * 60)
    logger.info(" Pipeline complete in %.1fs", total)
    logger.info(" dept  → %-22s  acc=%.4f  f1=%.4f", dept_name, acc_d, f1_d)
    logger.info(" sent  → %-22s  acc=%.4f  f1=%.4f", sent_name, acc_s, f1_s)
    logger.info("━" * 60)


if __name__ == "__main__":
    main()
