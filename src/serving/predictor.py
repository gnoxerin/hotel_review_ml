"""
src/serving/predictor.py
========================
Carica i modelli addestrati ed espone un'interfaccia di inferenza unificata per singole recensioni o batch (DataFrame).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEPT_MODEL_FILE, SENT_MODEL_FILE


class HotelReviewPredictor:
    """Carica i modelli addestrati ed espone un'interfaccia di inferenza unificata."""

    def __init__(
        self,
        dept_model_path: Path = DEPT_MODEL_FILE,
        sent_model_path: Path = SENT_MODEL_FILE,
    ) -> None:
        if not Path(dept_model_path).exists() or not Path(sent_model_path).exists():
            raise FileNotFoundError(
                "Trained models not found. Run: python scripts/train_pipeline.py"
            )
        with open(dept_model_path, "rb") as fh:
            self._dept = pickle.load(fh)
        with open(sent_model_path, "rb") as fh:
            self._sent = pickle.load(fh)

    # ------------------------------------------------------------------
    # Singola recensione
    # ------------------------------------------------------------------

    def predict_one(self, text: str) -> dict:
        """Restituisce dipartimento e sentiment con probabilità per classe."""
        texts = [text]
        dept_label = self._dept.predict(texts)[0]
        sent_label = self._sent.predict(texts)[0]

        dept_proba = dict(zip(self._dept.classes_, self._dept.predict_proba(texts)[0]))
        sent_proba = dict(zip(self._sent.classes_, self._sent.predict_proba(texts)[0]))

        return {
            "department": dept_label,
            "dept_proba": dept_proba,
            "sentiment":  sent_label,
            "sent_proba": sent_proba,
        }

    # ------------------------------------------------------------------
    # Elaborazione batch (DataFrame)
    # ------------------------------------------------------------------

    def predict_batch(self, texts: list[str] | pd.Series) -> pd.DataFrame:
        """Restituisce un DataFrame con previsioni e punteggi di confidenza."""
        texts = list(texts)

        dept_preds  = self._dept.predict(texts)
        sent_preds  = self._sent.predict(texts)

        dept_conf = (
            np.max(self._dept.predict_proba(texts), axis=1)
            if hasattr(self._dept, "predict_proba")
            else np.full(len(texts), np.nan)
        )
        sent_conf = (
            np.max(self._sent.predict_proba(texts), axis=1)
            if hasattr(self._sent, "predict_proba")
            else np.full(len(texts), np.nan)
        )

        return pd.DataFrame(
            {
                "pred_department": dept_preds,
                "dept_confidence": np.round(dept_conf, 3),
                "pred_sentiment":  sent_preds,
                "sent_confidence": np.round(sent_conf, 3),
            }
        )

    # ------------------------------------------------------------------
    # Proprietà (metadati per la dashboard)
    # ------------------------------------------------------------------

    @property
    def department_classes(self) -> list[str]:
        return list(self._dept.classes_)

    @property
    def sentiment_classes(self) -> list[str]:
        return list(self._sent.classes_)
