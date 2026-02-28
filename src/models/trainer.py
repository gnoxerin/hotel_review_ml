"""
src/models/trainer.py
=====================
Addestramento dei modelli tramite GridSearchCV. La classe ModelTrainer esegue la ricerca su tutti i classificatori registrati e restituisce la pipeline migliore.
"""
from __future__ import annotations

import logging
import pickle
import time
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, RANDOM_STATE
from src.features.extractor import build_pipeline
from src.models.registry import CLASSIFIERS

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Esegue grid-search stratificata su tutti i classificatori registrati e restituisce la pipeline migliore."""

    _VECTORISER_GRID: dict[str, list] = {
        "features__tfidf__max_features": [6_000, 8_000],
        "features__tfidf__ngram_range":  [(1, 1), (1, 2)],
    }

    def __init__(
        self,
        cv_folds: int     = CV_FOLDS,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.cv_folds     = cv_folds
        self.random_state = random_state

    # ------------------------------------------------------------------
    # API pubblica
    # ------------------------------------------------------------------

    def run_grid_search(
        self,
        X_train: list[str] | pd.Series,
        y_train: list[str] | pd.Series,
        classifiers: dict | None = None,
    ) -> tuple[Pipeline, str, list[dict[str, Any]]]:
        """Addestra tutti i classificatori via GridSearchCV e restituisce la pipeline con F1-macro migliore."""
        catalogue                       = classifiers if classifiers is not None else CLASSIFIERS
        best_estimator: Pipeline | None = None
        best_score: float               = -1.0
        best_name: str                  = ""
        results: list[dict[str, Any]]   = []

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )

        total = len(catalogue)
        task_start = time.perf_counter()

        for step, (name, config) in enumerate(catalogue.items(), start=1):
            logger.info("  [%d/%d] ▶ GridSearch: %-22s (CV folds=%d) …",
                        step, total, name, self.cv_folds)
            t0   = time.perf_counter()
            pipe = build_pipeline(config["model"])
            param_grid = {**dict(config["params"]), **self._VECTORISER_GRID}  # type: ignore[arg-type]

            gs = GridSearchCV(
                pipe,
                param_grid,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
                verbose=0,
                error_score=0.0,   # score 0 in caso di errore invece di eccezione
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # sopprime i FutureWarning di sklearn
                gs.fit(list(X_train), list(y_train))

            elapsed = time.perf_counter() - t0
            logger.info("       ✔ CV F1-macro = %.4f  (%.1fs)", gs.best_score_, elapsed)

            results.append(
                {
                    "model":          name,
                    "best_score_cv":  gs.best_score_,
                    "best_params":    gs.best_params_,
                    "best_estimator": gs.best_estimator_,
                }
            )

            if gs.best_score_ > best_score:
                best_score, best_estimator, best_name = (
                    gs.best_score_,
                    gs.best_estimator_,
                    name,
                )

        total_elapsed = time.perf_counter() - task_start
        logger.info(
            "  ★ Best: %-22s F1-macro=%.4f  (total %.1fs)",
            best_name, best_score, total_elapsed,
        )
        return best_estimator, best_name, results  # type: ignore[return-value]

    @staticmethod
    def save(model: Pipeline, path: Path | str) -> None:
        """Salva su disco una pipeline addestrata tramite pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(model, fh)
        logger.info("  💾 Model saved → %s", path)

    @staticmethod
    def load(path: Path | str) -> Pipeline:
        """Carica una pipeline salvata in precedenza dal disco."""
        with open(path, "rb") as fh:
            return pickle.load(fh)
