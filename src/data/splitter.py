"""
src/data/splitter.py
====================
Normalizzazione del dataset e split train/test stratificato con persistenza CSV.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORY_TO_DEPT,
    RANDOM_STATE,
    REVIEWS_FILE,
    SENTIMENT_MAP,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
)

logger = logging.getLogger(__name__)

# Cardinalità minima per strato per garantire almeno 1 campione in ogni split
MIN_STRATUM_SIZE: int = 2

# Colonne obbligatorie nel DataFrame raw in ingresso
_REQUIRED_COLUMNS: frozenset[str] = frozenset({"text", "category", "sentiment"})


class SplitResult(NamedTuple):
    """Contenitore tipizzato per i tre DataFrame prodotti da split_and_save."""
    full:  pd.DataFrame
    train: pd.DataFrame
    test:  pd.DataFrame


class DatasetSplitter:
    """
    Normalizza un DataFrame di recensioni raw e produce CSV di train/test
    stratificati.

    Il DataFrame raw deve avere le colonne:
        - ``text``      : stringa di recensione
        - ``category``  : chiave lexicon grezza  (es. "housekeeping")
        - ``sentiment`` : sentiment grezzo        (es. "positive")

    Dopo la normalizzazione:
        - ``department`` : label canonica  (es. "Housekeeping")
        - ``sentiment``  : label canonica  (es. "pos")
        - ``stratum``    : chiave composta per stratificazione
    """

    def __init__(
        self,
        deduplicate: bool = True,
        min_stratum_size: int = MIN_STRATUM_SIZE,
    ) -> None:
        self.deduplicate       = deduplicate
        self.min_stratum_size  = min_stratum_size

    # ------------------------------------------------------------------
    # API pubblica
    # ------------------------------------------------------------------

    @staticmethod
    def load(path: Path) -> pd.DataFrame:
        """Carica un CSV prodotto da split_and_save."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File non trovato: {path}")

        df = pd.read_csv(path)
        logger.info("Caricati %d record da %s", len(df), path)
        return df

    def split_and_save(
        self,
        df: pd.DataFrame,
    ) -> SplitResult:
        """Valida, normalizza e persiste il dataset; produce CSV di train/test con split stratificato."""
        self._validate(df)

        df = self._normalize(df)

        if self.deduplicate:
            df = self._drop_duplicates(df)

        # Chiave di strato per la stratificazione
        df = df.copy()
        df["stratum"] = df["department"] + "__" + df["sentiment"]

        # Esclude strati con cardinalità insufficiente
        df, excluded = self._filter_small_strata(df)

        if df.empty:
            raise ValueError(
                "Il DataFrame è vuoto dopo la pulizia degli strati piccoli. "
                "Aumenta il numero di campioni generati."
            )

        # Salvataggio del dataset completo
        _ensure_parent(REVIEWS_FILE)
        df.to_csv(REVIEWS_FILE, index=False)
        logger.info("Dataset completo salvato → %s (%d righe)", REVIEWS_FILE, len(df))

        # Split stratificato
        train, test = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df["stratum"],
        )

        train = train.reset_index(drop=True)
        test  = test.reset_index(drop=True)

        _ensure_parent(TRAIN_FILE)
        _ensure_parent(TEST_FILE)
        train.to_csv(TRAIN_FILE, index=False)
        test.to_csv(TEST_FILE,  index=False)

        logger.info("Train set salvato → %s (%d righe)", TRAIN_FILE, len(train))
        logger.info("Test  set salvato → %s (%d righe)", TEST_FILE,  len(test))

        # Diagnostica distribuzione
        self._log_distribution("full",  df)
        self._log_distribution("train", train)
        self._log_distribution("test",  test)

        if excluded:
            logger.warning(
                "Strati esclusi per cardinalità < %d: %s",
                self.min_stratum_size,
                ", ".join(excluded),
            )

        return SplitResult(full=df, train=train, test=test)

    def validate(self, df: pd.DataFrame) -> None:
        """
        Espone _validate() pubblicamente per uso nei test unitari.

        Raises
        ------
        ValueError
            Se la validazione fallisce.
        """
        self._validate(df)

    # ------------------------------------------------------------------
    # Helpers privati
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        """
        Controlla la struttura e i contenuti minimi del DataFrame in ingresso.

        Raises
        ------
        ValueError
            Se mancano colonne, il DataFrame è vuoto o tutte le celle di
            ``text`` sono NaN/vuote.
        """
        if df is None or not isinstance(df, pd.DataFrame):
            raise ValueError("L'input deve essere un pd.DataFrame.")

        missing_cols = _REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Colonne obbligatorie mancanti: {sorted(missing_cols)}"
            )

        if df.empty:
            raise ValueError("Il DataFrame in ingresso è vuoto.")

        empty_text = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
        if empty_text.all():
            raise ValueError(
                "Tutte le righe hanno il campo 'text' vuoto o NaN."
            )
        if empty_text.any():
            n = empty_text.sum()
            logger.warning(
                "%d righe con 'text' vuoto o NaN verranno rimosse.", n
            )

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        """
        Mappa le chiavi grezze del lexicon verso label canoniche.

        Gestisce maiuscole/minuscole e spazi accidentali nei valori raw.
        Rimuove righe con testo vuoto o NaN.
        Logga il conteggio di valori non mappati.
        """
        df = df.copy()

        # Normalizza i valori raw prima del mapping
        df["category"]  = df["category"].astype(str).str.strip().str.lower()
        df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

        # Rimuove righe con testo vuoto
        mask_empty = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
        if mask_empty.any():
            df = df[~mask_empty].copy()

        df["department"] = df["category"].map(CATEGORY_TO_DEPT)
        df["sentiment"]  = df["sentiment"].map(SENTIMENT_MAP)

        missing_dept = df["department"].isna().sum()
        missing_sent = df["sentiment"].isna().sum()

        if missing_dept:
            bad_cats = df.loc[df["department"].isna(), "category"].unique().tolist()
            logger.warning(
                "%d valori 'category' non mappati (verranno scartati): %s",
                missing_dept,
                bad_cats,
            )
        if missing_sent:
            bad_sents = df.loc[df["sentiment"].isna(), "sentiment"].unique().tolist()
            logger.warning(
                "%d valori 'sentiment' non mappati (verranno scartati): %s",
                missing_sent,
                bad_sents,
            )

        # Scarta righe con mapping mancante
        df = df.dropna(subset=["department", "sentiment"]).copy()

        return df[["text", "department", "sentiment"]]

    def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rimuove righe duplicate su (text, department, sentiment) con log."""
        before = len(df)
        df = df.drop_duplicates(subset=["text", "department", "sentiment"])
        removed = before - len(df)
        if removed:
            logger.info(
                "Deduplicazione: rimossi %d duplicati (%d righe rimaste).",
                removed,
                len(df),
            )
        return df.reset_index(drop=True)

    def _filter_small_strata(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str]]:
        """Rimuove gli strati con meno di ``self.min_stratum_size`` campioni e restituisce (df_filtrato, strati_esclusi)."""
        counts   = df["stratum"].value_counts()
        small    = counts[counts < self.min_stratum_size].index.tolist()
        if small:
            df = df[~df["stratum"].isin(small)].copy()
        return df.reset_index(drop=True), small

    @staticmethod
    def _log_distribution(split_name: str, df: pd.DataFrame) -> None:
        """
        Logga la distribuzione di department × sentiment per il split indicato.
        Utile per rilevare subito sbilanciamenti nel dataset.
        """
        if df.empty:
            logger.info("[%s] DataFrame vuoto.", split_name)
            return

        dist = (
            df.groupby(["department", "sentiment"])
            .size()
            .reset_index(name="count")
            .sort_values(["department", "sentiment"])
        )

        lines = [f"  {r['department']:30s} | {r['sentiment']:5s} | {r['count']:5d}"
                 for _, r in dist.iterrows()]

        logger.info(
            "Distribuzione [%s] (%d righe totali):\n%s",
            split_name,
            len(df),
            "\n".join(lines),
        )


# ---------------------------------------------------------------------------
# Utility a livello di modulo
# ---------------------------------------------------------------------------

def _ensure_parent(path: Path) -> None:
    """Crea la directory padre del file se non esiste."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)