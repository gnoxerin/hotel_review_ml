"""
scripts/generate_dataset.py
============================
Entry point per la generazione del dataset sintetico. 
Crea un DataFrame con recensioni generate per ogni combinazione di categoria e sentiment, quindi lo divide in train/test e salva i file CSV.

Eseguire dalla root del progetto:
    python scripts/generate_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Aggiunge la root al path per permettere gli import da `src` quando eseguito direttamente
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging

import pandas as pd

from src.config import SAMPLES_PER_COMBO, RANDOM_STATE
from src.data.generator import ReviewGenerator
from src.data.lexicon import LEXICON
from src.data.splitter import DatasetSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_raw_dataframe(
    generator: ReviewGenerator,
    samples_per_combo: int,
) -> pd.DataFrame:
    """Itera sulle combinazioni (categoria, sentiment) e raccoglie le righe grezze."""
    rows: list[dict] = []
    for category in LEXICON:
        for sentiment in ("positive", "negative"):
            for _ in range(samples_per_combo):
                rows.append(
                    {
                        "text":      generator.generate(category, sentiment),
                        "category":  category,
                        "sentiment": sentiment,
                    }
                )
    return (
        pd.DataFrame(rows)
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )


def main() -> None:
    logger.info("Generating synthetic reviews …")
    generator = ReviewGenerator(random_state=RANDOM_STATE)
    df        = build_raw_dataframe(generator, SAMPLES_PER_COMBO)
    logger.info("Total rows: %d", len(df))

    splitter = DatasetSplitter()
    result   = splitter.split_and_save(df)
    train, test = result.train, result.test
    logger.info("Train: %d | Test: %d", len(train), len(test))
    logger.info("Files written to data/")


if __name__ == "__main__":
    main()
