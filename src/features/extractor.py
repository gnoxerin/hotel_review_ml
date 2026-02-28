"""
src/features/extractor.py
=========================
Estrazione delle feature: feature numeriche costruite a mano + TF-IDF.
"""
from __future__ import annotations

import string
from typing import cast

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.config import NLP_LANGUAGE, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE
from src.features.preprocessor import TextPreprocessor

# ---------------------------------------------------------------------------
# Lessico sentimentale minimo per l'italiano (euristica a livello di parola)
# ---------------------------------------------------------------------------
_POS_WORDS: frozenset[str] = frozenset(
    ["buono", "ottimo", "eccellente", "perfetto", "bello", "pulito", "gentile"]
)
_NEG_WORDS: frozenset[str] = frozenset(
    ["cattivo", "pessimo", "sporco", "lento", "scortese", "freddo", "deludente"]
)

# Etichette per le 7 feature numeriche (usate dal modulo di valutazione)
QUANT_FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "char_count",
    "punct_count",
    "upper_count",
    "pos_hits",
    "neg_hits",
    "sentiment_delta",
)


class QuantitativeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Estrae 7 feature numeriche costruite a mano da stringhe di testo grezzo."""

    def fit(self, X, y=None):  # noqa: ARG002
        return self

    def transform(self, X) -> np.ndarray:
        return np.array([self._features(t) for t in X], dtype=float)

    @staticmethod
    def _features(text: str) -> list[float]:
        words       = text.split()
        pos_hits    = sum(1 for w in words if w in _POS_WORDS)
        neg_hits    = sum(1 for w in words if w in _NEG_WORDS)
        return [
            len(words),
            len(text),
            sum(1 for c in text if c in string.punctuation),
            sum(1 for c in text if c.isupper()),
            pos_hits,
            neg_hits,
            pos_hits - neg_hits,
        ]


# ---------------------------------------------------------------------------
# Funzioni factory
# ---------------------------------------------------------------------------

def build_feature_union(
    max_features: int  = TFIDF_MAX_FEATURES,
    ngram_range: tuple = TFIDF_NGRAM_RANGE,
) -> FeatureUnion:
    """
    Combine TF-IDF and quantitative features.
    Returns a FeatureUnion ready to be inserted into a Pipeline.
    """
    tfidf = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=1,
        use_idf=True,
        smooth_idf=True,
    )
    quant = Pipeline(
        [
            ("extract", QuantitativeFeatureExtractor()),
            ("scale",   MinMaxScaler()),   # intervallo [0,1]: sicuro per classificatori NB
        ]
    )
    tfidf_tm = cast(TransformerMixin, tfidf)
    return FeatureUnion([("tfidf", tfidf_tm), ("quant", quant)])


def build_pipeline(
    classifier,
    max_features: int  = TFIDF_MAX_FEATURES,
    ngram_range: tuple = TFIDF_NGRAM_RANGE,
    language: str      = NLP_LANGUAGE,
) -> Pipeline:
    """Pipeline completa: preprocessing → feature → classificatore."""
    return Pipeline(
        [
            (
                "preprocessor",
                TextPreprocessor(
                    use_stemming=True,
                    use_lemmatization=False,
                    remove_stopwords=True,
                    language=language,
                ),
            ),
            (
                "features",
                build_feature_union(
                    max_features=max_features,
                    ngram_range=ngram_range,
                ),
            ),
            ("clf", classifier),
        ]
    )


def get_all_feature_names(pipeline: Pipeline) -> list[str]:
    """Restituisce i nomi delle feature ordinati da una pipeline addestrata."""
    tfidf_names: list[str] = list(
        pipeline.named_steps["features"]
        .transformer_list[0][1]
        .get_feature_names_out()
    )
    return tfidf_names + list(QUANT_FEATURE_NAMES)
