"""
src/features/preprocessor.py
=============================
Preprocessing del testo: pulizia, tokenizzazione, rimozione stopword, stemming/lemmatizzazione.
"""
from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import NLP_LANGUAGE

# Assicura che le risorse NLTK siano disponibili (operazione idempotente)
for _resource in ("punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    nltk.download(_resource, quiet=True)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Trasformatore sklearn: lowercasing → rimozione punteggiatura → tokenizzazione → stopword → stemming/lemmatizzazione."""

    def __init__(
        self,
        use_stemming: bool      = True,
        use_lemmatization: bool = False,
        remove_stopwords: bool  = True,
        language: str           = NLP_LANGUAGE,
    ) -> None:
        self.use_stemming      = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords  = remove_stopwords
        self.language          = language

        self._stop_words: set[str]                = set()
        self._stemmer:    SnowballStemmer | None   = None
        self._lemmatizer: WordNetLemmatizer | None = None

    # sklearn API -------------------------------------------------------

    def fit(self, X, y=None): 
        self._stop_words = (
            set(stopwords.words(self.language)) if self.remove_stopwords else set()
        )
        self._stemmer    = SnowballStemmer(self.language) if self.use_stemming else None
        self._lemmatizer = WordNetLemmatizer() if self.use_lemmatization else None
        return self

    def transform(self, X):
        return [self._clean(text) for text in X]

    # Metodi privati --------------------------------------------------

    def _clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)   # rimuove la punteggiatura
        text = re.sub(r"\d+", " ", text)        # rimuove le cifre
        text = re.sub(r"\s+", " ", text).strip()

        tokens = word_tokenize(text, language=self.language)

        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self._stop_words]

        if self.use_stemming and self._stemmer:
            tokens = [self._stemmer.stem(t) for t in tokens]
        elif self.use_lemmatization and self._lemmatizer:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)
