"""
src/config.py
=============
Definizione centralizzata di costanti e configurazioni per l'intero progetto: percorsi dei file, parametri di preprocessing, impostazioni di addestramento, ecc. Importato da tutti i moduli per garantire coerenza e facilità di manutenzione.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Radice del progetto
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directory per dati, modelli e output (create automaticamente all'importazione)
# ---------------------------------------------------------------------------
DATA_DIR: Path    = ROOT_DIR / "data"
MODELS_DIR: Path  = ROOT_DIR / "models"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"

for _dir in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Percorsi dei file
# ---------------------------------------------------------------------------
REVIEWS_FILE: Path  = DATA_DIR / "reviews.csv"
TRAIN_FILE: Path    = DATA_DIR / "train.csv"
TEST_FILE: Path     = DATA_DIR / "test.csv"

DEPT_MODEL_FILE: Path = MODELS_DIR / "dept_model.pkl"
SENT_MODEL_FILE: Path = MODELS_DIR / "sent_model.pkl"

# ---------------------------------------------------------------------------
# Generazione del dataset
# ---------------------------------------------------------------------------
SAMPLES_PER_COMBO: int = 83  # recensioni per combinazione (categoria × sentiment)
RANDOM_STATE: int       = 42
TEST_SIZE: float        = 0.20

# Mappatura chiave lexicon grezzo → etichetta canonica del dipartimento
CATEGORY_TO_DEPT: dict[str, str] = {
    "housekeeping":     "Housekeeping",
    "food_and_beverage": "F&B",
    "reception":        "Reception",
}

# Mappatura sentiment grezzo → etichetta canonica
SENTIMENT_MAP: dict[str, str] = {
    "positive": "pos",
    "negative": "neg",
}

# ---------------------------------------------------------------------------
# Ingegnerizzazione delle feature
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES: int         = 8_000
TFIDF_NGRAM_RANGE: tuple        = (1, 2)
NLP_LANGUAGE: str               = "italian"

# ---------------------------------------------------------------------------
# Addestramento
# ---------------------------------------------------------------------------
CV_FOLDS: int = 5
