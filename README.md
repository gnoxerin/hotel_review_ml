# Hotel Review ML

Classificazione automatica di recensioni alberghiere in italiano per **reparto** (Housekeeping / Reception / F&B) e **sentiment** (positivo / negativo) con Python e scikit-learn.

---

## Struttura del progetto

```
hotel_review_ml/
│
├── src/                            # Pacchetto interno
│   ├── __init__.py
│   ├── config.py                   # Unica sorgente di verità: path, iperparametri, mapping
│   ├── data/
│   │   ├── __init__.py
│   │   ├── lexicon.py              # Vocabolario sintetico colloquiale (solo dati)
│   │   ├── generator.py            # ReviewGenerator – genera stringhe di recensione
│   │   └── splitter.py             # DatasetSplitter – normalizzazione e split stratificato
│   ├── features/
│   │   ├── preprocessor.py         # TextPreprocessor – pulizia e normalizzazione testo
│   │   └── extractor.py            # QuantitativeFeatureExtractor + build_feature_union() + build_pipeline() – factory feature
│   ├── models/
│   │   ├── registry.py             # CLASSIFIERS – catalogo modelli e griglie iperparametri
│   │   └── trainer.py              # ModelTrainer – grid search e persistenza su disco
│   ├── evaluation/
│   │   └── metrics.py              # Grafici: confusion matrix, F1, ROC, feature importance
│   └── serving/
│       └── predictor.py            # HotelReviewPredictor – Inference Service per la dashboard
│
├── scripts/                        # Entry point eseguibili
│   ├── generate_dataset.py         # Passo 1 – genera e salva train.csv / test.csv
│   ├── train_pipeline.py           # Passo 2 – addestra, valuta, salva i modelli
│   └── run_dashboard.py            # Passo 3 – avvia la dashboard Gradio
│
├── data/                           # Generato dal passo 1  [escluso da git]
│   ├── reviews.csv
│   ├── train.csv
│   └── test.csv
│
├── models/                         # Generato dal passo 2  [escluso da git]
│   ├── dept_model.pkl
│   └── sent_model.pkl
│
├── outputs/                        # Generato dal passo 2  [escluso da git]
│   ├── cm_department.png
│   ├── cm_sentiment.png
│   ├── cm_combined.png             # ← entrambe le matrici affiancate
│   ├── f1_department.png
│   ├── f1_sentiment.png
│   ├── f1_combined.png             # ← entrambi i grafici F1 affiancati
│   ├── roc_department.png
│   ├── roc_sentiment.png
│   ├── featimp_sentiment.png
│   ├── predictions_batch.csv
│   └── results_summary.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installazione

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

---

## Esecuzione

```bash
# 1. Genera il dataset bilanciato (reviews.csv + train.csv + test.csv)
python scripts/generate_dataset.py

# 2. Grid search su 9 classificatori – salva il modello migliore
#    (il classificatore sentiment è vincolato a Logistic Regression)
python scripts/train_pipeline.py

# 3. Avvia la dashboard Gradio su http://localhost:7860
python scripts/run_dashboard.py
```

---

## Scelte tecniche

| Componente | Scelta | Motivazione |
|---|---|---|
| Estrazione feature | TF-IDF ngram(1,2) 8K feat + 7 feature quantitative | Combina bag-of-ngram con segnali lessicali espliciti via `FeatureUnion` |
| Selezione modello | `GridSearchCV` su 9 classificatori | Aggiungere un modello non richiede modifiche al trainer |
| Sentiment | Solo Logistic Regression | Scelta di policy: interpretabile e veloce |
| Preprocessing | `TextPreprocessor` (stemmer italiano + stopword) nella pipeline sklearn | Evita data leakage; riutilizzato identico nel serving |
| Dataset | Vocabolario colloquiale-naturalistico (stile TripAdvisor/Booking) | Il modello generalizza a input reali, non solo frasi formali |
| Dashboard | Gradio + `HotelReviewPredictor` | La UI non dipende da sklearn – façade isolata |

---

## Risultati ottenuti

Dataset sintetico bilanciato: **498 recensioni totali** (398 train / 100 test), split 80/20 stratificato.
OOV test set: 127 / 1071 token (11.9 %).

### Classificazione reparto – 9 classificatori in grid search

| Modello | CV F1-macro |
|---|---|
| LogisticRegression | 0.8921 |
| SGDClassifier | 0.8965 |
| LinearSVC | 0.9018 |
| SVC (rbf) | 0.8770 |
| MultinomialNB | 0.9067 |
| ComplementNB | 0.9088 |
| RandomForest | 0.8390 |
| GradientBoosting | 0.8468 |
| **MLPClassifier** ★ | **0.9123** |

**Miglior modello: MLPClassifier**

| Classe | Precision | Recall | F1 | Supporto |
|---|---|---|---|---|
| F&B | 1.00 | 0.91 | 0.95 | 32 |
| Housekeeping | 0.97 | 1.00 | 0.99 | 34 |
| Reception | 0.92 | 0.97 | 0.94 | 34 |
| **Totale** | **0.96** | **0.96** | **0.96** | **100** |

**Accuracy: 0.9600 · F1-macro: 0.9597** · Errori: 4 su 100

---

### Analisi sentiment – Logistic Regression

| Classe | Precision | Recall | F1 | Supporto |
|---|---|---|---|---|
| neg | 0.92 | 0.96 | 0.94 | 50 |
| pos | 0.96 | 0.92 | 0.94 | 50 |
| **Totale** | **0.94** | **0.94** | **0.94** | **100** |

**Accuracy: 0.9400 · F1-macro: 0.9400** · CV F1-macro: 0.9143 · Errori: 6 su 100

> I grafici `cm_combined.png` e `f1_combined.png` mostrano i risultati di entrambi i task affiancati in un unico PNG.

---

## Formato CSV per la predizione batch

```csv
title,body
"Camera perfetta","La stanza era immacolata e profumata. Tornerò sicuramente."
"Check-in lento","Abbiamo aspettato 40 minuti. Staff scostante e poco professionale."
```

Colonne opzionali per il confronto: `id`, `department`, `sentiment`.

---

## Dipendenze principali

| Libreria | Uso |
|---|---|
| scikit-learn | Pipeline, GridSearchCV, 9 classificatori |
| pandas / numpy | DataFrame e operazioni numeriche |
| nltk | Stopword italiane, SnowballStemmer |
| matplotlib / seaborn | Confusion matrix, ROC, F1 bar chart |
| gradio | Dashboard web |
| shap | Analisi feature importance (opzionale) |

---

## Possibili miglioramenti

- Sostituire il dataset sintetico con recensioni reali (Booking.com / TripAdvisor)
- Fine-tuning di un modello BERT italiano (`dbmdz/bert-base-italian-cased`)
- Soglia di confidenza minima per contrassegnare predizioni "incerte"
- Supporto multilingua (EN / DE frequenti nelle strutture ricettive italiane)
- Test unitari per `generator.py`, `preprocessor.py`, `predictor.py`
