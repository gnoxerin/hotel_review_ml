"""
src/models/registry.py
======================
Catalogo dei classificatori disponibili per l'addestramento. Ogni entry contiene un modello sklearn e la relativa griglia di iperparametri per GridSearchCV.
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC

# {"model": stimatore, "params": griglia parametri per GridSearchCV}
ClassifierConfig = dict[str, object]
CLASSIFIERS: dict[str, ClassifierConfig] = {
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=2_000, random_state=42),
        "params": {
            "clf__C":      [0.1, 1.0, 10.0],
            "clf__solver": ["lbfgs"],
        },
    },
    "SGDClassifier": {
        "model": SGDClassifier(max_iter=2_000, random_state=42, loss="log_loss"),
        "params": {
            "clf__alpha":   [0.0001, 0.001, 0.01],
            "clf__penalty": ["l2"],   # elasticnet richiede la griglia l1_ratio → si mantiene semplice
        },
    },
    "LinearSVC": {
        "model": CalibratedClassifierCV(LinearSVC(max_iter=3_000, random_state=42)),
        "params": {
            "clf__estimator__C": [0.1, 1.0, 10.0],   # sklearn >= 1.2 usa `estimator`
        },
    },
    "SVC_rbf": {
        "model": SVC(kernel="rbf", probability=True, random_state=42),
        "params": {
            "clf__C":     [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", "auto"],
        },
    },
    "MultinomialNB": {
        "model": MultinomialNB(),
        "params": {"clf__alpha": [0.1, 0.5, 1.0]},
    },
    "ComplementNB": {
        "model": ComplementNB(),
        "params": {"clf__alpha": [0.1, 0.5, 1.0]},
    },
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "clf__n_estimators":  [100, 200],
            "clf__max_depth":     [None, 10, 20],
            "clf__min_samples_split": [2, 5],
        },
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(random_state=42),
        "params": {
            "clf__n_estimators":  [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth":     [3, 5],
        },
    },
    "MLPClassifier": {
        "model": MLPClassifier(random_state=42, max_iter=500),
        "params": {
            "clf__hidden_layer_sizes": [(50,), (100,), (50, 25)],
            "clf__alpha":              [0.0001, 0.001],
            "clf__activation":         ["relu", "tanh"],
        },
    },
}
