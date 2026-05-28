"""Métriques métier pour le scoring crédit Home Credit (étape 3.1).

La fonction de coût `business_cost` formalise l'hypothèse posée par Michaël :
**un faux négatif (accepter un client qui fera défaut) coûte 10× plus cher
qu'un faux positif (refuser un bon client)**. Le ratio 10:1 est un proxy
qui sera raffiné en étape 4 à partir des données financières réelles
(taux d'intérêt, perte en cas de défaut).

Cette métrique sert à la fois :

- de **score de comparaison** entre runs MLflow (`val_business_cost`)
- de **fonction objectif** pour l'optimisation du seuil de classification
  en étape 4 (`docs/etape4_optimisation_seuil_metier.md`)

Le scorer sklearn `business_cost_scorer` est utilisable directement dans
`cross_val_score`, `GridSearchCV`, etc. — il est marqué
`greater_is_better=False` (plus c'est bas, mieux c'est), donc sklearn le
**négativise** en interne : `cross_val_score` retournera `-business_cost`,
qu'on remettra à l'endroit avec `-scores` à l'affichage.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, make_scorer


DEFAULT_C_FN: float = 10.0
DEFAULT_C_FP: float = 1.0


def business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> float:
    """Coût métier normalisé : `(c_fn * FN + c_fp * FP) / n`.

    Paramètres
    ----------
    y_true : array-like binaire (0 = remboursé, 1 = défaut)
    y_pred : array-like binaire (sortie de `predict`, déjà seuillée à 0.5)
    c_fn   : coût d'un faux négatif (défaut prédit comme remboursé)
    c_fp   : coût d'un faux positif (bon client refusé)

    Retour
    ------
    float : coût moyen par client. Plus c'est bas, mieux c'est.
    Valeur 0 si `y_true == y_pred` parfaitement.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((c_fn * fn + c_fp * fp) / len(y_true))


"""
  make_scorer enveloppe ta fonction pour la rendre compatible avec cross_val_score, GridSearchCV, etc. 
  Le flag greater_is_better=False dit à sklearn : "cette métrique est un coût, plus c'est bas mieux c'est".

  Conséquence importante : sklearn négativise automatiquement la métrique en interne, 
  parce que toute la machinerie d'optimisation sklearn (et donc GridSearchCV.best_score_) suppose qu'on maximise.
"""
business_cost_scorer = make_scorer(
    business_cost,
    greater_is_better=False,
)
