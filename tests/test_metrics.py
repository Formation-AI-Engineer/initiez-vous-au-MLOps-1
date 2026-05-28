"""Tests unitaires de `business_cost` (étape 3.1)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.modeling.metrics import business_cost, business_cost_scorer


def test_perfect_predictions_cost_zero():
    """Cas trivial : aucune erreur → coût nul."""
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_pred = y_true.copy()
    assert business_cost(y_true, y_pred) == 0.0


def test_only_false_negatives():
    """Tous les défauts ratés (FN) : coût = c_fn * n_FN / n."""
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 0, 0, 0])
    # 3 FN, 0 FP, n=6, c_fn=10 → 30/6 = 5.0
    assert business_cost(y_true, y_pred) == pytest.approx(5.0)


def test_only_false_positives():
    """Tous les bons clients refusés (FP) : coût = c_fp * n_FP / n."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1, 1, 1])
    # 0 FN, 3 FP, n=6, c_fp=1 → 3/6 = 0.5
    assert business_cost(y_true, y_pred) == pytest.approx(0.5)


def test_fn_ten_times_more_expensive_than_fp():
    """Hypothèse de Michaël : 1 FN coûte autant que 10 FP."""
    y_true_fn = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    y_pred_fn = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 1 FN
    y_true_fp = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    y_pred_fp = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])  # 10 FP
    assert business_cost(y_true_fn, y_pred_fn) == pytest.approx(
        business_cost(y_true_fp, y_pred_fp)
    )


def test_custom_costs_are_respected():
    """Les coûts c_fn / c_fp passés en argument écrasent les défauts."""
    y_true = np.array([1, 0])
    y_pred = np.array([0, 1])  # 1 FN + 1 FP
    # avec c_fn=3, c_fp=2 → (3 + 2) / 2 = 2.5
    assert business_cost(y_true, y_pred, c_fn=3, c_fp=2) == pytest.approx(2.5)


def test_scorer_returns_negative_value_for_imperfect_predictions():
    """`make_scorer(greater_is_better=False)` négativise la métrique."""
    rng = np.random.RandomState(0)
    X = rng.randn(50, 4)
    y = (rng.randn(50) > 0).astype(int)
    model = LogisticRegression()
    scores = cross_val_score(model, X, y, scoring=business_cost_scorer, cv=3)
    # sklearn renvoie -business_cost (greater_is_better=False)
    # Avec un modèle non-trivial sur du bruit, on a au moins une erreur par fold
    # donc business_cost > 0 → score sklearn < 0
    assert (scores <= 0).all()
