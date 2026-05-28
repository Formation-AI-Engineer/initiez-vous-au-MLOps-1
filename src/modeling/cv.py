"""Boucle de cross-validation + logging MLflow (étapes 3.2 / 3.5).

Une fonction unique `cv_evaluate_and_log` qui standardise tout le pipeline
d'évaluation d'un modèle :

1. **CV stratifiée** (5-fold par défaut) sur `X_train` → prédictions OOF
2. **Fit final** de l'estimateur sur l'intégralité de `X_train`
3. **Évaluation holdout** sur `X_val` (jamais vu par le modèle)
4. **Logging MLflow** dans un run unique via `start_run` (tags obligatoires
   injectés automatiquement) : params, metrics OOF + val, artefacts standards

L'utilisation d'un seul run par (modèle, stratégie) est intentionnelle :
les métriques par fold sont loguées comme historique (`step=fold_idx`),
visualisables dans l'UI MLflow via le bouton "Time" sur le graphe.
Cela évite l'explosion combinatoire de runs et permet la comparaison
directe (model, strategy) → métriques agrégées.

Métrique de référence : `oof_business_cost` (plus c'est bas, mieux c'est).
"""

from __future__ import annotations

import time
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.modeling.metrics import business_cost
from src.tracking.mlflow_utils import (
    log_classification_report,
    log_confusion_matrix,
    log_pr_curve,
    log_roc_curve,
    start_run,
)


def _flatten_params(estimator: BaseEstimator, max_len: int = 250) -> dict[str, str]:
    """Aplatit `estimator.get_params()` en `dict[str, str]` pour `mlflow.log_params`.

    MLflow refuse les valeurs trop longues (>250 car.) → on tronque.
    On garde **toutes** les clés (y compris celles des steps de Pipeline)
    pour la traçabilité.
    """
    out = {}
    for k, v in estimator.get_params(deep=True).items():
        s = repr(v)
        out[k] = s if len(s) <= max_len else s[: max_len - 3] + "..."
    return out


def cv_evaluate_and_log(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    run_name: str,
    model_family: str,
    dataset_version: str,
    strategy_tag: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    c_fn: float = 10.0,
    c_fp: float = 1.0,
    extra_tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Évalue un estimateur en CV stratifiée + holdout, log tout dans MLflow.

    Paramètres
    ----------
    estimator : sklearn estimator (peut être un Pipeline)
        Cloné à chaque fold via `sklearn.base.clone` (pas de fuite d'état).
    X_train, y_train : DataFrame d'apprentissage (CV s'applique dessus)
    X_val, y_val     : DataFrame holdout (jamais vu en CV, fit final dessus)
    run_name         : `{algo}_{strategy}_{feature_version}`, ex. `logreg_baseline_v1`
    model_family     : `logreg`, `random_forest`, `dummy`, etc.
    dataset_version  : hash court des parquets (cf. `get_dataset_version`)
    strategy_tag     : tag MLflow décrivant la stratégie d'équilibrage
                       (`none`, `class_weight`, `smote`, ...). Optionnel.
    n_splits         : nombre de folds CV (défaut 5)
    random_state     : seed pour la reproductibilité
    c_fn, c_fp       : coûts pour `business_cost`

    Retour
    ------
    dict des métriques agrégées (OOF + val), pratique pour affichage / debug.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # OOF predictions : remplis fold après fold
    oof_proba = np.zeros(len(y_train), dtype=float)
    per_fold_auc: list[float] = []
    per_fold_business: list[float] = []
    fold_times: list[float] = []

    X_train_arr = X_train  # gardé en DataFrame pour les pipelines sklearn
    y_train_arr = y_train.to_numpy() if hasattr(y_train, "to_numpy") else np.asarray(y_train)

    tags = {"strategy": strategy_tag or "none"}
    if extra_tags:
        tags.update(extra_tags)

    with start_run(
        run_name=run_name,
        model_family=model_family,
        dataset_version=dataset_version,
        extra_tags=tags,
    ) as run:
        # Params : on log les hyperparams complets de l'estimateur (incl. pipeline steps)
        mlflow.log_params(_flatten_params(estimator))
        mlflow.log_param("cv_n_splits", n_splits)
        mlflow.log_param("cv_random_state", random_state)

        # ── CV ───────────────────────────────────────────────────────────────
        for fold_idx, (tr_idx, vl_idx) in enumerate(skf.split(X_train_arr, y_train_arr)):
            t0 = time.time()
            est = clone(estimator)
            est.fit(X_train_arr.iloc[tr_idx], y_train_arr[tr_idx])
            proba = est.predict_proba(X_train_arr.iloc[vl_idx])[:, 1]
            oof_proba[vl_idx] = proba

            fold_auc = float(roc_auc_score(y_train_arr[vl_idx], proba))
            fold_bcost = business_cost(
                y_train_arr[vl_idx], (proba >= 0.5).astype(int), c_fn=c_fn, c_fp=c_fp
            )
            per_fold_auc.append(fold_auc)
            per_fold_business.append(fold_bcost)
            fold_times.append(time.time() - t0)

            # Logging historique par fold : visible comme une courbe dans MLflow UI
            mlflow.log_metric("fold_auc", fold_auc, step=fold_idx)
            mlflow.log_metric("fold_business_cost", fold_bcost, step=fold_idx)
            mlflow.log_metric("fold_fit_time_s", fold_times[-1], step=fold_idx)

            print(
                f"  fold {fold_idx + 1}/{n_splits} : "
                f"AUC={fold_auc:.4f} | bcost={fold_bcost:.4f} | "
                f"t={fold_times[-1]:.1f}s"
            )

        # ── Métriques OOF (agrégées) ─────────────────────────────────────────
        oof_pred = (oof_proba >= 0.5).astype(int)
        oof_metrics = {
            "oof_auc":           float(roc_auc_score(y_train_arr, oof_proba)),
            "oof_auc_mean":      float(np.mean(per_fold_auc)),
            "oof_auc_std":       float(np.std(per_fold_auc)),
            "oof_business_cost": business_cost(y_train_arr, oof_pred, c_fn=c_fn, c_fp=c_fp),
            "oof_accuracy":      float(accuracy_score(y_train_arr, oof_pred)),
            "oof_recall_pos":    float(recall_score(y_train_arr, oof_pred, pos_label=1)),
            "oof_f1":            float(f1_score(y_train_arr, oof_pred)),
            "cv_total_time_s":   float(sum(fold_times)),
        }
        mlflow.log_metrics(oof_metrics)

        # ── Fit final sur X_train complet + évaluation holdout X_val ─────────
        t0 = time.time()
        final_est = clone(estimator)
        final_est.fit(X_train_arr, y_train_arr)
        final_fit_time = time.time() - t0

        proba_val = final_est.predict_proba(X_val)[:, 1]
        pred_val = (proba_val >= 0.5).astype(int)
        y_val_arr = y_val.to_numpy() if hasattr(y_val, "to_numpy") else np.asarray(y_val)

        val_metrics = {
            "val_auc":           float(roc_auc_score(y_val_arr, proba_val)),
            "val_business_cost": business_cost(y_val_arr, pred_val, c_fn=c_fn, c_fp=c_fp),
            "val_accuracy":      float(accuracy_score(y_val_arr, pred_val)),
            "val_recall_pos":    float(recall_score(y_val_arr, pred_val, pos_label=1)),
            "val_f1":            float(f1_score(y_val_arr, pred_val)),
            "final_fit_time_s":  float(final_fit_time),
        }
        mlflow.log_metrics(val_metrics)

        # ── Artefacts standards (sur le holdout val) ─────────────────────────
        log_confusion_matrix(y_val_arr, pred_val, prefix="val")
        log_roc_curve(y_val_arr, proba_val, prefix="val")
        log_pr_curve(y_val_arr, proba_val, prefix="val")
        log_classification_report(y_val_arr, pred_val, prefix="val")

        print(
            f"\n→ OOF AUC = {oof_metrics['oof_auc']:.4f} "
            f"(mean fold = {oof_metrics['oof_auc_mean']:.4f} "
            f"± {oof_metrics['oof_auc_std']:.4f})"
        )
        print(f"→ OOF business_cost = {oof_metrics['oof_business_cost']:.4f}")
        print(
            f"→ Val AUC = {val_metrics['val_auc']:.4f} | "
            f"Val business_cost = {val_metrics['val_business_cost']:.4f}"
        )

        return {
            "run_id": run.info.run_id,
            "run_name": run_name,
            **oof_metrics,
            **val_metrics,
        }
