"""Helpers MLflow pour le tracking des expérimentations (étape 2).

Module réutilisable depuis tous les notebooks et scripts d'entraînement.
Centralise :

1. La configuration de la tracking URI (fichier local `./mlruns` par défaut)
2. La création / récupération de l'experiment `home-credit-scoring`
3. Un context manager `start_run` qui ajoute automatiquement les tags
   obligatoires (`git_commit`, `dataset_version`, `model_family`)
4. Les fonctions de logging d'artefacts standards (confusion matrix, ROC,
   precision-recall, feature importance, classification report)
5. Un score métier provisoire (à raffiner en étape 4 — optimisation du seuil)

Convention de nommage des runs : `{algo}_{strategy}_{feature_version}`
(ex. `lgbm_classweight_v1`, `logreg_smote_v1`).

Note RAM : les artefacts (matplotlib figures) sont fermés après log pour
éviter l'accumulation lors de boucles d'expérimentation.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


DEFAULT_TRACKING_URI: str = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME: str = "home-credit-scoring"

# Coût métier provisoire : un faux négatif (accepter un mauvais client qui
# fait défaut) coûte beaucoup plus cher qu'un faux positif (refuser un bon
# client = manque à gagner sur les intérêts). Ratio 10:1 est un point de
# départ raisonnable ; l'étape 4 calibrera précisément à partir des données
# financières Home Credit (taux d'intérêt, perte en cas de défaut).
DEFAULT_FN_COST: float = 10.0
DEFAULT_FP_COST: float = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────


def setup_mlflow(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """Configure la tracking URI et garantit l'existence de l'experiment.

    Retourne l'`experiment_id` (utile si on veut filtrer programmatiquement).
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(
            f"Impossible de créer/trouver l'experiment '{experiment_name}'"
        )
    return exp.experiment_id


# ─────────────────────────────────────────────────────────────────────────────
# Tags
# ─────────────────────────────────────────────────────────────────────────────


def get_git_commit(short: bool = True) -> str:
    """Renvoie le hash du commit courant, suffixé `-dirty` si non-commit.

    En cas d'absence de git (CI sans clone complet), renvoie `"unknown"`.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short" if short else "HEAD", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        # Vérifier si l'arbre de travail a des modifs non commitées
        dirty = subprocess.call(
            ["git", "diff", "--quiet", "HEAD"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return f"{sha}-dirty" if dirty != 0 else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def get_dataset_version(*parquet_paths: str | Path, n_chars: int = 12) -> str:
    """Hash court des fichiers parquet d'entrée → tag `dataset_version`.

    Le hash change dès qu'un parquet du pipeline est modifié, ce qui permet
    de tracer quelle version du dataset a produit chaque run. Utiliser
    typiquement les chemins de `X_train.parquet`, `y_train.parquet`, etc.

    Implémentation : SHA256 incrémental sur les bytes des fichiers, tronqué.
    """
    h = hashlib.sha256()
    for path in parquet_paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Parquet introuvable : {path}")
        with path.open("rb") as f:
            # Lecture par chunks pour éviter de charger des Go en mémoire
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:n_chars]


# ─────────────────────────────────────────────────────────────────────────────
# Run wrapper
# ─────────────────────────────────────────────────────────────────────────────


@contextmanager
def start_run(
    run_name: str,
    model_family: str,
    dataset_version: str,
    extra_tags: dict[str, str] | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Context manager qui standardise les tags d'un run MLflow.

    Tags injectés automatiquement :
    - `git_commit` : hash du commit (suffixé `-dirty` si modifs non commitées)
    - `dataset_version` : hash court des parquets utilisés
    - `model_family` : famille du modèle (`lightgbm`, `logreg`, `xgboost`, ...)

    Usage :
        with start_run("lgbm_baseline_v1", "lightgbm", dataset_version) as run:
            mlflow.log_params({...})
            ...
    """
    tags = {
        "git_commit": get_git_commit(),
        "dataset_version": dataset_version,
        "model_family": model_family,
    }
    if extra_tags:
        tags.update(extra_tags)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


# ─────────────────────────────────────────────────────────────────────────────
# Score métier (placeholder, raffiné en étape 4)
# ─────────────────────────────────────────────────────────────────────────────


def metier_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn_cost: float = DEFAULT_FN_COST,
    fp_cost: float = DEFAULT_FP_COST,
) -> float:
    """Coût métier normalisé : `(fn_cost * FN + fp_cost * FP) / n`.

    Plus c'est bas, mieux c'est. Le seuil de classification est implicite
    dans `y_pred` (binaire 0/1). L'étape 4 optimise ce seuil et raffine
    les coefficients.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fn_cost * fn + fp_cost * fp) / len(y_true))


# ─────────────────────────────────────────────────────────────────────────────
# Artefacts standards
# ─────────────────────────────────────────────────────────────────────────────


def _save_and_log_fig(fig: plt.Figure, filename: str) -> None:
    """Sauvegarde temporaire + log dans MLflow + fermeture pour libérer la RAM.

    `filename` est un nom de fichier plat (ex. `val_confusion_matrix.png`).
    L'artefact est loggué à la racine du run dans MLflow.
    """
    tmp = Path("/tmp") / filename
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, bbox_inches="tight", dpi=100)
    mlflow.log_artifact(str(tmp))
    plt.close(fig)
    tmp.unlink(missing_ok=True)


def log_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "val"
) -> None:
    """Log la matrice de confusion comme PNG (`<prefix>_confusion_matrix.png`)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color)
    ax.set_title(f"Confusion matrix ({prefix})")
    fig.colorbar(im, ax=ax)
    _save_and_log_fig(fig, f"{prefix}_confusion_matrix.png")


def log_roc_curve(
    y_true: np.ndarray, y_proba: np.ndarray, prefix: str = "val"
) -> float:
    """Log la courbe ROC et renvoie l'AUC (utile pour log_metric en plus)."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve ({prefix})")
    ax.legend(loc="lower right")
    _save_and_log_fig(fig, f"{prefix}_roc_curve.png")
    return float(auc_val)


def log_pr_curve(
    y_true: np.ndarray, y_proba: np.ndarray, prefix: str = "val"
) -> float:
    """Log la courbe precision-recall, renvoie l'AUC PR (average precision proxy)."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, label=f"AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall curve ({prefix})")
    ax.legend(loc="lower left")
    _save_and_log_fig(fig, f"{prefix}_pr_curve.png")
    return float(pr_auc)


def log_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "val"
) -> None:
    """Log le classification report sklearn comme JSON (parsable downstream)."""
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    tmp = Path("/tmp") / f"{prefix}_classification_report.json"
    tmp.write_text(json.dumps(rep, indent=2))
    mlflow.log_artifact(str(tmp))
    tmp.unlink()


def log_feature_importance(
    importances: np.ndarray,
    feature_names: list[str] | pd.Index,
    top_n: int = 30,
    artifact_name: str = "feature_importance.png",
) -> None:
    """Log un bar plot des top_n features les plus importantes + CSV complet."""
    df = pd.DataFrame({"feature": list(feature_names), "importance": importances})
    df = df.sort_values("importance", ascending=False)

    # CSV complet (parsable en aval pour comparaison entre runs)
    tmp_csv = Path("/tmp") / "feature_importance.csv"
    df.to_csv(tmp_csv, index=False)
    mlflow.log_artifact(str(tmp_csv))
    tmp_csv.unlink()

    # PNG top_n (lisible dans l'UI MLflow)
    top = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.25 * top_n)))
    ax.barh(top["feature"], top["importance"])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} feature importances")
    _save_and_log_fig(fig, artifact_name)
