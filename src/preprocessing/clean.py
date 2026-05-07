"""Nettoyage des données Home Credit (tâche 1.3).

Trois responsabilités, sans imputation (déléguée au pipeline d'encodage en 1.4
car elle dépend du modèle ; LightGBM gère les NaN nativement, pas les modèles
linéaires) :

1. Corriger les anomalies sentinelles (`365243` jours, `'XNA'` genre).
2. Mesurer les valeurs manquantes (table récapitulative).
3. Supprimer les colonnes quasi-vides (≥ seuil paramétrable).

Conçu pour être appelé depuis `notebook/03_preprocessing.ipynb` et réutilisable
dans le pipeline d'inférence (étape 4 — serving).
"""

from __future__ import annotations

import pandas as pd

# Sentinelles connues du dataset Home Credit
DAYS_EMPLOYED_SENTINEL = 365243
PREVIOUS_APP_DAYS_COLS = [
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
]


def fix_application_anomalies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Corrige les anomalies de `application_train.csv` / `application_test.csv`.

    Corrections appliquées :
    - `DAYS_EMPLOYED == 365243` (≈ 1000 ans, sentinelle "non employé") :
      remplacé par NaN. Un flag `DAYS_EMPLOYED_ANOM` est ajouté pour préserver
      l'information (Koehrsen montre que ces lignes ont un taux de défaut
      différent — l'absence de valeur est en soi un signal).
    - `CODE_GENDER == 'XNA'` : 4 lignes dans `application_train`, 0 dans `test`.
      → drop pour éviter d'introduire un genre synthétique. Effectif négligeable
      (0.0013 %).

    Retourne le DataFrame nettoyé et un rapport des corrections.
    """
    df = df.copy()
    report: dict = {}

    # 1. DAYS_EMPLOYED sentinelle
    if "DAYS_EMPLOYED" in df.columns:
        n_anom = int((df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum())
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype("int8")
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_SENTINEL, pd.NA)
        report["days_employed_anomalies"] = n_anom
        report["days_employed_flag_added"] = "DAYS_EMPLOYED_ANOM"

    # 2. CODE_GENDER = 'XNA'
    if "CODE_GENDER" in df.columns:
        mask_xna = df["CODE_GENDER"] == "XNA"
        n_xna = int(mask_xna.sum())
        if n_xna > 0:
            df = df.loc[~mask_xna].reset_index(drop=True)
        report["code_gender_xna_dropped"] = n_xna

    return df, report


def fix_previous_application_anomalies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Corrige les anomalies de `previous_application.csv`.

    5 colonnes DAYS_* contiennent la sentinelle `365243` (≈ 1000 ans). On les
    remplace par NaN pour ne pas polluer les agrégations (mean/min/max).
    Pas de flag ici : l'agrégation par client en 1.5 perdrait l'info ligne-à-ligne
    de toute façon, et le coût d'introduire 5 colonnes flag avant agrégation
    est élevé pour un signal probablement faible.
    """
    df = df.copy()
    cols_present = [c for c in PREVIOUS_APP_DAYS_COLS if c in df.columns]
    report: dict = {"previous_app_days_replaced": {}}
    for col in cols_present:
        n = int((df[col] == DAYS_EMPLOYED_SENTINEL).sum())
        df[col] = df[col].replace(DAYS_EMPLOYED_SENTINEL, pd.NA)
        report["previous_app_days_replaced"][col] = n
    return df, report


def missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table récap des NaN par colonne, triée par % décroissant.

    Renvoie uniquement les colonnes ayant au moins une valeur manquante.
    """
    n = df.isnull().sum()
    pct = (100 * n / len(df)).round(2)
    out = pd.concat([n, pct], axis=1)
    out.columns = ["n_missing", "pct_missing"]
    out = out[out.n_missing > 0].sort_values("pct_missing", ascending=False)
    return out


def drop_high_missing(
    df: pd.DataFrame, threshold_pct: float = 99.0
) -> tuple[pd.DataFrame, list[str]]:
    """Supprime les colonnes dont le % de NaN ≥ `threshold_pct`.

    Seuil par défaut volontairement élevé (99 %) : on ne drope que les colonnes
    quasi-vides (ex. `RATE_INTEREST_PRIMARY` à 99.64 % dans `previous_application`,
    soit ~6 000 valeurs sur 1.67 M — trop sparse pour être exploitable).
    Les colonnes à 60–95 % de NaN sont conservées : pour les blocs habitat
    (`COMMONAREA_*`, etc.), le NaN est structurellement informatif (pas
    d'appartement → pas de surface) et sera exploité par les modèles à arbres
    nativement, ou imputé dans le pipeline sklearn pour les modèles linéaires.

    Retourne le DataFrame réduit et la liste des colonnes supprimées.
    """
    miss = missing_values_table(df)
    to_drop = miss[miss.pct_missing >= threshold_pct].index.tolist()
    return df.drop(columns=to_drop), to_drop
