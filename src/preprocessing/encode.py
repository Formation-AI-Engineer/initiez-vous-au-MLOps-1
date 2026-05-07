"""Encodage des variables catégorielles (tâche 1.4).

Stratégie multi-modèle (compatible LogReg + RF + XGBoost + LightGBM) :

1. **Ordinal** : `NAME_EDUCATION_TYPE` → entier 0..4 selon ordre métier
   (Lower secondary < Secondary < Incomplete higher < Higher education
   < Academic degree). Préserver l'ordre est important pour les modèles
   linéaires ; l'encodage one-hot perdrait cette information.
2. **Binaire complète** (sans NaN) : `CODE_GENDER`, `FLAG_OWN_CAR`,
   `FLAG_OWN_REALTY` → `pd.factorize` → 0/1. Économise des colonnes par
   rapport au one-hot symétrique, sans perte d'information.
3. **Nominal** (toutes les autres colonnes object) : `pd.get_dummies` avec
   `dummy_na=True` (pattern Aguiar). Le NaN devient une modalité explicite,
   ce qui préserve l'info "absent" comme un signal pour le modèle.

`align_columns` est requis pour cohérence train/test après one-hot
(modalités potentiellement absentes du test).
"""

from __future__ import annotations

import pandas as pd

# Ordre métier — du plus bas au plus haut niveau d'éducation
EDUCATION_ORDER = [
    "Lower secondary",
    "Secondary / secondary special",
    "Incomplete higher",
    "Higher education",
    "Academic degree",
]

# Binaires complètes (vérifié sur application_train post-cleaning : F/M, Y/N, Y/N).
# Utilisation de factorize plutôt que one-hot pour économiser une colonne par variable.
BINARY_COLS = ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]


def encode_ordinal(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Encode `NAME_EDUCATION_TYPE` selon l'ordre métier."""
    df = df.copy()
    report: dict = {}
    if "NAME_EDUCATION_TYPE" in df.columns:
        mapping = {label: i for i, label in enumerate(EDUCATION_ORDER)}
        unknown = set(df["NAME_EDUCATION_TYPE"].dropna().unique()) - set(mapping)
        if unknown:
            raise ValueError(
                f"Modalités inconnues dans NAME_EDUCATION_TYPE : {unknown}. "
                "Mettre à jour EDUCATION_ORDER."
            )
        df["NAME_EDUCATION_TYPE"] = df["NAME_EDUCATION_TYPE"].map(mapping).astype("Int8")
        report["ordinal_encoded"] = {"NAME_EDUCATION_TYPE": mapping}
    return df, report


def encode_binary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Encode les colonnes binaires complètes via `pd.factorize`."""
    df = df.copy()
    report: dict = {"binary_encoded": {}}
    for col in BINARY_COLS:
        if col not in df.columns:
            continue
        codes, uniques = pd.factorize(df[col], sort=True)
        if (codes == -1).any():
            raise ValueError(
                f"NaN détecté dans {col} alors que considérée binaire complète. "
                "Vérifier les données ou retirer la colonne de BINARY_COLS."
            )
        df[col] = codes.astype("int8")
        report["binary_encoded"][col] = list(uniques)
    return df, report


def encode_nominal(df: pd.DataFrame, dummy_na: bool = True) -> tuple[pd.DataFrame, dict]:
    """One-hot encode toutes les colonnes object restantes.

    `dummy_na=True` ajoute une colonne `_nan` par variable, transformant
    l'absence en signal explicite pour le modèle.
    """
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    n_cols_before = df.shape[1]
    df = pd.get_dummies(df, columns=obj_cols, dummy_na=dummy_na)
    report = {
        "nominal_one_hot_encoded": obj_cols,
        "n_cols_added": int(df.shape[1] - n_cols_before + len(obj_cols)),
    }
    return df, report


def encode_application(df: pd.DataFrame, dummy_na: bool = True) -> tuple[pd.DataFrame, dict]:
    """Pipeline complet d'encodage pour `application_*`.

    Ordre : ordinal → binaire → nominal (les colonnes restant en object après
    les deux premières étapes sont nominales par défaut).
    """
    df, r1 = encode_ordinal(df)
    df, r2 = encode_binary(df)
    df, r3 = encode_nominal(df, dummy_na=dummy_na)
    report = {**r1, **r2, **r3}
    n_obj_residual = int(len(df.select_dtypes(include="object").columns))
    report["object_columns_residual"] = n_obj_residual
    return df, report


def align_columns(
    df_ref: pd.DataFrame, df_other: pd.DataFrame, fill_value: float = 0
) -> pd.DataFrame:
    """Reindex `df_other` pour matcher exactement les colonnes de `df_ref`.

    - Colonnes de `df_ref` absentes de `df_other` : créées et remplies à
      `fill_value` (typiquement 0 pour des dummies).
    - Colonnes de `df_other` absentes de `df_ref` : supprimées.
    - Ordre des colonnes : celui de `df_ref`.

    Indispensable après one-hot quand certaines modalités présentes dans le
    train sont absentes du test (ou inversement). `df_ref` doit toujours être
    le train (référence pour l'inférence).
    """
    return df_other.reindex(columns=df_ref.columns, fill_value=fill_value)
