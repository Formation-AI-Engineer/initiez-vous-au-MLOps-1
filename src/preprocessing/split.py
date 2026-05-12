"""Préparation finale pour la modélisation (tâche 1.7).

Sépare `X` / `y`, retire les identifiants (anti data-leakage), réalise un split
**stratifié** train / val sur la cible `TARGET`. La CV stratifiée est faite en
étape 3 (modélisation) ; ce split-ci fournit le jeu de validation final pour
l'évaluation hors-CV et pour l'optimisation du seuil métier en étape 4.

Choix méthodologiques :

- `test_size=0.2` : 20 % de validation est un compromis classique. Avec ~308 k
  lignes et un taux de défaut ~8 %, ça laisse ~4 900 défauts dans la val,
  largement assez pour estimer recall / précision avec faible variance.
- `stratify=y` : obligatoire vu le déséquilibre 11:1 (cf. tâche 1.2).
- `random_state=42` : fixe pour reproductibilité, cohérent avec MLflow.
- `SK_ID_CURR` est retiré des features (identifiant, pas un signal).
- `TARGET` est retiré de `X` et placé dans `y`.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

# Colonnes à exclure des features. `SK_ID_CURR` est l'identifiant client : le
# garder créerait un risque de data leakage si le modèle apprend à reconnaître
# des IDs spécifiques (et sans valeur prédictive intrinsèque de toute façon).
ID_COLUMNS: list[str] = ["SK_ID_CURR"]
TARGET_COLUMN: str = "TARGET"


def split_features_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    id_cols: Iterable[str] = ID_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare `X` (features) et `y` (cible), en retirant les colonnes d'identifiant.

    Le DataFrame d'entrée doit contenir `target_col`. Les colonnes d'identifiant
    présentes sont retirées de `X` ; celles absentes sont silencieusement
    ignorées (utile si le caller a déjà fait un drop partiel).
    """
    if target_col not in df.columns:
        raise ValueError(f"Colonne cible '{target_col}' absente du DataFrame")
    y = df[target_col].astype("int8")
    drop_cols = [target_col, *[c for c in id_cols if c in df.columns]]
    X = df.drop(columns=drop_cols)
    return X, y


def stratified_train_val_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    target_col: str = TARGET_COLUMN,
    id_cols: Iterable[str] = ID_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare `X`/`y` puis split stratifié train/val.

    Retourne `(X_train, X_val, y_train, y_val)`. La stratification garantit
    que le taux de défaut est conservé dans train et val, condition nécessaire
    pour que la métrique métier (étape 4) reste comparable entre les splits.
    """
    X, y = split_features_target(df, target_col=target_col, id_cols=id_cols)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_val, y_train, y_val


def prepare_inference_features(
    df: pd.DataFrame,
    id_cols: Iterable[str] = ID_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Variante pour `application_test` : pas de `TARGET`, on conserve les IDs séparément.

    Retourne `(X, ids)` où `ids` est la `Series` des `SK_ID_CURR` (utile pour
    re-attacher les prédictions à des clients en étape 4). Si aucune colonne
    d'ID n'est présente, `ids` vaut `None`.
    """
    id_present = [c for c in id_cols if c in df.columns]
    ids = df[id_present[0]].copy() if id_present else None
    X = df.drop(columns=id_present)
    if TARGET_COLUMN in X.columns:
        X = X.drop(columns=[TARGET_COLUMN])
    return X, ids
