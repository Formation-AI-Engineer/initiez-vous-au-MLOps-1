"""Utilitaires d'inspection pour l'EDA (tâche 1.1).

Cible : parcourir les 8 fichiers du dataset Home Credit Default Risk un par un
sans saturer la RAM. `inspect_file` scope le DataFrame à la fonction pour qu'il
soit libéré au retour — seul le dict résumé reste en mémoire.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def inspect_file(path: Path, **read_csv_kwargs) -> dict:
    """Inspection complète d'un CSV, retourne un dict JSON-sérialisable."""
    df = pd.read_csv(path, **read_csv_kwargs)

    id_cols = [c for c in df.columns if c.startswith("SK_ID_")]

    result = {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
        "dtypes": df.dtypes.astype(str).value_counts().to_dict(),
        "id_columns": id_cols,
        "duplicates_total": int(df.duplicated().sum()),
        "n_object_cols": int(len(df.select_dtypes("object").columns)),
        "n_numeric_cols": int(len(df.select_dtypes(np.number).columns)),
        "columns": list(df.columns),
    }

    # Doublons sur les colonnes ID (les IDs doivent être uniques là où attendu)
    if id_cols:
        result["duplicates_on_id_cols"] = int(df.duplicated(subset=id_cols).sum())

    # Top 15 colonnes avec valeurs manquantes
    mis = df.isnull().sum()
    mis_pct = 100 * mis / len(df)
    missing = pd.concat([mis, mis_pct], axis=1)
    missing.columns = ["n_missing", "pct_missing"]
    missing = (
        missing[missing.n_missing > 0]
        .sort_values("pct_missing", ascending=False)
        .head(15)
        .round(2)
    )
    result["missing_top15"] = missing.reset_index().to_dict(orient="records")
    result["n_cols_with_missing"] = int((df.isnull().sum() > 0).sum())

    # Valeurs uniques pour les colonnes catégorielles
    obj_cols = df.select_dtypes("object").columns
    if len(obj_cols) > 0:
        cat_uniq = (
            df[obj_cols]
            .nunique()
            .sort_values(ascending=False)
            .to_frame("n_unique")
        )
        result["categorical_unique"] = cat_uniq.reset_index().rename(
            columns={"index": "column"}
        ).to_dict(orient="records")
    else:
        result["categorical_unique"] = []

    # Describe (colonnes numériques uniquement, résumé)
    desc = df.describe().T[["count", "mean", "std", "min", "max"]].round(3)
    result["numeric_describe_sample"] = desc.head(10).reset_index().rename(
        columns={"index": "column"}
    ).to_dict(orient="records")

    return result
