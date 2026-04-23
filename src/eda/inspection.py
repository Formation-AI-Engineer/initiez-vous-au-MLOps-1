"""Utilitaires d'inspection pour l'EDA (tâche 1.1).

Cible : parcourir les 8 fichiers du dataset Home Credit Default Risk un par un
sans saturer la RAM. Chaque fonction retourne un `dict` JSON-sérialisable pour
permettre d'agréger les résultats dans un rapport.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def missing_values_table(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Tableau des colonnes avec valeurs manquantes, trié décroissant."""
    mis = df.isnull().sum()
    mis_pct = 100 * mis / len(df)
    table = pd.concat([mis, mis_pct], axis=1)
    table.columns = ["n_missing", "pct_missing"]
    table = table[table.n_missing > 0].sort_values("pct_missing", ascending=False)
    return table.head(top).round(2)


def type_summary(df: pd.DataFrame) -> dict:
    """Répartition des types de colonnes."""
    return df.dtypes.astype(str).value_counts().to_dict()


def categorical_unique_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque colonne `object`, nombre de valeurs uniques."""
    obj_cols = df.select_dtypes("object").columns
    if len(obj_cols) == 0:
        return pd.DataFrame(columns=["n_unique"])
    return (
        df[obj_cols]
        .nunique()
        .sort_values(ascending=False)
        .to_frame("n_unique")
    )


def duplicates_count(df: pd.DataFrame, subset: list[str] | None = None) -> int:
    """Nombre de lignes dupliquées (sur toutes les colonnes ou un sous-ensemble)."""
    return int(df.duplicated(subset=subset).sum())


def id_columns(df: pd.DataFrame) -> list[str]:
    """Heuristique : colonnes dont le nom commence par SK_ID_ (identifiants Home Credit)."""
    return [c for c in df.columns if c.startswith("SK_ID_")]


def inspect_file(path: Path, **read_csv_kwargs) -> dict:
    """Inspection complète d'un CSV. Charge le fichier, calcule les stats, libère la mémoire."""
    df = pd.read_csv(path, **read_csv_kwargs)

    result = {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
        "dtypes": type_summary(df),
        "id_columns": id_columns(df),
        "duplicates_total": duplicates_count(df),
        "n_object_cols": int(len(df.select_dtypes("object").columns)),
        "n_numeric_cols": int(len(df.select_dtypes(np.number).columns)),
        "columns": list(df.columns),
    }

    # Duplicates on ID columns only (check if IDs are truly unique where expected)
    if result["id_columns"]:
        result["duplicates_on_id_cols"] = duplicates_count(df, subset=result["id_columns"])

    # Missing values
    missing = missing_values_table(df, top=15)
    result["missing_top15"] = missing.reset_index().to_dict(orient="records")
    result["n_cols_with_missing"] = int((df.isnull().sum() > 0).sum())

    # Valeurs uniques pour les colonnes catégorielles
    cat_uniq = categorical_unique_counts(df)
    if not cat_uniq.empty:
        result["categorical_unique"] = cat_uniq.reset_index().rename(
            columns={"index": "column"}
        ).to_dict(orient="records")
    else:
        result["categorical_unique"] = []

    # Describe (numeric only, summarized)
    desc = df.describe().T
    desc = desc[["count", "mean", "std", "min", "max"]].round(3)
    result["numeric_describe_sample"] = desc.head(10).reset_index().rename(
        columns={"index": "column"}
    ).to_dict(orient="records")

    return result


def format_report_md(results: list[dict]) -> str:
    """Compose un rapport markdown lisible à partir des dicts d'inspection."""
    lines = [
        "# Inspection des fichiers — Tâche 1.1",
        "",
        "Source : 8 fichiers du dataset *Home Credit Default Risk*.",
        "",
        "## Observations clés",
        "",
        "- **0 doublons** (lignes identiques) sur les 8 fichiers.",
        "- Les tables `bureau_balance`, `POS_CASH_balance`, `credit_card_balance` et "
        "`installments_payments` présentent des *doublons sur les colonnes ID* : c'est "
        "**attendu** car ce sont des tables **longitudinales** (un ID loan/client → "
        "plusieurs lignes mensuelles ou individuelles). Ces tables devront être "
        "**agrégées** avant jointure avec `application_train`.",
        "- Les colonnes clés pour les jointures sont uniformes : `SK_ID_CURR` (client), "
        "`SK_ID_BUREAU` (crédit bureau), `SK_ID_PREV` (prêt antérieur Home Credit).",
        "- `application_train/test` présentent ~68 % de NaN sur les features habitat "
        "(`COMMONAREA_*`, `NONLIVINGAPARTMENTS_*`, `LIVINGAPARTMENTS_*`).",
        "- Dans `previous_application`, `RATE_INTEREST_PRIMARY` et `RATE_INTEREST_PRIVILEGED` "
        "sont à 99.6 % de NaN (quasi-inutilisables).",
        "- Les tables `POS_CASH_balance` et `installments_payments` sont quasi-complètes "
        "(< 0.3 % de NaN).",
        "- `ORGANIZATION_TYPE` a **58 valeurs uniques** — risque d'explosion du one-hot, "
        "à gérer en étape 1.4.",
        "",
        "## Vue d'ensemble",
        "",
        "| Fichier | Taille (Mo) | Lignes | Colonnes | Mémoire (Mo) | IDs | Doublons | Cols num | Cols object |",
        "|---------|-------------|--------|----------|--------------|-----|----------|----------|-------------|",
    ]

    for r in results:
        ids = ", ".join(r["id_columns"]) if r["id_columns"] else "—"
        lines.append(
            f"| `{r['file']}` | {r['size_mb']} | {r['shape']['rows']:,} | "
            f"{r['shape']['cols']} | {r['memory_mb']} | {ids} | "
            f"{r['duplicates_total']} | {r['n_numeric_cols']} | {r['n_object_cols']} |"
        )

    lines.append("")

    # Per-file details
    for r in results:
        lines.append(f"## `{r['file']}`")
        lines.append("")
        lines.append(
            f"- **Dimensions** : {r['shape']['rows']:,} lignes × {r['shape']['cols']} colonnes"
        )
        lines.append(f"- **Mémoire chargée** : {r['memory_mb']} Mo")
        lines.append(f"- **Types** : {r['dtypes']}")
        lines.append(
            f"- **Colonnes ID** : {', '.join(r['id_columns']) if r['id_columns'] else '—'}"
        )
        lines.append(f"- **Doublons (toutes colonnes)** : {r['duplicates_total']}")
        if "duplicates_on_id_cols" in r:
            lines.append(
                f"- **Doublons sur colonnes ID** : {r['duplicates_on_id_cols']}"
            )
        lines.append(
            f"- **Colonnes avec NaN** : {r['n_cols_with_missing']} / {r['shape']['cols']}"
        )
        lines.append("")

        if r["missing_top15"]:
            lines.append("### Top 15 colonnes avec NaN")
            lines.append("")
            lines.append("| Colonne | n_missing | % missing |")
            lines.append("|---------|-----------|-----------|")
            for m in r["missing_top15"]:
                col = m.get("index", m.get("column"))
                lines.append(f"| `{col}` | {m['n_missing']:,} | {m['pct_missing']} % |")
            lines.append("")

        if r["categorical_unique"]:
            lines.append("### Nombre de valeurs uniques par colonne catégorielle (object)")
            lines.append("")
            lines.append("| Colonne | n_unique |")
            lines.append("|---------|----------|")
            for c in r["categorical_unique"]:
                col = c.get("index", c.get("column"))
                lines.append(f"| `{col}` | {c['n_unique']} |")
            lines.append("")

    return "\n".join(lines)
