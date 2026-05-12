"""Fusion et agrégation des tables secondaires (tâche 1.5).

Pattern Aguiar : chaque table secondaire (longitudinale, N lignes par client)
est agrégée par `SK_ID_CURR` avant d'être jointe en left à `application_*`.

Choix méthodologiques :

1. **Agrégations explicites** par colonne pour `bureau` et `previous_application`
   (signal métier connu — on choisit min/max/mean/sum/var par variable).
2. **Agrégations génériques** `[min, max, mean, sum, var]` pour `credit_card_balance`
   (pas d'a priori métier fort sur les statistiques les plus prédictives).
3. **Segmentations métier** : `ACTIVE_*` vs `CLOSED_*` (bureau),
   `APPROVED_*` vs `REFUSED_*` (previous). Agrégations numériques séparées
   par segment, sinon le signal se dilue dans une moyenne globale (un client
   avec 10 prêts refusés ≠ client avec 10 prêts approuvés).
4. **One-hot avec `dummy_na=True`** sur les colonnes object avant agrégation,
   puis `mean` sur les indicateurs binaires → proportion de chaque modalité
   par client (signal interprétable, ex. % de crédits actifs).
5. **Double agrégation pour `bureau_balance`** : d'abord par `SK_ID_BUREAU`,
   puis joint à `bureau`, puis agrégation finale par `SK_ID_CURR`. C'est la
   seule table à 3 niveaux (mois × crédit × client).

Toutes les fonctions retournent un DataFrame **indexé sur `SK_ID_CURR`** avec
préfixe de table (BURO_, PREV_, POS_, INSTAL_, CC_) pour éviter les collisions
de noms après merge. La fonction `merge_all` orchestre les left joins et
vérifie l'absence de duplication ou de perte de lignes.
"""

from __future__ import annotations

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _one_hot_encoder(
    df: pd.DataFrame, nan_as_category: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode toutes les colonnes object. Retourne df + nouvelles colonnes.

    `nan_as_category=True` ajoute une colonne `_nan` par variable, cohérent
    avec le pattern utilisé en 1.4 (NaN comme modalité explicite).
    Les dummies booléennes sont converties en int8 pour que `mean()` à
    l'agrégation produise une vraie proportion en float.
    """
    original_cols = list(df.columns)
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    df = pd.get_dummies(df, columns=cat_cols, dummy_na=nan_as_category)
    new_cols = [c for c in df.columns if c not in original_cols]
    # Cast bool → int8 en bloc pour ne pas fragmenter le DataFrame
    bool_cols = [c for c in new_cols if df[c].dtype == "bool"]
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype("int8")
    # .copy() défragmente : get_dummies crée beaucoup de colonnes en blocs séparés,
    # toute insertion ultérieure (features dérivées) déclencherait un PerformanceWarning.
    return df.copy(), new_cols


def _flatten_multiindex(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Aplatit les colonnes MultiIndex de `df.agg({col: [...]})` en `PREFIX_COL_AGG`."""
    df.columns = pd.Index(
        [f"{prefix}{col}_{agg.upper()}" for col, agg in df.columns.tolist()]
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. bureau + bureau_balance
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_bureau(
    bureau: pd.DataFrame, bureau_balance: pd.DataFrame
) -> pd.DataFrame:
    """Agrège `bureau` + `bureau_balance` par `SK_ID_CURR`.

    Étapes :
    1. One-hot des deux tables.
    2. `bureau_balance` agrégé par `SK_ID_BUREAU` (status mensuel → 1 ligne / crédit).
    3. Joint à `bureau` (par `SK_ID_BUREAU`).
    4. Agrégation explicite par colonne par `SK_ID_CURR`, préfixe `BURO_`.
    5. Segmentations Active/Closed : agrégations numériques séparées.
    """
    bb, bb_cat = _one_hot_encoder(bureau_balance)
    bureau, bureau_cat = _one_hot_encoder(bureau)

    # Étape 2-3 : bb agrégé par SK_ID_BUREAU, joint à bureau
    bb_aggregations: dict[str, list[str]] = {"MONTHS_BALANCE": ["min", "max", "size"]}
    for col in bb_cat:
        bb_aggregations[col] = ["mean"]
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(bb_aggregations)
    bb_agg = _flatten_multiindex(bb_agg)

    bureau = bureau.join(bb_agg, how="left", on="SK_ID_BUREAU")
    bureau.drop(columns=["SK_ID_BUREAU"], inplace=True)

    # Étape 4 : agrégation explicite (numérique + catégoriel)
    num_aggregations: dict[str, list[str]] = {
        "DAYS_CREDIT": ["min", "max", "mean", "var"],
        "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_ANNUITY": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "MONTHS_BALANCE_MIN": ["min"],
        "MONTHS_BALANCE_MAX": ["max"],
        "MONTHS_BALANCE_SIZE": ["mean", "sum"],
    }
    cat_aggregations: dict[str, list[str]] = {cat: ["mean"] for cat in bureau_cat}
    for cat in bb_cat:
        cat_aggregations[f"{cat}_MEAN"] = ["mean"]

    bureau_agg = bureau.groupby("SK_ID_CURR").agg(
        {**num_aggregations, **cat_aggregations}
    )
    bureau_agg = _flatten_multiindex(bureau_agg, prefix="BURO_")

    # Étape 5 : segmentation Active / Closed (num agg uniquement)
    active = bureau[bureau["CREDIT_ACTIVE_Active"] == 1]
    active_agg = _flatten_multiindex(
        active.groupby("SK_ID_CURR").agg(num_aggregations), prefix="ACTIVE_"
    )
    bureau_agg = bureau_agg.join(active_agg, how="left")

    closed = bureau[bureau["CREDIT_ACTIVE_Closed"] == 1]
    closed_agg = _flatten_multiindex(
        closed.groupby("SK_ID_CURR").agg(num_aggregations), prefix="CLOSED_"
    )
    bureau_agg = bureau_agg.join(closed_agg, how="left")

    return bureau_agg


# ─────────────────────────────────────────────────────────────────────────────
# 2. previous_application
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_previous_application(prev: pd.DataFrame) -> pd.DataFrame:
    """Agrège `previous_application` par `SK_ID_CURR`, segmentation Approved/Refused.

    Hypothèse : le DataFrame d'entrée a déjà subi le cleaning de 1.3
    (sentinelle `365243` remplacée par NaN sur les 5 colonnes DAYS_*).

    Feature dérivée ajoutée avant agrégation :
    - `APP_CREDIT_PERC = AMT_APPLICATION / AMT_CREDIT` : ratio demande/accordé.
      Un client à qui on accorde systématiquement moins que demandé est un
      profil à risque (cf. kernel Aguiar).
    """
    prev, cat_cols = _one_hot_encoder(prev)
    prev["APP_CREDIT_PERC"] = prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]

    num_aggregations: dict[str, list[str]] = {
        "AMT_ANNUITY": ["min", "max", "mean"],
        "AMT_APPLICATION": ["min", "max", "mean"],
        "AMT_CREDIT": ["min", "max", "mean"],
        "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
        "AMT_DOWN_PAYMENT": ["min", "max", "mean"],
        "AMT_GOODS_PRICE": ["min", "max", "mean"],
        "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
        "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
    }
    cat_aggregations: dict[str, list[str]] = {cat: ["mean"] for cat in cat_cols}

    prev_agg = prev.groupby("SK_ID_CURR").agg({**num_aggregations, **cat_aggregations})
    prev_agg = _flatten_multiindex(prev_agg, prefix="PREV_")

    # Segmentations Approved / Refused (num agg uniquement)
    approved = prev[prev["NAME_CONTRACT_STATUS_Approved"] == 1]
    approved_agg = _flatten_multiindex(
        approved.groupby("SK_ID_CURR").agg(num_aggregations), prefix="APPROVED_"
    )
    prev_agg = prev_agg.join(approved_agg, how="left")

    refused = prev[prev["NAME_CONTRACT_STATUS_Refused"] == 1]
    refused_agg = _flatten_multiindex(
        refused.groupby("SK_ID_CURR").agg(num_aggregations), prefix="REFUSED_"
    )
    prev_agg = prev_agg.join(refused_agg, how="left")

    return prev_agg


# ─────────────────────────────────────────────────────────────────────────────
# 3. POS_CASH_balance
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
    """Agrège `POS_CASH_balance` par `SK_ID_CURR`.

    `SK_DPD` (days past due) et `SK_DPD_DEF` (days past due, default-relevant)
    sont les signaux de retard les plus directs — on garde max et mean.
    """
    pos, cat_cols = _one_hot_encoder(pos)

    aggregations: dict[str, list[str]] = {
        "MONTHS_BALANCE": ["max", "mean", "size"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
    }
    for cat in cat_cols:
        aggregations[cat] = ["mean"]

    pos_agg = pos.groupby("SK_ID_CURR").agg(aggregations)
    pos_agg = _flatten_multiindex(pos_agg, prefix="POS_")
    pos_agg["POS_COUNT"] = pos.groupby("SK_ID_CURR").size()
    return pos_agg


# ─────────────────────────────────────────────────────────────────────────────
# 4. installments_payments
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_installments(inst: pd.DataFrame) -> pd.DataFrame:
    """Agrège `installments_payments` par `SK_ID_CURR` avec 4 features dérivées.

    Features dérivées (ligne-à-ligne, avant agrégation — pattern Aguiar) :
    - `PAYMENT_PERC = AMT_PAYMENT / AMT_INSTALMENT` : taux de paiement.
    - `PAYMENT_DIFF = AMT_INSTALMENT - AMT_PAYMENT` : écart en valeur absolue.
    - `DPD = max(0, DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT)` : jours de retard.
    - `DBD = max(0, DAYS_INSTALMENT - DAYS_ENTRY_PAYMENT)` : jours d'avance.

    Ces 4 features sont les plus directement liées au défaut (un client qui
    paie en retard ou moins que dû est à risque).
    """
    inst, cat_cols = _one_hot_encoder(inst)

    inst["PAYMENT_PERC"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"]
    inst["PAYMENT_DIFF"] = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]
    inst["DPD"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["DBD"] = (inst["DAYS_INSTALMENT"] - inst["DAYS_ENTRY_PAYMENT"]).clip(lower=0)

    aggregations: dict[str, list[str]] = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "DPD": ["max", "mean", "sum"],
        "DBD": ["max", "mean", "sum"],
        "PAYMENT_PERC": ["max", "mean", "sum", "var"],
        "PAYMENT_DIFF": ["max", "mean", "sum", "var"],
        "AMT_INSTALMENT": ["max", "mean", "sum"],
        "AMT_PAYMENT": ["min", "max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["max", "mean", "sum"],
    }
    for cat in cat_cols:
        aggregations[cat] = ["mean"]

    inst_agg = inst.groupby("SK_ID_CURR").agg(aggregations)
    inst_agg = _flatten_multiindex(inst_agg, prefix="INSTAL_")
    inst_agg["INSTAL_COUNT"] = inst.groupby("SK_ID_CURR").size()
    return inst_agg


# ─────────────────────────────────────────────────────────────────────────────
# 5. credit_card_balance
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_credit_card(cc: pd.DataFrame) -> pd.DataFrame:
    """Agrège `credit_card_balance` par `SK_ID_CURR`.

    Agrégation **générique** sur toutes les colonnes (pas d'a priori métier
    fort sur les statistiques les plus prédictives, on prend tout :
    min/max/mean/sum/var). `SK_ID_PREV` est dropé car non informatif après agg.
    """
    cc, _ = _one_hot_encoder(cc)
    cc.drop(columns=["SK_ID_PREV"], inplace=True)

    cc_agg = cc.groupby("SK_ID_CURR").agg(["min", "max", "mean", "sum", "var"])
    cc_agg = _flatten_multiindex(cc_agg, prefix="CC_")
    cc_agg["CC_COUNT"] = cc.groupby("SK_ID_CURR").size()
    return cc_agg


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────


def merge_all(
    app: pd.DataFrame,
    bureau_agg: pd.DataFrame | None = None,
    prev_agg: pd.DataFrame | None = None,
    pos_agg: pd.DataFrame | None = None,
    inst_agg: pd.DataFrame | None = None,
    cc_agg: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Joint chaque agrégation à `app` (left join sur `SK_ID_CURR`).

    Vérifie l'absence de duplication après chaque join (un agrégat doit avoir
    `SK_ID_CURR` unique en index, sinon le merge multiplie les lignes).
    Retourne le DataFrame fusionné et un rapport de couverture par source
    (% de clients avec au moins une valeur non-NaN dans l'agrégation).
    """
    n_app = len(app)
    report: dict = {"n_app_initial": n_app, "coverage_pct": {}}
    sources = [
        ("bureau", bureau_agg),
        ("prev", prev_agg),
        ("pos", pos_agg),
        ("inst", inst_agg),
        ("cc", cc_agg),
    ]

    merged = app.copy()
    for name, agg_df in sources:
        if agg_df is None:
            continue
        merged = merged.merge(agg_df, how="left", on="SK_ID_CURR")
        if len(merged) != n_app:
            raise ValueError(
                f"Duplication détectée après merge '{name}' : {n_app} → {len(merged)} lignes. "
                "L'agrégation doit avoir SK_ID_CURR unique en index."
            )
        first_col = agg_df.columns[0]
        coverage = merged[first_col].notna().mean()
        report["coverage_pct"][name] = round(float(coverage) * 100, 2)

    report["n_app_final"] = len(merged)
    report["n_cols_final"] = merged.shape[1]
    return merged, report
