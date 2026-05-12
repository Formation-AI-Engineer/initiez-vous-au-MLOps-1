"""Features domaine sur `application_train` / `application_test` (tâche 1.6).

Ces features sont calculées **ligne-à-ligne** sur la table principale (1 ligne =
1 client), donc directement applicables au DataFrame mergé issu de 1.5. Les
features ligne-à-ligne sur tables longitudinales (`PAYMENT_PERC`, `DPD`,
`APP_CREDIT_PERC`, etc.) sont déjà dans `src/preprocessing/fusion.py` car
elles devaient être créées avant agrégation.

Référence : union des features proposées par les kernels Aguiar et Koehrsen
(cf. `docs/analyse_kernels_kaggle.md`). Les doublons (mêmes ratios sous noms
différents : `INCOME_CREDIT_PERC` vs `CREDIT_INCOME_PERCENT`, `PAYMENT_RATE` vs
`CREDIT_TERM`) sont dédupliqués — on garde la nomenclature Koehrsen, plus
explicite côté numérateur/dénominateur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Liste des features ajoutées (utile pour le reporting / tests / colonnes
# attendues à l'inférence en étape 4). L'ordre suit la documentation.
DOMAIN_FEATURES: list[str] = [
    "CREDIT_INCOME_PERCENT",
    "ANNUITY_INCOME_PERCENT",
    "CREDIT_TERM",
    "DAYS_EMPLOYED_PERCENT",
    "INCOME_PER_PERSON",
]


def add_application_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute 5 ratios métier au DataFrame `application_*` (mergé ou non).

    Le DataFrame d'entrée doit contenir les colonnes brutes utilisées au
    numérateur/dénominateur. Aucune copie en place : on retourne un nouveau
    DataFrame pour rester compatible avec un usage type pipeline.

    Justifications métier :

    | Feature | Formule | Intuition |
    |---------|---------|-----------|
    | `CREDIT_INCOME_PERCENT` | `AMT_CREDIT / AMT_INCOME_TOTAL` | Endettement : un crédit représentant 10× le revenu annuel est plus risqué qu'à 2×. |
    | `ANNUITY_INCOME_PERCENT` | `AMT_ANNUITY / AMT_INCOME_TOTAL` | Charge mensuelle relative — proxy direct du taux d'effort. |
    | `CREDIT_TERM` | `AMT_ANNUITY / AMT_CREDIT` | Inverse de la durée (≈ 1 / nb_mensualités). Court terme → annuité élevée. |
    | `DAYS_EMPLOYED_PERCENT` | `DAYS_EMPLOYED / DAYS_BIRTH` | Part de la vie passée en emploi (deux négatifs → positif). Stabilité pro. |
    | `INCOME_PER_PERSON` | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` | Revenu par tête : 50 k€ avec 1 personne ≠ 50 k€ avec 5. |

    `DAYS_EMPLOYED` a été nettoyé en 1.3 (sentinelle 365243 → NaN + flag
    `DAYS_EMPLOYED_ANOM`). Le NaN se propage proprement dans le ratio :
    `DAYS_EMPLOYED_PERCENT` sera NaN pour les ~55k lignes flaguées, ce qui
    est l'effet recherché (l'info est portée par le flag, pas par un faux
    ratio).
    """
    out = df.copy()
    out["CREDIT_INCOME_PERCENT"] = out["AMT_CREDIT"] / out["AMT_INCOME_TOTAL"]
    out["ANNUITY_INCOME_PERCENT"] = out["AMT_ANNUITY"] / out["AMT_INCOME_TOTAL"]
    out["CREDIT_TERM"] = out["AMT_ANNUITY"] / out["AMT_CREDIT"]
    out["DAYS_EMPLOYED_PERCENT"] = out["DAYS_EMPLOYED"] / out["DAYS_BIRTH"]
    out["INCOME_PER_PERSON"] = out["AMT_INCOME_TOTAL"] / out["CNT_FAM_MEMBERS"]

    # Remplacer ±inf par NaN au cas où un dénominateur serait à 0 (peu probable
    # sur ce dataset : AMT_CREDIT, AMT_INCOME_TOTAL, CNT_FAM_MEMBERS, DAYS_BIRTH
    # sont strictement positifs/négatifs par construction). Garder NaN plutôt
    # qu'inf pour ne pas casser les modèles linéaires en aval.
    out[DOMAIN_FEATURES] = out[DOMAIN_FEATURES].replace([np.inf, -np.inf], np.nan)
    return out
