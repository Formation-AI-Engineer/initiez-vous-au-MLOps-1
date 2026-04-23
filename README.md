# Élaborez un modèle de scoring crédit — "Prêt à dépenser"

Projet 6 du parcours AI Engineer OpenClassrooms — *Initiez-vous au MLOps (partie 1/2)*.
Classification binaire (défaut de paiement) sur le dataset **Home Credit Default Risk**, avec mise en œuvre d'une démarche **MLOps** via **MLflow** (tracking, model registry, serving).

## Prérequis

- Python 3.10 – 3.12
- Git
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
git clone <url-du-repo>
cd "Projet 6"
uv sync
```

## Données

Télécharger manuellement la compétition **Home Credit Default Risk** depuis Kaggle et placer les CSV dans `data/` :
<https://www.kaggle.com/competitions/home-credit-default-risk/data>

## Utilisation

```bash
uv run jupyter notebook       # exploration / modélisation
uv run mlflow ui              # UI de tracking (http://localhost:5000)
```

## Structure du projet

```
├── data/               # Dataset Home Credit (non versionné)
├── docs/               # Fiche de tâches, contexte, conventions, notes techniques
├── notebook/           # Notebooks Jupyter (EDA, feature engineering, modélisation)
├── src/                # Modules Python réutilisables (inspection, preprocessing, modeling)
├── mlruns/             # Artefacts MLflow (non versionné)
├── .env.example        # Template des variables d'environnement
├── pyproject.toml      # Config projet et dépendances
└── README.md
```

## Données

| Fichier | Niveau | Description |
|---------|--------|-------------|
| `application_train.csv` | 1 / client | Table principale avec cible `TARGET` (0 = OK, 1 = défaut) |
| `application_test.csv` | 1 / client | Idem sans cible (test Kaggle) |
| `bureau.csv` | N / client | Historique chez d'autres institutions |
| `bureau_balance.csv` | M / crédit bureau | Balance mensuelle des crédits Bureau |
| `previous_application.csv` | N / client | Anciennes demandes Home Credit |
| `POS_CASH_balance.csv` | M / prêt | Balance mensuelle POS/cash |
| `credit_card_balance.csv` | M / carte | Balance mensuelle des cartes |
| `installments_payments.csv` | N / prêt | Historique des échéances |

Joinures via `SK_ID_CURR` (client), `SK_ID_BUREAU`, `SK_ID_PREV`.

## Enjeux métier

- **Classes très déséquilibrées** : ~8 % de défauts → stratification + pondération obligatoires.
- **Coût asymétrique** : `FN = 10 × FP`. Un **score métier** custom pilote l'optimisation du modèle **et** du seuil de décision.
- **Interprétabilité** : SHAP requis (global + local) pour un chargé d'études.
- **MLOps** : MLflow tracking + registry + serving.

Voir [`docs/contexte_general.md`](docs/contexte_general.md) et [`docs/fiche_taches_projet6.md`](docs/fiche_taches_projet6.md) pour le détail, et [`docs/conventions.md`](docs/conventions.md) pour l'organisation du code (notebooks vs `src/`).
