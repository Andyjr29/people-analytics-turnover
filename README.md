**Dashboard en ligne : https://people-analytics-turnover-by-msja.streamlit.app/**

[![Application Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://people-analytics-turnover-by-msja.streamlit.app/)

# People Analytics : prédiction du turnover

Repérer les risques de départ volontaire, les expliquer (SHAP) et simuler des actions RH.
Démonstration sur données fictives : aucune décision individuelle ne doit en découler.

## Résultats
| Indicateur | Résultat | Objectif |
|---|---|---|
| ROC-AUC test | 0,800 (IC95 0,721 à 0,874) | > 0,85 : **non atteint** |
| ROC-AUC validation croisée | 0,843 | |
| Rappel / précision | 62% / 44% | |
| Seuil coût-sensible (score) | 0,22 | |
| Gain net simulé / an (1 000 salariés) | 980 812 € | |
| Turnover simulé | 20,4 % | 18 % : **non atteint** |

Détails : [synthèse exécutive](reports/executive_summary.md).

## Architecture
```mermaid
flowchart LR
    A[IBM HR · Kaggle] --> B[Stats · Polars, DuckDB]
    G[Adzuna ou grille simulée] --> C[Features]
    B --> C --> D[Pipeline scikit-learn] --> E[SHAP · équité] --> F[Streamlit]
```

```text
app/         app.py, simulator.py, requirements.txt
src/         benchmark.py, features.py, modeling.py, explain.py, optimize.py, report.py
tests/       tests pytest
notebooks/   01 à 07
reports/     métriques, audit, plan d'action
data/        non versionné
```

## Exécution sur Colab
Secrets : `GITHUB_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` ; optionnels : `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`.
Exécuter les notebooks `01` à `07` dans l'ordre (*Exécution > Tout exécuter*).

## Exécution locale
```bash
git clone https://github.com/Andyjr29/people-analytics-turnover.git
cd people-analytics-turnover
pip install -r app/requirements.txt pytest ruff
ruff check .
pytest -q tests app
streamlit run app/app.py
```

## Streamlit Community Cloud
Fichier principal `app/app.py`. Secrets : `KAGGLE_USERNAME`, `KAGGLE_KEY` (sinon, déposer le CSV dans l'app).

## Reproductibilité
- [ ] Python 3.11 ou plus, dépendances installées
- [ ] Dataset `pavansubhasht/ibm-hr-analytics-attrition-dataset` (1 470 lignes)
- [ ] Graine 42, split stratifié 80/20, validation croisée à 5 plis
- [ ] `ruff check .` et `pytest` passent
- [ ] ROC-AUC de `reports/metrics_summary.json` reproduit à 0,005 près

Les versions de dépendances ne sont que minorées : de petits écarts restent possibles.

## Limites, RGPD et équité
- Dataset IBM HR **fictif**, sans dates : la détection à 3 mois n'est pas validée.
- Benchmark salarial : grille de salaires **fictive**.
- Associations observées, sans preuve causale ; le levier mobilité n'est pas exploitable.
- Équité, écarts de détection (TPR) entre groupes : Gender 0,02, Age 0,45, MaritalStatus 0,26.
- `Age`, `Gender`, `MaritalStatus` exclus du modèle, mais des proxies subsistent.
- RGPD avant données réelles : base légale, information des salariés, AIPD, accès restreint, décision humaine, audit périodique.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT

 Le dataset reste soumis aux conditions de sa page Kaggle.

