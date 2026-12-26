"""Génère la synthèse exécutive et le README à partir des métriques."""
import csv
import json
from pathlib import Path

APP_URL = "https://people-analytics-turnover-by-msja.streamlit.app/"

def _fr(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def key_figures(m: dict) -> dict:
    scenario, costs = m["scenario"], m["scenario"]["assumptions"]
    gaps = {row["variable"]: row["tpr_gap"] for row in m["fairness"]["cv_train"]}
    return {
        "auc": m["test"]["roc_auc"], "ci": m["test"]["roc_auc_ci95"],
        "cv": m["cv"][m["selected_model"]]["mean"]["roc_auc"], "recall": m["test"]["recall"],
        "precision": m["test"]["precision"], "threshold": m["threshold"], "gain": scenario["net_gain_eur"],
        "after": scenario["turnover_after_pct"], "costs": costs, "gaps": gaps,
        "goal_auc": m["test"]["roc_auc"] > 0.85, "goal_turnover": scenario["turnover_after_pct"] <= 18,
        "market": m["data"]["market_source"],
    }


def results_table(k: dict) -> str:
    status = lambda ok: "atteint" if ok else "**non atteint**"  # noqa: E731
    return "\n".join([
        "| Indicateur | Résultat | Objectif |", "|---|---|---|",
        f"| ROC-AUC test | {_fr(k['auc'], 3)} (IC95 {_fr(k['ci'][0], 3)} à {_fr(k['ci'][1], 3)}) "
        f"| > 0,85 : {status(k['goal_auc'])} |",
        f"| ROC-AUC validation croisée | {_fr(k['cv'], 3)} | |",
        f"| Rappel / précision | {k['recall']:.0%} / {k['precision']:.0%} | |",
        f"| Seuil coût-sensible (score) | {_fr(k['threshold'], 2)} | |",
        f"| Gain net simulé / an (1 000 salariés) | {_fr(k['gain'])} € | |",
        f"| Turnover simulé | {_fr(k['after'], 1)} % | 18 % : {status(k['goal_turnover'])} |",
    ])


def limits(k: dict) -> str:
    gaps = ", ".join(f"{name} {_fr(gap, 2)}" for name, gap in k["gaps"].items())
    market = "grille de salaires **fictive**" if k["market"] == "mock" else f"offres d'emploi ({k['market']})"
    return "\n".join([
        "- Dataset IBM HR **fictif**, sans dates : la détection à 3 mois n'est pas validée.",
        f"- Benchmark salarial : {market}.",
        "- Associations observées, sans preuve causale ; le levier mobilité n'est pas exploitable.",
        f"- Équité, écarts de détection (TPR) entre groupes : {gaps}.",
        "- `Age`, `Gender`, `MaritalStatus` exclus du modèle, mais des proxies subsistent.",
        "- RGPD avant données réelles : base légale, information des salariés, AIPD, accès restreint, "
        "décision humaine, audit périodique.",
    ])


def action_plan(levers: list[dict]) -> str:
    rows = ["| Levier | Personnes / 1 000 | Départs évités (estim.) | Solde | Décision |", "|---|---|---|---|---|"]
    for lever in levers:
        balance = float(lever["solde_EUR"])
        rows.append(f"| {lever['levier']} | {lever['personnes']} | {_fr(float(lever['departs_evites']), 1)} "
                    f"| {_fr(balance)} € | {'Piloter' if balance > 0 else 'Ne pas généraliser'} |")
    return "\n".join(rows) + (
        "\n\nSolde hors coût d'organisation. Mois 1 : grille salariale et données internes, groupes témoins. "
        "Mois 2 : pilotes. Mois 3 : revue d'équité et premiers indicateurs ; turnover à suivre à 6 et 12 mois."
    )


def executive_summary(k: dict, levers: list[dict]) -> str:
    c = k["costs"]
    return f"""# Synthèse exécutive : prévention du turnover

## Résultats
{results_table(k)}

Hypothèses : turnover {c['turnover_rate']:.0%}, {_fr(c['departure_cost'])} € par départ, action à \
{_fr(c['action_cost'])} €, {c['success_rate']:.0%} de succès (à valider avec les RH).

## Plan d'action à 3 mois
{action_plan(levers)}

## Limites, RGPD et équité
{limits(k)}
"""


def readme(k: dict) -> str:
    return f"""**Dashboard en ligne : {APP_URL}**

[![Application Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://people-analytics-turnover-by-msja.streamlit.app/)

# People Analytics : prédiction du turnover

Repérer les risques de départ volontaire, les expliquer (SHAP) et simuler des actions RH.
Démonstration sur données fictives : aucune décision individuelle ne doit en découler.

## Résultats
{results_table(k)}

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
{limits(k)}

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT

 Le dataset reste soumis aux conditions de sa page Kaggle.

"""


def build(root: Path = Path(".")) -> None:
    metrics = json.loads((root / "reports/metrics_summary.json").read_text(encoding="utf-8"))
    with (root / "reports/06_leviers.csv").open(encoding="utf-8") as file:
        levers = list(csv.DictReader(file))
    figures = key_figures(metrics)
    (root / "reports/executive_summary.md").write_text(executive_summary(figures, levers), encoding="utf-8")
    (root / "README.md").write_text(readme(figures), encoding="utf-8")
