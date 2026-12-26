# ruff: noqa: E402
"""Dashboard RH : risque d'attrition, explications, what-if et équité."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st
from simulator import apply_actions, prepare, to_probability

from src.explain import shap_by_feature
from src.modeling import build_pipeline, candidate_models, split_data
from src.optimize import calibrated, engineer, load_model

DATA_PATH = ROOT / "data" / "hr_enriched.parquet"
METRICS_PATH = ROOT / "reports" / "metrics_summary.json"
CSV_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"

st.set_page_config(page_title="Turnover RH", layout="wide")


@st.cache_data(show_spinner="Téléchargement Kaggle…")
def from_kaggle(username: str, key: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as folder:
        env = os.environ | {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
        subprocess.run(["kaggle", "datasets", "download", "-d", "pavansubhasht/ibm-hr-analytics-attrition-dataset",
                        "-p", folder, "--unzip"], check=True, env=env, capture_output=True)
        return prepare(pl.read_csv(Path(folder) / CSV_NAME, infer_schema_length=None)).to_pandas()


def load_data() -> pd.DataFrame | None:
    """Fichier local, sinon Kaggle (st.secrets), sinon dépôt manuel."""
    if DATA_PATH.exists():
        return pl.read_parquet(DATA_PATH).to_pandas()
    try:
        return from_kaggle(st.secrets["KAGGLE_USERNAME"], st.secrets["KAGGLE_KEY"])
    except Exception as error:  # secrets absents ou téléchargement impossible
        st.info(f"Chargement automatique indisponible ({type(error).__name__}).")
    upload = st.file_uploader("CSV IBM HR ou hr_enriched.parquet", type=["csv", "parquet"])
    if upload is None:
        return None
    frame = pl.read_parquet(upload) if upload.name.endswith(".parquet") else pl.read_csv(upload, infer_schema_length=None)
    return prepare(frame).to_pandas()


@st.cache_resource(show_spinner="Entraînement du modèle…")
def train(data: pd.DataFrame, name: str):
    X_train, X_test, y_train, _ = split_data(data)
    model = build_pipeline(candidate_models()[name], X_train).fit(X_train, y_train)
    X = pd.concat([X_train, X_test]).sort_index()
    return model, X_train, X


if not METRICS_PATH.exists():
    st.error("reports/metrics_summary.json absent : exécuter l'étape 4.")
    st.stop()
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
if metrics["selected_model"] != "logistic_regression":
    st.error("La conversion en probabilité suppose une régression logistique.")
    st.stop()

st.title("Risque de départ volontaire")
st.caption("Démonstration sur le dataset fictif IBM HR : ne pas utiliser pour décider du sort d'une personne.")
data = load_data()
if data is None:
    st.stop()

model, X_train, X = st.cache_resource(load_model)(data, metrics)
calibration = metrics.get("calibration")
def as_probability(s):
    return calibrated(s, calibration, turnover) if calibration else to_probability(s, turnover)
scenario, assumptions = metrics["scenario"], metrics["scenario"]["assumptions"]
turnover, cost, threshold = assumptions["turnover_rate"], assumptions["departure_cost"], metrics["threshold"]
score = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
proba = pd.Series(as_probability(score), index=X.index)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Turnover actuel", f"{turnover:.0%}")
k2.metric("Coût des départs / an (1 000 sal.)", f"{assumptions['headcount'] * turnover * cost / 1e6:.1f} M€")
k3.metric("Gain net simulé / an", f"{scenario['net_gain_eur'] / 1e6:.2f} M€", help="50 k€ par départ évité ; hypothèses étape 4")
k4.metric("ROC-AUC (test)", f"{metrics['test']['roc_auc']:.3f}")
k5.metric("Seuil (score)", f"{threshold:.2f}")
if not metrics["target_roc_auc_met"]:
    st.warning("Objectif ROC-AUC > 0,85 non atteint : modèle à traiter comme une aide au repérage.")

tab_risk, tab_sim, tab_ethics = st.tabs(["Vue Risque", "Simulateur what-if", "Éthique / RGPD"])

with tab_risk:
    c1, c2, c3 = st.columns(3)
    departments = c1.multiselect("Département", sorted(data["Department"].unique()))
    roles = c2.multiselect("Rôle", sorted(data["JobRole"].unique()))
    minimum = c3.slider("Score minimal", 0.0, 1.0, float(threshold), 0.01)
    mask = score >= minimum
    if departments:
        mask &= data["Department"].isin(departments)
    if roles:
        mask &= data["JobRole"].isin(roles)
    table = data.loc[mask, ["Department", "JobRole", "OverTime", "YearsAtCompany", "MonthlyIncome"]].assign(
        score=score[mask].round(3), proba_estimee=proba[mask].round(3)
    ).sort_values("score", ascending=False).rename_axis("profil")
    st.caption(f"{len(table)} profils. Les lignes ayant servi à l'entraînement ont des scores légèrement optimistes.")
    st.dataframe(table, width="stretch")
    if table.empty:
        st.info("Aucun profil avec ces filtres.")
    else:
        selected = st.selectbox("Expliquer le profil", table.index)
        contributions = shap_by_feature(model, X_train, X.loc[[selected]]).iloc[0]
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(10)[::-1]
        row = engineer(X.loc[[selected]], metrics.get("model", {}).get("variant", "base")).iloc[0]
        labels = [f"{name} = {row[name]}" for name in top.index]
        fig = px.bar(x=top.values, y=labels, orientation="h", title="SHAP local (log-odds, non causal)",
                     labels={"x": "Contribution au score", "y": ""})
        st.plotly_chart(fig, width="stretch")

with tab_sim:
    scope = st.radio("Portée", ["Un profil", "Tous les profils au-dessus du seuil"], horizontal=True)
    if scope == "Un profil":
        ids = score.sort_values(ascending=False).index
        ids = pd.Index([st.selectbox("Profil", ids, key="sim_profile")])
    else:
        ids = score[score >= threshold].index
    c1, c2 = st.columns(2)
    no_overtime = c1.checkbox("Supprimer les heures supplémentaires")
    promotion = c1.checkbox("Promotion (délai depuis la dernière remis à 0)")
    salary_pct = c2.slider("Augmentation salariale (%)", 0, 30, 0)
    mobility = c2.checkbox("Mobilité interne (ancienneté au poste remise à 0)")
    action_cost = st.number_input("Coût des actions hors salaire, par profil modifié (€)", 0, 100_000,
                                  int(assumptions["action_cost"]), 500)

    base = data.loc[ids]
    changed = apply_actions(base, salary_pct=salary_pct, no_overtime=no_overtime,
                            promotion=promotion, mobility=mobility)
    new_score = model.predict_proba(changed[X.columns])[:, 1]
    new_proba = as_probability(new_score)
    delta = proba.loc[ids].to_numpy() - new_proba
    modified = (changed[X.columns] != base[X.columns]).any(axis=1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilité moyenne estimée", f"{new_proba.mean():.1%}",
              f"{(new_proba.mean() - proba.loc[ids].mean()) * 100:+.1f} pts", delta_color="inverse")
    m2.metric("Profils modifiés", int(modified.sum()))
    ratio = changed["salary_to_market_ratio"].mean()
    m3.metric("Salaire / marché (moyen)", f"{ratio:.2f}", help=f"Source : {data['market_source'].iloc[0]}")

    if mobility or (salary_pct and not metrics.get("salary_monotone", False)):
        st.error("Salaire et mobilité : réponse du modèle non fiable (elle peut augmenter le risque). "
                 "Aucun gain n'est calculé ; tester ces leviers par une expérimentation RH.")
    else:
        gain = float(delta.sum()) * cost - int(modified.sum()) * action_cost
        st.metric("Gain net estimé (association, non causal)", f"{gain:,.0f} €".replace(",", " "))

with tab_ethics:
    st.markdown("`Gender`, `Age` et `MaritalStatus` sont exclus du modèle, mais des variables proches "
                "(ancienneté, salaire) peuvent les reconstituer.")
    split = st.radio("Échantillon", ["cv_train", "test"], horizontal=True)
    fairness = pd.DataFrame(metrics["fairness"][split])
    st.plotly_chart(px.bar(fairness, x="groupe", y=["selection_rate", "tpr", "fpr"], barmode="group",
                           facet_col="variable").update_xaxes(matches=None), width="stretch")
    st.dataframe(fairness.groupby("variable")[["dp_diff", "dp_ratio", "tpr_gap"]].first().round(3), width="stretch")
    st.dataframe(fairness[["variable", "groupe", "n", "departs", "selection_rate", "tpr", "fpr"]].round(3),
                 width="stretch", hide_index=True)
    st.markdown("**Avant tout usage sur des données réelles** : base légale et information des salariés, analyse "
                "d'impact (AIPD), accès restreint aux scores, décision humaine, audit d'équité périodique.")
