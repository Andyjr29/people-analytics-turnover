"""Variantes de variables, modèles contraints, calibration et chargement du modèle retenu."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.modeling import SEED, build_pipeline, candidate_models, split_data


def engineer(X: pd.DataFrame, variant: str = "base") -> pd.DataFrame:
    """'compact' : une seule variable salariale ; 'enriched' : compact + interactions."""
    out = X.copy()
    if variant == "base":
        return out
    out = out.drop(columns=["MonthlyIncome", "income_per_year_exp"])
    if variant == "enriched":
        overtime = (out["OverTime"] == "Yes").astype(int)
        out["overtime_low_env"] = overtime * (5 - out["EnvironmentSatisfaction"])
        out["overtime_junior"] = overtime * (out["JobLevel"] == 1).astype(int)
        out["new_joiner"] = (out["YearsAtCompany"] <= 2).astype(int)
        out["satisfaction_mean"] = out[["JobSatisfaction", "EnvironmentSatisfaction",
                                        "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis=1)
        out["companies_per_year"] = out["NumCompaniesWorked"] / (out["TotalWorkingYears"] + 1)
        out["role_tenure_ratio"] = out["YearsInCurrentRole"] / (out["YearsAtCompany"] + 1)
    return out


def make_model(kind: str, X: pd.DataFrame, variant: str, params: dict | None = None) -> Pipeline:
    if kind == "logistic_regression":
        model = LogisticRegression(max_iter=5000)
    elif kind == "random_forest":
        model = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    else:
        model = HistGradientBoostingClassifier(random_state=SEED)
        if variant != "base":  # le score ne peut pas monter quand le salaire monte
            model.set_params(monotonic_cst={"num__salary_to_market_ratio": -1})
    pipe = build_pipeline(model, engineer(X, variant))
    pipe.named_steps["prep"].set_output(transform="pandas")
    steps = [("features", FunctionTransformer(engineer, kw_args={"variant": variant})), *pipe.steps]
    return Pipeline(steps).set_params(**(params or {}))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(y, oof: np.ndarray) -> dict[str, float]:
    """Calibration de Platt apprise sur les scores hors échantillon."""
    model = LogisticRegression(C=1e6).fit(logit(oof).reshape(-1, 1), y)
    return {"a": float(model.coef_[0, 0]), "b": float(model.intercept_[0]), "train_prevalence": float(np.mean(y))}


def calibrated(score, calibration: dict, target: float | None = None) -> np.ndarray:
    """Probabilité calibrée, éventuellement ramenée à la prévalence cible."""
    z = calibration["a"] * logit(score) + calibration["b"]
    if target is not None:
        z += logit(target) - logit(calibration["train_prevalence"])
    return 1 / (1 + np.exp(-z))


def load_model(data: pd.DataFrame, metrics: dict):
    """(modèle entraîné, X_train, X) selon la configuration enregistrée dans les métriques."""
    X_train, X_test, y_train, _ = split_data(data)
    config = metrics.get("model")
    if config:
        model = make_model(config["kind"], X_train, config["variant"], config["params"])
    else:
        model = build_pipeline(candidate_models()[metrics["selected_model"]], X_train)
    return model.fit(X_train, y_train), X_train, pd.concat([X_train, X_test]).sort_index()
