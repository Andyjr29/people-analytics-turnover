"""SHAP (global et local) et métriques d'équité."""
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def shap_by_feature(pipeline: Pipeline, X_background: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Valeurs SHAP de la classe 'départ', re-agrégées par variable d'origine."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    if "features" in pipeline.named_steps:
        step = pipeline.named_steps["features"]
        X, X_background = step.transform(X), step.transform(X_background)
    Z, background = prep.transform(X), prep.transform(X_background)
    if hasattr(model, "coef_"):
        values = shap.LinearExplainer(model, background).shap_values(Z)
    else:
        values = shap.TreeExplainer(model).shap_values(Z)
    if isinstance(values, list):  # anciennes versions de SHAP
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    sources: list[str] = []
    for name, transformer, columns in prep.transformers_:
        if name == "num":
            sources += list(columns)
        elif name == "cat":
            encoder = transformer.named_steps["onehot"]
            for column, levels in zip(columns, encoder.categories_):
                sources += [column] * len(levels)
    frame = pd.DataFrame(values, index=X.index, columns=sources)
    return frame.T.groupby(level=0).sum().T


def global_importance(shap_values: pd.DataFrame) -> pd.Series:
    return shap_values.abs().mean().sort_values(ascending=False)


def top_risk_profiles(shap_values: pd.DataFrame, X: pd.DataFrame, proba, n: int = 5, k: int = 3) -> pd.DataFrame:
    """Pour les n scores les plus élevés : les k facteurs qui augmentent le plus le score."""
    scores = pd.Series(proba, index=X.index)
    rows = []
    for idx, score in scores.nlargest(n).items():
        drivers = shap_values.loc[idx].nlargest(k)
        rows.append({"ligne": idx, "score": round(float(score), 3), "facteurs": " | ".join(
            f"{name}={X.loc[idx, name]} ({value:+.2f})" for name, value in drivers.items() if value > 0)})
    return pd.DataFrame(rows)


def fairness_report(y_true, proba, sensitive: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Taux de signalement, TPR, FPR et écarts par groupe (Age découpé en tranches)."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(proba) >= threshold
    groups = sensitive.copy()
    if "Age" in groups:
        groups["Age"] = pd.cut(groups["Age"], [0, 29, 39, 49, 120], labels=["18-29", "30-39", "40-49", "50+"])
    rows = []
    for variable in groups.columns:
        values = groups[variable].astype(str).to_numpy()
        for group in np.unique(values):
            mask = values == group
            rows.append({
                "variable": variable, "groupe": group, "n": int(mask.sum()), "departs": int(y[mask].sum()),
                "selection_rate": float(pred[mask].mean()),
                "tpr": float(pred[mask & y].mean()) if (mask & y).any() else np.nan,
                "fpr": float(pred[mask & ~y].mean()) if (mask & ~y).any() else np.nan,
            })
    report = pd.DataFrame(rows)
    by = report.groupby("variable")
    report["dp_diff"] = by["selection_rate"].transform("max") - by["selection_rate"].transform("min")
    report["dp_ratio"] = by["selection_rate"].transform("min") / by["selection_rate"].transform("max")
    report["tpr_gap"] = by["tpr"].transform("max") - by["tpr"].transform("min")
    return report
