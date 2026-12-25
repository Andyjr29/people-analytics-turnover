"""Pipelines d'attrition : split, validation croisée, métriques et seuil coût."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "Attrition"
SENSITIVE = ["Age", "Gender", "MaritalStatus"]
# market_salary est constant par JobRole : redondant
EXCLUDED = [TARGET, *SENSITIVE, "market_source", "market_salary"]


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Retourne (X_train, X_test, y_train, y_test), stratifiés ; variables sensibles exclues."""
    X = df.drop(columns=[c for c in EXCLUDED if c in df.columns])
    y = (df[TARGET] == "Yes").astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def build_pipeline(model, X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=200, max_leaf_nodes=15, min_samples_leaf=30,
            class_weight="balanced", random_state=SEED),
    }


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "flagged_rate": float(pred.mean()),
    }


def cross_validate_model(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5):
    """Probabilités hors échantillon et métriques moyennes par fold."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(pipeline), X, y, cv=folds, method="predict_proba")[:, 1]
    scores = pd.DataFrame([classification_metrics(y.iloc[idx], oof[idx]) for _, idx in folds.split(X, y)])
    return oof, {"mean": scores.mean().to_dict(), "std": scores.std().to_dict()}


def net_benefit(y_true, proba, threshold: float, *, turnover_rate: float = 0.25, departure_cost: float = 50_000,
                action_cost: float = 5_000, success_rate: float = 0.30, headcount: int = 1000) -> float:
    """Gain net annuel simulé, prévalence ramenée au taux de l'entreprise."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(proba) >= threshold
    tpr, fpr = flagged[y].mean(), flagged[~y].mean()
    saved = headcount * turnover_rate * tpr * success_rate
    actions = headcount * (turnover_rate * tpr + (1 - turnover_rate) * fpr)
    return float(saved * departure_cost - actions * action_cost)


def optimize_threshold(y_true, proba, **costs) -> tuple[float, float]:
    """Seuil maximisant le gain net (à calculer sur des prédictions hors échantillon du train)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    gains = [net_benefit(y_true, proba, t, **costs) for t in grid]
    best = int(np.argmax(gains))
    return float(grid[best]), float(gains[best])


def bootstrap_auc_ci(y_true, proba, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y_true), np.asarray(proba)
    scores = []
    while len(scores) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            scores.append(roc_auc_score(y[idx], p[idx]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)
