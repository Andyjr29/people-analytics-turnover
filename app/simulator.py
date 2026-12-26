"""Logique du dashboard : préparation des données et scénarios what-if."""
import numpy as np
import pandas as pd
import polars as pl

from src.benchmark import market_salaries
from src.features import add_features

# Leviers dont la réponse du modèle est incohérente (variables corrélées, effet de l'ancienneté)
UNRELIABLE = ("salary_pct", "mobility")


def prepare(raw: pl.DataFrame) -> pl.DataFrame:
    """CSV IBM brut -> jeu enrichi (mêmes règles que les étapes 2 et 3)."""
    if "salary_to_market_ratio" in raw.columns:
        return raw
    drop = [c for c in raw.columns if raw[c].n_unique() == 1] + ["EmployeeNumber"]
    clean = raw.drop([c for c in drop if c in raw.columns])
    market, source = market_salaries(sorted(clean["JobRole"].unique().to_list()))
    return add_features(clean, market).with_columns(pl.lit(source).alias("market_source"))


def apply_actions(df: pd.DataFrame, *, salary_pct: float = 0, no_overtime: bool = False,
                  promotion: bool = False, mobility: bool = False) -> pd.DataFrame:
    """Modifie les variables sources puis recalcule les variables dérivées."""
    out = df.copy()
    if salary_pct:
        out["MonthlyIncome"] = (out["MonthlyIncome"] * (1 + salary_pct / 100)).round().astype("int64")
    if no_overtime:
        out["OverTime"] = "No"
    if promotion:
        out["YearsSinceLastPromotion"] = 0
    if mobility:
        out["YearsInCurrentRole"] = 0
        out["YearsWithCurrManager"] = 0
    market = dict(zip(df["JobRole"], df["market_salary"]))
    result = add_features(pl.from_pandas(out), market).to_pandas()
    result.index = df.index
    return result


def to_probability(score: np.ndarray, prevalence: float) -> np.ndarray:
    """Corrige le score d'une régression class_weight='balanced' vers la prévalence cible."""
    s = np.clip(np.asarray(score, dtype=float), 1e-6, 1 - 1e-6)
    odds = s / (1 - s) * prevalence / (1 - prevalence)
    return odds / (1 + odds)
