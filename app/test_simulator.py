import numpy as np
import pandas as pd
import pytest

from simulator import apply_actions, to_probability


@pytest.fixture
def row() -> pd.DataFrame:
    return pd.DataFrame({"JobRole": ["Manager"], "MonthlyIncome": [1000], "market_salary": [24_000.0],
                         "TotalWorkingYears": [4], "YearsSinceLastPromotion": [2], "YearsAtCompany": [3],
                         "YearsInCurrentRole": [2], "YearsWithCurrManager": [2], "OverTime": ["Yes"],
                         "JobSatisfaction": [1], "DistanceFromHome": [3]}, index=[7])


def test_derivees_recalculees(row) -> None:
    out = apply_actions(row, salary_pct=10, no_overtime=True, promotion=True)
    assert out.index.tolist() == [7]
    assert out.loc[7, "salary_to_market_ratio"] == pytest.approx(0.55)
    assert out.loc[7, "overtime_satisfaction_interaction"] == 0
    assert out.loc[7, "promo_stagnation_ratio"] == 0
    assert row.loc[7, "OverTime"] == "Yes"


def test_correction_de_prevalence() -> None:
    assert to_probability(np.array([0.5]), 0.25)[0] == pytest.approx(0.25)
