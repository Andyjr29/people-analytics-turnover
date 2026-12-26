import numpy as np
import pandas as pd
import pytest

from src.optimize import calibrated, engineer


def test_compact_garde_une_seule_variable_salariale() -> None:
    X = pd.DataFrame({"MonthlyIncome": [1], "income_per_year_exp": [1.0], "salary_to_market_ratio": [1.0]})
    assert engineer(X, "compact").columns.tolist() == ["salary_to_market_ratio"]
    assert "MonthlyIncome" in X


def test_correction_de_prevalence() -> None:
    calibration = {"a": 1.0, "b": 0.0, "train_prevalence": 0.16}
    assert calibrated(np.array([0.16]), calibration, 0.25)[0] == pytest.approx(0.25)
