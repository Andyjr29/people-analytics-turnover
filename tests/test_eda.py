import numpy as np
import pytest

from src.eda import chi2_cramers_v, mannwhitney_delta


def test_cramers_v_bornes() -> None:
    assert chi2_cramers_v(np.array([[50, 0], [0, 50]]))[1] == pytest.approx(1.0)
    assert chi2_cramers_v(np.array([[25, 25], [25, 25]]))[1] == pytest.approx(0.0)


def test_delta_de_cliff_signe() -> None:
    low, high = np.arange(10), np.arange(10, 20)
    assert mannwhitney_delta(high, low)[1] == pytest.approx(1.0)
    assert mannwhitney_delta(low, high)[1] == pytest.approx(-1.0)
