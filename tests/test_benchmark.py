import polars as pl
import pytest

from src import benchmark
from src.features import add_features


def test_mediane_histogramme() -> None:
    assert benchmark.median_from_histogram({"20000": 20, "10000": 20}) == pytest.approx(20_000)


def test_repli_sans_cles(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(benchmark, "get_secret", lambda name: None)
    salaries, source = benchmark.market_salaries(["Manager"], cache_path=tmp_path / "c.json")
    assert source == "mock" and salaries["Manager"] > 0


def test_cle_absente_des_erreurs(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise benchmark.requests.ConnectionError("url?app_key=SECRET")

    monkeypatch.setattr(benchmark.requests, "get", fail)
    with pytest.raises(RuntimeError) as error:
        benchmark.fetch_median("Manager", "us", "id", "SECRET")
    assert "SECRET" not in str(error.value)


def test_features_sans_division_par_zero() -> None:
    df = pl.DataFrame({"JobRole": ["Manager"], "MonthlyIncome": [1000], "TotalWorkingYears": [0],
                       "YearsSinceLastPromotion": [0], "YearsAtCompany": [0], "OverTime": ["Yes"],
                       "JobSatisfaction": [1], "DistanceFromHome": [6]})
    row = add_features(df, {"Manager": 24_000.0}).row(0, named=True)
    assert row["salary_to_market_ratio"] == pytest.approx(0.5)
    assert row["overtime_satisfaction_interaction"] == 4 and row["distance_tier"] == 1
