"""Tests sur données synthétiques : exécutables sans le dataset."""
import numpy as np
import pandas as pd
import pytest

from src.explain import fairness_report, shap_by_feature
from src.modeling import SENSITIVE, TARGET, build_pipeline, candidate_models, net_benefit, split_data


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "Age": rng.integers(18, 60, n),
        "Gender": rng.choice(["Female", "Male"], n),
        "MaritalStatus": rng.choice(["Single", "Married"], n),
        "OverTime": rng.choice(["Yes", "No"], n),
        "MonthlyIncome": rng.normal(5000, 1000, n),
        TARGET: ["Yes"] * 40 + ["No"] * 160,
    })


def test_pas_de_fuite_de_cible_ni_de_variables_sensibles(data) -> None:
    X_train, X_test, _, _ = split_data(data)
    assert not {TARGET, *SENSITIVE} & set(X_train.columns)
    assert not set(X_train.index) & set(X_test.index)


def test_preprocessing_appris_sur_le_train_seul(data) -> None:
    X_train, _, y_train, _ = split_data(data)
    pipe = build_pipeline(candidate_models()["logistic_regression"], X_train).fit(X_train, y_train)
    scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    assert scaler.mean_[0] == pytest.approx(X_train["MonthlyIncome"].mean())


def test_split_shapes_et_stratification(data) -> None:
    X_train, X_test, y_train, y_test = split_data(data)
    assert len(X_train) == len(y_train) == 160 and len(X_test) == len(y_test) == 40
    assert y_train.mean() == pytest.approx(y_test.mean())


@pytest.mark.parametrize("name", list(candidate_models()))
def test_contrat_de_prediction_avec_valeurs_manquantes_et_inconnues(data, name) -> None:
    X_train, X_test, y_train, _ = split_data(data)
    pipe = build_pipeline(candidate_models()[name], X_train).fit(X_train, y_train)
    X_bad = X_test.copy()
    X_bad.iloc[0, X_bad.columns.get_loc("MonthlyIncome")] = np.nan
    X_bad.iloc[1, X_bad.columns.get_loc("OverTime")] = "Inconnu"
    assert np.isfinite(pipe.named_steps["prep"].transform(X_bad)).all()
    proba = pipe.predict_proba(X_bad)
    assert proba.shape == (len(X_bad), 2) and np.isfinite(proba).all()
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(X_bad)))
    assert shap_by_feature(pipe, X_train, X_bad).shape == X_bad.shape


def test_gain_net() -> None:
    # 1000 personnes, 25 % de départs, détection parfaite : 250*0,3*50 000 - 250*5 000
    assert net_benefit([1, 0], [0.9, 0.1], 0.5) == pytest.approx(2_500_000)


def test_ecarts_equite() -> None:
    report = fairness_report([1, 1, 0, 0], [0.9, 0.1, 0.1, 0.1],
                             pd.DataFrame({"Gender": ["F", "M", "F", "M"]}), 0.5)
    assert report["tpr_gap"].iloc[0] == pytest.approx(1.0)
    assert report["dp_diff"].iloc[0] == pytest.approx(0.5)
