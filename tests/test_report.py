from src.report import APP_URL, readme


def test_readme_commence_par_le_dashboard_et_signale_les_objectifs_manques() -> None:
    figures = {"auc": 0.8, "ci": [0.7, 0.9], "cv": 0.84, "recall": 0.6, "precision": 0.4, "threshold": 0.2,
               "gain": 1000.0, "after": 20.4, "gaps": {"Age": 0.45}, "goal_auc": False, "goal_turnover": False,
               "market": "mock", "costs": {}}
    text = readme(figures)
    assert APP_URL in text.lstrip().splitlines()[0]
    assert "non atteint" in text and "fictive" in text
