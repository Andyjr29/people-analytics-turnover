"""Tests d'association avec l'attrition et tailles d'effet."""
import numpy as np
from scipy import stats


def chi2_cramers_v(table: np.ndarray) -> tuple[float, float, float]:
    """Retourne (p-value, V de Cramér, effectif attendu minimal)."""
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    v = np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1)))
    return float(p), float(v), float(expected.min())


def mannwhitney_delta(yes: np.ndarray, no: np.ndarray) -> tuple[float, float]:
    """Retourne (p-value, delta de Cliff) ; delta > 0 : valeurs plus élevées chez les partants."""
    res = stats.mannwhitneyu(yes, no, alternative="two-sided")
    return float(res.pvalue), float(2 * res.statistic / (len(yes) * len(no)) - 1)
