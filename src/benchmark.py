"""Salaires de marché par JobRole : API Adzuna, cache local, repli simulé."""
import json
import os
import time
from pathlib import Path

import requests

API_URL = "https://api.adzuna.com/v1/api/jobs/{country}/histogram"
MIN_VACANCIES = 20

# Grille annuelle SIMULÉE (fictive, à remplacer par une grille RH réelle)
MOCK_SALARIES = {
    "Healthcare Representative": 76_000,
    "Human Resources": 48_000,
    "Laboratory Technician": 40_000,
    "Manager": 200_000,
    "Manufacturing Director": 84_000,
    "Research Director": 190_000,
    "Research Scientist": 40_000,
    "Sales Executive": 80_000,
    "Sales Representative": 36_000,
}


def get_secret(name: str) -> str | None:
    """Secret Colab, sinon variable d'environnement, sinon None."""
    try:
        from google.colab import userdata

        value = userdata.get(name)
    except Exception:
        value = None
    return value or os.getenv(name)


def median_from_histogram(histogram: dict[str, int]) -> float:
    """Médiane interpolée ; les clés sont les bornes basses des tranches."""
    bins = sorted((float(k), int(v)) for k, v in histogram.items())
    total = sum(n for _, n in bins)
    if len(bins) < 2 or total < MIN_VACANCIES:
        raise ValueError("histogramme insuffisant")
    cumulated = 0
    for i, (low, n) in enumerate(bins):
        if n and cumulated + n >= total / 2:
            width = bins[i + 1][0] - low if i + 1 < len(bins) else low - bins[i - 1][0]
            return low + width * (total / 2 - cumulated) / n
        cumulated += n
    raise ValueError("médiane introuvable")


def fetch_median(role: str, country: str, app_id: str, app_key: str, retries: int = 3) -> float:
    """Appelle l'API ; les messages d'erreur n'incluent jamais l'URL (elle contient la clé)."""
    params = {"app_id": app_id, "app_key": app_key, "what": role, "content-type": "application/json"}
    for attempt in range(retries):
        try:
            response = requests.get(API_URL.format(country=country), params=params, timeout=20)
        except requests.RequestException as error:
            raise RuntimeError(f"erreur réseau ({type(error).__name__})") from None
        if response.status_code == 429 and attempt < retries - 1:
            time.sleep(20 * (attempt + 1))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}")
        return median_from_histogram(response.json().get("histogram", {}))
    raise RuntimeError("limite de débit")


def market_salaries(
    roles: list[str], country: str = "us", cache_path: Path = Path("data/adzuna_cache.json")
) -> tuple[dict[str, float], str]:
    """Retourne (salaire annuel par rôle, source). Une seule source pour tous les rôles."""
    app_id = get_secret("ADZUNA_APP_ID")
    app_key = get_secret("ADZUNA_APP_KEY") or get_secret("ADZUNA_API_KEY")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    salaries: dict[str, float] = {}
    try:
        for role in roles:
            key = f"{country}|{role}"
            if key not in cache:
                if not (app_id and app_key):
                    raise RuntimeError("clés Adzuna absentes")
                cache[key] = fetch_median(role, country, app_id, app_key)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache))
            salaries[role] = cache[key]
    except (RuntimeError, ValueError) as error:
        print(f"Repli sur la grille simulée : {error}")
        return {role: float(MOCK_SALARIES[role]) for role in roles}, "mock"
    return salaries, f"adzuna-{country}"
