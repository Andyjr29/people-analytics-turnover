"""Variables métier calculées ligne par ligne (aucun apprentissage, donc pas de leakage)."""
import polars as pl


def add_features(df: pl.DataFrame, market: dict[str, float]) -> pl.DataFrame:
    return df.with_columns(
        pl.col("JobRole").replace_strict(market, return_dtype=pl.Float64).alias("market_salary"),
    ).with_columns(
        (pl.col("MonthlyIncome") * 12 / pl.col("market_salary")).alias("salary_to_market_ratio"),
        (pl.col("MonthlyIncome") / (pl.col("TotalWorkingYears") + 1)).alias("income_per_year_exp"),
        (pl.col("YearsSinceLastPromotion") / (pl.col("YearsAtCompany") + 1)).alias("promo_stagnation_ratio"),
        # 0 sans heures sup ; sinon 1 à 4, d'autant plus élevé que la satisfaction est faible
        ((pl.col("OverTime") == "Yes").cast(pl.Int8) * (5 - pl.col("JobSatisfaction")))
        .alias("overtime_satisfaction_interaction"),
        pl.when(pl.col("DistanceFromHome") <= 5).then(0)
        .when(pl.col("DistanceFromHome") <= 15).then(1)
        .otherwise(2)
        .alias("distance_tier"),
    )
