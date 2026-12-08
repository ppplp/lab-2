"""Задачи второй части лабораторной: корреляционный анализ."""

from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput

FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Посчитать корреляции Пирсона признаков с MRI_Count отдельно по полу."""
    frame = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"], engine="python")

    required = {"Gender", "MRI_Count", *FEATURES}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"В таблице отсутствуют обязательные столбцы: {sorted(missing_columns)}")

    frame["Gender"] = frame["Gender"].astype("string").str.strip().str.lower()

    def correlations(gender: str) -> dict[str, float]:
        group = frame.loc[frame["Gender"] == gender, FEATURES + ["MRI_Count"]].copy()
        result = {}
        for feature in FEATURES:
            pair = group[[feature, "MRI_Count"]].apply(pd.to_numeric, errors="coerce").dropna()
            # Корреляция не определена при менее чем двух наблюдениях или нулевой дисперсии.
            value = pair[feature].corr(pair["MRI_Count"], method="pearson") if len(pair) >= 2 else float("nan")
            result[feature] = float(value) if pd.notna(value) else float("nan")
        return result

    women = frame.loc[frame["Gender"] == "female"]
    men = frame.loc[frame["Gender"] == "male"]
    women_corr = correlations("female")
    men_corr = correlations("male")

    candidates = [
        (feature, abs(value))
        for result in (women_corr, men_corr)
        for feature, value in result.items()
        if pd.notna(value)
    ]
    strongest = max(candidates, key=lambda item: item[1])[0] if candidates else ""

    return BrainCorrelationSummary(
        men_count=int(len(men)),
        women_count=int(len(women)),
        women_mri_correlation=women_corr,
        men_mri_correlation=men_corr,
        strongest_mri_feature=strongest,
    )
