"""Задачи первой части лабораторной: Pandas и Titanic."""

from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    """Загрузить Titanic CSV и вычислить сводные показатели."""
    frame = pd.read_csv(data.csv_path)

    required = {"Age", "Pclass", "Survived", "Fare"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {sorted(missing_columns)}")

    missing_by_column = {
        str(column): int(count)
        for column, count in frame.isna().sum().items()
    }

    age = pd.to_numeric(frame["Age"], errors="coerce")
    pclass = pd.to_numeric(frame["Pclass"], errors="coerce")
    survived = pd.to_numeric(frame["Survived"], errors="coerce")
    fare = pd.to_numeric(frame["Fare"], errors="coerce")

    mean_age = (
        pd.DataFrame({"Pclass": pclass, "Age": age})
        .dropna(subset=["Pclass"])
        .groupby("Pclass")["Age"]
        .mean()
        .dropna()
    )
    survival_rate = (
        pd.DataFrame({"Pclass": pclass, "Survived": survived})
        .dropna(subset=["Pclass", "Survived"])
        .groupby("Pclass")["Survived"]
        .mean()
    )

    return TitanicSummary(
        row_count=int(len(frame)),
        missing_by_column=missing_by_column,
        adults_over_30_count=int((age > 30).sum()),
        mean_age_by_pclass={int(k): float(v) for k, v in mean_age.items()},
        survival_rate_by_pclass={int(k): float(v) for k, v in survival_rate.items()},
        highest_fares=[float(value) for value in fare.dropna().nlargest(5).tolist()],
    )
