"""Soil fertility data cleaning and regression pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "processed_data_set.csv"


@dataclass(frozen=True)
class RegressionMetrics:
    """Stores regression evaluation metrics."""

    model_name: str
    r2: float
    rmse: float
    mae: float


def load_and_clean_soil_data(
    csv_path: Path = DEFAULT_DATA_PATH,
    target_col: str = "Vegetation Cover",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load soil dataset, drop duplicate rows, and separate features and target."""
    df = pd.read_csv(csv_path).drop_duplicates().copy()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {csv_path}")

    df = df.dropna(subset=[target_col])
    x = df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target_col], errors="coerce")
    return x, y


def train_and_evaluate(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> list[RegressionMetrics]:
    """Train Ridge and RandomForest pipelines with median imputation and scaling."""
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    pipelines = {
        "Ridge (alpha=1.0)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "RandomForestRegressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(n_estimators=150, random_state=random_state)),
            ]
        ),
    }

    results: list[RegressionMetrics] = []
    for name, pipe in pipelines.items():
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        results.append(
            RegressionMetrics(
                model_name=name,
                r2=float(r2_score(y_test, preds)),
                rmse=float(root_mean_squared_error(y_test, preds)),
                mae=float(mean_absolute_error(y_test, preds)),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Soil fertility data cleaning & regression.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--target", type=str, default="Vegetation Cover")
    args = parser.parse_args()

    x, y = load_and_clean_soil_data(csv_path=args.data, target_col=args.target)
    results = train_and_evaluate(x, y)
    print(f"Cleaned rows: {len(x)} | Features: {x.shape[1]} | Target: {args.target}")
    for res in results:
        print(f"- {res.model_name}: R2={res.r2:.4f} | RMSE={res.rmse:.4f} | MAE={res.mae:.4f}")


if __name__ == "__main__":
    main()
