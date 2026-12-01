"""Unit tests for soil fertility data cleaning and regression pipeline."""

from pathlib import Path

from src.soil_pipeline import load_and_clean_soil_data, train_and_evaluate


def test_load_and_clean_soil_data() -> None:
    csv_path = Path(__file__).resolve().parent.parent / "processed_data_set.csv"
    x, y = load_and_clean_soil_data(csv_path=csv_path)
    assert len(x) == 134
    assert "pH" in x.columns
    assert len(x) == len(y)


def test_train_and_evaluate_returns_valid_metrics() -> None:
    csv_path = Path(__file__).resolve().parent.parent / "processed_data_set.csv"
    x, y = load_and_clean_soil_data(csv_path=csv_path)
    results = train_and_evaluate(x, y)
    assert len(results) == 2
    for res in results:
        assert res.rmse >= 0.0
        assert res.mae >= 0.0
