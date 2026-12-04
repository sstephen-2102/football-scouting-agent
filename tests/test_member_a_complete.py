"""Member A behavior tests use small synthetic data, never Kaggle downloads."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.cluster import archetypes as cluster
from src.common.config import CLUSTER_FEATURE_COLUMNS
from src.common.exceptions import (
    DataValidationError,
    InvalidParameterError,
    LeakageError,
)
from src.forecast import timeseries as forecast


@pytest.fixture
def seasons():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        rng.normal(size=(40, 7)),
        columns=CLUSTER_FEATURE_COLUMNS,
        index=np.arange(100, 140),
    )
    frame["age"] = 24 + abs(frame["age"]) * 5
    frame.loc[100, "age"] = np.nan
    frame["player_id"] = np.arange(40)
    frame["season"] = [2022] * 24 + [2023] * 8 + [2024] * 8
    frame["split"] = ["train"] * 24 + ["val"] * 8 + ["test"] * 8
    frame["position"] = ["Attack", "Defender", "Midfield", "Goalkeeper"] * 10
    frame["next_value_eur"] = np.arange(40) * 100_000 + 500_000
    return frame


@pytest.fixture
def weekly():
    n = 156
    return pd.Series(
        80 + 10 * np.sin(np.arange(n) * 2 * np.pi / 52) + np.arange(n) * 0.02,
        index=pd.date_range("2020-01-05", periods=n, freq="W-SUN"),
        name="goals",
    )


def test_preprocessing_and_prediction_reuse(seasons):
    train = seasons.loc[seasons["split"].eq("train")]
    original = train.copy(deep=True)
    features = cluster.cluster_feature_matrix(train)
    assert features.index.equals(train.index)
    assert tuple(features.columns) == CLUSTER_FEATURE_COLUMNS
    assert not features.isna().any().any()
    np.testing.assert_allclose(features.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(features.std(ddof=0), 1)
    processor = features.attrs["preprocessor"]
    assert processor.named_steps["imputer"].statistics_[5] == train["age"].median()
    model = cluster.fit_kmeans(features, 4)
    labeled = cluster.assign_archetypes(model, seasons)
    np.testing.assert_array_equal(labeled.loc[train.index, "archetype"], model.labels_)
    means = processor.named_steps["scaler"].mean_.copy()
    changed = seasons.copy()
    changed.loc[changed["split"].eq("test"), "age"] = 10000
    cluster.assign_archetypes(model, changed)
    np.testing.assert_array_equal(processor.named_steps["scaler"].mean_, means)
    pd.testing.assert_frame_equal(train, original)


@pytest.mark.parametrize(
    "field", ["market_value_in_eur", "highest_market_value_in_eur"]
)
def test_forbidden_values(seasons, field):
    train = seasons.loc[seasons["split"].eq("train")].copy()
    train[field] = 1
    with pytest.raises(LeakageError):
        cluster.cluster_feature_matrix(train)


@pytest.mark.parametrize("split", ["val", "test", "descriptive"])
def test_nontraining_rows_rejected(seasons, split):
    train = seasons.loc[seasons["split"].eq("train")].copy()
    train.loc[100, "split"] = split
    with pytest.raises(LeakageError):
        cluster.cluster_feature_matrix(train)


@pytest.mark.parametrize(
    "problem", ["missing", "all_missing", "infinite", "text", "duplicate"]
)
def test_bad_schema(seasons, problem):
    train = seasons.loc[seasons["split"].eq("train")].copy()
    if problem == "missing":
        train = train.drop(columns="minutes")
    elif problem == "duplicate":
        train = pd.concat([train, train[["minutes"]]], axis=1)
    else:
        train["minutes"] = {"all_missing": np.nan, "infinite": np.inf, "text": "wrong"}[
            problem
        ]
    with pytest.raises(DataValidationError):
        cluster.cluster_feature_matrix(train)


def test_methods_and_k_selection(seasons):
    features = cluster.cluster_feature_matrix(seasons.loc[seasons["split"].eq("train")])
    result = cluster.select_k(features, (4, 6))
    assert result["scores"]["k"].tolist() == [4, 5, 6]
    assert set(result["scores"]) == {"k", "silhouette", "davies_bouldin", "bic"}
    expected = (
        result["scores"]
        .sort_values(
            ["silhouette", "davies_bouldin", "k"], ascending=[False, True, True]
        )
        .iloc[0]
    )
    assert result["k"] == expected["k"]
    for builder in (cluster.fit_gmm, cluster.fit_agglomerative):
        labeled = cluster.assign_archetypes(builder(features, result["k"]), seasons)
        assert len(labeled) == len(seasons)
        assert labeled["archetype"].between(0, result["k"] - 1).all()
    first = cluster.fit_agglomerative(features, 4, subsample=12)
    second = cluster.fit_agglomerative(features, 4, subsample=12)
    assert len(first.sample_indices_) == 12
    np.testing.assert_array_equal(first.sample_indices_, second.sample_indices_)


@pytest.mark.parametrize("bounds", [(0, 4), (4, 40), (5, 4), (True, 4)])
def test_invalid_k_ranges(seasons, bounds):
    features = cluster.cluster_feature_matrix(seasons.loc[seasons["split"].eq("train")])
    with pytest.raises(InvalidParameterError):
        cluster.select_k(features, bounds)


def test_weekly_series_uses_game_league_and_fills_zeros(monkeypatch):
    monkeypatch.setattr(forecast, "SNAPSHOT_DATE", "2018-07-29")
    games = pd.DataFrame(
        {
            "game_id": [1, 2, 3],
            "competition_id": ["GB1", "GB1", "OTHER"],
            "season": [2018] * 3,
        }
    )
    appearances = pd.DataFrame(
        {
            "game_id": [1, 2, 3],
            "player_id": [10, 11, 12],
            "date": ["2018-07-02", "2018-07-23", "2018-07-02"],
            "goals": [2, 3, 99],
            "competition_id": ["OTHER"] * 3,
        }
    )
    series = forecast.build_weekly_goals_series(appearances, games)
    assert series.index.freqstr == "W-SUN"
    assert series.sum() == 5
    assert series.loc["2018-07-15"] == 0


def test_forecast_models_and_decomposition(weekly, monkeypatch, tmp_path):
    monkeypatch.setattr(forecast, "OUTPUTS", tmp_path)
    train, holdout = weekly.iloc[:120], weekly.iloc[120:]
    parts = forecast.decompose_stl(train)
    assert set(parts) == {"observed", "trend", "seasonal", "resid"}
    np.testing.assert_allclose(
        parts["trend"] + parts["seasonal"] + parts["resid"], train
    )
    assert (tmp_path / "figures/stl_decompose.png").is_file()
    for builder in (forecast.fit_holt_winters, forecast.fit_arima):
        prediction = forecast.forecast_holdout(builder(train), len(holdout))
        assert prediction.index.equals(holdout.index)
        assert (prediction >= 0).all()
        metrics = forecast.evaluate_forecast(holdout, prediction)
        assert set(metrics) == {"mape", "mae", "rmse", "n"}
        assert metrics["n"] == len(holdout)
    assert forecast.fit_holt_winters(weekly.iloc[:30]).unstable_ is True


def test_zero_safe_aligned_metrics():
    truth = pd.Series([0.0, 2.0], index=["a", "b"])
    predicted = pd.Series([4.0, 1.0], index=["b", "a"])
    assert forecast.evaluate_forecast(truth, predicted) == {
        "mape": 1.0,
        "mae": 1.5,
        "rmse": np.sqrt(2.5),
        "n": 2,
    }
    with pytest.raises(DataValidationError):
        forecast.evaluate_forecast(truth, predicted.drop("a"))


def test_selection_contract_on_40_by_7_matrix():
    features = pd.DataFrame(
        np.random.default_rng(42).normal(size=(40, 7)), columns=CLUSTER_FEATURE_COLUMNS
    )
    result = cluster.select_k(features)
    assert result["scores"]["k"].tolist() == list(range(4, 13))
    assert 4 <= result["k"] <= 12


def test_forecast_export_http_and_streamlit(monkeypatch, tmp_path):
    from service.main import app
    from src import artifacts

    monkeypatch.setattr(forecast, "OUTPUTS", tmp_path)
    monkeypatch.setattr(artifacts, "OUTPUTS", tmp_path)
    dates = pd.date_range("2018-07-01", "2026-07-05", freq="W-SUN")
    values = pd.Series(
        80 + 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 52), index=dates
    )
    monkeypatch.setattr(
        forecast, "_verify_raw_snapshot", lambda: {"synthetic": "test-only"}
    )
    monkeypatch.setattr(forecast, "load_appearances", pd.DataFrame)
    # Fixtures on every other week, so the fixture-week MAPE path is exercised.
    fixture_dates = dates[::2]
    games = pd.DataFrame(
        {
            "competition_id": "GB1",
            "date": fixture_dates.strftime("%Y-%m-%d"),
        }
    )
    monkeypatch.setattr(forecast, "load_games", lambda: games)
    monkeypatch.setattr(
        forecast, "build_weekly_goals_series", lambda appearances, games: values
    )
    path = forecast.export_forecast()
    budget = json.loads(path.read_text())
    assert budget["evaluation_train_end"] == "2023-06-25"
    assert budget["test_end"] == "2025-06-29"
    assert budget["selection_window"] == "2023/24 validation only"
    assert budget["headline_metric"] == "mae_goals_per_week"
    assert budget["unstable"] is True
    assert budget["test_mae"] >= 0
    table = pd.read_csv(tmp_path / "forecast/series.csv")
    assert table["split"].eq("future").sum() == 52
    for name in ("stl_decompose", "classical_decompose", "forecast_comparison"):
        assert (tmp_path / f"figures/{name}.png").is_file()
    client = TestClient(app)
    assert client.get("/v1/forecast").status_code == 200
    assert client.get("/v1/forecast/figure").status_code == 200
    lab = AppTest.from_string("from app.pages.forecast import render\nrender()")
    lab.run(timeout=30)
    assert not lab.exception
    assert len(lab.dataframe) >= 2


@pytest.mark.parametrize(
    "mape,dominates,expected",
    [(0.1, False, "forecast"), (0.6, False, "user_input"), (0.1, True, "user_input")],
)
def test_budget_fallback(mape, dominates, expected):
    values = pd.Series([10.0, 20.0, 30.0])
    values.attrs.update(mape=mape, scale=1000, residual_variance_dominates=dominates)
    result = forecast.map_forecast_to_budget(values)
    assert result["budget_eur"] == 20000
    assert result["B_source"] == expected
    assert result["unstable"] == (expected == "user_input")
    with pytest.raises(DataValidationError):
        forecast.map_forecast_to_budget(pd.Series([1.0, 2.0]))


def test_cluster_export_http_and_streamlit(seasons, tmp_path, monkeypatch):
    from service.main import app
    from src import artifacts

    monkeypatch.setattr(cluster, "OUTPUTS", tmp_path)
    monkeypatch.setattr(artifacts, "OUTPUTS", tmp_path)
    (tmp_path / "splits").mkdir()
    seasons.to_parquet(tmp_path / "splits/player_season_split.parquet", index=False)
    result = cluster.export_archetypes()
    assert result.is_file()
    manifest = json.loads(
        (tmp_path / "clustering/clustering_manifest.json").read_text()
    )
    assert manifest["train_rows"] == 24
    assert len(manifest["algorithm_comparison"]) == 3
    client = TestClient(app)
    payload = client.get("/v1/archetypes")
    assert payload.status_code == 200
    assert len(payload.json()["profiles"]) == manifest["k"]
    assert client.get("/v1/archetypes/figure").status_code == 200
    assert payload.json()["comparison_figure_url"] == "/v1/archetypes/comparison-figure"
    assert client.get("/v1/archetypes/comparison-figure").status_code == 200
    assert client.get("/v1/forecast").status_code == 503
    lab = AppTest.from_string("from app.pages.archetypes import render\nrender()")
    lab.run(timeout=30)
    assert not lab.exception
    assert len(lab.dataframe) >= 2


def test_fixture_week_helpers():
    weeks = pd.date_range("2024-01-07", periods=4, freq="W-SUN")
    games = pd.DataFrame(
        {
            "competition_id": ["GB1", "ES1", "MLS"],
            "date": [weeks[0], weeks[1], weeks[2]],
        }
    )
    flags = forecast.fixture_week_flags(games, weeks)
    # MLS is not a Big-5 competition, so week 3 has no Big-5 fixture.
    assert flags.tolist() == [True, True, False, False]

    y_true = pd.Series([10.0, 0.0, 20.0, 0.0], index=weeks)
    y_pred = pd.Series([12.0, 5.0, 15.0, 5.0], index=weeks)
    # Only the two fixture weeks count: |10-12|/10 and |0-5|/max(0,1).
    value = forecast.fixture_week_mape(y_true, y_pred, flags)
    expected = np.mean([abs(10 - 12) / 10, abs(0 - 5) / 1])
    assert value == pytest.approx(expected)

    no_fixtures = pd.Series(False, index=weeks)
    with pytest.raises(DataValidationError):
        forecast.fixture_week_mape(y_true, y_pred, no_fixtures)
