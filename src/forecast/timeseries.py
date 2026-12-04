"""Member A: weekly Big-5 forecasting, locked evaluation and budget export."""

from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.common.config import BIG5_COMPETITION_IDS, DATA_RAW, OUTPUTS, SNAPSHOT_DATE
from src.common.exceptions import (
    DataLoadError,
    DataValidationError,
    InvalidParameterError,
)
from src.data.seasons import filter_big5
from src.data.tables import load_appearances, load_games


def _series(series: pd.Series) -> pd.Series:
    if (
        not isinstance(series, pd.Series)
        or not isinstance(series.index, pd.DatetimeIndex)
        or series.empty
    ):
        raise DataValidationError(
            "Provide a non-empty weekly Series with a DatetimeIndex."
        )
    if series.index.has_duplicates or not series.index.is_monotonic_increasing:
        raise DataValidationError("Weekly dates must be unique and increasing.")
    if not (series.index.day_of_week == 6).all():
        raise DataValidationError("Weekly dates must end on Sunday.")
    try:
        result = pd.to_numeric(series, errors="raise").astype(float).asfreq("W-SUN")
    except (ValueError, TypeError) as error:
        raise DataValidationError("Weekly values must be numeric.") from error
    if not np.isfinite(result.to_numpy()).all() or (result < 0).any():
        raise DataValidationError(
            "Weekly observations must be finite, non-negative and complete."
        )
    return result.rename("goals")


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise InvalidParameterError(f"{name} must be a positive integer.")


def build_weekly_goals_series(
    appearances: pd.DataFrame, games: pd.DataFrame
) -> pd.Series:
    """Sum player goals by completed W-SUN week in the frozen Big-5 universe."""
    if not {"date", "goals"}.issubset(appearances.columns):
        raise DataValidationError("Appearances need date and goals columns.")
    frame = filter_big5(appearances, games)
    dates = pd.to_datetime(frame["date"], errors="coerce")
    goals = pd.to_numeric(frame["goals"], errors="coerce")
    if dates.isna().any() or goals.isna().any() or (goals < 0).any():
        raise DataValidationError("Appearance dates and goals must be valid.")
    snapshot = pd.Timestamp(SNAPSHOT_DATE)
    last_sunday = snapshot - pd.Timedelta(days=(snapshot.day_of_week + 1) % 7)
    keep = dates.between(pd.Timestamp("2018-07-01"), last_sunday)
    if not keep.any():
        raise DataValidationError(
            "No Big-5 appearances remain in the frozen date window."
        )
    values = pd.Series(
        goals.loc[keep].to_numpy(), index=pd.DatetimeIndex(dates.loc[keep])
    )
    weekly = values.resample("W-SUN").sum()
    index = pd.date_range("2018-07-01", last_sunday, freq="W-SUN", name="date")
    return weekly.reindex(index, fill_value=0).astype(float).rename("goals")


def decompose_stl(series: pd.Series, period: int = 52) -> dict:
    """Fit training-only STL and save its four-panel figure."""
    series = _series(series)
    _positive_integer(period, "period")
    if period < 2 or len(series) < 2 * period:
        raise InvalidParameterError("STL needs a period >= 2 and at least two cycles.")
    fitted = STL(series, period=int(period), robust=True).fit()
    parts = {
        "observed": series,
        "trend": fitted.trend,
        "seasonal": fitted.seasonal,
        "resid": fitted.resid,
    }
    _decomposition_figure(
        parts, OUTPUTS / "figures/stl_decompose.png", "STL (training window only)"
    )
    return parts


def fit_holt_winters(train: pd.Series, seasonal_periods: int = 52) -> Any:
    """Fit additive Holt-Winters; flag a nonseasonal short-series fallback."""
    train = _series(train)
    _positive_integer(seasonal_periods, "seasonal_periods")
    if len(train) < 3 or seasonal_periods < 2:
        raise InvalidParameterError(
            "Need three observations and seasonal_periods >= 2."
        )
    seasonal = len(train) >= 2 * seasonal_periods
    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add" if seasonal else None,
        seasonal_periods=int(seasonal_periods) if seasonal else None,
        initialization_method="estimated",
    ).fit(method="least_squares", minimize_kwargs={"max_nfev": 2000})
    model.unstable_ = bool(not seasonal or not model.mle_retvals.get("success", True))
    return model


def fit_arima(
    train: pd.Series,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] | None = None,
) -> Any:
    """Fit the specified ARIMA/SARIMA to the supplied training window only."""
    train = _series(train)
    if (
        not isinstance(order, (tuple, list))
        or len(order) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in order
        )
    ):
        raise InvalidParameterError("order must contain three non-negative integers.")
    if len(train) < max(4, sum(order) + 2):
        raise InvalidParameterError(
            "The training series is too short for this ARIMA order."
        )
    if seasonal_order is not None:
        if (
            not isinstance(seasonal_order, (tuple, list))
            or len(seasonal_order) != 4
            or any(
                isinstance(v, bool) or not isinstance(v, Integral) or v < 0
                for v in seasonal_order
            )
            or seasonal_order[3] < 2
        ):
            raise InvalidParameterError(
                "seasonal_order needs four non-negative integers and period >= 2."
            )
        return SARIMAX(train, order=order, seasonal_order=seasonal_order).fit(
            disp=False
        )
    return ARIMA(train, order=order).fit()


def forecast_holdout(model: Any, steps: int) -> pd.Series:
    """Forecast subsequent Sundays; clip impossible negative goal totals to zero."""
    _positive_integer(steps, "steps")
    predictions = model.forecast(steps=int(steps))
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != steps or not np.isfinite(values).all():
        raise DataValidationError(
            "The model did not produce finite forecasts of the requested length."
        )
    dates = getattr(model.model.data, "row_labels", None)
    if not isinstance(dates, pd.DatetimeIndex):
        raise DataValidationError(
            "The model must have been fitted to a dated weekly Series."
        )
    index = pd.date_range(
        dates[-1] + pd.Timedelta(weeks=1), periods=int(steps), freq="W-SUN", name="date"
    )
    return pd.Series(np.maximum(values, 0), index=index, name="forecast")


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Index-aligned MAPE (fraction), MAE, RMSE and count, safe for zero weeks."""
    if not isinstance(y_true, pd.Series) or not isinstance(y_pred, pd.Series):
        raise DataValidationError("Observed values and forecasts must be Series.")
    if y_true.index.has_duplicates or y_pred.index.has_duplicates:
        raise DataValidationError("Evaluation dates must be unique.")
    if len(y_true.index.difference(y_pred.index)) or y_true.empty:
        raise DataValidationError(
            "Every observation needs a forecast at the same date."
        )
    truth, predicted = (
        y_true.to_numpy(dtype=float),
        y_pred.reindex(y_true.index).to_numpy(dtype=float),
    )
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise DataValidationError("Evaluation values must be finite.")
    error = truth - predicted
    return {
        "mape": float(np.mean(np.abs(error) / np.maximum(np.abs(truth), 1))),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "n": len(truth),
    }


def fixture_week_flags(games: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    """True for each week (Monday to Sunday) that has at least one Big-5 fixture."""
    big5 = games[games["competition_id"].isin(BIG5_COMPETITION_IDS)]
    played = set(pd.to_datetime(big5["date"]).dt.to_period("W-SUN"))
    flags = [week.to_period("W-SUN") in played for week in pd.DatetimeIndex(weeks)]
    return pd.Series(flags, index=weeks, dtype=bool)


def fixture_week_mape(y_true: pd.Series, y_pred: pd.Series, fixtures: pd.Series) -> float:
    """MAPE over weeks with a Big-5 fixture. Off-weeks have no goals to predict and would dominate MAPE."""
    flags = fixtures.reindex(y_true.index).fillna(False).astype(bool)
    if not flags.any():
        raise DataValidationError("No fixture weeks in the evaluation window.")
    scored = evaluate_forecast(y_true[flags], y_pred.reindex(y_true.index)[flags])
    return float(scored["mape"])


def map_forecast_to_budget(forecast: pd.Series, method: str = "scaled_fees") -> dict:
    """Illustrative research budget; evaluation metadata travels in Series.attrs.

    Required attrs: mape. Optional attrs: scale, residual_variance_dominates,
    unstable. The frozen signature is preserved without guessing evaluation error.
    """
    if method != "scaled_fees":
        raise InvalidParameterError("Supported budget mapping: scaled_fees.")
    if not isinstance(forecast, pd.Series):
        raise DataValidationError("Provide a forecast Series with evaluation metadata.")
    values = np.asarray(forecast, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise DataValidationError("A finite non-negative forecast is required.")
    if "mape" not in forecast.attrs:
        raise DataValidationError("Provide evaluated MAPE in forecast.attrs['mape'].")
    mape, scale = float(forecast.attrs["mape"]), float(forecast.attrs.get("scale", 1.0))
    if not np.isfinite([mape, scale]).all() or mape < 0 or scale <= 0:
        raise InvalidParameterError("MAPE must be non-negative and scale positive.")
    unstable = bool(
        mape > 0.5
        or forecast.attrs.get("residual_variance_dominates", False)
        or forecast.attrs.get("unstable", False)
    )
    return {
        "budget_eur": float(np.median(values) * scale),
        "unstable": unstable,
        "B_source": "user_input" if unstable else "forecast",
        "mape": mape,
        "method": method,
    }


def _decomposition_figure(parts: dict, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(11, 8), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    for axis, (name, values) in zip(axes, parts.items()):
        axis.plot(values.index, values.to_numpy(), linewidth=0.8, color="#297a8c")
        axis.set_ylabel(name.title())
    axes[0].set_title(title)
    fig.savefig(path, dpi=150)


def _verify_raw_snapshot() -> dict:
    path = OUTPUTS / "data_manifest.json"
    if not path.is_file():
        raise DataLoadError(
            "Missing outputs/data_manifest.json; restore the team snapshot manifest."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {item["name"]: item["sha256"] for item in manifest["files"]}
    verified = {}
    for name in ("appearances.csv", "games.csv"):
        source = DATA_RAW / name
        if not source.is_file():
            raise DataLoadError(
                f"Missing {source}. Download this CSV from the team's Kaggle snapshot."
            )
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.get(name):
            raise DataValidationError(
                f"{name} does not match the team's frozen snapshot hash."
            )
        verified[name] = digest.hexdigest()
    return verified


def export_forecast() -> Path:
    """Compare on validation, confirm on test, then refit for future forecasting."""
    hashes = _verify_raw_snapshot()
    series = build_weekly_goals_series(load_appearances(), load_games())
    train = series.loc[:"2023-06-30"]
    holdout = series.loc["2023-07-01":"2025-06-30"]
    validation = holdout.loc[:"2024-06-30"]
    test = holdout.loc["2024-07-01":]
    if train.empty or validation.empty or test.empty:
        raise DataValidationError(
            "The frozen train, validation and test weekly windows must all exist."
        )
    parts = decompose_stl(train)
    classical = seasonal_decompose(
        train, model="additive", period=52, extrapolate_trend=52
    )
    _decomposition_figure(
        {
            "observed": train,
            "trend": classical.trend,
            "seasonal": classical.seasonal,
            "resid": classical.resid,
        },
        OUTPUTS / "figures/classical_decompose.png",
        "Classical decomposition (training only)",
    )
    builders = {"holt_winters": fit_holt_winters, "arima": fit_arima}
    games = load_games()
    fixtures = fixture_week_flags(games, holdout.index)
    predictions, rows, models = {}, [], {}
    for name, builder in builders.items():
        model = builder(train)
        models[name] = model
        predictions[name] = forecast_holdout(model, len(holdout))
        val_metrics = evaluate_forecast(validation, predictions[name])
        test_metrics = evaluate_forecast(test, predictions[name])
        rows.append(
            {
                "model": name,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                "val_mape_fixture_weeks": fixture_week_mape(
                    validation, predictions[name].reindex(validation.index), fixtures
                ),
                "test_mape_fixture_weeks": fixture_week_mape(
                    test, predictions[name].reindex(test.index), fixtures
                ),
            }
        )
    comparison = pd.DataFrame(rows)
    # Headline metric is MAE in goals per week (chosen on validation).
    best = comparison.sort_values(["val_mae", "model"]).iloc[0]
    selected = str(best["model"])
    # Reported test forecasts remain from the original train fit. Refit only
    # after selecting the model, for a separate future-production forecast.
    production = builders[selected](series)
    future = forecast_holdout(production, 52)
    reference_budget = 80_000_000.0
    train_median = float(train.tail(52).median())
    if train_median <= 0:
        raise DataValidationError(
            "A positive training-year median is needed for illustrative budget scaling."
        )
    scale = reference_budget / train_median
    residual_dominates = float(parts["resid"].var()) > float(
        parts["trend"].var() + parts["seasonal"].var()
    )
    fit_info = getattr(models[selected], "mle_retvals", {})
    converged = bool(fit_info.get("converged", fit_info.get("success", True)))
    future.attrs.update(
        mape=float(best["test_mape_fixture_weeks"]),
        scale=scale,
        residual_variance_dominates=residual_dominates,
        # Policy: the forecast is always an illustrative result, so the budget stays a user input.
        unstable=True,
    )
    budget = map_forecast_to_budget(future)
    budget.update(
        selected_model=selected,
        selection_window="2023/24 validation only",
        evaluation_train_end=str(train.index[-1].date()),
        production_train_end=str(series.index[-1].date()),
        validation_end=str(validation.index[-1].date()),
        test_end=str(test.index[-1].date()),
        scale_eur_per_goal=scale,
        reference_budget_eur=reference_budget,
        scaling_note="Illustrative EUR 80m anchored to the last training-year median weekly goals; not a real transfer cap.",
        budget_note="Member C uses user-supplied budget by default; this mapping is an independent educational experiment.",
        residual_variance_dominates=residual_dominates,
        selected_fit_converged=converged,
        headline_metric="mae_goals_per_week",
        headline_selection="validation MAE (goals per week)",
        val_mae=float(best["val_mae"]),
        test_mae=float(best["test_mae"]),
        test_rmse=float(best["test_rmse"]),
        mape_definition="weeks with at least one Big-5 fixture (off-weeks have no fixtures)",
        test_mape_fixture_weeks=float(best["test_mape_fixture_weeks"]),
        test_mape_all_weeks=float(best["test_mape"]),
        snapshot_date=SNAPSHOT_DATE,
        raw_sha256=hashes,
        model_comparison=comparison.to_dict(orient="records"),
    )
    index = series.index.union(future.index)
    table = pd.DataFrame(index=index)
    table["goals"] = series
    table["split"] = "descriptive"
    table.loc[train.index, "split"] = "train"
    table.loc[validation.index, "split"] = "val"
    table.loc[test.index, "split"] = "test"
    table.loc[future.index, "split"] = "future"
    for name, prediction in predictions.items():
        table[name] = prediction
    table["forecast"] = predictions[selected].combine_first(future)
    table.index.name = "date"
    directory = OUTPUTS / "forecast"
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / "series.csv")
    comparison.to_csv(directory / "model_comparison.csv", index=False)
    future.to_csv(directory / "future_forecast.csv")
    fig = Figure(figsize=(12, 5), layout="constrained")
    axis = fig.subplots()
    axis.plot(
        series.index,
        series.values,
        label="Observed weekly goals",
        linewidth=0.8,
        color="#536674",
    )
    for name, prediction in predictions.items():
        axis.plot(
            prediction.index,
            prediction.values,
            label=f"{name}: held-out forecast",
            alpha=0.8,
        )
    axis.plot(
        future.index,
        future.values,
        label=f"{selected}: future forecast",
        color="#be642b",
    )
    axis.axvline(train.index[-1], linestyle="--", color="black", linewidth=0.8)
    axis.set(
        title="Big-5 goals: locked evaluation and separate future forecast",
        ylabel="Goals per week",
    )
    axis.legend(fontsize=8)
    fig.savefig(OUTPUTS / "figures/forecast_comparison.png", dpi=160)
    destination = directory / "budget.json"
    destination.write_text(
        json.dumps(budget, indent=2, allow_nan=False), encoding="utf-8"
    )
    return destination
