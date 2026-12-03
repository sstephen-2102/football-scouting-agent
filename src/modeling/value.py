"""Member B — R0 ridge, R1 gradient boosting, C1 undervalued classifier."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import DATA_RAW, OUTPUTS, RANDOM_STATE, TARGET_VALUE_UPLIFT
from src.common.exceptions import InvalidParameterError
from src.modeling.metrics import classification_metrics, regression_metrics

POSITIONS = ["Attack", "Defender", "Goalkeeper", "Midfield", "Missing"]
NUMERIC_FEATURES = [
    "minutes",
    "goals_per90",
    "assists_per90",
    "yellow_per90",
    "red_per90",
    "age",
    "height_in_cm",
    "n_appearances",
]
SPLIT_TABLE = OUTPUTS / "splits" / "player_season_split.parquet"
SCORES_PATH = OUTPUTS / "experiments" / "player_scores.parquet"
DEFAULT_BOOSTING_GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.05, 0.1],
    "max_iter": [100, 200],
}
DEFAULT_CLASSIFIER_GRID = DEFAULT_BOOSTING_GRID
def add_position_dummies(player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with one 0/1 column per position, always the same five."""
    out = player_seasons.copy()
    position = out["position"].fillna("Missing")
    for name in POSITIONS:
        out[f"pos_{name}"] = (position == name).astype(int)
    return out


def ridge_feature_columns() -> list[str]:
    """The 13 R0 inputs: 8 numeric plus 5 position dummies."""
    return NUMERIC_FEATURES + [f"pos_{name}" for name in POSITIONS]

def persistence_baseline(player_seasons: pd.DataFrame) -> pd.Series:
    """Reference rule: next value = the last known value (prev_value_eur)."""
    return player_seasons["prev_value_eur"].astype(float)


def evaluate_on_split(
    table: pd.DataFrame,
    predicted_eur: pd.Series,
    split: str,
) -> dict:
    """Locked regression metrics for one split. Descriptive rows have no target."""
    if split == "descriptive":
        raise InvalidParameterError("The descriptive split has no target to score.")
    rows = table["split"] == split
    return regression_metrics(table.loc[rows, "next_value_eur"], predicted_eur[rows])

def fit_ridge_value(
    train: pd.DataFrame,
    feature_columns: list[str],
    target_column: str = "log_next_value",
) -> Any:
    """R0: ridge on season aggregates only. Return the fitted estimator."""
    if target_column in feature_columns:
        raise InvalidParameterError("The target cannot be one of the features.")
    if "split" in train.columns and not (train["split"] == "train").all():
        raise InvalidParameterError("Fit on split == 'train' rows only.")

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-2, 3, 10))),
    ])
    model.fit(train[feature_columns], train[target_column])
    return model


def fit_gradient_boosting_value(
    train: pd.DataFrame,
    feature_columns: list[str],
    target_column: str = "log_next_value",
    param_grid: dict | None = None,
    random_state: int = RANDOM_STATE,
    val: pd.DataFrame | None = None,
) -> Any:
    """R1: gradient boosting with a validation grid. Freeze params on val, not test."""
    # Piece 1: guards
    if target_column in feature_columns:
        raise InvalidParameterError("The target column cannot be a feature.")
    if not (train["split"] == "train").all():
        raise InvalidParameterError("R1 must be fit on train rows only.")
    if val is None or not (val["split"] == "val").all():
        raise InvalidParameterError("R1 needs validation rows (split == 'val') to choose its settings.")

    # Piece 2: try every combination, keep the best on validation
    grid = param_grid or DEFAULT_BOOSTING_GRID
    names = list(grid)
    best_key, best_model, best_params = None, None, None
    for values in product(*grid.values()):
        params = dict(zip(names, values))
        model = HistGradientBoostingRegressor(
            **params, random_state=random_state, early_stopping=False
        )
        model.fit(train[feature_columns], train[target_column])
        predicted_eur = np.clip(np.expm1(model.predict(val[feature_columns])), 0, None)
        result = regression_metrics(val["next_value_eur"], predicted_eur)
        key = (-result["spearman"], result["rmse_log"])
        if best_key is None or key < best_key:
            best_key, best_model, best_params = key, model, params

    # Piece 3: stash the winning settings on the model and return it
    best_model.best_params_ = best_params
    return best_model


def freeze_undervalued_threshold(
    val: pd.DataFrame,
    predicted_value_eur: str,
    actual_value_eur: str,
    uplift: float = TARGET_VALUE_UPLIFT,
) -> float:
    """Frozen gap factor 1 + uplift; label 1 iff actual × factor ≤ predicted. Val rows only."""
    if uplift < 0:
        raise InvalidParameterError("The uplift cannot be negative.")
    if "split" in val.columns and not (val["split"] == "val").all():
        raise InvalidParameterError("Freeze the threshold on split == 'val' rows only.")
    if not (val[predicted_value_eur] > 0).any():
        raise InvalidParameterError("No validation rows with a positive prediction.")
    return 1.0 + uplift


def label_undervalued(
    frame: pd.DataFrame,
    predicted_value_eur: str,
    actual_value_eur: str,
    threshold: float,
) -> pd.Series:
    """1 when the real value is at least `threshold` times BELOW R1's stats-based value."""
    predicted = frame[predicted_value_eur]
    actual = frame[actual_value_eur]
    flag = (predicted > 0) & (actual * threshold <= predicted)
    return flag.astype(int)


def out_of_fold_value_predictions(
    train: pd.DataFrame,
    feature_columns: list[str],
    params: dict,
    n_splits: int = 5,
    target_column: str = "log_next_value",
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """R1's euro prediction for every train row, from a model that never saw that player."""
    if target_column in feature_columns:
        raise InvalidParameterError("The target column cannot be a feature.")
    if not (train["split"] == "train").all():
        raise InvalidParameterError("Out-of-fold predictions are for train rows only.")

    predicted = pd.Series(np.nan, index=train.index, dtype=float)
    folds = GroupKFold(n_splits=n_splits)
    for fit_rows, held_rows in folds.split(train, groups=train["player_id"]):
        model = HistGradientBoostingRegressor(
            **params, random_state=random_state, early_stopping=False
        )
        model.fit(train.iloc[fit_rows][feature_columns], train.iloc[fit_rows][target_column])
        log_prediction = model.predict(train.iloc[held_rows][feature_columns])
        predicted.iloc[held_rows] = np.clip(np.expm1(log_prediction), 0, None)
    return predicted


def add_undervalued_labels(
    train: pd.DataFrame,
    feature_columns: list[str],
    r1_params: dict,
    threshold: float,
    label_column: str = "undervalued",
    n_splits: int = 5,
) -> pd.DataFrame:
    """Copy of train with a 0/1 label built from out-of-fold R1 predictions."""
    labelled = train.copy()
    labelled["oof_pred_value"] = out_of_fold_value_predictions(
        train, feature_columns, r1_params, n_splits=n_splits
    )
    labelled[label_column] = label_undervalued(
        labelled, "oof_pred_value", "next_value_eur", threshold
    )
    return labelled


def add_labels_from_model(
    frame: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    threshold: float,
    label_column: str = "undervalued",
) -> pd.DataFrame:
    """Copy of frame with a 0/1 label from a fitted R1 model (for val and test rows)."""
    labelled = frame.copy()
    log_prediction = model.predict(labelled[feature_columns])
    labelled["r1_pred_value"] = np.clip(np.expm1(log_prediction), 0, None)
    labelled[label_column] = label_undervalued(
        labelled, "r1_pred_value", "next_value_eur", threshold
    )
    return labelled


def undervalued_feature_columns(feature_columns: list[str]) -> list[str]:
    """C1 inputs: the R1 stats plus the player's last value (a price-versus-stats gap, not a forecast)."""
    return feature_columns + ["prev_value_eur"]


def fit_undervalued_classifier(
    train: pd.DataFrame,
    feature_columns: list[str],
    label_column: str = "undervalued",
    random_state: int = RANDOM_STATE,
    param_grid: dict | None = None,
    val: pd.DataFrame | None = None,
) -> Any:
    """C1: boosted classifier for P(undervalued). Grid on val by PR AUC, never on test."""
    # Piece 1: guards
    if label_column in feature_columns:
        raise InvalidParameterError("The label cannot be one of the features.")
    if not (train["split"] == "train").all():
        raise InvalidParameterError("C1 must be fit on train rows only.")
    if val is None or not (val["split"] == "val").all():
        raise InvalidParameterError("C1 needs validation rows (split == 'val') to choose its settings.")
    if label_column not in train.columns or label_column not in val.columns:
        raise InvalidParameterError("Train and validation rows both need the label column.")

    # Piece 2: try every combination, keep the best PR AUC on validation
    grid = param_grid or DEFAULT_CLASSIFIER_GRID
    names = list(grid)
    best_key, best_model, best_params = None, None, None
    for values in product(*grid.values()):
        params = dict(zip(names, values))
        model = HistGradientBoostingClassifier(
            **params, random_state=random_state, early_stopping=False
        )
        model.fit(train[feature_columns], train[label_column])
        probability = model.predict_proba(val[feature_columns])[:, 1]
        result = classification_metrics(val[label_column], probability)
        key = (-result["pr_auc"], result["brier"])
        if best_key is None or key < best_key:
            best_key, best_model, best_params = key, model, params

    # Piece 3: stash the winning settings on the model and return it
    best_model.best_params_ = best_params
    return best_model


METRIC_ORDER = [
    "mae_eur", "rmse_eur", "mae_log", "rmse_log", "spearman",
    "pr_auc", "roc_auc", "brier", "prevalence", "n",
]


def compare_value_models(results: dict[str, dict]) -> pd.DataFrame:
    """One row per setup, one column per metric; a metric a setup lacks stays empty (NaN)."""
    # Piece 1: guards
    if not results:
        raise InvalidParameterError("Give at least one setup to compare.")
    if not all(isinstance(metrics, dict) for metrics in results.values()):
        raise InvalidParameterError("Each setup must map to a metrics dictionary.")

    # Piece 2: setup names become rows, metric names become columns
    table = pd.DataFrame.from_dict(results, orient="index")
    table.index.name = "setup"

    # Piece 3: locked metric order first, any extra keys after
    first = [name for name in METRIC_ORDER if name in table.columns]
    rest = [name for name in table.columns if name not in METRIC_ORDER]
    return table[first + rest]


def predict_player_scores(
    model: Any,
    player_seasons: pd.DataFrame,
    feature_columns: list[str],
    classifier: Any = None,
) -> pd.DataFrame:
    """Columns: player_id, season, split, pred_value, p_undervalued, optional archetype."""
    frame = add_position_dummies(player_seasons)
    log_prediction = model.predict(frame[feature_columns])

    scores = frame[["player_id", "season", "split"]].copy()
    scores["pred_value"] = np.clip(np.expm1(log_prediction), 0, None)
    scores["p_undervalued"] = np.nan
    if classifier is not None:
        classifier_columns = list(getattr(classifier, "feature_names_in_", feature_columns))
        scores["p_undervalued"] = classifier.predict_proba(frame[classifier_columns])[:, 1]
    return scores


def fit_r1_and_c1(
    table: pd.DataFrame, feature_columns: list[str], with_last_value: bool = True
) -> tuple[Any, Any, float]:
    """Fit R1 (stats only), freeze the threshold on val, label honestly, fit C1.

    C1 also sees the last value unless `with_last_value` is False (the stats-only baseline).
    """
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]

    r1 = fit_gradient_boosting_value(train, feature_columns, val=val)
    val_scored = val.assign(
        r1_pred_value=np.clip(np.expm1(r1.predict(val[feature_columns])), 0, None)
    )
    threshold = freeze_undervalued_threshold(val_scored, "r1_pred_value", "next_value_eur")

    train_labelled = add_undervalued_labels(train, feature_columns, r1.best_params_, threshold)
    val_labelled = add_labels_from_model(val, r1, feature_columns, threshold)
    c1_columns = undervalued_feature_columns(feature_columns) if with_last_value else feature_columns
    c1 = fit_undervalued_classifier(train_labelled, c1_columns, val=val_labelled)
    return r1, c1, threshold


def export_player_scores(report_split: str | None = "val") -> Path:
    """Write the scores file, plus the experiment report on `report_split` (pipeline: score).

    Default "val" writes *_val files. Only the final run passes "test", which writes the
    canonical files. None skips the report. The scores never depend on the report.
    """
    from src.modeling.report import build_experiment_report, write_experiment_report

    table = add_position_dummies(pd.read_parquet(SPLIT_TABLE))
    columns = ridge_feature_columns()

    r1, c1, _ = fit_r1_and_c1(table, columns)
    scores = predict_player_scores(r1, table, columns, classifier=c1)

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(SCORES_PATH, index=False)

    if report_split is not None:
        appearances = pd.read_csv(
            DATA_RAW / "appearances.csv",
            usecols=["player_id", "date", "minutes_played", "goals", "assists", "yellow_cards", "red_cards"],
        )
        write_experiment_report(
            build_experiment_report(table, columns, report_split, appearances=appearances)
        )
    return SCORES_PATH
