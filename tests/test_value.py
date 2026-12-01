"""Member B — R0 ridge: feature frame, fit guards and the scores table."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common.exceptions import InvalidParameterError
from src.modeling.value import (
    POSITIONS,
    add_labels_from_model,
    add_position_dummies,
    add_undervalued_labels,
    compare_value_models,
    evaluate_on_split,
    fit_gradient_boosting_value,
    fit_ridge_value,
    fit_undervalued_classifier,
    freeze_undervalued_threshold,
    label_undervalued,
    out_of_fold_value_predictions,
    persistence_baseline,
    predict_player_scores,
    ridge_feature_columns,
    undervalued_feature_columns,
)


def _toy_table(rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "player_id": np.arange(rows),
            "season": 2018 + np.arange(rows) % 5,
            "split": "train",
            "position": rng.choice(["Attack", "Defender", "Midfield"], size=rows),
            "minutes": rng.uniform(500, 3000, rows),
            "goals_per90": rng.uniform(0, 1, rows),
            "assists_per90": rng.uniform(0, 1, rows),
            "yellow_per90": rng.uniform(0, 0.5, rows),
            "red_per90": rng.uniform(0, 0.1, rows),
            "age": rng.uniform(18, 36, rows),
            "height_in_cm": rng.uniform(165, 200, rows),
            "n_appearances": rng.integers(10, 38, rows),
        }
    )
    table["log_next_value"] = 14 + 0.5 * table["goals_per90"] + rng.normal(0, 0.1, rows)
    return table


def test_position_dummies_tick_exactly_one_box_per_row() -> None:
    table = _toy_table()
    table.loc[0, "position"] = None
    frame = add_position_dummies(table)
    boxes = [f"pos_{name}" for name in POSITIONS]
    assert list(frame[boxes].sum(axis=1).unique()) == [1]
    assert frame.loc[0, "pos_Missing"] == 1
    assert "pos_Attack" not in table.columns  # the caller's table is untouched


def test_feature_list_has_thirteen_columns() -> None:
    assert len(ridge_feature_columns()) == 13


def test_fit_rejects_the_target_as_a_feature() -> None:
    table = add_position_dummies(_toy_table())
    with pytest.raises(InvalidParameterError):
        fit_ridge_value(table, ridge_feature_columns() + ["log_next_value"])


def test_fit_rejects_non_training_rows() -> None:
    table = add_position_dummies(_toy_table())
    table.loc[0, "split"] = "val"
    with pytest.raises(InvalidParameterError):
        fit_ridge_value(table, ridge_feature_columns())


def test_scores_table_follows_the_contract() -> None:
    table = _toy_table()
    columns = ridge_feature_columns()
    model = fit_ridge_value(add_position_dummies(table), columns)
    scores = predict_player_scores(model, table, columns)
    assert list(scores.columns) == ["player_id", "season", "split", "pred_value", "p_undervalued"]
    assert len(scores) == len(table)
    assert (scores["pred_value"] >= 0).all()
    assert scores["p_undervalued"].isna().all()

def _value_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train", "val", "val", "descriptive"],
            "prev_value_eur": [100, 100, 200, 300],
            "next_value_eur": [120, 110, 180, np.nan],
        }
    )


def test_persistence_baseline_returns_the_last_known_value() -> None:
    table = _value_table()
    assert list(persistence_baseline(table)) == [100, 100, 200, 300]


def test_evaluate_on_split_uses_only_that_split() -> None:
    table = _value_table()
    result = evaluate_on_split(table, persistence_baseline(table), "val")
    assert result["n"] == 2
    assert result["mae_eur"] == pytest.approx(15.0)


def test_evaluate_rejects_the_descriptive_split() -> None:
    table = _value_table()
    with pytest.raises(InvalidParameterError):
        evaluate_on_split(table, persistence_baseline(table), "descriptive")
def _toy_split_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = add_position_dummies(_toy_table(60))
    val = add_position_dummies(_toy_table(30))
    val["split"] = "val"
    val["next_value_eur"] = np.expm1(val["log_next_value"])
    return train, val


SMALL_GRID = {"max_depth": [2, 3], "learning_rate": [0.1], "max_iter": [20]}


def test_boosting_rejects_target_in_features() -> None:
    train, val = _toy_split_frames()
    with pytest.raises(InvalidParameterError):
        fit_gradient_boosting_value(
            train, ridge_feature_columns() + ["log_next_value"], param_grid=SMALL_GRID, val=val
        )


def test_boosting_rejects_non_train_rows() -> None:
    train, val = _toy_split_frames()
    train.loc[train.index[0], "split"] = "test"
    with pytest.raises(InvalidParameterError):
        fit_gradient_boosting_value(train, ridge_feature_columns(), param_grid=SMALL_GRID, val=val)


def test_boosting_needs_validation_rows() -> None:
    train, val = _toy_split_frames()
    with pytest.raises(InvalidParameterError):
        fit_gradient_boosting_value(train, ridge_feature_columns(), param_grid=SMALL_GRID)
    val.loc[val.index[0], "split"] = "test"
    with pytest.raises(InvalidParameterError):
        fit_gradient_boosting_value(train, ridge_feature_columns(), param_grid=SMALL_GRID, val=val)


def test_boosting_returns_model_with_best_params_from_the_grid() -> None:
    train, val = _toy_split_frames()
    model = fit_gradient_boosting_value(
        train, ridge_feature_columns(), param_grid=SMALL_GRID, val=val
    )
    assert model.best_params_["max_depth"] in SMALL_GRID["max_depth"]
    assert model.best_params_["learning_rate"] == 0.1
    assert model.predict(val[ridge_feature_columns()]).shape == (len(val),)

def _label_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": "val",
            "pred": [10.0, 10.0, 10.0, 0.0, 5.0],
            "actual": [12.0, 9.0, 6.0, 3.0, 4.0],
        },
        index=[7, 8, 9, 10, 11],
    )


def test_threshold_is_one_plus_uplift() -> None:
    assert freeze_undervalued_threshold(_label_frame(), "pred", "actual") == pytest.approx(1.2)


def test_threshold_rejects_non_val_rows() -> None:
    frame = _label_frame()
    frame.loc[7, "split"] = "test"
    with pytest.raises(InvalidParameterError):
        freeze_undervalued_threshold(frame, "pred", "actual")


def test_label_follows_the_frozen_rule() -> None:
    labels = label_undervalued(_label_frame(), "pred", "actual", 1.2)
    # priced above the stats (12 vs 10) -> 0, 9 x 1.2 = 10.8 > 10 -> 0, 6 x 1.2 = 7.2 <= 10 -> 1,
    # zero prediction -> 0, 4 x 1.2 = 4.8 <= 5 -> 1
    assert labels.tolist() == [0, 0, 1, 0, 1]
    assert list(labels.index) == [7, 8, 9, 10, 11]


def _toy_train_with_players() -> pd.DataFrame:
    train = add_position_dummies(_toy_table(60))
    train["player_id"] = np.arange(60) % 12
    train["next_value_eur"] = np.expm1(train["log_next_value"])
    return train


OOF_PARAMS = {"max_depth": 2, "learning_rate": 0.1, "max_iter": 20}


def test_out_of_fold_predictions_cover_every_train_row() -> None:
    train = _toy_train_with_players()
    predicted = out_of_fold_value_predictions(train, ridge_feature_columns(), OOF_PARAMS)
    assert predicted.index.equals(train.index)
    assert predicted.notna().all()
    assert (predicted >= 0).all()


def test_out_of_fold_rejects_non_train_rows() -> None:
    train = _toy_train_with_players()
    train.loc[train.index[0], "split"] = "val"
    with pytest.raises(InvalidParameterError):
        out_of_fold_value_predictions(train, ridge_feature_columns(), OOF_PARAMS)


def test_add_undervalued_labels_adds_a_binary_column() -> None:
    train = _toy_train_with_players()
    labelled = add_undervalued_labels(train, ridge_feature_columns(), OOF_PARAMS, 1.2)
    assert set(labelled["undervalued"].unique()) <= {0, 1}
    assert "undervalued" not in train.columns
    assert len(labelled) == len(train)


def _toy_label_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    train, val = _toy_split_frames()
    train["undervalued"] = rng.integers(0, 2, len(train))
    val["undervalued"] = rng.integers(0, 2, len(val))
    return train, val


CLASSIFIER_GRID = {"max_depth": [2, 3], "learning_rate": [0.1], "max_iter": [20]}


def test_classifier_rejects_label_in_features() -> None:
    train, val = _toy_label_frames()
    with pytest.raises(InvalidParameterError):
        fit_undervalued_classifier(
            train, ridge_feature_columns() + ["undervalued"], param_grid=CLASSIFIER_GRID, val=val
        )


def test_classifier_rejects_non_train_rows_and_missing_validation() -> None:
    train, val = _toy_label_frames()
    with pytest.raises(InvalidParameterError):
        fit_undervalued_classifier(train, ridge_feature_columns(), param_grid=CLASSIFIER_GRID)
    train.loc[train.index[0], "split"] = "test"
    with pytest.raises(InvalidParameterError):
        fit_undervalued_classifier(
            train, ridge_feature_columns(), param_grid=CLASSIFIER_GRID, val=val
        )


def test_classifier_returns_probabilities_and_best_params() -> None:
    train, val = _toy_label_frames()
    model = fit_undervalued_classifier(
        train, ridge_feature_columns(), param_grid=CLASSIFIER_GRID, val=val
    )
    assert model.best_params_["max_depth"] in CLASSIFIER_GRID["max_depth"]
    probability = model.predict_proba(val[ridge_feature_columns()])[:, 1]
    assert probability.shape == (len(val),)
    assert ((probability >= 0) & (probability <= 1)).all()


def test_add_labels_from_model_uses_the_frozen_rule() -> None:
    class _Fixed:
        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            return np.log1p(np.full(len(frame), 10.0))

    frame = pd.DataFrame({"next_value_eur": [13.0, 11.0, 6.0], "x": [0, 0, 0]})
    labelled = add_labels_from_model(frame, _Fixed(), ["x"], 1.2)
    assert labelled["undervalued"].tolist() == [0, 0, 1]
    assert "undervalued" not in frame.columns


def test_scores_fill_p_undervalued_when_a_classifier_is_given() -> None:
    table = add_position_dummies(_toy_table(60))
    columns = ridge_feature_columns()
    model = fit_ridge_value(table, columns)

    class _FixedProba:
        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            return np.column_stack([np.full(len(frame), 0.7), np.full(len(frame), 0.3)])

    with_classifier = predict_player_scores(model, table, columns, classifier=_FixedProba())
    assert with_classifier["p_undervalued"].tolist() == [0.3] * len(table)
    without = predict_player_scores(model, table, columns)
    assert without["p_undervalued"].isna().all()


def test_classifier_inputs_add_last_value_and_r1_never_sees_it() -> None:
    assert "prev_value_eur" not in ridge_feature_columns()
    columns = undervalued_feature_columns(ridge_feature_columns())
    assert columns == ridge_feature_columns() + ["prev_value_eur"]
    assert len(ridge_feature_columns()) == 13


def test_scores_use_the_columns_the_classifier_was_fitted_on() -> None:
    table = add_position_dummies(_toy_table(60))
    columns = ridge_feature_columns()
    model = fit_ridge_value(table, columns)
    subset = columns[:3]
    labels = np.arange(len(table)) % 2
    classifier = HistGradientBoostingClassifier(max_iter=5).fit(table[subset], labels)
    scores = predict_player_scores(model, table, columns, classifier=classifier)
    assert scores["p_undervalued"].between(0, 1).all()


def test_comparison_table_has_one_row_per_setup_in_locked_column_order() -> None:
    results = {
        "R1": {"n": 10, "spearman": 0.5, "mae_eur": 1.0},
        "C1": {"n": 10, "brier": 0.2, "pr_auc": 0.6},
    }
    table = compare_value_models(results)
    assert list(table.index) == ["R1", "C1"]
    assert list(table.columns) == ["mae_eur", "spearman", "pr_auc", "brier", "n"]


def test_comparison_table_leaves_missing_metrics_empty() -> None:
    table = compare_value_models({"R1": {"mae_eur": 1.0}, "C1": {"pr_auc": 0.6}})
    assert np.isnan(table.loc["R1", "pr_auc"])
    assert np.isnan(table.loc["C1", "mae_eur"])


def test_comparison_table_rejects_empty_and_non_dictionary_input() -> None:
    with pytest.raises(InvalidParameterError):
        compare_value_models({})
    with pytest.raises(InvalidParameterError):
        compare_value_models({"R1": 0.5})
