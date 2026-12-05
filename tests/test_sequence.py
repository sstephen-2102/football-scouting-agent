"""Member B — S1 sequence windows, LSTM / 1D-CNN fits and the S1-vs-R1 comparison (toy data)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.common.exceptions import InvalidParameterError
from src.modeling import sequence
from src.modeling.sequence import (
    compare_sequence_to_tabular,
    fit_conv1d_value,
    fit_lstm_value,
    fit_tabular_value,
    last_k_appearance_windows,
)


def _appearances(rows: list[tuple]) -> pd.DataFrame:
    columns = ["player_id", "date", "minutes_played", "goals", "assists", "yellow_cards", "red_cards"]
    return pd.DataFrame(rows, columns=columns)


def _player_seasons(**columns) -> pd.DataFrame:
    frame = pd.DataFrame(columns)
    return frame


def test_windows_keep_the_last_k_appearances_oldest_first_and_pad_on_the_left() -> None:
    apps = _appearances(
        [(1, "2021-08-01", 90, 1, 0, 0, 0), (1, "2022-01-10", 45, 0, 1, 0, 0), (1, "2022-07-15", 90, 2, 0, 0, 0)]
    )
    seasons = _player_seasons(player_id=[1], season=[2021], log_next_value=[15.0])
    windows, y = last_k_appearance_windows(apps, seasons, k=4)
    assert windows.shape == (1, 4, 5)
    assert np.all(windows[0, :1] == 0)  # left padding
    # Cutoff for 2021 is 30 June 2022, so the 2022-07-15 appearance is excluded.
    assert list(windows[0, 2:, 0]) == [90, 45]
    assert list(y) == [15.0]


def test_appearances_after_the_season_cutoff_never_enter_a_window() -> None:
    apps = _appearances(
        [(7, "2023-06-30", 10, 0, 0, 0, 0), (7, "2023-07-01", 99, 9, 9, 9, 9)]
    )
    seasons = _player_seasons(player_id=[7], season=[2022], log_next_value=[12.0])
    windows, _ = last_k_appearance_windows(apps, seasons, k=3)
    assert windows[0, -1, 0] == 10  # the cutoff day itself is included
    assert windows[0, :, 1:].sum() == 0  # the 2023-07-01 goal/assist/card row is excluded


def test_rows_without_a_next_season_value_are_dropped_and_unknown_players_are_zero() -> None:
    apps = _appearances([(1, "2021-09-01", 90, 1, 0, 0, 0)])
    seasons = _player_seasons(
        player_id=[1, 2, 3], season=[2021, 2021, 2021], log_next_value=[10.0, 11.0, np.nan]
    )
    windows, y = last_k_appearance_windows(apps, seasons, k=2)
    assert windows.shape == (2, 2, 5)  # player 3 has no target and is dropped
    assert list(y.index) == [0, 1]
    assert windows[1].sum() == 0  # player 2 has no appearances at all


def test_window_inputs_are_validated() -> None:
    apps = _appearances([(1, "2021-09-01", 90, 1, 0, 0, 0)])
    seasons = _player_seasons(player_id=[1], season=[2021], log_next_value=[10.0])
    with pytest.raises(InvalidParameterError):
        last_k_appearance_windows(apps, seasons, k=0)
    with pytest.raises(InvalidParameterError):
        last_k_appearance_windows(apps.drop(columns=["goals"]), seasons)
    with pytest.raises(InvalidParameterError):
        last_k_appearance_windows(apps, seasons.drop(columns=["season"]))


def _toy_signal(n: int = 240, k: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    windows = rng.uniform(0, 90, size=(n, k, 5)).astype(np.float32)
    windows[:, :, 1:] = rng.integers(0, 3, size=(n, k, 4))
    target = np.log1p(windows[:, :, 0].mean(axis=1) * 1e5) + rng.normal(0, 0.1, n)
    return windows, target.astype(np.float32)


@pytest.mark.parametrize("fit", [fit_lstm_value, fit_conv1d_value])
def test_both_sequence_models_learn_a_simple_signal_and_predict_log_values(fit) -> None:
    windows, target = _toy_signal()
    train, test = slice(0, 180), slice(180, None)
    model = fit(windows[train], target[train], dropout=0.2, random_state=1)
    predicted = model.predict(windows[test])
    assert predicted.shape == (len(windows) - 180,)
    assert np.all(np.isfinite(predicted))
    assert spearmanr(predicted, target[test]).statistic > 0.5
    assert len(model.train_losses) > 0


@pytest.mark.parametrize("fit", [fit_lstm_value, fit_conv1d_value])
def test_sequence_models_require_a_valid_dropout_and_matching_targets(fit) -> None:
    windows, target = _toy_signal(n=20)
    with pytest.raises(InvalidParameterError):
        fit(windows, target, dropout=1.0)
    with pytest.raises(InvalidParameterError):
        fit(windows, target[:-1])


def test_predict_rejects_windows_with_the_wrong_channels() -> None:
    windows, target = _toy_signal(n=30)
    model = fit_lstm_value(windows, target, random_state=2)
    with pytest.raises(InvalidParameterError):
        model.predict(windows[:, :, :3])


def test_comparison_names_the_winner_on_test_spearman() -> None:
    s1 = {"spearman": 0.61, "n": 50, "mae_eur": 1.0}
    r1 = {"spearman": 0.55, "n": 50, "mae_eur": 2.0}
    result = compare_sequence_to_tabular(s1, r1)
    assert result["winner"] == "S1"
    assert result["S1"] is s1 and result["R1"] is r1
    assert compare_sequence_to_tabular(r1, s1)["winner"] == "R1"
    assert compare_sequence_to_tabular(s1, dict(s1))["winner"] == "tie"
    # Gaps below 0.001 match the three-decimal Spearmans in the board and paper.
    near = {"spearman": 0.699558466, "n": 50, "mae_eur": 1.0}
    almost = {"spearman": 0.699398724, "n": 50, "mae_eur": 1.0}
    assert compare_sequence_to_tabular(near, almost)["winner"] == "tie"


def test_comparison_refuses_different_player_sets() -> None:
    with pytest.raises(InvalidParameterError):
        compare_sequence_to_tabular({"spearman": 0.5, "n": 40}, {"spearman": 0.4, "n": 41})


def test_tabular_branch_needs_static_features_at_predict_time() -> None:
    windows, target = _toy_signal(n=30)
    static = np.column_stack([target, target * 2.0])
    model = fit_lstm_value(windows, target, random_state=2, static_train=static)
    with pytest.raises(InvalidParameterError):
        model.predict(windows)
    assert model.predict(windows, static=static).shape == (30,)


def test_tabular_branch_handles_missing_values_and_refuses_bad_shapes() -> None:
    windows, target = _toy_signal(n=30)
    static = np.column_stack([target, target * 2.0])
    static[::4, 1] = np.nan  # missing tabular values become the training mean
    model = fit_lstm_value(windows, target, random_state=2, static_train=static)
    predictions = model.predict(windows, static=static)
    assert np.all(np.isfinite(predictions))
    with pytest.raises(InvalidParameterError):
        fit_lstm_value(windows, target, static_train=static[:-1])
    with pytest.raises(InvalidParameterError):
        model.predict(windows, static=static[:, :1])


def test_plain_model_refuses_static_features() -> None:
    windows, target = _toy_signal(n=30)
    model = fit_lstm_value(windows, target, random_state=2)
    with pytest.raises(InvalidParameterError):
        model.predict(windows, static=np.zeros((30, 2)))
    with pytest.raises(InvalidParameterError):
        fit_conv1d_value(windows, target, static_train=np.zeros((30, 2)))


def test_tabular_only_control_uses_features_and_refuses_bad_shapes() -> None:
    windows, target = _toy_signal(n=30)
    static = np.column_stack([target, target * 2.0])
    static[::4, 1] = np.nan  # missing values become the training mean, as in the LSTM branch
    control = fit_tabular_value(static, target, random_state=2)
    predictions = control.predict(static)
    assert predictions.shape == (30,)
    assert np.all(np.isfinite(predictions))
    assert len(control.train_losses) == sequence.EPOCHS
    with pytest.raises(InvalidParameterError):
        control.predict(static[:, :1])
    with pytest.raises(InvalidParameterError):
        fit_tabular_value(static[:-1], target)
    with pytest.raises(InvalidParameterError):
        fit_tabular_value(static, target, dropout=1.0)


def test_tabular_only_control_learns_the_tabular_signal() -> None:
    windows, target = _toy_signal(n=60)
    static = np.column_stack([target, target * 2.0])
    control = fit_tabular_value(static, target, random_state=3)
    assert spearmanr(control.predict(static), target).statistic > 0.5
