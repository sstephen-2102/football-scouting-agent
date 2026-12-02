"""Member B — permutation importance and the scorecard field choice."""

import numpy as np
import pandas as pd
import pytest

from src.common.exceptions import InvalidParameterError
from src.modeling.importance import (
    permutation_importance_table,
    select_scorecard_features,
)
from src.modeling.value import (
    add_position_dummies,
    fit_ridge_value,
    ridge_feature_columns,
)


def _toy_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)

    def make(rows: int) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "player_id": np.arange(rows),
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
        frame["log_next_value"] = 14 + 2.0 * frame["goals_per90"] + rng.normal(0, 0.1, rows)
        return add_position_dummies(frame)

    return make(120), make(60)


def test_importance_table_ranks_the_driving_feature_first() -> None:
    train, val = _toy_frames()
    columns = ridge_feature_columns()
    model = fit_ridge_value(train, columns)
    table = permutation_importance_table(model, val[columns], val["log_next_value"], n_repeats=5)
    assert list(table.columns) == ["feature", "importance_mean", "importance_std"]
    assert len(table) == len(columns)
    assert table["feature"].iloc[0] == "goals_per90"
    assert table["importance_mean"].is_monotonic_decreasing


def test_importance_table_rejects_bad_input() -> None:
    train, val = _toy_frames()
    columns = ridge_feature_columns()
    model = fit_ridge_value(train, columns)
    with pytest.raises(InvalidParameterError):
        permutation_importance_table(model, val[columns], val["log_next_value"].iloc[:10])
    with pytest.raises(InvalidParameterError):
        permutation_importance_table(model, val[columns], val["log_next_value"], n_repeats=0)


def _importance(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"feature": names, "importance_mean": np.arange(len(names), 0, -1, dtype=float)}
    )


def test_scorecard_takes_the_top_k_and_clips_k_to_six_to_eight() -> None:
    importance = _importance([f"f{i}" for i in range(12)])
    assert select_scorecard_features(importance, k=8) == [f"f{i}" for i in range(8)]
    assert len(select_scorecard_features(importance, k=3)) == 6
    assert len(select_scorecard_features(importance, k=20)) == 8


def test_scorecard_uses_member_c_ranking_only_when_it_has_six_names() -> None:
    importance = _importance([f"f{i}" for i in range(12)])
    ranking = [f"r{i}" for i in range(9)]
    assert select_scorecard_features(importance, k=7, ranking=ranking) == ranking[:7]
    short = ["r0", "r1", "r2"]
    assert select_scorecard_features(importance, k=7, ranking=short) == [f"f{i}" for i in range(7)]


def test_scorecard_rejects_a_bad_table_or_too_few_features() -> None:
    with pytest.raises(InvalidParameterError):
        select_scorecard_features(pd.DataFrame({"feature": ["a"]}))
    with pytest.raises(InvalidParameterError):
        select_scorecard_features(_importance(["a", "b", "c"]))
