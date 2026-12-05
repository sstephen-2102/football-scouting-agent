"""Member B — the experiment report on a toy table (validation split only)."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from src.common.exceptions import InvalidParameterError
from src.modeling.report import build_experiment_report, write_experiment_report
from src.modeling.value import (
    add_position_dummies,
    export_player_scores,
    ridge_feature_columns,
)


def _toy_experiment_table(rows: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    table = pd.DataFrame(
        {
            "player_id": np.arange(rows),
            "season": 2018 + np.arange(rows) % 5,
            "split": ["train"] * 90 + ["val"] * 30 + ["test"] * 30,
            "position": rng.choice(["Attack", "Defender", "Midfield"], size=rows),
            "minutes": rng.uniform(500, 3000, rows),
            "goals_per90": rng.uniform(0, 1, rows),
            "assists_per90": rng.uniform(0, 1, rows),
            "yellow_per90": rng.uniform(0, 0.5, rows),
            "red_per90": rng.uniform(0, 0.1, rows),
            "age": rng.uniform(18, 36, rows),
            "height_in_cm": rng.uniform(165, 200, rows),
            "n_appearances": rng.integers(10, 38, rows),
            "prev_value_eur": rng.uniform(1e6, 2e7, rows),
        }
    )
    table["log_next_value"] = np.log1p(table["prev_value_eur"]) + rng.normal(0, 0.8, rows)
    table["next_value_eur"] = np.expm1(table["log_next_value"])
    return add_position_dummies(table)


@pytest.fixture(scope="module")
def report() -> dict:
    return build_experiment_report(_toy_experiment_table(), ridge_feature_columns(), "val")


def test_report_has_one_row_per_setup(report: dict) -> None:
    assert list(report["comparison"].index) == [
        "Persistence",
        "R0",
        "R1",
        "R1_plus_last_value",
        "R1_scorecard",
        "C1_stats_only",
        "C1_stats_plus_last_value",
    ]
    assert report["comparison"].loc["R1", "n"] == 30
    assert report["comparison"].loc["C1_stats_only", "pr_auc"] > 0


def test_report_records_the_settings_and_a_six_to_eight_field_scorecard(report: dict) -> None:
    assert report["params"]["report_split"] == "val"
    assert 6 <= len(report["params"]["scorecard_features"]) <= 8
    assert "prev_value_eur" not in report["params"]["scorecard_features"]
    assert report["params"]["undervalued_threshold"] == pytest.approx(1.2)


def test_report_rejects_the_train_split() -> None:
    with pytest.raises(InvalidParameterError):
        build_experiment_report(_toy_experiment_table(), ridge_feature_columns(), "train")


def test_validation_report_files_carry_a_val_suffix(report: dict, tmp_path) -> None:
    paths = write_experiment_report(report, tmp_path / "exp", tmp_path / "fig")
    assert [path.name for path in paths] == [
        "model_comparison_val.csv",
        "best_params_val.json",
        "permutation_importance_val.csv",
        "r0_vs_r1_val.png",
        "pr_roc_val.png",
    ]
    assert all(path.stat().st_size > 0 for path in paths)
    assert json.loads(paths[1].read_text())["report_split"] == "val"


def test_only_a_test_report_writes_the_canonical_names(report: dict, tmp_path) -> None:
    paths = write_experiment_report({**report, "split": "test"}, tmp_path / "exp", tmp_path / "fig")
    assert [path.name for path in paths][:2] == ["model_comparison.csv", "best_params.json"]


def test_scores_export_defaults_to_the_validation_report() -> None:
    default = inspect.signature(export_player_scores).parameters["report_split"].default
    assert default == "val"


def _toy_appearances(table: pd.DataFrame, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for player_id in table["player_id"].unique():
        for _ in range(12):
            year = int(rng.integers(2018, 2024))
            date = f"{year}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}"
            rows.append(
                (player_id, date, float(rng.integers(0, 91)), float(rng.integers(0, 3)), float(rng.integers(0, 2)), 0.0, 0.0)
            )
    return pd.DataFrame(
        rows,
        columns=["player_id", "date", "minutes_played", "goals", "assists", "yellow_cards", "red_cards"],
    )


def test_report_adds_s1_rows_on_the_same_players_when_appearances_are_given(monkeypatch) -> None:
    import src.modeling.report as report_mod
    import src.modeling.sequence as sequence

    monkeypatch.setattr(sequence, "EPOCHS", 3)  # the wiring is under test, not the fit
    monkeypatch.setattr(report_mod, "SEQUENCE_SEEDS", (0, 1))
    table = _toy_experiment_table()
    report = build_experiment_report(table, ridge_feature_columns(), "val", appearances=_toy_appearances(table))
    comparison = report["comparison"]
    assert {"S1_LSTM", "S1_Conv1D", "S1_LSTM_plus_tabular", "S1_tabular_only"} <= set(comparison.index)
    assert comparison.loc["S1_LSTM", "n"] == comparison.loc["R1", "n"] == 30
    assert comparison.loc["S1_LSTM_plus_tabular", "n"] == comparison.loc["S1_tabular_only", "n"] == 30
    assert report["params"]["S1_vs_R1"] in {"S1", "R1", "tie"}
    assert report["params"]["S1_plus_tabular_vs_R1"] in {"S1", "R1", "tie"}
    assert report["params"]["S1_plus_tabular_vs_tabular_only"] in {"S1_LSTM_plus_tabular", "S1_tabular_only", "tie"}
    sweep = report["params"]["sequence_seed_sweep"]
    assert sweep["n_seeds"] == 2 and sweep["split"] == "val"
    assert set(report["sequence_seed_sweep"]["seed"]) == {0, 1}
    paths = write_experiment_report(report)
    assert any(path.name == "sequence_seed_sweep_val.csv" for path in paths)


def test_report_without_appearances_has_no_s1_rows(report: dict) -> None:
    assert not any(name.startswith("S1") for name in report["comparison"].index)


def test_sequence_seed_sweep_runs_each_seed(monkeypatch) -> None:
    import src.modeling.report as report_mod
    import src.modeling.sequence as sequence

    monkeypatch.setattr(sequence, "EPOCHS", 2)
    table = _toy_experiment_table()
    frame, summary = report_mod.run_sequence_seed_sweep(
        _toy_appearances(table),
        table,
        ridge_feature_columns(),
        "val",
        seeds=(0, 42),
    )
    assert list(frame["seed"]) == [0, 42]
    assert summary["n_seeds"] == 2
    assert summary["control_matches_or_beats_lstm"] == summary["control_wins"] + summary["ties"]
    assert summary["lstm_wins"] + summary["control_wins"] + summary["ties"] == 2
