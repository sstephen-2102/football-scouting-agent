"""Member B — experiment report: comparison table, settings, importance table and two figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve

from src.common.config import OUTPUTS, RANDOM_STATE, SEQUENCE_SEEDS
from src.common.exceptions import InvalidParameterError
from src.modeling.importance import (
    permutation_importance_table,
    select_scorecard_features,
)
from src.modeling.metrics import classification_metrics, regression_metrics
from src.modeling.sequence import (
    compare_sequence_to_tabular,
    fit_conv1d_value,
    fit_lstm_value,
    fit_tabular_value,
    last_k_appearance_windows,
)
from src.modeling.value import (
    add_labels_from_model,
    compare_value_models,
    evaluate_on_split,
    fit_gradient_boosting_value,
    fit_r1_and_c1,
    fit_ridge_value,
    persistence_baseline,
    undervalued_feature_columns,
)

EXPERIMENTS_DIR = OUTPUTS / "experiments"
FIGURES_DIR = OUTPUTS / "figures"
REPORT_SPLITS = ("val", "test")


def _euros(model: Any, table: pd.DataFrame, columns: list[str]) -> pd.Series:
    """EUR predictions for every row of `table`, clipped at zero."""
    log_prediction = model.predict(table[columns])
    return pd.Series(np.clip(np.expm1(log_prediction), 0, None), index=table.index)


def sequence_setups(
    appearances: pd.DataFrame,
    table: pd.DataFrame,
    split: str,
    feature_columns: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict]:
    """S1 LSTM and 1D-CNN on the same player-seasons as R1, fitted on train, scored on `split`.

    With `feature_columns`, also fits two controls on the same R1 features:
    S1_LSTM_plus_tabular (the LSTM with the features appended) and S1_tabular_only (the same
    head and schedule with no appearance windows). Comparing them shows what the windows add.
    """
    train = table[table["split"] == "train"]
    scored = table[table["split"] == split]
    train_windows, train_target = last_k_appearance_windows(appearances, train)
    scored_windows, scored_target = last_k_appearance_windows(appearances, scored)
    setups: dict[str, dict] = {}
    for name, fit in (("S1_LSTM", fit_lstm_value), ("S1_Conv1D", fit_conv1d_value)):
        model = fit(train_windows, train_target.to_numpy(), random_state=random_state)
        predicted = pd.Series(np.clip(np.expm1(model.predict(scored_windows)), 0, None), index=scored_target.index)
        setups[name] = regression_metrics(table.loc[scored_target.index, "next_value_eur"], predicted)
    if feature_columns:
        train_static = table.loc[train_target.index, feature_columns].to_numpy(dtype=np.float32)
        scored_static = table.loc[scored_target.index, feature_columns].to_numpy(dtype=np.float32)
        model = fit_lstm_value(
            train_windows,
            train_target.to_numpy(),
            static_train=train_static,
            random_state=random_state,
        )
        predicted = pd.Series(
            np.clip(np.expm1(model.predict(scored_windows, static=scored_static)), 0, None),
            index=scored_target.index,
        )
        setups["S1_LSTM_plus_tabular"] = regression_metrics(
            table.loc[scored_target.index, "next_value_eur"], predicted
        )
        control = fit_tabular_value(train_static, train_target.to_numpy(), random_state=random_state)
        predicted = pd.Series(
            np.clip(np.expm1(control.predict(scored_static)), 0, None),
            index=scored_target.index,
        )
        setups["S1_tabular_only"] = regression_metrics(
            table.loc[scored_target.index, "next_value_eur"], predicted
        )
    return setups


def run_sequence_seed_sweep(
    appearances: pd.DataFrame,
    table: pd.DataFrame,
    feature_columns: list[str],
    split: str,
    seeds: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit the window-check nets on each seed; return per-seed rows and a summary for the board.

    Primary claim is made on validation. The same seeds on test are a confirmation only.
    Windows are built once; only the network init and shuffle change with the seed.
    """
    if seeds is None:
        seeds = SEQUENCE_SEEDS
    if not seeds:
        raise InvalidParameterError("Give at least one seed for the sequence sweep.")
    train = table[table["split"] == "train"]
    scored = table[table["split"] == split]
    train_windows, train_target = last_k_appearance_windows(appearances, train)
    scored_windows, scored_target = last_k_appearance_windows(appearances, scored)
    train_static = table.loc[train_target.index, feature_columns].to_numpy(dtype=np.float32)
    scored_static = table.loc[scored_target.index, feature_columns].to_numpy(dtype=np.float32)
    y_true = table.loc[scored_target.index, "next_value_eur"]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        lstm = fit_lstm_value(
            train_windows,
            train_target.to_numpy(),
            static_train=train_static,
            random_state=int(seed),
        )
        lstm_pred = pd.Series(
            np.clip(np.expm1(lstm.predict(scored_windows, static=scored_static)), 0, None),
            index=scored_target.index,
        )
        lstm_metrics = regression_metrics(y_true, lstm_pred)

        control = fit_tabular_value(train_static, train_target.to_numpy(), random_state=int(seed))
        control_pred = pd.Series(
            np.clip(np.expm1(control.predict(scored_static)), 0, None),
            index=scored_target.index,
        )
        control_metrics = regression_metrics(y_true, control_pred)

        window = compare_sequence_to_tabular(lstm_metrics, control_metrics)
        window_winner = {
            "S1": "S1_LSTM_plus_tabular",
            "R1": "S1_tabular_only",
            "tie": "tie",
        }[window["winner"]]
        rows.append(
            {
                "seed": int(seed),
                "split": split,
                "S1_LSTM_plus_tabular_spearman": lstm_metrics["spearman"],
                "S1_LSTM_plus_tabular_mae_eur": lstm_metrics["mae_eur"],
                "S1_tabular_only_spearman": control_metrics["spearman"],
                "S1_tabular_only_mae_eur": control_metrics["mae_eur"],
                "spearman_gap_lstm_minus_control": window["spearman_gap"],
                "window_check_winner": window_winner,
            }
        )

    frame = pd.DataFrame(rows)
    control_wins = int((frame["window_check_winner"] == "S1_tabular_only").sum())
    lstm_wins = int((frame["window_check_winner"] == "S1_LSTM_plus_tabular").sum())
    ties = int((frame["window_check_winner"] == "tie").sum())
    summary = {
        "split": split,
        "seeds": [int(seed) for seed in seeds],
        "n_seeds": len(seeds),
        "S1_LSTM_plus_tabular_spearman_mean": float(frame["S1_LSTM_plus_tabular_spearman"].mean()),
        "S1_LSTM_plus_tabular_spearman_std": float(frame["S1_LSTM_plus_tabular_spearman"].std(ddof=0)),
        "S1_tabular_only_spearman_mean": float(frame["S1_tabular_only_spearman"].mean()),
        "S1_tabular_only_spearman_std": float(frame["S1_tabular_only_spearman"].std(ddof=0)),
        "spearman_gap_mean": float(frame["spearman_gap_lstm_minus_control"].mean()),
        "spearman_gap_std": float(frame["spearman_gap_lstm_minus_control"].std(ddof=0)),
        "control_wins": control_wins,
        "lstm_wins": lstm_wins,
        "ties": ties,
        "control_matches_or_beats_lstm": control_wins + ties,
    }
    return frame, summary


def build_experiment_report(
    table: pd.DataFrame,
    feature_columns: list[str],
    split: str,
    appearances: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit every setup on train, choose settings on val, and score them on `split`.

    Use split="val" while building; split="test" is opened once, in the final run.
    Pass `appearances` to add the S1 sequence setups; without it the report has no S1 rows.
    """
    # Piece 1: guard the split
    if split not in REPORT_SPLITS:
        raise InvalidParameterError("Report on the 'val' or 'test' split only.")
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]
    scored_rows = table[table["split"] == split]

    # Piece 2: regression setups (persistence, R0, R1, the last-value ablation, the scorecard)
    results: dict[str, dict] = {}
    params: dict[str, Any] = {"report_split": split}
    results["Persistence"] = evaluate_on_split(table, persistence_baseline(table), split)

    r0 = fit_ridge_value(train, feature_columns)
    results["R0"] = evaluate_on_split(table, _euros(r0, table, feature_columns), split)

    r1 = fit_gradient_boosting_value(train, feature_columns, val=val)
    results["R1"] = evaluate_on_split(table, _euros(r1, table, feature_columns), split)
    params["R1"] = r1.best_params_

    last_columns = undervalued_feature_columns(feature_columns)
    r1_last = fit_gradient_boosting_value(train, last_columns, val=val)
    results["R1_plus_last_value"] = evaluate_on_split(
        table, _euros(r1_last, table, last_columns), split
    )
    params["R1_plus_last_value"] = r1_last.best_params_

    # Piece 2b: S1 sequence setups on the same player-seasons as R1 (only with appearances)
    if appearances is not None:
        results.update(sequence_setups(appearances, table, split, feature_columns))
        params["S1_vs_R1"] = compare_sequence_to_tabular(results["S1_LSTM"], results["R1"])[
            "winner"
        ]
        params["S1_plus_tabular_vs_R1"] = compare_sequence_to_tabular(
            results["S1_LSTM_plus_tabular"], results["R1"]
        )["winner"]
        if "S1_tabular_only" in results:
            # compare_sequence_to_tabular labels its second argument "R1"; here it is the control.
            verdict = compare_sequence_to_tabular(
                results["S1_LSTM_plus_tabular"], results["S1_tabular_only"]
            )["winner"]
            params["S1_plus_tabular_vs_tabular_only"] = {
                "S1": "S1_LSTM_plus_tabular",
                "R1": "S1_tabular_only",
                "tie": "tie",
            }[verdict]
            # Tabular-only vs R1: same head and features as a network, no windows.
            params["S1_tabular_only_vs_R1"] = compare_sequence_to_tabular(
                results["S1_tabular_only"], results["R1"]
            )["winner"]

    seed_frame: pd.DataFrame | None = None
    if appearances is not None and feature_columns:
        seed_frame, seed_summary = run_sequence_seed_sweep(
            appearances, table, feature_columns, split
        )
        params["sequence_seed_sweep"] = seed_summary

    # Piece 3: importance on validation, then the scorecard ridge on the top fields
    importance = permutation_importance_table(r1, val[feature_columns], val["log_next_value"])
    scorecard = select_scorecard_features(importance)
    scorecard_model = fit_ridge_value(train, scorecard)
    results["R1_scorecard"] = evaluate_on_split(
        table, _euros(scorecard_model, table, scorecard), split
    )
    params["scorecard_features"] = scorecard

    # Piece 4: classification setups, stats only and stats plus last value
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, with_last in [("C1_stats_only", False), ("C1_stats_plus_last_value", True)]:
        r1_model, c1, threshold = fit_r1_and_c1(table, feature_columns, with_last_value=with_last)
        labelled = add_labels_from_model(scored_rows, r1_model, feature_columns, threshold)
        probability = c1.predict_proba(labelled[list(c1.feature_names_in_)])[:, 1]
        results[name] = classification_metrics(labelled["undervalued"], probability)
        params[name] = c1.best_params_
        curves[name] = (labelled["undervalued"].to_numpy(), probability)
    params["undervalued_threshold"] = threshold

    report: dict[str, Any] = {
        "comparison": compare_value_models(results),
        "params": params,
        "importance": importance,
        "curves": curves,
        "split": split,
    }
    if seed_frame is not None:
        report["sequence_seed_sweep"] = seed_frame
    return report


def plot_r0_vs_r1(comparison: pd.DataFrame, split: str, path: Path) -> Path:
    """Bars of MAE and Spearman for persistence, R0, R1 and the scorecard (graph Q4)."""
    wanted = ["Persistence", "R0", "R1", "R1_scorecard"]
    names = [name for name in wanted if name in comparison.index]

    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.bar(names, comparison.loc[names, "mae_eur"] / 1e6)
    left.set_ylabel("Mean absolute error (EUR millions)")
    left.set_title("Error (lower is better)")
    right.bar(names, comparison.loc[names, "spearman"])
    right.set_ylabel("Spearman rank correlation")
    right.set_title("Ranking (higher is better)")
    right.set_ylim(0, 1)
    for axis in (left, right):
        axis.tick_params(axis="x", rotation=20)
    fig.suptitle(f"Next-value models on the {split} split")
    fig.savefig(path, dpi=150)
    return path


def plot_pr_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], split: str, path: Path) -> Path:
    """Precision-recall and ROC curves for both C1 setups."""
    fig = Figure(figsize=(10, 4), layout="constrained")
    pr_axis, roc_axis = fig.subplots(1, 2)
    for name, (actual, probability) in curves.items():
        precision, recall, _ = precision_recall_curve(actual, probability)
        false_positive, true_positive, _ = roc_curve(actual, probability)
        pr_axis.plot(recall, precision, label=name)
        roc_axis.plot(false_positive, true_positive, label=name)
    prevalence = float(np.mean(next(iter(curves.values()))[0]))
    pr_axis.axhline(prevalence, color="grey", linestyle="--", label="No skill (prevalence)")
    roc_axis.plot([0, 1], [0, 1], color="grey", linestyle="--", label="No skill")
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    pr_axis.legend()
    fig.suptitle(f"Undervalued classifier (C1) on the {split} split")
    fig.savefig(path, dpi=150)
    return path


def write_experiment_report(
    report: dict[str, Any],
    experiments_dir: Path = EXPERIMENTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Write the comparison CSV, the settings JSON, the importance CSV and the two figures."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    suffix = "" if report["split"] == "test" else f"_{report['split']}"
    comparison_path = experiments_dir / f"model_comparison{suffix}.csv"
    report["comparison"].to_csv(comparison_path)
    params_path = experiments_dir / f"best_params{suffix}.json"
    params_path.write_text(json.dumps(report["params"], indent=2))
    importance_path = experiments_dir / f"permutation_importance{suffix}.csv"
    report["importance"].to_csv(importance_path, index=False)

    figure_one = plot_r0_vs_r1(
        report["comparison"], report["split"], figures_dir / f"r0_vs_r1{suffix}.png"
    )
    figure_two = plot_pr_roc(report["curves"], report["split"], figures_dir / f"pr_roc{suffix}.png")
    written = [comparison_path, params_path, importance_path, figure_one, figure_two]
    seed_frame = report.get("sequence_seed_sweep")
    if isinstance(seed_frame, pd.DataFrame):
        seed_path = experiments_dir / f"sequence_seed_sweep{suffix}.csv"
        seed_frame.to_csv(seed_path, index=False)
        written.append(seed_path)
    return written
