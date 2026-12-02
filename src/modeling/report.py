"""Member B — experiment report: comparison table, settings, importance table and two figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve

from src.common.config import OUTPUTS
from src.common.exceptions import InvalidParameterError
from src.modeling.importance import (
    permutation_importance_table,
    select_scorecard_features,
)
from src.modeling.metrics import classification_metrics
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


def build_experiment_report(
    table: pd.DataFrame, feature_columns: list[str], split: str
) -> dict[str, Any]:
    """Fit every setup on train, choose settings on val, and score them on `split`.

    Use split="val" while building; split="test" is opened once, in the final run.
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

    return {
        "comparison": compare_value_models(results),
        "params": params,
        "importance": importance,
        "curves": curves,
        "split": split,
    }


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
    return [comparison_path, params_path, importance_path, figure_one, figure_two]
