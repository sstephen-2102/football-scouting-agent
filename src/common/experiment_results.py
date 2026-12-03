"""Read Member B's experiment report for the UIs. Reads files only; never fits a model.

The report is written by `python -m src.pipeline score`. Validation runs write `*_val` files;
only the final test run writes the canonical names. Prefer the canonical files when both exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import OUTPUTS

EXPERIMENTS_DIR = OUTPUTS / "experiments"
FIGURES_DIR = OUTPUTS / "figures"
FIGURE_NAMES = ("r0_vs_r1", "pr_roc")


def _suffix() -> tuple[str, str] | None:
    """(split, filename suffix) for the report on disk, or None if no report exists."""
    if (EXPERIMENTS_DIR / "model_comparison.csv").is_file():
        return "test", ""
    if (EXPERIMENTS_DIR / "model_comparison_val.csv").is_file():
        return "val", "_val"
    return None


def figure_path(name: str) -> Path | None:
    """Path of a report figure, or None if it has not been written. `name` must be in FIGURE_NAMES."""
    if name not in FIGURE_NAMES:
        raise KeyError(name)
    found = _suffix()
    if found is None:
        return None
    path = FIGURES_DIR / f"{name}{found[1]}.png"
    return path if path.is_file() else None


def load_experiment_report() -> dict[str, Any] | None:
    """The comparison table, settings, importance table and split, or None if not exported yet."""
    found = _suffix()
    if found is None:
        return None
    split, suffix = found
    comparison = pd.read_csv(EXPERIMENTS_DIR / f"model_comparison{suffix}.csv", index_col=0)
    params = json.loads((EXPERIMENTS_DIR / f"best_params{suffix}.json").read_text(encoding="utf-8"))
    importance_path = EXPERIMENTS_DIR / f"permutation_importance{suffix}.csv"
    importance = pd.read_csv(importance_path) if importance_path.is_file() else None
    return {"split": split, "comparison": comparison, "params": params, "importance": importance}
