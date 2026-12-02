"""Member B — permutation importance and the 6–8 field scorecard."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.inspection import permutation_importance

from src.common.config import RANDOM_STATE
from src.common.exceptions import InvalidParameterError

SCORECARD_MIN = 6
SCORECARD_MAX = 8


def permutation_importance_table(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """One row per feature: how much the RMSE rises when that column is shuffled (validation)."""
    # Piece 1: guards
    if len(features) != len(target):
        raise InvalidParameterError("Features and target must have the same length.")
    if n_repeats < 1:
        raise InvalidParameterError("n_repeats must be at least 1.")

    # Piece 2: shuffle each column n_repeats times and re-score the model
    result = permutation_importance(
        model,
        features,
        target,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
    )

    # Piece 3: one row per feature, biggest rise in error first
    table = pd.DataFrame(
        {
            "feature": list(features.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False, ignore_index=True)


def select_scorecard_features(
    importance: pd.DataFrame,
    k: int = 8,
    ranking: list[str] | None = None,
) -> list[str]:
    """Keep 6–8 fields: Member C's `ranking` if it has 6 or more names, else the top-k by importance."""
    if not {"feature", "importance_mean"} <= set(importance.columns):
        raise InvalidParameterError("The importance table needs `feature` and `importance_mean`.")

    k = min(max(k, SCORECARD_MIN), SCORECARD_MAX)
    if ranking is not None and len(ranking) >= SCORECARD_MIN:
        return list(ranking[:k])
    if len(importance) < SCORECARD_MIN:
        raise InvalidParameterError("A scorecard needs at least 6 candidate features.")

    ranked = importance.sort_values("importance_mean", ascending=False)
    return ranked["feature"].head(k).tolist()
