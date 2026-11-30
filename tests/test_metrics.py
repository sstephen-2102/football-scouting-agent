"""Member B — the locked regression yardstick."""

import pandas as pd
import pytest

from src.common.exceptions import InvalidParameterError
from src.modeling.metrics import classification_metrics, regression_metrics


def test_hand_checked_example() -> None:
    result = regression_metrics([100, 200], [110, 180])
    assert result["mae_eur"] == pytest.approx(15.0)
    assert result["rmse_eur"] == pytest.approx(15.8114, abs=1e-4)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["n"] == 2


def test_negative_predictions_are_clipped_to_zero() -> None:
    clipped = regression_metrics([100, 200], [-50, 180])
    zeroed = regression_metrics([100, 200], [0, 180])
    assert clipped == zeroed


def test_keys_match_the_spec() -> None:
    result = regression_metrics([1, 2, 3], [1, 2, 3])
    assert set(result) == {"mae_eur", "rmse_eur", "mae_log", "rmse_log", "spearman", "n"}


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(InvalidParameterError):
        regression_metrics([1, 2], [1])


def test_classification_metrics_on_a_hand_checked_ranking() -> None:
    probability = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]
    label = [1, 1, 0, 1, 0, 1, 0, 0, 0, 0]
    result = classification_metrics(pd.Series(label), pd.Series(probability))
    assert set(result) == {"pr_auc", "roc_auc", "brier", "n", "prevalence"}
    assert result["pr_auc"] == pytest.approx(0.8542, abs=1e-4)
    assert result["brier"] == pytest.approx(0.14725, abs=1e-5)
    assert result["prevalence"] == pytest.approx(0.4)
    assert result["n"] == 10


def test_classification_metrics_rejects_bad_inputs() -> None:
    good = pd.Series([0, 1, 0, 1])
    with pytest.raises(InvalidParameterError):
        classification_metrics(good, pd.Series([0.1, 0.9, 0.2]))
    with pytest.raises(InvalidParameterError):
        classification_metrics(pd.Series([0, 2, 0, 1]), pd.Series([0.1, 0.9, 0.2, 0.8]))
    with pytest.raises(InvalidParameterError):
        classification_metrics(good, pd.Series([0.1, 1.5, 0.2, 0.8]))
    with pytest.raises(InvalidParameterError):
        classification_metrics(pd.Series([1, 1, 1, 1]), pd.Series([0.1, 0.9, 0.2, 0.8]))
