"""Read Member B's saved player scores for one player. Reads the artifact only; never fits a model."""

from __future__ import annotations

import pandas as pd

from src.artifacts import artifact_path
from src.common.exceptions import InvalidParameterError

SCORE_COLUMNS = ["player_id", "season", "split", "pred_value", "p_undervalued"]


def lookup_player_scores(player_id: int) -> pd.DataFrame:
    """Every saved season for one player, oldest first. Empty frame if the player is not scored."""
    if int(player_id) <= 0:
        raise InvalidParameterError("player_id must be a positive integer.")
    frame = pd.read_parquet(artifact_path("scores"), columns=SCORE_COLUMNS)
    rows = frame[frame["player_id"] == int(player_id)].sort_values("season")
    return rows.reset_index(drop=True)
