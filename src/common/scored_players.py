"""Shared scored-player loader for Member C exports (search, squad, policy).

Joins `player_scores.parquet` (Member B) with position, cutoff-dated previous
value, and next value from the shared split table. Reads only; never fits a model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.config import OUTPUTS, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.common.exceptions import InvalidParameterError

SPLITS = ("train", "val", "test", "descriptive")
SCORES_RELATIVE = Path("experiments") / "player_scores.parquet"
SPLIT_RELATIVE = Path("splits") / "player_season_split.parquet"

# Per-group shortlist quotas. Top-N by pred_value alone picks no goalkeepers and
# one defender on the 2024 test split, so every slot group gets its own quota.
SHORTLIST_PER_GROUP = {"GK": 3, "DEF": 10, "MID": 10, "FWD": 10}

_SPLIT_SEASONS = {"train": TRAIN_SEASONS, "val": VAL_SEASONS, "test": TEST_SEASONS}


def require_players(pool: pd.DataFrame, split: str, season: int | None) -> pd.DataFrame:
    """Return the pool, or raise a clear error when no player-seasons match the split and season."""
    if pool.empty:
        covered = list(_SPLIT_SEASONS.get(split, ()))
        raise InvalidParameterError(
            f"No scored players in the {split} split for season {season}. "
            f"The {split} split covers season(s) {covered}."
        )
    return pool


def load_scored_players(
    split: str | None,
    season: int | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    """Scores joined to position, previous value, and next value.

    `split=None` returns every split. `season` filters when given.
    Raises FileNotFoundError when an upstream artifact is missing.
    """
    if split is not None and split not in SPLITS:
        raise InvalidParameterError(f"split must be one of {SPLITS} or None.")

    base = OUTPUTS if root is None else Path(root)
    scores_path = base / SCORES_RELATIVE
    split_path = base / SPLIT_RELATIVE
    for path, producer in (
        (scores_path, "python -m src.pipeline score"),
        (split_path, "python -m src.pipeline build-seasons"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run `{producer}` first.")

    scores = pd.read_parquet(scores_path)
    table = pd.read_parquet(
        split_path,
        columns=[
            "player_id",
            "season",
            "position",
            "sub_position",
            "prev_value_eur",
            "next_value_eur",
        ],
    )
    frame = scores.merge(table, on=["player_id", "season"], how="left", validate="one_to_one")

    if split is not None:
        frame = frame[frame["split"] == split]
    if season is not None:
        frame = frame[frame["season"] == int(season)]
    return frame.reset_index(drop=True)


def with_ask_cost(frame: pd.DataFrame) -> pd.DataFrame:
    """Cost = last valuation on or before the cutoff (`prev_value_eur`).

    Falls back to `pred_value` only where no prior valuation exists. Both are
    known at the cutoff, so the cost is not leaked from the next-season target.
    """
    out = frame.copy()
    out["cost"] = out["prev_value_eur"].fillna(out["pred_value"]).astype(float)
    return out


def top_per_group(frame: pd.DataFrame, quotas: dict[str, int] | None = None) -> pd.DataFrame:
    """Top `quota` players per slot group by predicted value.

    Groups come from `position` and `sub_position` via `src.search.positions`.
    The import is local to avoid a cycle (search imports this module).
    """
    from src.search.positions import position_group

    quota_map = dict(SHORTLIST_PER_GROUP if quotas is None else quotas)
    if any(int(v) < 1 for v in quota_map.values()):
        raise InvalidParameterError("every group quota must be at least 1.")

    groups = [
        position_group(
            row.position if pd.notna(row.position) else None,
            row.sub_position if pd.notna(row.sub_position) else None,
        )
        for row in frame[["position", "sub_position"]].itertuples(index=False)
    ]
    tagged = frame.assign(group=groups)
    tagged = tagged[tagged["group"].isin(quota_map)]
    picked = [
        tagged[tagged["group"] == group]
        .sort_values("pred_value", ascending=False)
        .head(int(quota))
        for group, quota in quota_map.items()
    ]
    result = pd.concat(picked, ignore_index=True)
    return result.sort_values("pred_value", ascending=False).reset_index(drop=True)


def top_per_slot(frame: pd.DataFrame, per_slot: int = 3) -> pd.DataFrame:
    """Top `per_slot` legal players for each of the 11 XI slots, deduplicated.

    Guarantees every slot (including CDM, RB, LB, GK) has candidates so the
    fixed-order XI search can reach a complete 11-player goal state.
    """
    from src.common.config import XI_SLOTS
    from src.search.positions import player_legal_for_slot

    if int(per_slot) < 1:
        raise InvalidParameterError("per_slot must be at least 1.")

    ordered = frame.sort_values("pred_value", ascending=False)
    picked_ids: list[int] = []
    seen: set[int] = set()
    for slot in XI_SLOTS:
        count = 0
        for row in ordered[["player_id", "position", "sub_position"]].itertuples(index=False):
            pos = row.position if pd.notna(row.position) else None
            sub = row.sub_position if pd.notna(row.sub_position) else None
            if player_legal_for_slot(pos, sub, slot):
                pid = int(row.player_id)
                if pid not in seen:
                    seen.add(pid)
                    picked_ids.append(pid)
                count += 1
                if count >= int(per_slot):
                    break
    return ordered[ordered["player_id"].isin(picked_ids)].reset_index(drop=True)
