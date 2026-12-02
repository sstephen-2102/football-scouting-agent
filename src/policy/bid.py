"""Member C — bid/pass bandits and Q-learning under remaining budget B."""

from __future__ import annotations

import json
import math
from pathlib import Path
from random import Random
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.artifacts import artifact_path
from src.common.config import OUTPUTS, RANDOM_STATE
from src.common.exceptions import InvalidParameterError
from src.common.scored_players import (
    SHORTLIST_PER_GROUP,
    load_scored_players,
    top_per_group,
    with_ask_cost,
)
from src.optimize.squad import DEFAULT_BUDGET_EUR

BID_ACTIONS = ("bid", "pass")
BUDGET_BIN_EUR = 5_000_000  # €5m bins
SCORE_BINS = 3  # low / mid / high p_undervalued of the offered player
UNKNOWN_SCORE_BIN = -1  # no score, or no edges fitted for this hole
SCORE_BIN_LABELS = {UNKNOWN_SCORE_BIN: "unknown", 0: "low", 1: "mid", 2: "high"}


def bid_actions() -> tuple[str, ...]:
    """Discrete actions for the transfer-window MDP."""
    return BID_ACTIONS


def mdp_state(
    position_hole: str,
    remaining_budget_eur: float,
    archetype_mix: tuple[int, ...] | None = None,
    score_bin: int = UNKNOWN_SCORE_BIN,
) -> tuple:
    """Hashable state: hole, remaining B bin, optional archetype mix, offered-player score bin."""
    if not isinstance(position_hole, str) or not position_hole:
        raise InvalidParameterError("position_hole must be a non-empty string.")
    budget = float(remaining_budget_eur)
    if budget < 0:
        raise InvalidParameterError("remaining_budget_eur must be non-negative.")
    if int(score_bin) not in SCORE_BIN_LABELS:
        raise InvalidParameterError(f"score_bin must be one of {sorted(SCORE_BIN_LABELS)}.")
    budget_bin = int(budget // BUDGET_BIN_EUR)
    mix = tuple(archetype_mix) if archetype_mix is not None else ()
    return (position_hole, budget_bin, mix, int(score_bin))


def score_edges(scores: pd.Series, n_bins: int = SCORE_BINS) -> list[float]:
    """Cut points that split the non-missing scores into equal-count bins. Fit on val only."""
    if n_bins < 2:
        raise InvalidParameterError("n_bins must be at least 2.")
    values = pd.Series(scores, dtype=float).dropna()
    if len(values) < n_bins or values.nunique() < 2:
        return []
    quantiles = [i / n_bins for i in range(1, n_bins)]
    return [float(value) for value in values.quantile(quantiles)]


def score_bin(score: float | None, edges: list[float] | tuple[float, ...] | None) -> int:
    """Bin index from the cut points; UNKNOWN_SCORE_BIN when the score or the edges are missing."""
    if not edges or score is None or pd.isna(score):
        return UNKNOWN_SCORE_BIN
    return int(sum(float(score) >= float(edge) for edge in edges))


def reward_if_signed(player_row: pd.Series) -> float:
    """Bargain residual pred_value - next_value_eur when the actual is known, else 0.

    Positive = priced below what the stats justify, the same direction as the
    undervalued label (label 1 iff next * 1.2 <= pred). Negative = overpriced.
    """
    if not isinstance(player_row, pd.Series):
        raise InvalidParameterError("player_row must be a Series.")
    if "pred_value" not in player_row.index:
        raise InvalidParameterError("player_row needs pred_value.")
    pred = float(player_row["pred_value"])
    if "next_value_eur" in player_row.index and pd.notna(player_row["next_value_eur"]):
        return pred - float(player_row["next_value_eur"])
    return 0.0


def _q_get(q_values: dict, state: Any, action: str) -> float:
    return float(q_values.get((state, action), 0.0))


def _best_action(q_values: dict, state: Any) -> str:
    scores = {action: _q_get(q_values, state, action) for action in BID_ACTIONS}
    # Stable tie-break: prefer bid if tied (scout bias); either is fine if documented.
    return max(BID_ACTIONS, key=lambda action: (scores[action], action == "bid"))


def epsilon_greedy(
    q_values: dict,
    state: Any,
    epsilon: float,
    random_state: int = RANDOM_STATE,
) -> str:
    """ε-greedy action from Q(state, ·)."""
    if not 0.0 <= float(epsilon) <= 1.0:
        raise InvalidParameterError("epsilon must be in [0, 1].")
    rng = Random(random_state)
    if rng.random() < float(epsilon):
        return rng.choice(list(BID_ACTIONS))
    return _best_action(q_values, state)


def ucb_action(
    counts: dict,
    q_values: dict,
    state: Any,
    exploration: float = 2.0,
) -> str:
    """UCB1 over bid/pass for this state."""
    total = sum(int(counts.get((state, action), 0)) for action in BID_ACTIONS)
    best_action = BID_ACTIONS[0]
    best_score = float("-inf")
    for action in BID_ACTIONS:
        n_a = int(counts.get((state, action), 0))
        q = _q_get(q_values, state, action)
        bonus = float(exploration) * math.sqrt(math.log(total + 1) / (n_a + 1))
        score = q + bonus
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def q_learning_update(
    q_table: dict,
    state: Any,
    action: str,
    reward: float,
    next_state: Any,
    alpha: float = 0.1,
    gamma: float = 0.9,
) -> dict:
    """One-step Q update. Return the mutated table."""
    if action not in BID_ACTIONS:
        raise InvalidParameterError(f"action must be one of {BID_ACTIONS}.")
    key = (state, action)
    old = float(q_table.get(key, 0.0))
    if next_state is None:
        bootstrap = 0.0
    else:
        bootstrap = max(_q_get(q_table, next_state, a) for a in BID_ACTIONS)
    q_table[key] = old + float(alpha) * (
        float(reward) + float(gamma) * bootstrap - old
    )
    return q_table


def _player_cost(row: pd.Series) -> float:
    if "cost" in row.index and pd.notna(row["cost"]):
        return float(row["cost"])
    return float(row["pred_value"])


def _score_column(frame: pd.DataFrame) -> str:
    """Rank by p_undervalued when it has values, otherwise fall back to pred_value."""
    if "p_undervalued" in frame.columns and frame["p_undervalued"].notna().any():
        return "p_undervalued"
    return "pred_value"


def greedy_by_undervalued(
    shortlist: pd.DataFrame,
    remaining_budget_eur: float,
    rank_by: str | None = None,
) -> str:
    """Bid if the top-ranked remaining player fits the remaining budget.

    Ranks by p_undervalued (the spec rule), or pred_value when the classifier has no
    scores. Missing scores rank last. `rank_by` pins the column so a caller that has
    already ordered a whole episode ranks the same way at every step.
    """
    if not isinstance(shortlist, pd.DataFrame) or shortlist.empty:
        return "pass"
    column = rank_by or _score_column(shortlist)
    ordered = shortlist.sort_values(column, ascending=False, kind="stable", na_position="last")
    row = ordered.iloc[0]
    return "bid" if _player_cost(row) <= float(remaining_budget_eur) else "pass"


def _episode_return(
    shortlist: pd.DataFrame,
    budget_eur: float,
    method: str,
    q_table: dict,
    counts: dict,
    rng: Random,
    hole: str = "FWD",
    edges: list[float] | None = None,
) -> float:
    rank_column = _score_column(shortlist)
    if method == "greedy":
        # Greedy sees the whole list, best score first. The learners get a shuffled stream.
        ranked = shortlist.sort_values(
            rank_column, ascending=False, kind="stable", na_position="last"
        )
        order = list(ranked.index)
    else:
        order = list(shortlist.index)
        rng.shuffle(order)
    if "p_undervalued" in shortlist.columns:
        bins = {idx: score_bin(shortlist.at[idx, "p_undervalued"], edges) for idx in order}
    else:
        bins = dict.fromkeys(order, UNKNOWN_SCORE_BIN)

    budget = float(budget_eur)
    total = 0.0
    for position, idx in enumerate(order):
        row = shortlist.loc[idx]
        state = mdp_state(hole, budget, score_bin=bins[idx])
        if method == "epsilon_greedy":
            action = epsilon_greedy(q_table, state, epsilon=0.1, random_state=rng.randint(0, 10**9))
        elif method == "ucb":
            action = ucb_action(counts, q_table, state)
        elif method == "q":
            action = epsilon_greedy(q_table, state, epsilon=0.1, random_state=rng.randint(0, 10**9))
        elif method == "greedy":
            action = greedy_by_undervalued(
                shortlist.loc[order[position:]], budget, rank_by=rank_column
            )
        else:
            raise InvalidParameterError(f"Unknown method: {method}")

        cost = _player_cost(row)
        reward = 0.0
        if action == "bid" and cost <= budget:
            reward = reward_if_signed(row)
            budget -= cost
        # pass or unaffordable bid: reward 0, budget unchanged

        is_last = position == len(order) - 1
        next_state = (
            None
            if is_last
            else mdp_state(hole, budget, score_bin=bins[order[position + 1]])
        )
        if method in {"ucb", "q"}:
            q_learning_update(q_table, state, action, reward, next_state)
            counts[(state, action)] = int(counts.get((state, action), 0)) + 1
        total += reward
    return total


def simulate_transfer_window(
    shortlist: pd.DataFrame,
    budget_eur: float,
    method: str,
    n_episodes: int = 200,
    random_state: int = RANDOM_STATE,
    q_table: dict | None = None,
    hole: str = "FWD",
    score_edges: list[float] | None = None,
) -> dict:
    """Roll out ε-greedy, UCB, Q, or greedy. Return mean/std cumulative residual.

    `epsilon_greedy` acts on the supplied trained `q_table` and never updates it.
    `ucb` and `q` learn online from an empty table on each call.
    """
    if method not in {"epsilon_greedy", "ucb", "q", "greedy"}:
        raise InvalidParameterError("method must be epsilon_greedy|ucb|q|greedy.")
    if method == "epsilon_greedy" and q_table is None:
        raise InvalidParameterError("epsilon_greedy needs a trained q_table to act on.")
    if not isinstance(shortlist, pd.DataFrame) or shortlist.empty:
        raise InvalidParameterError("shortlist must be a non-empty DataFrame.")
    required = {"pred_value"}
    if missing := required - set(shortlist.columns):
        raise InvalidParameterError(f"shortlist missing {sorted(missing)}")

    rng = Random(random_state)
    table: dict = dict(q_table) if method == "epsilon_greedy" else {}
    counts: dict = {}
    returns: list[float] = []
    for _ in range(int(n_episodes)):
        returns.append(
            _episode_return(
                shortlist, budget_eur, method, table, counts, rng, hole=hole, edges=score_edges
            )
        )
    mean = sum(returns) / len(returns)
    var = sum((value - mean) ** 2 for value in returns) / len(returns)
    return {
        "method": method,
        "mean_return": float(mean),
        "std_return": float(math.sqrt(var)),
        "n_episodes": int(n_episodes),
    }


def compare_policies(results: dict[str, dict], write_figure: bool = True) -> pd.DataFrame:
    """One row per method: mean return, regret vs greedy, n_episodes."""
    if not isinstance(results, dict) or not results:
        raise InvalidParameterError("results must be a non-empty dict.")
    rows = []
    greedy_mean = float(results.get("greedy", {}).get("mean_return", 0.0))
    for method, payload in results.items():
        mean_return = float(payload["mean_return"])
        rows.append(
            {
                "method": method,
                "mean_return": mean_return,
                "std_return": float(payload.get("std_return", 0.0)),
                "n_episodes": int(payload.get("n_episodes", 0)),
                "regret_vs_greedy": greedy_mean - mean_return,
            }
        )
    frame = pd.DataFrame(rows).sort_values("method").reset_index(drop=True)
    if write_figure:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(frame["method"], frame["mean_return"])
        ax.axhline(greedy_mean, color="black", linestyle="--", label="greedy")
        ax.set_ylabel("mean return")
        ax.set_title("Policy mean return vs greedy")
        ax.legend()
        fig.tight_layout()
        _save_figure(fig, OUTPUTS / "figures" / "policy_regret.png")
    return frame


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_policy_regret(comparison: pd.DataFrame, path: Path) -> None:
    """Mean return by method, one bar group per hole. Greedy is the reference."""
    pivot = comparison.pivot(index="method", columns="hole", values="mean_return")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pivot.plot(kind="bar", ax=ax)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("mean return (EUR residual per window)")
    ax.set_title("Policy mean return by position hole (test shortlist)")
    fig.tight_layout()
    _save_figure(fig, path)

POLICY_TRAIN_EPISODES = 200
POLICY_EVAL_EPISODES = 200
POLICY_METHODS = ("epsilon_greedy", "ucb", "q", "greedy")
# Slot groups the bid policy can be asked about. Each gets its own trained Q-values.
POLICY_HOLES = ("GK", "DEF", "MID", "FWD")


def train_q_table(
    shortlist: pd.DataFrame,
    budget_eur: float,
    n_episodes: int = POLICY_TRAIN_EPISODES,
    random_state: int = RANDOM_STATE,
    hole: str = "FWD",
    score_edges: list[float] | None = None,
) -> dict:
    """Train Q(state, action) by replaying the shortlist with the Q-learning rollout."""
    if not isinstance(shortlist, pd.DataFrame) or shortlist.empty:
        raise InvalidParameterError("shortlist must be a non-empty DataFrame.")
    rng = Random(random_state)
    q_table: dict = {}
    counts: dict = {}
    for _ in range(int(n_episodes)):
        _episode_return(
            shortlist, budget_eur, "q", q_table, counts, rng, hole=hole, edges=score_edges
        )
    return q_table


def _encode_key(state: Any, action: str) -> str:
    hole, budget_bin, mix, bin_index = state
    if "|" in str(hole):
        raise InvalidParameterError("position_hole must not contain '|'.")
    mix_text = ",".join(str(int(x)) for x in mix)
    return "|".join([str(hole), str(int(budget_bin)), mix_text, str(int(bin_index)), action])


def _decode_key(key: str) -> tuple[tuple, str]:
    hole, budget_bin, mix_text, bin_text, action = key.split("|")
    mix = tuple(int(x) for x in mix_text.split(",")) if mix_text else ()
    return (hole, int(budget_bin), mix, int(bin_text)), action


def _q_table_payload(
    q_table: dict,
    budget_eur: float,
    shortlist_ids: dict[str, list[int]],
    edges: dict[str, list[float]] | None = None,
) -> dict:
    return {
        "format": "q_table_v2",
        "budget_eur": float(budget_eur),
        "budget_bin_eur": BUDGET_BIN_EUR,
        "actions": list(BID_ACTIONS),
        "holes": list(POLICY_HOLES),
        "score_bins": SCORE_BINS,
        "score_edges": {hole: [float(e) for e in values] for hole, values in (edges or {}).items()},
        "shortlist_player_ids": {
            hole: [int(pid) for pid in ids] for hole, ids in shortlist_ids.items()
        },
        "entries": {
            _encode_key(state, action): float(value)
            for (state, action), value in sorted(q_table.items(), key=lambda kv: str(kv[0]))
        },
    }


def _load_policy() -> tuple[dict, dict[str, list[float]]]:
    """Load (Q-table, per-hole score edges) from the artifact; both empty when it is missing."""
    path = artifact_path("policy")
    if not path.is_file():
        return {}, {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "q_table_v2":
        raise InvalidParameterError(
            f"Unknown policy artifact format in {path}; rerun `python -m src.pipeline policy`."
        )
    table = {_decode_key(key): float(value) for key, value in payload.get("entries", {}).items()}
    edges = {
        hole: [float(edge) for edge in values]
        for hole, values in payload.get("score_edges", {}).items()
    }
    return table, edges


def _load_q_table() -> dict:
    """Load Q-table when export_policy has written the artifact; else empty."""
    return _load_policy()[0]


def _lookup_p_undervalued(player_id: int) -> float | None:
    """Latest scored p_undervalued for a player; None when the classifier gave no score."""
    frame = load_scored_players(None, root=OUTPUTS)
    rows = frame[frame["player_id"] == int(player_id)]
    if rows.empty:
        raise InvalidParameterError(f"No scored row for player_id {int(player_id)}.")
    value = rows.sort_values("season").iloc[-1]["p_undervalued"]
    return None if pd.isna(value) else float(value)


def decide_bid(
    player_id: int,
    remaining_budget_eur: float,
    position_hole: str,
    q_table: dict | None = None,
    score_edges: dict[str, list[float]] | None = None,
    p_undervalued: float | None = None,
) -> dict:
    """Runtime decision for POST /v1/policy/bid.

    With the saved artifact, the player's p_undervalued is looked up from the scores and
    binned with the edges fitted on validation. Pass `q_table` (and optionally `score_edges`
    and `p_undervalued`) to decide without artifacts.
    """
    if q_table is None:
        table, edges = _load_policy()
        if table and p_undervalued is None:
            p_undervalued = _lookup_p_undervalued(player_id)
    else:
        table, edges = q_table, (score_edges or {})
    if table:
        trained = sorted({key[0][0] for key in table})
        if position_hole not in trained:
            raise InvalidParameterError(
                f"No trained policy for hole {position_hole!r}. Trained holes: {trained}."
            )
    bin_index = score_bin(p_undervalued, edges.get(position_hole))
    state = mdp_state(position_hole, remaining_budget_eur, score_bin=bin_index)
    action = epsilon_greedy(table, state, epsilon=0.0, random_state=RANDOM_STATE)
    rationale = (
        f"Q-greedy at hole={position_hole!r}, budget_bin={state[1]}, "
        f"score_bin={SCORE_BIN_LABELS[bin_index]}, action={action}."
    )
    if table and not any((state, a) in table for a in BID_ACTIONS):
        rationale += " This state was never visited in training, so the action is the default tie-break, not a learned choice."
    return {
        "action": action,
        "player_id": int(player_id),
        "rationale": rationale,
    }


def export_policy() -> Path:
    """Train Q per position hole on val, evaluate four methods per hole on test (pipeline: policy).

    For each hole (GK, DEF, MID, FWD) the rollout uses that group's top val candidates
    to train, and that group's top test candidates to evaluate. The state includes a
    p_undervalued bin of the offered player, with cut points fitted on val only.
    `epsilon_greedy` acts on the trained table without updating it; `q` learns online;
    `greedy` ranks the episode's candidates by p_undervalued (pred_value if it is empty).
    Writes `outputs/policy/q_table.json`, `outputs/policy/policy_comparison.csv`, and
    `outputs/figures/policy_regret.png`.
    """
    root = OUTPUTS
    budget = float(DEFAULT_BUDGET_EUR)
    val_pool = load_scored_players("val", root=root)
    test_pool = load_scored_players("test", root=root)

    q_table: dict = {}
    shortlist_ids: dict[str, list[int]] = {}
    edges_by_hole: dict[str, list[float]] = {}
    greedy_ranked_by: dict[str, str] = {}
    frames = []
    for hole in POLICY_HOLES:
        val_short = _hole_candidates(val_pool, hole)
        test_short = _hole_candidates(test_pool, hole)
        edges = score_edges(val_short["p_undervalued"]) if "p_undervalued" in val_short else []
        edges_by_hole[hole] = edges
        greedy_ranked_by[hole] = _score_column(test_short)
        q_hole = train_q_table(
            val_short, budget, n_episodes=POLICY_TRAIN_EPISODES, hole=hole, score_edges=edges
        )
        q_table.update(q_hole)

        results = {}
        for method in POLICY_METHODS:
            results[method] = simulate_transfer_window(
                test_short,
                budget,
                method,
                n_episodes=POLICY_EVAL_EPISODES,
                q_table=q_hole if method == "epsilon_greedy" else None,
                hole=hole,
                score_edges=edges,
            )
        frame = compare_policies(results, write_figure=False)
        frame.insert(0, "hole", hole)
        frames.append(frame)
        shortlist_ids[hole] = [int(pid) for pid in val_short["player_id"]]

    comparison = pd.concat(frames, ignore_index=True)
    _plot_policy_regret(comparison, root / "figures" / "policy_regret.png")

    out_dir = root / "policy"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "q_table.json"
    payload = _q_table_payload(q_table, budget, shortlist_ids, edges_by_hole)
    payload["train_split"] = "val"
    payload["evaluation_split"] = "test"
    payload["score_bin_source"] = "p_undervalued" if any(edges_by_hole.values()) else "none"
    payload["greedy_ranked_by"] = greedy_ranked_by
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    comparison.to_csv(out_dir / "policy_comparison.csv", index=False)
    return path


def _hole_candidates(pool: pd.DataFrame, hole: str) -> pd.DataFrame:
    """The top `SHORTLIST_PER_GROUP` players for one slot group, with ask cost."""
    return with_ask_cost(top_per_group(pool, {hole: SHORTLIST_PER_GROUP[hole]}))
