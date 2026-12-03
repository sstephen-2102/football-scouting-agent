"""Synthetic bid-policy tests."""

import pandas as pd
import pytest

from src.common.exceptions import InvalidParameterError
from src.policy.bid import (
    UNKNOWN_SCORE_BIN,
    decide_bid,
    greedy_by_undervalued,
    mdp_state,
    q_learning_update,
    reward_if_signed,
    score_bin,
    score_edges,
    simulate_transfer_window,
    train_q_table,
)


def test_q_update_changes_table() -> None:
    state = mdp_state("FWD", 50_000_000)
    nxt = mdp_state("FWD", 40_000_000)
    table: dict = {}
    q_learning_update(table, state, "bid", reward=1.0, next_state=nxt)
    assert table[(state, "bid")] != 0.0


def test_decide_bid_keys() -> None:
    decision = decide_bid(7, 25_000_000, "ST", q_table={})
    assert set(decision) >= {"action", "player_id", "rationale"}
    assert decision["action"] in {"bid", "pass"}
    assert decision["player_id"] == 7


def test_reward_is_positive_for_a_bargain() -> None:
    # Stats say 13m, market settles at 10m: priced below what the stats justify.
    row = pd.Series({"pred_value": 13.0, "next_value_eur": 10.0})
    assert reward_if_signed(row) == 3.0


def test_reward_is_negative_for_an_overpriced_player() -> None:
    row = pd.Series({"pred_value": 10.0, "next_value_eur": 13.0})
    assert reward_if_signed(row) == -3.0


def test_reward_is_zero_without_an_actual() -> None:
    assert reward_if_signed(pd.Series({"pred_value": 10.0})) == 0.0


# --- greedy ranks by p_undervalued -----------------------------------------------

def _three_players() -> pd.DataFrame:
    # A: bargain (+5), B: small bargain (+1), C: overpriced (-4) but the biggest pred_value.
    return pd.DataFrame(
        {
            "pred_value": [15.0, 11.0, 30.0],
            "next_value_eur": [10.0, 10.0, 34.0],
            "cost": [10.0, 10.0, 10.0],
            "p_undervalued": [0.9, 0.5, 0.1],
        },
        index=[0, 1, 2],
    )


def test_greedy_prefers_the_higher_p_undervalued_over_the_higher_pred_value() -> None:
    # The top p_undervalued player (0.9) is unaffordable; the top pred_value player is.
    frame = _three_players()
    frame.loc[0, "cost"] = 100.0
    assert greedy_by_undervalued(frame, 50.0) == "pass"
    assert greedy_by_undervalued(frame.drop(columns="p_undervalued"), 50.0) == "bid"


def test_greedy_falls_back_to_pred_value_when_p_undervalued_is_empty() -> None:
    frame = _three_players()
    frame["p_undervalued"] = float("nan")
    frame.loc[2, "cost"] = 100.0  # the top pred_value player is unaffordable
    assert greedy_by_undervalued(frame, 50.0) == "pass"


def test_greedy_episode_buys_in_score_order_regardless_of_arrival_order() -> None:
    # Budget for two of three. Score order buys A (+5) and B (+1) and skips C (-4).
    result = simulate_transfer_window(_three_players(), 20.0, "greedy", n_episodes=10)
    assert result["mean_return"] == pytest.approx(6.0)
    assert result["std_return"] == pytest.approx(0.0)


def test_greedy_without_scores_falls_back_to_pred_value_order() -> None:
    # pred order buys C (-4) first, then A (+5): a different, worse answer.
    frame = _three_players().drop(columns="p_undervalued")
    result = simulate_transfer_window(frame, 20.0, "greedy", n_episodes=10)
    assert result["mean_return"] == pytest.approx(1.0)


# --- score bins in the state ------------------------------------------------------

def test_score_edges_and_bins_split_scores_into_thirds() -> None:
    edges = score_edges(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    assert len(edges) == 2
    assert score_bin(1.0, edges) == 0
    assert score_bin(3.5, edges) == 1
    assert score_bin(6.0, edges) == 2


def test_score_bin_is_unknown_without_a_score_or_edges() -> None:
    edges = [0.3, 0.7]
    assert score_bin(float("nan"), edges) == UNKNOWN_SCORE_BIN
    assert score_bin(None, edges) == UNKNOWN_SCORE_BIN
    assert score_bin(0.5, []) == UNKNOWN_SCORE_BIN
    assert score_edges(pd.Series([0.5, 0.5, 0.5, 0.5])) == []
    assert score_edges(pd.Series([float("nan")] * 4)) == []


def test_state_carries_the_score_bin_and_rejects_bad_bins() -> None:
    assert mdp_state("FWD", 50_000_000)[3] == UNKNOWN_SCORE_BIN
    assert mdp_state("FWD", 50_000_000, score_bin=2)[3] == 2
    with pytest.raises(InvalidParameterError):
        mdp_state("FWD", 50_000_000, score_bin=9)


def _high_low_stream() -> pd.DataFrame:
    # Six high-score bargains (+5) and six low-score overpriced players (-5), all cheap.
    rows = [
        {"pred_value": 15.0, "next_value_eur": 10.0, "cost": 1_000_000.0, "p_undervalued": 0.9}
        for _ in range(6)
    ] + [
        {"pred_value": 10.0, "next_value_eur": 15.0, "cost": 1_000_000.0, "p_undervalued": 0.1}
        for _ in range(6)
    ]
    return pd.DataFrame(rows)


def test_learner_with_score_bins_bids_on_high_scores_and_passes_on_low_ones() -> None:
    stream = _high_low_stream()
    edges = score_edges(stream["p_undervalued"])
    table = train_q_table(stream, 100_000_000, n_episodes=300, score_edges=edges)
    budget = 98_000_000
    high = decide_bid(1, budget, "FWD", q_table=table, score_edges={"FWD": edges}, p_undervalued=0.9)
    low = decide_bid(1, budget, "FWD", q_table=table, score_edges={"FWD": edges}, p_undervalued=0.1)
    assert high["action"] == "bid"
    assert low["action"] == "pass"


def test_learner_without_score_bins_cannot_tell_the_players_apart() -> None:
    # Same stream, but the state has no score: both queries land in the same state.
    stream = _high_low_stream()
    table = train_q_table(stream, 100_000_000, n_episodes=300)
    budget = 98_000_000
    high = decide_bid(1, budget, "FWD", q_table=table, p_undervalued=0.9)
    low = decide_bid(1, budget, "FWD", q_table=table, p_undervalued=0.1)
    assert high["action"] == low["action"]


def test_decide_bid_says_when_the_state_was_never_visited() -> None:
    table = {(("FWD", 19, (), 2), "bid"): 3.0, (("FWD", 19, (), 2), "pass"): 0.0}
    seen = decide_bid(1, 98_000_000, "FWD", q_table=table, score_edges={"FWD": [0.3, 0.7]}, p_undervalued=0.9)
    assert "never visited" not in seen["rationale"]
    unseen = decide_bid(1, 25_000_000, "FWD", q_table=table, score_edges={"FWD": [0.3, 0.7]}, p_undervalued=0.9)
    assert "never visited" in unseen["rationale"]
