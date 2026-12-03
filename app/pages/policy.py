"""Member C — bid/pass policy."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path
from src.common.config import OUTPUTS
from src.common.exceptions import InvalidParameterError, NotBuiltError
from src.policy.bid import POLICY_HOLES, decide_bid


def _show_score_bins() -> None:
    """Explain the score bin in the state and show the cut points fitted on validation."""
    try:
        payload = json.loads(artifact_path("policy").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if payload.get("score_bin_source") != "p_undervalued":
        st.warning(
            "The classifier had no p_undervalued scores when this policy was trained, so the "
            "learners cannot see which player is offered. Run `python -m src.pipeline score` "
            "then `python -m src.pipeline policy`."
        )
        return
    with st.expander("How the learners see each player (score bins)"):
        st.write(
            "The state includes whether the offered player's p_undervalued is low, mid or high. "
            "Cut points are fitted on the validation shortlist and reused on test and in the API."
        )
        edges = payload.get("score_edges", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"hole": hole, "low/mid cut": values[0], "mid/high cut": values[1]}
                    for hole, values in edges.items()
                    if len(values) == 2
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        ranked_by = payload.get("greedy_ranked_by", {})
        if ranked_by:
            signals = sorted(set(ranked_by.values()))
            if len(signals) == 1:
                st.caption(f"Greedy ranks candidates by {signals[0]} in every hole.")
            else:
                pairs = ", ".join(f"{hole} by {signal}" for hole, signal in sorted(ranked_by.items()))
                st.caption(f"Greedy ranks candidates: {pairs}.")


def render() -> None:
    st.title("Bid Policy")
    st.caption(
        "Member C. Bid or pass under remaining funds. "
        "Compare ε-greedy, UCB, Q-learning, and greedy-by-undervalued-score."
    )
    ready = artifact_gate("policy")

    if ready:
        comparison_path = artifact_path("policy").parent / "policy_comparison.csv"
        if comparison_path.is_file():
            st.subheader("Policy Comparison (held-out test shortlist)")
            st.dataframe(
                pd.read_csv(comparison_path), width="stretch", hide_index=True
            )
        fig_path = OUTPUTS / "figures" / "policy_regret.png"
        if fig_path.is_file():
            st.image(str(fig_path), caption="Policy mean return vs greedy")
        _show_score_bins()

    st.subheader("Query trained Q-table")
    player_id = st.number_input("Player ID", min_value=1, value=418560, step=1)
    remaining = st.number_input(
        "Remaining budget EUR", min_value=0.0, value=80_000_000.0, step=1_000_000.0
    )
    hole = st.selectbox("Position hole", list(POLICY_HOLES), index=list(POLICY_HOLES).index("FWD"))
    if st.button("Decide bid/pass") and ready:
        try:
            st.json(decide_bid(int(player_id), float(remaining), str(hole)))
        except (NotBuiltError, InvalidParameterError) as exc:
            st.warning(str(exc))

    show_warnings(
        [
            "Reward is the bargain residual (predicted value minus next value) if signed, not a betting outcome. Positive means priced below what the stats justify.",
            "Training starts at EUR 80m and the shortlists are tiny, so only some budget levels are ever visited; the rationale says when a state was not.",
        ]
    )
