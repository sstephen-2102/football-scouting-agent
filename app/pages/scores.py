"""Member B — player score lookup (reads the saved scores artifact)."""

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.common.exceptions import InvalidParameterError
from src.common.score_lookup import lookup_player_scores


def render() -> None:
    st.title("Player Scores")
    st.caption("Predicted next value and P(undervalued) per season, from the saved scores artifact.")
    if not artifact_gate("scores"):
        return
    player_id = st.number_input("Player ID", min_value=1, value=418560, step=1)
    if st.button("Score player") or st.session_state.get("scores_player") == int(player_id):
        st.session_state["scores_player"] = int(player_id)
        try:
            rows = lookup_player_scores(int(player_id))
        except InvalidParameterError as exc:
            st.warning(str(exc))
            return
        if rows.empty:
            st.warning(f"Player {int(player_id)} is not in the saved scores.")
            return
        latest = rows.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Latest season", int(latest["season"]), str(latest["split"]))
        c2.metric("Predicted value", f"€{latest['pred_value'] / 1e6:.2f}M")
        p = latest["p_undervalued"]
        c3.metric("P(undervalued)", "n/a" if pd.isna(p) else f"{p:.2f}")
        shown = rows.assign(
            pred_value_eur=rows["pred_value"].round(0).astype("int64"),
            p_undervalued=rows["p_undervalued"].round(3),
        )[["season", "split", "pred_value_eur", "p_undervalued"]]
        st.dataframe(shown, use_container_width=True, hide_index=True)
    show_warnings(
        [
            "Predicted value is the R1 gradient-boosting output; P(undervalued) comes from the C1 classifier.",
            "Train and validation seasons are fitted or tuned on, so only the test season is an honest out-of-sample score.",
        ]
    )
