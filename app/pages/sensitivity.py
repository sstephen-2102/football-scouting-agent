"""Member C: how the squad and XI results change with budget and node cap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path
from src.common.config import OUTPUTS


def _millions(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        if column in frame:
            frame[column] = (frame[column] / 1e6).round(1)
    return frame


def _show_budget(frame: pd.DataFrame) -> None:
    st.subheader("Squad quality vs budget")
    feasible = frame[frame["mip_status"] == "optimal"]
    minimum = frame["min_feasible_budget_eur"].dropna()
    c1, c2, c3 = st.columns(3)
    c1.metric("Cheapest legal XI", f"€{minimum.iloc[0] / 1e6:.1f}M" if not minimum.empty else "n/a")
    c2.metric("Budgets with a feasible MIP", f"{len(feasible)} / {len(frame)}")
    c3.metric("Most players greedy bought", f"{int(frame['greedy_n_players'].max())} / 11")

    figure = OUTPUTS / "figures" / "budget_sensitivity.png"
    if figure.is_file():
        st.image(str(figure), caption="MIP vs greedy squad quality across budgets; greedy points show players bought")
    table = _millions(frame, ["budget_eur", "mip_quality", "mip_spend", "greedy_quality", "greedy_spend", "quality_gap", "min_feasible_budget_eur"])
    st.dataframe(table.rename(columns=lambda name: name.replace("_eur", " (€M)") if name.endswith("_eur") else name), use_container_width=True, hide_index=True)


def _show_caps() -> None:
    path = artifact_path("sensitivity").parent / "xi_cap_sensitivity.csv"
    st.subheader("XI search vs node cap")
    if not path.is_file():
        st.info(f"`{path.name}` is not on disk yet. Run `python -m src.pipeline sensitivity`.")
        return
    caps = pd.read_csv(path)
    figure = OUTPUTS / "figures" / "xi_cap_sensitivity.png"
    if figure.is_file():
        st.image(str(figure), caption="BFS and A* quality as the expansion cap grows")
    st.dataframe(_millions(caps, ["bfs_quality", "astar_quality"]), use_container_width=True, hide_index=True)


def render() -> None:
    st.title("Sensitivity")
    st.caption("Member C. Do the squad and XI conclusions survive a different budget or node cap?")
    if artifact_gate("sensitivity"):
        _show_budget(pd.read_csv(artifact_path("sensitivity")))
        _show_caps()
    show_warnings(
        [
            "Below the cheapest legal XI the MIP is infeasible, so there is no quality to compare. "
            "Greedy still returns a partial squad, so its numbers are kept and labelled with players bought.",
            "Rows with `comparable` false compare a full XI with a partial squad.",
            "Every XI search hits its node cap, so BFS versus A* is compared at the cap, not at convergence.",
        ]
    )
