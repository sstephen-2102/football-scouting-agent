"""Member C — MIP squad builder."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path
from src.common.config import PROJECT_ROOT, VAL_SEASONS
from src.common.exceptions import InvalidParameterError, NotBuiltError
from src.optimize.squad import run_squad

RERUN_KEY = "squad_rerun"


def _summary(manifest: dict[str, Any], table: pd.DataFrame, budget: float, label: str) -> None:
    mip = manifest.get("mip", {})
    greedy = manifest.get("greedy", {})
    comparison = manifest.get("comparison", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Budget B ({label})", f"€{budget / 1e6:.1f}M")
    c2.metric(
        "MIP Quality",
        f"€{mip.get('quality', 0.0) / 1e6:.2f}M",
        f"{len(mip.get('player_ids', []))}/11 ({mip.get('status', '')})",
    )
    c3.metric(
        "Greedy Quality",
        f"€{greedy.get('quality', 0.0) / 1e6:.2f}M",
        f"{len(greedy.get('player_ids', []))}/11 ({greedy.get('status', '')})",
    )
    c4.metric("MIP − Greedy Gap", f"€{comparison.get('quality_gap', 0.0) / 1e6:.2f}M")
    if mip.get("status") != "optimal":
        st.warning(
            f"No legal XI fits €{budget / 1e6:.1f}M on this shortlist (MIP status: {mip.get('status', 'unknown')}). "
            "The greedy squad below is partial. The Sensitivity page lists the cheapest budget with a legal XI."
        )


def render() -> None:
    st.title("Squad Builder")
    st.caption(
        "Member C. MIP under budget *B* versus greedy “buy the top predicted values until broke.”"
    )
    ready = artifact_gate("squad")

    default_budget = 290_000_000.0
    if ready:
        csv_path = artifact_path("squad")
        manifest_path = csv_path.parent / "allocation_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            default_budget = float(manifest.get("budget_eur", default_budget))
            _summary(manifest, pd.read_csv(csv_path), default_budget, "saved")
            fig_path = PROJECT_ROOT / manifest.get("comparison", {}).get("figure_path", "")
            if fig_path.is_file():
                st.image(str(fig_path), caption="MIP vs Greedy squad quality and spend")

        st.subheader("Selected Players (`squad.csv`)")
        st.dataframe(pd.read_csv(csv_path), width="stretch", hide_index=True)

    with st.expander("Re-run allocation (shows a new result; the saved squad is not changed)"):
        club_id = st.number_input("Club ID", min_value=1, value=11, step=1)
        season = st.number_input(
            "Season start year (validation season by default)",
            min_value=2018,
            value=int(VAL_SEASONS[0]),
            step=1,
        )
        budget = st.number_input(
            "Budget EUR", min_value=1.0, value=default_budget, step=5_000_000.0
        )
        if st.button("Run allocation"):
            try:
                table, manifest = run_squad(int(club_id), int(season), float(budget))
                st.session_state[RERUN_KEY] = {"table": table, "manifest": manifest, "budget": float(budget)}
            except (NotBuiltError, InvalidParameterError, FileNotFoundError) as exc:
                st.session_state.pop(RERUN_KEY, None)
                st.warning(str(exc))

    rerun = st.session_state.get(RERUN_KEY)
    if rerun:
        st.subheader("Re-run result (not saved)")
        _summary(rerun["manifest"], rerun["table"], rerun["budget"], "re-run")
        st.dataframe(rerun["table"], width="stretch", hide_index=True)

    show_warnings(
        [
            "Same *B* for MIP and greedy. Negative results stay in scope.",
            "Greedy often buys only a few stars before the money runs out, so the quality gap compares "
            "a full XI with a partial squad. Read the players-bought counts next to it. "
            "The Sensitivity page shows this across budgets.",
        ]
    )
