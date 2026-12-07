"""Member A's artifact-only forecast lab."""

import json

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path


def render() -> None:
    st.title("Forecast Lab")
    st.caption(
        "Weekly Big-5 goals: STL, classical decomposition, Holt-Winters and ARIMA."
    )
    if artifact_gate("forecast"):
        root = artifact_path("forecast").parent
        try:
            budget = json.loads(artifact_path("forecast").read_text(encoding="utf-8"))
            comparison = pd.read_csv(root / "model_comparison.csv")
            series = pd.read_csv(root / "series.csv", parse_dates=["date"])
        except (OSError, ValueError) as error:
            st.error(
                f"The forecast export is incomplete. Rerun python -m src.pipeline forecast. {error}"
            )
            return
        left, center, right = st.columns(3)
        left.metric(
            "Selected model", budget["selected_model"].replace("_", " ").title()
        )
        center.metric("Test MAE (goals / week)", f"{budget['test_mae']:.1f}")
        right.metric("Test MAPE, fixture weeks", f"{budget['mape']:.1%}")
        if budget["unstable"]:
            st.warning(
                "Forecast stability checks failed. The forecast fails the all-week stability check "
                "because percentage errors become very large in weeks with few or zero goals, "
                "so the squad optimiser uses a separate budget."
            )
        else:
            st.info(
                f"Illustrative research budget: EUR {budget['budget_eur']:,.0f}. This is not a real transfer cap."
            )
        st.dataframe(comparison, hide_index=True)
        st.caption(
            "The model is chosen using 2023/24 validation MAE (goals per week). The 2024/25 test window is reserved for confirmation."
        )
        st.image(str(root.parent / "figures/forecast_comparison.png"))
        st.image(str(root.parent / "figures/stl_decompose.png"))
        with st.expander("Classical decomposition"):
            st.image(str(root.parent / "figures/classical_decompose.png"))
        st.dataframe(series, hide_index=True)
        st.download_button(
            "Download forecast data",
            series.to_csv(index=False),
            "weekly_goals_forecast.csv",
            "text/csv",
        )
    show_warnings(
        [
            "MAPE is computed on weeks with at least one Big-5 fixture. Off-weeks have no fixtures and zero goals, so they are excluded from MAPE; MAE covers every week.",
            "Budget scaling is illustrative. Member C can use a user-supplied budget independently.",
            "The separate future forecast is refitted after locked validation/test evaluation.",
        ]
    )
