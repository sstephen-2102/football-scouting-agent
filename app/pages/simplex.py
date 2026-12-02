"""Member C: hand-built Simplex on a tiny budget LP."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path
from src.common.exceptions import InvalidParameterError
from src.optimize.simplex import simplex


def _tableau_frame(tableau: list[list[float]], variables: list[str], row_labels: list[str]) -> pd.DataFrame:
    slacks = [f"s{i + 1}" for i in range(len(tableau[0]) - len(variables) - 1)]
    return pd.DataFrame(
        [[round(value, 4) for value in row] for row in tableau],
        columns=[*variables, *slacks, "RHS"],
        index=row_labels,
    )


def _show_demo(payload: dict) -> None:
    variables = payload["variables"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", payload["status"])
    c2.metric("Objective value", f"{payload['objective_value']:.2f}")
    c3.metric("Pivots", payload["pivots"])
    st.markdown(f"**Story.** {payload['story']}")
    terms = " + ".join(f"{c:g}·{name}" for c, name in zip(payload["objective"], variables, strict=True))
    st.markdown(f"Maximise **{terms}**, subject to:")
    for row in payload["constraints"]:
        lhs = " + ".join(f"{c:g}·{name}" for c, name in zip(row["coefficients"], variables, strict=True) if c)
        st.markdown(f"- {lhs} ≤ {row['rhs']:g} ({row['label']})")
    st.markdown(
        "Optimum: "
        + ", ".join(f"{name} = {value:g}" for name, value in zip(variables, payload["x"], strict=True))
    )

    history = payload["tableau_history"]
    labels = [row["label"] for row in payload["constraints"]] + ["objective row (z)"]
    step = st.slider("Tableau step (0 = start, last = optimal)", 0, len(history) - 1, 0)
    st.dataframe(_tableau_frame(history[step], variables, labels), use_container_width=True)
    if step < len(history) - 1:
        st.caption("A negative value in the objective row means that column can still raise the objective.")
    else:
        st.caption("No negative values left in the objective row, so this tableau is optimal.")


def _try_your_own(payload: dict) -> None:
    variables = payload["variables"]
    constraints = payload["constraints"]
    st.subheader("Try your own numbers")
    st.caption("Same two variables and three constraints. Change the coefficients and re-solve.")
    columns = st.columns(len(variables))
    objective = [
        column.number_input(f"Objective weight, {name}", value=float(weight), step=0.5, key=f"obj_{index}")
        for index, (column, name, weight) in enumerate(zip(columns, variables, payload["objective"], strict=True))
    ]
    rhs_columns = st.columns(len(constraints))
    rhs = [
        column.number_input(f"Limit: {row['label']}", value=float(row["rhs"]), step=0.5, key=f"rhs_{index}")
        for index, (column, row) in enumerate(zip(rhs_columns, constraints, strict=True))
    ]
    if st.button("Solve with Simplex"):
        try:
            result = simplex(objective, [row["coefficients"] for row in constraints], rhs, maximize=True)
        except InvalidParameterError as exc:
            st.warning(str(exc))
            return
        if result["status"] != "optimal":
            st.warning(f"Solver status: {result['status']}.")
            return
        st.success(
            "Optimum: "
            + ", ".join(f"{name} = {value:g}" for name, value in zip(variables, result["x"], strict=True))
            + f" with objective value {result['objective_value']:.2f} "
            f"after {max(len(result['tableau_history']) - 1, 0)} pivots."
        )


def render() -> None:
    st.title("Simplex Lab")
    st.caption("Member C. A hand-written Simplex on a tiny budget split. Teaching demo, not the squad optimiser.")
    if artifact_gate("simplex"):
        payload = json.loads(artifact_path("simplex").read_text(encoding="utf-8"))
        _show_demo(payload)
        _try_your_own(payload)
    show_warnings(
        [
            "This is a synthetic two-variable problem so each pivot can be followed by hand.",
            "The real squad allocation is an integer program (Squad Builder page), solved with CBC, not Simplex alone.",
        ]
    )
