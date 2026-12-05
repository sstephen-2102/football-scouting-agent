"""Member B — experiment board: R0, R1, S1 (LSTM / 1D-CNN), C1 and the scorecard."""

import pandas as pd
import streamlit as st

from app.components.results import show_warnings
from src.common.experiment_results import figure_path, load_experiment_report

SHOWN_COLUMNS = ["mae_eur", "rmse_eur", "spearman", "n", "pr_auc", "roc_auc", "brier"]
# Same headers as the web lab Experiment Board table.
COLUMN_LABELS = {
    "mae_eur": "MAE (€M)",
    "rmse_eur": "RMSE (€M)",
    "spearman": "Spearman",
    "n": "n",
    "pr_auc": "PR AUC",
    "roc_auc": "ROC AUC",
    "brier": "Brier",
}


def _cell(column: str, value) -> str:
    """Format one table cell as text, so missing values show as '-' like the web lab."""
    if pd.isna(value):
        return "-"
    if column == "n":
        return f"{int(value):,}"
    if column in ("MAE (€M)", "RMSE (€M)"):
        return f"{value:.2f}"
    return f"{value:.3f}"


def render() -> None:
    st.title("Experiment Board")
    st.caption(
        "Member B. R0 ridge, R1 gradient boosting, S1 LSTM / 1D-CNN, C1 undervalued classifier. "
        "Locked metrics: MAE / RMSE / Spearman and PR AUC / ROC AUC / Brier — not accuracy."
    )
    report = load_experiment_report()
    if report is None:
        st.warning("No experiment report on disk yet. Run `python -m src.pipeline score`, then reload.")
        return

    split = report["split"]
    if split == "val":
        st.info(
            "These numbers are on the **validation** split. The test split is opened once, in the final run."
        )
    else:
        st.success("These numbers are on the **test** split (final run).")

    comparison = report["comparison"]
    table = comparison[[c for c in SHOWN_COLUMNS if c in comparison.columns]].copy()
    if "mae_eur" in table:
        table["mae_eur"] = (table["mae_eur"] / 1e6).round(2)
    if "rmse_eur" in table:
        table["rmse_eur"] = (table["rmse_eur"] / 1e6).round(2)
    table = table.rename(columns=COLUMN_LABELS)
    shown = pd.DataFrame(
        {column: [_cell(column, value) for value in table[column]] for column in table.columns},
        index=table.index.rename("Model"),
    )
    st.subheader(f"Comparison on the {split} split")
    st.dataframe(shown, width="stretch")

    verdict = report["params"].get("S1_vs_R1")
    if verdict is not None:
        if verdict == "R1":
            st.write("**Sequence vs tabular:** R1 beats S1 on Spearman on this split.")
        elif verdict == "S1":
            st.write("**Sequence vs tabular:** S1 beats R1 on Spearman on this split.")
        else:
            st.write("**Sequence vs tabular:** tie on Spearman.")
        st.caption(
            "S1 sees only appearance channels (minutes, goals, assists, cards over the last 10 games). "
            "R1 uses season aggregates only (not the last known value; that ablation is R1_plus_last_value), "
            "so this is not an equal-information test."
        )

    ablation = report["params"].get("S1_plus_tabular_vs_R1")
    if ablation is not None:
        st.write(
            "**Equal-information check:** the same LSTM with the R1 features added. "
            f"Winner on Spearman: **{ablation}**."
        )
        st.caption(
            "If R1 still wins here, the sequence windows add nothing beyond the tabular features on this split."
        )

    window_check = report["params"].get("S1_plus_tabular_vs_tabular_only")
    if window_check is not None:
        st.write(
            "**Window check:** the same network with no appearance windows (tabular-only control), "
            f"compared with S1_LSTM_plus_tabular. Winner on Spearman: **{window_check}**."
        )
        st.caption(
            "If the control matches or beats the LSTM with the features, the windows add nothing on this split."
        )

    tabular_vs_r1 = report["params"].get("S1_tabular_only_vs_R1")
    if tabular_vs_r1 is not None:
        st.write(
            "**Tabular-only vs R1:** same season features, no appearance windows. "
            f"Winner on Spearman: **{tabular_vs_r1}** "
            "(gaps below 0.001 count as a tie)."
        )

    seed_sweep = report["params"].get("sequence_seed_sweep")
    if seed_sweep:
        st.write(
            f"**Window-check seed sweep ({seed_sweep['split']}, {seed_sweep['n_seeds']} seeds):** "
            f"tabular-only Spearman "
            f"{seed_sweep['S1_tabular_only_spearman_mean']:.3f}±{seed_sweep['S1_tabular_only_spearman_std']:.3f}; "
            f"LSTM+tabular "
            f"{seed_sweep['S1_LSTM_plus_tabular_spearman_mean']:.3f}±{seed_sweep['S1_LSTM_plus_tabular_spearman_std']:.3f}. "
            f"Control matched or beat the LSTM in "
            f"{seed_sweep['control_matches_or_beats_lstm']}/{seed_sweep['n_seeds']} seeds "
            f"(control wins {seed_sweep['control_wins']}, ties {seed_sweep['ties']}, "
            f"LSTM wins {seed_sweep['lstm_wins']})."
        )
        st.caption(
            "Seeds are fixed in advance. Validation is the primary claim; the same seeds on test "
            "are a confirmation only. The comparison table above is still the single seed-42 run."
        )

    scorecard = report["params"].get("scorecard_features")
    if scorecard:
        st.write("**Scorecard fields (from permutation importance):** " + ", ".join(scorecard))

    importance = report["importance"]
    if importance is not None and not importance.empty:
        st.subheader("Permutation importance (validation RMSE rise)")
        chart = importance.set_index("feature")["importance_mean"]
        st.bar_chart(chart)

    left, right = st.columns(2)
    for column, name, caption in (
        (left, "r0_vs_r1", "Error and ranking for persistence, R0, R1 and the scorecard"),
        (right, "pr_roc", "Undervalued classifier (C1): precision-recall and ROC"),
    ):
        path = figure_path(name)
        with column:
            if path is not None:
                st.image(str(path), caption=caption)

    show_warnings(
        [
            "Threshold for “undervalued” is frozen on validation residuals, never retuned on test.",
            "Portrait CNNs are out of scope.",
            "Negative results stay in scope: S1 currently loses to R1 on the split shown above (validation before the final run, test after).",
        ]
    )
