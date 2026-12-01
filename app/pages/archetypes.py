"""Member A — clustering lab."""

"""Member A's artifact-only archetype lab."""

import json

import pandas as pd
import streamlit as st

from app.components.results import artifact_gate, show_warnings
from src.artifacts import artifact_path


def render() -> None:
    st.title("Archetype Lab")
    st.caption(
        "Statistical player groups learned from training seasons; market value is excluded from fitting."
    )
    if artifact_gate("archetypes"):
        root = artifact_path("archetypes").parent
        try:
            manifest = json.loads(
                (root / "clustering_manifest.json").read_text(encoding="utf-8")
            )
            profiles = pd.read_csv(root / "archetype_profiles.csv")
            labels = pd.read_parquet(artifact_path("archetypes"))
            comparison = pd.read_csv(root / "algorithm_comparison.csv")
        except (OSError, ValueError) as error:
            st.error(
                f"The clustering export is incomplete. Rerun python -m src.pipeline cluster. {error}"
            )
            return
        left, center, right = st.columns(3)
        left.metric("Selected groups", manifest["k"])
        center.metric("Training player-seasons", f"{manifest['train_rows']:,}")
        right.metric("Labelled player-seasons", f"{len(labels):,}")
        st.write("Group profiles (original units)")
        st.dataframe(profiles, hide_index=True)
        st.image(str(root.parent / "figures/archetype_profiles.png"))
        st.write("Training-only method comparison")
        st.dataframe(comparison, hide_index=True)
        st.image(str(root.parent / "figures/clustering_comparison.png"))
        st.caption(
            f"Silhouette uses a seeded sample of {manifest['silhouette_sample_n']:,} training rows; Davies-Bouldin and BIC use all training rows."
        )
        group = st.selectbox(
            "Inspect an archetype", sorted(labels["archetype"].unique().tolist())
        )
        fields = [
            "player_id",
            "season",
            "split",
            "position",
            "archetype",
            "goals_per90",
            "assists_per90",
            "minutes",
            "age",
        ]
        st.dataframe(labels.loc[labels["archetype"].eq(group), fields], hide_index=True)
        st.download_button(
            "Download player labels (CSV)",
            labels.to_csv(index=False),
            "archetype_labels.csv",
            "text/csv",
        )
    show_warnings(
        [
            "Imputation, scaling and clustering fit on training rows only.",
            "Later value is descriptive, never a fitting input. Group IDs are identifiers, not rankings.",
            "These basic appearance statistics do not establish detailed tactical roles such as pressing ability.",
        ]
    )
