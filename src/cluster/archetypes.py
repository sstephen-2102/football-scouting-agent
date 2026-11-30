
from __future__ import annotations

import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    davies_bouldin_score,
    pairwise_distances_argmin,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import (
    CLUSTER_FEATURE_COLUMNS,
    FORBIDDEN_VALUE_COLUMNS,
    OUTPUTS,
    RANDOM_STATE,
    SNAPSHOT_DATE,
)
from src.common.exceptions import (
    DataLoadError,
    DataValidationError,
    InvalidParameterError,
    LeakageError,
)


def cluster_feature_columns() -> tuple[str, ...]:
    """Numeric columns used inside k-means / GMM / agglomerative."""
    return CLUSTER_FEATURE_COLUMNS


def cluster_feature_matrix(train: pd.DataFrame) -> pd.DataFrame:
    """Prepare training inputs and retain their fitted preprocessing."""
    if not isinstance(train, pd.DataFrame) or train.empty:
        raise DataValidationError("Provide a non-empty training DataFrame.")
    if train.columns.duplicated().any():
        raise DataValidationError("Column names must be unique.")

    forbidden = sorted(set(FORBIDDEN_VALUE_COLUMNS) & set(train.columns))
    if forbidden:
        raise LeakageError(f"Forbidden value columns: {forbidden}")
    if "split" in train and not train["split"].eq("train").all():
        raise LeakageError("Fit preprocessing on training rows only.")

    columns = list(CLUSTER_FEATURE_COLUMNS)
    missing = sorted(set(columns) - set(train.columns))
    if missing:
        raise DataValidationError(f"Missing clustering inputs: {missing}")

    try:
        features = train.loc[:, columns].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise DataValidationError("Clustering inputs must be numeric.") from error
    if features.isna().all().any():
        raise DataValidationError("An input column has no observed values.")
    if features.isin([float("inf"), float("-inf")]).any().any():
        raise DataValidationError("Clustering inputs cannot contain infinity.")

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    result = pd.DataFrame(
        preprocessor.fit_transform(features),
        columns=columns,
        index=train.index,
    )
    result.attrs["preprocessor"] = preprocessor
    return result


def fit_kmeans(
    features: pd.DataFrame,
    k: int,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Fit k-means++ to prepared training inputs and retain preprocessing."""
    values = _matrix(features)
    _check_k(k, len(values))
    model = KMeans(
        n_clusters=int(k),
        init="k-means++",
        n_init=10,
        random_state=random_state,
    ).fit(values)
    return _remember(model, features)


def fit_gmm(features: pd.DataFrame, k: int, random_state: int = RANDOM_STATE) -> Any:
    """Fit a full-covariance GMM on prepared training inputs."""
    values = _matrix(features)
    _check_k(k, len(values))
    if len(values) < 2:
        raise InvalidParameterError("GMM requires at least two rows.")
    model = GaussianMixture(
        n_components=int(k), covariance_type="full", random_state=random_state
    ).fit(values)
    model.labels_ = model.predict(values)
    return _remember(model, features)


def fit_agglomerative(
    features: pd.DataFrame,
    k: int,
    subsample: int = 2000,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Fit Ward linkage on a seeded sample, then predict by nearest centroid."""
    values = _matrix(features)
    _check_k(k, len(values))
    if (
        isinstance(subsample, bool)
        or not isinstance(subsample, Integral)
        or subsample < k
    ):
        raise InvalidParameterError("subsample must be an integer at least k.")
    indices = np.arange(len(values))
    if len(values) > subsample:
        indices = np.sort(
            np.random.default_rng(random_state).choice(
                len(values), int(subsample), replace=False
            )
        )
    sample = values[indices]
    labels = AgglomerativeClustering(n_clusters=int(k), linkage="ward").fit_predict(
        sample
    )
    centers = np.vstack([sample[labels == i].mean(axis=0) for i in range(k)])
    model = CentroidArchetypes(centers, indices, labels)
    model.labels_ = model.predict(values)
    return _remember(model, features)


def select_k(
    features: pd.DataFrame,
    k_range: tuple[int, int] = (4, 12),
    random_state: int = RANDOM_STATE,
) -> dict:
    """Choose training k by mean silhouette; ties use Davies-Bouldin then k.

    Above 2,000 rows silhouette uses a fixed seeded sample for efficiency.
    Davies-Bouldin and GMM BIC use all training rows.
    """
    values = _matrix(features)
    if (
        not isinstance(k_range, (tuple, list))
        or len(k_range) != 2
        or any(isinstance(k, bool) or not isinstance(k, Integral) for k in k_range)
    ):
        raise InvalidParameterError("k_range must contain two integers.")
    lo, hi = map(int, k_range)
    if not 2 <= lo <= hi < len(values):
        raise InvalidParameterError("Require 2 <= lower k <= upper k < row count.")
    rows = []
    for k in range(lo, hi + 1):
        model = fit_kmeans(features, k, random_state)
        mixture = fit_gmm(features, k, random_state)
        silhouette, db = _quality(values, model.labels_, random_state)
        rows.append(
            {
                "k": k,
                "silhouette": silhouette,
                "davies_bouldin": db,
                "bic": float(mixture.bic(values)),
            }
        )
    scores = pd.DataFrame(rows)
    best = scores.sort_values(
        ["silhouette", "davies_bouldin", "k"], ascending=[False, True, True]
    ).iloc[0]
    return {"k": int(best["k"]), "scores": scores, "rule": "max_silhouette"}


def assign_archetypes(model: Any, player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Apply the unchanged training imputer/scaler to every split."""
    processor = getattr(model, "preprocessor_", None)
    columns = list(getattr(model, "feature_columns_", ()))
    if processor is None or not columns:
        raise DataValidationError(
            "Fit using cluster_feature_matrix(train) before assigning labels."
        )
    if not isinstance(player_seasons, pd.DataFrame) or player_seasons.empty:
        raise DataValidationError("Provide non-empty player-season data.")
    if not set(columns).issubset(player_seasons.columns):
        raise DataValidationError("Required fitted feature columns are missing.")
    try:
        transformed = processor.transform(
            player_seasons[columns].apply(pd.to_numeric, errors="raise")
        )
    except (TypeError, ValueError) as error:
        raise DataValidationError(
            "Player-season inputs cannot be transformed."
        ) from error
    if not np.isfinite(transformed).all():
        raise DataValidationError("Prediction inputs must be finite.")
    result = player_seasons.copy()
    result["archetype"] = model.predict(transformed).astype(int)
    return result


def profile_archetypes(labeled: pd.DataFrame) -> pd.DataFrame:
    """Describe statistical style and later value only after fitting."""
    fields = [
        "goals_per90",
        "assists_per90",
        "yellow_per90",
        "red_per90",
        "minutes",
        "age",
    ]
    if labeled.empty or not {
        "archetype",
        "position",
        "next_value_eur",
        *fields,
    }.issubset(labeled.columns):
        raise DataValidationError(
            "Profiles need archetype, position, later value and style columns."
        )
    grouped = labeled.groupby("archetype", sort=True)
    profiles = grouped[fields].mean()
    profiles["median_next_value_eur"] = grouped["next_value_eur"].median()
    profiles["position_mode"] = grouped["position"].agg(
        lambda x: str(x.mode().iloc[0]) if not x.mode().empty else "Unknown"
    )
    profiles["n_player_seasons"] = grouped.size()
    (OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(13, 5), layout="constrained")
    axes = fig.subplots(1, 2)
    style = profiles[fields]
    normalized = (style - style.mean()) / style.std(ddof=0).replace(0, 1)
    normalized.plot.bar(ax=axes[0], width=0.8)
    axes[0].set(
        title="Statistical player archetypes",
        xlabel="Archetype",
        ylabel="Standardized group mean",
    )
    axes[0].tick_params(axis="x", rotation=0)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=6, fontsize=8)
    (profiles["median_next_value_eur"] / 1_000_000).plot.bar(
        ax=axes[1], color="#297a8c"
    )
    axes[1].set(
        title="Later value: descriptive only",
        xlabel="Archetype",
        ylabel="Median later value (EUR millions)",
    )
    axes[1].tick_params(axis="x", rotation=0)
    fig.savefig(OUTPUTS / "figures/archetype_profiles.png", dpi=160)
    return profiles.reset_index()


def export_archetypes() -> Path:
    """Fit all three methods and export Member A's team handoff."""
    source = OUTPUTS / "splits/player_season_split.parquet"
    if not source.is_file():
        raise DataLoadError(
            f"Missing {source}; run python -m src.pipeline build-seasons."
        )
    frame = pd.read_parquet(source)
    from src.data.leakage import assert_split_is_time_ordered

    assert_split_is_time_ordered(frame)
    train = frame.loc[frame["split"].eq("train")]
    features = cluster_feature_matrix(train)
    selection = select_k(features)
    k = selection["k"]
    models = {
        "kmeans": fit_kmeans(features, k),
        "gmm": fit_gmm(features, k),
        "agglomerative": fit_agglomerative(features, k),
    }
    values = _matrix(features)
    comparison = []
    for name, model in models.items():
        silhouette, db = _quality(values, model.labels_, RANDOM_STATE)
        comparison.append(
            {
                "algorithm": name,
                "k": k,
                "silhouette": silhouette,
                "davies_bouldin": db,
                "bic": float(model.bic(values)) if name == "gmm" else None,
            }
        )
    labeled = assign_archetypes(models["kmeans"], frame)
    profiles = profile_archetypes(labeled)
    directory = OUTPUTS / "clustering"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "archetype_labels.parquet"
    labeled.to_parquet(destination, index=False)
    profiles.to_csv(directory / "archetype_profiles.csv", index=False)
    selection["scores"].to_csv(directory / "k_selection.csv", index=False)
    pd.DataFrame(comparison).to_csv(directory / "algorithm_comparison.csv", index=False)
    fig = Figure(figsize=(11, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    axes[0].plot(selection["scores"]["k"], selection["scores"]["silhouette"], "o-")
    axes[0].axvline(k, color="#c06b30", linestyle="--", label=f"Selected k={k}")
    axes[0].set(
        title="Training-only k selection",
        xlabel="Number of groups",
        ylabel="Silhouette",
    )
    axes[0].legend()
    axes[1].bar(
        [r["algorithm"] for r in comparison],
        [r["silhouette"] for r in comparison],
        color="#297a8c",
    )
    axes[1].set(title=f"Method comparison at k={k}", ylabel="Silhouette")
    fig.savefig(OUTPUTS / "figures/clustering_comparison.png", dpi=160)
    manifest = {
        "k": k,
        "rule": selection["rule"],
        "primary_algorithm": "kmeans",
        "random_state": RANDOM_STATE,
        "snapshot_date": SNAPSHOT_DATE,
        "feature_columns": list(CLUSTER_FEATURE_COLUMNS),
        "train_rows": len(train),
        "training_seasons": sorted(train["season"].unique().astype(int).tolist()),
        "counts_by_split": {
            str(a): int(b) for a, b in frame["split"].value_counts().items()
        },
        "silhouette_table": selection["scores"].to_dict(orient="records"),
        "algorithm_comparison": comparison,
        "silhouette_sample_n": min(len(train), 2000),
        "scaler_note": "Median imputation and StandardScaler fitted on train only and reused unchanged.",
        "profile_note": "Profiles include all splits; later value is descriptive and never used to fit or choose k.",
        "agglomerative_note": "Ward on at most 2000 seeded training rows; nearest-centroid prediction thereafter.",
    }
    (directory / "clustering_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUTPUTS / "models").mkdir(exist_ok=True)
    joblib.dump(models, OUTPUTS / "models/archetypes.joblib")
    return destination


def _matrix(features):
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise DataValidationError("Provide a non-empty feature DataFrame.")
    if (
        set(FORBIDDEN_VALUE_COLUMNS)
        | {"next_value_eur", "log_next_value", "prev_value_eur", "pred_value"}
    ).intersection(features.columns):
        raise LeakageError("Values cannot be clustering estimator inputs.")
    try:
        values = features.to_numpy(dtype=float)
    except (ValueError, TypeError) as error:
        raise DataValidationError("Inputs must be numeric.") from error
    if not np.isfinite(values).all():
        raise DataValidationError("Estimator inputs must be finite and imputed.")
    return values


def _check_k(k, n):
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= n:
        raise InvalidParameterError("k must be an integer between 1 and the row count.")


def _remember(model, features):
    model.preprocessor_ = features.attrs.get("preprocessor")
    model.feature_columns_ = tuple(features.columns)
    return model


def _quality(values, labels, random_state):
    if not 1 < len(np.unique(labels)) < len(values):
        raise DataValidationError("Metrics require 2 to n-1 distinct groups.")
    return (
        float(
            silhouette_score(
                values,
                labels,
                sample_size=min(len(values), 2000),
                random_state=random_state,
            )
        ),
        float(davies_bouldin_score(values, labels)),
    )


@dataclass
class CentroidArchetypes:
    cluster_centers_: np.ndarray
    sample_indices_: np.ndarray
    sample_labels_: np.ndarray

    def predict(self, features):
        values = np.asarray(features, dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] != self.cluster_centers_.shape[1]
            or not np.isfinite(values).all()
        ):
            raise DataValidationError(
                "Prediction inputs do not match the fitted feature matrix."
            )
        return pairwise_distances_argmin(values, self.cluster_centers_)

