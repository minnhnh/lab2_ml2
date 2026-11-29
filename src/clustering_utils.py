"""Reusable clustering evaluation helpers.

The functions in this module keep the K-means protocol and metric definitions
consistent across the Seeds and Human Activity Recognition experiments.
"""

from __future__ import annotations

from collections.abc import Iterable
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def _as_finite_feature_matrix(
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Convert a feature table to a validated floating-point matrix."""

    features = np.asarray(X, dtype=float)
    if features.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix.")
    if features.shape[0] < 3:
        raise ValueError("X must contain at least three observations.")
    if features.shape[1] < 1:
        raise ValueError("X must contain at least one feature.")
    if not np.isfinite(features).all():
        raise ValueError("X contains missing or infinite values.")
    return features


def _as_reference_labels(
    reference_labels: pd.Series | np.ndarray | None,
    n_observations: int,
) -> np.ndarray | None:
    """Validate optional labels used only for external evaluation."""

    if reference_labels is None:
        return None

    labels = np.asarray(reference_labels).reshape(-1)
    if labels.shape[0] != n_observations:
        raise ValueError("reference_labels must have one value per observation.")
    if pd.isna(labels).any():
        raise ValueError("reference_labels contains missing values.")
    return labels


def _validate_kmeans_controls(n_init: int, max_iter: int, tol: float) -> None:
    """Validate controls shared by all K-means runs."""

    if not isinstance(n_init, (int, np.integer)) or n_init < 1:
        raise ValueError("n_init must be a positive integer.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a positive finite number.")


def _validated_integer_values(values: Iterable[int], name: str) -> list[int]:
    """Return a non-empty list of unique integer values without truncation."""

    result = list(values)
    if not result:
        raise ValueError(f"{name} must contain at least one value.")
    if any(not isinstance(value, (int, np.integer)) for value in result):
        raise ValueError(f"Every value in {name} must be an integer.")
    integer_values = [int(value) for value in result]
    if len(set(integer_values)) != len(integer_values):
        raise ValueError(f"{name} must not contain duplicates.")
    return integer_values


def _require_multiple_clusters(cluster_labels: np.ndarray, k: int) -> None:
    """Give a clear error when degenerate data collapse requested clusters."""

    observed_clusters = np.unique(cluster_labels).size
    if observed_clusters < 2:
        raise ValueError(
            f"K-means produced {observed_clusters} distinct cluster for k={k}; "
            "clustering metrics require at least two distinct clusters."
        )


def _silhouette_score(
    features: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    sample_size: int | None,
    random_state: int,
) -> float:
    """Compute the exact or reproducibly sampled Silhouette Score."""

    if sample_size is not None:
        if not isinstance(sample_size, (int, np.integer)) or sample_size < 2:
            raise ValueError("silhouette_sample_size must be at least 2 or None.")
        if sample_size > features.shape[0]:
            raise ValueError(
                "silhouette_sample_size cannot exceed the number of observations."
            )
    return float(
        silhouette_score(
            features,
            cluster_labels,
            sample_size=sample_size,
            random_state=random_state,
        )
    )


def evaluate_kmeans_grid(
    X: pd.DataFrame | np.ndarray,
    k_values: Iterable[int],
    *,
    reference_labels: pd.Series | np.ndarray | None = None,
    init: str = "k-means++",
    n_init: int = 20,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int = 42,
    silhouette_sample_size: int | None = None,
    silhouette_random_state: int = 42,
) -> pd.DataFrame:
    """Fit K-means for several cluster counts and return comparable metrics.

    Reference labels are optional and are used only after model fitting to
    calculate permutation-invariant external metrics. They are never included
    in the feature matrix supplied to K-means.
    """

    features = _as_finite_feature_matrix(X)
    _validate_kmeans_controls(n_init, max_iter, tol)

    cluster_counts = _validated_integer_values(k_values, "k_values")
    if any(k < 2 or k >= features.shape[0] for k in cluster_counts):
        raise ValueError("Every k must satisfy 2 <= k < number of observations.")

    labels_array = _as_reference_labels(reference_labels, features.shape[0])

    rows: list[dict[str, float | int]] = []
    for k in cluster_counts:
        model = KMeans(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            algorithm="lloyd",
        )

        cluster_labels = model.fit_predict(features)
        _require_multiple_clusters(cluster_labels, k)

        cluster_sizes = np.bincount(cluster_labels, minlength=k)
        row: dict[str, float | int] = {
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": _silhouette_score(
                features,
                cluster_labels,
                sample_size=silhouette_sample_size,
                random_state=silhouette_random_state,
            ),
            "davies_bouldin": float(davies_bouldin_score(features, cluster_labels)),
            "calinski_harabasz": float(
                calinski_harabasz_score(features, cluster_labels)
            ),
            "n_iter": int(model.n_iter_),
            "smallest_cluster": int(cluster_sizes.min()),
            "largest_cluster": int(cluster_sizes.max()),
        }

        if labels_array is not None:
            row["adjusted_rand"] = float(
                adjusted_rand_score(labels_array, cluster_labels)
            )
            row["normalized_mutual_info"] = float(
                normalized_mutual_info_score(labels_array, cluster_labels)
            )

        rows.append(row)

    return pd.DataFrame(rows).sort_values("k").reset_index(drop=True)


def evaluate_initialization_stability(
    X: pd.DataFrame | np.ndarray,
    *,
    n_clusters: int,
    random_states: Iterable[int],
    reference_labels: pd.Series | np.ndarray | None = None,
    init_strategies: Iterable[str] = ("random", "k-means++"),
    n_init: int = 1,
    max_iter: int = 300,
    tol: float = 1e-4,
    silhouette_sample_size: int | None = None,
    silhouette_random_state: int = 42,
) -> pd.DataFrame:
    """Compare K-means initialization strategies across random seeds.

    The default of one initialization per fit deliberately exposes the effect
    of the starting centroids. Repeated seeds then show both metric variation
    and partition stability for each initialization strategy.
    """

    features = _as_finite_feature_matrix(X)
    _validate_kmeans_controls(n_init, max_iter, tol)
    if n_clusters < 2 or n_clusters >= features.shape[0]:
        raise ValueError("n_clusters must satisfy 2 <= n_clusters < observations.")

    seeds = _validated_integer_values(random_states, "random_states")
    strategies = list(init_strategies)
    if len(seeds) < 2:
        raise ValueError("At least two random states are required.")
    if not strategies or any(
        strategy not in {"random", "k-means++"} for strategy in strategies
    ):
        raise ValueError("init_strategies may contain only 'random' and 'k-means++'.")
    if len(set(strategies)) != len(strategies):
        raise ValueError("init_strategies must not contain duplicates.")

    labels_array = _as_reference_labels(reference_labels, features.shape[0])

    all_rows: list[dict[str, float | int | str]] = []
    for strategy in strategies:
        strategy_rows: list[dict[str, float | int | str]] = []
        assignments: list[np.ndarray] = []

        for seed in seeds:
            model = KMeans(
                n_clusters=n_clusters,
                init=strategy,
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                random_state=seed,
                algorithm="lloyd",
            )
            cluster_labels = model.fit_predict(features)
            _require_multiple_clusters(cluster_labels, n_clusters)
            assignments.append(cluster_labels)

            cluster_sizes = np.bincount(cluster_labels, minlength=n_clusters)
            row: dict[str, float | int | str] = {
                "init": strategy,
                "seed": seed,
                "inertia": float(model.inertia_),
                "silhouette": _silhouette_score(
                    features,
                    cluster_labels,
                    sample_size=silhouette_sample_size,
                    random_state=silhouette_random_state,
                ),
                "davies_bouldin": float(
                    davies_bouldin_score(features, cluster_labels)
                ),
                "calinski_harabasz": float(
                    calinski_harabasz_score(features, cluster_labels)
                ),
                "n_iter": int(model.n_iter_),
                "smallest_cluster": int(cluster_sizes.min()),
                "largest_cluster": int(cluster_sizes.max()),
            }
            if labels_array is not None:
                row["adjusted_rand"] = float(
                    adjusted_rand_score(labels_array, cluster_labels)
                )
                row["normalized_mutual_info"] = float(
                    normalized_mutual_info_score(labels_array, cluster_labels)
                )
            strategy_rows.append(row)

        for index, row in enumerate(strategy_rows):
            agreements = [
                adjusted_rand_score(assignments[index], assignments[other_index])
                for other_index in range(len(assignments))
                if other_index != index
            ]
            row["partition_stability_ari"] = float(np.mean(agreements))

        all_rows.extend(strategy_rows)

    return (
        pd.DataFrame(all_rows)
        .sort_values(["init", "seed"])
        .reset_index(drop=True)
    )
