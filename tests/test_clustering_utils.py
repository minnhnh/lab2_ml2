"""Tests for the shared Labwork 2 clustering protocol."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from src.clustering_utils import (
    evaluate_initialization_stability,
    evaluate_kmeans_grid,
)


@pytest.fixture
def clustered_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create a deterministic three-cluster dataset for fast tests."""

    features, labels = make_blobs(
        n_samples=120,
        centers=3,
        n_features=5,
        cluster_std=0.55,
        random_state=17,
    )
    scaled = StandardScaler().fit_transform(features)
    columns = [f"feature_{index}" for index in range(scaled.shape[1])]
    return pd.DataFrame(scaled, columns=columns), pd.Series(labels, name="label")


def test_grid_returns_internal_and_external_metrics(clustered_data) -> None:
    X, y = clustered_data

    result = evaluate_kmeans_grid(X, [2, 3, 4], reference_labels=y)

    assert result["k"].tolist() == [2, 3, 4]
    assert {
        "inertia",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "adjusted_rand",
        "normalized_mutual_info",
    }.issubset(result.columns)
    assert not result.isna().any().any()
    assert result.loc[result["adjusted_rand"].idxmax(), "k"] == 3
    assert result.loc[result["normalized_mutual_info"].idxmax(), "k"] == 3


def test_grid_omits_external_metrics_without_labels(clustered_data) -> None:
    X, _ = clustered_data

    result = evaluate_kmeans_grid(X, [2, 3])

    assert "adjusted_rand" not in result.columns
    assert "normalized_mutual_info" not in result.columns


def test_grid_is_reproducible_for_fixed_random_state(clustered_data) -> None:
    X, y = clustered_data

    first = evaluate_kmeans_grid(X, [2, 3, 4], reference_labels=y, random_state=11)
    second = evaluate_kmeans_grid(X, [2, 3, 4], reference_labels=y, random_state=11)

    assert_frame_equal(first, second)


def test_initialization_stability_returns_one_row_per_strategy_and_seed(
    clustered_data,
) -> None:
    X, y = clustered_data

    result = evaluate_initialization_stability(
        X,
        n_clusters=3,
        random_states=range(5),
        reference_labels=y,
    )

    assert result.shape[0] == 10
    assert result.groupby("init").size().to_dict() == {
        "k-means++": 5,
        "random": 5,
    }
    assert result["partition_stability_ari"].between(-1, 1).all()
    assert not result.isna().any().any()


@pytest.mark.parametrize(
    ("bad_X", "message"),
    [
        (np.array([1.0, 2.0, 3.0]), "two-dimensional"),
        (np.array([[1.0], [2.0]]), "at least three observations"),
        (np.array([[1.0], [np.nan], [3.0]]), "missing or infinite"),
    ],
)
def test_grid_rejects_invalid_feature_matrices(bad_X, message) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_kmeans_grid(bad_X, [2])


@pytest.mark.parametrize("bad_k_values", [[], [1], [4.5], [2, 2]])
def test_grid_rejects_invalid_cluster_counts(clustered_data, bad_k_values) -> None:
    X, _ = clustered_data

    with pytest.raises(ValueError):
        evaluate_kmeans_grid(X, bad_k_values)


def test_grid_rejects_label_length_mismatch(clustered_data) -> None:
    X, y = clustered_data

    with pytest.raises(ValueError, match="one value per observation"):
        evaluate_kmeans_grid(X, [3], reference_labels=y.iloc[:-1])


def test_grid_rejects_missing_reference_label(clustered_data) -> None:
    X, y = clustered_data
    y = y.astype(float)
    y.iloc[0] = np.nan

    with pytest.raises(ValueError, match="contains missing values"):
        evaluate_kmeans_grid(X, [3], reference_labels=y)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_init": 0}, "n_init"),
        ({"max_iter": 0}, "max_iter"),
        ({"tol": 0}, "tol"),
    ],
)
def test_grid_rejects_invalid_kmeans_controls(clustered_data, kwargs, message) -> None:
    X, _ = clustered_data

    with pytest.raises(ValueError, match=message):
        evaluate_kmeans_grid(X, [3], **kwargs)


def test_stability_rejects_duplicate_seeds(clustered_data) -> None:
    X, _ = clustered_data

    with pytest.raises(ValueError, match="must not contain duplicates"):
        evaluate_initialization_stability(
            X,
            n_clusters=3,
            random_states=[1, 1],
        )


def test_stability_rejects_unknown_or_duplicate_strategy(clustered_data) -> None:
    X, _ = clustered_data

    with pytest.raises(ValueError, match="only 'random' and 'k-means\\+\\+'"):
        evaluate_initialization_stability(
            X,
            n_clusters=3,
            random_states=[1, 2],
            init_strategies=["unknown"],
        )

    with pytest.raises(ValueError, match="must not contain duplicates"):
        evaluate_initialization_stability(
            X,
            n_clusters=3,
            random_states=[1, 2],
            init_strategies=["random", "random"],
        )
