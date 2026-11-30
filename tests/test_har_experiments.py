from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import numpy as np
import pandas as pd

from src.har_experiments import (
    _plot_k_sweeps,
    _plot_pca_scatter,
    _plot_representation_comparison,
    _summarize_pca_thresholds,
)


def test_har_plot_labels_follow_alternative_parameters(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    def capture_figure(figure, *_args, **_kwargs) -> None:
        captured.append(
            {
                "suptitle": figure._suptitle.get_text() if figure._suptitle else "",
                "titles": [axis.get_title() for axis in figure.axes],
                "legend_labels": [
                    label
                    for axis in figure.axes
                    for label in axis.get_legend_handles_labels()[1]
                ],
                "tick_labels": [
                    label.get_text()
                    for axis in figure.axes
                    for label in axis.get_xticklabels()
                ],
            }
        )

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture_figure)

    sweep = pd.DataFrame(
        {
            "k": [2, 3, 4],
            "inertia": [30.0, 20.0, 15.0],
            "silhouette": [0.2, 0.3, 0.25],
            "davies_bouldin": [1.4, 1.1, 1.2],
            "calinski_harabasz": [10.0, 12.0, 11.0],
            "adjusted_rand": [0.1, 0.2, 0.3],
            "normalized_mutual_info": [0.2, 0.3, 0.4],
        }
    )
    _plot_k_sweeps(
        sweep,
        sweep,
        Path("."),
        comparison_k=4,
        original_label="Original 42D",
        pca_label="PCA 85%",
    )

    first_plot_labels = captured[0]["legend_labels"]
    assert "Original 42D" in first_plot_labels
    assert "PCA 85%" in first_plot_labels
    assert "Comparison benchmark k = 4" in first_plot_labels

    scores = np.arange(180, dtype=float).reshape(60, 3)
    labels = pd.Series(np.tile(np.arange(1, 7), 10))
    clusters = np.tile(np.arange(4), 15)
    activity_names = {activity_id: f"Activity {activity_id}" for activity_id in range(1, 7)}
    _plot_pca_scatter(
        scores,
        labels,
        clusters,
        activity_names,
        Path("."),
        np.array([0.5, 0.2, 0.1]),
        fitted_representation_label="Original 42D",
    )
    assert "K-means assignments fitted in the original 42D space" in captured[2]["titles"]

    metric_names = [
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "adjusted_rand",
        "normalized_mutual_info",
    ]
    comparison = pd.DataFrame(
        {
            "representation": ["Original 42D", "PCA 85%", "Random 11D"],
            "k": [4, 4, 4],
            **{
                f"{metric}_{stat}": [0.2, 0.3, 0.25]
                for metric in metric_names
                for stat in ("mean", "std")
            },
        }
    )
    _plot_representation_comparison(comparison, Path("."))
    assert captured[-1]["suptitle"].startswith("K-means comparison at benchmark k = 4")
    assert "Original\n42D" in captured[-1]["tick_labels"]
    assert "PCA\n85%" in captured[-1]["tick_labels"]
    assert "Random\n11D" in captured[-1]["tick_labels"]


def test_pca_threshold_summary_uses_first_component_count_meeting_each_target() -> None:
    summary = _summarize_pca_thresholds(
        np.array([0.50, 0.30, 0.15, 0.05]),
        original_dimensions=10,
    )

    assert summary["threshold"].tolist() == [0.80, 0.90, 0.95]
    assert summary["minimum_components"].tolist() == [2, 3, 3]
    np.testing.assert_allclose(
        summary["cumulative_explained_variance"],
        [0.80, 0.95, 0.95],
    )
    assert summary["dimensions_removed"].tolist() == [8, 7, 7]
    np.testing.assert_allclose(
        summary["dimension_reduction_ratio"],
        [0.80, 0.70, 0.70],
    )


def test_pca_threshold_summary_caps_rounding_shortfall_at_available_components() -> None:
    summary = _summarize_pca_thresholds(
        np.array([0.50, 0.30, 0.1999999999999998]),
        original_dimensions=3,
        thresholds=(1.0,),
    )

    assert summary.loc[0, "minimum_components"] == 3
    assert summary.loc[0, "dimensions_removed"] == 0
