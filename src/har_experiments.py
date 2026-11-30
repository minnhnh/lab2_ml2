"""Reproducible Human Activity Recognition clustering experiments."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.clustering_utils import (
    evaluate_initialization_stability,
    evaluate_kmeans_grid,
)
from src.har_utils import load_har_dataset


def _save_cluster_class_counts(
    y: pd.Series,
    cluster_labels: np.ndarray,
    activity_names: dict[int, str],
    representation: str,
) -> pd.DataFrame:
    counts = (
        pd.DataFrame({"activity_id": y.to_numpy(), "cluster": cluster_labels})
        .value_counts()
        .rename("observations")
        .reset_index()
    )
    counts.insert(0, "representation", representation)
    counts["activity_name"] = counts["activity_id"].map(activity_names)
    return counts


def _plot_k_sweeps(
    original_results: pd.DataFrame,
    pca_results: pd.DataFrame,
    output_dir: Path,
    comparison_k: int,
    original_label: str,
    pca_label: str,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    specs = [
        ("inertia", "Inertia (WCSS)", "Lower; inspect the elbow"),
        ("silhouette", "Silhouette Score", "Higher is better"),
        ("davies_bouldin", "Davies-Bouldin Index", "Lower is better"),
        ("calinski_harabasz", "Calinski-Harabasz Score", "Higher is better"),
    ]
    colors = {original_label: "#356AA0", pca_label: "#D07C24"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (metric, ylabel, title) in zip(axes.flat, specs):
        for name, results in (
            (original_label, original_results),
            (pca_label, pca_results),
        ):
            ax.plot(
                results["k"],
                results[metric],
                color=colors[name],
                marker="o",
                linewidth=1.8,
                label=name,
            )
        ax.axvline(
            comparison_k,
            color="#2E8B57",
            linestyle="--",
            linewidth=1.5,
            label=f"Comparison benchmark k = {comparison_k}",
        )
        ax.set_xlabel("Number of clusters k")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(original_results["k"].tolist())
    axes[0, 0].legend(frameon=False)
    fig.suptitle("HAR K-means internal metrics across k", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "har_k_selection_internal_metrics.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for name, results in (
        (original_label, original_results),
        (pca_label, pca_results),
    ):
        ax.plot(
            results["k"],
            results["adjusted_rand"],
            marker="o",
            linewidth=1.8,
            color=colors[name],
            label=f"{name} ARI",
        )
        ax.plot(
            results["k"],
            results["normalized_mutual_info"],
            marker="s",
            linewidth=1.5,
            linestyle=":",
            color=colors[name],
            label=f"{name} NMI",
        )
    ax.axvline(
        comparison_k,
        color="#2E8B57",
        linestyle="--",
        linewidth=1.5,
        label=f"Comparison benchmark k = {comparison_k}",
    )
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("External agreement score")
    ax.set_xticks(original_results["k"].tolist())
    ax.set_ylim(0, 1)
    ax.set_title("Agreement with withheld activity labels")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output_dir / "har_k_selection_external_metrics.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_initialization(runs: pd.DataFrame, output_dir: Path) -> None:
    order = ["random", "k-means++"]
    colors = ["#E67E22", "#2E8B57"]
    specs = [
        ("inertia", "Inertia (WCSS)", "Lower is better"),
        ("silhouette", "Silhouette Score", "Higher is better"),
        ("adjusted_rand", "Adjusted Rand Index", "Higher is better"),
        ("normalized_mutual_info", "Normalized Mutual Information", "Higher is better"),
        ("partition_stability_ari", "Partition stability ARI", "Higher is more stable"),
        ("n_iter", "Iterations to converge", "Lower is faster"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for ax, (metric, label, title) in zip(axes.flat, specs):
        values = [
            runs.loc[runs["init"].eq(strategy), metric].to_numpy()
            for strategy in order
        ]
        boxes = ax.boxplot(
            values,
            tick_labels=order,
            patch_artist=True,
            widths=0.55,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "#222222",
                "markeredgecolor": "#222222",
                "markersize": 5,
            },
        )
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
            box.set_alpha(0.75)
        ax.set_ylabel(label)
        ax.set_title(title)
    fig.suptitle("HAR initialization sensitivity across 20 random seeds", fontsize=15, fontweight="bold")
    fig.savefig(output_dir / "har_initialization_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    threshold_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    cumulative = np.cumsum(explained_variance_ratio)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    first_n = min(40, len(explained_variance_ratio))
    axes[0].bar(np.arange(1, first_n + 1), explained_variance_ratio[:first_n], color="#356AA0")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title("Scree plot (first 40 components)")
    axes[0].set_xticks(np.arange(1, first_n + 1, 3))
    axes[1].plot(np.arange(1, len(cumulative) + 1), cumulative, color="#356AA0", linewidth=2)
    threshold_colors = ["#8E5EA2", "#E67E22", "#2E8B57", "#C94C4C"]
    for color, row in zip(threshold_colors, threshold_summary.itertuples(index=False)):
        axes[1].axhline(row.threshold, color=color, linestyle=":", alpha=0.65)
        axes[1].axvline(row.minimum_components, color=color, linestyle="--", alpha=0.75)
        axes[1].scatter(
            [row.minimum_components],
            [row.cumulative_explained_variance],
            color=color,
            zorder=3,
            label=f"{row.threshold:.0%}: {row.minimum_components} PCs",
        )
    axes[1].set_xlabel("Number of principal components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Cumulative explained variance")
    axes[1].legend(frameon=False)
    fig.suptitle("PCA dimensionality selection on standardized HAR features", fontsize=14, fontweight="bold")
    fig.savefig(output_dir / "har_pca_explained_variance.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _summarize_pca_thresholds(
    explained_variance_ratio: np.ndarray,
    original_dimensions: int,
    thresholds: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> pd.DataFrame:
    """Return the smallest PCA dimensionality meeting each variance threshold."""

    ratios = np.asarray(explained_variance_ratio, dtype=float)
    if ratios.ndim != 1 or len(ratios) == 0:
        raise ValueError("explained_variance_ratio must be a non-empty one-dimensional array.")
    if original_dimensions < len(ratios):
        raise ValueError("original_dimensions cannot be smaller than the number of PCA components.")
    if not thresholds or any(not 0 < threshold <= 1 for threshold in thresholds):
        raise ValueError("PCA thresholds must be in (0, 1].")

    cumulative = np.cumsum(ratios)
    rows: list[dict[str, float | int]] = []
    for threshold in sorted(set(thresholds)):
        minimum_components = min(
            int(np.searchsorted(cumulative, threshold, side="left") + 1),
            len(cumulative),
        )
        rows.append(
            {
                "threshold": float(threshold),
                "minimum_components": minimum_components,
                "cumulative_explained_variance": float(cumulative[minimum_components - 1]),
                "dimensions_removed": int(original_dimensions - minimum_components),
                "dimension_reduction_ratio": float(
                    (original_dimensions - minimum_components) / original_dimensions
                ),
            }
        )
    return pd.DataFrame(rows)


def _plot_pca_scatter(
    scores: np.ndarray,
    labels: pd.Series,
    clusters: np.ndarray,
    activity_names: dict[int, str],
    output_dir: Path,
    explained_variance_ratio: np.ndarray,
    fitted_representation_label: str,
    random_state: int = 42,
) -> None:
    rng = np.random.RandomState(random_state)
    plot_indices = np.sort(rng.choice(len(labels), size=min(5000, len(labels)), replace=False))
    plot_labels = labels.to_numpy()[plot_indices]
    plot_clusters = clusters[plot_indices]
    plot_scores = scores[plot_indices]
    activity_ids = sorted(activity_names)
    colors = ["#356AA0", "#E67E22", "#2E8B57", "#8E5EA2", "#C94C4C", "#4E9AA8"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), sharex=True, sharey=True, constrained_layout=True)
    for color, activity_id in zip(colors, activity_ids):
        mask = plot_labels == activity_id
        axes[0].scatter(
            plot_scores[mask, 0],
            plot_scores[mask, 1],
            s=11,
            alpha=0.48,
            c=color,
            edgecolors="none",
            label=activity_names[activity_id],
        )
    axes[0].set_title("Withheld activity labels")
    axes[0].legend(frameon=False, markerscale=1.7, fontsize=8)

    cluster_ids = sorted(np.unique(plot_clusters))
    cluster_colors = ["#356AA0", "#E67E22", "#2E8B57", "#8E5EA2", "#C94C4C", "#4E9AA8"]
    for color, cluster_id in zip(cluster_colors, cluster_ids):
        mask = plot_clusters == cluster_id
        axes[1].scatter(
            plot_scores[mask, 0],
            plot_scores[mask, 1],
            s=11,
            alpha=0.48,
            c=color,
            edgecolors="none",
            label=f"Cluster {cluster_id + 1}",
        )
    fitted_space_label = fitted_representation_label.replace("Original ", "original ", 1)
    axes[1].set_title(f"K-means assignments fitted in the {fitted_space_label} space")
    axes[1].legend(frameon=False, markerscale=1.7, fontsize=8)
    for ax in axes:
        ax.set_xlabel(f"PC1 ({explained_variance_ratio[0]:.1%} variance)")
        ax.set_ylabel(f"PC2 ({explained_variance_ratio[1]:.1%} variance)")
    fig.suptitle("HAR PCA projection: activity overlap in the first two components", fontsize=14, fontweight="bold")
    fig.savefig(output_dir / "har_pca_2d_activities_and_clusters.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    for color, activity_id in zip(colors, activity_ids):
        mask = plot_labels == activity_id
        ax.scatter(
            plot_scores[mask, 0],
            plot_scores[mask, 1],
            plot_scores[mask, 2],
            s=8,
            alpha=0.38,
            c=color,
            edgecolors="none",
            label=activity_names[activity_id],
        )
    ax.set_xlabel(f"PC1 ({explained_variance_ratio[0]:.1%})")
    ax.set_ylabel(f"PC2 ({explained_variance_ratio[1]:.1%})")
    ax.set_zlabel(f"PC3 ({explained_variance_ratio[2]:.1%})")
    ax.set_title("PCA projection by withheld activity (sample of 5,000)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(output_dir / "har_pca_3d_activities.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_representation_comparison(
    comparison: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = ["silhouette", "davies_bouldin", "calinski_harabasz", "adjusted_rand", "normalized_mutual_info"]
    labels = ["Silhouette\n(higher)", "Davies-Bouldin\n(lower)", "Calinski-Harabasz\n(higher)", "ARI\n(higher)", "NMI\n(higher)"]
    representations = comparison["representation"].tolist()
    if len(representations) != 3 or len(set(representations)) != 3:
        raise ValueError("comparison must contain three uniquely named representations.")
    comparison_k_values = comparison["k"].unique()
    if len(comparison_k_values) != 1:
        raise ValueError("All representation rows must use the same comparison k.")
    comparison_k = int(comparison_k_values[0])
    colors = ["#356AA0", "#D07C24", "#2E8B57"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.8), constrained_layout=True)
    for ax, metric, label in zip(axes, metrics, labels):
        means = []
        stds = []
        for representation in representations:
            row = comparison.loc[comparison["representation"].eq(representation)].iloc[0]
            means.append(row[f"{metric}_mean"])
            stds.append(row[f"{metric}_std"])
        ax.bar(np.arange(len(representations)), means, yerr=stds, capsize=3, color=colors, alpha=0.82)
        tick_labels = [name.replace(" ", "\n", 1) for name in representations]
        ax.set_xticks(np.arange(len(representations)), tick_labels, rotation=0)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        f"K-means comparison at benchmark k = {comparison_k} (random subspace: mean ± SD)",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(output_dir / "har_representation_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_har_experiments(
    search_path: str | Path,
    output_root: str | Path,
    *,
    k_values: Iterable[int] = range(2, 11),
    selected_k: int = 6,
    explained_variance_threshold: float = 0.90,
    random_subspace_size: int = 56,
    random_states: Iterable[int] = range(20),
    silhouette_sample_size: int = 2000,
) -> dict[str, object]:
    """Run the complete HAR preprocessing, K-means, PCA, and subspace study."""

    output_root = Path(output_root)
    tables_dir = output_root / "tables"
    figures_dir = output_root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_har_dataset(search_path)
    X = loaded["X"]
    y = loaded["y"]
    subjects = loaded["subjects"]
    source_split = loaded["source_split"]
    activity_labels = loaded["activity_labels"]
    feature_metadata = loaded["feature_metadata"]
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert isinstance(subjects, pd.Series)
    assert isinstance(source_split, pd.Series)
    assert isinstance(activity_labels, pd.DataFrame)
    assert isinstance(feature_metadata, pd.DataFrame)

    # Materialize iterables once so generators remain available to every stage
    # and the saved settings exactly match the values used by the experiment.
    k_values = tuple(int(k) for k in k_values)
    random_states = tuple(int(seed) for seed in random_states)
    if not k_values:
        raise ValueError("k_values must contain at least one cluster count.")
    if not random_states:
        raise ValueError("random_states must contain at least one seed.")

    activity_names = dict(
        activity_labels[["activity_id", "activity_name"]].itertuples(index=False, name=None)
    )
    activity_names = {int(key): str(value) for key, value in activity_names.items()}
    feature_count = X.shape[1]
    if not 0 < explained_variance_threshold <= 1:
        raise ValueError("explained_variance_threshold must be in (0, 1].")
    if not 1 <= random_subspace_size <= feature_count:
        raise ValueError("random_subspace_size must be between 1 and the feature count.")
    if selected_k not in k_values:
        raise ValueError("selected_k must be included in k_values.")
    original_label = f"Original {feature_count}D"
    pca_label = f"PCA {100 * explained_variance_threshold:g}%"
    random_label = f"Random {random_subspace_size}D"
    reported_pca_thresholds = tuple(
        sorted({0.80, 0.90, 0.95, float(explained_variance_threshold)})
    )

    finite_mask = np.isfinite(X.to_numpy()).all(axis=1)
    quality = pd.DataFrame(
        [
            ("observations", len(X)),
            ("features", feature_count),
            ("train_observations", int(source_split.eq("train").sum())),
            ("test_observations", int(source_split.eq("test").sum())),
            ("activity_classes", int(y.nunique())),
            ("subjects", int(subjects.nunique())),
            ("missing_feature_cells", int(X.isna().sum().sum())),
            ("non_finite_feature_rows", int((~finite_mask).sum())),
            ("duplicate_feature_rows", int(X.duplicated().sum())),
            ("duplicate_full_records", int(pd.concat([X, y, subjects], axis=1).duplicated().sum())),
            ("unique_feature_names", int(X.columns.nunique())),
            ("minimum_feature_value", float(X.min().min())),
            ("maximum_feature_value", float(X.max().max())),
        ],
        columns=["check", "value"],
    )
    if quality.loc[quality["check"].eq("missing_feature_cells"), "value"].iloc[0] != 0:
        raise ValueError("HAR features contain missing values.")
    if quality.loc[quality["check"].eq("non_finite_feature_rows"), "value"].iloc[0] != 0:
        raise ValueError("HAR features contain non-finite values.")
    if feature_count <= 100:
        raise ValueError("The selected HAR dataset must contain more than 100 features.")

    activity_counts = (
        y.value_counts()
        .sort_index()
        .rename("observations")
        .rename_axis("activity_id")
        .reset_index()
    )
    activity_counts["activity_name"] = activity_counts["activity_id"].map(activity_names)
    activity_counts.to_csv(tables_dir / "har_activity_counts.csv", index=False)
    quality.to_csv(tables_dir / "har_data_quality.csv", index=False)

    settings = {
        "dataset": "UCI Human Activity Recognition Using Smartphones (ID 240)",
        "observations": int(X.shape[0]),
        "features": int(feature_count),
        "source_splits_combined": ["train", "test"],
        "clustering_features_exclude": ["activity_id", "subject_id", "source_split"],
        "preprocessing": f"StandardScaler fit to the full {feature_count}-feature matrix",
        "k_values": list(k_values),
        "comparison_benchmark_k": int(selected_k),
        "init_main": "k-means++",
        "n_init_main": 20,
        "max_iter": 300,
        "tol": 0.0001,
        "random_state_main": 42,
        "silhouette_sample_size": int(silhouette_sample_size),
        "silhouette_random_state": 42,
        "pca_explained_variance_threshold": float(explained_variance_threshold),
        "pca_reported_variance_thresholds": list(reported_pca_thresholds),
        "random_subspace_size": int(random_subspace_size),
        "random_subspace_seeds": list(random_states),
        "random_subspace_sampling": "NumPy RandomState(seed), sample without replacement",
    }
    (output_root / "har_experiment_settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    original_results = evaluate_kmeans_grid(
        X_scaled,
        k_values,
        reference_labels=y,
        init="k-means++",
        n_init=20,
        max_iter=300,
        tol=1e-4,
        random_state=42,
        silhouette_sample_size=silhouette_sample_size,
        silhouette_random_state=42,
    )
    original_results.to_csv(tables_dir / "har_kmeans_k_sweep_original.csv", index=False)

    initialization_runs = evaluate_initialization_stability(
        X_scaled,
        n_clusters=selected_k,
        random_states=random_states,
        reference_labels=y,
        init_strategies=("random", "k-means++"),
        n_init=1,
        max_iter=300,
        tol=1e-4,
        silhouette_sample_size=silhouette_sample_size,
        silhouette_random_state=42,
    )
    init_metrics = [
        "inertia",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "adjusted_rand",
        "normalized_mutual_info",
        "partition_stability_ari",
        "n_iter",
    ]
    init_summary = initialization_runs.groupby("init")[init_metrics].agg(["mean", "std", "min", "max"])
    init_summary.columns = [f"{metric}_{stat}" for metric, stat in init_summary.columns]
    init_summary = init_summary.reset_index()
    initialization_runs.to_csv(tables_dir / "har_initialization_runs.csv", index=False)
    init_summary.to_csv(tables_dir / "har_initialization_summary.csv", index=False)

    pca = PCA(n_components=None, svd_solver="full")
    pca_scores_all = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    pca_threshold_summary = _summarize_pca_thresholds(
        explained,
        feature_count,
        reported_pca_thresholds,
    )
    threshold_match = np.isclose(
        pca_threshold_summary["threshold"],
        explained_variance_threshold,
    )
    n_components = int(
        pca_threshold_summary.loc[threshold_match, "minimum_components"].iloc[0]
    )
    pca_variance_table = pd.DataFrame(
        {
            "principal_component": np.arange(1, len(explained) + 1),
            "explained_variance": pca.explained_variance_,
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": cumulative,
        }
    )
    pca_variance_table.to_csv(
        tables_dir / "har_pca_explained_variance.csv",
        index=False,
    )
    pca_threshold_summary.to_csv(
        tables_dir / "har_pca_threshold_summary.csv",
        index=False,
    )
    pca_scores = pca_scores_all[:, :n_components]
    pca_results = evaluate_kmeans_grid(
        pca_scores,
        k_values,
        reference_labels=y,
        init="k-means++",
        n_init=20,
        max_iter=300,
        tol=1e-4,
        random_state=42,
        silhouette_sample_size=silhouette_sample_size,
        silhouette_random_state=42,
    )
    pca_results.to_csv(tables_dir / "har_kmeans_k_sweep_pca.csv", index=False)

    original_kmeans = KMeans(
        n_clusters=selected_k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        tol=1e-4,
        random_state=42,
        algorithm="lloyd",
    )
    original_clusters = original_kmeans.fit_predict(X_scaled)
    pca_kmeans = KMeans(
        n_clusters=selected_k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        tol=1e-4,
        random_state=42,
        algorithm="lloyd",
    )
    pca_clusters = pca_kmeans.fit_predict(pca_scores)
    cluster_class_counts = pd.concat(
        [
            _save_cluster_class_counts(y, original_clusters, activity_names, original_label),
            _save_cluster_class_counts(y, pca_clusters, activity_names, pca_label),
        ],
        ignore_index=True,
    )
    cluster_class_counts.to_csv(
        tables_dir / f"har_k{selected_k}_cluster_activity_counts.csv",
        index=False,
    )

    subspace_rows: list[dict[str, object]] = []
    feature_ids = feature_metadata["feature_id"].astype(int).to_numpy()
    for seed in random_states:
        rng = np.random.RandomState(seed)
        chosen = np.sort(rng.choice(feature_count, size=random_subspace_size, replace=False))
        subspace_scaler = StandardScaler()
        X_subspace = subspace_scaler.fit_transform(X.iloc[:, chosen])
        result = evaluate_kmeans_grid(
            X_subspace,
            [selected_k],
            reference_labels=y,
            init="k-means++",
            n_init=20,
            max_iter=300,
            tol=1e-4,
            random_state=42,
            silhouette_sample_size=silhouette_sample_size,
            silhouette_random_state=42,
        ).iloc[0].to_dict()
        result["seed"] = int(seed)
        result["feature_count"] = int(random_subspace_size)
        result["feature_ids"] = json.dumps(feature_ids[chosen].tolist())
        subspace_rows.append(result)
    random_subspace_runs = pd.DataFrame(subspace_rows).sort_values("seed").reset_index(drop=True)
    random_subspace_runs.to_csv(tables_dir / "har_random_subspace_runs.csv", index=False)
    comparison_metrics = [
        "inertia",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "adjusted_rand",
        "normalized_mutual_info",
        "n_iter",
        "smallest_cluster",
        "largest_cluster",
    ]
    random_summary = random_subspace_runs[comparison_metrics].agg(["mean", "std"]).T
    random_summary.columns = ["mean", "std"]

    original_k_row = original_results.loc[original_results["k"].eq(selected_k)].iloc[0]
    pca_k_row = pca_results.loc[pca_results["k"].eq(selected_k)].iloc[0]
    comparison_rows: list[dict[str, object]] = []
    for name, features_used, row in (
        (original_label, feature_count, original_k_row),
        (pca_label, n_components, pca_k_row),
    ):
        summary_row: dict[str, object] = {
            "representation": name,
            "features_used": int(features_used),
            "k": int(selected_k),
        }
        for metric in comparison_metrics:
            summary_row[f"{metric}_mean"] = float(row[metric])
            summary_row[f"{metric}_std"] = 0.0
        comparison_rows.append(summary_row)
    subspace_summary_row = {
        "representation": random_label,
        "features_used": int(random_subspace_size),
        "k": int(selected_k),
    }
    for metric in comparison_metrics:
        subspace_summary_row[f"{metric}_mean"] = float(random_summary.loc[metric, "mean"])
        subspace_summary_row[f"{metric}_std"] = float(random_summary.loc[metric, "std"])
    comparison_rows.append(subspace_summary_row)
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(tables_dir / "har_representation_comparison.csv", index=False)

    pca_scores_output = pd.DataFrame(
        {
            "PC1": pca_scores_all[:, 0],
            "PC2": pca_scores_all[:, 1],
            "PC3": pca_scores_all[:, 2],
            "activity_id": y.to_numpy(),
            "activity_name": y.map(activity_names).to_numpy(),
            "subject_id": subjects.to_numpy(),
            "source_split": source_split.to_numpy(),
            "original_kmeans_cluster": original_clusters,
            "pca_kmeans_cluster": pca_clusters,
        }
    )
    pca_scores_output.to_csv(tables_dir / "har_pca_scores_and_labels.csv", index=False)

    _plot_k_sweeps(
        original_results,
        pca_results,
        figures_dir,
        selected_k,
        original_label,
        pca_label,
    )
    _plot_initialization(initialization_runs, figures_dir)
    _plot_pca_variance(explained, pca_threshold_summary, figures_dir)
    _plot_pca_scatter(
        pca_scores_all,
        y,
        original_clusters,
        activity_names,
        figures_dir,
        explained,
        original_label,
    )
    _plot_representation_comparison(comparison, figures_dir)

    return {
        "dataset_root": loaded["root"],
        "data_quality": quality,
        "activity_counts": activity_counts,
        "original_k_sweep": original_results,
        "initialization_runs": initialization_runs,
        "initialization_summary": init_summary,
        "pca_n_components": n_components,
        "pca_cumulative_variance": float(cumulative[n_components - 1]),
        "pca_variance_table": pca_variance_table,
        "pca_threshold_summary": pca_threshold_summary,
        "pca_k_sweep": pca_results,
        "cluster_activity_counts": cluster_class_counts,
        "random_subspace_runs": random_subspace_runs,
        "representation_comparison": comparison,
        "figures_dir": figures_dir,
        "tables_dir": tables_dir,
    }
