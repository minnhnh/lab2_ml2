# Shared K-means protocol

This protocol keeps the Seeds and Human Activity Recognition experiments comparable. Both notebooks should import the functions from `src/clustering_utils.py` rather than redefining the metrics.

## Cluster-count experiment

```python
from src.clustering_utils import evaluate_kmeans_grid

results = evaluate_kmeans_grid(
    X_scaled,
    range(2, 11),
    reference_labels=y,
    init="k-means++",
    n_init=20,
    max_iter=300,
    tol=1e-4,
    random_state=42,
)
```

For Seeds, Silhouette Score is calculated on all observations. The HAR dataset has
10,299 rows and 561 features, so the notebook uses a reproducible sample of 2,000
rows (`silhouette_sample_size=2000`, `silhouette_random_state=42`) to keep the
repeated comparisons tractable. The same sampled rows are used across HAR
representations and runs. Other reported metrics use all observations.

`X_scaled` must contain only clustering features. The optional `reference_labels` argument is used after fitting to calculate ARI and NMI. It never enters the K-means feature matrix.

The returned table contains the following fields.

| Field | Interpretation |
|---|---|
| `inertia` | Within-cluster sum of squared distances. Lower values alone do not determine the best `k`. |
| `silhouette` | Separation and cohesion score. Higher is better. |
| `davies_bouldin` | Average similarity to the most similar competing cluster. Lower is better. |
| `calinski_harabasz` | Between-cluster separation relative to within-cluster dispersion. Higher is better. |
| `adjusted_rand` | Agreement with withheld reference labels, adjusted for chance. Higher is better. |
| `normalized_mutual_info` | Shared information between clusters and withheld labels. Higher is better. |
| `n_iter` | Number of Lloyd iterations used before convergence. |
| `smallest_cluster` | Size of the smallest resulting cluster. |
| `largest_cluster` | Size of the largest resulting cluster. |

ARI and NMI are omitted automatically when reference labels are unavailable.

## Initialization experiment

```python
from src.clustering_utils import evaluate_initialization_stability

initialization_runs = evaluate_initialization_stability(
    X_scaled,
    n_clusters=selected_k,
    random_states=range(20),
    reference_labels=y,
    init_strategies=("random", "k-means++"),
    n_init=1,
    max_iter=300,
    tol=1e-4,
)
```

This diagnostic intentionally uses one initialization per fit so that different starting centroids remain visible. The main cluster-count experiment uses `n_init=20` to reduce the risk of retaining an unlucky local solution.

`partition_stability_ari` measures how closely each run agrees with the other runs produced by the same initialization strategy. It is permutation invariant, so arbitrary cluster numbers do not affect the value.

## Comparison rules

- Fit every representation with the same clustering algorithm.
- Keep `k`, initialization, `n_init`, `max_iter`, `tol`, and metric definitions fixed when comparing original, PCA, and random-subspace representations.
- Keep labels and subject identifiers outside the clustering matrix.
- Fit preprocessing only on the features used by the experiment.
- Report internal and external metrics separately because they answer different questions.
- Record any deliberate deviation from this protocol in the corresponding notebook and report.
