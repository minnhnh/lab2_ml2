# Labwork 2: K-means Clustering and Feature Subspaces

**Draft for team review**  
**Machine Learning and Data Mining II — Labwork 2**

| Student | Student ID |
|---|---:|
| Nguyễn Hoàng Minh | 2410601 |
| Nguyễn Hoàng Anh | 2410064 |

## Abstract

This report studies K-means clustering on the UCI Seeds dataset and the UCI Human Activity Recognition Using Smartphones (HAR) dataset. It compares cluster counts and centroid initialization, then evaluates HAR in its original 561-feature representation, a PCA representation retaining at least 90% of variance, and random 56-feature subspaces. Activity and variety labels are excluded from K-means inputs and used only for external evaluation. For Seeds, three clusters provide the best agreement with the three wheat varieties. For HAR, the internal metrics favor a coarse two-cluster partition. A separate six-cluster solution is retained only as a fixed activity-alignment benchmark for comparing the original, PCA, and random-subspace representations under identical K-means controls. PCA reduces HAR from 561 to 65 dimensions, improves internal metrics at this benchmark, and preserves external agreement. Random subspaces show lower average agreement and greater run-to-run variation.

## 1. Data and preprocessing

Seeds contains 210 kernels from three wheat varieties, each described by seven continuous measurements. The classes are balanced at 70 kernels each. HAR contains 10,299 windows from 30 volunteers and six activities, represented by 561 engineered time- and frequency-domain features. Its published train and test partitions contain 7,352 and 2,947 observations, respectively. We combine those partitions for unsupervised analysis and retain the source split for traceability; this is not a held-out predictive evaluation. The feature matrix excludes the activity label, subject identifier, and source-split field.

Both feature matrices are standardized with StandardScaler before K-means. The Seeds input has 210 rows and seven measurements, with no missing values or duplicate records; the three variety labels are stored separately. The HAR features supplied by UCI are bounded in [-1, 1]; they are standardized again so features with different empirical variances contribute comparably to Euclidean distance. The HAR audit found no missing or non-finite feature values, no duplicate feature rows, and no duplicate full records. All 561 feature names were read from the source metadata.

The main cluster-count sweep tests k=2 through k=10 with k-means++, 20 restarts, max_iter=300, tolerance 1e-4, and random_state=42. K-means++ chooses an initial center and then samples later centers with probability proportional to squared distance from the nearest chosen center. Random initialization samples starting centers without this distance weighting. Different starts can converge to different local minima, so the initialization diagnostic compares the two strategies with one start per fit across 20 seeds; the main setting uses 20 restarts and retains the run with lowest inertia. Internal metrics are inertia, Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score. ARI and NMI compare the fitted clusters with withheld labels after fitting. For HAR, Silhouette Score is estimated from the same reproducible sample of 2,000 observations (random_state=42) to reduce computation; the other metrics use all observations.

## 2. Seeds results

The Seeds internal metrics favor k=2: it has the highest Silhouette Score (0.4658), lowest Davies-Bouldin Index (0.7969), and highest Calinski-Harabasz Score (255.85). The largest inertia reduction occurs when moving from k=2 to k=3 (34.7%), followed by a smaller reduction from k=3 to k=4 (13.8%). At k=3, the clusters are nearly balanced (67, 71, and 72 observations), and external agreement is highest among the tested values (ARI=0.7733, NMI=0.7279). We therefore use k=3 as the interpretable choice for the three known wheat varieties, while reporting that k=2 is more compact by the internal metrics.

Across 20 one-start runs at k=3, k-means++ and random initialization converge to very similar solutions. K-means++ has slightly lower mean inertia (430.80 versus 430.85) and higher mean partition stability (0.9399 versus 0.9305). Random initialization has marginally higher mean ARI and NMI, but these labels are external to the objective. The main results use k-means++ with 20 restarts to reduce sensitivity to an unlucky starting point.

![Seeds internal metrics across k](../outputs/figures/seeds_k_selection_internal_metrics.png)

*Figure 1. Seeds internal metrics over k. The inertia elbow and external label agreement support retaining three clusters, despite the stronger compactness metrics at k=2.*

## 3. HAR cluster count and initialization

On the original standardized HAR features, k=2 has the strongest internal scores: Silhouette=0.3966, Davies-Bouldin=1.0707, and Calinski-Harabasz=7,880.8. It is therefore the intrinsic preference supported by the measured cluster geometry. These scores decline as k increases, indicating that broad partitions are more compact in this high-dimensional representation. At k=6, ARI is 0.4192 and NMI is 0.5592. NMI is the highest in the tested sweep at k=6; the highest ARI is 0.4368 at k=9. We retain k=6 only as a fixed activity-alignment benchmark because it permits a controlled comparison with the six recorded activity categories. This benchmark is not presented as the internal-metric optimum, and the small ARI increase at k=9 does not establish that nine semantic activities exist.

At the fixed benchmark k=6, the 20 one-start runs show that k-means++ has lower mean inertia (2,606,780 versus 2,620,860) and higher partition stability (0.6437 versus 0.6048) than random initialization. Random initialization has higher mean external ARI (0.3719 versus 0.3409) and NMI (0.5243 versus 0.4986), but those scores do not define the unsupervised objective. Mean convergence iterations are similar (about 33). K-means++ with 20 restarts is used for the controlled representation comparison.

![HAR internal metrics over k in original and PCA spaces](../outputs/figures/har_k_selection_internal_metrics.png)

*Figure 2. Internal metrics over k in the original and PCA feature spaces. Both representations favor fewer, more compact clusters.*

## 4. PCA and feature-subspace comparison

PCA is fitted to the standardized 561-feature HAR matrix. The 80%, 90%, and 95% targets require 27, 65, and 104 components, retaining 80.10%, 90.05%, and 95.05% of variance, respectively. The 90% solution remains the main reduced representation. PC1 explains 50.74%, PC2 6.24%, and PC3 2.69%; thus, the 2D and 3D views are useful projections but discard substantial information. The scatter plots show broad separation between some movement and posture windows, with considerable overlap among activities. A sparse tail of high PC1 and PC2 scores appears among movement windows. These are projection extremes rather than invalid records: the feature matrix is finite, bounded, and has no duplicate or missing rows. The visible overlap is consistent with the moderate external scores and cautions against treating the 2D plot as the full clustering space.

At the comparison benchmark k=6 using k-means++ with 20 restarts, PCA improves the internal metrics compared with the original space: Silhouette rises from 0.1062 to 0.1386, Davies-Bouldin falls from 2.3838 to 2.0519, and Calinski-Harabasz rises from 2,556.5 to 3,287.4. External agreement is effectively unchanged (ARI 0.4192 to 0.4195; NMI 0.5592 to 0.5600). PCA therefore provides a more compact representation without reducing agreement with the activity labels in this controlled comparison. This result does not replace the separate finding that k=2 is preferred by the HAR internal metrics.

For random-subspace analysis, each run samples 56 of the 561 original features without replacement, using seeds 0 through 19. Each subset is standardized on its selected columns and clustered at the same benchmark k=6 with k-means++ and 20 restarts. The mean Silhouette Score is 0.1330 (SD 0.0217), Davies-Bouldin is 2.2260 (SD 0.1834), and Calinski-Harabasz is 2,748.5 (SD 414.2). External agreement averages ARI=0.3805 (SD 0.0779) and NMI=0.5275 (SD 0.0599). These results vary with the selected features and are weaker on average than PCA or the original representation.

| Representation | Dimensions | Silhouette | DBI | CH | ARI | NMI |
|---|---:|---:|---:|---:|---:|---:|
| Original | 561 | 0.1062 | 2.3838 | 2,556.5 | 0.4192 | 0.5592 |
| PCA, 90% variance | 65 | 0.1386 | 2.0519 | 3,287.4 | 0.4195 | 0.5600 |
| Random subspace, mean ± SD | 56 | 0.1330 ± 0.0217 | 2.2260 ± 0.1834 | 2,748.5 ± 414.2 | 0.3805 ± 0.0779 | 0.5275 ± 0.0599 |

Inertia is omitted from this cross-representation table because its scale depends on the number and geometry of the dimensions; values should not be compared directly across 561D, 65D, and 56D spaces.

![PCA explained variance and HAR two-dimensional projection](../outputs/figures/har_pca_explained_variance.png)

*Figure 3. PCA scree and cumulative variance plots. The 80%, 90%, and 95% targets require 27, 65, and 104 components.*

![HAR activity labels and original-space K-means clusters projected onto PC1 and PC2](../outputs/figures/har_pca_2d_activities_and_clusters.png)

*Figure 4. A 5,000-observation sample projected onto PC1 and PC2. The right panel colors assignments from K-means fitted in all 561 dimensions; the left panel shows withheld activity labels.*

![HAR K-means comparison across three representations](../outputs/figures/har_representation_comparison.png)

*Figure 5. Comparison at the benchmark k=6 across original, PCA, and random-subspace representations. Error bars show standard deviations across the 20 random subspaces.*

## 5. Discussion and conclusion

The experiments show that the preferred cluster count depends on the question being asked. Seeds has a clear three-variety interpretation supported by a large inertia reduction and the best ARI/NMI at k=3, although geometric metrics favor k=2. HAR is more difficult. Its internal metrics favor two broad groups, so k=2 is the intrinsic geometric preference in the tested range. The six-cluster solution serves a different purpose as an activity-alignment benchmark for comparing representations, and it also gives the highest NMI in the tested range. It should not be interpreted as the unsupervised internal-metric optimum. The six activity labels are not perfectly separated by K-means, especially where activities share similar sensor patterns.

For HAR, PCA is the strongest compact representation at the fixed benchmark k=6. Reducing from 561 to 65 features improves the internal metrics at that benchmark while preserving external agreement. Random feature subsets can produce reasonable partitions, but they are sensitive to which features are sampled and have lower average ARI/NMI. The original space preserves all measurements but is less compact and gives weaker internal metrics than PCA under the same benchmark settings. These conclusions are limited to standardized Euclidean K-means, the selected settings, and the tested value ranges. K-means favors compact groups and cannot represent every irregular or overlapping activity structure.

## Reproducibility and sources

The complete settings are saved in outputs/har_experiment_settings.json. The HAR loader reads the UCI-provided feature list, activity labels, and train/test files. Raw downloads are not committed; the notebooks regenerate the tables and figures from local raw data. The source notebooks and scripts are available in the [Labwork 2 GitHub repository](https://github.com/minnhnh/lab2_ml2). The report cites both dataset sources below.

1. Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., & Łukasik, S. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5H30K](https://doi.org/10.24432/C5H30K).
2. Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K).
