# Labwork 2 Requirements

This document separates the official assignment requirements from implementation choices made by the team. The source is [TD-Clustering.pdf](TD-Clustering.pdf).

## Part 1 - Clustering with K-means

Two publicly available datasets must be selected. Every item below applies to each dataset.

### 1. Experimental protocol

- Apply K-means clustering.
- Describe the dataset characteristics.
- Describe all preprocessing steps.
- Report the parameter settings.
- Explain the experimental setup so that the work can be reproduced.

### 2. Centroid initialization

- State the centroid initialization strategy.
- Explain how initialization works.
- Discuss how different initial centroids may affect convergence, stability, and the final clustering result.

### 3. Selection of the number of clusters

- Run experiments with multiple values of `k`.
- Analyze and compare the results.
- Select an appropriate value of `k` and justify that selection with experimental evidence.

### 4. Clustering evaluation

- Use one or more clustering metrics presented in the lecture slides.
- Report the measured values.
- Interpret the values rather than listing them without explanation.
- Discuss the quality and limitations of the resulting clusters.

## Part 2 - Subspace clustering and dimensionality reduction

### 1. High-dimensional dataset

- Select a publicly available dataset containing more than 100 features.
- Briefly describe the data.
- Explain the required preprocessing.

The condition refers to the number of features, not the number of observations.

### 2. PCA or SVD

- Apply either Principal Component Analysis or Singular Value Decomposition.
- Reduce the dimensionality of the selected dataset.
- Visualize the distribution in two-dimensional, three-dimensional, or both spaces.
- Discuss the visible structure, overlap, and unusual observations.

The two-dimensional or three-dimensional requirement concerns visualization. The clustering representation may retain more components when this is supported by an explained-variance rule.

### 3. Clustering before and after reduction

- Select one clustering algorithm such as DBSCAN, K-means, SOM, or GNG.
- Apply that algorithm to the original high-dimensional data.
- Apply the same algorithm to the PCA- or SVD-reduced representation.
- Evaluate and compare both results with appropriate metrics.

### 4. Random feature subspace

- Select a random subset of the original features.
- State the feature-selection procedure and random seed.
- Apply the same clustering algorithm to the random subspace.
- Compare the result with both the original and reduced spaces.

### 5. Discussion and conclusion

- Discuss the advantages and limitations of clustering in the original feature space.
- Discuss the advantages and limitations of the PCA- or SVD-reduced space.
- Discuss the advantages and limitations of the random feature subspace.
- Base the final conclusion on the measured experimental results.

## Controlled team implementation

The team will use Seeds and Human Activity Recognition Using Smartphones. The latter is reused in Part 2 because its 561 features satisfy the high-dimensional requirement.

K-means is used throughout the project to keep the comparison focused on the representation rather than on changes of clustering algorithm. The comparison will keep `k` and relevant K-means settings fixed across the original, PCA, and random-subspace representations. Any additional tuned experiment must be identified separately.

Labels are never included in the clustering feature matrix. When reported, external metrics use labels only after the unsupervised clustering has finished.

Random feature subspaces should be evaluated over multiple seeds. Their mean and standard deviation will be reported so that the conclusion does not depend on one unusually good or bad random draw.

## Items not specified by the assignment PDF

The PDF does not prescribe a dataset name, a range of `k`, a PCA variance threshold, a random-subspace size, a programming language, or a particular clustering metric. These are experimental decisions and must be justified in the report.

