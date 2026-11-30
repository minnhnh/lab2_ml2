# Labwork 2 - Clustering

This repository contains the work of Nguyễn Hoàng Minh and Nguyễn Hoàng Anh for Machine Learning and Data Mining II Labwork 2.

## Team

| Student | Student ID |
|---|---:|
| Nguyễn Hoàng Minh | 2410601 |
| Nguyễn Hoàng Anh | 2410064 |

Only one member will submit the final joint report to Google Classroom.

## Project direction

The project uses two public datasets.

- [Seeds](https://archive.ics.uci.edu/dataset/236/seeds) contains 210 wheat kernels described by seven numerical measurements. It provides a compact case for studying K-means, centroid initialization, and the selection of the number of clusters.
- [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) contains 10,299 observations and 561 features derived from smartphone inertial sensors. It is used in both parts of the labwork, including the high-dimensional comparison.

Class labels are excluded from all clustering inputs. They may be used only after clustering for external evaluation and interpretation.

## Required experiments

### Part 1 - K-means clustering

K-means will be applied to both datasets. The experiments will cover data preprocessing, multiple values of `k`, centroid initialization, reproducibility settings, and clustering evaluation.

The planned comparison includes inertia, Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score. Adjusted Rand Index and Normalized Mutual Information may also be reported because both datasets provide reference labels.

### Part 2 - Dimensionality reduction and feature subspaces

The Human Activity Recognition dataset satisfies the requirement of having more than 100 features. K-means will be compared in three representations.

1. The original 561-feature space.
2. A PCA-reduced space selected by a stated explained-variance rule.
3. Random feature subspaces sampled from the original features.

The same clustering algorithm, evaluation definitions, and controlled parameter settings will be used across the three representations. PC1-PC2 and, if useful, PC1-PC2-PC3 projections will be used for visualization. The clustering experiment is not restricted to only two or three principal components.

## Repository documentation

- [Original assignment](docs/TD-Clustering.pdf)
- [Detailed requirements](docs/LABWORK_REQUIREMENTS.md)
- [Task assignment and seven-day plan](docs/TASK_ASSIGNMENT.md)
- [Shared K-means protocol](docs/SHARED_CLUSTERING_PROTOCOL.md)
- [Human Activity Recognition and PCA notebook](notebooks/02_har_kmeans_pca.ipynb)
- [Joint report draft](report/Labwork2_Report_Draft.md)
- [Joint report draft PDF](report/Labwork2_Report_Draft.pdf)

## Reproducing the experiments

Install the Python dependencies with `pip install -r requirements.txt`, then start
Jupyter from the repository root. The HAR notebook locates the extracted archive
under `data/raw/human+activity+recognition+using+smartphones/`; the Seeds notebook
expects the original `seeds_dataset.txt` at `data/raw/seeds/seeds_dataset.txt`.
Raw data are excluded from Git. Experiment settings and generated tables and
figures are saved under `outputs/`.
The HAR outputs include `har_pca_explained_variance.csv` for all principal
components and `har_pca_threshold_summary.csv` for the 80%, 90%, and 95%
variance targets.

## Submission conditions

- The report must contain at least two pages.
- The report must describe the work and include figures, tables, discussion, and analysis.
- The final submission must be a PDF uploaded to Google Classroom.
- Source code is optional inside the report, but the notebooks and reproducible outputs will remain in this repository.
- The report must include the full names and student IDs of both members.
- The pair submits one joint report only.

## Current status

- [x] Assignment reviewed
- [x] Project direction selected
- [x] Responsibilities assigned
- [x] HAR dataset acquired and validated; Seeds processed inputs and results are present
- [x] K-means experiments completed for Seeds and HAR
- [x] PCA and random-subspace experiments completed for HAR
- [x] Review draft exported to PDF
- [ ] Results reviewed by both members
- [x] Joint report draft prepared
- [ ] Final report approved by both members, exported and checked
