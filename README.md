# Comparative Analysis of Clustering Methods

A comparative machine learning study of **K-means**, **DBSCAN**, and **agglomerative hierarchical clustering (AGNES)** on a two-dimensional, labeled dataset. Developed for the graduate Machine Learning course at Universidade Estadual do Oeste do Paraná (UNIOESTE), 2026.

**Authors:** Arthur Augusto Eich and Heloisa Aparecida Alves.

[Notebook](AM_Trab2.ipynb) · [Technical report (Portuguese)](docs/report.pdf)

## Overview

The objective is to evaluate how centroid-based, density-based, and hierarchical clustering methods behave on the same dataset. The study uses eight evaluation metrics and selects hyperparameters without using the reference class labels.

- **Dataset:** 2,000 observations, two continuous numerical features (`x`, `y`), and three nearly balanced reference classes (667, 667, 666).
- **Preprocessing:** missing-value and duplicate checks, exploratory analysis, and preservation of the original coordinate scales. No train/test split or normalization was applied.
- **Calibration:** 354 hyperparameter combinations; equal-weight mean of the ranks for cohesion, separation, and silhouette. Cohesion and separation use mean squared Euclidean distances over within-cluster and between-cluster pairs, respectively.
- **Evaluation:** eight internal and external metrics. Reference labels are used for descriptive and external evaluation, not model fitting or hyperparameter selection.

## Selected configurations

| Algorithm | Search space | Tested | Selected |
| --- | --- | ---: | --- |
| K-means | k = 2–10; max_iter = 1, 2, 3, 5, 8, 10, 15, 25, 50, 100, 200, 300 | 108 | k = 3; max_iter = 3 |
| DBSCAN | eps = 0.1–3.0 (step 0.1); min_samples = 3, 5, 10, 15, 20, 25, 30 | 210 | eps = 0.9; min_samples = 10 |
| AGNES | k = 2–10; single, complete, average, ward linkage | 36 | k = 2; average linkage |

DBSCAN calibration excludes points labeled as noise from the internal metric calculation. Only configurations with at least two clusters and at least 90% coverage are eligible (26 configurations in this run). K-means uses `random_state=42`; the iteration limit of 3 is the selected calibration result, not a claim of convergence.

## Results

### Full dataset (2,000 observations)

| Metric | K-means | DBSCAN | AGNES |
| --- | ---: | ---: | ---: |
| Cohesion ↓ | **17.7855** | 46.0120 | 47.6260 |
| Separation ↑ | 190.5133 | 216.5695 | **238.0068** |
| Silhouette ↑ | **0.5762** | 0.4381 | 0.5754 |
| Homogeneity ↑ | **0.9019** | 0.5194 | 0.5351 |
| Completeness ↑ | 0.9020 | 0.6815 | **0.9181** |
| V-measure ↑ | **0.9020** | 0.5895 | 0.6762 |
| Rand index ↑ | **0.9719** | 0.7553 | 0.7677 |
| Adjusted Rand index ↑ | **0.9368** | 0.5074 | 0.5508 |

The DBSCAN noise label (`-1`) is treated as an additional label for the full-dataset evaluation, not as a density cluster. K-means leads in six of the eight metrics. Its three groups align closely with the reference classes; DBSCAN and AGNES primarily merge classes 1 and 2.

![Original classes and clusters produced by the three algorithms](docs/figures/clustering-comparison.png)

*Cluster colors are independent across algorithms. Purple points in the DBSCAN panel represent observations labeled as noise.*

### Common subset excluding DBSCAN noise (1,866 observations)

| Metric | K-means | DBSCAN | AGNES |
| --- | ---: | ---: | ---: |
| Cohesion ↓ | **14.6485** | 44.6928 | 44.3222 |
| Separation ↑ | 186.0769 | **235.3482** | 235.0337 |
| Silhouette ↑ | **0.6050** | 0.5946 | 0.5950 |
| Homogeneity ↑ | **0.9162** | 0.5563 | 0.5505 |
| Completeness ↑ | 0.9162 | **0.9640** | 0.9512 |
| V-measure ↑ | **0.9162** | 0.7055 | 0.6973 |
| Rand index ↑ | **0.9761** | 0.7702 | 0.7699 |
| Adjusted Rand index ↑ | **0.9463** | 0.5575 | 0.5564 |

All three fitted models are evaluated on the same subset, excluding the 134 observations labeled as noise by DBSCAN (6.7%). Models are not refitted. K-means remains the strongest overall method for this dataset under the experimental protocol. The exclusion does not establish that these observations are true outliers or that the fitted model has improved.

### Hyperparameter analysis

![AGNES calibration: cohesion, separation and silhouette](docs/figures/agnes-calibration.png)

For AGNES, average and Ward linkage with two clusters achieved identical metric values; average linkage was selected according to evaluation order. The three-cluster average-linkage configuration achieved better cohesion but a lower overall rank. The K-means iteration cap of three also achieved a slightly better rank than configurations with higher caps.

## Reproduce the experiments

The notebook includes saved results that you can view without the dataset. To rerun it, place your own copy of `Base8.csv` in the repository root alongside `AM_Trab2.ipynb`. The file must contain the columns `x`, `y`, and `label`.

Use Python 3.11 or later, preferably in a virtual environment. Run the following commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
python -m pip install -r requirements.txt
python -m notebook AM_Trab2.ipynb
```

Run the notebook from the first cell to the last. It includes exploratory analysis, metric implementations, calibration, contingency matrices, comparisons, visualizations, and CSV exports. Alternatively, upload the notebook and `Base8.csv` to Google Colab and run the cells in order. Full calibration can take time. Package versions are pinned to the reference environment used to prepare this repository, not extracted from the original Colab metadata. K-means uses scikit-learn's default `n_init`, so version differences can change results despite the fixed seed.

## Repository structure

```text
.
├── AM_Trab2.ipynb           # Original final notebook, including saved outputs
├── requirements.txt        # Reference Python dependencies
├── .gitignore
└── docs/
    ├── report.pdf           # Original technical report in Portuguese
    └── figures/
        ├── clustering-comparison.png
        └── agnes-calibration.png
```

## Scope and limitations

This is a comparative study on a single dataset, not a general benchmark of clustering algorithms. The ranking uses equal metric weights and one K-means random seed; the impact of alternate seeds, scaling, and metric weights was not studied. The DBSCAN coverage threshold is a methodological choice for this experiment.

## References and data provenance

The technical report contains the complete bibliography, including MacQueen (1967), Ester et al. (1996), Kaufman and Rousseeuw (1990), Rousseeuw (1987), Rand (1971), Hubert and Arabie (1985), and Rosenberg and Hirschberg (2007).

UNIOESTE supplied `Base8.csv` for the course. The dataset is excluded from this repository. No new license is asserted for the original materials.
