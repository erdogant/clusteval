---
name: clusteval
description: |
  Generate Python code for clustering a dataset using the `clusteval` library.
  The skill accepts a data file path, optional preprocessing steps, a list of evaluation metrics,
  and optional plots to produce. It outputs a ready‑to‑run code snippet that loads the data,
  applies preprocessing, runs a KMeans clusterer, evaluates with clusteval, and creates requested plots.
compatibility:
  - python>=3.9
  - pip install clusteval sklearn pandas matplotlib seaborn
---

## How it works
When invoked, pass the following optional arguments:
- `--data <path>` – Path to the dataset (CSV or Parquet). Required.
- `--preprocess <steps>` – Comma‑separated list of preprocessing steps: `scale`, `impute_mean`, `onehot`. Optional.
- `--metrics <list>` – Comma‑separated metrics from `silhouette_score`, `davies_bouldin_index`, `calinski_harabasz_score`. Defaults to all three.
- `--plots <list>` – Comma‑separated plots: `silhouette`, `elbow`, `scatter`. Optional.

The skill prints a Python script that you can copy, run, or modify further.
