#!/usr/bin/env python3
"""
Generate a Python clustering script using clusteval.
This file is executed by the skill when invoked.
It prints the generated code to stdout.
"""
import argparse
import json
import textwrap

# Define supported options
PREPROCESS_OPTIONS = {
    "scale": "StandardScaler",
    "impute_mean": "SimpleImputer(strategy='mean')",
    "onehot": "OneHotEncoder(handle_unknown='ignore')",
}
METRIC_MAP = {
    "silhouette_score": "clusteval.silhouette_score",
    "davies_bouldin_index": "clusteval.davies_bouldin_index",
    "calinski_harabasz_score": "clusteval.calinski_harabasz_score",
}
PLOT_MAP = {
    "silhouette": "clusteval.plot_silhouette",
    "elbow": "clusteval.plot_elbow",
    "scatter": "clusteval.plot_scatter_2d",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate clustering code with clusteval")
    parser.add_argument("--data", required=True, help="Path to the dataset (CSV or Parquet)")
    parser.add_argument(
        "--preprocess",
        default="",
        help="Comma separated preprocessing steps: scale, impute_mean, onehot",
    )
    parser.add_argument(
        "--metrics",
        default="silhouette_score,davies_bouldin_index,calinski_harabasz_score",
        help="Comma separated metrics to compute. Defaults to all three.",
    )
    parser.add_argument(
        "--plots",
        default="",
        help="Comma separated plots: silhouette, elbow, scatter",
    )
    return parser.parse_args()


def build_code(args):
    # Imports
    imports = [
        "import pandas as pd",
        "from sklearn.preprocessing import StandardScaler, OneHotEncoder, SimpleImputer",
        "from sklearn.cluster import KMeans",
        "import clusteval",
        "import matplotlib.pyplot as plt",
    ]

    # Load data
    load_line = f"df = pd.read_{'parquet' if args.data.endswith('.parquet') else 'csv'}('{args.data}')"
    imports.append(load_line)

    # Preprocessing pipeline
    preprocess_steps = []
    for step in [s.strip() for s in args.preprocess.split(',') if s.strip()]:
        if step not in PREPROCESS_OPTIONS:
            continue  # ignore unknown steps
        if step == "scale":
            preprocess_steps.append("scaler = StandardScaler(); df[num_cols] = scaler.fit_transform(df[num_cols])")
        elif step == "impute_mean":
            preprocess_steps.append("imp = SimpleImputer(strategy='mean'); df[num_cols] = imp.fit_transform(df[num_cols])")
        elif step == "onehot":
            preprocess_steps.append(
                "enc = OneHotEncoder(handle_unknown='ignore', sparse=False); enc_df = pd.DataFrame(enc.fit_transform(df[cat_cols]), columns=enc.get_feature_names_out())"
            )
            preprocess_steps.append("df = df.drop(columns=cat_cols).join(enc_df)")

    # Determine numeric and categorical cols for simplicity
    num_cols_line = "num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()"
    cat_cols_line = "cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()"
    imports.append(num_cols_line)
    imports.append(cat_cols_line)

    # Add preprocessing steps to code
    body = []
    if preprocess_steps:
        body.extend(preprocess_steps)

    # Clusterer
    body.append("kmeans = KMeans(n_clusters=4, random_state=42)")
    body.append("cluster_labels = kmeans.fit_predict(df[num_cols])")
    body.append("df['cluster'] = cluster_labels")

    # Metrics
    metrics_lines = []
    for m in [s.strip() for s in args.metrics.split(',') if s.strip()]:
        if m not in METRIC_MAP:
            continue
        func = METRIC_MAP[m]
        line = f"print('{m}:', {func}(df, 'cluster'))"
        metrics_lines.append(line)
    body.extend(metrics_lines)

    # Plots
    plot_lines = []
    for p in [s.strip() for s in args.plots.split(',') if s.strip()]:
        if p not in PLOT_MAP:
            continue
        func = PLOT_MAP[p]
        line = f"{func}(df, 'cluster')"
        plot_lines.append(line)
    body.extend(plot_lines)
    if plot_lines:
        body.append("plt.show()")

    # Combine all parts into a single code string
    full_code = "\n".join(imports + ["", "# Preprocessing and clustering"] + body)
    return full_code


def main():
    args = parse_args()
    code = build_code(args)
    print(code)

if __name__ == "__main__":
    main()
