"""Example script to cluster customers using the Mall Customer Dataset.

It looks for `Mall_Customers.csv` in the same folder. If not found,
it creates a small synthetic sample and proceeds.

Usage:
    python cluster_customers.py --k 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kmeans import KMeans


def find_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: case-insensitive search
    lower_map = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def make_sample(path: Path):
    np.random.seed(0)
    n = 200
    df = pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Gender": np.random.choice(["Male", "Female"], size=n),
        "Age": np.random.randint(18, 70, size=n),
        "Annual Income (k$)": np.concatenate([np.random.normal(30, 8, size=n // 2), np.random.normal(70, 10, size=n // 2)]).astype(int),
        "Spending Score (1-100)": np.random.randint(1, 100, size=n),
    })
    sample_path = path.with_name("Mall_Customers_sample.csv")
    df.to_csv(sample_path, index=False)
    return sample_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", help="Path to Mall_Customers.csv", default="Mall_Customers.csv")
    parser.add_argument("--k", "-k", type=int, default=5, help="Number of clusters")
    args = parser.parse_args(argv)

    path = Path(args.file)
    if not path.exists():
        print(f"{path} not found — creating a small synthetic sample.")
        path = make_sample(path)

    df = pd.read_csv(path)

    income_col = find_col(df, ["Annual Income (k$)", "Annual Income (k)", "Annual Income", "Income"])
    score_col = find_col(df, ["Spending Score (1-100)", "Spending Score", "Score"])

    if income_col is None or score_col is None:
        print("Could not find suitable columns for income and spending score in the dataset.")
        print("Columns found:", list(df.columns))
        sys.exit(1)

    X = df[[income_col, score_col]].dropna().values.astype(float)

    km = KMeans(n_clusters=args.k, random_state=42)
    km.fit(X)
    labels = km.labels_

    # plot
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=40, alpha=0.8)
    plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c="black", s=120, marker="x")
    plt.xlabel(income_col)
    plt.ylabel(score_col)
    plt.title(f"K-Means clustering (k={args.k}) — inertia={km.inertia_:.2f}")
    plt.grid(True)
    out = Path("clusters.png")
    plt.savefig(out, dpi=150)
    print(f"Clustering done. Plot saved to {out}")

    # optional: compare with scikit-learn if available
    try:
        from sklearn.cluster import KMeans as SKKMeans

        skm = SKKMeans(n_clusters=args.k, random_state=42).fit(X)
        print(f"sklearn inertia: {skm.inertia_:.2f}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
