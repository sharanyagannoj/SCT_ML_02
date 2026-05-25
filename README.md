
# Mall Customer Clustering (K-Means)

This project provides a small, self-contained K-Means implementation and an example script to cluster customers from the Mall Customer Dataset.

**Files:**
- `kmeans.py` — simple K-Means implementation (kmeans++ init).
- `cluster_customers.py` — example script that loads `Mall_Customers.csv`, runs clustering, and saves `clusters.png`.
- `requirements.txt` — Python dependencies.

Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Place your `Mall_Customers.csv` file in this folder (optional). If not present, the example script will create a synthetic sample.

3. Run clustering (example with k=5):

```bash
python cluster_customers.py --k 5
```

Output: `clusters.png` will be created in the project folder.

Notes

- The example script will attempt to detect common column names `Annual Income (k$)` and `Spending Score (1-100)`.
- You can edit `cluster_customers.py` to select different features or tune parameters.
