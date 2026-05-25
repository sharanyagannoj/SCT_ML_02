"""Simple K-Means clustering implementation with kmeans++ initialization.

Usage:
    from kmeans import KMeans
    km = KMeans(n_clusters=3)
    labels = km.fit_predict(X)
"""
from __future__ import annotations

import math
import numpy as np
from typing import Optional


class KMeans:
    def __init__(self, n_clusters: int = 3, max_iter: int = 300, tol: float = 1e-4, init: str = "kmeans++", random_state: Optional[int] = None):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.init = init
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def _check_random_state(self):
        if self.random_state is None:
            return np.random.mtrand._rand
        return np.random.RandomState(self.random_state)

    def _init_centroids(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        rng = self._check_random_state()

        if self.init == "random":
            indices = rng.choice(n_samples, self.n_clusters, replace=False)
            return X[indices].astype(float)

        # kmeans++
        centers = np.empty((self.n_clusters, n_features), dtype=float)
        # choose first centroid uniformly
        first_idx = rng.randint(0, n_samples)
        centers[0] = X[first_idx]

        # distances to nearest center
        closest_dist_sq = np.sum((X - centers[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            probs = closest_dist_sq / closest_dist_sq.sum()
            # choose next centroid with probability proportional to squared distance
            next_idx = rng.choice(n_samples, p=probs)
            centers[c] = X[next_idx]
            new_dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

        return centers

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape

        if self.n_clusters <= 0 or self.n_clusters > n_samples:
            raise ValueError("n_clusters must be > 0 and <= number of samples")

        centers = self._init_centroids(X)

        for i in range(self.max_iter):
            # assign labels
            dists = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            new_centers = np.zeros_like(centers)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) == 0:
                    # reinitialize an empty cluster to a random sample
                    new_centers[k] = X[np.random.randint(0, n_samples)]
                else:
                    new_centers[k] = members.mean(axis=0)

            shift = np.linalg.norm(new_centers - centers, axis=1).max()
            centers = new_centers
            if shift <= self.tol:
                break

        # final assignment and inertia
        dists = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = float((dists[np.arange(n_samples), labels] ** 2).sum())

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.cluster_centers_ is None:
            raise ValueError("Model has not been fitted yet")
        dists = np.linalg.norm(X[:, np.newaxis, :] - self.cluster_centers_[np.newaxis, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_


if __name__ == "__main__":
    # small smoke test
    X = np.vstack([np.random.randn(50, 2) + np.array([5, 5]), np.random.randn(50, 2) + np.array([-5, -5])])
    km = KMeans(n_clusters=2, random_state=42)
    km.fit(X)
    print("Centers:", km.cluster_centers_)