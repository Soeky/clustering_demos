"""The WCSS objective, drawn: every point pulls toward its centroid.

J = sum over points of squared distance to its assigned centroid.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from datasets import three_blobs
from style import apply_style, clean_axes, color_for, save


def main():
    apply_style()
    X, _ = three_blobs(n=140, std=1.1)
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    labels, centers = km.labels_, km.cluster_centers_

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    for k in range(3):
        m = labels == k
        # the "spokes": each point to its centroid (these squared lengths sum to J)
        for x, y in X[m]:
            ax.plot([x, centers[k, 0]], [y, centers[k, 1]],
                    color=color_for(k), alpha=0.30, linewidth=0.8, zorder=1)
        ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=26,
                   edgecolors="white", linewidths=0.3, zorder=2)
    ax.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=210,
               edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title(r"WCSS  $J=\sum_n \|x_n-\mu_{c(n)}\|^2$" + f"   (here J = {km.inertia_:.0f})")
    clean_axes(ax)
    save(fig, "kmeans_objective.png")


if __name__ == "__main__":
    main()
