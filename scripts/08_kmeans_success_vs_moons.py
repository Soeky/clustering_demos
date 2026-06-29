"""K-means: success on spherical data, failure on non-convex 'two moons'.

The straight (Voronoi) boundary cannot follow a curved shape, so it slices a
single moon across both clusters.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from datasets import three_blobs, two_moons
from style import apply_style, clean_axes, color_for, save


def _panel(ax, X, labels, centers, title):
    for k in sorted(set(labels)):
        m = labels == k
        ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=22, edgecolors="white", linewidths=0.3)
    ax.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=200,
               edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title(title)
    clean_axes(ax)


def main():
    apply_style()
    Xb, _ = three_blobs(n=300, std=1.0)
    Xm, _ = two_moons(n=300, noise=0.06)

    kb = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xb)
    kmn = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    _panel(ax1, Xb, kb.labels_, kb.cluster_centers_, "Spherical data: success")
    _panel(ax2, Xm, kmn.labels_, kmn.cluster_centers_, "Two moons: failure")
    save(fig, "kmeans_success_vs_moons.png")


if __name__ == "__main__":
    main()
