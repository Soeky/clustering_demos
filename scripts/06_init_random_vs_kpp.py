"""Initialisation matters: a bad random start vs k-means++.

Same data, same K. A single unlucky random initialisation gets stuck in a poor
local optimum (high WCSS); k-means++ spreads the seeds out and recovers the
natural grouping (low WCSS).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from datasets import four_blobs
from style import apply_style, clean_axes, color_for, save


def _panel(ax, X, km, title):
    for k in range(km.n_clusters):
        m = km.labels_ == k
        ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=20, edgecolors="white", linewidths=0.3)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c="black",
               marker="X", s=190, edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title(title)
    clean_axes(ax)


def main():
    apply_style()
    X, _ = four_blobs(n=400, std=1.1)

    # search a few single-shot random seeds for a clearly bad local optimum
    worst, worst_inertia = None, -1.0
    for seed in range(40):
        km = KMeans(n_clusters=4, init="random", n_init=1, max_iter=300, random_state=seed).fit(X)
        if km.inertia_ > worst_inertia:
            worst, worst_inertia = km, km.inertia_

    good = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=0).fit(X)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    _panel(ax1, X, worst, f"Unlucky random init\nWCSS = {worst.inertia_:.0f}  (stuck)")
    _panel(ax2, X, good, f"k-means++ init\nWCSS = {good.inertia_:.0f}  (good)")
    for ax in (ax1, ax2):
        ax.set_xlim(X[:, 0].min() - 1, X[:, 0].max() + 1)
        ax.set_ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)
    save(fig, "init_random_vs_kpp.png")


if __name__ == "__main__":
    main()
