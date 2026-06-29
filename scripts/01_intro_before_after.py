"""Motivation: the same points, before and after clustering."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from datasets import three_blobs
from style import UNLABELLED, apply_style, clean_axes, color_for, save


def main():
    apply_style()
    X, _ = three_blobs(n=300, std=1.1)

    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    labels, centers = km.labels_, km.cluster_centers_

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    ax1.scatter(X[:, 0], X[:, 1], c=UNLABELLED, s=22, edgecolors="white", linewidths=0.3)
    ax1.set_title("Raw data: just points, no labels")
    clean_axes(ax1)

    for k in range(3):
        m = labels == k
        ax2.scatter(X[m, 0], X[m, 1], c=color_for(k), s=22, edgecolors="white", linewidths=0.3)
    ax2.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=190,
                edgecolors="white", linewidths=1.5, zorder=5)
    ax2.set_title("After clustering: K = 3 groups + centroids")
    clean_axes(ax2)

    # keep both panels on the same axes for a clean before/after feel
    for ax in (ax1, ax2):
        ax.set_xlim(X[:, 0].min() - 1, X[:, 0].max() + 1)
        ax.set_ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)

    save(fig, "intro_before_after.png")


if __name__ == "__main__":
    main()
