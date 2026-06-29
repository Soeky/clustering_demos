"""Silhouette analysis: how well each point fits its cluster.

s(i) in [-1, 1]: near 1 = well inside its cluster, near 0 = on a boundary,
negative = probably mis-assigned. The mean silhouette is a label-free quality
score used to compare clusterings / choose K.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

from datasets import four_blobs
from style import apply_style, clean_axes, color_for, save


def main():
    apply_style()
    X, _ = four_blobs(n=400, std=1.2)
    k = 4
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    sample_sil = silhouette_samples(X, labels)
    mean_sil = silhouette_score(X, labels)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    # left: the clustered data
    for c in range(k):
        m = labels == c
        ax1.scatter(X[m, 0], X[m, 1], c=color_for(c), s=20, edgecolors="white", linewidths=0.3)
    ax1.set_title(f"Clusters (K={k})")
    clean_axes(ax1)

    # right: silhouette bars, grouped by cluster
    y_lower = 5
    for c in range(k):
        vals = np.sort(sample_sil[labels == c])
        y_upper = y_lower + len(vals)
        ax2.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                          facecolor=color_for(c), edgecolor=color_for(c), alpha=0.85)
        ax2.text(-0.04, y_lower + 0.5 * len(vals), str(c), va="center", ha="right")
        y_lower = y_upper + 5
    ax2.axvline(mean_sil, color="black", linestyle="--", linewidth=1.6)
    ax2.text(mean_sil, y_lower, f" mean = {mean_sil:.2f}", fontsize=11, va="bottom")
    ax2.set_xlabel("silhouette value  s(i)")
    ax2.set_ylabel("points, grouped by cluster")
    ax2.set_yticks([])
    ax2.set_title("Silhouette plot")
    ax2.spines["left"].set_visible(False)

    fig.tight_layout()
    save(fig, "silhouette.png")


if __name__ == "__main__":
    main()
