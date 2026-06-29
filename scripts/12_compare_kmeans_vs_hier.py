"""K-means vs hierarchical, side by side, on two kinds of data.

Top row (spherical blobs): both methods agree and both are right.
Bottom row (two moons): K-means fails; single-linkage hierarchical succeeds.
The one figure that tells the whole comparison story.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering, KMeans

from datasets import three_blobs, two_moons
from style import apply_style, clean_axes, color_for, save


def _scatter(ax, X, labels, title):
    for k in sorted(set(labels)):
        m = labels == k
        ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=18,
                   edgecolors="white", linewidths=0.25)
    ax.set_title(title, fontsize=13)
    clean_axes(ax)


def main():
    apply_style()
    Xb, _ = three_blobs(n=300, std=1.0)
    Xm, _ = two_moons(n=300, noise=0.06)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    _scatter(axes[0, 0], Xb, KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xb),
             "K-means  -  blobs")
    _scatter(axes[0, 1], Xb,
             AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xb),
             "Hierarchical (Ward)  -  blobs")
    _scatter(axes[1, 0], Xm, KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm),
             "K-means  -  moons (fails)")
    _scatter(axes[1, 1], Xm,
             AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(Xm),
             "Hierarchical (single)  -  moons (works)")

    fig.suptitle("Same data, two methods", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "compare_kmeans_vs_hier.png")


if __name__ == "__main__":
    main()
