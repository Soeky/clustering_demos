"""'No single right answer': the same points, grouped four different ways.

Identical data in every panel. We just ask K-means for a different number of
clusters (K = 2, 3, 4, 6). Each partition looks perfectly reasonable, which is
the whole point: nothing in the data alone tells you the 'correct' K.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from datasets import nested_blobs
from style import apply_style, clean_axes, color_for, save

KS = [2, 3, 4, 6]


def main():
    apply_style()
    X, _ = nested_blobs()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, k in zip(axes.ravel(), KS):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        for c in range(k):
            m = km.labels_ == c
            ax.scatter(X[m, 0], X[m, 1], c=color_for(c), s=18,
                       edgecolors="white", linewidths=0.25)
        ax.set_title(f"K = {k}", fontsize=14)
        ax.set_aspect("equal")
        clean_axes(ax)

    fig.suptitle("The same data, four equally valid groupings",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "no_single_answer.png")


if __name__ == "__main__":
    main()
