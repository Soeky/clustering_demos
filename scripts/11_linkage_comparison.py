"""The four standard linkages on the same non-convex data.

Single linkage follows the chains and recovers the two moons; complete, average
and Ward prefer compact blobs and cut the moons the 'wrong' way.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

from datasets import two_moons
from style import apply_style, clean_axes, color_for, save

LINKAGES = ["single", "complete", "average", "ward"]
TITLES = {
    "single": "Single  (min distance)",
    "complete": "Complete  (max distance)",
    "average": "Average  (mean distance)",
    "ward": "Ward  (min variance)",
}


def main():
    apply_style()
    X, _ = two_moons(n=300, noise=0.06)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, link in zip(axes.ravel(), LINKAGES):
        labels = AgglomerativeClustering(n_clusters=2, linkage=link).fit_predict(X)
        for k in sorted(set(labels)):
            m = labels == k
            ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=18,
                       edgecolors="white", linewidths=0.25)
        ax.set_title(TITLES[link], fontsize=13)
        clean_axes(ax)

    fig.suptitle("Same data, four linkages, K = 2", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "linkage_comparison.png")


if __name__ == "__main__":
    main()
