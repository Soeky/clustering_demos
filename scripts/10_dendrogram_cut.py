"""The dendrogram that records the merges from figure 09, with a horizontal cut.

Left: the 8 points coloured by the K=2 cut. Right: the dendrogram, with the cut
line that turns the tree into a flat 2-cluster partition.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette

from datasets import eight_points
from style import PALETTE, apply_style, clean_axes, color_for, save


def main():
    apply_style()
    X = eight_points()
    Z = linkage(X, method="ward")

    # cut between the last and second-to-last merge -> K = 2
    cut = 0.5 * (Z[-1, 2] + Z[-2, 2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.3]})

    # draw the dendrogram first so we can reuse its exact leaf colours on the points
    set_link_color_palette([color_for(0), color_for(1)])
    dn = dendrogram(Z, ax=ax2, color_threshold=cut, above_threshold_color=PALETTE[6])
    leaf_color = dict(zip(dn["leaves"], dn["leaves_color_list"]))

    for i, (x, y) in enumerate(X):
        ax1.scatter(x, y, c=leaf_color[i], s=240, edgecolors="white", linewidths=1.2)
        ax1.text(x, y, str(i), ha="center", va="center", fontsize=9,
                 color="white", fontweight="bold")
    ax1.set_title("Points, coloured by the K=2 cut")
    clean_axes(ax1)
    ax2.axhline(cut, color="black", linestyle="--", linewidth=1.6)
    ax2.text(ax2.get_xlim()[1], cut, "  cut -> 2 clusters", va="center", fontsize=11)
    ax2.set_xlabel("sample index")
    ax2.set_ylabel("merge height (dissimilarity)")
    ax2.set_title("Dendrogram (Ward linkage)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    save(fig, "dendrogram_cut.png")


if __name__ == "__main__":
    main()
