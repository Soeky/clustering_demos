"""Agglomerative clustering, frame by frame: start from singletons, repeatedly
merge the two closest clusters. This is exactly what the dendrogram records.

Uses scipy's Ward linkage and replays the merge order on the same 8 points used
by the dendrogram figure (10), so the two slides line up.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage

from datasets import eight_points
from style import apply_style, clean_axes, color_for, save


def _draw(X, point_color, title, name, xlim, ylim, link=None):
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    if link is not None:  # highlight the pair about to merge
        (ca, cb) = link
        ax.plot([ca[0], cb[0]], [ca[1], cb[1]], color="black", lw=2.2,
                linestyle="--", zorder=1)
    ax.scatter(X[:, 0], X[:, 1], c=point_color, s=240, edgecolors="white",
               linewidths=1.2, zorder=3)
    for i, (x, y) in enumerate(X):
        ax.text(x, y, str(i), ha="center", va="center", fontsize=9,
                color="white", fontweight="bold", zorder=4)
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    clean_axes(ax)
    save(fig, name)


def main():
    apply_style()
    X = eight_points()
    n = len(X)
    xlim = (X[:, 0].min() - 0.8, X[:, 0].max() + 0.8)
    ylim = (X[:, 1].min() - 0.8, X[:, 1].max() + 0.8)

    Z = linkage(X, method="ward")

    members = {i: [i] for i in range(n)}
    active = list(range(n))

    def colors_for(active_ids):
        out = ["#000000"] * n
        for ci, cid in enumerate(sorted(active_ids, key=lambda c: min(members[c]))):
            for p in members[cid]:
                out[p] = color_for(ci)
        return out

    # frame 0: every point its own cluster
    _draw(X, colors_for(active), "Start: every point is its own cluster",
          "merge_00.png", xlim, ylim)

    for i in range(len(Z)):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        new_id = n + i
        members[new_id] = members[a] + members[b]
        ca = X[members[a]].mean(axis=0)
        cb = X[members[b]].mean(axis=0)
        # show the link being formed, then the merged colouring
        active_next = [c for c in active if c not in (a, b)] + [new_id]
        _draw(X, colors_for(active), f"Merge {i + 1}: join the two closest clusters",
              f"merge_{i + 1:02d}.png", xlim, ylim, link=(ca, cb))
        active = active_next

    print(f"  generated {len(Z) + 1} merge frames")


if __name__ == "__main__":
    main()
