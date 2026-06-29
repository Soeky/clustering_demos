"""Lloyd's algorithm, frame by frame: assign -> update -> assign -> ...

We deliberately start from a poor (corner) initialisation so the iteration
takes a few steps and the 'centroids walking into place' is visible. Each full
Lloyd iteration is split into an ASSIGN frame and an UPDATE frame so the two
closed-form steps from the paper are explicit.

Library-based: assignment uses sklearn's pairwise_distances_argmin, the centroid
update is the plain arithmetic mean (numpy).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import pairwise_distances_argmin

from datasets import three_blobs
from style import UNLABELLED, apply_style, clean_axes, color_for, save

K = 3


def _frame(X, labels, centers, title, name, xlim, ylim, old_centers=None):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if labels is None:
        ax.scatter(X[:, 0], X[:, 1], c=UNLABELLED, s=22, edgecolors="white", linewidths=0.3)
    else:
        for k in range(K):
            m = labels == k
            ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=22,
                       edgecolors="white", linewidths=0.3)
    if old_centers is not None:
        for k in range(K):
            ax.annotate("", xy=centers[k], xytext=old_centers[k],
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.6))
    for k in range(K):
        ax.scatter(centers[k, 0], centers[k, 1], c=color_for(k), marker="X", s=230,
                   edgecolors="black", linewidths=1.8, zorder=6)
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    clean_axes(ax)
    save(fig, name)


def main():
    apply_style()
    X, _ = three_blobs(n=300, std=1.1)
    xlim = (X[:, 0].min() - 1, X[:, 0].max() + 1)
    ylim = (X[:, 1].min() - 1, X[:, 1].max() + 1)

    # poor init: three points crammed in one corner of the data
    corner = np.argsort(X[:, 0] + X[:, 1])[:K]
    centers = X[corner].astype(float).copy()

    idx = 0
    _frame(X, None, centers, "Initialisation: 3 centroids placed (badly)",
           f"lloyd_{idx:02d}.png", xlim, ylim)
    idx += 1

    for it in range(1, 9):
        # --- assignment step: each point to its nearest centroid ---
        labels = pairwise_distances_argmin(X, centers)
        _frame(X, labels, centers, f"Iteration {it} - Assign each point to nearest centroid",
               f"lloyd_{idx:02d}.png", xlim, ylim)
        idx += 1

        # --- update step: each centroid -> mean of its points ---
        new_centers = centers.copy()
        for k in range(K):
            if np.any(labels == k):
                new_centers[k] = X[labels == k].mean(axis=0)
        _frame(X, labels, new_centers, f"Iteration {it} - Move centroids to cluster means",
               f"lloyd_{idx:02d}.png", xlim, ylim, old_centers=centers)
        idx += 1

        if np.allclose(new_centers, centers):
            # converged: relabel one last time for a clean final frame
            labels = pairwise_distances_argmin(X, new_centers)
            _frame(X, labels, new_centers, f"Converged after {it} iterations",
                   f"lloyd_{idx:02d}.png", xlim, ylim)
            break
        centers = new_centers

    print(f"  generated {idx + 1} Lloyd frames")


if __name__ == "__main__":
    main()
