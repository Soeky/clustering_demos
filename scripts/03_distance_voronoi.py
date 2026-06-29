"""K-means partitions space with straight lines (Voronoi cells).

This is the geometric reason K-means has a 'spherical / convex' bias.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans

from datasets import three_blobs
from style import PALETTE, apply_style, clean_axes, color_for, save


def main():
    apply_style()
    X, _ = three_blobs(n=300, std=1.1)
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)

    # decision regions on a grid -> the Voronoi partition
    pad = 1.5
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 400),
        np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 400),
    )
    Z = km.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    light = ListedColormap([color_for(0), color_for(1), color_for(2)])

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(Z, extent=(xx.min(), xx.max(), yy.min(), yy.max()), origin="lower",
              cmap=light, alpha=0.18, aspect="auto")
    for k in range(3):
        m = km.labels_ == k
        ax.scatter(X[m, 0], X[m, 1], c=color_for(k), s=22, edgecolors="white", linewidths=0.3)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], c="black",
               marker="X", s=200, edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title("Nearest-centroid rule = straight boundaries")
    clean_axes(ax)
    save(fig, "distance_voronoi.png")


if __name__ == "__main__":
    main()
