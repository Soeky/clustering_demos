"""Choosing K: the elbow in WCSS and the silhouette score.

Data has 4 natural groups. WCSS keeps dropping with K (so you look for the
'elbow'); the silhouette score peaks at the right K.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from datasets import four_blobs
from style import TUM_BLUE, TUM_ORANGE, apply_style, save


def main():
    apply_style()
    X, _ = four_blobs(n=400, std=1.0)

    Ks = list(range(1, 11))
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in Ks]

    sil_Ks = list(range(2, 11))
    sil = [silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X))
           for k in sil_Ks]
    best_k = sil_Ks[int(np.argmax(sil))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(Ks, inertia, "-o", color=TUM_BLUE, linewidth=2)
    ax1.axvline(4, color=TUM_ORANGE, linestyle="--", linewidth=1.6)
    ax1.annotate("elbow at K=4", xy=(4, inertia[3]), xytext=(5.3, inertia[3] + max(inertia) * 0.18),
                 arrowprops=dict(arrowstyle="->", color=TUM_ORANGE), color=TUM_ORANGE)
    ax1.set_xlabel("number of clusters K")
    ax1.set_ylabel("WCSS  (inertia)")
    ax1.set_title("Elbow method")

    ax2.plot(sil_Ks, sil, "-o", color=TUM_BLUE, linewidth=2)
    ax2.axvline(best_k, color=TUM_ORANGE, linestyle="--", linewidth=1.6)
    ax2.annotate(f"peak at K={best_k}", xy=(best_k, max(sil)),
                 xytext=(best_k + 1, max(sil) - 0.12),
                 arrowprops=dict(arrowstyle="->", color=TUM_ORANGE), color=TUM_ORANGE)
    ax2.set_xlabel("number of clusters K")
    ax2.set_ylabel("mean silhouette")
    ax2.set_title("Silhouette score")

    fig.tight_layout()
    save(fig, "choose_k.png")


if __name__ == "__main__":
    main()
