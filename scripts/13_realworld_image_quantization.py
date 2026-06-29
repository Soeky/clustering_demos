"""Real-world K-means: image colour quantization (vector quantization).

Each pixel is a point in RGB space. K-means finds K representative colours and
repaints every pixel with its nearest centroid - lossy compression of the
colour palette. Uses an image bundled with scikit-learn (no download).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image
from sklearn.utils import shuffle

from style import apply_style, save


def quantize(img, k, rng=0):
    h, w, d = img.shape
    flat = img.reshape(-1, d) / 255.0
    sample = shuffle(flat, random_state=rng)[:3000]
    km = KMeans(n_clusters=k, n_init=4, random_state=rng).fit(sample)
    labels = km.predict(flat)
    return km.cluster_centers_[labels].reshape(h, w, d)


def main():
    apply_style()
    img = load_sample_image("china.jpg")

    ks = [2, 8, 32]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))

    axes[0].imshow(img)
    axes[0].set_title(f"Original\n(~{len(np.unique(img.reshape(-1, 3), axis=0)) // 1000}k colours)")
    axes[0].axis("off")

    for ax, k in zip(axes[1:], ks):
        ax.imshow(quantize(img, k))
        ax.set_title(f"K-means, K = {k}\n({k} colours)")
        ax.axis("off")

    fig.tight_layout()
    save(fig, "image_quantization.png")


if __name__ == "__main__":
    main()
