"""Seeded toy datasets shared across the figure scripts.

Everything is deterministic (fixed seeds) so the figures are reproducible and
the slide animations always look the same.
"""
import numpy as np
from sklearn.datasets import make_blobs, make_moons

SEED = 7


def three_blobs(n=300, std=1.0, random_state=SEED):
    """Three well-separated spherical groups - the happy case for K-means."""
    return make_blobs(n_samples=n, centers=3, cluster_std=std, random_state=random_state)


def four_blobs(n=400, std=1.0, random_state=SEED):
    """Four blobs - used for elbow / silhouette where the 'right' K = 4."""
    centers = np.array([[-4, -4], [-4, 4], [4, -4], [4, 4]], dtype=float)
    return make_blobs(n_samples=n, centers=centers, cluster_std=std, random_state=random_state)


def two_moons(n=300, noise=0.06, random_state=SEED):
    """Two interleaving half-moons - the classic non-convex failure case."""
    return make_moons(n_samples=n, noise=noise, random_state=random_state)


def anisotropic(n=300, random_state=SEED):
    """Stretched (elliptical) blobs - where GMM beats spherical K-means."""
    X, y = make_blobs(n_samples=n, centers=3, cluster_std=0.9, random_state=random_state)
    transform = np.array([[0.6, -0.6], [-0.4, 0.8]])
    return X @ transform, y


def eight_points():
    """Eight points as four close pairs (two pairs per side).

    Mirrors the paper's dendrogram example: a clean K=2 split at the top and
    a tidy nested structure underneath.
    """
    pts = np.array(
        [
            [0.3, 4.2], [0.9, 4.5],   # pair (0,1)
            [0.6, 2.5], [1.2, 2.8],   # pair (2,3)  -> LEFT super-cluster
            [6.4, 4.3], [7.0, 4.6],   # pair (4,5)
            [6.7, 2.6], [7.3, 2.9],   # pair (6,7)  -> RIGHT super-cluster
        ]
    )
    return pts


def nested_blobs(n=420, random_state=SEED):
    """Six blobs in three pairs: a 2-level hierarchy that supports K = 2, 3, 4, 6.

    Used to show that the *same* points admit several equally valid groupings,
    so there is no single 'right' number of clusters.
    """
    centers = np.array(
        [
            [-2.2, 1.2], [0.0, 1.5], [2.2, 1.2],     # top row
            [-2.2, -1.2], [0.0, -1.5], [2.2, -1.2],  # bottom row
        ]
    )
    return make_blobs(n_samples=n, centers=centers, cluster_std=0.7,
                      random_state=random_state)
