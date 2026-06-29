"""Real-world hierarchical clustering: a clustered gene-expression heatmap.

Synthetic 'expression matrix' (samples x genes) with hidden block structure.
We shuffle it, then cluster rows (samples) and columns (genes) with Ward
linkage and reorder by the dendrogram leaves - the blocks reappear. This is the
classic bioinformatics clustermap.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage

from style import PALETTE, apply_style, save


def make_data():
    rng = np.random.default_rng(0)
    n_groups, spg, gpg = 3, 10, 12            # 30 samples x 36 genes
    n, m = n_groups * spg, n_groups * gpg
    data = rng.normal(0.0, 0.45, size=(n, m))
    for g in range(n_groups):
        data[g * spg:(g + 1) * spg, g * gpg:(g + 1) * gpg] += 2.4
    # shuffle so the structure is hidden until clustering recovers it
    data = data[rng.permutation(n)][:, rng.permutation(m)]
    return data


def main():
    apply_style()
    data = make_data()
    n, m = data.shape

    row_link = linkage(data, method="ward")
    col_link = linkage(data.T, method="ward")

    fig = plt.figure(figsize=(8.2, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.20, 1], height_ratios=[0.20, 1],
                          wspace=0.02, hspace=0.02)
    ax_col = fig.add_subplot(gs[0, 1])
    ax_row = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])

    dcol = dendrogram(col_link, ax=ax_col, no_labels=True, color_threshold=0,
                      above_threshold_color=PALETTE[6])
    drow = dendrogram(row_link, ax=ax_row, orientation="left", no_labels=True,
                      color_threshold=0, above_threshold_color=PALETTE[6])
    col_order = dcol["leaves"]
    row_order = drow["leaves"]

    M = data[np.ix_(row_order, col_order)]
    ax_heat.imshow(M, aspect="auto", cmap="magma", origin="lower",
                   extent=(0, 10 * m, 0, 10 * n))
    ax_col.set_xlim(0, 10 * m)
    ax_row.set_ylim(0, 10 * n)

    for ax in (ax_col, ax_row, ax_heat):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax_col.set_title("Genes clustered  ->", fontsize=12)
    ax_heat.set_xlabel("genes")
    ax_row.set_ylabel("samples")
    fig.suptitle("Hierarchical clustering of an expression matrix",
                 fontsize=15, fontweight="bold")
    save(fig, "gene_heatmap.png")


if __name__ == "__main__":
    main()
