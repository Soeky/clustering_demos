"""Shared plotting style and helpers for all figure scripts.

Keeps a consistent TUM-inspired palette and figure size across the deck so the
animation frame sequences line up and the slides look like one set.
"""
import os

import matplotlib

matplotlib.use("Agg")  # headless: never opens a window
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# TUM corporate-ish colors (https://www.tum.de/cd)
TUM_BLUE = "#0065BD"
TUM_BLUE_DARK = "#005293"
TUM_LIGHTBLUE = "#98C6EA"
TUM_ORANGE = "#E37222"
TUM_GREEN = "#A2AD00"
TUM_GRAY = "#999999"

# distinct, reasonably colour-blind-friendly cluster colours
PALETTE = [
    "#0065BD",  # TUM blue
    "#E37222",  # orange
    "#A2AD00",  # green
    "#9B4F96",  # purple
    "#64A0C8",  # mid blue
    "#EA7E22",  # amber
    "#7F7F7F",  # grey
    "#1B9E77",  # teal
]

UNLABELLED = "#9aa0a6"  # grey for "no labels yet"


def apply_style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.family": "sans-serif",
        }
    )


def color_for(k):
    """Stable colour for cluster index k."""
    return PALETTE[k % len(PALETTE)]


def save(fig, name):
    """Save a figure into figures/ and close it."""
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved figures/{name}")
    return path


def clean_axes(ax):
    """Drop ticks/labels for 2-D scatter panels (no meaningful units)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
