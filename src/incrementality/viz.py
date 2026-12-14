"""Shared matplotlib styling so every figure reads as one system.

Fixed role colours: blue = uplift model (recommended), orange = response model
("likely to convert"), gray = random / reference. Colour follows the policy,
never its rank.
"""
from pathlib import Path

import matplotlib.pyplot as plt

from .data import REPORTS

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
POLICY_COLORS = {"response model": ORANGE, "random": GRAY}


def color(policy: str) -> str:
    """Fixed colour per policy: best uplift learner blue, T-learner aqua, response orange."""
    if policy in POLICY_COLORS:
        return POLICY_COLORS[policy]
    return AQUA if "T-learner (conversion)" in policy else BLUE


FIG_DIR = REPORTS / "figures"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, facecolor="white")
    return path


def caveat(ax, text: str, y: float = -0.2) -> None:
    ax.text(0, y, text, transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
