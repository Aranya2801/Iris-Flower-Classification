from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import ROOT

FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

# one colour per species, used everywhere so the figures match
COLORS = {"setosa": "#4C72B0", "versicolor": "#DD8452", "virginica": "#55A868"}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = Path(FIG_DIR) / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")
