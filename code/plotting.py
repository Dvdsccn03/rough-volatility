"""Common figure style: a blue palette, no top/right axes, figures saved as PDF (for LaTeX) and PNG (for Word)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from config import FIG_DIR

NAVY = "#0b2545"
BLUE = "#1f4e9c"
MID = "#4f83c4"
SKY = "#a9c6ea"
PALE = "#c9daf0"


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        # first font found is used: Helvetica Neue on a Mac, Arial on Windows, DejaVu Sans elsewhere
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "TeX Gyre Heros", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def log_ticks(ax, axis, ticks, labels=None):
    """Readable ticks on a log axis (plain numbers instead of powers of ten)."""
    labels = labels or [f"{t:g}" for t in ticks]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    ax.minorticks_off()


def save_figure(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp: git sees only real changes
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
