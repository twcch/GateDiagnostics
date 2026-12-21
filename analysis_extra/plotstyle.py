"""Figure style shared by the added figures; follows the existing figures of the manuscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#1f5fa8", "#d9730d"      # same two hues as the existing figures (validated pair)
INK, MUTED, GRID = "#000000", "#666666", "#d9d9d9"
WIDTH_IN = 190 / 25.4                    # 190 mm page width
DPI = 600


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 150,
        "axes.unicode_minus": True,
    })


def panel_title(ax, letter, text="", pad=5):
    """Bold panel letter followed by a plain title, left aligned above the panel."""
    label = rf"$\bf{{({letter})}}$" + (f" {text}" if text else "")
    ax.set_title(label, loc="left", pad=pad, fontsize=10)


def save(fig, stem):
    """Write the figure as PNG (600 dpi) and PDF."""
    from pathlib import Path
    stem = Path(stem)
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
