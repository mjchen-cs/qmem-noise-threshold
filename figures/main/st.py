"""Common style of the data panels: final size, 5.5-7 pt Arial-metric type, one palette for the whole paper."""
import json, numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
MM = 1 / 25.4; W2 = 180 * MM
NAVY, BLUE, GREEN, VIOL, ORNG, INK, GREY, LIGHT = "#22315a", "#2c6fbb", "#3a9a5b", "#7b52ae", "#e07f26", "#1a1a1a", "#6f6f6f", "#d4d7dc"
PB, PO, PG, PV, PK = "#dfeaf6", "#fcebd9", "#e1f0e5", "#ebe4f4", "#f0f1f3"
CB = LinearSegmentedColormap.from_list("cb", ["#a9cbea", "#5b9bd8", "#2c6fbb", "#1b3a74"])
CO = LinearSegmentedColormap.from_list("co", ["#f7c08a", "#ec9440", "#cf6a1a", "#7c3a0c"])
SEQ = LinearSegmentedColormap.from_list("sq", ["#24407c", "#2c6fbb", "#7fb0dd", "#d6e5f4", "#fbf6ef"])
mpl.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
 "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "font.size": 6.5, "axes.labelsize": 6.8,
 "axes.titlesize": 6.8, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6, "legend.frameon": False,
 "legend.handlelength": 1.5, "legend.handletextpad": 0.5, "legend.labelspacing": 0.35, "legend.borderaxespad": 0.2,
 "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
 "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 2.6,
 "ytick.major.size": 2.6, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.spines.top": False, "axes.spines.right": False,
 "lines.linewidth": 1.15, "lines.solid_capstyle": "round", "axes.labelpad": 2.2, "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 600})
def mmax(fig, x, y, w, h, **k):
    """axes from millimetres; origin top left of the figure, y = top edge"""
    W, H = fig.get_size_inches() / MM; return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)
def lab(fig, x, y, s):
    W, H = fig.get_size_inches() / MM; fig.text(x / W, 1 - y / H, s, fontsize=8.5, fontweight="bold", va="baseline", ha="left", color="k")
def head(a, s, c=INK): a.set_title(s, loc="left", pad=4.5, fontsize=6.8, color=c, fontweight="bold")
def eb(a, x, y, lo, hi, c, m="o", ms=3.4, open_=False, **k):
    y = np.asarray(y, float); return a.errorbar(x, y, yerr=[np.maximum(y - np.asarray(lo), 0), np.maximum(np.asarray(hi) - y, 0)], fmt=m, color=c, ms=ms,
        mfc="white" if open_ else c, mec=c if open_ else "white", mew=0.8 if open_ else 0.35, elinewidth=0.75, capsize=0, **k)
def save(fig, n): fig.savefig(n + ".pdf"); plt.close(fig)
