"""Figure style shared by the paper plots (2_bus_ablation.py and imbalance_sweep.py).

Color identifies the model in every figure, and the ground truth (BFM) is a thick light-gray
line drawn underneath the models. The model colors are Okabe-Ito blue, vermillion and bluish
green: they stay distinct under color-vision deficiency and have at least 3:1 contrast on white.
"""

PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# The paper sets each panel at 0.48\textwidth = 3.43 in (IEEE \textwidth is 7.16 in). Drawing the
# figure at that size keeps the fonts above at their nominal size in print.
FIGSIZE = (3.43, 2.06)

GT_COLOR = "0.72"
GT_LINEWIDTH = 3.5
MODEL_LINEWIDTH = 1.5

COLOR_OURS = "#0072b2"
COLOR_OURS_REAL = "#56b4e9"  # only plotted when the real-valued variant is enabled
COLOR_GAN = "#d55e00"
COLOR_SINGLE_PHASE = "#009e73"

# Where per-phase traces are drawn, every line is solid and marker shape identifies the phase.
# (Dashed and dotted traces of different widths turn into an unreadable pattern where they overlap.)
PHASE_MARKERS = {"A": "o", "B": "s", "C": "^"}

GRID_STYLE = {"linewidth": 0.5, "color": "0.85"}
