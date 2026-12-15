import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import sys, pathlib

file = pathlib.Path(__file__).resolve()
sys.path.append(str(file.parents[1]))
import three_phase_lindistflow as ldf
from three_phase_lindistflow import average_imbalance, average_zero_sequence_component
from experiments.plot_style import (
    COLOR_GAN, COLOR_OURS, COLOR_OURS_REAL, COLOR_SINGLE_PHASE, FIGSIZE, GRID_STYLE, GT_COLOR,
    GT_LINEWIDTH, MODEL_LINEWIDTH, PAPER_RC, PHASE_MARKERS,
)

# Number of interpolation points, number of nodes - 1
NI, N = 7, 1
ALPHA_UPPER = [0.05, 0.05, 0.3, 0.3]
alphas = [np.linspace(0.0, a, NI) for a in ALPHA_UPPER]
case_names = [
    "Case 1: Neg-seq (V+ → V-)",
    "Case 2: Zero-seq Voltage (V+ → V0)",
    "Case 3: Neg-seq Current (I+ → I-)",
    "Case 4: Zero-seq Current (I+ → I0)",
]
NS = len(case_names)
plot_alphas = [np.zeros(NI, dtype=float) for _ in range(NS)]

OMIT_SINGLE_PHASE = False
PLOT_3PLDF_REAL = False
PERCENT_ERROR = True  # If True, plot percent error (100*abs(err)/|ref|); else plot absolute error

base_output_folder = pathlib.Path("temp/2_bus_ablation_no_1p") \
    if OMIT_SINGLE_PHASE else pathlib.Path("temp/2_bus_ablation_w_1p")
base_output_folder.mkdir(parents=True, exist_ok=True)

# ----- Plot styling / selection -----
COMPARE_ONE_MODEL = None
# Examples:
# COMPARE_ONE_MODEL = "3pLDF"
# COMPARE_ONE_MODEL = "3pLDF_real"
# COMPARE_ONE_MODEL = "3pLDF_hxu"
# COMPARE_ONE_MODEL = "1pLDF"
# COMPARE_ONE_MODEL = None  # plot all models
PLOT_ALPHA = 0.5  # ground-truth-only plots

plt.rcParams.update(PAPER_RC)

# Phase colors, for the ground-truth-only plots (first 3 colors of the Matplotlib default cycle)
_phase_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
phase_colors = {"A": _phase_colors[0], "B": _phase_colors[1], "C": _phase_colors[2]}
phase_names = ["Phase a", "Phase b", "Phase c"]  # lowercase, as in the paper text
phase_keys = ["A", "B", "C"]

# Model plots: color identifies the model (see plot_style.py), marker shape the phase.
model_color = {
    "3pLDF": COLOR_OURS,
    "3pLDF_real": COLOR_OURS_REAL,
    "3pLDF_hxu": COLOR_GAN,
    "1pLDF": COLOR_SINGLE_PHASE,
}

# Model-vs-ground-truth plots stack the traces bottom to top in this order. Each layer is narrower,
# with smaller markers, than the one below, so coincident traces stay visible as a core inside a
# halo: for branch power the linear models coincide, up to Gan et al.'s B/C phase labels.
# Baseline markers are hollow, so our model's markers show inside them.
# Sizes are in points as printed (the figure is drawn at its paper size, plot_style.FIGSIZE). They
# are 0.7 times the earlier values, which were drawn on 5 in wide figures shrunk by 0.7 in print.
layer_style = {
    "GT": {"linewidth": 4.2, "markersize": 7.7},
    "1pLDF": {"linewidth": 3.4},  # one trace, so no phase markers
    "3pLDF_hxu": {"linewidth": 1.7, "markersize": 5.6, "hollow": True},
    "3pLDF_real": {"linewidth": 1.3, "markersize": 4.2, "hollow": True},
    "3pLDF": {"linewidth": 0.85, "markersize": 3.2},
}

model_display_name = {
    "GT": "BFM",
    "3pLDF": r"3$\phi$ (ours)",
    "3pLDF_real": r"3$\phi$ (ours, real)",
    "3pLDF_hxu": r"3$\phi$ (Gan et al.)",
    "1pLDF": r"1$\phi$ (Baran & Wu)",
}

single_phase_models = {"1pLDF"}


def display_model_label(name):
    return model_display_name.get(name, name)


MODEL_LEGEND_HEADROOM = 0.35


def plot_against_ground_truth(x, gt, model_values, ylabel, title, output_path):
    """Plot each model's per-phase solution over the ground truth.

    gt is (NI, 3); model_values maps a model name to its (NI, 3) solution, or (NI,) for the
    single-phase model, which has one trace. The traces are stacked in layer_style order.
    """
    # 8% taller than the paper panel size, to make room for the legends inside the axes.
    fig, ax = plt.subplots(figsize=(FIGSIZE[0], 1.08 * FIGSIZE[1]))
    traces = {"GT": gt, **model_values}
    for z, name in enumerate(sorted(traces, key=list(layer_style).index)):
        style = layer_style[name]
        color = GT_COLOR if name == "GT" else model_color[name]
        line_kw = dict(color=color, linewidth=style["linewidth"], zorder=2 + 0.1 * z)
        if name in single_phase_models:
            ax.plot(x, traces[name], **line_kw)
            continue
        hollow = style.get("hollow", False)
        for ph, pk in enumerate(phase_keys):
            ax.plot(x, traces[name][:, ph], marker=PHASE_MARKERS[pk], markersize=style["markersize"],
                    markerfacecolor="white" if hollow else color, markeredgecolor=color,
                    markeredgewidth=1.1 if hollow else 0.7, **line_kw)
    ax.set_title(title)
    ax.set_xlabel("Voltage Imbalance (%)")
    ax.set_ylabel(ylabel)
    ax.grid(True, **GRID_STYLE)
    # One legend for the models (color) and one for the phases (marker shape). Butt caps keep the
    # thick handles inside their slots, clear of the legend frame and of the labels.
    model_handles = [Line2D([], [], color=GT_COLOR, linewidth=layer_style["GT"]["linewidth"],
                            solid_capstyle="butt", label=display_model_label("GT"))]
    model_handles += [Line2D([], [], color=model_color[name], linewidth=layer_style[name]["linewidth"],
                             solid_capstyle="butt", label=display_model_label(name))
                      for name in model_values]
    phase_handles = [Line2D([], [], color="k", linestyle="none", marker=PHASE_MARKERS[pk], label=phase_names[ph])
                     for ph, pk in enumerate(phase_keys)]
    # The model legend is two rows at the top left and the phase legend one row at the bottom left,
    # above and under the traces (they all start mid-height). The y range is extended by
    # MODEL_LEGEND_HEADROOM above and 20% below to make room for them.
    compact = dict(handlelength=1.5, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25, borderpad=0.3)
    ax.add_artist(ax.legend(handles=phase_handles, loc="lower left", ncol=3, borderaxespad=0.3, **compact))
    ax.legend(handles=model_handles, loc="upper left", ncol=2, borderaxespad=0.3, **compact)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min - 0.2 * (y_max - y_min), y_max + MODEL_LEGEND_HEADROOM * (y_max - y_min))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))  # the default allows at most 4 intervals on axes this short
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def save_figure(fig, output_path, dpi=300):
    output_path = pathlib.Path(output_path)
    # Save PNG with titles intact
    fig.savefig(output_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")

    # Temporarily remove axis titles and suptitle for the PDF export
    axes = fig.get_axes()
    titles = [ax.get_title() for ax in axes]
    suptitle_text = None
    if getattr(fig, "_suptitle", None) is not None:
        try:
            suptitle_text = fig._suptitle.get_text()
        except Exception:
            suptitle_text = None
        fig.suptitle("")
    for ax in axes:
        ax.set_title("")

    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")

    # Restore titles and suptitle
    for ax, t in zip(axes, titles):
        ax.set_title(t)
    if suptitle_text is not None:
        fig.suptitle(suptitle_text)

np.set_printoptions(precision=4, linewidth=160)

circuit_tags = [
    # 'line_diag', 
    # 'line_3x3', 
    'DY_tr10',
    'YD_tr10',
    # 'DD_tr10',
    # 'YY_tr10',
]
test_circuits = [
    # [{
    #     "element_type": "line",
    #     "source": 0,
    #     "target": 1,
    #     "series_impedance": 1 + 1j,
    # },],
    # [{
    #     "element_type": "line",
    #     "source": 0,
    #     "target": 1,
    #     "series_impedance": np.array([
    #         [1.10 + 1.05j, 0.30 + 0.40j, 0.25 + 0.35j],
    #         [0.30 + 0.40j, 1.15 + 1.00j, 0.30 + 0.45j],
    #         [0.25 + 0.35j, 0.30 + 0.45j, 1.05 + 1.10j],
    #     ], dtype=complex),
    # }],
    # 3φ xfmr 100kVA 2.4kV→240V, Z%=5; HV-side series Z, assume X/R=3 ⇒ Z_hv≈(0.911+1j*2.733)Ω (|Z|=2.88Ω)
    # on the wye base V_LL²/S. The series impedance is per primary winding, and a delta winding
    # (full V_LL, a third of S) has three times that base, as in DataLoader.to_circuit_data.
    [{
        "element_type": "DY",
        "source": 0,
        "target": 1,
        "turns_ratio": 10 * np.sqrt(3),
        "series_impedance": 3 * (0.911 + 1j * 2.733),
    }],
    [{
        "element_type": "YD",
        "source": 0,
        "target": 1,
        "turns_ratio": 10 / np.sqrt(3),
        "series_impedance": 0.911 + 1j * 2.733,
    }],
    # [{
    #     "element_type": "DD",
    #     "source": 0,
    #     "target": 1,
    #     "turns_ratio": 10,
    #     "series_impedance": 0.911 + 1j * 2.733,
    # }],
    # [{
    #     "element_type": "YY",
    #     "source": 0,
    #     "target": 1,
    #     "turns_ratio": 10,
    #     "series_impedance": 0.911 + 1j * 2.733,
    # }],
]


def _seq_vectors(mag: float):
    """Return (pos, neg, zero) 3φ sequence phasor vectors with phase-a magnitude = mag."""
    v_pos = mag * np.array([1.0, ldf.alpha, ldf.alpha**2], dtype=complex)
    v_neg = mag * np.array([1.0, ldf.alpha**2, ldf.alpha], dtype=complex)
    v_zero = mag * np.array([1.0, 1.0, 1.0], dtype=complex)
    return v_pos, v_neg, v_zero


def _solve_soft_vi(Ymat: np.ndarray, V0_des: np.ndarray, I1_des: np.ndarray, turns_ratio: float, element_type: str, print_context: str = "_solve_soft_vi"):
    """Soft lease squares solve over V (6,) with I = YV, returning (v(2,3), i(2,3))."""
    assert Ymat.shape == (6, 6), f"Expected Y to be 6x6, got {Ymat.shape}"

    V1_ref = V0_des / turns_ratio 
    if element_type == "DY_alt":
        V1_ref = ldf.Gamma.T @ V1_ref
        # I0_ref = -(1/3) * ldf.Gamma @ (I1_des / turns_ratio) * 3
    elif element_type == "DY":
        V1_ref = ldf.Gamma @ V1_ref
    elif element_type == "YD_alt":
        V1_ref = (1/3) * ldf.Gamma @ V1_ref
    elif element_type == "YD":
        V1_ref = (1/3) * ldf.Gamma.T @ V1_ref
    elif element_type == "DD":
        V1_ref = (1/3) * ldf.Gamma.T @ ldf.Gamma @ V1_ref

    # Weights (tune as needed; large weights make the soft targets effectively "fixed")
    wV0 = 1e3  # match primary voltage
    wV1 = 1e3  # transformer ratio consistency
    wI0 = 1e3  # match primary injection current
    wI1 = 1e3  # match secondary injection current

    V = cp.Variable(6, complex=True)
    I = Ymat @ V

    idx_V0 = np.array([0, 1, 2])
    idx_V1 = np.array([3, 4, 5])
    idx_I0 = np.array([0, 1, 2])
    idx_I1 = np.array([3, 4, 5])
    obj = 0
    obj += wV0 * cp.sum_squares(cp.abs(V[idx_V0] - V0_des))
    obj += wV1 * cp.sum_squares(cp.abs(V[idx_V1] - V1_ref))
    obj += wI1 * cp.sum_squares(cp.abs(I[idx_I1] - I1_des))
    # obj += wI0 * cp.sum_squares(cp.abs(I[idx_I0] - I0_ref))

    prob = cp.Problem(cp.Minimize(obj))
    prob.solve(solver=cp.SCS, verbose=False, max_iters=20000)

    if V.value is None:
        raise RuntimeError("Soft VI solve failed (no solution returned).")

    V_sol = np.asarray(V.value).reshape(2, 3)
    I_sol = (Ymat @ np.asarray(V.value)).reshape(2, 3)
    
    eps = 1e-12
    V_ref = np.asarray(V0_des).ravel()
    I_ref = np.asarray(I1_des).ravel()
    V_diff = 100.0 * np.abs(V_sol[0] - V_ref) / np.maximum(np.abs(V_ref), eps)
    I_diff = 100.0 * np.abs(I_sol[1] - I_ref) / np.maximum(np.abs(I_ref), eps)
    if V_diff.max() > 5:
        print(f"{print_context}: V0 %/phase", np.round(V_diff, 6), "mean", np.round(V_diff.mean(), 6))
    if I_diff.max() > 5:
        print(f"{print_context}: I1 %/phase", np.round(I_diff, 6), "mean", np.round(I_diff.mean(), 6), "%")

    return V_sol, I_sol


def _compute_bus_power(v: np.ndarray, i: np.ndarray):
    # Per-phase complex power injection at each bus: S = V * conj(I)
    return v[:, :, None] * np.conj(i)[:, None, :]


def _compute_single_branch_flows(v: np.ndarray, i: np.ndarray):
    # For a 2-bus network with a single series element and no shunts,
    # the sending-end branch current equals -I at the source bus.
    i_branch = i[0, :]
    s_branch = v[0, :, None] @ np.conj(i_branch[None, :])
    return i_branch, s_branch


def _disable_sci_offset(ax):
    # Disable scientific notation + offset like "1e3" or "+2e2"
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    fmt = ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)


def mean_error(model, gt, percent=False, eps=1e-12):
    """Compute per-sample mean error across phases.

    model: (NI,) or (NI, P) array
    gt: (NI, P) array
    Returns: (NI,) vector of mean errors (percent if requested).
    """
    model = np.asarray(model)
    gt = np.asarray(gt)

    # Ensure arrays broadcast to shape (NI, P)
    if model.ndim == 1:
        model = model[:, None]
    if gt.ndim == 1:
        gt = gt[:, None]

    diff = np.abs(model - gt)
    if percent:
        denom = np.maximum(np.abs(gt), eps)
        rel = diff / denom
        return np.mean(rel, axis=1) * 100.0
    return np.mean(diff, axis=1)






def _set_y_lim(ax, thresh=1e-3):
    y_min, y_max = ax.get_ylim()
    if abs(y_max - y_min) < thresh:
        if y_max > 0:
            y_lim_max = max(y_max * 1.2, 1e0)
            ax.set_ylim(0, y_lim_max)
        elif y_min < 0:
            y_lim_min = min(y_min * 1.2, -1e0)
            ax.set_ylim(y_lim_min, 0)


def zero_out(a, threshold=1e-7):
    a[np.abs(a) < threshold] = 0
    
    
for circuit_data, circuit_tag in zip(test_circuits, circuit_tags):

    # Replace the old output_folder definition with this
    output_folder = base_output_folder / circuit_tag
    output_folder.mkdir(parents=True, exist_ok=True)

    """Compute model parameters for various models to compare"""
    C_0, Z, Z_H, C_S, node_list, edge_list = ldf.three_phase_lindistflow(
        circuit_data, node_list=None, verbose=False
    )
    C_0_hxu, R_hxu, X_hxu, C_S_hxu, node_list, edge_list = ldf.gan_hxu_3pldf(circuit_data)
    C_0_real, R_real, X_real, C_S_real, node_list, edge_list = ldf.three_phase_lindistflow_real_wrapper(
        circuit_data, node_list=node_list
    )
    C_0_1p, R_1p, X_1p, C_S_1p, node_list, _, edge_list = ldf.single_phase_lindistflow(
        circuit_data, node_list=node_list, per_unit=False
    )
    Y = ldf.BIM_IV_model(circuit_data, node_list)

    """
    Create ground truth data
    Use Y matrix as the ground truth network model. Out of the 12 variables (3 phases x 2 nodes x voltage & current),
    fix 6 variables and compute the other 6 using the Y matrix. To handle the non-invertibility of Y, use constrained
    optimization to solve for the unknown variables. In cases where zeroth-sequence voltage and current are un-specified,
    set them to zero.
    1) Neg-seq: interpolate the primary side voltage from positive sequence
        to negative sequence, keep secondary side current in positive sequence
        at magnitude corresponding to 50% loading of the transformer.
    2) Zeroth-sequence voltage: interpolate the primary side voltage
        from positive sequence to zero sequence, current is the same as above.
    3) Negative-sequence current: interpolate the secondary side current injection
    4) Zeroth-sequence current: interpolate the secondary side current injection
        from positive sequence to zero sequence, keep primary side voltage
        in positive sequence at rated voltage magnitude.
    """
    # Rated per-phase magnitudes (use transformer nameplate if present; otherwise use 1 pu)
    if len(circuit_data) == 1 and "turns_ratio" in circuit_data[0]:
        # Interpret nameplate as line-to-line values (common for 3φ ratings)
        V_hv_ln = 2400.0 / np.sqrt(3)  # V
        V_lv_ln = 240.0 / np.sqrt(3)  # V
        turns_ratio = float(circuit_data[0]["turns_ratio"])
    else:
        V_hv_ln = 1.0
        V_lv_ln = 1.0
        turns_ratio = 1.0

    Vpos_hv, Vneg_hv, Vzero_hv = _seq_vectors(V_hv_ln)
    Vpos_lv, _, Vzero_lv = _seq_vectors(V_lv_ln)

    # The load is a set current drawn at the secondary (not a set power), sized for 50% loading at
    # rated voltage (|I| = (0.5 * 100 kVA / 3) / (240 V / sqrt(3)) = 120.28 A for the transformers),
    # with phase a at angle 0. Cases 1 and 2 keep it balanced positive-sequence; cases 3 and 4 move it
    # toward negative or zero sequence. Its PF is not unity, since the transformer shifts the secondary
    # voltage by about +30 deg (DY) or -30 deg (YD): at alpha = 0 the load PF is 0.874 lagging for
    # DY_tr10 and 0.854 leading for YD_tr10. The load power also changes with the secondary voltage.
    S3_kVA = (
        100.0
        if (len(circuit_data) == 1 and circuit_data[0].get("element_type") in {"DY", "YY", "YD", "DD"})
        else 50.0
    )
    loading_factor = 0.5
    S3_VA_half = loading_factor * S3_kVA * 1e3
    Sph_VA_half = S3_VA_half / 3.0
    I_lv_mag = Sph_VA_half / max(1e-9, np.abs(V_lv_ln))

    # Positive-sequence and zero-sequence current templates (phase-a magnitude = I_lv_mag)
    a = np.exp(1j * 2 * np.pi / 3)
    Ipos_lv = I_lv_mag * np.array([1.0, a**2, a], dtype=complex)
    Izero_lv = I_lv_mag * np.array([1.0, 1.0, 1.0], dtype=complex)
    Ineg_lv = I_lv_mag * np.array([1.0, a, a**2], dtype=complex)
    # Convention: secondary current is a *load* draw ⇒ nodal current injection is negative
    I1_pos_inj = -Ipos_lv
    I1_zero_inj = -Izero_lv
    I1_neg_inj = -Ineg_lv
    # Allocate: NS cases × NI interpolation × (2 buses × 3 phases)
    V_gt = np.zeros((NS, NI, N + 1, 3), dtype=complex)
    I_gt = np.zeros((NS, NI, N + 1, 3), dtype=complex)
    s_bus_gt = np.zeros((NS, NI, N + 1, 3, 3), dtype=complex)
    I_branch_gt = np.zeros((NS, NI, N, 3), dtype=complex)
    S_branch_gt = np.zeros((NS, NI, N, 3, 3), dtype=complex)

    # Case 1) Neg-seq: V0 interpolates pos→neg; I1 kept at pos-seq 50% load
    for k, alpha in enumerate(alphas[0]):
        V0_des = np.sqrt(1.0 - alpha**2) * Vpos_hv + alpha *  Vneg_hv
        I1_des = I1_pos_inj
        v, i = _solve_soft_vi(Y, V0_des, I1_des, turns_ratio, circuit_data[0]["element_type"], print_context=f"{circuit_tag} Case 1, alpha={alpha:.4f}")
        _, plot_alphas[0][k] = average_imbalance(np.asarray(v[0], dtype=complex)[None, :])
        V_gt[0, k] = v
        I_gt[0, k] = i
        s_bus_gt[0, k] = _compute_bus_power(v, i)
        I_branch_gt[0, k, 0], S_branch_gt[0, k, 0] = _compute_single_branch_flows(v, i)

    # Case 2) Zeroth-sequence voltage: V0 interpolates pos→zero; I1 same as above
    for k, alpha in enumerate(alphas[1]):
        V0_des = np.sqrt(1.0 - alpha**2) * Vpos_hv + alpha *  Vzero_hv
        I1_des = I1_pos_inj
        v, i = _solve_soft_vi(Y, V0_des, I1_des, turns_ratio, circuit_data[0]["element_type"], print_context=f"{circuit_tag} Case 2, alpha={alpha:.4f}")
        _, plot_alphas[1][k] = average_imbalance(np.asarray(v[0], dtype=complex)[None, :])
        V_gt[1, k] = v
        I_gt[1, k] = i
        s_bus_gt[1, k] = _compute_bus_power(v, i)
        I_branch_gt[1, k, 0], S_branch_gt[1, k, 0] = _compute_single_branch_flows(v, i)

    # Case 3) Negative-sequence current: I1 interpolates neg→pos; V0 fixed at rated pos-seq
    for k, alpha in enumerate(alphas[2]):
        V0_des = Vpos_hv
        I1_des = np.sqrt(1.0 - alpha**2) * I1_pos_inj + alpha * I1_neg_inj
        v, i = _solve_soft_vi(Y, V0_des, I1_des, turns_ratio, circuit_data[0]["element_type"], print_context=f"{circuit_tag} Case 3, alpha={alpha:.4f}")
        _, plot_alphas[2][k] = average_imbalance(np.asarray(i[1], dtype=complex)[None, :])
        V_gt[2, k] = v
        I_gt[2, k] = i
        s_bus_gt[2, k] = _compute_bus_power(v, i)
        I_branch_gt[2, k, 0], S_branch_gt[2, k, 0] = _compute_single_branch_flows(v, i)

    # Case 4) Zeroth-sequence current: I1 interpolates pos→zero; V0 fixed at rated pos-seq
    for k, alpha in enumerate(alphas[3]):
        V0_des = Vpos_hv
        I1_des = np.sqrt(1.0 - alpha**2) * I1_pos_inj + alpha * I1_zero_inj
        v, i = _solve_soft_vi(Y, V0_des, I1_des, turns_ratio, circuit_data[0]["element_type"], print_context=f"{circuit_tag} Case 4, alpha={alpha:.3f}")
        _, plot_alphas[3][k] = average_imbalance(np.asarray(i[1], dtype=complex)[None, :])
        V_gt[3, k] = v
        I_gt[3, k] = i
        s_bus_gt[3, k] = _compute_bus_power(v, i)
        I_branch_gt[3, k, 0], S_branch_gt[3, k, 0] = _compute_single_branch_flows(v, i)

    """Plot ground truth data"""
    # Plot voltage magnitude and phase for each phase for each bus (separate subplots by bus)
    # Plot current injection for each phase for each bus (separate subplots by bus)
    # Plot branch power and nodal injections for each phase for each bus/branch (separate subplots by bus/branch)

    # ---- 1) Voltage magnitude + angle (by bus) ----
    for s in range(NS):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
        for bus in range(2):
            # Magnitude
            ax = axes[bus, 0]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.abs(V_gt[s, :, bus, ph]),
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,
                )
            ax.set_title(f"Bus {bus} |V| — {case_names[s]}")
            ax.set_ylabel("Nodal Voltage (V)")
            ax.grid(True, **GRID_STYLE)
            if bus == 0:
                ax.legend(ncol=3, fontsize=8, loc='lower left')

            # Angle
            ax = axes[bus, 1]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.angle(V_gt[s, :, bus, ph], deg=True),
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,
                )
            ax.set_title(rf"Bus {bus} $\angle V$ — {case_names[s]}")
            ax.set_ylabel("Angle (deg)")
            ax.grid(True, **GRID_STYLE)
            ax.set_ylim(-180, 180)
            ax.set_yticks([-180, -120, -60, 0, 60, 120, 180])

        axes[-1, 0].set_xlabel("Imbalance (%)")
        axes[-1, 1].set_xlabel("Imbalance (%)")
        plt.tight_layout()
        save_figure(fig, output_folder / f"GT_voltage_mag_angle_case{s+1}")
        plt.close(fig)

    # ---- 2) Current injection magnitude + angle (by bus) ----
    for s in range(NS):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
        for bus in range(2):
            # Magnitude
            ax = axes[bus, 0]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.abs(I_gt[s, :, bus, ph]),
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,    
                )
            ax.set_title(f"Bus {bus} |I_inj| — {case_names[s]}")
            ax.set_ylabel("|I|")
            ax.grid(True, **GRID_STYLE)
            if bus == 0:
                ax.legend(ncol=3, fontsize=8, loc='lower left')
            _set_y_lim(ax)

            # Angle
            ax = axes[bus, 1]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.angle(I_gt[s, :, bus, ph], deg=True),
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,
                )
            ax.set_title(rf"Bus {bus} $\angle I_{{\mathrm{{inj}}}}$ — {case_names[s]}")
            ax.set_ylabel("Angle (deg)")
            ax.grid(True, **GRID_STYLE)
            ax.set_ylim(-180, 180)
            ax.set_yticks([-180, -120, -60, 0, 60, 120, 180])

        axes[-1, 0].set_xlabel("Imbalance (%)")
        axes[-1, 1].set_xlabel("Imbalance (%)")
        plt.tight_layout()
        save_figure(fig, output_folder / f"GT_current_mag_angle_case{s+1}")
        plt.close(fig)

    # ---- 3) Nodal injections + branch power (P,Q) ----
    # Per-phase (diagonal) complex powers
    S_bus_ph = np.diagonal(s_bus_gt, axis1=-2, axis2=-1)  # (NS, NI, 2, 3)
    S_branch_ph = np.diagonal(S_branch_gt, axis1=-2, axis2=-1)  # (NS, NI, 1, 3)

    for s in range(NS):
        fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
        row_titles = ["Bus 0 injection", "Bus 1 injection", "Branch 0→1 (sending-end)"]

        # Bus 0 and Bus 1
        for bus in [0, 1]:
            # P
            ax = axes[bus, 0]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.real(S_bus_ph[s, :, bus, ph]) * 1e-3,  # convert to kW
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,
                )
            ax.set_title(f"{row_titles[bus]}: P — {case_names[s]}")
            ax.set_ylabel("Branch Real Power (kW)")
            ax.grid(True, **GRID_STYLE)
            if bus == 0:
                ax.legend(ncol=3, fontsize=8, loc='lower left')

            # Q
            ax = axes[bus, 1]
            for ph, pk in enumerate(phase_keys):
                ax.plot(
                    plot_alphas[s],
                    np.imag(S_bus_ph[s, :, bus, ph]) * 1e-3,  # convert to kVar
                    color=phase_colors[pk],
                    linestyle="-",
                    linewidth=GT_LINEWIDTH,
                    marker="o",
                    label=f"{display_model_label('GT')} {phase_names[ph]}",
                    alpha=PLOT_ALPHA,
                )
            ax.set_title(f"{row_titles[bus]}: Q — {case_names[s]}")
            ax.set_ylabel("Branch Reactive Power (kVar)")
            ax.grid(True, **GRID_STYLE)

        # Branch 0->1
        # P
        ax = axes[2, 0]
        for ph, pk in enumerate(phase_keys):
            ax.plot(
                plot_alphas[s],
                np.real(S_branch_ph[s, :, 0, ph]) * 1e-3,  # convert to kW
                color=phase_colors[pk],
                linestyle="-",
                linewidth=GT_LINEWIDTH,
                marker="o",
                label=f"{display_model_label('GT')} {phase_names[ph]}",
                alpha=PLOT_ALPHA,
            )
        ax.set_title(f"{row_titles[2]}: P — {case_names[s]}")
        ax.set_ylabel("Branch Real Power (kW)")
        ax.grid(True, **GRID_STYLE)

        # Q
        ax = axes[2, 1]
        for ph, pk in enumerate(phase_keys):
            ax.plot(
                plot_alphas[s],
                np.imag(S_branch_ph[s, :, 0, ph]) * 1e-3,  # convert to kVar
                color=phase_colors[pk],
                linestyle="-",
                linewidth=GT_LINEWIDTH,
                marker="o",
                label=f"{display_model_label('GT')} {phase_names[ph]}",
                alpha=PLOT_ALPHA,
            )
        ax.set_title(f"{row_titles[2]}: Q — {case_names[s]}")
        ax.set_ylabel("Branch Reactive Power (kVar)")
        ax.grid(True, **GRID_STYLE)

        axes[-1, 0].set_xlabel("Imbalance (%)")
        axes[-1, 1].set_xlabel("Imbalance (%)")
        plt.tight_layout()
        save_figure(fig, output_folder / f"GT_power_PQ_case{s+1}")
        plt.close(fig)

    # Compute and plot quadratic line loss term z_jk l_jk z_jk^H
    z_jk = ldf.convert_series_impedance_3x3(circuit_data[0]["series_impedance"])
    z_jk = z_jk.reshape(1, 1, 3, 3)

    if circuit_data[0]["element_type"] == "line":
        i01 = I_gt[:, :, 0, :]  # (NS, NI, 3)
        l_jk = i01.reshape(NS, NI, 3, 1) @ np.conj(i01).reshape(NS, NI, 1, 3)  # (NS, NI, 3, 3)
        line_loss = z_jk @ l_jk @ np.conj(z_jk).swapaxes(-1, -2)  # (NS, NI, 3, 3)
    # Delta-wye: z carries the primary (delta) winding current, i01 = -I_1 / a_jk. With I = Y V
    # (bim.py: Y = GTI Y_YY GI for DY), a_jk V_1 = Gamma V_0 - z i01 (Gamma^T V_0 for DY_alt).
    # Gamma only maps the bus 0 voltages onto the winding, which the models' A_j already does,
    # so the term the models drop from v_1 needs no Gamma: it is z l z^H / a_jk^2.
    elif circuit_data[0]["element_type"] in ["DY", "DY_alt"]:
        a_jk = circuit_data[0]["turns_ratio"]
        i01 = -I_gt[:, :, 1, :] / a_jk  # (NS, NI, 3)
        l_jk = i01.reshape(NS, NI, 3, 1) @ np.conj(i01).reshape(NS, NI, 1, 3)  # (NS, NI, 3, 3)
        line_loss = z_jk @ l_jk @ np.conj(z_jk).swapaxes(-1, -2) / (a_jk ** 2) # (NS, NI, 3, 3)
    else:
        # The term is derived above for lines and delta-wye transformers only. For any other
        # connection (YD_tr10 in circuit_tags) it is left at zero, so the "corrected" plots
        # below show its model voltages uncorrected.
        print(f"{circuit_tag}: no |z l z^H| term for {circuit_data[0]['element_type']}; "
              "its corrected-voltage plots are uncorrected")
        line_loss = np.zeros((NS, NI, 3, 3), dtype=complex)
    line_loss_diag = np.real(np.diagonal(line_loss, axis1=-2, axis2=-1))  # (NS, NI, 3)

    # Plot the line loss for the only branch.
    fig, axes = plt.subplots(NS, 1, figsize=(7, 2.6 * NS), sharex=True)
    if NS == 1:
        axes = [axes]
    for s in range(NS):
        ax = axes[s]
        for ph, pk in enumerate(phase_keys):
            ax.plot(
                plot_alphas[s],
                line_loss_diag[s, :, ph],
                color=phase_colors[pk],
                marker="o",
                linestyle="-",
                linewidth=MODEL_LINEWIDTH,
                label=f"{display_model_label('GT')} {phase_names[ph]}",
                alpha=PLOT_ALPHA,
            )
        ax.set_title(f"Quadratic line-loss diag (branch 0→1) — {case_names[s]}")
        ax.set_ylabel(r"$\Re(\mathrm{diag}(Z L Z^{H}))$")
        ax.grid(True, **GRID_STYLE)
        ax.legend(loc='lower left')
    axes[-1].set_xlabel("Imbalance (%)")
    plt.tight_layout()
    save_figure(fig, output_folder / "line_loss")
    plt.close(fig)

    """Compute model simulation results"""
    model_results = {}

    v_gt = V_gt[:, :, :, :, None] @ V_gt[:, :, :, None, :].conj()
    v_mag_diag = np.diagonal(v_gt, axis1=-2, axis2=-1).real  # (NS, NI, N+1, 3)

    S_branch_gt_diag = np.diagonal(S_branch_gt, axis1=-2, axis2=-1)  # (NS, NI, N, 3)

    # (kept as-is; BIM is not used for model-vs-GT plots below)
    model_results["BIM"] = {"v_squared": v_mag_diag[:, :, 0, :], "S_branch": S_branch_gt_diag[:, :, 0, :]}

    # 3pLDF full complex model
    v0_gt = v_gt[:, :, 0, :, :]  # (NS, NI, 3, 3)
    s_h_bus_gt = np.conj(s_bus_gt.swapaxes(3, 4))
    v_3pldf = C_0[None, None, :, :] @ ldf.vectorize(v0_gt)[:, :, :, None] + (
        Z[None, None, :, :] @ ldf.vectorize(s_bus_gt[:, :, 1, :, :])[:, :, :, None]
        + Z_H[None, None, :, :] @ ldf.vectorize(s_h_bus_gt[:, :, 1, :, :])[:, :, :, None]
    )
    v_mag_3pldf = ldf.vec_diag(v_3pldf.squeeze())
    assert (np.abs(v_mag_3pldf.imag) <= 1e-3).all()
    v_mag_3pldf = v_mag_3pldf.real  # (NS, NI, 3)

    S_branch_3pldf = C_S[None, None, :, :] @ ldf.vectorize(s_bus_gt[:, :, 1, :, :])[:, :, :, None]
    S_diag_branch_3pldf = ldf.vec_diag(S_branch_3pldf.squeeze())  # (NS, NI, 3)
    model_results["3pLDF"] = {"v_squared": v_mag_3pldf.squeeze(), "S_branch": S_diag_branch_3pldf}

    # 3pLDF real model
    v0_mag = np.abs(V_gt[:, :, :, :, None]) @ np.abs(V_gt[:, :, :, None, :])
    v0_ref = v0_mag[:, :, 0, :, :] * ldf.gamma[None, None, :, :]
    s_inj_gt_diag = np.diagonal(s_bus_gt[:, :, 1, :, :], axis1=-2, axis2=-1)  # (NS, NI, 3)

    v_mag_3pldf_real = C_0_real[None, None, :, :] @ ldf.vectorize(v0_ref)[:, :, :, None] + (
        R_real[None, None, :, :] @ s_inj_gt_diag.real[:, :, :, None]
        + X_real[None, None, :, :] @ s_inj_gt_diag.imag[:, :, :, None]
    )
    assert (np.abs(v_mag_3pldf_real.imag) <= 1e-3).all()
    v_mag_3pldf_real = v_mag_3pldf_real.real  # (NS, NI, 3)
    S_diag_branch_3pldf_real = (C_S_real[None, None, :, :] @ s_inj_gt_diag[:, :, :, None]).squeeze()  # (NS, NI, 3)
    model_results["3pLDF_real"] = {"v_squared": v_mag_3pldf_real.squeeze(), "S_branch": S_diag_branch_3pldf_real}

    # 3pLDF HXU model
    v_mag_3pldf_hxu = C_0_hxu[None, None, :, :] @ v_mag_diag[:, :, 0, :, None] + (
        R_hxu[None, None, :, :] @ s_inj_gt_diag.real[:, :, :, None]
        + X_hxu[None, None, :, :] @ s_inj_gt_diag.imag[:, :, :, None]
    )
    S_diag_branch_3pldf_hxu = (C_S_hxu[None, None, :, :] @ s_inj_gt_diag[:, :, :, None]).squeeze()  # (NS, NI, 3)
    model_results["3pLDF_hxu"] = {"v_squared": v_mag_3pldf_hxu.squeeze(), "S_branch": S_diag_branch_3pldf_hxu}

    # 1pLDF
    # Mean voltage magnitude over the three phases, squared (v_mag_diag holds |V|^2)
    v_mag_diag_1p = np.sqrt(v_mag_diag).mean(axis=-1) ** 2  # (NS, NI, N+1)
    s_inj_gt_diag_1p = s_inj_gt_diag.mean(axis=-1, keepdims=True)  # (NS, NI, 1)
    v_mag_1pldf = C_0_1p[None, None, :] * v_mag_diag_1p[:, :, 0, None] + 2 * (
        R_1p[None, None, :, :] @ s_inj_gt_diag_1p.real[:, :, :, None]
        + X_1p[None, None, :, :] @ s_inj_gt_diag_1p.imag[:, :, :, None]
    )[:, :, :, 0]  # (NS, NI, N=1)
    S_diag_branch_1pldf = (C_S_1p[None, None, :, :] @ s_inj_gt_diag_1p[:, :, :, None])[:, :, :, 0]  # (NS, NI, N=1)
    model_results["1pLDF"] = {"v_squared": v_mag_1pldf, "S_branch": S_diag_branch_1pldf}

    # Test the linear constraint holds for 3pldf simulation result
    C_T, D_z, D_z_H, C_inv, C_inv_internal, node_list, edge_list = \
        ldf.three_phase_lindistflow_linear_constraint(circuit_data, node_list=node_list)
    v_concat = np.concatenate([ldf.vectorize(v0_gt)[..., None], v_3pldf], axis=2)
    residual = C_T[None, None, ...] @ v_concat - (
        D_z[None, None, ...] @ C_inv_internal @ ldf.vectorize(s_bus_gt[:, :, 1, :, :])[:, :, :, None] + 
        D_z_H[None, None, ...] @ C_inv_internal @ ldf.vectorize(s_h_bus_gt[:, :, 1, :, :])[:, :, :, None]
    )
    max_residual = np.abs(residual).max()
    if circuit_data[0]["element_type"] != "YD":
        assert max_residual <= 1e0, f"3pLDF linear constraint violated: max residual {max_residual:.3e}"

    """
    Plot simulation results and compute simulation error for each model
    """
    # sqrt the voltage magnitude to get |V| from |V|^2
    for name in model_results:
        model_results[name]["v_mag"] = np.sqrt(model_results[name]["v_squared"])

    # Ground truth references (BUS 1!)
    v_mag_gt_bus1 = np.sqrt(v_mag_diag[:, :, 1, :])  # (NS, NI, 3)
    S_gt_branch_ph = S_branch_gt_diag[:, :, 0, :]  # (NS, NI, 3)

    # Model selection (optional compare-one)
    models_to_plot = list(model_results.keys())
    if COMPARE_ONE_MODEL is not None:
        assert COMPARE_ONE_MODEL in model_results, f"Unknown model: {COMPARE_ONE_MODEL}"
        models_to_plot = ["BIM", COMPARE_ONE_MODEL] if "BIM" in model_results else [COMPARE_ONE_MODEL]
    if not PLOT_3PLDF_REAL:
        models_to_plot = [name for name in models_to_plot if name != "3pLDF_real"]
    if COMPARE_ONE_MODEL == "3pLDF_real" and not PLOT_3PLDF_REAL:
        raise ValueError("COMPARE_ONE_MODEL is set to 3pLDF_real, but PLOT_3PLDF_REAL is disabled.")

    def per_model(values_of):
        """{model name: values_of(name)} for the plotted models, in legend order."""
        return {name: values_of(name) for name in models_to_plot if name != "BIM"}

    for s in range(NS):
        # ---- Voltage magnitude at BUS 1 ----
        plot_against_ground_truth(
            plot_alphas[s], v_mag_gt_bus1[s],
            per_model(lambda name: np.asarray(model_results[name]["v_mag"]).squeeze()[s]),
            "Nodal Voltage (V)", f"{circuit_tag}: Bus1 voltage magnitude — {case_names[s]}",
            output_folder / f"bus1_voltage_case{s+1}",
        )
        # ---- Branch power (P and Q), in kW and kVar ----
        # ("Branch" is left out of the y labels, which would otherwise be longer than the axes.)
        plot_against_ground_truth(
            plot_alphas[s], np.real(S_gt_branch_ph[s]) * 1e-3,
            per_model(lambda name: np.real(np.asarray(model_results[name]["S_branch"]).squeeze()[s]) * 1e-3),
            "Real Power (kW)", f"{circuit_tag}: Branch real power — {case_names[s]}",
            output_folder / f"branch_P_case{s+1}",
        )
        plot_against_ground_truth(
            plot_alphas[s], np.imag(S_gt_branch_ph[s]) * 1e-3,
            per_model(lambda name: np.imag(np.asarray(model_results[name]["S_branch"]).squeeze()[s]) * 1e-3),
            "Reactive Power (kVar)", f"{circuit_tag}: Branch reactive power — {case_names[s]}",
            output_folder / f"branch_Q_case{s+1}",
        )

    # ---- Simulation error plots ----
    for s in range(NS):
        # Voltage error
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for name in models_to_plot:
            if name in {"BIM"}:
                continue
            if OMIT_SINGLE_PHASE and (name in single_phase_models):
                continue
            v_model = model_results[name]["v_mag"]
            if name in single_phase_models:
                model_arr = np.asarray(v_model).squeeze()[s, :]
                gt_arr = v_mag_gt_bus1[s]
            else:
                model_arr = v_model[s]
                gt_arr = v_mag_gt_bus1[s]
            v_err = mean_error(model_arr, gt_arr, percent=PERCENT_ERROR)
            if s == 2 and name == "3pLDF_hxu":
                pass
            ax.plot(
                plot_alphas[s], v_err, label=display_model_label(name),
                color=model_color[name], linewidth=MODEL_LINEWIDTH,
            )
        ax.set_title(f"{circuit_tag}: Voltage magnitude error — {case_names[s]}")
        ax.set_xlabel("Imbalance (%)")
        ax.set_ylabel("Mean Voltage Error (%)" if PERCENT_ERROR else "Mean |Δv|")
        ax.grid(True, **GRID_STYLE)
        ax.legend(loc='lower left')
        _set_y_lim(ax)
        _disable_sci_offset(ax)
        fig.tight_layout()
        save_figure(fig, output_folder / f"v_error_case{s+1}")
        plt.close()

        # Real power error
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for name in models_to_plot:
            if name in {"BIM"}:
                continue
            if OMIT_SINGLE_PHASE and (name in single_phase_models):
                continue
            S_model = model_results[name]["S_branch"]
            if name in single_phase_models:
                model_arr = np.real(np.asarray(S_model).squeeze()[s, :])
                gt_arr = np.real(S_gt_branch_ph[s])
            else:
                model_arr = np.real(S_model[s])
                gt_arr = np.real(S_gt_branch_ph[s])
            P_err = mean_error(model_arr, gt_arr, percent=PERCENT_ERROR)
            ax.plot(
                plot_alphas[s], P_err, label=display_model_label(name),
                color=model_color[name], linewidth=MODEL_LINEWIDTH,
            )
        ax.set_title(f"{circuit_tag}: Branch real power error — {case_names[s]}")
        ax.set_xlabel("Imbalance (%)")
        ax.set_ylabel("Mean Real Power Error (%)" if PERCENT_ERROR else "Mean |ΔP|")
        ax.grid(True, **GRID_STYLE)
        ax.legend(loc='lower left')
        _set_y_lim(ax)
        _disable_sci_offset(ax)
        fig.tight_layout()
        save_figure(fig, output_folder / f"P_error_case{s+1}")
        plt.close()

        # Reactive power error
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for name in models_to_plot:
            if name in {"BIM"}:
                continue
            if OMIT_SINGLE_PHASE and (name in single_phase_models):
                continue
            S_model = model_results[name]["S_branch"]
            if name in single_phase_models:
                model_arr = np.imag(np.asarray(S_model).squeeze()[s, :])
                gt_arr = np.imag(S_gt_branch_ph[s])
            else:
                model_arr = np.imag(S_model[s])
                gt_arr = np.imag(S_gt_branch_ph[s])
            Q_err = mean_error(model_arr, gt_arr, percent=PERCENT_ERROR)
            ax.plot(
                plot_alphas[s], Q_err, label=display_model_label(name),
                color=model_color[name], linewidth=MODEL_LINEWIDTH,
            )
        ax.set_title(f"{circuit_tag}: Branch reactive power error — {case_names[s]}")
        ax.set_xlabel("Imbalance (%)")
        ax.set_ylabel("Mean Reactive Power Error (%)" if PERCENT_ERROR else "Mean |ΔQ|")
        ax.grid(True, **GRID_STYLE)
        ax.legend(loc='lower left')
        _set_y_lim(ax)
        _disable_sci_offset(ax)
        fig.tight_layout()
        save_figure(fig, output_folder / f"Q_error_case{s+1}")
        plt.close()

    """
    Correcting for the quadratic line loss term.
    """
    # The linear models are driven by the bus 1 injection s_1 and drop the quadratic term. For a
    # line, the sending-end flow is S_01 = -s_1 + z l, so v_1 = v_0 + s_1 z^H + z s_1^H - z l z^H
    # exactly: the models overestimate v_1 by diag(z l z^H) (over a_jk^2 for a delta-wye
    # transformer). That is subtracted from each model's voltage, which is then compared again.
    # Skip the BIM model (ground truth already).
    line_loss_add = np.abs(line_loss_diag)  # (NS, NI, 3)
    line_loss_add_1p = line_loss_add.mean(axis=-1)  # (NS, NI)

    # Corrected voltage plots
    for s in range(NS):
        def corrected_voltage(name):
            v_model = model_results[name]["v_squared"]
            if name in single_phase_models:
                return np.sqrt(v_model.squeeze() - line_loss_add_1p)[s]
            return np.sqrt(v_model - line_loss_add)[s]

        plot_against_ground_truth(
            plot_alphas[s], v_mag_gt_bus1[s], per_model(corrected_voltage), "Nodal Voltage (V)",
            rf"{circuit_tag}: Bus1 voltage (corrected w/ $|z l z^H|$) — {case_names[s]}",
            output_folder / f"bus1_v_corrected_case{s+1}",
        )

    # Corrected voltage error plots
    for s in range(NS):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for name in models_to_plot:
            if name in {"BIM"}:
                continue
            if OMIT_SINGLE_PHASE and (name in single_phase_models):
                continue
            v_model = model_results[name]["v_squared"].squeeze()
            if name in single_phase_models:
                v_model_1p = v_model.squeeze()[s, :]
                v_corr_1p = np.sqrt(v_model_1p - line_loss_add_1p[s, :])[:, None]
                model_arr = v_corr_1p
                gt_arr = v_mag_gt_bus1[s]
            else:
                v_corr = np.sqrt(v_model - line_loss_add)
                model_arr = v_corr[s]
                gt_arr = v_mag_gt_bus1[s]
            v_err = mean_error(model_arr, gt_arr, percent=PERCENT_ERROR)
            ax.plot(
                plot_alphas[s],
                v_err,
                label=f"{display_model_label(name)}",
                color=model_color[name], linewidth=MODEL_LINEWIDTH,
            )
        ax.set_title(rf"{circuit_tag}: Voltage error after subtracting $|z l z^H|$ — {case_names[s]}")
        ax.set_xlabel("Imbalance (%)")
        ax.set_ylabel("Mean Voltage Error (%)" if PERCENT_ERROR else "Mean |Δv|")
        ax.grid(True, **GRID_STYLE)
        ax.legend()
        _set_y_lim(ax)
        _disable_sci_offset(ax)
        fig.tight_layout()
        save_figure(fig, output_folder / f"v_error_corrected_case{s+1}")
        plt.close()