"""Sweep the phase imbalance of the load injections and plot each model's error against it.

Each feeder's load profile is skewed by phase with the same `phase_weights` knob used in
dss_experiments.py, moving along

    phase_weights = 1 + skew * PHASE_WEIGHT_DIRECTION,    skew in SWEEP_SCALES.

skew is the s of the paper's Fig. 4 text and of the printed "s=" progress lines; the code avoids
the bare name s, which the paper uses for nodal power (s_j).

The direction sums to zero, so on the balanced feeders (equal load on every phase) the total
load of the profile stays fixed and only its split across the phases changes. skew = 1 gives
[2.0, 0.6, 0.4], the skew of the high-imbalance rows in dss_experiments.py. Every sweep point is
evaluated by dss_experiments.run_experiments, so the ground truth, the models and the
voltage error match the paper tables, conventions included: the load profile comes from
build_imbalanced_load_profile, and the single-phase model is fed the per-phase average
injection and scored against every phase.

x axis: the current-weighted average, over the non-root buses, of the share of each bus's
injection current that is not positive sequence (average_imbalance). Unlike the "over all
buses" figure run_experiments prints, it excludes the root.

Branch power error: like the paper tables, zero-flow branches are left out by default (see
run_experiments and experiments/README.md); set EXCLUDE_ZERO_FLOW_BRANCHES = False to average
over every branch, as the original tables did (those averages are rounding noise).
"""
import contextlib
import copy
import csv
import io
import pathlib
import sys
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

file = pathlib.Path(__file__).resolve()
sys.path.append(str(file.parents[1]))
from experiments.dss_experiments import run_experiments
from three_phase_lindistflow import PowerFlowDivergedError, load_dss_feeder
from experiments.plot_style import (
    COLOR_GAN, COLOR_OURS, COLOR_OURS_REAL, COLOR_SINGLE_PHASE, FIGSIZE, GRID_STYLE, MODEL_LINEWIDTH,
    PAPER_RC,
)

FEEDERS = [
    # (feeder directory, feeder root bus, load scale). The IEEE 13- and 34-bus loads are scaled
    # so that the lowest bus-phase voltage is 0.92 pu at skew = 0 (their regulators and capacitors
    # are not modeled; see run_experiments' load_scale).
    ("data/34Bus-DY-balanced", "sourcebus", 0.185),
    ("data/IEEE_123_Bus-DY-balanced", "150", 1.0),
    # The unbalanced variants carry many single-phase loads, each maximally unbalanced on
    # its own, which compresses the injection imbalance along the sweep there.
    # Set IMBALANCE_METRIC = "branch" if you enable them.
    # ("data/34Bus-DY", "sourcebus", 0.205),
    # ("data/IEEE_123_Bus-DY", "150", 1.0),
    # ("data/13Bus-DY", "sourcebus", 0.905),
]
PHASE_WEIGHT_DIRECTION = np.array([1.0, -0.4, -0.6])
# Phase C's weight reaches zero at skew = 1 / 0.6; stop just short of it.
SWEEP_SCALES = np.linspace(0.0, 1.6, 17)
# x axis: "injection" is the weighted imbalance of the non-root nodal current injections;
# "branch" is the weighted imbalance of the branch currents (the column of the paper tables).
IMBALANCE_METRIC = "injection"
EXCLUDE_ZERO_FLOW_BRANCHES = True
# The default budget of run_experiments (50) is too small near the heavily-loaded end.
MAX_ITER = 500
LOG_Y = True
LEGEND_HEADROOM = 0.3
VERBOSE = False  # print the full run_experiments report for every sweep point

output_folder = pathlib.Path("temp/imbalance_sweep")

# (run_experiments key, label, color). Labels follow 2_bus_ablation.py and colors plot_style.py.
# Every model is recorded in results.csv; the real-valued variant of ours is not plotted unless
# PLOT_3PLDF_REAL is set.
MODELS = [
    ("complex", r"3$\phi$ (ours)", COLOR_OURS),
    ("3p", r"3$\phi$ (ours, real)", COLOR_OURS_REAL),
    ("hxu", r"3$\phi$ (Gan et al.)", COLOR_GAN),
    ("1p", r"1$\phi$ (Baran & Wu)", COLOR_SINGLE_PHASE),
]
PLOT_3PLDF_REAL = False

IMBALANCE_LABELS = {
    "injection": "Injection Current Imbalance (%)",
    "branch": "Branch Current Imbalance (%)",
}


def save_figure(fig, output_path, dpi=300):
    """Save a PNG with titles and a title-less PDF for the paper."""
    output_path = pathlib.Path(output_path)
    fig.savefig(output_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    axes = fig.get_axes()
    titles = [ax.get_title() for ax in axes]
    for ax in axes:
        ax.set_title("")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    for ax, t in zip(axes, titles):
        ax.set_title(t)


def sweep_feeder(feeder, root, load_scale):
    """Evaluate every model at each sweep point; return (rows, skipped)."""
    with contextlib.redirect_stdout(io.StringIO()):
        dss_data, circuit_data = load_dss_feeder(feeder, feeder_root=root)

    rows, skipped = [], []
    for skew in SWEEP_SCALES:
        phase_weights = 1.0 + skew * PHASE_WEIGHT_DIRECTION
        quiet = contextlib.nullcontext() if VERBOSE else contextlib.redirect_stdout(io.StringIO())
        try:
            with warnings.catch_warnings(record=True) as caught, quiet:
                warnings.simplefilter("always")
                # run_experiments mutates dss_data, so every point gets a fresh copy.
                result = run_experiments(circuit_data, copy.deepcopy(dss_data), phase_weights, max_iter=MAX_ITER,
                                         load_scale=load_scale,
                                         exclude_zero_flow_branches=EXCLUDE_ZERO_FLOW_BRANCHES)
        except (RuntimeError, PowerFlowDivergedError, np.linalg.LinAlgError) as exc:
            # No ground truth at this point (power flow or BIM solve failed); anything else is a bug.
            skipped.append((skew, f"{type(exc).__name__}: {exc}"))
            print(f"  s={skew:.2f} w={np.round(phase_weights, 2)}  SKIPPED ({skipped[-1][1]})")
            continue

        row = {
            "scale": skew,
            "weight_a": phase_weights[0],
            "weight_b": phase_weights[1],
            "weight_c": phase_weights[2],
            "load_scale": load_scale,
            "injection_imbalance_pct": result["injection_imbalance_pct"],
            "branch_imbalance_pct": result["branch_imbalance_pct"],
        }
        for key, *_ in MODELS:
            row[f"{key}_v_mean_pct"], row[f"{key}_v_max_pct"] = result["voltage_error_pct"][key]
            row[f"{key}_branch_mean_pct"], row[f"{key}_branch_max_pct"] = result["branch_error_pct"][key]
        row["excluded_branches"] = " ".join(result["excluded_branches"])
        row["warnings"] = "; ".join(sorted({str(w.message) for w in caught}))
        rows.append(row)

        v_errors = "  ".join(f"{key}={row[f'{key}_v_mean_pct']:.3f}" for key, *_ in MODELS)
        flag = "  [solver warning]" if row["warnings"] else ""
        print(f"  s={skew:.2f} w={np.round(phase_weights, 2)}  "
              f"imbalance inj={row['injection_imbalance_pct']:.1f}% branch={row['branch_imbalance_pct']:.1f}%  "
              f"V err % {v_errors}{flag}")
    return rows, skipped


def plot_errors(rows, error_key, ylabel, title, output_path):
    """Plot the mean percent error of every model against the measured imbalance."""
    x = np.array([row[f"{IMBALANCE_METRIC}_imbalance_pct"] for row in rows])
    order = np.argsort(x)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for key, label, color in MODELS:
            if key == "3p" and not PLOT_3PLDF_REAL:
                continue
            y = np.array([row[f"{key}_{error_key}_mean_pct"] for row in rows])
            ax.plot(x[order], y[order], label=label, color=color, linewidth=MODEL_LINEWIDTH)
        if LOG_Y:
            ax.set_yscale("log")
            # 1-2-5 ticks: some panels span less than two decades.
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title)
        ax.set_xlabel(IMBALANCE_LABELS[IMBALANCE_METRIC])
        ax.set_ylabel(ylabel)
        ax.grid(True, **GRID_STYLE)
        # The legend sits in the upper left, above the steep start of the curves; the y range is
        # extended upward (by LEGEND_HEADROOM of its height, in log units) to make room for it.
        bottom, top = ax.get_ylim()
        if LOG_Y:
            ax.set_ylim(bottom, top * (top / bottom) ** LEGEND_HEADROOM)
        else:
            ax.set_ylim(bottom, top + LEGEND_HEADROOM * (top - bottom))
        ax.legend(loc="upper left", ncol=1, handlelength=1.2, handletextpad=0.4, labelspacing=0.25,
                  borderpad=0.3, borderaxespad=0.3)
        fig.tight_layout()
        save_figure(fig, output_path)
        plt.close(fig)


def write_csv(rows, output_path):
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert np.all(1.0 + SWEEP_SCALES[:, None] * PHASE_WEIGHT_DIRECTION >= 0), "phase weights must stay non-negative"
    for feeder, root, load_scale in FEEDERS:
        tag = pathlib.Path(feeder).name
        print("=" * 80)
        print(f"Sweeping phase imbalance on {feeder} (direction {PHASE_WEIGHT_DIRECTION}, load scale {load_scale})")
        rows, skipped = sweep_feeder(feeder, root, load_scale)
        if skipped:
            print(f"  {len(skipped)}/{len(SWEEP_SCALES)} sweep points skipped: s = "
                  + ", ".join(f"{skew:.2f}" for skew, _ in skipped))
        if not rows:
            print("  No sweep point succeeded; nothing to plot.")
            continue

        feeder_folder = output_folder / tag
        feeder_folder.mkdir(parents=True, exist_ok=True)
        write_csv(rows, feeder_folder / "results.csv")
        # The errors are means over the buses and branches (the paper caption says so); "Mean" is left
        # out of the axis labels, which would otherwise be longer than the axes.
        plot_errors(rows, "v", "Voltage Error (%)",
                    f"{tag}: voltage magnitude error vs. imbalance", feeder_folder / "v_error")
        plot_errors(rows, "branch", "Branch Power Error (%)",
                    f"{tag}: branch power error vs. imbalance", feeder_folder / "branch_error")
        print(f"  Wrote {feeder_folder}/{{results.csv,v_error.png/pdf,branch_error.png/pdf}}")


if __name__ == "__main__":
    main()
