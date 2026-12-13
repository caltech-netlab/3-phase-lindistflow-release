"""Run DSS experiments: load a DSS feeder, compute BIM ground truth, and compare LDF models.

By default the branch power errors leave out zero-flow branches (see run_experiments);
pass --include-zero-flow-branches to average over every branch, as the original paper
tables did. Those averages are dominated by rounding noise in the zero-flow branches'
ground truth, so they change with the BLAS/LAPACK build and thread count and do not
reproduce the original numbers.
"""
import argparse
import importlib
from pathlib import Path
import re
import sys
from altdss import altdss

import numpy as np


np.set_printoptions(precision=2, linewidth=150)
# np.set_printoptions(suppress=True)

# A branch whose ground-truth flow sum_phase |S| is below this fraction of the largest branch
# flow counts as zero-flow. On the paper feeders the zero-flow branches carry <= 2e-8 of the
# head flow, while the lightest loaded branch carries ~7e-4 (l26 of the scaled, skewed 34-bus
# feeder), so the threshold sits well inside the gap.
ZERO_FLOW_BRANCH_FRACTION = 1e-6


def mark_below_resolution(latex_row):
    """Write table entries that round to 0.00 as "<0.01" (leaving e.g. 20.00 alone)."""
    return re.sub(r"(?<![\d.])0\.00(?!\d)", "$<$0.01", latex_row)


script_path = Path(__file__).resolve()
sys.path.append(str(script_path.parents[1]))

DataLoader = importlib.import_module("three_phase_lindistflow").DataLoader
determine_valid_phases = importlib.import_module("three_phase_lindistflow").determine_valid_phases
ldf = importlib.import_module("three_phase_lindistflow")
solve_power_flow = importlib.import_module("three_phase_lindistflow").solve_power_flow
from three_phase_lindistflow import (
    average_imbalance,
    average_zero_sequence_component,
    build_imbalanced_load_profile,
    load_dss_feeder,
    remove_zero_sequence_load_current,
)
from experiments.private_feeders import FEEDER_PREPARATION, PRIVATE_FEEDERS, private_feeder_rows


def _print_bim_diagnostics(norm_res_I, pct_I, root_current_norm, mag_diff_pct):
    """Nicely print BIM ground-truth diagnostic statistics."""
    lines = [
        "BIM solve residuals:",
        "Current mismatch:",
        f"  ||I_nonroot - I_target_nonroot|| = {norm_res_I:.3e} ({pct_I:.4f}% of ||i_target_nonroot||)",
        f"  ||I_root|| = {root_current_norm:.3e}",
        "",
        "Voltage magnitude differences (non-root nodes):",
        f"  Mean percent difference |V_nodal| - |V_nominal|: {mag_diff_pct:.4f}%",
        "",
    ]
    print("\n".join(lines))


def _print_balance_stats(V_nodal, I_nodal, I_branch):
    """Print overall imbalance and zero-sequence summaries."""
    avg_v_imbalance, avg_v_imbalance_pct = average_imbalance(V_nodal)
    v_root_imbalance, v_root_imbalance_pct = average_imbalance(V_nodal[0:1])
    avg_i_imbalance, avg_i_imbalance_pct = average_imbalance(I_nodal, normalize=True)
    avg_v_zero, avg_v_zero_pct = average_zero_sequence_component(V_nodal)
    avg_i_zero, avg_i_zero_pct = average_zero_sequence_component(I_nodal, normalize=True)
    lines = [
        "Summary imbalance metrics:",
        f"  Average nodal voltage imbalance for root node: {v_root_imbalance:.6e} V ({v_root_imbalance_pct:.4f}% of root voltage norm)",
        f"  Average nodal voltage imbalance over all buses: {avg_v_imbalance:.6e} V ({avg_v_imbalance_pct:.4f}% of each bus voltage norm on average)",
        f"  Average zero-sequence nodal voltage: {avg_v_zero:.6e} V ({avg_v_zero_pct:.4f}% of each bus voltage norm on average)",
        f"  Average (weighted) nodal current imbalance over all buses: {avg_i_imbalance:.6e} A ({avg_i_imbalance_pct:.4f}% of each bus current norm on average)",
        f"  Average (weighted) zero-sequence nodal current: {avg_i_zero:.6e} A ({avg_i_zero_pct:.4f}% of each bus current norm on average)",
    ]
    print("\n".join(lines))

    """Print summary statistics on branch flow unbalance."""
    avg_imbalance, avg_imbalance_pct = average_imbalance(I_branch, normalize=True)
    avg_zero_seq, avg_zero_seq_pct = average_zero_sequence_component(I_branch, normalize=True)
    lines = [
        "Branch flow imbalance metrics:",
        f"  Average branch current imbalance: {avg_imbalance:.6e} A ({avg_imbalance_pct:.4f}% of each branch 'from' current norm on average)",
        f"  Average branch zero-sequence current component: {avg_zero_seq:.6e} A ({avg_zero_seq_pct:.4f}% of each branch 'from' current norm on average)",
    ]
    print("\n".join(lines))


def _print_power_mismatch_stats(p_phase_w_ref_nonroot, q_phase_var_ref_nonroot, p_phase_w, q_phase_var):
    """Print power mismatch and zero-reference summaries."""
    p_ref_abs = np.abs(p_phase_w_ref_nonroot)
    q_ref_abs = np.abs(q_phase_var_ref_nonroot)
    p_mask = p_ref_abs > 1e-12
    q_mask = q_ref_abs > 1e-12
    p_mismatch_pct = 100.0 * np.mean(np.abs(p_phase_w[p_mask] - p_phase_w_ref_nonroot[p_mask]) / p_ref_abs[p_mask]) if np.any(p_mask) else float("nan")
    q_mismatch_pct = 100.0 * np.mean(np.abs(q_phase_var[q_mask] - q_phase_var_ref_nonroot[q_mask]) / q_ref_abs[q_mask]) if np.any(q_mask) else float("nan")
    p_zero_mean_abs = float(np.mean(p_ref_abs[~p_mask])) if np.any(~p_mask) else 0.0
    q_zero_mean_abs = float(np.mean(q_ref_abs[~q_mask])) if np.any(~q_mask) else 0.0
    p_total = p_phase_w_ref_nonroot.size
    p_count = np.count_nonzero(p_mask)
    q_total = q_phase_var_ref_nonroot.size
    q_count = np.count_nonzero(q_mask)
    lines = [
        "Power mismatch vs reference:",
        f"  Phase active power mismatch: {p_mismatch_pct:.4f}% ({p_count}/{p_total} populated entries)",
        f"  Phase reactive power mismatch: {q_mismatch_pct:.4f}% ({q_count}/{q_total} populated entries)",
        f"  Average absolute active power on zero-reference entries: {p_zero_mean_abs:.6e}",
        f"  Average absolute reactive power on zero-reference entries: {q_zero_mean_abs:.6e}",
    ]
    print("\n".join(lines))


def _reshape_timeseries_phasors(values, expected_shape, name):
    """Normalize phasor inputs to either (N, 3) or (T, N, 3)."""
    array = np.asarray(values, dtype=complex)
    if array.ndim == 1 and array.size == int(np.prod(expected_shape)):
        array = array.reshape(expected_shape)
    elif array.ndim == 2 and array.shape == expected_shape:
        pass
    elif array.ndim == 2 and array.shape[1] == int(np.prod(expected_shape)):
        array = array.reshape(array.shape[0], *expected_shape)
    elif array.ndim == 3 and array.shape[1:] == expected_shape:
        pass
    else:
        raise ValueError(f"{name} shape {array.shape} does not match expected snapshot {expected_shape} or timeseries variants")
    return array


def _normalize_mask(mask, reference_shape, name, values=None):
    """Normalize boolean masks to snapshot or timeseries shapes."""
    if mask is None:
        if values is None:
            return None
        array = np.asarray(values)
        if np.iscomplexobj(array):
            return np.isfinite(array.real) & np.isfinite(array.imag)
        return np.isfinite(array)

    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.ndim == 1 and mask_array.size == int(np.prod(reference_shape)):
        mask_array = mask_array.reshape(reference_shape)
    elif mask_array.ndim == 2 and mask_array.shape == reference_shape:
        pass
    elif mask_array.ndim == 3 and mask_array.shape[1:] == reference_shape:
        pass
    else:
        raise ValueError(f"{name} shape {mask_array.shape} does not match expected snapshot {reference_shape} or timeseries variants")
    return mask_array


def run_opendss_solve(dss_data, node_list, circuit_data):
    """
    DEPRECATED. No longer used.
    Apply the mutated loads into the active AltDSS instance, solve, and
    return per-node complex voltage phasors shaped (N,3).

    When circuit_data is available, reconstruct the nodal current vector with
    the same BIM admittance matrix used elsewhere in the script so the returned
    I and V are self-consistent for the check I = YV.
    """
    # Apply modified load totals (if present) to the compiled AltDSS circuit
    for load_name, load in dss_data.get('loads', {}).items():
        altdss.Load[load_name].kW = float(load.get('kw', 0.0))
        altdss.Load[load_name].kvar = float(load.get('kvar', 0.0))

    # Run a snapshot solve
    solve_exc = None
    try:
        altdss.Solution.Solve()
    except Exception:
        try:
            altdss("Solve")
        except Exception as exc:
            solve_exc = exc
    if solve_exc is not None:
        raise RuntimeError("OpenDSS solve failed") from solve_exc
    # If the solve completed without throwing, still verify the engine reports success.
    try:
        err_number = int(getattr(altdss.Error, "Number", 0))
    except Exception as exc:
        raise RuntimeError("OpenDSS solve failed") from exc
    if err_number != 0:
        err_desc = getattr(altdss.Error, "Description", "unknown error")
        raise RuntimeError(f"OpenDSS solve failed: {err_desc}")

    # Build opendss voltage array in the same node_list order
    V_opendss = np.zeros((len(node_list), 3), dtype=complex)
    buses = dss_data.get('buses', {})
    for idx, node in enumerate(node_list):
        bus_key = str(node).lower()
        bus_info = buses.get(bus_key, {})
        bus_name = bus_info.get('name', str(node))
        try:
            bus = altdss.Bus[bus_name]
        except Exception:
            try:
                bus = altdss.Bus[bus_name.lower()]
            except Exception:
                bus = None
        if bus is None:
            continue

        volt = None
        # Try common AltDSS bus voltage attributes in order of likelihood
        try:
            raw = np.array(bus.Voltages)
            if raw.size % 2 == 0 and raw.size > 0:
                volt = raw[0::2] + 1j * raw[1::2]
        except Exception:
            pass

        try:
            if volt is None:
                va = np.array(bus.VMagAngle)
                if va.size % 2 == 0 and va.size > 0:
                    mags = va[0::2]
                    angs = va[1::2]
                    volt = mags * np.exp(1j * np.deg2rad(angs))
        except Exception:
            pass

        try:
            if volt is None:
                # Some AltDSS builds expose VMag and Angles separately
                mags = np.array(bus.VMag)
                angs = np.array(bus.Angle)
                if mags.size > 0 and angs.size > 0:
                    volt = mags * np.exp(1j * np.deg2rad(angs))
        except Exception:
            pass

        if volt is None:
            continue

        # Assign voltages to up to three phases in the node slot
        for ph in range(min(3, volt.size)):
            V_opendss[idx, ph] = complex(volt[ph])

    # Nodal current vector.
    # The BIM admittance matrix used downstream is branch-only, so the cleanest
    # consistency check is to reconstruct the current vector from the solved
    # OpenDSS voltages using the same Y matrix when circuit_data is available.
    Y = np.asarray(ldf.BIM_IV_model(circuit_data, node_list=node_list), dtype=complex)
    I_opendss = (Y @ V_opendss.reshape(-1)).reshape(len(node_list), 3)

    # Branch power flow, keyed by element name and terminal number.
    branch_power = {}
    for element_group in (getattr(altdss, "Line", []), getattr(altdss, "Transformer", []), getattr(altdss, "Reactor", [])):
        for element in element_group:
            try:
                powers = np.asarray(element.Powers(), dtype=complex).reshape(-1)
            except Exception:
                continue
            branch_power[element.Name] = powers

    return V_opendss, I_opendss, branch_power


def _solve_bim_ground_truth_snapshot(Y_c, circuit_data, node_list, i_target, V_ref_phasors, i_mask, v_mask, wI, wV):
    """Solve one BIM snapshot with optional partial measurements.

    The fit minimizes wI * sum |(Y V - i_target) / max(|i_target|, 1e-2)|^2 over the measured
    currents, plus wV * sum |(V - V_ref) / max(|V_ref|, 1e-2)|^2 over the measured voltages and
    a ten times heavier term on the root voltage. That is a linear least-squares problem in the
    complex nodal voltages V, solved directly with numpy (no iterative solver, no stopping
    rule). The weighted system is badly conditioned (condition number about 1e10 on the
    123-bus feeders), so a single solve is accurate only to about 1e-6 relative and varies with
    the BLAS/LAPACK build and thread count. One step of iterative refinement brings it to about
    1e-11 on the bundled feeders.
    """
    graph, node_list_g, _, root = ldf.check_network_validity(circuit_data)
    if node_list is None:
        node_list = node_list_g
    else:
        assert set(node_list) == set(node_list_g), "node_list must match the circuit nodes"

    node2idx = {node: idx for idx, node in enumerate(node_list)}
    root_idx = node2idx[root]
    root_slice = slice(3 * root_idx, 3 * root_idx + 3)

    n_unknowns = 3 * len(node_list)

    i_target_flat = np.asarray(i_target, dtype=complex).reshape(-1)
    v_target_flat = np.asarray(V_ref_phasors, dtype=complex).reshape(-1)
    i_mask_flat = np.asarray(i_mask, dtype=bool).reshape(-1)
    v_mask_flat = np.asarray(v_mask, dtype=bool).reshape(-1)

    wI = wI or 1e3
    wV = wV or 1e3
    wV0 = wV * 1e1
    eps = 1e-2
    # Each term is a block of rows of the weighted system A V ~ b; its squared residual is that term.
    rows, rhs = [], []

    if np.any(i_mask_flat):
        i_target_abs = np.maximum(np.abs(i_target_flat[i_mask_flat]), eps)
        weight = np.sqrt(wI) / i_target_abs
        rows.append(weight[:, None] * Y_c[i_mask_flat])
        rhs.append(weight * i_target_flat[i_mask_flat])

    def voltage_rows(indices, w):
        target_abs = np.maximum(np.abs(v_target_flat[indices]), eps)
        weight = np.sqrt(w) / target_abs
        block = np.zeros((len(indices), n_unknowns), dtype=complex)
        block[np.arange(len(indices)), indices] = weight
        rows.append(block)
        rhs.append(weight * v_target_flat[indices])

    if np.any(v_mask_flat):
        voltage_rows(np.flatnonzero(v_mask_flat), wV)

    if np.any(v_mask_flat[root_slice]):
        voltage_rows(np.arange(n_unknowns)[root_slice][v_mask_flat[root_slice]], wV0)

    if not rows:
        raise RuntimeError("BIM ground truth solve failed: no current or voltage measurements.")
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    # Scale the unknowns by their reference magnitudes (V = D x) so that buses at different
    # voltage levels are equally well resolved.
    ref_abs = np.abs(v_target_flat)
    known = np.isfinite(ref_abs)
    col_scale = np.where(known, np.maximum(ref_abs, eps), np.median(ref_abs[known]) if np.any(known) else 1.0)
    A_scaled = A * col_scale[None, :]
    x = np.linalg.lstsq(A_scaled, b, rcond=None)[0]
    x = x + np.linalg.lstsq(A_scaled, b - A_scaled @ x, rcond=None)[0]   # one refinement step
    v_sol = col_scale * x
    if not np.all(np.isfinite(v_sol)):
        raise RuntimeError("BIM ground truth solve failed (non-finite solution).")
    V_nodal = v_sol.reshape(len(node_list), 3)
    I_nodal = (Y_c @ v_sol).reshape(len(node_list), 3)

    I_flat = I_nodal.reshape(-1)
    res_I = I_flat[i_mask_flat] - i_target_flat[i_mask_flat] if np.any(i_mask_flat) else np.array([], dtype=complex)
    norm_res_I = float(np.linalg.norm(res_I))
    norm_i_target = float(np.linalg.norm(i_target_flat[i_mask_flat])) if np.any(i_mask_flat) else 0.0
    pct_I = 100.0 * norm_res_I / max(1e-12, norm_i_target)
    root_current_norm = float(np.linalg.norm(I_nodal[root_idx]))

    v_nonroot = V_nodal[1:]
    nominal_nonroot = np.asarray(V_ref_phasors, dtype=complex)[1:]
    if nominal_nonroot.size == 0:
        mag_diff_pct = 0.0
    else:
        denom = np.maximum(np.abs(nominal_nonroot[v_mask[1:]]), 1e-12)
        mag_diff_pct = 100.0 * np.mean((np.abs(v_nonroot[v_mask[1:]]) - np.abs(nominal_nonroot[v_mask[1:]])) / denom)

    return V_nodal, I_nodal, {
        "norm_res_I": norm_res_I,
        "pct_I": pct_I,
        "root_current_norm": root_current_norm,
        "mag_diff_pct": mag_diff_pct,
    }


def solve_bim_ground_truth(Y, circuit_data, node_list, I_ref, V_ref, wI=1e3, wV=1e3, I_mask=None, V_mask=None):
    """Fit the ground truth to the bus-injection model I = Y V, with the BIM admittance Y.

    The voltages are the weighted least-squares fit of _solve_bim_ground_truth_snapshot: the
    nodal currents Y V should match I_ref, and the voltages V_ref, where measured.

    :I_ref, V_ref: target nodal current injections and voltages (complex phasors), e.g. a
        power-flow solution or measurements.
    :wI, wV: weights of the current and voltage terms; the root voltage gets an extra term
        weighted 10 * wV.
    :I_mask, V_mask: which entries of I_ref and V_ref are measured (default: the finite ones).

    Accepts either snapshot inputs shaped (N, 3) or timeseries inputs shaped (T, N, 3).
    Missing measurements may be represented by NaNs or by explicit boolean masks.

    Returns V_nodal, I_nodal with the same leading time dimension as the inputs when
    timeseries data is provided.
    """
    Y_c = np.asarray(Y, dtype=complex)
    V_ref_array = _reshape_timeseries_phasors(V_ref, (len(node_list), 3), "V_ref")
    I_ref_array = _reshape_timeseries_phasors(I_ref, (len(node_list), 3), "I_ref")
    V_mask_array = _normalize_mask(V_mask, (len(node_list), 3), "V_mask", values=V_ref_array)
    I_mask_array = _normalize_mask(I_mask, (len(node_list), 3), "I_mask", values=I_ref_array)

    if V_ref_array.ndim == 3 or I_ref_array.ndim == 3:
        if V_ref_array.ndim == 2:
            V_ref_array = np.broadcast_to(V_ref_array, I_ref_array.shape)
        if I_ref_array.ndim == 2:
            I_ref_array = np.broadcast_to(I_ref_array, V_ref_array.shape)
        if V_mask_array.ndim == 2:
            V_mask_array = np.broadcast_to(V_mask_array, V_ref_array.shape)
        if I_mask_array.ndim == 2:
            I_mask_array = np.broadcast_to(I_mask_array, I_ref_array.shape)

        time_count = V_ref_array.shape[0]
        V_series = np.empty_like(V_ref_array, dtype=complex)
        I_series = np.empty_like(I_ref_array, dtype=complex)
        residuals = []
        for t in range(time_count):
            V_nodal, I_nodal, stats = _solve_bim_ground_truth_snapshot(
                Y_c,
                circuit_data,
                node_list,
                I_ref_array[t],
                V_ref_array[t],
                I_mask_array[t],
                V_mask_array[t],
                wI,
                wV,
            )
            V_series[t] = V_nodal
            I_series[t] = I_nodal
            residuals.append(stats)

        norm_res_I = np.array([s["norm_res_I"] for s in residuals], dtype=float)
        pct_I = np.array([s["pct_I"] for s in residuals], dtype=float)
        root_current_norm = np.array([s["root_current_norm"] for s in residuals], dtype=float)
        mag_diff_pct = np.array([s["mag_diff_pct"] for s in residuals], dtype=float)
        lines = [
            "BIM solve residuals (timeseries aggregate):",
            "Current mismatch:",
            f"  mean ||I_nonroot - I_target_nonroot|| = {np.mean(norm_res_I):.3e} ({np.mean(pct_I):.4f}% of ||i_target_nonroot||)",
            f"  max  ||I_nonroot - I_target_nonroot|| = {np.max(norm_res_I):.3e} ({np.max(pct_I):.4f}% of ||i_target_nonroot||)",
            f"  mean ||I_root|| = {np.mean(root_current_norm):.3e}",
            "",
            "Voltage magnitude differences (non-root nodes):",
            f"  Mean percent difference |V_nodal| - |V_nominal|: {np.mean(mag_diff_pct):.4f}%",
            f"  Max  percent difference |V_nodal| - |V_nominal|: {np.max(mag_diff_pct):.4f}%",
            "",
        ]
        print("\n".join(lines))
        return V_series, I_series
    else:
        V_nodal, I_nodal, stats = _solve_bim_ground_truth_snapshot(
            Y_c,
            circuit_data,
            node_list,
            I_ref_array,
            V_ref_array,
            I_mask_array,
            V_mask_array,
            wI,
            wV,
        )
        _print_bim_diagnostics(stats["norm_res_I"], stats["pct_I"], stats["root_current_norm"], stats["mag_diff_pct"])
        return V_nodal, I_nodal


def run_experiments(circuit_data, dss_data, phase_weights, V_ref=None, I_ref=None, wI=1e3, wV=1e3, print_topk=False,
                    exclude_zero_flow_branches=True, max_iter=50, load_scale=1.0, name_excluded_branches=True):
    """Run the experiment suite given prepared circuit data.

    Note that when V_ref/I_ref are not given, the load profile is built from dss_data and
    dss_data is mutated in the process (see build_imbalanced_load_profile), so pass a fresh
    copy for every call that reuses the same feeder. The three-phase loads below a delta
    winding or a floating wye neutral then draw no zero-sequence current at balanced voltages,
    since nothing could supply it there; the power flow drops what the actual voltages' unbalance
    still makes them draw (see remove_zero_sequence_load_current).

    :max_iter: iteration budget of the ground-truth power flow; raises RuntimeError if it
        does not converge within it.

    :load_scale: factor applied to every load on top of phase_weights. The IEEE 13- and
        34-bus feeders cannot carry their full load here, since their voltage regulators and
        capacitors are not modeled.

    :exclude_zero_flow_branches: leave branches whose ground-truth flow is below
        ZERO_FLOW_BRANCH_FRACTION of the largest branch flow out of the branch power errors.
        Their flow is numerically zero, so their percent error is solver noise that swamps
        the mean and max. Set False to average over every branch, as the original paper tables
        did; those averages change with the BLAS/LAPACK build and thread count.

    :name_excluded_branches: list the excluded branches by name in the report, rather than
        only count them (set False for a feeder whose element names are confidential).

    Returns a dict with the ground-truth imbalance metrics, for each model ("complex", "3p",
    "hxu", "1p") the (mean, max) percent error of the voltage magnitude and of the
    source-end branch power, the names of the excluded branches, and the LaTeX table row.
    """

    print("Building model parameters...")
    node_list = None
    C_0, Z, Z_H, C_inv, node_list, edge_list = ldf.three_phase_lindistflow(circuit_data, node_list=node_list)
    C_0_hxu, R_hxu, X_hxu, C_S_hxu, node_list_hxu, edge_list_hxu = ldf.gan_hxu_3pldf(circuit_data, node_list=node_list)
    C_0_real, R_real, X_real, C_S_real, node_list_real, edge_list_real = ldf.three_phase_lindistflow_real_wrapper(circuit_data, node_list=node_list)
    C_0_1p, R_1p, X_1p, C_S_1p, node_list_1p, V_base, edge_list_1p = ldf.single_phase_lindistflow(circuit_data, node_list=node_list, per_unit=False)
    Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)

    # Compute model outputs
    # Run OpenDSS on the mutated loads to obtain a solved voltage profile
    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
    node2idx = {node: k for k, node in enumerate(node_list)}
    root_node_voltage = dss_data["voltage_source"] * 1e3 / np.sqrt(3) * ldf.pos_seq

    # Build a per-bus phase validity mask for non-root nodes (shape: N-1, 3).
    # Buses reachable only via single- or two-phase elements have fewer valid phases.
    bus_valid_phases, branch_valid_phases = determine_valid_phases(circuit_data, node_list)
    valid_mask = np.ones((len(node_list) - 1, 3), dtype=bool)
    for _i, _node in enumerate(node_list[1:]):
        for _ph_idx in range(3):
            if (_ph_idx + 1) not in bus_valid_phases.get(_node, [1, 2, 3]):
                valid_mask[_i, _ph_idx] = False

    p_phase_w_ref_nonroot, q_phase_var_ref_nonroot = None, None
    if V_ref is None or I_ref is None:
        p_phase_w_ref_nonroot, q_phase_var_ref_nonroot = build_imbalanced_load_profile(
            dss_data, node_list, load_scale * np.asarray(phase_weights, dtype=float))
        p_phase_w_ref_nonroot, q_phase_var_ref_nonroot = remove_zero_sequence_load_current(
            dss_data, circuit_data, node_list, p_phase_w_ref_nonroot, q_phase_var_ref_nonroot)
        # Build nodal power injections (prepend root zero-entry and flatten for solver)
        p_phase_w_ref = np.concatenate([np.zeros((1, 3)), p_phase_w_ref_nonroot], axis=0).reshape(-1)
        q_phase_var_ref = np.concatenate([np.zeros((1, 3)), q_phase_var_ref_nonroot], axis=0).reshape(-1)

        # Solve power flow
        V_nominal = ldf.compute_nominal_complex_voltages_from_turns_ratio(graph, node_list, root_node_voltage, circuit_dict, node2idx).reshape(-1)
        V_ref, I_ref, I_branch, converged = solve_power_flow(
            circuit_data,
            p_phase_w_ref,
            q_phase_var_ref,
            slack_bus=0,
            node_list=node_list,
            V_init=V_nominal,
            rtol=1e-12,
            max_iter=max_iter,
        )
        if not converged:
            raise RuntimeError(f"Ground-truth power flow did not converge within {max_iter} iterations")
        
    # This is a filtering step, that makes sure I_bus satisfies I_bus = Y @ V
    V_nodal, I_nodal = solve_bim_ground_truth(
        Y, circuit_data, node_list, I_ref, V_ref, wI=wI, wV=wV
    )
    s_branch_gt_matrix, I_branch_from = ldf.compute_branch_power_flow(circuit_data, node_list, V_nodal)
    # Print stats
    _print_balance_stats(V_nodal, I_nodal, I_branch_from)
    s_nodal = V_nodal[1:] * np.conj(I_nodal[1:])
    p_phase_w = np.real(s_nodal)
    q_phase_var = np.imag(s_nodal)
    if p_phase_w_ref_nonroot is not None and q_phase_var_ref_nonroot is not None:
        _print_power_mismatch_stats(p_phase_w_ref_nonroot, q_phase_var_ref_nonroot, p_phase_w, q_phase_var)
    print()
    
    # Model predictions (voltage squared)
    print("Computing model predictions and errors...")
    v0 = V_nodal[0]
    v0_vec = ldf.vectorize(np.outer(v0, np.conj(v0)))

    # three-phase ldf complex model
    _, node_data = ldf.build_node_data(circuit_data=circuit_data, node_list=node_list)
    gamma_list = []
    gamma_H_list = []
    for node in node_list[1:]:
        conn_trans = node_data[node]['connected_transformer']
        if (conn_trans is None) or (conn_trans['element_type'] in {'line', 'YY', 'YD', 'DY', 'DD', 'DY_alt', 'YD_alt', 'openD_openD', 'openY_openY'}):
            gamma_list.append(ldf.gamma_hat)
            gamma_H_list.append(ldf.gamma_hat_H)
        elif conn_trans['element_type'] in {'openY_openD_split', 'openD_openD_split'}:
            _, permutation_sec = ldf.build_permutation_matrix_open_split(conn_trans)
            perm_kron = np.kron(permutation_sec, permutation_sec)
            gamma_list.append(perm_kron.T @ ldf.BETA @ permutation_sec)
            gamma_H_list.append(perm_kron.T @ ldf.BETA_H @ permutation_sec)
        else:
            raise ValueError(f"Unknown transformer type: {conn_trans}")
    nonroot = len(node_list) - 1
    s_vec = (V_nodal[1:] * np.conj(I_nodal[1:])).reshape(-1)
    s_mat = V_nodal[1:, :, None] @ np.conj(I_nodal[1:, None, :])
    s_mat_H = np.conj(s_mat.transpose(0, 2, 1))
    s_mat_vec = ldf.vectorize(s_mat).reshape(-1)
    s_mat_vec_H = ldf.vectorize(s_mat_H).reshape(-1)
    diag_idx = np.array([0, 4, 8])
    diag_indices = np.concatenate([diag_idx + 9 * n for n in range(nonroot)])
    C0_diag = C_0[diag_indices]
    Z_diag = Z[diag_indices]
    Z_H_diag = Z_H[diag_indices]

    # Model outputs
    v_sq_pred_complex = (C0_diag @ v0_vec + Z_diag @ s_mat_vec + Z_H_diag @ s_mat_vec_H).reshape(-1, 3)
    v_sq_pred_3p = (C_0_real @ v0_vec + R_real @ p_phase_w.reshape(-1) + X_real @ q_phase_var.reshape(-1)).reshape(-1, 3)
    v_sq_pred_hxu = (C_0_hxu @ (np.abs(v0) ** 2) + R_hxu @ p_phase_w.reshape(-1) + X_hxu @ q_phase_var.reshape(-1)).reshape(-1, 3)
    # The single-phase equivalent takes the per-phase average injection (its R, X are averaged
    # across phases, see single_phase_lindistflow) and the mean root voltage magnitude over the
    # three phases; its one prediction per bus/branch is then scored against every phase, like
    # the three-phase models.
    p_avg_w, q_avg_var = p_phase_w.mean(axis=1), q_phase_var.mean(axis=1)
    v_sq_pred_1p = C_0_1p * (np.abs(v0).mean() ** 2) + 2 * (R_1p @ p_avg_w + X_1p @ q_avg_var)
    s_branch_pred_complex = (C_inv @ s_mat_vec).reshape(nonroot, 9)[:, diag_idx]
    s_branch_pred_3p = (C_S_real @ s_vec).reshape(nonroot, 3)
    s_branch_pred_hxu = (C_S_hxu @ s_vec).reshape(nonroot, 3)
    s_branch_pred_1p = C_S_1p @ (p_avg_w + 1j * q_avg_var)

    # Compute MAE for models using voltage magnitudes (not squared)
    v_gt = np.abs(V_nodal)
    gt_nonroot = v_gt[1:]
    denom_3p = np.maximum(gt_nonroot, 1e-12)
    s_branch_gt_complex = np.diagonal(s_branch_gt_matrix, axis1=1, axis2=2)
    branch_denom = np.maximum(np.sum(np.abs(s_branch_gt_complex), axis=1, keepdims=True), 1e-12)

    branch_valid_mask = np.ones((nonroot, 3), dtype=bool)
    for _i, (_src, _tgt) in enumerate(edge_list):
        _phases = branch_valid_phases.get((_src, _tgt), [1, 2, 3])
        for _ph_idx in range(3):
            if (_ph_idx + 1) not in _phases:
                branch_valid_mask[_i, _ph_idx] = False

    # Zero-flow branches (unloaded laterals and tie stubs) carry ~1e-5 VA against ~1e6 VA at
    # the feeder head, so both their ground truth and the predictions are solver noise.
    branch_flow_gt = branch_denom[:, 0]
    zero_flow = branch_flow_gt < ZERO_FLOW_BRANCH_FRACTION * branch_flow_gt.max()
    if exclude_zero_flow_branches:
        branch_mask = branch_valid_mask & ~zero_flow[:, None]
        edge2name = ldf.to_edge_list(circuit_data, include_name=True)
        excluded_branches = [edge2name.get(e, f"{e[0]}->{e[1]}") for e, z in zip(edge_list, zero_flow) if z]
    else:
        branch_mask, excluded_branches = branch_valid_mask, []

    def pct_stats(pred, true, denom, mask=None):
        pct = 100.0 * np.abs(pred - true) / denom
        if mask is not None and np.any(mask):
            return float(np.mean(pct[mask])), pct, float(np.max(pct[mask]))
        return float(np.mean(pct)), pct, float(np.max(pct))

    # Convert model |V|^2 predictions into magnitudes before comparison
    v_pred_complex = np.sqrt(np.abs(v_sq_pred_complex))
    v_pred_3p = np.sqrt(np.abs(v_sq_pred_3p))
    v_pred_hxu = np.sqrt(np.abs(v_sq_pred_hxu))
    v_pred_1p = np.sqrt(np.abs(v_sq_pred_1p))

    v_stats = {
        "complex": pct_stats(v_pred_complex, gt_nonroot, denom_3p, mask=valid_mask),
        "3p": pct_stats(v_pred_3p, gt_nonroot, denom_3p, mask=valid_mask),
        "hxu": pct_stats(v_pred_hxu, gt_nonroot, denom_3p, mask=valid_mask),
        "1p": pct_stats(v_pred_1p[:, None], gt_nonroot, denom_3p, mask=valid_mask),
    }
    b_stats = {
        "complex": pct_stats(s_branch_pred_complex, s_branch_gt_complex, branch_denom, mask=branch_mask),
        "3p": pct_stats(s_branch_pred_3p, s_branch_gt_complex, branch_denom, mask=branch_mask),
        "hxu": pct_stats(s_branch_pred_hxu, s_branch_gt_complex, branch_denom, mask=branch_mask),
        "1p": pct_stats(s_branch_pred_1p[:, None], s_branch_gt_complex, branch_denom, mask=branch_mask),
    }

    pct_complex, pct_complex_v, pct_complex_v_max = v_stats["complex"]
    pct_3p, pct_3p_v, pct_3p_v_max = v_stats["3p"]
    pct_hxu, pct_hxu_v, pct_hxu_v_max = v_stats["hxu"]
    pct_1p, pct_1p_v, pct_1p_v_max = v_stats["1p"]
    branch_pct_complex, pct_complex_b, pct_complex_b_max = b_stats["complex"]
    branch_pct_3p, pct_3p_b, pct_3p_b_max = b_stats["3p"]
    branch_pct_hxu, pct_hxu_b, pct_hxu_b_max = b_stats["hxu"]
    branch_pct_1p, pct_1p_b, pct_1p_b_max = b_stats["1p"]

    phase_labels = ('A', 'B', 'C')
    voltage_rows = [
        ('three_phase_lindistflow (complex)', pct_complex, pct_complex_v_max),
        ('three_phase_lindistflow (real)', pct_3p, pct_3p_v_max),
        ('gan_hxu_3pldf', pct_hxu, pct_hxu_v_max),
        ('single_phase_lindistflow', pct_1p, pct_1p_v_max),
    ]
    branch_rows = [
        ('three_phase_lindistflow (complex)', branch_pct_complex, pct_complex_b_max),
        ('three_phase_lindistflow (real)', branch_pct_3p, pct_3p_b_max),
        ('gan_hxu_3pldf', branch_pct_hxu, pct_hxu_b_max),
        ('single_phase_lindistflow', branch_pct_1p, pct_1p_b_max),
    ]

    print("Voltage percent errors (|V| over non-root nodes):")
    for label, mean_pct, max_pct in voltage_rows:
        print(f"  {label}: {mean_pct:.4f}%/{max_pct:.4f}%")

    if exclude_zero_flow_branches:
        names = f": {', '.join(excluded_branches) or 'none'}" if name_excluded_branches else ""
        print(f"Branch power percent errors (source-end complex power over branches; excluding "
              f"{len(excluded_branches)} zero-flow branches{names}):")
    else:
        print("Branch power percent errors (source-end complex power over branches):")
    for label, mean_pct, max_pct in branch_rows:
        print(f"  {label}: {mean_pct:.4f}%/{max_pct:.4f}%")


    # LaTeX-friendly summary row: injection current imbalance pct, voltage errors (1p/hxu/complex), branch power errors (1p/hxu/complex)
    # Weighted imbalance of the non-root nodal current injections (the loads); the
    # root injection is the slack's response, not an input.
    inj_imb_pct = average_imbalance(I_nodal[1:], normalize=True)[1]
    avg_branch_imb_pct = average_imbalance(I_branch_from, normalize=True)[1]
    vol_complex = f"{pct_complex:.2f}/{pct_complex_v_max:.2f}"
    vol_real = f"{pct_3p:.2f}/{pct_3p_v_max:.2f}"
    vol_hxu = f"{pct_hxu:.2f}/{pct_hxu_v_max:.2f}"
    vol_1p = f"{pct_1p:.2f}/{pct_1p_v_max:.2f}"
    branch_complex = f"{branch_pct_complex:.2f}/{pct_complex_b_max:.2f}"
    branch_real = f"{branch_pct_3p:.2f}/{pct_3p_b_max:.2f}"
    branch_hxu = f"{branch_pct_hxu:.2f}/{pct_hxu_b_max:.2f}"
    branch_1p = f"{branch_pct_1p:.2f}/{pct_1p_b_max:.2f}"
    latex_row = mark_below_resolution(
        f"        & {inj_imb_pct:.1f} & {vol_1p} & {vol_hxu} & {vol_complex} & {branch_1p} & {branch_hxu} & {branch_complex} \\\\")
    # The same row with the real-valued model (p and q only, balanced voltage assumption) after each "ours" column.
    latex_row_with_real = mark_below_resolution(
        f"        & {inj_imb_pct:.1f} & {vol_1p} & {vol_hxu} & {vol_complex} & {vol_real} & {branch_1p} & {branch_hxu} & {branch_complex} & {branch_real} \\\\")
    print(latex_row)

    # Print top-k biggest error elements for complex model (voltages & branch power)
    if print_topk:
        top_k = 10
        edge2name = ldf.to_edge_list(circuit_data, include_name=True)
        # Aggregate per-node by the maximum phase percent error so we can report all phases for the worst nodes
        node_max_pct_v = np.max(pct_complex_v, axis=1)
        idxs_nodes_v = np.argsort(-node_max_pct_v)[:top_k]
        print(f"\nTop {top_k} voltage |V| percent error nodes (complex model):")
        for rank, node_idx in enumerate(idxs_nodes_v, start=1):
            node_name = str(node_list[1:][node_idx])
            print(f"  {rank:2d}. Node {node_name} (max phase error {node_max_pct_v[node_idx]:.4f}%):")
            for ph in range(3):
                err = pct_complex_v[node_idx, ph]
                true_val = gt_nonroot[node_idx, ph]
                pred_val = v_pred_complex[node_idx, ph]
                print(f"      Phase {phase_labels[ph]}: {err:.4f}%  true={true_val:.6e}  pred={pred_val:.6e}")

        # Aggregate per-branch by maximum phase percent error
        branch_max_pct = np.max(pct_complex_b, axis=1)
        idxs_branches = np.argsort(-branch_max_pct)[:top_k]
        print(f"\nTop {top_k} branch power percent error branches (complex model):")
        for rank, branch_idx in enumerate(idxs_branches, start=1):
            edge = edge_list[branch_idx]
            elem_name = edge2name.get(edge, f"{edge[0]}->{edge[1]}")
            print(f"  {rank:2d}. Branch {elem_name} (max phase error {branch_max_pct[branch_idx]:.4f}%):")
            for ph in range(3):
                err = pct_complex_b[branch_idx, ph]
                true_val = s_branch_gt_complex[branch_idx, ph]
                pred_val = s_branch_pred_complex[branch_idx, ph]
                print(f"      Phase {phase_labels[ph]}: {err:.4f}%  true={true_val.real:.6e}{true_val.imag:+.6e}j  pred={pred_val.real:.6e}{pred_val.imag:+.6e}j")

    return {
        "injection_imbalance_pct": inj_imb_pct,
        "branch_imbalance_pct": avg_branch_imb_pct,
        "voltage_error_pct": {name: (mean, max_) for name, (mean, _, max_) in v_stats.items()},
        "branch_error_pct": {name: (mean, max_) for name, (mean, _, max_) in b_stats.items()},
        "excluded_branches": excluded_branches,
        "latex_row": latex_row,
        "latex_row_with_real": latex_row_with_real,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-zero-flow-branches", action="store_true",
                        help="average the branch power errors over every branch, as in the original paper tables")
    args = parser.parse_args()
    exclude_zero_flow_branches = not args.include_zero_flow_branches

    # For Delta-Wye transformer
    pos_seq = np.array([1.0, ldf.alpha, ldf.alpha**2], dtype=complex)
    neg_seq = np.array([1.0, ldf.alpha**2, ldf.alpha], dtype=complex)
    zero_seq = np.array([1.0, 1.0, 1.0], dtype=complex)
    imbal = 0.5
    V0 = 2400.0 / np.sqrt(3) * pos_seq
    V1 = ldf.Gamma.T @ (V0 / 10 / np.sqrt(3))
    I1 = - 120.28 * (np.sqrt(1.0 - imbal**2) * pos_seq + imbal * neg_seq)
    I1 = - 120.28 * (np.sqrt(1.0 - imbal**2) * pos_seq + (imbal / 2) * neg_seq + (imbal / 2) * zero_seq)
    I0 = -(1/3) * ldf.Gamma @ (I1 / 10) * np.sqrt(3)
    V_ref_dy = np.concatenate([V0, V1])
    I_ref_dy = np.concatenate([I0, I1])

    # The IEEE 13- and 34-bus loads are scaled (last column) so that the lowest bus-phase voltage
    # is 0.92 pu at the configured weights: without their regulators and capacitors these feeders
    # cannot carry their full load (see run_experiments' load_scale). The private feeders' rows,
    # appended below, are scaled in their configuration file.
    rows = [
        dict(zip(("feeder", "phase_weights", "root", "V_ref", "I_ref", "load_scale"), row))
        for row in [
        # ("data/tiny_dy_single_phase", np.array([1.0, 1.0, 1.0], dtype=float), "bus0", None, None, 1.0),
        # ("data/tiny_dy_dy_line_3phase", np.array([1.30, 0.60, 0.80], dtype=float), "bus0", None, None, 1.0),
        # ("data/2_bus_dy", None, "bus0", V_ref_dy, I_ref_dy, 1.0),
        # ("data/2_bus_dy", np.array([1.0, 1.0, 1.0], dtype=float), "bus0", None, None, 1.0),
        # ("data/34Bus", np.array([1.0, 1.0, 1.0], dtype=float), "sourcebus", None, None, 1.0),
        # ("data/IEEE_123_Bus-G", np.array([1.0, 1.0, 1.0], dtype=float), "150", None, None, 1.0),
        # ("data/IEEE_123_Bus-G", np.array([2.0, 0.6, 0.4], dtype=float), "150", None, None, 1.0),
        # Paper experiments:
        ("data/IEEE_123_Bus-DY", np.array([1.0, 1.0, 1.0], dtype=float), "150", None, None, 1.0),
        ("data/IEEE_123_Bus-DY", np.array([2.0, 0.6, 0.4], dtype=float), "150", None, None, 1.0),
        ("data/IEEE_123_Bus-DY-balanced", np.array([1.2, 0.8, 0.6], dtype=float), "150", None, None, 1.0),
        ("data/34Bus-DY", np.array([1.0, 1.0, 1.0], dtype=float), "sourcebus", None, None, 0.205),
        ("data/34Bus-DY", np.array([2.0, 0.6, 0.4], dtype=float), "sourcebus", None, None, 0.121),
        ("data/34Bus-DY-balanced", np.array([1.2, 0.8, 0.6], dtype=float), "sourcebus", None, None, 0.169),
        ("data/13Bus-DY", np.array([1.0, 1.0, 1.0], dtype=float), "sourcebus", None, None, 0.905),
        ("data/13Bus-DY", np.array([2.0, 0.6, 0.4], dtype=float), "sourcebus", None, None, 0.374),
    ]]
    private_rows = private_feeder_rows()
    if not private_rows:
        print(f"No private feeders in {PRIVATE_FEEDERS} (missing or empty), so their rows are skipped.")
    rows += private_rows

    table_rows = []
    for row in rows:
        feeder, phase_weights, load_scale = row["feeder"], row["phase_weights"], row["load_scale"]
        # A private feeder is reported under its label, and none of its element names is printed.
        label = row.get("label", feeder)
        print("=" * 80)
        print(f"Running experiments on feeder {label} with phase weights {phase_weights}, load scale {load_scale}")
        dss_data, circuit_data = load_dss_feeder(feeder, feeder_root=row["root"])
        if row.get("prepare"):
            circuit_data = FEEDER_PREPARATION[row["prepare"]](dss_data, circuit_data, row["root"])
        result = run_experiments(circuit_data, dss_data, phase_weights, V_ref=row.get("V_ref"), I_ref=row.get("I_ref"),
                                 print_topk=False, exclude_zero_flow_branches=exclude_zero_flow_branches,
                                 load_scale=load_scale, name_excluded_branches="label" not in row)
        table_rows.append((f"{label} {phase_weights} x{load_scale}", result["latex_row"], result["latex_row_with_real"]))
        print(f"Finished experiments on feeder {label} with phase weights {phase_weights}\n")

    mode = "excluding zero-flow branches" if exclude_zero_flow_branches else "over all branches"
    print("=" * 80)
    print(f"Table rows (branch power errors {mode}):")
    for label, row, _ in table_rows:
        print(f"  % {label}\n{row}")
    print("Table rows with the real-valued model after each 'ours' column:")
    for label, _, row in table_rows:
        print(f"  % {label}\n{row}")
