import itertools
import warnings

import numpy as np
import pytest

import three_phase_lindistflow as ldf
from three_phase_lindistflow import DataLoader
from conftest import feeder, write_dss_feeder

from altdss import altdss

np.set_printoptions(precision=2, linewidth=150)
np.set_printoptions(suppress=True)

def _get_altdss_system_y():
    for getter in (
        lambda: altdss.SystemY(),
        lambda: altdss.Circuit.SystemY(),
    ):
        try:
            y = getter()
        except Exception:
            continue
        if hasattr(y, "toarray"):
            return np.asarray(y.toarray(), dtype=complex)
        return np.asarray(y, dtype=complex)
    raise RuntimeError("Could not extract SystemY from AltDSS")


def _print_branch_debug(circuit_data):
    print("\nBranch-level DSS extraction details:")
    for idx, branch in enumerate(circuit_data):
        series_impedance = branch.get("series_impedance")
        if isinstance(series_impedance, np.ndarray):
            series_repr = np.array2string(series_impedance, precision=4, suppress_small=False)
        else:
            series_repr = repr(series_impedance)
        print(
            f"[{idx}] {branch.get('element_name')} "
            f"{branch.get('source')} -> {branch.get('target')} "
            f"type={branch.get('element_type')} phases={branch.get('phases')} "
            f"length={branch.get('length')} turns_ratio={branch.get('turns_ratio')} "
            f"S_rating={branch.get('S_rating')} series_impedance=\n{series_repr}"
        )


def _compare_y_matrices(Y_bim, Y_ref, circuit_data):
    print("\nY-matrix comparison")
    print(f"  BIM shape: {Y_bim.shape}")
    print(f"  REF shape: {Y_ref.shape}")

    if Y_bim.shape != Y_ref.shape:
        print("  [Warning] Shape mismatch; skipping numeric diff.")
        _print_branch_debug(circuit_data)
        return

    diff = Y_bim - Y_ref
    max_abs_diff = float(np.max(np.abs(diff)))
    frob_ref = float(np.linalg.norm(Y_ref))
    frob_diff = float(np.linalg.norm(diff))
    rel_frob = frob_diff / max(frob_ref, 1e-12)

    print(f"  max |diff|: {max_abs_diff:.6e}")
    print(f"  ||diff||_F: {frob_diff:.6e}")
    print(f"  ||ref||_F: {frob_ref:.6e}")
    print(f"  rel ||diff||_F: {rel_frob:.6e}")

    flat = np.argsort(np.abs(diff).ravel())[::-1][:50]
    print(f"  top {len(flat)} mismatches:")
    for rank, flat_idx in enumerate(flat, start=1):
        i, j = np.unravel_index(flat_idx, diff.shape)
        pct_diff = 100.0 * np.abs(diff[i, j]) / max(np.abs(Y_ref[i, j]), 1e-12)
        if pct_diff < 1.0:
            continue
        print(
            f"    {rank:02d}: ({i}, {j}) "
            f"bim={Y_bim[i, j]:+.4e} ref={Y_ref[i, j]:+.4e} diff={diff[i, j]:+.4e} "
            f"pct_diff={pct_diff:.2f}%"
        )

    if rel_frob > 1e-3:
        _print_branch_debug(circuit_data)


def test_dss_parser():
    data_loader = DataLoader(feeder("dss_mini_circuit"))
    network_data = data_loader.parse()
    for key, value in network_data.items():
        print(f"{key}: {value}")

    circuit_data = data_loader.to_circuit_data(feeder_root="source")
    for branch in circuit_data:
        print(branch)

    C_0, Z, Z_H, C_inv, node_list, edge_list_out = ldf.three_phase_lindistflow(
        circuit_data,
        verbose=True,
    )
    N = len(node_list) - 1
    assert N == 7, N
    assert len(edge_list_out) == N, f"Expected 7 edges, got {len(edge_list_out)}"
    assert C_0.shape == (N * 9, 9), f"C_0 shape is {C_0.shape}, expected {(N * 9, 9)}"
    assert Z.shape == (N * 9, N * 9), f"Z shape is {Z.shape}, expected {(N * 9, N * 9)}"
    assert Z_H.shape == (N * 9, N * 9), f"Z_H shape is {Z_H.shape}, expected {(N * 9, N * 9)}"
    assert C_inv.shape == (N * 9, N * 9), f"C_inv shape is {C_inv.shape}, expected {(N * 9, N * 9)}"

    _, node_data = ldf.build_node_data(circuit_data=circuit_data, node_list=node_list)
    ldf.three_phase_lindistflow_real(C_0, Z, Z_H, C_inv, N, node_list, node_data)


def test_compare_y_matrices():
    # data_loader = DataLoader(feeder("dss_mini_circuit"))
    # root_node = "source"
    data_loader = DataLoader(feeder("tiny_dy_dy_line_3phase"))
    root_node = "bus0"
    # data_loader = DataLoader(feeder("IEEE_123_Bus-DY"))
    # root_node = "150"

    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root=root_node)

    node_list = list(altdss.BusNames())
    Y_ref = _get_altdss_system_y()
    Y_bim = np.asarray(ldf.BIM_IV_model(circuit_data, node_list=node_list), dtype=complex)
    _compare_y_matrices(Y_bim, Y_ref, circuit_data)


def test_ieee13_matches_opendss_series_admittance():
    """The parsed IEEE 13-node feeders reproduce OpenDSS's series admittance matrix.

    They exercise linecodes in ohm/mi on lines given in ft, two-phase laterals whose nodes
    are listed in descending order ("632.3.2"), and (in 13Bus-DY) delta-wye transformers.
    """
    for name in ("13Bus", "13Bus-DY"):
        data_loader = DataLoader(feeder(name))
        data_loader.parse()
        circuit_data = data_loader.to_circuit_data(feeder_root="sourcebus")

        # The parser ignores regulator taps (unit ratio), so set them to 1 in OpenDSS as well.
        for reg in ("reg1", "reg2", "reg3"):
            altdss(f"Transformer.{reg}.Taps=[1.0 1.0]")
        assert _series_y_mismatch(circuit_data, "sourcebus") < 1e-8, name


def _series_y_mismatch(circuit_data, source_bus):
    """Largest entry of |BIM - OpenDSS| series admittance, relative to the largest OpenDSS entry.

    Compares against the circuit that DataLoader compiled last.
    """
    altdss.Solution.BuildYMatrix(1, 0)  # series elements only: no loads, capacitors, line charging
    Y_ref = _get_altdss_system_y()

    # The BIM has three nodes per bus; SystemY only the nodes that exist, and spare ones
    # (above 3) such as a floating wye neutral, which are eliminated (Kron reduction) here.
    node_list = list(altdss.BusNames())
    bus_index = {bus.lower(): k for k, bus in enumerate(node_list)}
    y_nodes = [node.lower().split(".") for node in altdss.YNodeOrder()]
    phase_nodes = np.array([int(phase) <= 3 for _, phase in y_nodes])
    Y_kept, Y_spare = Y_ref[np.ix_(phase_nodes, phase_nodes)], Y_ref[np.ix_(~phase_nodes, ~phase_nodes)]
    if Y_spare.size:
        Y_kept = Y_kept - Y_ref[np.ix_(phase_nodes, ~phase_nodes)] @ np.linalg.solve(
            Y_spare, Y_ref[np.ix_(~phase_nodes, phase_nodes)])
    Y_ref = Y_kept
    y_nodes = [node for node, kept in zip(y_nodes, phase_nodes) if kept]
    sel = [3 * bus_index[bus] + int(phase) - 1 for bus, phase in y_nodes]
    Y_bim = np.asarray(ldf.BIM_IV_model(circuit_data, node_list=node_list), dtype=complex)[np.ix_(sel, sel)]

    diff = np.abs(Y_bim - Y_ref)
    source = np.array([bus == source_bus for bus, _ in y_nodes])
    diff[np.ix_(source, source)] = 0  # SystemY adds the voltage source's admittance there
    return diff.max() / np.abs(Y_ref).max()


_VSOURCE = "Edit Vsource.source bus1=src basekv=12.47 pu=1.0 angle=0 phases=3\n"
_LINE = ("New Line.l1 phases=3 bus1=src.1.2.3 bus2=pri.1.2.3 units=km length=2\n"
         "~ rmatrix=[0.35 | 0.16 0.35 | 0.16 0.16 0.35] xmatrix=[0.80 | 0.42 0.80 | 0.38 0.42 0.80]"
         " cmatrix=[0 | 0 0 | 0 0 0]\n")


@pytest.mark.parametrize("conns,kvs,lead_lag,expected", [
    (("delta", "wye"), (12.47, 0.48), "Lag", "DY_alt"),
    (("wye", "delta"), (12.47, 0.48), "Lag", "YD"),
    (("delta", "wye"), (12.47, 24.94), "Lag", "DY"),
    (("wye", "delta"), (12.47, 24.94), "Lag", "YD_alt"),
    (("delta", "wye"), (12.47, 12.47), "Lag", "DY_alt"),
    (("wye", "delta"), (12.47, 12.47), "Lag", "YD"),
    (("delta", "wye"), (12.47, 0.48), "Lead", "DY"),
    (("wye", "delta"), (12.47, 0.48), "Lead", "YD_alt"),
    (("wye", "delta"), (12.47, 24.94), "Lead", "YD"),
], ids=["DY-step-down", "YD-step-down", "DY-step-up", "YD-step-up", "DY-equal-kV", "YD-equal-kV",
        "DY-lead", "YD-lead", "YD-step-up-lead"])
def test_three_phase_delta_wye_pairing_matches_opendss(tmp_path, conns, kvs, lead_lag, expected):
    """A three-phase delta-wye bank gets the winding pairing that OpenDSS builds.

    OpenDSS makes the low-voltage side lag the high-voltage side by 30 degrees, or lead it
    with LeadLag=Lead. Regression: every three-phase bank used to get the _alt pairing,
    which is right for step-down delta-wye but not for wye-delta, step-up or LeadLag=Lead.
    """
    nodes = {"wye": "1.2.3.0", "delta": "1.2.3"}
    transformer = (
        f"New Transformer.t1 phases=3 windings=2 XHL=4 LeadLag={lead_lag}\n"
        f"~ wdg=1 bus=pri.{nodes[conns[0]]} conn={conns[0]} kV={kvs[0]} kVA=500 %R=0.5\n"
        f"~ wdg=2 bus=sec.{nodes[conns[1]]} conn={conns[1]} kV={kvs[1]} kVA=500 %R=0.5\n"
    )
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")

    assert [e["element_type"] for e in circuit_data if e["element_type"] != "line"] == [expected]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


@pytest.mark.parametrize("bare", ["primary", "secondary"])
def test_three_phase_delta_wye_bank_with_a_bare_bus_matches_opendss(tmp_path, bare):
    # A bare bus name connects nodes 1, 2, 3. Regression: a three-phase bank naming its nodes on
    # one winding only was rejected as an unknown winding connection.
    buses = {"primary": ("pri", "sec.1.2.3.0"), "secondary": ("pri.1.2.3", "sec")}[bare]
    transformer = (
        "New Transformer.t1 phases=3 windings=2 XHL=4\n"
        f"~ wdg=1 bus={buses[0]} conn=delta kV=12.47 kVA=500 %R=0.5\n"
        f"~ wdg=2 bus={buses[1]} conn=wye kV=0.48 kVA=500 %R=0.5\n"
    )
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert [e["element_type"] for e in circuit_data if e["element_type"] != "line"] == ["DY_alt"]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


@pytest.mark.parametrize("transformer", [
    # A three-phase bank on rotated nodes: neither pairing describes its phase shift.
    "New Transformer.t1 phases=3 windings=2 XHL=4\n"
    "~ wdg=1 bus=pri.1.2.3 conn=delta kV=12.47 kVA=500 %R=0.5\n"
    "~ wdg=2 bus=sec.2.3.1.0 conn=wye kV=0.48 kVA=500 %R=0.5\n",
    # A single-phase unit with its delta winding the other way round (180 degrees off).
    "New Transformer.t1 phases=1 windings=2 XHL=4\n"
    "~ wdg=1 bus=pri.1.0 conn=wye kV=7.2 kVA=50 %R=0.5\n"
    "~ wdg=2 bus=sec.2.1 conn=delta kV=0.24 kVA=50 %R=0.5\n",
    # A three-phase wye winding on a fourth node other than the grounded neutral.
    "New Transformer.t1 phases=3 windings=2 XHL=4\n"
    "~ wdg=1 bus=pri.1.2.3 conn=delta kV=12.47 kVA=500 %R=0.5\n"
    "~ wdg=2 bus=sec.1.2.3.1 conn=wye kV=0.48 kVA=500 %R=0.5\n",
], ids=["rotated_three_phase_bank", "reversed_single_phase_delta", "stray_fourth_node"])
def test_delta_wye_connections_without_a_pairing_are_rejected(tmp_path, transformer):
    # Regression: both used to be parsed silently with a pairing that does not match OpenDSS.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    with pytest.raises(ValueError, match="not supported|in the same order"):
        data_loader.to_circuit_data(feeder_root="src")


def _three_unit_bank(wye, delta, delta_primary=False):
    """Three single-phase delta-wye units; wye(p) and delta(p) give each unit's nodes."""
    windings = [("wye", wye, "7.199557"), ("delta", delta, "0.48")]
    if delta_primary:
        windings = [("delta", delta, "12.47"), ("wye", wye, "0.277128")]
    return "".join(
        f"New Transformer.t{p} phases=1 windings=2 XHL=4\n"
        + "".join(f"~ wdg={w + 1} bus={'pri' if w == 0 else 'sec'}.{nodes(p)} conn={conn} kV={kv} kVA=166.667 %R=0.5\n"
                  for w, (conn, nodes, kv) in enumerate(windings))
        for p in (1, 2, 3)
    )


def _three_phase_bank(primary_nodes, secondary_nodes, conns=("delta", "wye"), kvs=(12.47, 0.48), lead_lag="Lag"):
    return (f"New Transformer.t1 phases=3 windings=2 XHL=4 LeadLag={lead_lag}\n"
            f"~ wdg=1 bus=pri.{primary_nodes} conn={conns[0]} kV={kvs[0]} kVA=500 %R=0.5\n"
            f"~ wdg=2 bus=sec.{secondary_nodes} conn={conns[1]} kV={kvs[1]} kVA=500 %R=0.5\n")


# Delta winding of phase p's unit: from p to p+1 (standard pairing) or p-1 (_alt), or reversed.
_DELTA = {"std": lambda p: f"{p}.{p % 3 + 1}", "std_reversed": lambda p: f"{p % 3 + 1}.{p}",
          "alt": lambda p: f"{p}.{(p + 1) % 3 + 1}", "alt_reversed": lambda p: f"{(p + 1) % 3 + 1}.{p}"}
_WYE = {"wye": lambda p: f"{p}.0", "wye_reversed": lambda p: f"0.{p}"}


@pytest.mark.parametrize("transformer,expected", [
    # The same node order on both windings relabels the phases: a cyclic one keeps the
    # pairing, an anti-cyclic one swaps it.
    (_three_phase_bank("2.3.1", "2.3.1.0"), "DY_alt"),
] + [
    # Anti-cyclic on both windings: the pairing of the same bank on 1.2.3 nodes, swapped.
    (_three_phase_bank(nodes[conns[0]], nodes[conns[1]], conns, kvs, lead_lag),
     {("delta", "wye"): ("DY", "DY_alt"), ("wye", "delta"): ("YD_alt", "YD")}[conns][(kvs[0] > kvs[1]) != (lead_lag == "Lag")])
    for conns in (("delta", "wye"), ("wye", "delta")) for kvs in ((12.47, 0.48), (12.47, 24.94))
    for lead_lag in ("Lag", "Lead") for nodes in [{"delta": "1.3.2", "wye": "1.3.2.0"}]
] + [
    # Single-phase units: reversing either winding reverses the polarity, reversing both does
    # not. Polarity-consistent units are accepted (None: rejected).
    (_three_unit_bank(_WYE[wye], _DELTA[f"{pairing}{suffix}"], delta_primary),
     None if (wye == "wye_reversed") != (suffix == "_reversed") else f"{'DY' if delta_primary else 'YD'}{'_alt' if pairing == 'alt' else ''}")
    for delta_primary in (False, True) for pairing in ("std", "alt") for wye in _WYE for suffix in ("", "_reversed")
], ids=["rotated_alike"] + [
    f"anticyclic-{conns[0][0].upper()}{conns[1][0].upper()}-{'down' if kvs[0] > kvs[1] else 'up'}-{lead_lag}"
    for conns in (("delta", "wye"), ("wye", "delta")) for kvs in ((12.47, 0.48), (12.47, 24.94)) for lead_lag in ("Lag", "Lead")
] + [
    f"{'DY' if delta_primary else 'YD'}-{pairing}-{wye}-delta{suffix or '_ok'}"
    for delta_primary in (False, True) for pairing in ("std", "alt") for wye in _WYE for suffix in ("", "_reversed")
])
def test_delta_wye_node_orders_are_read_as_opendss_connects_them(tmp_path, transformer, expected):
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    if expected is None:
        with pytest.raises(ValueError, match="opposite polarity"):
            data_loader.to_circuit_data(feeder_root="src")
        return
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert [e["element_type"] for e in circuit_data if e["element_type"] != "line"] == [expected]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


def _wye_wye_units(primary, secondary, phases=(1, 2, 3)):
    """Single-phase wye-wye units on the given phases; primary(p)/secondary(p) give their nodes."""
    return "".join(
        f"New Transformer.t{p} phases=1 windings=2 XHL=4\n"
        f"~ wdg=1 bus=pri.{primary(p)} conn=wye kV=7.199557 kVA=166.667 %R=0.5\n"
        f"~ wdg=2 bus=sec.{secondary(p)} conn=wye kV=0.277128 kVA=166.667 %R=0.5\n"
        for p in phases
    )


_GROUNDED, _SPARE = (lambda p: f"{p}.0"), (lambda p: f"{p}.4")


@pytest.mark.parametrize("transformer", [
    _wye_wye_units(lambda p: f"0.{p}", _GROUNDED),
    _wye_wye_units(_GROUNDED, lambda p: f"0.{p}"),
    _wye_wye_units(lambda p: f"4.{p}", _GROUNDED),
    _wye_wye_units(_GROUNDED, lambda p: f"4.{p}"),
    _wye_wye_units(lambda p: f"4.{p}", _GROUNDED, phases=(1, 2)),
    _wye_wye_units(_SPARE, _GROUNDED).replace("bus=pri.1.4", "bus=pri.4.1"),
], ids=["primary", "secondary", "floating_primary", "floating_secondary", "floating_open_primary",
        "one_floating_unit"])
def test_wye_wye_units_of_opposite_polarity_are_rejected(tmp_path, transformer):
    # A wye winding written neutral first is reversed, and shifts the other winding by 180
    # degrees unless that one is reversed too, as for delta-wye units. Regression: such units
    # were parsed as an ordinary wye-wye bank.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    with pytest.raises(ValueError, match="opposite polarity"):
        data_loader.to_circuit_data(feeder_root="src")


def _split_phase_bank(secondary_2, secondary_3):
    """An open-wye open-delta bank: a split-phase (center-tap) unit on phase 1, a delta unit on phase 2."""
    return ("New Transformer.ta phases=1 windings=3 XHL=2 XHT=2 XLT=1.6\n"
            "~ wdg=1 bus=pri.1.0 conn=wye kV=7.2 kVA=50 %R=0.6\n"
            f"~ wdg=2 bus=sec.{secondary_2} conn=wye kV=0.12 kVA=50 %R=1.2\n"
            f"~ wdg=3 bus=sec.{secondary_3} conn=wye kV=0.12 kVA=50 %R=1.2\n"
            "New Transformer.tb phases=1 windings=2 XHL=2\n"
            "~ wdg=1 bus=pri.2.0 conn=wye kV=7.2 kVA=50 %R=0.6\n"
            "~ wdg=2 bus=sec.2.3 conn=delta kV=0.24 kVA=50 %R=0.6\n")


@pytest.mark.parametrize("transformer,match", [
    (_three_phase_bank("1.2.3", "2.3.1", ("wye", "wye")), "different phases or a different phase order"),
    (_three_phase_bank("1.2.3", "1.3.2", ("wye", "wye")), "different phases or a different phase order"),
    (_three_phase_bank("1.2.3", "2.3.1", ("delta", "delta")), "different phases or a different phase order"),
    (_three_phase_bank("1.2.3", "1.3.2", ("delta", "delta")), "different phases or a different phase order"),
    (_three_phase_bank("1.2", "2.1", ("wye", "wye")).replace("phases=3", "phases=2"),
     "different phases or a different phase order"),
    (_wye_wye_units(_GROUNDED, lambda p: f"{p % 3 + 1}.0", phases=(1,)), "different phases or a different phase order"),
    (_three_phase_bank("1.2", "2.1", ("delta", "delta")).replace("phases=3", "phases=1"), "opposite polarity"),
    (_three_phase_bank("1.2", "2.3", ("delta", "delta")).replace("phases=3", "phases=1"),
     "different phases or a different phase order"),
    (_split_phase_bank("1.0", "2.0"), "split-phase unit"),
    (_split_phase_bank("0.1", "2.0"), "split-phase unit"),
], ids=["wye_rotated", "wye_anticyclic", "delta_rotated", "delta_anticyclic", "two_phase_wye_swapped",
        "single_phase_wye_moved", "single_phase_delta_reversed", "single_phase_delta_moved",
        "split_phase_halves_in_phase", "split_phase_reversed_first_half"])
def test_like_windings_on_other_nodes_are_rejected(tmp_path, transformer, match):
    # The models read a winding's nodes as a set and connect phase p to phase p with the same
    # polarity, so a reversed winding, or one on other phases or in another order, would be
    # modeled as if it were on the same nodes. Regression: such transformers were accepted
    # and parsed as if their windings were on the same nodes.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    with pytest.raises(ValueError, match=match):
        data_loader.to_circuit_data(feeder_root="src")


@pytest.mark.parametrize("transformer,expected_type", [
    (_three_phase_bank("", "1.2.3", ("wye", "wye")).replace("bus=pri.", "bus=pri"), "YY"),
    (_three_phase_bank("1.2.3.0", "1.2.3", ("wye", "wye")), "YY"),
    (_three_phase_bank("1.2.3", "", ("delta", "delta")).replace("bus=sec.", "bus=sec"), "DD"),
    (_three_phase_bank("2", "2.0", ("wye", "wye")).replace("phases=3", "phases=1"), "YY"),
    (_split_phase_bank("1.0", "0.2"), "openY_openD_split"),
], ids=["bare_bus", "explicit_neutral", "bare_delta", "implicit_neutral", "split_phase"])
def test_like_windings_on_the_same_nodes_are_accepted(tmp_path, transformer, expected_type):
    # Nodes left out of a bus name are those OpenDSS connects by default.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert [e['element_type'] for e in circuit_data if e['element_type'] != 'line'] == [expected_type]


def _unequal(units):
    """The same bank with units of unequal leakage impedance (XHL, %R) and rating (kVA).

    With equal units, eliminating a floating neutral, y - (y 1)(1^T y) / (1^T y 1), is the same
    as projecting y on the zero-sum currents; with unequal ones it is not.
    """
    definitions = units.split("New Transformer.")[1:]
    return "".join(
        "New Transformer." + d.replace("XHL=4", f"XHL={xhl}").replace("%R=0.5", f"%R={r}").replace("kVA=166.667", f"kVA={kva}")
        for d, (xhl, r, kva) in zip(definitions, ((3, 0.4, 150), (4, 0.5, 166.667), (5.5, 0.7, 200)))
    )


@pytest.mark.parametrize("transformer,expected_type,expected_floating", [
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")), "YD", [True, False]),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta"), lead_lag="Lead"), "YD_alt", [True, False]),
    (_three_unit_bank(_SPARE, _DELTA["std"]), "YD", [True, False]),
    (_three_unit_bank(lambda p: f"{p}.1036", _DELTA["std"]), "YD", [True, False]),
    # Units written neutral first, i.e. reversed (their deltas too, for a consistent polarity).
    (_three_unit_bank(lambda p: f"4.{p}", _DELTA["std_reversed"]), "YD", [True, False]),
    (_three_unit_bank(lambda p: f"1036.{p}", _DELTA["std_reversed"]), "YD", [True, False]),
    (_three_phase_bank("1.2.3", "1.2.3.4"), "DY_alt", [False, True]),
    (_three_unit_bank(_SPARE, _DELTA["std"], delta_primary=True), "DY", [False, True]),
    (_three_phase_bank("1.2.3.4", "1.2.3.0", ("wye", "wye"), (12.47, 0.48)), "YY", [True, False]),
    (_three_phase_bank("1.2.3.0", "1.2.3.4", ("wye", "wye"), (12.47, 0.48)), "YY", [False, True]),
    (_three_phase_bank("1.2.3.4", "1.2.3.4", ("wye", "wye"), (12.47, 0.48)), "YY", [True, True]),
    (_wye_wye_units(_SPARE, _GROUNDED), "YY", [True, False]),
    (_wye_wye_units(_SPARE, _GROUNDED, phases=(1, 2)), "openY_openY", [True, False]),
    # Both windings written neutral first: reversing both does not reverse the polarity.
    (_wye_wye_units(lambda p: f"4.{p}", lambda p: f"0.{p}"), "YY", [True, False]),
    (_unequal(_three_unit_bank(_SPARE, _DELTA["std"])), "YD", [True, False]),
    (_unequal(_three_unit_bank(_SPARE, _DELTA["std"], delta_primary=True)), "DY", [False, True]),
    (_unequal(_wye_wye_units(_SPARE, _GROUNDED)), "YY", [True, False]),
    (_unequal(_wye_wye_units(_SPARE, _GROUNDED, phases=(1, 2))), "openY_openY", [True, False]),
    # Grounded: on node 0, or on a spare node with Rneut=0 (OpenDSS: through 1e6 S), which
    # also grounds the other units' neutrals on that node.
    (_three_phase_bank("1.2.3.0", "1.2.3", ("wye", "delta")), "YD", [False, False]),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")).replace("conn=wye", "conn=wye Rneut=0"), "YD", [False, False]),
    (_three_unit_bank(_SPARE, _DELTA["std"]).replace("bus=pri.1.4 conn=wye", "bus=pri.1.4 conn=wye Rneut=0"),
     "YD", [False, False]),
], ids=["YD", "YD_alt", "YD_units", "YD_units_multi_digit_node", "YD_units_neutral_first",
        "YD_units_neutral_first_multi_digit", "DY_alt", "DY_units", "YY_primary",
        "YY_secondary", "YY_both", "YY_units", "openY_openY_units", "YY_units_neutral_first",
        "YD_unequal_units", "DY_unequal_units",
        "YY_unequal_units", "openY_openY_unequal_units", "YD_node_0", "YD_Rneut_0", "YD_units_one_Rneut_0"])
def test_floating_wye_neutrals_are_read_and_modeled_as_opendss_does(tmp_path, transformer, expected_type, expected_floating):
    # A wye neutral on a spare node floats. Regression: it was grounded (with a warning).
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    transformers = [e for e in circuit_data if e["element_type"] != "line"]
    assert [e["element_type"] for e in transformers] == [expected_type]
    assert transformers[0]["floating_neutral"] == expected_floating
    assert all("_neutral_nodes" not in e for e in circuit_data)
    # OpenDSS grounds Rneut=0 through 1e6 S, not solidly.
    assert _series_y_mismatch(circuit_data, "src") < (1e-6 if "Rneut=0" in transformer else 1e-7)


def test_meters_and_controls_on_a_floating_bank_connect_nothing(tmp_path):
    # They name the terminal they watch, floating neutral included, but carry no current.
    # Regression: the check for elements on the neutral's node took them for connections.
    controls = ("New Monitor.m1 element=Transformer.t1 terminal=1\n"
                "New EnergyMeter.em1 element=Transformer.t1 terminal=1\n"
                "New Fuse.f1 MonitoredObj=Transformer.t1 MonitoredTerm=1\n"
                "New Recloser.rc1 MonitoredObj=Transformer.t1 MonitoredTerm=1\n")
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE,
        "Transformer.dss": _three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")),
        "Zmeters.dss": controls,  # compiled after the transformer they watch
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert [e["floating_neutral"] for e in circuit_data if e["element_type"] != "line"] == [[True, False]]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


@pytest.mark.parametrize("transformer,extra,error,match", [
    # Grounded through an impedance.
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")).replace("conn=wye", "conn=wye Rneut=10"), {},
     NotImplementedError, "Rneut=10"),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")).replace("conn=wye", "conn=wye Rneut=0 Xneut=2"), {},
     NotImplementedError, "Xneut=2"),
    # Written neutral first, the winding's neutral conductor is on its phase: Rneut would ground it.
    (_three_unit_bank(lambda p: f"4.{p}", _DELTA["std_reversed"]).replace("conn=wye", "conn=wye Rneut=0"), {},
     NotImplementedError, "neutral first"),
    # Written neutral first, a winding is reversed, which is checked for single-phase units of two
    # windings only. (On a three-phase winding, OpenDSS would take node 3 for the neutral.)
    ("New Transformer.t1 phases=1 windings=3 XHL=4 XHT=4 XLT=4\n~ wdg=1 bus=pri.4.1 conn=wye kV=7.2 kVA=50\n"
     "~ wdg=2 bus=sec.1.0 conn=wye kV=0.12 kVA=50\n~ wdg=3 bus=sec.0.2 conn=wye kV=0.12 kVA=50\n", {},
     NotImplementedError, "node 4"),
    (_three_phase_bank("4.1.2.3", "1.2.3.0", ("wye", "wye"), (12.47, 0.48)), {}, NotImplementedError, "node 4"),
    # Something else on the neutral's node: a conductor, a load, a transformer winding. (On a
    # node above 9 a conductor gets past the parser's own node check, which reads one digit.)
    (_three_phase_bank("1.2.3.1036", "1.2.3", ("wye", "delta")),
     {"Line2.dss": "New Line.n1 phases=1 bus1=pri.1036 bus2=far.1 units=km length=1\n"}, NotImplementedError, "Line.n1"),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")),
     {"Line2.dss": "New Line.n1 phases=1 bus1=pri.4 bus2=far.1 units=km length=1\n"}, NotImplementedError, "node 4"),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")),
     {"Load.dss": "New Load.l1 phases=1 bus1=pri.1.4 kV=12.47 kW=10\n"}, NotImplementedError, "Load.l1"),
    # A fault (neither a power delivery nor a power conversion element) grounding the neutral,
    # also written with a leading zero, as OpenDSS reads node numbers.
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")),
     {"Zfault.dss": "New Fault.ng phases=1 bus1=pri.4 r=0.0001\n"}, NotImplementedError, "Fault.ng"),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")),
     {"Zfault.dss": "New Fault.ng phases=1 bus1=pri.04 r=0.0001\n"}, NotImplementedError, "Fault.ng"),
    (_three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta"))
     + "New Transformer.g1 phases=1 windings=2 XHL=4\n~ wdg=1 bus=pri.4.0 conn=wye kV=7.2 kVA=50\n"
       "~ wdg=2 bus=aux.1.0 conn=wye kV=0.24 kVA=50\n", {}, NotImplementedError, "node 4"),
    # Units sharing a floating neutral but not one bank, or only some of a bank's units on it.
    (_three_unit_bank(_SPARE, _DELTA["std"]).replace("bus=sec.3.1", "bus=sec2.3.1"), {}, NotImplementedError,
     "exactly the units of one bank"),
    (_three_unit_bank(_SPARE, _DELTA["std"]).replace("bus=pri.3.4", "bus=pri.3.0"), {}, ValueError, "all ground"),
    # A lone unit on a floating neutral has no return path, and a two-phase transformer is
    # given a third winding (its impedance is on all three phases) for it to return through.
    (_wye_wye_units(_SPARE, _GROUNDED, phases=(1,)), {}, NotImplementedError, "no return path"),
    ("New Transformer.t1 phases=2 windings=2 XHL=4\n~ wdg=1 bus=pri.1.2.4 conn=wye kV=12.47 kVA=500 %R=0.5\n"
     "~ wdg=2 bus=sec.1.2.0 conn=wye kV=0.48 kVA=500 %R=0.5\n", {}, NotImplementedError, "two-phase"),
], ids=["Rneut", "Xneut", "Rneut_neutral_first", "neutral_first_three_windings", "neutral_first_three_phases",
        "line_on_multi_digit_neutral",
        "line_on_neutral", "load_on_neutral",
        "fault_on_neutral",
        "fault_on_zero_padded_neutral", "winding_on_neutral", "units_of_two_banks", "mixed_units", "lone_unit",
        "two_phase_transformer"])
def test_unsupported_floating_wye_neutrals_are_rejected(tmp_path, transformer, extra, error, match):
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer, **extra,
    }))
    with pytest.raises(error, match=match):
        data_loader.parse()
        data_loader.to_circuit_data(feeder_root="src")


def test_a_floating_bank_rated_0_kva_parses_and_takes_an_impedance(tmp_path):
    # The parser gives a transformer rated 0 kVA no impedance, which the models reject until it
    # is given one (as experiments/utility_feeder.py does). Regression: with its neutral floating,
    # parsing raised, so it could not be given one.
    transformer = _three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta")).replace("kVA=500", "kVA=0")
    data_loader = DataLoader(write_dss_feeder(tmp_path / "bank", {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    (bank,) = [e for e in circuit_data if e["element_type"] != "line"]
    assert bank["floating_neutral"] == [True, False] and not np.any(bank["series_impedance"])
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    with pytest.raises(ValueError, match="no series impedance on phases"):
        ldf.BIM_IV_model(circuit_data, node_list=node_list)
    bank["series_impedance"] = 1e-3 * np.eye(3)
    assert np.isfinite(ldf.BIM_IV_model(circuit_data, node_list=node_list)).all()
    # One unit of a bank rated 0 kVA: the models name the phase that has no impedance.
    # (Both windings: OpenDSS gives a winding rated 0 kVA the rating of the other one.)
    unit_1, unit_2, unit_3 = ("New Transformer." + d for d in _three_unit_bank(_SPARE, _DELTA["std"]).split("New Transformer.")[1:])
    units = unit_1 + unit_2.replace("kVA=166.667", "kVA=0") + unit_3
    data_loader = DataLoader(write_dss_feeder(tmp_path / "units", {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": units,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    with pytest.raises(ValueError, match=r"no series impedance on phases \[2\]"):
        ldf.BIM_IV_model(circuit_data, node_list=node_list)


@pytest.mark.parametrize("phases", [(1, 3), (3, 1), (2, 1)])
def test_open_wye_wye_bank_of_unequal_units_matches_opendss_in_any_order(tmp_path, phases):
    # Regression: units defined in descending phase order had their impedances swapped.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE,
        "Transformer.dss": _unequal(_wye_wye_units(_GROUNDED, _GROUNDED, phases=phases)),
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert [e["element_type"] for e in circuit_data if e["element_type"] != "line"] == ["openY_openY"]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


def test_transformer_taps_are_ignored_with_a_warning(tmp_path):
    # Turns ratios come from the rated kV, so taps other than 1 (such as saved regulator
    # positions) are left out. Regression: silently. The warning names no element.
    units = _wye_wye_units(_GROUNDED, _GROUNDED).replace("Transformer.t", "Transformer.regunit")
    tapped = units.replace("bus=sec.2.0", "bus=sec.2.0 tap=1.0125").replace("bus=sec.3.0", "bus=sec.3.0 tap=1.03125")
    circuits = {}
    for name, transformer in (("untapped", units), ("tapped", tapped)):
        data_loader = DataLoader(write_dss_feeder(tmp_path / name, {
            "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
        }))
        data_loader.parse()
        if name == "tapped":
            with pytest.warns(UserWarning, match=r"2 transformer\(s\) have taps other than 1 \(from 1.0125 to 1.03125\)") as record:
                circuits[name] = data_loader.to_circuit_data(feeder_root="src")
            assert not any("regunit" in str(w.message) for w in record)
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=".*taps")
                circuits[name] = data_loader.to_circuit_data(feeder_root="src")
    assert len(circuits["tapped"]) == len(circuits["untapped"])
    for tapped_edge, edge in zip(circuits["tapped"], circuits["untapped"]):
        assert tapped_edge["turns_ratio"] == edge["turns_ratio"]
        assert np.array_equal(tapped_edge["series_impedance"], edge["series_impedance"])


def test_two_phase_transformers(tmp_path):
    # A two-phase wye winding is rated in line-to-line kV and total kVA, as a three-phase one.
    # Regression: its impedance base was that of a single-phase winding, 1.5 times too large.
    # (The primary bus has two phases: the parser gives a lone transformer a fictitious winding
    # on its third phase, which carries no current, but which SystemY would not have.)
    line = ("New Line.l1 phases=2 bus1=src.1.2 bus2=pri.1.2 units=km length=2\n"
            "~ rmatrix=[0.35 | 0.16 0.35] xmatrix=[0.80 | 0.42 0.80] cmatrix=[0 | 0 0]\n")
    transformer = ("New Transformer.t1 phases=2 windings=2 XHL=4\n"
                   "~ wdg=1 bus=pri.1.2.0 conn=wye kV=12.47 kVA=300 %R=0.5\n"
                   "~ wdg=2 bus=sec.1.2.0 conn=wye kV=0.48 kVA=300 %R=0.5\n")
    data_loader = DataLoader(write_dss_feeder(tmp_path / "wye", {
        "Vsource.dss": _VSOURCE, "Line.dss": line, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert _series_y_mismatch(circuit_data, "src") < 1e-7
    # OpenDSS gives a two-phase delta winding a grounded third conductor, so that one of its
    # windings is from phase to ground.
    data_loader = DataLoader(write_dss_feeder(tmp_path / "delta", {
        "Vsource.dss": _VSOURCE, "Line.dss": line,
        "Transformer.dss": transformer.replace("pri.1.2.0 conn=wye", "pri.1.2 conn=delta"),
    }))
    data_loader.parse()
    with pytest.raises(NotImplementedError, match="two-phase transformer with a delta winding"):
        data_loader.to_circuit_data(feeder_root="src")


def test_disabled_elements_are_left_out(tmp_path):
    # OpenDSS leaves a disabled element out of the circuit. Regression: parsing failed on its
    # check for isolated branches, which lists disabled elements, and disabled loads counted.
    disabled = " enabled=no\n"
    data_loader = DataLoader(write_dss_feeder(tmp_path / "all", {
        "Vsource.dss": _VSOURCE,
        "Line.dss": _LINE + "New Line.l2 phases=3 bus1=src.1.2.3 bus2=pri.1.2.3 units=km length=1" + disabled,
        # A bank whose neutral floats: a disabled element on the neutral connects nothing.
        "Transformer.dss": _three_phase_bank("1.2.3.4", "1.2.3", ("wye", "delta"))
                           + _three_phase_bank("1.2.3", "1.2.3").replace("Transformer.t1", "Transformer.t2")
                                                                 .replace("XHL=", "enabled=no XHL="),
        "Load.dss": "New Load.on bus1=sec.1.2 phases=1 conn=delta kV=0.48 kW=10\n"
                    "New Load.off bus1=sec.2.3 phases=1 conn=delta kV=0.48 kW=500" + disabled
                    + "New Load.neutral bus1=pri.4 phases=1 kV=7.2 kW=1" + disabled,
        "Capacitor.dss": "New Capacitor.c1 bus1=pri phases=3 kV=12.47 kvar=300" + disabled,
        "Reactor.dss": "New Reactor.r1 phases=3 bus1=pri bus2=far R=0.01 X=0.02" + disabled
                       + "New Reactor.r2 phases=3 bus1=pri bus2=tie R=0.01 X=0.02\n",
        # A disabled control does not open its reactor.
        "SwitchPositions.dss": "New SwtControl.c1 SwitchedObj=Reactor.r1 Normal=close\n"
                               "New SwtControl.c2 SwitchedObj=Reactor.r2 Normal=open" + disabled,
    }))
    dss_data = data_loader.parse()
    assert list(dss_data["loads"]) == ["on"] and not dss_data["capacitors"] and list(dss_data["reactors"]) == ["r2"]
    assert list(dss_data["lines"]) == ["l1"] and list(dss_data["transformers"]) == ["t1"]
    assert not dss_data["swt_control"]
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert sorted(e["element_name"] for e in circuit_data) == ["l1", "r2", "t1"]
    assert next(e for e in circuit_data if e["element_name"] == "t1")["floating_neutral"] == [True, False]
    assert _series_y_mismatch(circuit_data, "src") < 1e-7
    # An enabled element that only a disabled one connects is isolated.
    data_loader = DataLoader(write_dss_feeder(tmp_path / "isolated", {
        "Vsource.dss": _VSOURCE,
        "Line.dss": _LINE + "New Line.l2 phases=3 bus1=pri.1.2.3 bus2=far.1.2.3 units=km length=1" + disabled
                    + "New Line.l3 phases=3 bus1=far.1.2.3 bus2=end.1.2.3 units=km length=1\n",
    }))
    with pytest.raises(AssertionError, match="l3"):
        data_loader.parse()


@pytest.mark.parametrize("files,element", [
    ({"Line2.dss": "New Line.l2 phases=1 bus1=pri.12 bus2=far.12 units=km length=1\n"}, "Line.l2"),
    ({"Line2.dss": "New Line.l2 phases=1 bus1=pri.1 bus2=far.04 units=km length=1\n"}, "Line.l2"),
    ({"Load.dss": "New Load.ld bus1=pri.1.2.3.10 phases=3 kV=12.47 kW=10\n"}, "Load.ld"),
    ({"Capacitor.dss": "New Capacitor.c1 bus1=pri.1.2.3.10 phases=3 kV=12.47 kvar=300\n"}, "Capacitor.c1"),
    ({"Reactor.dss": "New Reactor.r1 phases=1 bus1=pri.1 bus2=far.11 R=0.01 X=0.02\n"}, "Reactor.r1"),
    ({"Transformer.dss": _three_phase_bank("1.2.3.10", "1.2.3", ("delta", "wye"))}, "Transformer.t1"),
], ids=["line_node_12", "line_node_04", "wye_load_neutral_10", "wye_capacitor_neutral_10", "reactor_node_11",
        "delta_winding_node_10"])
def test_conductors_on_spare_nodes_are_rejected(tmp_path, files, element):
    # The models have nodes 1-3 and ground. Regression: a node of two or more digits at the end
    # of a bus name was stripped with a warning, so a line on node 12 went on phase 1, and a wye
    # load with its neutral on node 10 (ungrounded) became a grounded one.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {"Vsource.dss": _VSOURCE, "Line.dss": _LINE, **files}))
    with pytest.raises(NotImplementedError, match=rf"{element} on .*: a conductor on node (12|4|10|11) "):
        data_loader.parse()


def _load_side_feeder(tmp_path, branches, root="src"):
    """Parse the base feeder plus ``branches`` (a Line.dss addition), and compare it with OpenDSS."""
    data_loader = DataLoader(write_dss_feeder(tmp_path, {"Vsource.dss": _VSOURCE, "Line.dss": _LINE + branches}))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root=root)
    return circuit_data, {e["element_name"]: (e["source"], e["target"]) for e in circuit_data}


def test_lines_defined_from_their_load_side_are_turned_around(tmp_path):
    # Seen from the voltage source, a line written bus1=load side, bus2=source side is turned
    # around. Regression: the feeder was taken by following bus1 -> bus2 from the root, so such
    # a line was silently dropped, with everything behind it.
    line = "units=km length=1 rmatrix=[0.35 | 0.16 0.35 | 0.16 0.16 0.35] xmatrix=[0.80 | 0.42 0.80 | 0.38 0.42 0.80] cmatrix=[0 | 0 0 | 0 0 0]\n"
    branches = (f"New Line.back1 phases=3 bus1=far.1.2.3 bus2=pri.1.2.3 {line}"     # turned around
                f"New Line.back2 phases=3 bus1=end.1.2.3 bus2=far.1.2.3 {line}"     # behind it, also turned around
                f"New Line.fwd phases=3 bus1=end.1.2.3 bus2=tip.1.2.3 {line}"       # behind both, as written
                "New Reactor.sw phases=3 bus1=side.1.2.3 bus2=pri.1.2.3 R=0.001 X=0\n")
    circuit_data, ends = _load_side_feeder(tmp_path / "src_root", branches)
    assert ends == {"l1": ("src", "pri"), "back1": ("pri", "far"), "back2": ("far", "end"),
                    "fwd": ("end", "tip"), "sw": ("pri", "side")}
    assert _series_y_mismatch(circuit_data, "src") < 1e-7
    # A root below the source: what is above it (l1) is not turned around into the feeder.
    _, ends = _load_side_feeder(tmp_path / "pri_root", branches, root="pri")
    assert ends == {"back1": ("pri", "far"), "back2": ("far", "end"), "fwd": ("end", "tip"), "sw": ("pri", "side")}


def test_transformer_defined_from_its_load_side_is_rejected(tmp_path):
    # Turning a transformer around would swap its windings, which is not done.
    transformer = _three_phase_bank("1.2.3", "1.2.3", ("wye", "wye"), (12.47, 0.48)).replace(
        "bus=pri.", "bus=PRIMARY.").replace("bus=sec.", "bus=pri.").replace("bus=PRIMARY.", "bus=sec.")
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Transformer.dss": transformer,
    }))
    data_loader.parse()
    with pytest.raises(NotImplementedError, match="Transformer t1 has winding 1 on bus sec"):
        data_loader.to_circuit_data(feeder_root="src")


def test_zero_impedance_and_open_reactors(tmp_path):
    # OpenDSS gives a zero-impedance reactor no admittance (NaN): it stays a zero impedance.
    reactors = "New Reactor.jumper phases=3 bus1=pri.1.2.3 bus2=far.1.2.3 R=0 X=0\n"
    data_loader = DataLoader(write_dss_feeder(tmp_path / "zero", {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Reactor.dss": reactors,
    }))
    dss_data = data_loader.parse()
    np.testing.assert_array_equal(dss_data["reactors"]["jumper"]["Z"], np.zeros((3, 3)))
    # One conductor open: the series admittance is singular, which the models cannot represent.
    data_loader = DataLoader(write_dss_feeder(tmp_path / "open", {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE,
        "Reactor.dss": "New Reactor.sw phases=3 bus1=pri.1.2.3 bus2=far.1.2.3 R=0.001 X=0\n",
        "SwitchPositions.dss": "Open Reactor.sw 2 1\n",
    }))
    with pytest.raises(ValueError, match="open conductor"):
        data_loader.parse()
    # A shunt reactor (bus2 left out, i.e. to ground) is not a branch.
    data_loader = DataLoader(write_dss_feeder(tmp_path / "shunt", {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE,
        "Reactor.dss": "New Reactor.shunt phases=3 bus1=pri kvar=100\n",
    }))
    with pytest.raises(ValueError, match="shunt reactor"):
        data_loader.parse()


@pytest.mark.parametrize("reactor", [
    "New Reactor.r1 phases=3 bus1=pri.1.2.3 bus2=far.1.2.3 Z1=[0.1 0.2] Z0=[0.3 0.6]\n",
    # Z2 != Z1 makes the impedance matrix non-symmetric.
    "New Reactor.r1 phases=3 bus1=pri.1.2.3 bus2=far.1.2.3 Z1=[0.1 0.2] Z2=[0.12 0.25] Z0=[0.3 0.6]\n",
    # Nodes in descending order, with unequal self-impedances.
    "New Reactor.r1 phases=2 bus1=pri.3.1 bus2=far.3.1 Rmatrix=[0.1 | 0.05 0.3] Xmatrix=[0.2 | 0.1 0.5]\n",
    # A bare bus name connects nodes 1, 2, 3.
    "New Reactor.r1 phases=3 bus1=pri bus2=far R=0.01 X=0.02\n",
], ids=["sequence_impedances", "unequal_sequence_impedances", "impedance_matrices", "bare_buses"])
def test_reactor_impedance_matches_opendss_however_it_is_given(tmp_path, reactor):
    # Regression: only R and X were read, which for these specifications are OpenDSS's default
    # reactance (1555 ohm here), so the reactor became an open circuit.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE, "Line.dss": _LINE, "Reactor.dss": reactor,
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


def test_switch_controls_open_and_close_reactors(tmp_path):
    # Normally-open switches are left out; closed ones are series impedances on their phases.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE,
        "Line.dss": _LINE,
        "Reactor.dss": (
            "New Reactor.closed phases=1 bus1=pri.3 bus2=fused.3 R=0.001 X=0\n"
            "New Reactor.open phases=3 bus1=pri.1.2.3 bus2=tie.1.2.3 R=0.001 X=0\n"
        ),
        # Not named after the controls: DataLoader skips files named *swt*, *device*, ...
        "SwitchPositions.dss": (
            "New SwtControl.c1 SwitchedObj=Reactor.closed Normal=close\n"
            "New SwtControl.c2 SwitchedObj=Reactor.open Normal=open\n"
        ),
    }))
    dss_data = data_loader.parse()
    assert set(dss_data["swt_control"]) == {"c1", "c2"}
    circuit_data = data_loader.to_circuit_data(feeder_root="src")

    assert "open" not in {e["element_name"] for e in circuit_data}
    closed = next(e for e in circuit_data if e["element_name"] == "closed")
    expected = np.zeros((3, 3), dtype=complex)
    expected[2, 2] = 0.001
    np.testing.assert_allclose(closed["series_impedance"], expected, rtol=1e-12, atol=0)


def test_single_phase_reactor_has_impedance_on_its_phase_only(tmp_path):
    """A single-phase Reactor (switch or fuse) is a series impedance on its own phase only.

    Regression: Reactors were given the same impedance on all three phases, so the models
    rejected any single-phase one (validate_line_phase_structure).
    """
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": _VSOURCE,
        "Line.dss": _LINE + "New Line.l2 phases=1 bus1=pri.2 bus2=lat.2 units=km length=1 rmatrix=[0.5] xmatrix=[0.9] cmatrix=[0]\n",
        "Reactor.dss": "New Reactor.sw1 phases=1 bus1=lat.2 bus2=fused.2 R=0.001 X=0.0001\n",
        "Load.dss": "New Load.ld1 bus1=fused.2 phases=1 conn=wye kV=7.2 kW=50 kvar=10\n",
    }))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")

    switch = next(e for e in circuit_data if e["element_name"] == "sw1")
    expected = np.zeros((3, 3), dtype=complex)
    expected[1, 1] = 0.001 + 0.0001j
    np.testing.assert_allclose(switch["series_impedance"], expected, rtol=1e-12, atol=0)
    assert _series_y_mismatch(circuit_data, "src") < 1e-7


def test_determine_valid_phases_does_not_depend_on_edge_order():
    # Regression: listed before the parent edge of bus "a", the single-phase lateral used to
    # restrict "a" to phase 1, and the two-phase lateral after it was then rejected.
    circuit_data = [
        {"source": "a", "target": "b", "element_type": "line", "phases": (1,)},
        {"source": "a", "target": "c", "element_type": "line", "phases": (2, 3)},
        {"source": "src", "target": "a", "element_type": "line", "phases": (1, 2, 3)},
    ]
    node_list = ["src", "a", "b", "c"]
    bus_phases, branch_phases = ldf.determine_valid_phases(circuit_data, node_list)
    assert bus_phases == {"src": [1, 2, 3], "a": [1, 2, 3], "b": [1], "c": [2, 3]}
    assert branch_phases == {("a", "b"): [1], ("a", "c"): [2, 3], ("src", "a"): [1, 2, 3]}
    for order in itertools.permutations(circuit_data):
        assert ldf.determine_valid_phases(list(order), node_list) == (bus_phases, branch_phases)


@pytest.mark.parametrize("feeder_name,root", [("IEEE_123_Bus-DY", "150"), ("34Bus-DY", "sourcebus")])
def test_determine_valid_phases_of_a_feeder_does_not_depend_on_edge_order(feeder_name, root):
    data_loader = DataLoader(feeder(feeder_name))
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root=root)
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    expected = ldf.determine_valid_phases(circuit_data, node_list)
    assert ldf.determine_valid_phases(circuit_data[::-1], node_list) == expected


def test_determine_valid_phases_rejects_a_phase_missing_upstream():
    circuit_data = [
        {"source": "a", "target": "b", "element_type": "line", "phases": (3,)},
        {"source": "src", "target": "a", "element_type": "line", "phases": (1, 2)},
    ]
    with pytest.raises(ValueError, match="restricted to"):
        ldf.determine_valid_phases(circuit_data, ["src", "a", "b"])


@pytest.mark.parametrize("suffix,amps", [(None, 300), ("", 300), ("_lv", 200), ("_LV", 200)])
def test_secondary_conductor_suffix_breaks_ties_regardless_of_case(tmp_path, suffix, amps):
    # Both conductors start with the LineCode's name; only the suffix favours the secondary one.
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": "Edit Vsource.source bus1=src basekv=12.47 pu=1.0 angle=0 phases=3\n",
        "WireData.dss": (
            "New WireData.4_0_AL_LV NormAmps=200 Rac=0.1 Runits=mi GMRac=0.01 GMRUnits=ft Radius=0.3 Radunits=in\n"
            "New WireData.4_0_AL_XLPE_LONGNAME NormAmps=300 Rac=0.1 Runits=mi GMRac=0.01 GMRUnits=ft Radius=0.3 Radunits=in\n"),
        "LineCode.dss": "New LineCode.4_0_AL nphases=3 units=km r1=0.3 x1=0.4 r0=0.9 x0=1.2 c1=0 c0=0\n",
        "Line.dss": "New Line.l1 phases=3 bus1=src.1.2.3 bus2=b1.1.2.3 linecode=4_0_AL length=1 units=km\n",
    }), secondary_conductor_suffix=suffix)
    data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    (line,) = [b for b in circuit_data if b["element_type"] == "line"]
    assert line["S_rating"] == pytest.approx(amps * 12.47 / np.sqrt(3))   # ampacity times bus base kV (L-N)


if __name__ == "__main__":
    # test_dss_parser()
    test_compare_y_matrices()
