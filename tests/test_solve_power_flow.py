"""Backward-forward-sweep power flow: convergence and consistency with the BIM model.

The BFS solver and the admittance (BIM) model are two independent implementations of
the same physics, so a converged BFS solution must satisfy I_bus = Y @ V and must
reproduce the branch currents computed from nodal voltages. These are the checks that
catch sign, ordering and transformer-connection errors in either implementation.
"""

import networkx as nx
import numpy as np
import pytest

import three_phase_lindistflow as ldf
from three_phase_lindistflow import DataLoader
from three_phase_lindistflow import solve_power_flow, generate_dataset
from three_phase_lindistflow import build_imbalanced_load_profile
from conftest import feeder, write_dss_feeder

from altdss import altdss

# Skewed phase weights: a balanced profile would not exercise the unbalanced paths.
PHASE_WEIGHTS = np.array([1.3, 0.9, 0.8], dtype=float)


def _solve(feeder_name, root):
    data_loader = DataLoader(feeder(feeder_name))
    dss_data = data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root=root)

    graph, node_list, _, root_node = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(
        root_node=root_node, graph=graph, circuit_data=circuit_data, node_list=node_list
    )
    node2idx = {node: k for k, node in enumerate(node_list)}
    root_node_voltage = dss_data["voltage_source"] * 1e3 / np.sqrt(3) * ldf.pos_seq

    p_nonroot, q_nonroot = build_imbalanced_load_profile(dss_data, node_list, PHASE_WEIGHTS.copy())
    p = np.concatenate([np.zeros((1, 3)), p_nonroot], axis=0).reshape(-1)
    q = np.concatenate([np.zeros((1, 3)), q_nonroot], axis=0).reshape(-1)

    V_nominal = ldf.compute_nominal_complex_voltages_from_turns_ratio(
        graph, node_list, root_node_voltage, circuit_dict, node2idx
    ).reshape(-1)
    V, I_bus, I_branch, converged = solve_power_flow(
        circuit_data, p, q, slack_bus=0, node_list=node_list,
        V_init=V_nominal, rtol=1e-12, max_iter=100,
    )
    return circuit_data, node_list, V, I_bus, I_branch, converged, V_nominal, (p, q)


@pytest.mark.parametrize("feeder_name,root", [
    ("tiny_dy_dy_line_3phase", "bus0"),
    ("IEEE_123_Bus-DY", "150"),
])
def test_bfs_converges_and_matches_bim(feeder_name, root):
    circuit_data, node_list, V, I_bus, I_branch, converged, _, _ = _solve(feeder_name, root)
    n_nodes, n_branches = len(node_list), len(circuit_data)

    assert converged, f"{feeder_name}: BFS power flow did not converge"
    assert V.shape == (n_nodes * 3,)
    assert I_bus.shape == (n_nodes * 3,)
    assert I_branch.shape == (n_branches * 3,)
    assert np.isfinite(V).all() and np.isfinite(I_bus).all() and np.isfinite(I_branch).all()

    # Branch currents from the BFS sweep must equal those implied by the nodal voltages.
    _, branch_source_current = ldf.compute_branch_power_flow(circuit_data, node_list, V.reshape(-1, 3))
    branch_residual = np.abs(I_branch.reshape(-1, 3) - branch_source_current)
    worst = int(np.argmax(branch_residual.max(axis=1)))
    assert np.allclose(I_branch.reshape(-1, 3), branch_source_current, rtol=1e-6, atol=1e-6), (
        f"{feeder_name}: worst branch {worst} "
        f"({circuit_data[worst].get('element_name', '?')}, {circuit_data[worst]['element_type']}) "
        f"BFS={I_branch.reshape(-1, 3)[worst]} vs BIM={branch_source_current[worst]}"
    )

    # The converged solution must satisfy the network admittance equation.
    Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)
    nodal_residual = np.abs(I_bus - Y @ V).reshape(-1, 3)
    worst_node = int(np.argmax(nodal_residual.max(axis=1)))
    assert np.allclose(I_bus, Y @ V, rtol=1e-6, atol=1e-6), (
        f"{feeder_name}: worst node {worst_node} ({node_list[worst_node]}) "
        f"I_bus={I_bus.reshape(-1, 3)[worst_node]} vs (Y@V)={(Y @ V).reshape(-1, 3)[worst_node]}"
    )


def test_generate_dataset_shapes():
    """generate_dataset stacks per-scenario solutions into arrays."""
    circuit_data, node_list, _, _, _, _, V_nominal, (p, q) = _solve("tiny_dy_dy_line_3phase", "bus0")
    n_nodes = len(node_list)
    # Perturb the converged load profile rather than sampling from scratch: the solver's
    # default flat start is 1.0 V, which cannot converge on a network expressed in volts.
    rng = np.random.default_rng(0)
    scales = 1.0 + 0.1 * rng.standard_normal((2, 1))
    p_samples = p[None, :] * scales
    q_samples = q[None, :] * scales

    dataset = generate_dataset(
        circuit_data, p_samples, q_samples, slack_bus=0, node_list=node_list,
        V_init=V_nominal, rtol=1e-8, max_iter=200,
    )
    assert len(dataset["p"]) == 2, "a scenario failed to converge and was silently dropped"
    assert dataset["p"].shape == (2, n_nodes * 3)
    assert dataset["V"].shape == (2, n_nodes * 3)
    assert dataset["I_bus"].shape == (2, n_nodes * 3)
    assert dataset["I_branch"].shape == (2, len(circuit_data) * 3)


# One physical 500 kVA, 4.16 kV : 480 V transformer, 1% + j4%, written as each connection.
# turns_ratio is the winding voltage ratio, and series_impedance is per primary winding:
# a delta winding sees V_LL and carries S/3, so its base is three times the wye base.
_XFMR_Z_WYE = (0.01 + 0.04j) * 4.16e3 ** 2 / 500e3
_XFMR_CONNECTIONS = {
    "YY": (4160 / 480, _XFMR_Z_WYE),
    "DY_alt": (4160 / (480 / np.sqrt(3)), 3 * _XFMR_Z_WYE),
    "DD": (4160 / 480, 3 * _XFMR_Z_WYE),
    "YD": (4160 / np.sqrt(3) / 480, _XFMR_Z_WYE),
    "YD_alt": (4160 / np.sqrt(3) / 480, _XFMR_Z_WYE),
}


def test_bfs_off_nominal_transformers_match_bim_and_each_other():
    # A balanced load sees the same voltage drop through every connection; the phase shift
    # of DY does not change magnitudes. Regression: the DD backward sweep once skipped the
    # division by the turns ratio, which only shows when the ratio is not 1.
    v_lv_pu = {}
    for element_type, (turns_ratio, z) in _XFMR_CONNECTIONS.items():
        circuit_data = [{"element_type": element_type, "source": "hv", "target": "lv",
                         "turns_ratio": turns_ratio, "series_impedance": np.eye(3) * z}]
        graph, node_list, _, root = ldf.check_network_validity(circuit_data)
        circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
        V_nominal = ldf.compute_nominal_complex_voltages_from_turns_ratio(
            graph, node_list, 4160 / np.sqrt(3) * ldf.pos_seq, circuit_dict, {n: k for k, n in enumerate(node_list)}
        ).reshape(-1)
        p, q = np.zeros((2, 3)), np.zeros((2, 3))
        p[node_list.index("lv")], q[node_list.index("lv")] = -100e3, -100e3 / 3
        V, I_bus, _, converged = solve_power_flow(
            circuit_data, p.reshape(-1), q.reshape(-1), slack_bus=0, node_list=node_list,
            V_init=V_nominal, rtol=1e-12, max_iter=100,
        )
        assert converged, element_type
        Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)
        np.testing.assert_allclose(I_bus, Y @ V, rtol=0, atol=1e-6 * np.abs(I_bus).max(), err_msg=element_type)
        v_lv_pu[element_type] = np.abs(V.reshape(-1, 3)[node_list.index("lv")]) / (480 / np.sqrt(3))
    for element_type, pu in v_lv_pu.items():
        np.testing.assert_allclose(pu, v_lv_pu["YY"], rtol=1e-9, err_msg=element_type)


# A wye-delta bank (5 MVA, 12.47 kV : 480 V, 1% + j4%), built as one three-phase transformer
# (parsed as YD, or as YD_alt with LeadLag=Lead) or as three single-phase units. Its wye
# neutral is grounded (node 0), or floats (on node 4).
_THREE_PHASE_WYE_DELTA = (
    "New Transformer.t1 phases=3 windings=2 XHL=4 {extra}\n"
    "~ wdg=1 bus=pri.1.2.3.{neutral} conn=wye kV=12.47 kVA=5000 %R=0.5\n"
    "~ wdg=2 bus=sec.1.2.3 conn=delta kV=0.48 kVA=5000 %R=0.5\n"
)
_WYE_DELTA_UNITS = "".join(
    f"New Transformer.t{p} phases=1 windings=2 XHL=4\n"
    f"~ wdg=1 bus=pri.{p}.{{neutral}} conn=wye kV=7.199557 kVA=1666.667 %R=0.5\n"
    f"~ wdg=2 bus=sec.{p}.{p % 3 + 1} conn=delta kV=0.48 kVA=1666.667 %R=0.5\n"
    for p in (1, 2, 3)
)
_WYE_DELTA_BANKS = {
    "three_phase": _THREE_PHASE_WYE_DELTA.format(extra="", neutral=0),
    "three_phase_lead": _THREE_PHASE_WYE_DELTA.format(extra="LeadLag=Lead", neutral=0),
    "single_phase_units": _WYE_DELTA_UNITS.format(neutral=0),
    "three_phase_floating": _THREE_PHASE_WYE_DELTA.format(extra="", neutral=4),
    "single_phase_units_floating": _WYE_DELTA_UNITS.format(neutral=4),
}
_LINE_TO_PRIMARY = (
    "New Line.l1 phases=3 bus1={bus}.1.2.3 bus2=pri.1.2.3 units=km length=2\n"
    "~ rmatrix=[0.35 | 0.16 0.35 | 0.16 0.16 0.35] xmatrix=[0.80 | 0.42 0.80 | 0.38 0.42 0.80]"
    " cmatrix=[0 | 0 0 | 0 0 0]\n"
)
# What feeds the bank's 2 km line: the 12.47 kV source itself, or a 69 kV source through a
# delta-wye substation bank and a wye-wye bank, which the zero-sequence impedance seen by the
# bank is referred through.
_WYE_DELTA_UPSTREAM = {
    "line": (12.47, "src", ""),
    "substation": (69.0, "reg", (
        "New Transformer.sub phases=3 windings=2 XHL=8\n"
        "~ wdg=1 bus=src.1.2.3 conn=delta kV=69 kVA=10000 %R=0.5\n"
        "~ wdg=2 bus=mv.1.2.3.0 conn=wye kV=24.94 kVA=10000 %R=0.5\n"
        "New Transformer.reg phases=3 windings=2 XHL=1\n"
        "~ wdg=1 bus=mv.1.2.3.0 conn=wye kV=24.94 kVA=10000 %R=0.2\n"
        "~ wdg=2 bus=reg.1.2.3.0 conn=wye kV=12.47 kVA=10000 %R=0.2\n"
    )),
}
_CONSTANT_PQ = "model=1 vminpu=0.5 vmaxpu=1.5"
_WYE_DELTA_LOADS = {
    # Unbalanced primary load: the bank draws a zero-sequence current circulating in its delta.
    "unbalanced_primary": "".join(
        f"New Load.p{p} bus1=pri.{p} phases=1 conn=wye kV=7.199557 kW={kw} kvar={kw / 3} {_CONSTANT_PQ}\n"
        for p, kw in zip((1, 2, 3), (300, 20, 50))
    ),
    "balanced_secondary": f"New Load.s1 bus1=sec.1.2.3 phases=3 conn=delta kV=0.48 kW=300 kvar=100 {_CONSTANT_PQ}\n",
}


@pytest.mark.parametrize("bank", sorted(_WYE_DELTA_BANKS))
@pytest.mark.parametrize("loads", sorted(_WYE_DELTA_LOADS))
@pytest.mark.parametrize("upstream", sorted(_WYE_DELTA_UPSTREAM))
def test_bfs_wye_delta_matches_opendss(tmp_path, bank, loads, upstream):
    """The power flow through a wye-delta bank reproduces OpenDSS.

    With an unbalanced primary, a grounded wye draws a zero-sequence current that
    circulates in the delta. This bank is stiff: its zero-sequence impedance is below that
    of the network feeding it, so updating that current from the previous sweep's voltage
    alone diverges, and a wrong upstream impedance slows the compensated update down past
    the iteration budget below. A floating wye draws none.
    """
    source_kv, line_from, upstream_transformers = _WYE_DELTA_UPSTREAM[upstream]
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": f"Edit Vsource.source bus1=src basekv={source_kv} pu=1.0 angle=0 phases=3\n",
        "Line.dss": _LINE_TO_PRIMARY.format(bus=line_from),
        "Transformer.dss": upstream_transformers + _WYE_DELTA_BANKS[bank],
        "Load.dss": _WYE_DELTA_LOADS[loads],
    }))
    dss_data = data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    altdss("Set tolerance=1e-9")
    altdss("Set maxiterations=1000")
    altdss.Solution.Solve()
    assert altdss.Solution.Converged
    opendss = dict(zip((node.lower() for node in altdss.YNodeOrder()), np.asarray(altdss.YNodeVarray())))
    v_opendss = {bus: np.array([opendss[f"{bus}.{p}"] for p in (1, 2, 3)]) for bus in ("src", "pri", "sec")}

    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
    node2idx = {node: k for k, node in enumerate(node_list)}
    V_init = ldf.compute_nominal_complex_voltages_from_turns_ratio(
        graph, node_list, source_kv * 1e3 / np.sqrt(3) * ldf.pos_seq, circuit_dict, node2idx
    )
    # Even its "ideal" source model leaves OpenDSS's source bus about 1e-5 off nominal.
    V_init[node2idx["src"]] = v_opendss["src"]
    p, q = build_imbalanced_load_profile(dss_data, node_list, np.ones(3))
    p, q = np.vstack([np.zeros((1, 3)), p]), np.vstack([np.zeros((1, 3)), q])
    V, I_bus, I_branch, converged = solve_power_flow(
        circuit_data, p.reshape(-1), q.reshape(-1), slack_bus=0, node_list=node_list,
        V_init=V_init.reshape(-1), rtol=1e-12, max_iter=30,
    )
    assert converged
    V = V.reshape(-1, 3)

    v_pri = v_opendss["pri"]
    np.testing.assert_allclose(V[node2idx["pri"]], v_pri, rtol=0, atol=1e-6 * np.abs(v_pri).max())
    # The delta secondary has no ground reference, so compare its line-to-line voltages.
    v_sec_ll = ldf.Gamma @ v_opendss["sec"]
    np.testing.assert_allclose(ldf.Gamma @ V[node2idx["sec"]], v_sec_ll, rtol=0, atol=1e-6 * np.abs(v_sec_ll).max())
    banks = [e for e in circuit_data if e["source"] == "pri"]
    assert [e["element_type"] for e in banks] == (["YD_alt"] if bank == "three_phase_lead" else ["YD"])
    assert banks[0]["floating_neutral"] == [bank.endswith("floating"), False]
    _, branch_current = ldf.compute_branch_power_flow(circuit_data, node_list, V)
    np.testing.assert_allclose(branch_current, I_branch.reshape(-1, 3), rtol=0, atol=1e-6 * np.abs(I_branch).max())
    bank_current = I_branch.reshape(-1, 3)[[e["source"] for e in circuit_data].index("pri")]
    if bank.endswith("floating"):
        assert abs(bank_current.sum()) < 1e-9 * np.abs(I_branch).max(), "a floating wye draws no zero sequence"
    elif loads == "unbalanced_primary":
        assert abs(bank_current.sum()) / 3 > 5.0, "the grounded wye should draw a zero-sequence current"


def _wye_wye_bank(primary_neutral, secondary_neutral, phases=(1, 2, 3)):
    if len(phases) == 3:
        return ("New Transformer.t1 phases=3 windings=2 XHL=4\n"
                f"~ wdg=1 bus=pri.1.2.3.{primary_neutral} conn=wye kV=12.47 kVA=500 %R=0.5\n"
                f"~ wdg=2 bus=sec.1.2.3.{secondary_neutral} conn=wye kV=0.48 kVA=500 %R=0.5\n")
    return "".join(f"New Transformer.t{p} phases=1 windings=2 XHL=4\n"
                   f"~ wdg=1 bus=pri.{p}.{primary_neutral} conn=wye kV=7.199557 kVA=166.667 %R=0.5\n"
                   f"~ wdg=2 bus=sec.{p}.{secondary_neutral} conn=wye kV=0.277128 kVA=166.667 %R=0.5\n"
                   for p in phases)


# Banks with a floating neutral (on node 4), the element type and floating_neutral they parse to,
# and the delta-connected load on their secondary. The delta-wye bank's delta primary blocks
# zero sequence whether its neutral floats or not, so with that load it gives the same solution
# grounded: for it, this checks the parse and the solution only, and
# test_bfs_drops_the_zero_sequence_current_a_bank_cannot_carry the floating neutral.
_SECONDARY_DELTA_LOAD = f"New Load.s1 bus1=sec.1.2.3 phases=3 conn=delta kV=0.48 kW=300 kvar=100 {_CONSTANT_PQ}\n"
_FLOATING_BANKS = {
    "YY_primary": (_wye_wye_bank(4, 0), "YY", [True, False], _SECONDARY_DELTA_LOAD),
    "YY_secondary": (_wye_wye_bank(0, 4), "YY", [False, True], _SECONDARY_DELTA_LOAD),
    "YY_both": (_wye_wye_bank(4, 4), "YY", [True, True], _SECONDARY_DELTA_LOAD),
    "DY_secondary": ("New Transformer.t1 phases=3 windings=2 XHL=4\n"
                     "~ wdg=1 bus=pri.1.2.3 conn=delta kV=12.47 kVA=500 %R=0.5\n"
                     "~ wdg=2 bus=sec.1.2.3.4 conn=wye kV=0.48 kVA=500 %R=0.5\n",
                     "DY_alt", [False, True], _SECONDARY_DELTA_LOAD),
    "open_wye_primary": (_wye_wye_bank(4, 0, phases=(1, 2)), "openY_openY", [True, False],
                         f"New Load.s1 bus1=sec.1.2 phases=1 conn=delta kV=0.48 kW=100 kvar=30 {_CONSTANT_PQ}\n"),
}


@pytest.mark.parametrize("bank", sorted(_FLOATING_BANKS))
def test_bfs_floating_wye_neutral_matches_opendss(tmp_path, bank):
    """A bank with a floating neutral passes no zero sequence, as in OpenDSS.

    The unbalanced primary loads put a zero-sequence voltage on the primary, which a grounded
    wye-wye bank would carry to the secondary. The secondary load is delta-connected, so it
    draws no zero-sequence current, and the sweep gets it as the per-phase powers OpenDSS
    solved. Those are measured from the mean of the secondary voltages: with the neutral
    floating, OpenDSS leaves that mean to its tiny anti-float admittances to ground, and the
    sweep (like a delta secondary) sets it to zero.
    """
    transformer, element_type, floating, secondary_load = _FLOATING_BANKS[bank]
    data_loader = DataLoader(write_dss_feeder(tmp_path, {
        "Vsource.dss": "Edit Vsource.source bus1=src basekv=12.47 pu=1.0 angle=0 phases=3\n",
        "Line.dss": _LINE_TO_PRIMARY.format(bus="src"),
        "Transformer.dss": transformer,
        "Load.dss": _WYE_DELTA_LOADS["unbalanced_primary"] + secondary_load,
    }))
    dss_data = data_loader.parse()
    circuit_data = data_loader.to_circuit_data(feeder_root="src")
    banks = [e for e in circuit_data if e["element_type"] != "line"]
    assert [(e["element_type"], e["floating_neutral"]) for e in banks] == [(element_type, floating)]
    altdss("Set tolerance=1e-10")
    altdss("Set maxiterations=1000")
    altdss.Solution.Solve()
    assert altdss.Solution.Converged
    opendss = dict(zip((node.lower() for node in altdss.YNodeOrder()), np.asarray(altdss.YNodeVarray())))
    sec_phases = [p for p in (1, 2, 3) if f"sec.{p}" in opendss]
    v_src, v_pri = (np.array([opendss[f"{bus}.{p}"] for p in (1, 2, 3)]) for bus in ("src", "pri"))
    v_sec = np.array([opendss[f"sec.{p}"] for p in sec_phases])
    v_sec = v_sec - v_sec.mean()
    circuit = altdss.to_dss_python().ActiveCircuit
    circuit.SetActiveElement("Load.s1")
    currents = np.asarray(circuit.ActiveCktElement.Currents).view(complex)
    load_nodes = list(circuit.ActiveCktElement.NodeOrder)
    s_sec = np.zeros(3, dtype=complex)
    for k, p in enumerate(sec_phases):
        s_sec[p - 1] = v_sec[k] * np.conj(currents[load_nodes.index(p)])

    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
    node2idx = {node: k for k, node in enumerate(node_list)}
    V_init = ldf.compute_nominal_complex_voltages_from_turns_ratio(
        graph, node_list, 12.47e3 / np.sqrt(3) * ldf.pos_seq, circuit_dict, node2idx)
    V_init[node2idx["src"]] = v_src
    p, q = np.zeros((len(node_list), 3)), np.zeros((len(node_list), 3))
    for load in dss_data["loads"].values():
        if load["bus"] == "pri":
            p[node2idx["pri"], load["phases"][0] - 1] -= load["kw"] * 1e3
            q[node2idx["pri"], load["phases"][0] - 1] -= load["kvar"] * 1e3
    p[node2idx["sec"]], q[node2idx["sec"]] = -s_sec.real, -s_sec.imag
    V, I_bus, I_branch, converged = solve_power_flow(
        circuit_data, p.reshape(-1), q.reshape(-1), slack_bus=0, node_list=node_list,
        V_init=V_init.reshape(-1), rtol=1e-12, max_iter=50,
    )
    assert converged
    V = V.reshape(-1, 3)
    np.testing.assert_allclose(V[node2idx["pri"]], v_pri, rtol=0, atol=1e-6 * np.abs(v_pri).max())
    np.testing.assert_allclose(V[node2idx["sec"], np.array(sec_phases) - 1], v_sec, rtol=0,
                               atol=1e-6 * np.abs(v_sec).max())
    # The bank draws no zero-sequence current, and the sweep's solution satisfies I = Y @ V,
    # branch by branch as well (the ground truth's branch flows come from the latter).
    bank_current = I_branch.reshape(-1, 3)[circuit_data.index(banks[0])]
    assert abs(bank_current.sum()) < 1e-9 * np.abs(bank_current).max()
    Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)
    np.testing.assert_allclose(I_bus, Y @ V.reshape(-1), rtol=0, atol=1e-6 * np.abs(I_bus).max())
    _, branch_current = ldf.compute_branch_power_flow(circuit_data, node_list, V)
    np.testing.assert_allclose(branch_current, I_branch.reshape(-1, 3), rtol=0, atol=1e-6 * np.abs(I_branch).max())


def test_bfs_several_grounded_wye_delta_banks_converge():
    # Five banks share the zero-sequence impedance of one trunk: three on laterals of it, and
    # two behind a 2:1 wye-wye bank. Regression: compensating each circulating current with
    # its own Thevenin impedance alone diverged with three or more such banks.
    z_line = np.array([[0.35 + 0.80j, 0.16 + 0.42j, 0.16 + 0.38j],
                       [0.16 + 0.42j, 0.35 + 0.80j, 0.16 + 0.42j],
                       [0.16 + 0.38j, 0.16 + 0.42j, 0.35 + 0.80j]])
    z_bank = (0.01 + 0.04j) * 12470 ** 2 / 1e6 * np.eye(3)
    circuit_data = [
        {"element_type": "line", "source": "src", "target": "trunk", "series_impedance": 4 * z_line,
         "phases": (1, 2, 3)},
        {"element_type": "YY", "source": "trunk", "target": "lv", "series_impedance": 0.02j * z_bank,
         "turns_ratio": 2.0},
    ]
    for k in range(5):
        bus, scale = ("trunk", 1.0) if k < 3 else ("lv", 0.5)
        circuit_data += [
            {"element_type": "line", "source": bus, "target": f"lat{k}", "series_impedance": 0.2 * scale * z_line,
             "phases": (1, 2, 3)},
            {"element_type": "YD", "source": f"lat{k}", "target": f"sec{k}", "series_impedance": scale ** 2 * z_bank,
             "turns_ratio": scale * 12470 / np.sqrt(3) / 480},
        ]
    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
    V_nominal = ldf.compute_nominal_complex_voltages_from_turns_ratio(
        graph, node_list, 12470 / np.sqrt(3) * ldf.pos_seq, circuit_dict, {n: k for k, n in enumerate(node_list)}
    ).reshape(-1)
    p, q = np.zeros((len(node_list), 3)), np.zeros((len(node_list), 3))
    p[node_list.index("trunk")], q[node_list.index("trunk")] = [-300e3, -20e3, -50e3], [-100e3, -7e3, -17e3]
    V, I_bus, I_branch, converged = solve_power_flow(
        circuit_data, p.reshape(-1), q.reshape(-1), slack_bus=0, node_list=node_list,
        V_init=V_nominal, rtol=1e-12, max_iter=30,
    )
    assert converged
    Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)
    np.testing.assert_allclose(I_bus, Y @ V, rtol=0, atol=1e-8 * np.abs(I_bus).max())
    bank_currents = I_branch.reshape(-1, 3)[[e["element_type"] == "YD" for e in circuit_data]]
    assert np.all(np.abs(bank_currents.sum(axis=1)) / 3 > 1.0), "every bank should circulate zero-sequence current"


@pytest.mark.parametrize("phases", [None, [(), ()], [(1, 2, 3, 0), (1, 2, 3)]])
def test_bfs_accepts_a_three_phase_wye_delta_bank_however_its_phases_are_given(phases):
    # No phases (hand-built circuit_data, or bare bus names in OpenDSS) mean all three.
    branch = {"element_type": "YD", "source": "pri", "target": "sec",
              "series_impedance": np.eye(3) * _XFMR_Z_WYE, "turns_ratio": 4160 / np.sqrt(3) / 480}
    if phases is not None:
        branch["phases"] = phases
    p = np.zeros((2, 3))
    p[1] = -100e3
    V, I_bus, _, converged = solve_power_flow([branch], p.reshape(-1), np.zeros(6), slack_bus=0, node_list=None,
                                              v0=4160 / np.sqrt(3), rtol=1e-12, max_iter=100)
    assert converged


def test_zero_sequence_impedance_matrix_matches_the_network_admittance():
    # The circulating currents' Newton step needs the zero-sequence impedances between the
    # banks' primary buses. Compare them with the network itself: invert its BIM admittance
    # (banks removed, root held at zero) and sum each pair of primary blocks.
    from three_phase_lindistflow.branches import convert_series_impedance_3x3
    from three_phase_lindistflow.power_flow import _zero_sequence_impedance_matrix

    z_line = np.array([[0.35 + 0.80j, 0.16 + 0.42j, 0.16 + 0.38j],
                       [0.16 + 0.42j, 0.35 + 0.80j, 0.16 + 0.42j],
                       [0.16 + 0.38j, 0.16 + 0.42j, 0.35 + 0.80j]])
    z_xfmr = (0.01 + 0.06j) * 12.47e3 ** 2 / 5e6

    def line(source, target, km):
        return {"element_type": "line", "source": source, "target": target, "phases": (1, 2, 3),
                "series_impedance": km * z_line}

    def transformer(element_type, source, target, turns_ratio, z):
        return {"element_type": element_type, "source": source, "target": target, "turns_ratio": turns_ratio,
                "series_impedance": z * np.eye(3)}

    network = [
        line("src", "n1", 3.0),
        transformer("YY", "n1", "n2", 12.47 / 4.16, z_xfmr), line("n2", "p1", 0.5),   # behind a wye-wye
        line("n1", "n3", 1.0),                                                         # two banks at n3,
        line("n3", "n5", 0.4), line("n5", "p5", 0.3),                                  # one further down
        transformer("DY_alt", "n1", "n4", 12.47 / (4.16 / np.sqrt(3)), 3 * z_xfmr),   # zero sequence
        line("n4", "p4", 0.6),                                                         # blocked
    ]
    primaries = ["p1", "n3", "n3", "p4", "p5"]
    banks = [transformer("YD", primary, f"sec{k}", 2.4e3 / 480, 0.02 + 0.08j) for k, primary in enumerate(primaries)]
    circuit_data = network + banks

    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    bfs_tree = nx.bfs_tree(graph, root)
    circuit_dict = {(e["source"], e["target"]): e for e in circuit_data}
    z_hat_s = {edge: convert_series_impedance_3x3(e["series_impedance"]) for edge, e in circuit_dict.items()}
    yd_edges = [(e["source"], e["target"]) for e in banks]
    z0 = _zero_sequence_impedance_matrix(yd_edges, list(bfs_tree.nodes()), {c: p for p, c in bfs_tree.edges},
                                         circuit_dict, z_hat_s, root)

    _, network_nodes, _, _ = ldf.check_network_validity(network)
    Y = ldf.BIM_IV_model(network, node_list=network_nodes)
    Z = np.linalg.inv(Y[3:, 3:])  # node_list[0] is the root, held at zero
    block = {node: slice(3 * k - 3, 3 * k) for k, node in enumerate(network_nodes) if k > 0}
    z0_reference = np.array([[np.sum(Z[block[a], block[b]]) for b in primaries] for a in primaries])
    np.testing.assert_allclose(z0, z0_reference, rtol=1e-9, atol=1e-12 * np.abs(z0_reference).max())
    assert np.all(z0[3, [0, 1, 2, 4]] == 0), "a delta winding blocks zero sequence"


def test_bfs_does_not_stop_before_the_circulating_current_settles():
    # With no load the first sweep reproduces its start point, but the bank's circulating
    # current is still zero there. Regression: that sweep was reported as converged.
    z_line = 2 * (0.35 + 0.8j) * np.eye(3) + 2 * (0.16 + 0.4j) * (np.ones((3, 3)) - np.eye(3))
    circuit_data = [
        {"element_type": "line", "source": "src", "target": "pri", "series_impedance": z_line, "phases": (1, 2, 3)},
        {"element_type": "YD", "source": "pri", "target": "sec", "series_impedance": np.eye(3) * _XFMR_Z_WYE,
         "turns_ratio": 7200 / 480},
    ]
    v0 = 7200 * np.array([1.0, 0.97, 1.02]) * ldf.pos_seq  # an unbalanced slack has zero sequence
    V, I_bus, I_branch, converged = solve_power_flow(circuit_data, np.zeros(9), np.zeros(9), slack_bus=0,
                                                     node_list=None, v0=v0, rtol=1e-12, max_iter=100)
    assert converged
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    np.testing.assert_allclose(I_bus, ldf.BIM_IV_model(circuit_data, node_list=node_list) @ V, rtol=0, atol=1e-9)
    assert abs(I_branch.reshape(-1, 3)[1].sum()) / 3 > 1.0, "the bank should circulate zero-sequence current"
    # With a balanced slack there is nothing to circulate, and no load at all: c stays at
    # roundoff, which must not keep the sweep from converging.
    _, _, I_branch, converged = solve_power_flow(circuit_data, np.zeros(9), np.zeros(9), slack_bus=0,
                                                 node_list=None, v0=7200.0, rtol=1e-12, max_iter=20)
    assert converged
    assert np.abs(I_branch).max() < 1e-9


@pytest.mark.parametrize("element_type", ["YY", "DY_alt", "YD"])
def test_zero_impedance_branches_are_rejected_not_left_open(element_type):
    # A 0 kVA transformer comes out of the parser with no impedance. Regression: the admittance
    # models inverted it to a zero admittance, i.e. an open circuit, without a word.
    branch = {"element_type": element_type, "source": "hv", "target": "lv", "turns_ratio": 2.0,
              "series_impedance": np.zeros((3, 3), dtype=complex)}
    node_list = ["hv", "lv"]
    with pytest.raises(ValueError, match="zero series impedance"):
        ldf.BIM_IV_model([branch], node_list=node_list)
    with pytest.raises(ValueError, match="zero series impedance"):
        ldf.compute_branch_power_flow([branch], node_list, np.ones((2, 3), dtype=complex))
    with pytest.raises(ValueError, match="zero series impedance"):
        solve_power_flow([branch], np.zeros(6), np.zeros(6), slack_bus=0, node_list=node_list, v0=1000.0)
    # However small, a non-zero impedance is a winding, not a missing one.
    branch["series_impedance"] = 1e-9 * np.eye(3, dtype=complex)
    np.testing.assert_allclose(ldf.branch_data_to_admittance_matrix(branch), 1e9 * np.eye(3))


def test_bfs_rejects_a_lone_single_phase_wye_delta_unit():
    # The sweep models wye-delta elements as three-phase banks; a single unit has no windings
    # on two of the phases, and used to be given currents on them.
    circuit_data = [{"element_type": "YD", "source": "pri", "target": "sec", "phases": [(1, 0), (1, 2)],
                     "series_impedance": np.eye(3) * _XFMR_Z_WYE, "turns_ratio": 4160 / np.sqrt(3) / 240}]
    with pytest.raises(ValueError, match="three-phase wye-delta"):
        solve_power_flow(circuit_data, np.zeros(6), np.zeros(6), slack_bus=0, node_list=None, v0=2401.8)


@pytest.mark.parametrize("element_type,floating,windings", [
    ("YD", [False, False], 3), ("YD_alt", [False, False], 3), ("YD", [True, False], 3),
    ("YY", [True, False], 3), ("YY", [False, True], 3), ("YY", [True, True], 3),
    ("DY_alt", [False, True], 3), ("openY_openY", [True, False], 2),
])
def test_bfs_drops_the_zero_sequence_current_a_bank_cannot_carry(element_type, floating, windings):
    # A delta winding, or a wye one on a floating neutral, cannot carry the zero-sequence part
    # (the mean over its windings) of the current drawn below it. As for DD, the sweep drops it,
    # so I = Y @ V fails by exactly that equal-phase current at the secondary, on the windings
    # present, and holds everywhere else. The windings' impedances are unequal: with equal ones,
    # a winding voltage drop of zero-sum currents has no zero-sequence part to drop either.
    turns_ratio, z = _XFMR_CONNECTIONS["YY" if element_type == "openY_openY" else element_type]
    present = np.arange(3) < windings
    circuit_data = [{"element_type": element_type, "source": "hv", "target": "lv", "turns_ratio": turns_ratio,
                     "series_impedance": np.diag(present * z * np.array([1.0, 1.3, 0.8])), "floating_neutral": floating}]
    graph, node_list, _, root = ldf.check_network_validity(circuit_data)
    circuit_dict, _ = ldf.build_node_data(root_node=root, graph=graph, circuit_data=circuit_data, node_list=node_list)
    V_nominal = ldf.compute_nominal_complex_voltages_from_turns_ratio(
        graph, node_list, 4160 / np.sqrt(3) * ldf.pos_seq, circuit_dict, {n: k for k, n in enumerate(node_list)}
    ).reshape(-1)
    lv = node_list.index("lv")
    p, q = np.zeros((2, 3)), np.zeros((2, 3))
    p[lv], q[lv] = present * [-150e3, -80e3, -70e3], present * [-50e3, -20e3, -30e3]
    V, I_bus, _, converged = solve_power_flow(
        circuit_data, p.reshape(-1), q.reshape(-1), slack_bus=0, node_list=node_list,
        V_init=V_nominal, rtol=1e-12, max_iter=100,
    )
    assert converged
    residual = (I_bus - ldf.BIM_IV_model(circuit_data, node_list=node_list) @ V).reshape(-1, 3)
    I_lv = I_bus.reshape(-1, 3)[lv]
    dropped = present * I_lv[present].mean()
    np.testing.assert_allclose(residual[lv], dropped, rtol=0, atol=1e-8 * np.abs(I_lv).max())
    np.testing.assert_allclose(residual[1 - lv], 0, rtol=0, atol=1e-8 * np.abs(I_lv).max())
    assert abs(I_lv[present].mean()) > 1e-2 * np.abs(I_lv).max(), "the test load should draw zero-sequence current"
    # Nor does the secondary get a zero-sequence voltage (the sweep's reference for it).
    assert abs(V.reshape(-1, 3)[lv][present].mean()) < 1e-9 * np.abs(V).max()


@pytest.mark.parametrize("element_type", ["YD", "YD_alt"])
def test_bfs_rejects_a_grounding_bank_on_an_ungrounded_part_of_the_network(element_type):
    # A grounded wye-delta bank below a delta winding would have to carry the zero-sequence
    # current of everything below that delta, which the sweep does not model. With its
    # neutral floating, it carries none, and the sweep solves the network.
    turns_ratio, z = _XFMR_CONNECTIONS["DD"]
    yd_turns_ratio, yd_z = _XFMR_CONNECTIONS[element_type]
    circuit_data = [
        {"element_type": "DD", "source": "src", "target": "mid", "turns_ratio": 1.0, "series_impedance": np.eye(3) * z},
        {"element_type": element_type, "source": "mid", "target": "sec", "turns_ratio": yd_turns_ratio,
         "series_impedance": np.eye(3) * yd_z},
    ]
    p = np.zeros((3, 3))
    p[2] = [-50e3, -40e3, -30e3]
    with pytest.raises(NotImplementedError, match="grounding banks"):
        solve_power_flow(circuit_data, p.reshape(-1), np.zeros(9), slack_bus=0, node_list=None, v0=4160 / np.sqrt(3))
    circuit_data[1]["floating_neutral"] = [True, False]
    *_, converged = solve_power_flow(circuit_data, p.reshape(-1), np.zeros(9), slack_bus=0, node_list=None,
                                     v0=4160 / np.sqrt(3), rtol=1e-12, max_iter=100)
    assert converged
    # Several grounding banks on that part of the network, none of them its only source, are
    # not supported either: together they would have to carry its zero-sequence current.
    line = {"element_type": "line", "series_impedance": np.eye(3) * (0.3 + 0.6j), "phases": (1, 2, 3)}
    circuit_data = [
        circuit_data[0],
        {**line, "source": "mid", "target": "a"}, {**line, "source": "mid", "target": "b"},
        {**circuit_data[1], "source": "a", "target": "sa", "floating_neutral": [False, False]},
        {**circuit_data[1], "source": "b", "target": "sb", "floating_neutral": [False, False]},
    ]
    with pytest.raises(NotImplementedError, match=r"\('a', 'sa'\), \('b', 'sb'\).*grounding banks"):
        solve_power_flow(circuit_data, np.zeros(18), np.zeros(18), slack_bus=0, node_list=None, v0=4160 / np.sqrt(3))

