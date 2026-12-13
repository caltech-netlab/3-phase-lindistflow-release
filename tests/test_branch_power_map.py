"""The real-valued model's branch power map against the nonlinear power flow.

`three_phase_lindistflow_real_wrapper` returns C_inv_real (C_tilde_S in the paper's
notation), which maps per-phase nodal injections s = p + jq to per-phase sending-end branch
powers. It is complex: across a delta-wye or wye-delta bank, real power on one phase reaches
the branches upstream split over two phases, as active and reactive power (a delta-delta bank
passes it through unchanged). These tests pin that down against `solve_power_flow` on
a small feeder (src -line- a -transformer- b -line- c) with 1 kW-scale injections at c, so
losses are negligible, and check that dropping the imaginary part would be wrong.
"""

import numpy as np
import pytest

import three_phase_lindistflow as ldf
from three_phase_lindistflow import solve_power_flow

V_LN = 7200.0
Z_LINE = np.array([[0.35 + 1.00j, 0.15 + 0.50j, 0.15 + 0.45j],
                   [0.15 + 0.50j, 0.35 + 1.00j, 0.15 + 0.50j],
                   [0.15 + 0.45j, 0.15 + 0.50j, 0.35 + 1.00j]])
# Winding connections and turns ratios of a 12.47 kV / 480 V bank (README conventions).
TRANSFORMERS = {
    "YY": (["wye", "wye"], 7200 / 277.13),
    "DY": (["delta", "wye"], 12470 / 277.13),
    "DY_alt": (["delta", "wye"], 12470 / 277.13),
    "YD": (["wye", "delta"], 7200 / 480),
    "DD": (["delta", "delta"], 12470 / 480),
}
MIXES_PHASES = {"DY", "DY_alt", "YD"}


def _feeder(element_type):
    connections, turns_ratio = TRANSFORMERS[element_type]
    return [
        {"element_type": "line", "source": "src", "target": "a", "series_impedance": Z_LINE,
         "phases": (1, 2, 3)},
        {"element_type": element_type, "source": "a", "target": "b",
         "series_impedance": np.diag([3 + 15j] * 3), "phases": [(1, 2, 3), (1, 2, 3)],
         "turns_ratio": turns_ratio, "winding_connections": connections},
        {"element_type": "line", "source": "b", "target": "c", "series_impedance": 1e-3 * Z_LINE,
         "phases": (1, 2, 3)},
    ]


def _branch_powers(circuit_data, node_list, s):
    """Per-phase sending-end branch powers, (branches, 3) in circuit_data order, and voltages."""
    V, _, _, converged = solve_power_flow(circuit_data, s.real, s.imag, slack_bus=0,
                                          node_list=node_list, v0=V_LN, rtol=1e-12, max_iter=10000)
    assert converged
    V = V.reshape(-1, 3)
    S, _ = ldf.compute_branch_power_flow(circuit_data, node_list, V)
    return np.diagonal(S, axis1=1, axis2=2), V


def _injections(element_type, circuit_data, node_list):
    """Injections at c: phase-to-ground on a wye secondary; phase-to-phase on a delta one,
    with currents that sum to zero at the solution (an ungrounded delta can carry no other)."""
    n, c = len(node_list), node_list.index("c")
    if TRANSFORMERS[element_type][0][1] == "wye":
        for s_c in ([1e3, 0, 0], [0, 1e3j, 0], [1e3 + 3e2j, -4e2 + 1e2j, 2e2 - 5e2j]):
            s = np.zeros((n, 3), dtype=complex)
            s[c] = s_c
            yield s
        return
    for loads in ({(0, 1): 1e3}, {(1, 2): 1e3j}, {(0, 1): 1e3 + 3e2j, (1, 2): -4e2 + 1e2j}):
        s = np.zeros((n, 3), dtype=complex)
        V = _branch_powers(circuit_data, node_list, s)[1]
        for _ in range(6):
            current = np.zeros(3, dtype=complex)
            for (i, j), S_ij in loads.items():
                current[i] += np.conj(S_ij / (V[c, i] - V[c, j]))
                current[j] -= np.conj(S_ij / (V[c, i] - V[c, j]))
            s[c] = V[c] * np.conj(current)
            V = _branch_powers(circuit_data, node_list, s)[1]
        yield s


@pytest.mark.parametrize("element_type", sorted(TRANSFORMERS))
def test_complex_branch_power_map_matches_power_flow(element_type):
    circuit_data = _feeder(element_type)
    _, _, _, C_S, node_list, edge_list = ldf.three_phase_lindistflow_real_wrapper(circuit_data)
    order = [next(k for k, b in enumerate(circuit_data) if (b["source"], b["target"]) == e)
             for e in edge_list]
    no_load = _branch_powers(circuit_data, node_list, np.zeros((len(node_list), 3), dtype=complex))[0]

    if element_type in MIXES_PHASES:
        assert np.abs(C_S.imag).max() > 0.1
    else:
        assert np.abs(C_S.imag).max() < 1e-12

    for s in _injections(element_type, circuit_data, node_list):
        S_true = (_branch_powers(circuit_data, node_list, s)[0] - no_load)[order].reshape(-1)
        s_vec = s[1:].reshape(-1)
        scale = np.abs(s_vec).sum()
        complex_error = np.abs(C_S @ s_vec - S_true).max() / scale
        real_part_error = np.abs(C_S.real @ s_vec.real + 1j * (C_S.real @ s_vec.imag) - S_true).max() / scale
        assert complex_error < 2e-3, f"{element_type}: complex map off by {complex_error:.2e}"
        if element_type in MIXES_PHASES:
            assert real_part_error > 0.05, f"{element_type}: Re(C_S) alone off by only {real_part_error:.2e}"
