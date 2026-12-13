"""Clean up a utility feeder model so that run_experiments can use it.

Utility exports are not test feeders: their switchgear ties into stand-in buses for the
neighbouring feeders (closing loops), they carry service transformers the ground truth (BIM
and power flow) cannot model, and their busbar jumpers and unrated regulators have
(near-)zero impedance. prepare_utility_feeder applies the same generic rules to any such feeder, without naming
any of its elements. Every step is reported, and the result is checked to be radial.

Used by dss_experiments.py for the private feeder under data/private/.
"""

import logging

import networkx as nx
import numpy as np

import three_phase_lindistflow as ldf

logger = logging.getLogger(__name__)

# Impedance (ohm) below which a branch is raised to this value, on each of its phases. It is
# the series resistance the feeder's own switches are modelled with. Smaller ones (busbar
# jumpers of ~2e-8 ohm) make the least-squares BIM fit of the ground truth ill-conditioned,
# and a transformer with a zero kVA rating comes out of the parser with no impedance at all,
# which the BIM and the power flow reject. At the 100 to 130 A that the floored branches
# carry at the calibrated loads, 1e-3 ohm drops about 0.1 V (0.3 V at full load).
Z_FLOOR_OHM = 1e-3


def _phases(edge):
    """Phases (0-indexed) on the source side of an edge."""
    phases = edge["phases"] if edge["element_type"] == "line" else edge["phases"][0]
    return [p - 1 for p in phases if p in (1, 2, 3)] or [0, 1, 2]


def open_ties_to_placeholder_buses(circuit_data, dss_data, root):
    """Open the switches into load-free buses that only switches touch, where that breaks loops.

    Such a bus stands in for the neighbouring feeders that the spare switchgear ways tie into.
    One is removed (with its switches) only if that leaves fewer loops and every load still
    connected to the root; of several, the one that breaks the most loops. A tie between
    candidates (a junction between two switches can break a loop as well) raises instead of
    being settled by bus names.
    """
    switches = set(dss_data["reactors"])
    load_buses = {load["bus"] for load in dss_data["loads"].values()}
    load_buses |= {cap["bus"] for cap in dss_data["capacitors"].values()}
    removed = []
    while True:
        graph = nx.Graph([(e["source"], e["target"]) for e in circuit_data])
        n_loops = graph.number_of_edges() - graph.number_of_nodes() + nx.number_connected_components(graph)
        if n_loops == 0:
            break
        incident = {}
        for e in circuit_data:
            for bus in (e["source"], e["target"]):
                incident.setdefault(bus, []).append(e)
        served = load_buses & set(graph.nodes)
        loops_broken = {}
        for bus, edges in incident.items():
            if bus == root or bus in load_buses or len(edges) < 2:
                continue
            if not all(e["element_name"] in switches for e in edges):
                continue
            pruned = graph.copy()
            pruned.remove_node(bus)
            reachable = nx.node_connected_component(pruned, root)
            pruned_loops = pruned.number_of_edges() - pruned.number_of_nodes() + nx.number_connected_components(pruned)
            if served <= reachable and pruned_loops < n_loops:
                loops_broken[bus] = n_loops - pruned_loops
        if not loops_broken:
            break
        most = max(loops_broken.values())
        best = [bus for bus, n in loops_broken.items() if n == most]
        if len(best) > 1:
            raise ValueError(f"{len(best)} switch-only buses break {most} loop(s) each; "
                             "cannot tell which one stands in for the neighbouring feeders")
        circuit_data = [e for e in circuit_data if best[0] not in (e["source"], e["target"])]
        removed.append((best[0], len(incident[best[0]])))
    return circuit_data, removed


# Of the open and split-phase banks, the ground truth (BIM and power flow) models only open
# wye-wye ones, which are kept. The others (open delta on either side, split phase) cannot be
# modeled, and their open-delta and 120/240 V split-phase secondaries have no A/B/C phases to
# score the baselines against either.
MODELED_OPEN_BANKS = ("openY_openY",)


def drop_open_transformer_banks(circuit_data, dss_data, root):
    """Drop the open and split-phase banks other than MODELED_OPEN_BANKS, with all they feed."""
    tree = nx.bfs_tree(nx.Graph([(e["source"], e["target"]) for e in circuit_data]), root)
    dropped_banks, dropped_buses = 0, set()
    for e in circuit_data:
        if e["element_type"].startswith("open") and e["element_type"] not in MODELED_OPEN_BANKS:
            dropped_banks += 1
            dropped_buses |= nx.descendants(tree, e["target"]) | {e["target"]}
    circuit_data = [e for e in circuit_data
                    if e["source"] not in dropped_buses and e["target"] not in dropped_buses]
    dropped_kw = sum(load["kw"] for load in dss_data["loads"].values() if load["bus"] in dropped_buses)
    return circuit_data, dropped_banks, dropped_kw


def floor_small_impedances(circuit_data, z_floor=Z_FLOOR_OHM):
    """Raise every branch whose impedance is below z_floor on all its phases to z_floor."""
    floored = []
    for e in circuit_data:
        z = np.asarray(e["series_impedance"])
        phases = _phases(e)
        # (The switches already sit at z_floor, give or take the rounding of their YPrim.)
        if np.max(np.abs(np.diag(z)[phases])) < z_floor * (1 - 1e-9):
            z_new = np.zeros((3, 3), dtype=complex)
            z_new[phases, phases] = z_floor
            e["series_impedance"] = z_new
            floored.append(e["element_type"])
    return floored


def prepare_utility_feeder(dss_data, circuit_data, root):
    """Return a radial copy of circuit_data that run_experiments accepts; see the module docstring."""
    circuit_data = [dict(e) for e in circuit_data]
    total_kw = sum(load["kw"] for load in dss_data["loads"].values())
    circuit_data, ties = open_ties_to_placeholder_buses(circuit_data, dss_data, root)
    circuit_data, n_banks, dropped_kw = drop_open_transformer_banks(circuit_data, dss_data, root)
    floored = floor_small_impedances(circuit_data)
    ldf.check_network_validity(circuit_data)

    floored_lines = floored.count("line")
    print(f"Prepared utility feeder: opened {sum(n for _, n in ties)} tie switches into "
          f"{len(ties)} placeholder bus(es); dropped {n_banks} open-delta/split-phase transformer banks "
          f"with {dropped_kw:.1f} kW of load ({100 * dropped_kw / total_kw:.1f}% of {total_kw:.1f} kW); "
          f"raised {floored_lines} lines and {len(floored) - floored_lines} transformers to "
          f"{Z_FLOOR_OHM:g} ohm.")
    return circuit_data
