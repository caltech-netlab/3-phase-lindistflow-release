"""build_imbalanced_load_profile: how DSS loads map to per-phase nodal injections.

With phase_weights [1, 1, 1] every load must keep its DSS kW/kvar, whatever way its bus is
written. The regression guarded here: a three-phase load given with a bare bus name
("Bus1=860 Phases=3") has no node suffix, so the parser reports phases=[], and such loads
used to be dropped silently.
"""

import copy

import numpy as np
import pytest

from three_phase_lindistflow import DataLoader, build_imbalanced_load_profile, check_network_validity
from conftest import feeder

NODE_LIST = ["src", "b1", "b2"]


def _load(bus, phases, num_phases, kw, kvar):
    return {"name": f"ld_{bus}_{len(phases)}", "bus": bus, "phases": phases,
            "num_phases": num_phases, "kw": kw, "kvar": kvar}


@pytest.mark.parametrize("phases", [[], [1, 2, 3]])
def test_three_phase_load_splits_its_total_over_the_phases(phases):
    dss_data = {"loads": {"s": _load("b1", phases, 3, kw=90.0, kvar=30.0)}}
    p, q = build_imbalanced_load_profile(dss_data, NODE_LIST, np.ones(3))
    np.testing.assert_allclose(p[0], [-30e3] * 3)
    np.testing.assert_allclose(q[0], [-10e3] * 3)
    assert not p[1].any()


def test_phase_weights_skew_three_and_single_phase_loads():
    dss_data = {"loads": {
        "s3": _load("b1", [], 3, kw=90.0, kvar=0.0),
        "s1": _load("b2", [2], 1, kw=10.0, kvar=0.0),
    }}
    weights = np.array([2.0, 0.6, 0.4])
    p, _ = build_imbalanced_load_profile(dss_data, NODE_LIST, weights)
    np.testing.assert_allclose(p[0], -30e3 * weights)
    np.testing.assert_allclose(p[1], [0.0, -6e3, 0.0])


def test_single_phase_load_without_node_suffix_goes_on_phase_a():
    dss_data = {"loads": {"s": _load("b1", [], 1, kw=12.0, kvar=0.0)}}
    p, _ = build_imbalanced_load_profile(dss_data, NODE_LIST, np.ones(3))
    np.testing.assert_allclose(p[0], [-12e3, 0.0, 0.0])


@pytest.mark.parametrize("feeder_name,root", [
    ("34Bus-DY", "sourcebus"),
    ("IEEE_123_Bus-DY", "150"),
])
def test_bundled_feeder_profile_keeps_every_wye_load(feeder_name, root):
    # At [1, 1, 1] the profile must carry the DSS total of every load except the
    # phase-to-phase ones, which are modeled as +/- injections with zero net power.
    loader = DataLoader(feeder(feeder_name))
    dss_data = loader.parse()
    circuit_data = loader.to_circuit_data(feeder_root=root)
    _, node_list, _, _ = check_network_validity(circuit_data)

    def phase_to_phase(load):
        return len([ph for ph in load["phases"] if ph in (1, 2, 3)]) == 2

    expected_kw = sum(ld["kw"] for ld in dss_data["loads"].values() if not phase_to_phase(ld))
    assert any(not ld["phases"] and ld["num_phases"] == 3 for ld in dss_data["loads"].values()), \
        "fixture should contain a three-phase load with a bare bus name"
    p, _ = build_imbalanced_load_profile(copy.deepcopy(dss_data), node_list, np.ones(3))
    assert -p.sum() / 1e3 == pytest.approx(expected_kw)
