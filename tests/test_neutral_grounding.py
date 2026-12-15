"""Grounded and floating wye neutrals: admittance model, zero-sequence islands, load clean-up.

A floating neutral is a node whose winding currents sum to zero. The BIM eliminates it, so the
bank passes no zero-sequence current; what lies below a delta winding or a floating neutral is
then an island that no zero-sequence current reaches, where the loads must draw none. The
OpenDSS comparisons are in test_dss_parser.py (admittance) and test_solve_power_flow.py (power
flow).
"""

import copy

import numpy as np
import pytest

import three_phase_lindistflow as ldf
from three_phase_lindistflow.bim import _branch_Y_matrix
from conftest import feeder

_Z = (0.01 + 0.04j) * 4.16e3 ** 2 / 500e3
_UNEQUAL = np.diag([1.0, 1.3, 0.8]) * _Z
_ONES = np.ones(3)


def _bank(element_type, floating, z=None, turns_ratio=8.0):
    return {"element_type": element_type, "source": "hv", "target": "lv", "turns_ratio": turns_ratio,
            "series_impedance": np.eye(3) * _Z if z is None else z, "floating_neutral": floating}


_FLOATING_BANKS = [
    ("YY", [True, False]), ("YY", [False, True]), ("YY", [True, True]), ("DY", [False, True]),
    ("DY_alt", [False, True]), ("YD", [True, False]), ("YD_alt", [True, False]),
]


@pytest.mark.parametrize("element_type,floating", _FLOATING_BANKS + [("openY_openY", [True, False])])
@pytest.mark.parametrize("z", ["equal", "unequal"])
def test_a_floating_neutral_passes_no_zero_sequence_current(element_type, floating, z):
    impedance = {"equal": np.eye(3) * _Z, "unequal": _UNEQUAL}[z]
    if element_type == "openY_openY":
        impedance = impedance @ np.diag([1, 1, 0])
    Y = _branch_Y_matrix(_bank(element_type, floating, impedance))
    # Equal voltages on all phases of either side drive no current into either side.
    for side in (np.r_[_ONES, 0 * _ONES], np.r_[0 * _ONES, _ONES]):
        np.testing.assert_allclose(Y @ side, 0, atol=1e-12 * np.abs(Y).max())
    # A grounded wye winding facing the other one, or a delta, does take zero-sequence current.
    grounded = _branch_Y_matrix(_bank(element_type, [False, False], impedance))
    wye_side = np.r_[_ONES, 0 * _ONES] if floating[0] else np.r_[0 * _ONES, _ONES]
    assert np.abs(grounded @ wye_side).max() > 1e-3 * np.abs(grounded).max()


def test_grounding_a_wye_delta_bank_adds_a_zero_sequence_shunt():
    # The grounded bank is the floating one plus a zero-sequence shunt of its leakage
    # admittance at the primary bus: (y_s / 3) * 1 1^T in the primary self-block, nothing else.
    for element_type in ("YD", "YD_alt"):
        difference = _branch_Y_matrix(_bank(element_type, [False, False])) - _branch_Y_matrix(_bank(element_type, [True, False]))
        expected = np.zeros((6, 6), dtype=complex)
        expected[:3, :3] = np.ones((3, 3)) / (3 * _Z)
        np.testing.assert_allclose(difference, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
        # So in the four-parameter model it is a shunt at the primary bus.
        (_, _, grounded_shunt, _), (_, _, floating_shunt, _) = (
            ldf.four_parameter_branch_model(_bank(element_type, floating)) for floating in ([False, False], [True, False]))
        np.testing.assert_allclose(grounded_shunt - floating_shunt, expected[:3, :3], rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("element_type,floating", [("YD", [False, True]), ("DY", [True, False]),
                                                   ("DD", [True, False]), ("line", [True, False])])
def test_a_floating_neutral_on_a_winding_without_one_is_rejected(element_type, floating):
    branch = _bank(element_type, floating)
    with pytest.raises(ValueError, match="no neutral"):
        ldf.floating_neutrals(branch)
    with pytest.raises(ValueError, match="no neutral"):
        ldf.BIM_IV_model([branch], node_list=["hv", "lv"])


def test_a_floating_neutral_needs_every_winding_it_returns_current_through():
    # The parser gives a single transformer on fewer phases windings on all three (its impedance
    # is z * I_3). Regression: with a floating neutral those phantom windings returned current.
    lone_unit = _bank("YY", [True, False]) | {"phases": [(1, 0), (1, 0)]}
    with pytest.raises(ValueError, match=r"windings on phases \[1, 2, 3\]"):
        ldf.floating_neutrals(lone_unit)
    with pytest.raises(ValueError, match="single winding"):
        ldf.floating_neutrals(_bank("YY", [True, False], np.diag([_Z, 0, 0])))
    for model in (ldf.BIM_IV_model, lambda c, node_list: ldf.solve_power_flow(c, np.zeros(6), np.zeros(6), 0, node_list, v0=2400.0)):
        with pytest.raises(ValueError, match="windings on phases"):
            model([lone_unit], node_list=["hv", "lv"])
    # Open banks have a zero impedance on their missing winding, as the parser gives them.
    open_bank = _bank("openY_openY", [True, False], np.diag([_Z, _Z, 0])) | {"phases": [[1, 2], [1, 2]]}
    assert ldf.floating_neutrals(open_bank) == (True, False)
    assert ldf.floating_neutrals(_bank("openY_openD", [True, False], np.diag([_Z, _Z, 0]))) == (True, False)
    with pytest.raises(NotImplementedError, match="center tap"):
        ldf.floating_neutrals(_bank("openY_openD_split", [False, True], np.diag([_Z, _Z, 0])))


def _line(source, target):
    return {"element_type": "line", "source": source, "target": target, "phases": (1, 2, 3),
            "series_impedance": np.eye(3) * (0.3 + 0.6j)}


def _xfmr(element_type, source, target, floating=(False, False)):
    return {"element_type": element_type, "source": source, "target": target, "turns_ratio": 2.0,
            "series_impedance": np.eye(3) * _Z, "floating_neutral": list(floating)}


def test_zero_sequence_groups_follow_the_windings_and_their_neutrals():
    circuit_data = [
        _line("src", "a"),
        _xfmr("DY_alt", "a", "b"), _line("b", "c"),     # grounded secondary: a source
        _xfmr("YD", "c", "d"), _line("d", "e"),         # grounded primary: a source; delta below
        _xfmr("YY", "a", "f", (True, False)), _line("f", "g"),
        _xfmr("YY", "a", "k"), _line("k", "m"),         # grounded wye-wye: passes zero sequence
        _xfmr("DD", "a", "h"),
        _xfmr("YD", "b", "i", (True, False)),           # floating: not a source
        _xfmr("openY_openD_split", "a", "s"),           # center tap: grounded
        _xfmr("DY", "a", "n"), _line("n", "o"),         # grounded secondary: a source
        _xfmr("YD_alt", "o", "r"),                      # grounded primary: a source
        _xfmr("openY_openY", "a", "u"),                 # grounded open wye-wye: passes zero sequence
        _xfmr("DY", "h", "v", (False, True)),           # floating secondary: an island of its own
        {**_xfmr("YD", "h", "w"), "phases": [(1, 0), (1, 2)]},  # a lone unit: no delta to circulate it
        _xfmr("YY", "a", "x", (False, True)), _line("x", "y"),  # floating secondary: blocks it too
    ]
    groups = ldf.zero_sequence_groups(circuit_data)
    as_sets = {frozenset(buses): sorted(kind for kind, _ in sources) for buses, sources in groups}
    assert as_sets == {
        frozenset({"src", "a", "k", "m", "u"}): ["root"],
        frozenset({"b", "c"}): ["DY_alt", "YD"],
        frozenset({"n", "o"}): ["DY", "YD_alt"],
        frozenset({"s"}): ["openY_openD_split"],
        frozenset({"d", "e"}): [], frozenset({"f", "g"}): [], frozenset({"h"}): [], frozenset({"i"}): [],
        frozenset({"r"}): [], frozenset({"v"}): [], frozenset({"w"}): [], frozenset({"x", "y"}): [],
    }
    # In the BFS order of their first bus: f, h and x are two levels down, i, v and w three, d and r four.
    assert ldf.zero_sequence_islands(circuit_data) == [{"f", "g"}, {"h"}, {"x", "y"}, {"i"}, {"v"}, {"w"}, {"d", "e"}, {"r"}]


def _load(name, bus, phases, kw, kvar):
    return {"name": name, "bus": bus, "phases": phases, "num_phases": len(phases), "kw": kw, "kvar": kvar}


def _island_feeder(sec_loads):
    """src - line - pri - floating wye-delta bank - sec - line - far."""
    circuit_data = [_line("src", "pri"), _xfmr("YD", "pri", "sec", (True, False)), _line("sec", "far")]
    loads = {"p1": _load("p1", "pri", (1, 2, 3), 300.0, 100.0), **sec_loads}
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    return circuit_data, {"loads": loads}, node_list


def test_loads_in_an_island_lose_their_zero_sequence_current_and_keep_their_power():
    # s3 is on a bare bus (no nodes given: all of num_phases), and on the same bus as s1.
    sec_loads = {"s1": _load("s1", "sec", (1, 2, 3), 200.0, 90.0), "s2": _load("s2", "far", (1, 2, 3), 50.0, 10.0),
                 "s3": {**_load("s3", "sec", (), 40.0, 15.0), "num_phases": 3}}
    circuit_data, dss_data, node_list = _island_feeder(sec_loads)
    weights = np.array([2.0, 0.6, 0.4])
    p, q = ldf.build_imbalanced_load_profile(dss_data, node_list, weights)
    before = {name: np.array(load["kw_phase"]) + 1j * np.array(load["kvar_phase"]) for name, load in dss_data["loads"].items()}
    p_new, q_new = ldf.remove_zero_sequence_load_current(dss_data, circuit_data, node_list, p, q)
    after = {name: np.array(load["kw_phase"]) + 1j * np.array(load["kvar_phase"]) for name, load in dss_data["loads"].items()}
    a = ldf.pos_seq
    for name in ("s1", "s2", "s3"):
        assert abs(a.conj() @ before[name]) > 0.1 * np.abs(before[name]).sum(), "the skew should draw zero sequence"
        assert abs(a.conj() @ after[name]) < 1e-12 * np.abs(after[name]).sum()
        np.testing.assert_allclose(after[name].sum(), before[name].sum(), rtol=1e-12)
        # The current at balanced voltages loses its mean, i.e. its zero-sequence part.
        current_before, current_after = np.conj(before[name] / a), np.conj(after[name] / a)
        np.testing.assert_allclose(current_after, current_before - current_before.mean(), atol=1e-9 * np.abs(current_before).max())
    np.testing.assert_array_equal(after["p1"], before["p1"])  # not in an island
    # The returned injections are the loads' powers on each bus, with the generator sign.
    def injections(powers):
        s = np.zeros((len(node_list) - 1, 3), dtype=complex)
        for name, load in dss_data["loads"].items():
            s[node_list.index(load["bus"]) - 1] -= powers[name]
        return s
    np.testing.assert_allclose(p_new + 1j * q_new, injections(after), rtol=0, atol=1e-9)
    np.testing.assert_allclose(p + 1j * q, injections(before), rtol=0, atol=1e-9)  # inputs untouched

    # The power flow then has much less to drop: only what the voltages' own unbalance and
    # drop make the currents of the cleaned loads deviate from those at balanced voltages.
    def dropped_fraction(p_inj, q_inj):
        p_full, q_full = np.vstack([np.zeros(3), p_inj]), np.vstack([np.zeros(3), q_inj])
        V, I_bus, _, converged = ldf.solve_power_flow(circuit_data, p_full.reshape(-1), q_full.reshape(-1), slack_bus=0,
                                                      node_list=node_list, v0=4160 / np.sqrt(3), rtol=1e-12, max_iter=100)
        assert converged
        residual = I_bus - ldf.BIM_IV_model(circuit_data, node_list=node_list) @ V
        return np.linalg.norm(residual) / np.linalg.norm(I_bus.reshape(-1, 3)[1:])
    assert dropped_fraction(p_new, q_new) < 0.1 * dropped_fraction(p, q)


def test_balanced_loads_and_feeders_without_islands_are_left_alone():
    sec_loads = {"s1": _load("s1", "sec", (1, 2, 3), 200.0, 90.0)}
    circuit_data, dss_data, node_list = _island_feeder(sec_loads)
    p, q = ldf.build_imbalanced_load_profile(dss_data, node_list, np.ones(3))
    p_new, q_new = ldf.remove_zero_sequence_load_current(dss_data, circuit_data, node_list, p, q)
    np.testing.assert_allclose(p_new, p, rtol=1e-12)
    np.testing.assert_allclose(q_new, q, rtol=1e-12)
    # Grounded, the bank's secondary is still a delta: an island. Below a wye-wye bank, not.
    circuit_data[1] = _xfmr("YY", "pri", "sec")
    p, q = ldf.build_imbalanced_load_profile(dss_data, node_list, np.array([2.0, 0.6, 0.4]))
    p_new, q_new = ldf.remove_zero_sequence_load_current(dss_data, circuit_data, node_list, p, q)
    np.testing.assert_array_equal(p_new, p)
    np.testing.assert_array_equal(q_new, q)


@pytest.mark.parametrize("phases", [(1,), (1, 2)])
def test_loads_on_fewer_phases_in_an_island_are_rejected(phases):
    circuit_data, dss_data, node_list = _island_feeder({"s1": _load("s1", "sec", phases, 20.0, 5.0)})
    p, q = ldf.build_imbalanced_load_profile(dss_data, node_list, np.ones(3))
    with pytest.raises(NotImplementedError, match="only three-phase loads"):
        ldf.remove_zero_sequence_load_current(dss_data, circuit_data, node_list, p, q)


def test_the_linear_models_do_not_read_floating_neutral():
    # The linear models give the same parameters whatever floating_neutral says (see
    # docs/reference.md for how each of them passes zero sequence through each transformer type).
    floating = [_line("src", "a"), _xfmr("YD", "a", "b", (True, False)), _line("b", "c"),
                _xfmr("YY", "a", "d", (True, True)), _xfmr("DY_alt", "a", "e", (False, True))]
    grounded = [{k: v for k, v in e.items() if k != "floating_neutral"} for e in floating]
    _, node_list, _, _ = ldf.check_network_validity(floating)
    single_phase = lambda circuit_data, node_list: ldf.single_phase_lindistflow(circuit_data, node_list=node_list, per_unit=False)
    for model in (ldf.three_phase_lindistflow, ldf.three_phase_lindistflow_real_wrapper, ldf.gan_hxu_3pldf, single_phase):
        for a, b in zip(model(floating, node_list=node_list), model(grounded, node_list=node_list)):
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b, err_msg=model.__name__)
            else:
                assert a == b, model.__name__


# The public feeders of the paper tables (experiments/dss_experiments.py), with their phase
# weights and load scales.
_PAPER_ROWS = {
    ("IEEE_123_Bus-DY", "150"): [([1.0, 1.0, 1.0], 1.0), ([2.0, 0.6, 0.4], 1.0)],
    ("IEEE_123_Bus-DY-balanced", "150"): [([1.2, 0.8, 0.6], 1.0)],
    ("34Bus-DY", "sourcebus"): [([1.0, 1.0, 1.0], 0.205), ([2.0, 0.6, 0.4], 0.121)],
    ("34Bus-DY-balanced", "sourcebus"): [([1.2, 0.8, 0.6], 0.169)],
    ("13Bus-DY", "sourcebus"): [([1.0, 1.0, 1.0], 0.905), ([2.0, 0.6, 0.4], 0.374)],
}


@pytest.mark.parametrize("feeder_name,root", sorted(_PAPER_ROWS))
def test_the_clean_up_leaves_the_paper_feeders_alone(feeder_name, root):
    # Their only island (below the 123-bus feeder's delta-delta bank) has no loads, and the
    # 123-bus feeder's open wye-wye regulator passes zero sequence: the paper rows must not change.
    dss_data, circuit_data = ldf.load_dss_feeder(feeder(feeder_name), feeder_root=root)
    _, node_list, _, _ = ldf.check_network_validity(circuit_data)
    for weights, load_scale in _PAPER_ROWS[(feeder_name, root)]:
        data = {**dss_data, "loads": copy.deepcopy(dss_data["loads"])}
        p, q = ldf.build_imbalanced_load_profile(data, node_list, load_scale * np.asarray(weights))
        loads = copy.deepcopy(data["loads"])
        p_new, q_new = ldf.remove_zero_sequence_load_current(data, circuit_data, node_list, p, q)
        np.testing.assert_array_equal(p_new, p)
        np.testing.assert_array_equal(q_new, q)
        assert data["loads"] == loads
