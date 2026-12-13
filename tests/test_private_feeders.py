"""Private-feeder support of the experiments: the clean-up of experiments/utility_feeder.py, and
the rows experiments/private_feeders.py reads from the gitignored data/private/dss_experiments.json.

The private feeders themselves cannot be part of the test suite, so these checks use small
synthetic circuits.
"""

import json

import numpy as np
import pytest

from conftest import feeder
from experiments.private_feeders import private_feeder_rows
from experiments.utility_feeder import (
    Z_FLOOR_OHM,
    drop_open_transformer_banks,
    floor_small_impedances,
    open_ties_to_placeholder_buses,
)


def _line(source, target, element_name=None, z=0.1):
    return {"element_name": element_name or f"{source}-{target}", "element_type": "line", "source": source,
            "target": target, "phases": (1, 2, 3), "series_impedance": z * np.eye(3, dtype=complex)}


def _dss_data(switches, load_buses):
    return {"reactors": {name: {} for name in switches}, "capacitors": {},
            "loads": {f"ld_{bus}": {"bus": bus, "kw": 10.0} for bus in load_buses}}


def test_open_ties_removes_the_placeholder_that_breaks_the_most_loops():
    # The placeholder p is tied to a, b and c (two loops). The switch-only junction j between a
    # and b also breaks a loop, and sorts first, but p breaks more.
    circuit_data = [_line("root", "a"), _line("a", "c"), _line("a", "j", "sw_aj"), _line("j", "b", "sw_jb"),
                    _line("a", "p", "sw_ap"), _line("b", "p", "sw_bp"), _line("c", "p", "sw_cp")]
    dss_data = _dss_data(["sw_aj", "sw_jb", "sw_ap", "sw_bp", "sw_cp"], ["b", "c"])
    cleaned, removed = open_ties_to_placeholder_buses(circuit_data, dss_data, "root")
    assert removed == [("p", 3)]
    assert {e["element_name"] for e in cleaned} == {"root-a", "a-c", "sw_aj", "sw_jb"}


def test_open_ties_keeps_a_switch_only_bus_that_loads_hang_on():
    # Removing j breaks the loop through x, but would cut off the load at b.
    circuit_data = [_line("root", "a"), _line("a", "j", "sw_aj"), _line("j", "b", "sw_jb"), _line("j", "x", "sw_jx"),
                    _line("a", "x")]
    cleaned, removed = open_ties_to_placeholder_buses(circuit_data, _dss_data(["sw_aj", "sw_jb", "sw_jx"], ["b"]), "root")
    assert removed == []
    assert cleaned == circuit_data


def test_open_ties_refuses_to_guess_between_equal_candidates():
    circuit_data = [_line("root", "a"), _line("a", "b"), _line("a", "p", "sw_ap"), _line("b", "p", "sw_bp"),
                    _line("a", "j", "sw_aj"), _line("j", "b", "sw_jb")]
    dss_data = _dss_data(["sw_ap", "sw_bp", "sw_aj", "sw_jb"], ["b"])
    with pytest.raises(ValueError, match="cannot tell"):
        open_ties_to_placeholder_buses(circuit_data, dss_data, "root")


def test_drop_open_transformer_banks_drops_what_they_feed():
    split_bank = {"element_name": "split", "element_type": "openY_openD_split", "source": "a", "target": "s",
                  "phases": [[1, 2], [1, 2, 3]], "series_impedance": np.eye(3, dtype=complex)}
    # Open wye-wye banks are modeled throughout, and stay.
    open_wye_bank = {"element_name": "open_wye", "element_type": "openY_openY", "source": "a", "target": "w",
                     "phases": [[1, 2], [1, 2]], "series_impedance": np.diag([1, 1, 0]).astype(complex)}
    open_delta_bank = {**open_wye_bank, "element_name": "open_delta", "element_type": "openY_openD", "target": "d"}
    circuit_data = [_line("root", "a"), _line("a", "b"), split_bank, _line("s", "drop"), open_wye_bank,
                    open_delta_bank]
    loads = _dss_data([], ["b", "s", "drop", "w", "d"])
    cleaned, n_banks, dropped_kw = drop_open_transformer_banks(circuit_data, loads, "root")
    assert {e["element_name"] for e in cleaned} == {"root-a", "a-b", "open_wye"}
    assert (n_banks, dropped_kw) == (2, 30.0)


def test_floor_small_impedances_counts_only_what_it_raises():
    zero_kva_regulator = {"element_name": "reg", "element_type": "YY", "source": "a", "target": "b",
                          "phases": [[1, 2, 3], [1, 2, 3]], "series_impedance": np.zeros((3, 3), dtype=complex)}
    single_phase_jumper = {**_line("c", "e", "jumper_b", z=0), "phases": (2,)}
    single_phase_jumper["series_impedance"][1, 1] = 2e-8
    circuit_data = [
        _line("root", "a", "jumper", z=2e-8),
        _line("a", "c", "switch", z=Z_FLOOR_OHM * (1 - 1e-16)),  # at the floor up to rounding
        _line("c", "d", "cable", z=0.2),
        zero_kva_regulator,
        single_phase_jumper,
    ]
    floored = floor_small_impedances(circuit_data)
    assert floored == ["line", "YY", "line"]
    np.testing.assert_array_equal(circuit_data[0]["series_impedance"], Z_FLOOR_OHM * np.eye(3))
    np.testing.assert_array_equal(circuit_data[3]["series_impedance"], Z_FLOOR_OHM * np.eye(3))
    np.testing.assert_array_equal(circuit_data[4]["series_impedance"], np.diag([0, Z_FLOOR_OHM, 0]))
    assert circuit_data[2]["series_impedance"][0, 0] == 0.2


def test_private_feeder_rows_read_the_configuration(tmp_path):
    assert private_feeder_rows(tmp_path / "missing.json") == []
    (tmp_path / "secret_feeder").mkdir()
    # Written as in the DSS files: parsed bus names are lowercase.
    config = {"feeders": [{"label": "utility feeder", "path": "secret_feeder", "root": "Head",
                           "prepare": "utility_feeder",
                           "rows": [{"phase_weights": [2.0, 0.6, 0.4], "load_scale": 0.5}]}]}
    config_path = tmp_path / "dss_experiments.json"
    config_path.write_text(json.dumps(config))
    (row,) = private_feeder_rows(config_path)
    assert row["feeder"] == str(tmp_path / "secret_feeder")
    no_prepare = {key: value for key, value in config["feeders"][0].items() if key != "prepare"}
    config_path.write_text(json.dumps({"feeders": [no_prepare]}))
    assert private_feeder_rows(config_path)[0]["prepare"] is None
    config_path.write_text(json.dumps(config))
    assert (row["root"], row["label"], row["prepare"], row["load_scale"]) == ("head", "utility feeder", "utility_feeder", 0.5)
    np.testing.assert_array_equal(row["phase_weights"], [2.0, 0.6, 0.4])

    for change, match in (({"path": "elsewhere"}, "does not exist"), ({"prepare": "nope"}, "unknown 'prepare'")):
        config_path.write_text(json.dumps({"feeders": [{**config["feeders"][0], **change}]}))
        with pytest.raises(ValueError, match=match) as error:
            private_feeder_rows(config_path)
        assert "secret_feeder" not in str(error.value) and "elsewhere" not in str(error.value)


@pytest.mark.parametrize("name_excluded_branches", [True, False])
def test_run_experiments_can_withhold_branch_names(capsys, name_excluded_branches):
    from experiments.dss_experiments import run_experiments
    from three_phase_lindistflow import load_dss_feeder

    dss_data, circuit_data = load_dss_feeder(feeder("13Bus-DY"), feeder_root="sourcebus")
    result = run_experiments(circuit_data, dss_data, np.ones(3), load_scale=0.905,
                             name_excluded_branches=name_excluded_branches)
    assert result["excluded_branches"], "the 13-bus feeder should have a zero-flow branch"
    printed = capsys.readouterr().out
    assert all((name in printed) == name_excluded_branches for name in result["excluded_branches"])
    assert f"excluding {len(result['excluded_branches'])} zero-flow branches" in printed
