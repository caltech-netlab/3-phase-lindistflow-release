"""The report printed by experiments/dss_experiments.py."""

import re

import numpy as np
import pytest

from conftest import feeder


def test_the_top_k_report_prints_voltage_magnitudes(capsys):
    # The voltage errors are on |V|. Regression: the report was labelled |V|^2, and its top-k
    # block printed the predicted |V|^2 next to the true |V|.
    from experiments.dss_experiments import run_experiments
    from three_phase_lindistflow import load_dss_feeder

    dss_data, circuit_data = load_dss_feeder(feeder("13Bus-DY"), feeder_root="sourcebus")
    run_experiments(circuit_data, dss_data, np.array([2.0, 0.6, 0.4]), print_topk=True, load_scale=0.374)
    printed = capsys.readouterr().out
    assert "|V|^2" not in printed
    # The voltage rows (those of the branches print complex powers)
    rows = re.findall(r"Phase [ABC]: (\S+)%  true=([-+.\de]+)  pred=([-+.\de]+)\n", printed)
    assert rows
    for err, true, pred in rows:
        assert 100 * abs(float(pred) - float(true)) / float(true) == pytest.approx(float(err), abs=1e-3)
