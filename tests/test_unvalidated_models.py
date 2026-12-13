"""The core model warns when a circuit contains a bank whose component model is not validated."""

import inspect
import warnings

import numpy as np
import pytest

import three_phase_lindistflow as ldf

Z = np.diag([0.3 + 0.6j] * 3)
SPLIT_BANK = {
    "element_type": "openY_openD_split", "source": "j", "target": "k", "series_impedance": Z,
    "turns_ratio": 20.0, "winding_pairing": (((1,), (1, 2)), ((2,), (2, 3))),
    "split_phase": ((1,), (1, 2)), "open_phase": ((3,), (1, 3)),
}
OPEN_DELTA_BANK = {
    "element_type": "openD_openD", "source": "k", "target": "m", "series_impedance": Z,
    "turns_ratio": 2.0, "winding_pairing": (((1, 2), (1, 2)), ((2, 3), (2, 3))),
    "open_phase": ((1, 3), (1, 3)),
}
OPEN_DELTA_SPLIT_BANK = {
    "element_type": "openD_openD_split", "source": "j", "target": "k", "series_impedance": Z,
    "turns_ratio": 20.0, "winding_pairing": (((1, 2), (1, 2)), ((2, 3), (2, 3))),
    "split_phase": ((1, 2), (1, 2)), "open_phase": ((1, 3), (1, 3)),
}
OPEN_WYE_BANK = {
    "element_type": "openY_openY", "source": "j", "target": "k", "turns_ratio": 2.0,
    "phases": [[1, 2], [1, 2]], "series_impedance": np.diag([0.3 + 0.6j, 0.3 + 0.6j, 0]),
}
LINE = {"element_type": "line", "source": "j", "target": "k", "series_impedance": Z, "phases": (1, 2, 3)}

ENTRY_POINTS = [ldf.component_model, ldf.three_phase_lindistflow, ldf.three_phase_lindistflow_real_wrapper,
                ldf.three_phase_lindistflow_linear_constraint]


def _record(model, circuit_data):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        model(circuit_data)
    return [w for w in record if issubclass(w.category, UserWarning)], line


@pytest.mark.parametrize("model", ENTRY_POINTS, ids=lambda m: m.__name__)
def test_open_and_split_phase_banks_warn_once_at_the_call(model):
    record, line = _record(model, [SPLIT_BANK, OPEN_DELTA_BANK])
    assert len(record) == 1, [str(w.message) for w in record]
    assert "openD_openD, openY_openD_split transformer banks have not been validated" in str(record[0].message)
    # The warning points at the caller's line, not into the package.
    assert (record[0].filename, record[0].lineno) == (__file__, line)


def test_open_delta_split_bank_warns():
    record, _ = _record(ldf.component_model, [OPEN_DELTA_SPLIT_BANK])
    assert len(record) == 1 and "openD_openD_split transformer banks" in str(record[0].message)


@pytest.mark.parametrize("circuit_data", [[LINE], [OPEN_WYE_BANK]], ids=["line", "openY_openY"])
def test_validated_elements_do_not_warn(circuit_data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ldf.three_phase_lindistflow(circuit_data)
