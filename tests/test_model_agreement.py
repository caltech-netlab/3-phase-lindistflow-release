"""All LinDistFlow variants must agree with a nonlinear ground truth on a balanced feeder.

On a balanced network with wye loads and no transformers, the three-phase model, the
Gan et al. three-phase model and the classical single-phase model should all reproduce
the exact solution to within their (shared) linearization error. This is the test that
catches scaling mistakes in how each model is driven — notably the factor relating
per-phase injections to the averaged R, X of `single_phase_lindistflow`.

Assertions are on the squared-voltage *drop*, not on |V|^2 itself: on a lightly loaded
feeder the drop is a small fraction of nominal, so a prediction that is wrong by a
factor of three in the drop still matches |V|^2 to within a loose rtol.
"""

import numpy as np
import pytest

import three_phase_lindistflow as ldf

BASE_KV = 12.47
V0_PHASE = BASE_KV * 1e3 / np.sqrt(3.0)


def _ladder_circuit(n_branches=3):
    """A radial chain of balanced three-phase lines."""
    impedances = [0.30 + 0.60j, 0.60 + 1.20j, 0.15 + 0.30j, 0.45 + 0.90j]
    return [
        {
            "element_type": "line",
            "source": i,
            "target": i + 1,
            "series_impedance": np.diag([impedances[i % len(impedances)]] * 3),
            "phases": (1, 2, 3),
        }
        for i in range(n_branches)
    ]


def _bim_ground_truth(circuit_data, node_list, s_phase):
    """Exact (nonlinear) solution via fixed-point iteration on Y V = conj(S/V)."""
    Y = ldf.BIM_IV_model(circuit_data, node_list=node_list)
    blocks = ldf.matrix2block(Y, 3)
    y_nn = ldf.block2matrix(blocks[1:, 1:])
    y_n0 = ldf.block2matrix(blocks[1:, :1])
    v0 = V0_PHASE * ldf.pos_seq
    v_n = np.tile(v0, len(node_list) - 1).astype(complex)
    for _ in range(200):
        i_n = np.conj(s_phase.reshape(-1) / v_n)
        v_new = np.linalg.solve(y_nn, i_n - y_n0 @ v0)
        if np.max(np.abs(v_new - v_n)) < 1e-9:
            v_n = v_new
            break
        v_n = v_new
    else:
        pytest.fail("ground-truth fixed point did not converge")
    return v0, v_n.reshape(-1, 3)


def _assert_drop_match(v_sq_gt, v_sq_pred, v_sq_nominal, rtol=1e-2, name=""):
    drop_gt = v_sq_nominal - v_sq_gt
    drop_pred = v_sq_nominal - v_sq_pred
    np.testing.assert_allclose(
        drop_pred, drop_gt, rtol=rtol, atol=0,
        err_msg=f"{name} squared-voltage drop mismatch\nground truth:\n{drop_gt}\npredicted:\n{drop_pred}",
    )


@pytest.fixture
def balanced_case():
    circuit_data = _ladder_circuit()
    node_list = list(range(len(circuit_data) + 1))
    n = len(node_list) - 1
    p = np.tile(np.array([-45e3, -45e3, -45e3]), (n, 1))
    q = np.tile(np.array([-18e3, -18e3, -18e3]), (n, 1))
    v0, v_gt = _bim_ground_truth(circuit_data, node_list, p + 1j * q)
    return circuit_data, node_list, p, q, v0, v_gt


def test_three_phase_matches_ground_truth(balanced_case):
    circuit_data, node_list, p, q, v0, v_gt = balanced_case
    C_0, R, X, _, _, _ = ldf.three_phase_lindistflow_real_wrapper(circuit_data, node_list=node_list)
    v0_vec = ldf.vectorize(np.outer(v0, np.conj(v0)))
    pred = (C_0 @ v0_vec + R @ p.reshape(-1) + X @ q.reshape(-1)).reshape(-1, 3)
    _assert_drop_match(np.abs(v_gt) ** 2, pred, np.abs(v0) ** 2, name="3-phase")


def test_hxu_matches_ground_truth(balanced_case):
    circuit_data, node_list, p, q, v0, v_gt = balanced_case
    C_0, R, X, _, _, _ = ldf.gan_hxu_3pldf(circuit_data, node_list=node_list)
    pred = (C_0 @ (np.abs(v0) ** 2) + R @ p.reshape(-1) + X @ q.reshape(-1)).reshape(-1, 3)
    _assert_drop_match(np.abs(v_gt) ** 2, pred, np.abs(v0) ** 2, name="hxu")


def test_single_phase_matches_ground_truth(balanced_case):
    """single_phase_lindistflow returns R, X AVERAGED over phases, so it is driven by
    per-phase p, q with a factor of 2. Driving it with 2/3 understates the drop 3x."""
    circuit_data, node_list, p, q, v0, v_gt = balanced_case
    C_0, R, X, _, _, _, _ = ldf.single_phase_lindistflow(circuit_data, per_unit=False, node_list=node_list)
    pred = C_0 * (np.abs(v0[0]) ** 2) + 2.0 * (R @ p[:, 0] + X @ q[:, 0])
    _assert_drop_match(np.abs(v_gt[:, 0]) ** 2, pred, np.abs(v0[0]) ** 2, name="1-phase")


def test_single_phase_assertion_detects_wrong_scaling(balanced_case):
    """Guard on the guard: the drop-based check must actually reject the 2/3 scaling."""
    circuit_data, node_list, p, q, v0, v_gt = balanced_case
    _, R, X, _, _, _, _ = ldf.single_phase_lindistflow(circuit_data, per_unit=False, node_list=node_list)
    wrong = (np.abs(v0[0]) ** 2) + (2.0 / 3.0) * (R @ p[:, 0] + X @ q[:, 0])
    with pytest.raises(AssertionError):
        _assert_drop_match(np.abs(v_gt[:, 0]) ** 2, wrong, np.abs(v0[0]) ** 2, name="1-phase (deliberately wrong)")
