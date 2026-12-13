"""
Modular tests for functions.
"""
import networkx as nx
import numpy as np
import random
import pytest

import three_phase_lindistflow as ldf
from circuits import *
np.set_printoptions(precision=2, linewidth=256)


def test_against_hxu_YY():
    for circuit in [test_circuit_1, test_circuit_3, test_circuit_4, test_circuit_5]:
        for e in circuit:
            if e['element_type'] not in {'line', 'YY'}:
                e['element_type'] = 'YY'
        C_tilde_0_hxu, R_hxu, X_hxu, C_tilde_S_hxu, node_list_hxu, edge_list_hxu = ldf.gan_hxu_3pldf(circuit)
        C_tilde_0_yx, R_yx, X_yx, C_tilde_S_yx, node_list_yx, edge_list_yx = \
            ldf.three_phase_lindistflow_real_wrapper(circuit, node_list=node_list_hxu, verbose=False)
        C_tilde_0_yx = C_tilde_0_yx[:,[0, 4, 8]].reshape(C_tilde_0_hxu.shape)
        assert node_list_hxu == node_list_yx, f"node_list_hxu:\n{node_list_hxu}\nnode_list_yx:\n{node_list_yx}"
        assert np.allclose(C_tilde_0_hxu, C_tilde_0_yx), f"C_tilde_0_hxu:\n{C_tilde_0_hxu}\nC_tilde_0_yx:\n{C_tilde_0_yx}"
        assert np.allclose(R_hxu, R_yx), f"R_hxu:\n{R_hxu}\nR_yx:\n{R_yx}"
        assert np.allclose(X_hxu, X_yx), f"X_hxu:\n{X_hxu}\nX_yx:\n{X_yx}"
        assert edge_list_hxu == edge_list_yx, f"edge_list_hxu:\n{edge_list_hxu}\nedge_list_yx:\n{edge_list_yx}"
        C_tilde_S_hxu = [C_tilde_S_hxu[edge_list_hxu.index(e)*3:(edge_list_hxu.index(e)+1)*3] for e in edge_list_yx]
        C_tilde_S_hxu = np.concatenate(C_tilde_S_hxu)
        assert np.allclose(C_tilde_S_hxu, C_tilde_S_yx), f"C_tilde_S_hxu:\n{C_tilde_S_hxu}\nC_tilde_S_yx:\n{np.real(C_tilde_S_yx)}\nedge_list:\n{edge_list_yx}\nnode_list:\n{node_list_yx}"


def test_single_phase_line_models():
    circuit = [{
        'element_type': 'line',
        'source': 0,
        'target': 1,
        'phases': (1,),
        'series_impedance': np.diag([5 + 2j, 0j, 0j]),
        'turns_ratio': 1.0,
    }]

    C_0, Z, Z_H, C_inv, node_list, edge_list = ldf.three_phase_lindistflow(circuit, node_list=[0, 1])
    assert C_0.shape == (9, 9)
    assert Z.shape == (9, 9)
    assert Z_H.shape == (9, 9)
    assert C_inv.shape == (9, 9)
    assert node_list == [0, 1]
    assert edge_list == [(0, 1)]

    C_0_hxu, R_hxu, X_hxu, C_inv_hxu, node_list_hxu, edge_list_hxu = ldf.gan_hxu_3pldf(circuit, node_list=[0, 1])
    assert C_0_hxu.shape == (3, 3)
    assert R_hxu.shape == (3, 3)
    assert X_hxu.shape == (3, 3)
    assert C_inv_hxu.shape == (3, 3)
    assert node_list_hxu == [0, 1]
    assert edge_list_hxu == [(0, 1)]

    C_0_1p, R_1p, X_1p, C_inv_1p, node_list_1p, V_base, edge_list_1p = ldf.single_phase_lindistflow(circuit, per_unit=False, node_list=[0, 1])
    assert C_0_1p.shape == (1,)
    assert R_1p.shape == (1, 1)
    assert X_1p.shape == (1, 1)
    assert C_inv_1p.shape == (1, 1)
    assert node_list_1p == [0, 1]
    assert edge_list_1p == [(0, 1)]
    assert np.isfinite(C_0_1p).all()
    assert np.isfinite(R_1p).all()
    assert np.isfinite(X_1p).all()

    Y = ldf.BIM_IV_model(circuit, node_list=[0, 1])
    assert Y.shape == (6, 6)
    assert np.isfinite(Y).all()



@pytest.mark.parametrize("element_type,turns_ratio,z", [
    # The same 4.16 kV : 480 V transformer as each connection; delta windings carry 3x the
    # wye-base impedance (see tests/test_solve_power_flow.py).
    ("YY", 4160 / 480, 0.3461 + 1.3844j),
    ("DY_alt", 4160 / (480 / np.sqrt(3)), 3 * (0.3461 + 1.3844j)),
    ("DD", 4160 / 480, 3 * (0.3461 + 1.3844j)),
])
def test_single_phase_matches_three_phase_on_balanced_transformer(element_type, turns_ratio, z):
    # Under balanced load the single-phase equivalent must reproduce the three-phase model.
    # Regression: DD impedance was not reduced to its wye equivalent (a third).
    circuit = [{"element_type": element_type, "source": 0, "target": 1,
                "turns_ratio": turns_ratio, "series_impedance": np.eye(3) * z}]
    V0 = 4160 / np.sqrt(3) * ldf.pos_seq
    p, q = np.full(3, -100e3), np.full(3, -100e3 / 3)
    C_0, R, X, _, _, _ = ldf.three_phase_lindistflow_real_wrapper(circuit, node_list=[0, 1])
    v_sq_3p = np.real(C_0 @ ldf.vectorize(np.outer(V0, V0.conj())) + R @ p + X @ q)
    C_0_1p, R_1p, X_1p, _, _, _, _ = ldf.single_phase_lindistflow(circuit, per_unit=False, node_list=[0, 1])
    v_sq_1p = C_0_1p * np.abs(V0[0]) ** 2 + 2 * (R_1p @ p[:1] + X_1p @ q[:1])
    np.testing.assert_allclose(v_sq_3p, v_sq_1p[0], rtol=1e-9)

def test_line_phase_mismatch_raises():
    circuit = [{
        'element_type': 'line',
        'source': 0,
        'target': 1,
        'phases': (1,),
        'series_impedance': np.diag([0j, 5 + 2j, 0j]),
        'turns_ratio': 1.0,
    }]

    with pytest.raises(ValueError):
        ldf.three_phase_lindistflow(circuit, node_list=[0, 1])


def test_line_phase_check_counts_any_nonzero_impedance():
    """A line's phase is present however small its self-impedance.

    Regression: the check used np.allclose(z, 0), whose 1e-8 ohm tolerance read a 3e-11 ohm
    single-phase connector as having no phases and rejected it.
    """
    tiny = 2.9e-11 + 2.9e-11j
    connector = {
        'element_type': 'line',
        'source': 0,
        'target': 1,
        'phases': (2,),
        'series_impedance': np.diag([0j, tiny, 0j]),
    }
    ldf.validate_line_phase_structure(connector)
    assert ldf.to_single_phase_series_impedance({**connector, 'phases': ()}) == tiny

    # A tiny impedance on an undeclared phase is still a phase, and a declared phase
    # with an exactly zero impedance is still missing.
    with pytest.raises(ValueError):
        ldf.validate_line_phase_structure({**connector, 'series_impedance': np.diag([tiny, tiny, 0j])})
    with pytest.raises(ValueError):
        ldf.validate_line_phase_structure({**connector, 'series_impedance': np.zeros((3, 3), dtype=complex)})


def test_against_hand_derivation():
    N = 2
    z_01 = (1 + 3j) * np.eye(3, dtype=complex)
    z_12 = np.array([
        [1.10 + 1.05j, 0.30 + 0.40j, 0.25 + 0.35j],
        [0.30 + 0.40j, 1.15 + 1.00j, 0.30 + 0.45j],
        [0.25 + 0.35j, 0.30 + 0.45j, 1.05 + 1.10j],
    ], dtype=complex)
    a_01 = 2 * np.sqrt(3)
    circuit_data_YD_line = [
        {
            "element_type": "YD",
            "source": 0,
            "target": 1,
            "turns_ratio": a_01,
            "series_impedance": z_01,
        },
        {
            "element_type": "line",
            "source": 1,
            "target": 2,
            "series_impedance": z_12,
        },
    ]
    # Hand derivation (per-branch, recursive voltage solution)
    A_j_9x9, A_k_9x9, B_9x9, B_H_9x9 = ldf.component_model(circuit_data_YD_line)
    assert np.allclose(A_j_9x9[0],  np.eye(9)), f"A_j_9x9[0]:\n{A_j_9x9[0]}"
    assert np.allclose(A_k_9x9[0],  np.kron(ldf.Gamma, ldf.Gamma)), f"A_k_9x9[0]:\n{A_k_9x9[0]}"
    assert np.allclose(B_9x9[0],  np.kron(z_01.conj(), ldf.I_3)), f"B_9x9[0]:\n{B_9x9[0]}"
    assert np.allclose(B_H_9x9[0],  np.kron(ldf.I_3, z_01)), f"B_H_9x9[0]:\n{B_H_9x9[0]}"
    assert np.allclose(A_j_9x9[1],  np.eye(9)), f"A_j_9x9[1]:\n{A_j_9x9[1]}"
    assert np.allclose(A_k_9x9[1],  np.eye(9)), f"A_k_9x9[1]:\n{A_k_9x9[1]}"
    assert np.allclose(B_9x9[1],  np.kron(z_12.conj(), ldf.I_3)), f"B_9x9[1]:\n{B_9x9[1]}"
    assert np.allclose(B_H_9x9[1],  np.kron(ldf.I_3, z_12)), f"B_H_9x9[1]:\n{B_H_9x9[1]}"
    C_0h, K_1h, K_2h = np.zeros((9*N, 9), dtype=complex), np.zeros((9*N, 9*N), dtype=complex), np.zeros((9*N, 9*N), dtype=complex)
    # Branch 01
    C_01 = (a_01 ** (-2)) * (1/9) * np.kron(ldf.Gamma.T, ldf.Gamma.T)   # pseudoinverse of a_01^2 * A_k_9x9[0]
    K_1h[:9, :9] = - C_01 @ np.kron(z_01.conj(), ldf.I_3)           # Effect of S_01 on node 1
    K_2h[:9, :9] = - C_01 @ np.kron(ldf.I_3, z_01)                  # Effect of S_01 on node 1
    C_0h[:9] = C_01 @ A_j_9x9[0]                                    # Effect of V_0 on node 1
    # Branch 12
    C_12 = np.eye(9)                                                # pseudoinverse of a_12^2 * A_k_9x9[1]
    K_1h[9:18, :9] = - C_12 @ C_01 @ np.kron(z_01.conj(), ldf.I_3)  # Effect of S_01 on node 2
    K_2h[9:18, :9] = - C_12 @ C_01 @ np.kron(ldf.I_3, z_01)         # Effect of S_01 on node 2
    K_1h[9:18, 9:18] = - C_12 @ np.kron(z_12.conj(), ldf.I_3)       # Effect of S_12 on node 2
    K_2h[9:18, 9:18] = - C_12 @ np.kron(ldf.I_3, z_12)              # Effect of S_12 on node 2
    C_0h[9:18] = C_12 @ A_j_9x9[1] @ C_01
    # Recursive power solution
    C_invh = np.zeros((18, 18), dtype=complex)
    C_invh[:9, :9] = - (1/3) * np.kron(ldf.Gamma, ldf.Gamma)
    C_invh[:9, 9:18] = - (1/3) * np.kron(ldf.Gamma, ldf.Gamma)
    C_invh[9:18, 9:18] = - np.eye(9)
    # Compare with function output
    C_0, Z, Z_H, C_inv, node_list, edge_list = \
        ldf.three_phase_lindistflow(circuit_data_YD_line, node_list=[0, 1, 2])
    assert node_list == [0, 1, 2], f"node_list:\n{node_list}"
    assert edge_list == [(0, 1), (1, 2)], f"edge_list:\n{edge_list}"
    err_msg = []
    for name, A, B in [
        ("C_0", C_0h, C_0),
        ("Z", K_1h @ C_invh, Z),
        ("Z_H", K_2h @ C_invh, Z_H),
        ("C_inv", C_invh, C_inv),
    ]:
        err_msg.extend(compare_blockwise(A, B, block_size=9, name=name))
    assert not err_msg, "\n".join(err_msg)


def test_hand_derivation_against_linear_constraint():
    N = 2
    z_01 = (1 + 3j) * np.eye(3, dtype=complex)
    z_12 = np.array([
        [1.10 + 1.05j, 0.30 + 0.40j, 0.25 + 0.35j],
        [0.30 + 0.40j, 1.15 + 1.00j, 0.30 + 0.45j],
        [0.25 + 0.35j, 0.30 + 0.45j, 1.05 + 1.10j],
    ], dtype=complex)
    a_01 = 2 * np.sqrt(3)
    circuit_data_YD_line = [
        {
            "element_type": "YD",
            "source": 0,
            "target": 1,
            "turns_ratio": a_01,
            "series_impedance": z_01,
        },
        {
            "element_type": "line",
            "source": 1,
            "target": 2,
            "series_impedance": z_12,
        },
    ]
    # Build linear constraint matrices by hand (per-branch)
    A_j_9x9, A_k_9x9, B_9x9, B_H_9x9 = ldf.component_model(circuit_data_YD_line)
    assert np.allclose(A_j_9x9[0],  np.eye(9)), f"A_j_9x9[0]:\n{A_j_9x9[0]}"
    assert np.allclose(A_k_9x9[0],  np.kron(ldf.Gamma, ldf.Gamma)), f"A_k_9x9[0]:\n{A_k_9x9[0]}"
    assert np.allclose(B_9x9[0],  np.kron(z_01.conj(), ldf.I_3)), f"B_9x9[0]:\n{B_9x9[0]}"
    assert np.allclose(B_H_9x9[0],  np.kron(ldf.I_3, z_01)), f"B_H_9x9[0]:\n{B_H_9x9[0]}"
    assert np.allclose(A_j_9x9[1],  np.eye(9)), f"A_j_9x9[1]:\n{A_j_9x9[1]}"
    assert np.allclose(A_k_9x9[1],  np.eye(9)), f"A_k_9x9[1]:\n{A_k_9x9[1]}"
    assert np.allclose(B_9x9[1],  np.kron(z_12.conj(), ldf.I_3)), f"B_9x9[1]:\n{B_9x9[1]}"
    assert np.allclose(B_H_9x9[1],  np.kron(ldf.I_3, z_12)), f"B_H_9x9[1]:\n{B_H_9x9[1]}"
    C_Th, D_zh, D_z_Hh = np.zeros((9*N, 9*(N+1)), dtype=complex), np.zeros((9*N, 9*N), dtype=complex), np.zeros((9*N, 9*N), dtype=complex)
    C_Th[:9, :9] = np.eye(9)                                        # Branch 01
    C_Th[:9, 9:18] = - (a_01 ** 2) * np.kron(ldf.Gamma, ldf.Gamma)  # Branch 01
    D_zh[:9, :9] = np.kron(z_01.conj(), ldf.I_3)             # Branch 01
    D_z_Hh[:9, :9] = np.kron(ldf.I_3, z_01)                    # Branch 01
    C_Th[9:18, 9:18] = np.eye(9)                             # Branch 12
    C_Th[9:18, 18:27] = - np.eye(9)                          # Branch 12
    D_zh[9:18, 9:18] = np.kron(z_12.conj(), ldf.I_3)         # Branch 12
    D_z_Hh[9:18, 9:18] = np.kron(ldf.I_3, z_12)                # Branch 12
    # Compare with function output
    C_T, D_z, D_z_H, _, _, node_list, edge_list = \
        ldf.three_phase_lindistflow_linear_constraint(circuit_data_YD_line, node_list=[0, 1, 2])
    err_msg = []
    for name, A, B in [
        ("C_0", C_Th, C_T),
        ("K_1", D_zh, D_z),
        ("K_2", D_z_Hh, D_z_H),
    ]:
        err_msg.extend(compare_blockwise(A, B, block_size=9, name=name, atol=1e-7))
    assert not err_msg, "\n".join(err_msg)
    # Take the pseudoinverse by hand (row by row)
    C_hat_T_pinv_h = np.zeros((9*N, 9*N), dtype=complex)
    C_hat_T_pinv_h[:9, :9] = - ((a_01 ** (-2)) * (1/9) * np.kron(ldf.Gamma.T, ldf.Gamma.T))
    C_hat_T_pinv_h[:9, 9:] = np.zeros((9, 9))
    C_hat_T_pinv_h[9:, :9] = - ((a_01 ** (-2)) * (1/9) * np.kron(ldf.Gamma.T, ldf.Gamma.T))
    C_hat_T_pinv_h[9:, 9:] = - np.eye(9)
    # IMPORTANT: pseudoinverse of C_hat_T is not the same as hand derivation
    # i.e. Taking the pseudoinverse row by row is different from taking the pseudoinverse of the whole matrix
    # C_hat_T_pinv = np.linalg.pinv(C_T[:, 9:], rcond=1e-7)
    # err_msg = compare_blockwise(C_hat_T_pinv_h, C_hat_T_pinv, block_size=9, name="C_hat_T_pinv", atol=1e-7)
    # assert not err_msg, "\n".join(err_msg)
    
    # Multiply both sides of the linear constraint by the pseudoinverse
    C_0h = - C_hat_T_pinv_h @ C_T[:, :9]
    K_1h = C_hat_T_pinv_h @ D_z
    K_2h = C_hat_T_pinv_h @ D_z_H
    C_0, Z, Z_H, C_inv, node_list, edge_list = \
        ldf.three_phase_lindistflow(circuit_data_YD_line, node_list=[0, 1, 2])
    assert node_list == [0, 1, 2], f"node_list:\n{node_list}"
    assert edge_list == [(0, 1), (1, 2)], f"edge_list:\n{edge_list}"
    err_msg = []
    for name, A, B, atol in [
        ("C_0", C_0h, C_0, 1e-7),
        ("K_1", K_1h @ C_inv, Z, 1e-7),
        ("K_2", K_2h @ C_inv, Z_H, 1e-7),
    ]:
        err_msg.extend(compare_blockwise(A, B, block_size=9, name=name, atol=atol))
    assert not err_msg, "\n".join(err_msg)


def compare_blockwise(A, B, block_size=9, name="Matrix", atol=1e-8):
    """
    Compare two matrices blockwise and return error messages for differing blocks.
    """
    err_msg = []
    for i in range(0, A.shape[0], block_size):
        for j in range(0, A.shape[1], block_size):
            block_A = A[i:i+block_size, j:j+block_size]
            block_B = B[i:i+block_size, j:j+block_size]
            if not np.allclose(block_A, block_B, atol=atol):
                err_msg.append(f"{name} block ({i//block_size},{j//block_size}) differs:\n{block_A}\nvs\n{block_B}")
    return err_msg


def compare_blocks(A, B, bs=3, thresh=1e-6):
    """
    Return indices of the 3x3 blocks where A and B differ.
    """
    diff_indices = []
    for i in range(0, A.shape[0], bs):
        for j in range(0, A.shape[1], bs):
            if not (np.abs(A[i:i+bs, j:j+bs] - B[i:i+bs, j:j+bs]) < thresh).all():
                diff_indices.append((i//bs, j//bs))
    return diff_indices


def get_different_blocks(A, B, diff_indices, bs=3):
    """
    Return the blocks of A and B that differ.
    """
    different_blocks = []
    for i, j in diff_indices:
        block_A = A[i*bs:(i+1)*bs, j*bs:(j+1)*bs]
        block_B = B[i*bs:(i+1)*bs, j*bs:(j+1)*bs]
        different_blocks.append((block_A, block_B))
    return different_blocks


def test_larger_fixed_circuits_assemble():
    """The multi-branch fixture circuits assemble without error."""
    for test_circuit in [test_circuit_4, test_circuit_5, test_circuit_6]:
        _ = ldf.three_phase_lindistflow(test_circuit, node_list=list(range(len(test_circuit) + 1)))


def generate_random_tree_graph(num_nodes, seed=None):
    """
    Generate a random radial circuit with the given number of nodes, assigning each
    edge a random element type from ['line', 'YY', 'DD', 'DY', 'YD'].
    This is a helper, not a test.
    """
    if num_nodes < 2:
        return []

    rng = random.Random(seed)
    # Step 1: Generate a random tree using NetworkX
    tree = nx.random_labeled_tree(num_nodes, seed=seed)

    # Step 2: Convert to directed graph pointing away from root (node 0)
    edges = list(nx.bfs_edges(tree, source=0))  # Breadth-first edges from node 0
    graph = []

    element_types = ['line', 'YY', 'DD', 'DY', 'YD']

    for source, target in edges:
        element_type = rng.choice(element_types)

        component = {
            'element_type': element_type,
            'source': source,
            'target': target,
            'series_impedance': complex(rng.randint(1, 10), rng.randint(1, 10)),
        }
        if element_type != 'line':
            component['turns_ratio'] = round(rng.uniform(0.3, 1.5), 2)

        graph.append(component)

    return graph


@pytest.mark.parametrize("seed", range(5))
def test_random_radial_circuits_assemble(seed):
    """Arbitrary radial topologies with mixed transformer types produce well-formed models.

    A structural check only: it exercises topology handling and the per-element-type
    component models, not numerical accuracy.
    """
    circuit = generate_random_tree_graph(12, seed=seed)
    node_list = list(range(len(circuit) + 1))
    C_0, Z, Z_H, C_inv, out_nodes, edge_list = ldf.three_phase_lindistflow(circuit, node_list=node_list)
    N = len(node_list) - 1
    assert out_nodes == node_list
    assert len(edge_list) == N
    assert C_0.shape == (N * 9, 9)
    assert Z.shape == Z_H.shape == C_inv.shape == (N * 9, N * 9)
    for name, arr in [("C_0", C_0), ("Z", Z), ("Z_H", Z_H), ("C_inv", C_inv)]:
        assert np.isfinite(arr).all(), f"{name} contains non-finite entries for seed={seed}"


@pytest.mark.parametrize("seed", range(5))
def test_any_node_order_from_the_root_gives_the_same_model(seed):
    # Regression: the model went down the tree in node index order, so a node_list with nodes
    # before their parents silently gave wrong C_0, Z and Z_H, as did one not starting at the root.
    circuit = generate_random_tree_graph(12, seed=seed)
    bfs = ldf.check_network_validity(circuit)[1]
    children_first = bfs[:1] + bfs[:0:-1]
    C_0, Z, Z_H, C_inv, _, _ = ldf.three_phase_lindistflow(circuit, node_list=bfs)
    C_0_r, Z_r, Z_H_r, C_inv_r, _, _ = ldf.three_phase_lindistflow(circuit, node_list=children_first)
    # Rows (and columns) of each node in the second order, taken in the BFS order
    pos = {n: k for k, n in enumerate(children_first[1:])}
    idx = np.concatenate([np.arange(9 * pos[n], 9 * pos[n] + 9) for n in bfs[1:]])
    assert np.allclose(C_0_r[idx], C_0)
    assert np.allclose(Z_r[np.ix_(idx, idx)], Z) and np.allclose(Z_H_r[np.ix_(idx, idx)], Z_H)
    assert np.allclose(C_inv_r[:, idx], C_inv)
    with pytest.raises(ValueError, match="starting at the root"):
        ldf.three_phase_lindistflow(circuit, node_list=bfs[1:] + bfs[:1])


def zero_out(a, threshold=1e-7):
    a[np.abs(a) < threshold] = 0
