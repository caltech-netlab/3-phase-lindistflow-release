import three_phase_lindistflow as ldf
from three_phase_lindistflow import DataLoader
from conftest import feeder


def test_tiny_dy_dy_line_3phase():
    data_loader = DataLoader(feeder("tiny_dy_dy_line_3phase"))
    network_data = data_loader.parse()
    # Load.dss defines three separate single-phase wye loads at bus3, one per phase.
    # dss_data["loads"] mirrors the OpenDSS model as-is; consolidating them into a
    # single 3-phase load is a downstream concern, not the parser's job.
    loads = network_data["loads"]
    assert len(loads) == 3
    assert {load["num_phases"] for load in loads.values()} == {1}
    assert {load["bus"] for load in loads.values()} == {"bus3"}
    assert sorted(tuple(load["phases"]) for load in loads.values()) == [(1,), (2,), (3,)]
    assert sum(load["kw"] for load in loads.values()) == 90.0
    assert sum(load["kvar"] for load in loads.values()) == 30.0
    circuit_data = data_loader.to_circuit_data(feeder_root="bus0")
    C_0, Z, Z_H, C_inv, node_list, edge_list_out = ldf.three_phase_lindistflow(circuit_data, verbose=True)
    N = len(node_list) - 1
    assert N == 3, N
    assert len(edge_list_out) == N, f"Expected 3 edges, got {len(edge_list_out)}"
    assert C_0.shape == (N * 9, 9), f"C_0 shape is {C_0.shape}, expected {(N * 9, 9)}"
    assert Z.shape == (N * 9, N * 9), f"Z shape is {Z.shape}, expected {(N * 9, N * 9)}"
    assert Z_H.shape == (N * 9, N * 9), f"Z_H shape is {Z_H.shape}, expected {(N * 9, N * 9)}"
    assert C_inv.shape == (N * 9, N * 9), f"C_inv shape is {C_inv.shape}, expected {(N * 9, N * 9)}"
    _, node_data = ldf.build_node_data(circuit_data=circuit_data, node_list=node_list)
    ldf.three_phase_lindistflow_real(C_0, Z, Z_H, C_inv, N, node_list, node_data)


if __name__ == "__main__":
    test_tiny_dy_dy_line_3phase()