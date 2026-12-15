# Three-Phase LinDistFlow

A linearized three-phase power flow for radial distribution networks.

Classical LinDistFlow collapses a three-phase circuit to a single phase and is exact only for balanced,
wye-wye operation. This model instead keeps the full complex nodal voltage matrix
`v_j = V_j V_j^H` at every bus and derives, for each branch, a linear relation of the form

```
A_j vec(v_j) - a_jk^2 A_k vec(v_k) = B vec(S_jk) + B_H vec(S_jk^H)
```

where `A_j`, `A_k`, `B`, `B_H` depend on the element's winding connection. Because the
winding connection enters the model as a coefficient matrix rather than as an assumption,
the same formulation covers unbalanced circuits and general transformer connections:
wye-wye, delta-wye in both winding pairings, wye-delta, delta-delta, and open/split-phase
banks. Projecting the complex form onto the diagonal (`three_phase_lindistflow_real`)
gives the familiar real `v = C_0 v_0 + R p + X q` relation on squared per-phase voltage
magnitudes.

The package also ships an OpenDSS parser, a bus-injection (admittance) model and a
backward/forward-sweep nonlinear solver to check against, and reference implementations of
the single-phase and of a prior wye-wye-only three-phase LinDistFlow for comparison.

This code accompanies the paper *Three-Phase DistFlow Models With Transformers: Structure
and Closed-Form Solutions* by Yiheng Xie, Han Xu, and Steven Low. See [Citation](#citation).

## Installation

Python >= 3.10.

```bash
git clone https://github.com/caltech-netlab/3-phase-lindistflow-release.git
cd 3-phase-lindistflow-release
pip install -e .
```

Core dependencies (`numpy`, `scipy`, `networkx>=3.4`, `altdss`) are enough to import the
package, parse OpenDSS and run every model. Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `plot` | `matplotlib`, `pygraphviz` | `plot_nx_graph`, and `DataLoader.to_circuit_data(..., plot_circuit=True)` |
| `experiments` | `matplotlib`, `cvxpy` | the scripts under `experiments/` (`cvxpy` only for `2_bus_ablation.py`) |
| `dev` | `pytest`, `pytest-cov` | the test suite |

```bash
pip install -e ".[plot]"          # or ".[experiments]", ".[dev]", ".[plot,dev]"
```

`pygraphviz` compiles against the system Graphviz headers, which are not installed by pip
(`apt install graphviz graphviz-dev`, or `brew install graphviz`). Without it the package
still imports and solves; `plot_nx_graph` logs a warning and falls back to a spring layout.

## Quickstart

### From OpenDSS

`data/tiny_dy_dy_line_3phase` is a four-bus toy feeder: a 12.47 kV source, a three-phase
delta-wye transformer down to 4.16 kV, a bank of three single-phase delta-wye transformers
down to 480 V, a short line, and 30 kW + 10 kvar on each phase of `bus3`.

```python
import numpy as np
import three_phase_lindistflow as ldf

loader = ldf.DataLoader("data/tiny_dy_dy_line_3phase")
loader.parse()                                    # compile the OpenDSS model
circuit_data = loader.to_circuit_data(feeder_root="bus0")

for b in circuit_data:
    print(f"{b['source']} -> {b['target']:5s} {b['element_type']:5s} a_jk={b['turns_ratio']:.3f}")

C_0, R, X, C_inv, node_list, edge_list = ldf.three_phase_lindistflow_real_wrapper(circuit_data)
print("node_list:", node_list)
print("R.shape:", R.shape)

# 30 kW + 10 kvar of load on each phase of bus3 (injections are negative, SI units)
n = len(node_list) - 1
p, q = np.zeros((n, 3)), np.zeros((n, 3))
p[node_list.index("bus3") - 1] = -30e3
q[node_list.index("bus3") - 1] = -10e3

V0 = (12.47e3 / np.sqrt(3)) * ldf.pos_seq          # source line-to-ground phasors [V]
v0 = ldf.vectorize(np.outer(V0, V0.conj()))        # vec(V0 V0^H), length 9
v = np.real(C_0 @ v0 + R @ p.reshape(-1) + X @ q.reshape(-1)).reshape(n, 3)   # |V|^2 [V^2]

for name, row in zip(node_list[1:], np.sqrt(v)):
    print(f"|V| at {name}: {np.round(row, 1)}")
```

```
bus2 -> bus3  line  a_jk=1.000
bus0 -> bus1  DY_alt a_jk=5.192
bus1 -> bus2  DY    a_jk=8.667
node_list: ['bus0', 'bus1', 'bus2', 'bus3']
R.shape: (9, 9)
|V| at bus1: [2396. 2396. 2396.]
|V| at bus2: [477.7 477.7 477.7]
|V| at bus3: [477.1 477.1 477.1]
```

Note that `circuit_data` is in parser order, not topological order, and that `node_list`
(BFS order from the root) is what indexes the returned matrices: row block `i` of
`R`, `X` and `v` corresponds to `node_list[i + 1]`.

### From a hand-built circuit

`circuit_data` is a plain list of dicts, so no OpenDSS model is required:

```python
import numpy as np
import three_phase_lindistflow as ldf

circuit_data = [
    {
        "element_type": "line",
        "source": "src",
        "target": "mid",
        "series_impedance": np.diag([0.30 + 0.60j] * 3),   # ohms
        "phases": (1, 2, 3),
    },
    {
        "element_type": "DY",                              # delta primary, wye secondary
        "source": "mid",
        "target": "load",
        "series_impedance": np.diag([3.0 + 15.0j] * 3),    # ohms, referred to the primary
        "phases": [(1, 2, 3), (1, 2, 3)],
        "turns_ratio": 45.0,                               # 12.47 kV (L-L) : 277 V (L-N)
        "winding_connections": ["delta", "wye"],
    },
]

C_0, R, X, C_inv, node_list, edge_list = ldf.three_phase_lindistflow_real_wrapper(circuit_data)
print("node_list:", node_list)
print("edge_list:", edge_list)

n = len(node_list) - 1
p, q = np.zeros((n, 3)), np.zeros((n, 3))
p[node_list.index("load") - 1] = [-50e3, -30e3, -10e3]     # unbalanced load, W
q[node_list.index("load") - 1] = [-20e3, -10e3, -5e3]      # var

V0 = (12.47e3 / np.sqrt(3)) * ldf.pos_seq
v0 = ldf.vectorize(np.outer(V0, V0.conj()))
v = np.real(C_0 @ v0 + R @ p.reshape(-1) + X @ q.reshape(-1)).reshape(n, 3)

for name, row in zip(node_list[1:], np.sqrt(v)):
    print(f"|V| at {name:5s}: {np.round(row, 1)}")
```

```
node_list: ['src', 'mid', 'load']
edge_list: [('src', 'mid'), ('mid', 'load')]
|V| at mid  : [7198.  7196.3 7197.7]
|V| at load : [276.2 276.6 276.9]
```

The per-phase spread at `load` is the point of the model: a single-phase LinDistFlow
cannot produce it, and a wye-wye-only three-phase model gets it wrong across the
delta-wye transformer.

## The `circuit_data` schema

`circuit_data` is a `list[dict]`, one dict per branch, and the list defines the network: the
graph is built from the `source`/`target` fields and must be a tree oriented away from a
single root. `DataLoader.to_circuit_data()` emits it, or you can write it by hand as above.
Branch `e` of `circuit_data` is branch `e` of the returned `edge_list`.

| Key | Required | Meaning |
|---|---|---|
| `element_type` | yes | `"line"` or a transformer connection such as `"DY"`; see [Supported element types](#supported-element-types) |
| `source`, `target` | yes | Upstream (primary-side) and downstream bus names; any hashable |
| `series_impedance` | yes | Ohms, referred to the source side: a scalar, a `(3,)` diagonal or a `(3, 3)` matrix |
| `turns_ratio` | transformers | `a_jk`, primary to secondary **internal winding** voltage (see [conventions](#sign-and-unit-conventions)); `1.0` for a line |
| `phases` | for `determine_valid_phases` | 1-indexed phases: `(1, 2, 3)` for a line, `[primary, secondary]` for a transformer |
| `floating_neutral` | no | Transformers: `[bool, bool]`, whether each wye neutral floats; grounded if absent |
| `winding_pairing`, `open_phase`, `split_phase` | `openD_openD` and the `*_split` types | Which windings of an open or split-phase bank are energized, open and centre-tapped |
| `element_name`, `winding_connections`, `S_rating` | no | Informational; no model reads them |

[docs/reference.md](docs/reference.md#the-circuit_data-schema) has the full schema: the
validation rules, a worked open-wye/open-delta example, and exactly what `DataLoader` emits.

## Supported element types

Support is **not** uniform across the models. In short:

- **The three-phase LinDistFlow model** (`component_model`, `three_phase_lindistflow*`)
  handles `line`, `YY`, `DY`, `DY_alt`, `YD`, `DD` and `openY_openY`. The open/split-phase
  banks `openY_openD_split`, `openD_openD` and `openD_openD_split` run but are not yet
  validated, and the model warns when it meets one. `YD_alt`, which the parser emits for
  some wye-delta banks, raises `ValueError`, as does `DD_alt`.
- **The bus-injection model and the nonlinear solver** (`BIM_IV_model`,
  `compute_branch_power_flow`, `four_parameter_branch_model`, `solve_power_flow`) cover
  `line`, `YY`, `DY`, `DY_alt`, `YD`, `YD_alt`, `DD` and `openY_openY`, but no open-delta or
  split-phase bank. `solve_power_flow` takes wye-delta transformers only as three-phase banks.
- **The baselines** accept every type but model the connection only where they can:
  `gan_hxu_3pldf` is exact for `line` and `YY` and maps every other transformer to a
  wye-wye equivalent, and `single_phase_lindistflow` reduces everything to one phase. Both
  approximate silently rather than raise.

[docs/reference.md](docs/reference.md#supported-element-types) has the per-function support
matrix, and explains how the parser chooses between `DY`/`DY_alt` and `YD`/`YD_alt`.

## Sign and unit conventions

- **Units are SI**: volts (line-to-ground phasors), watts, vars and ohms. The one exception
  is `single_phase_lindistflow`, whose `per_unit` argument defaults to `True`; pass
  `per_unit=False` for SI.
- **Nodal power injections are positive into the node**: loads are negative `p`, `q`.
- **The state variable is the squared voltage magnitude**, in V^2 per bus and phase; take
  `sqrt` for volts. The linear models do not recover phase angles.
- **`turns_ratio` relates the internal winding voltages**, primary to secondary, not the bus
  voltages: a 12.47 kV / 480 V (L-L) delta-wye unit has `12470 / (480/sqrt(3)) = 45.0`.
  `DataLoader` does this conversion for you.
- **Series impedance is referred to the source (primary) side** of a transformer.

[docs/reference.md](docs/reference.md#sign-and-unit-conventions) has the details, including
how to drive `single_phase_lindistflow`, whose `R` and `X` are averaged over the phases.

## Known limitations

The main ones are below; [docs/reference.md](docs/reference.md#known-limitations) has the
details, including the error each one raises.

- **Radial networks only**, with every branch oriented away from a single root.
- **The open/split-phase transformer models are unverified.** Treat `openY_openD_split`,
  `openD_openD` and `openD_openD_split` results as provisional.
- **`YD_alt` is not implemented in the core model**, although the parser emits it for some
  wye-delta banks, such as a three-phase step-up bank with the default `LeadLag`.
- **The delta-delta power relation is a limitation of the linearization.** The linear model
  passes per-phase power through a `DD` transformer unchanged; on an imbalanced circuit the
  per-phase branch powers then differ from the nonlinear solution by up to ~26%. This is
  intended, not a bug.
- **No shunt elements.** Line charging is ignored, and capacitors are not part of
  `circuit_data`; model a capacitor as a reactive injection at its bus.
- **No ideal (zero-impedance) branches** in `BIM_IV_model`, `compute_branch_power_flow` and
  `solve_power_flow`; give such a branch a small impedance.
- **Wye neutrals are grounded unless the data floats them.** The bus-injection model and the
  solver read `floating_neutral`; the linear models and the baselines do not. `DataLoader`
  rejects a neutral grounded through an impedance.
- **`BIM_IV_model` is singular on a delta-delta network**, which has no ground reference.
  This affects the bus-injection cross-check, not the LinDistFlow model.
- **Loads are not part of `circuit_data`**: you supply `p` and `q`.
  `build_imbalanced_load_profile` is a synthetic test-profile generator, not a conversion of
  the DSS load table, and it mutates the `dss_data` you pass it.

## Package layout and API

`import three_phase_lindistflow as ldf` re-exports the whole public API flat; submodules
are also importable directly (`from three_phase_lindistflow.bim import BIM_IV_model`).

| Module | Contents |
|---|---|
| `constants` | Fixed matrices (`Gamma`, `gamma`, `pos_seq`, ...) and the per-element connection maps `branch_pwr_relation`, `A_j_9x9_all`, `A_k_9x9_all` |
| `linalg` | `matrix2block`, `block2matrix`, `vectorize`, `vec_diag` |
| `topology` | Graph construction, `check_network_validity`, `subtree`, `build_node_data`, `zero_sequence_groups`, `zero_sequence_islands` |
| `branches` | `convert_series_impedance_3x3`, `branch_data_to_admittance_matrix`, `floating_neutrals`, `component_model` |
| `bim` | `BIM_IV_model`, `compute_branch_power_flow`, `four_parameter_branch_model` |
| `voltages` | Nominal-voltage propagation from turns ratios, `compute_v0_ref` |
| `baselines` | `gan_hxu_3pldf` (prior three-phase, wye-wye only), `single_phase_lindistflow` |
| `model` | `branch_nodal_power`, `three_phase_lindistflow`, `three_phase_lindistflow_real`, `three_phase_lindistflow_real_wrapper`, `three_phase_lindistflow_linear_constraint` |
| `dss_parser` | `DataLoader`, `determine_valid_phases` |
| `power_flow` | `solve_power_flow` (backward/forward sweep), `generate_dataset` |
| `analysis` | `average_imbalance`, `average_zero_sequence_component`, `build_imbalanced_load_profile`, `remove_zero_sequence_load_current`, `load_dss_feeder` |
| `plotting` | `plot_nx_graph` (optional, needs `matplotlib`) |

`three_phase_lindistflow_linear_constraint` returns the same physics in un-inverted form
(`C_T v = D_z S + D_z_H S^H`), which is what you want when embedding the model in an
optimization problem: it avoids the pseudo-inverse of `A_k`.

`DataLoader._dssParser()` and `DataLoader._format_circuit_data()` are deprecated aliases
for `parse()` and `to_circuit_data()`; they emit a `DeprecationWarning` and delegate.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

`pyproject.toml` puts `src/` and the repository root on `sys.path` for test runs, so the
suite imports the package the same way an installed user would. An `integration`
pytest marker is declared in `pyproject.toml` for tests that need an external dataset or
a network download; no test currently uses it.

## Citation

If you use this code, please cite the paper. It has been submitted to arXiv; the `eprint`
below is a placeholder until the preprint appears.

```bibtex
@misc{xie2026threephase,
  title         = {Three-Phase {DistFlow} Models With Transformers: Structure and Closed-Form Solutions},
  author        = {Xie, Yiheng and Xu, Han and Low, Steven},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv}
}
```

`CITATION.cff` carries the same reference, which GitHub shows under "Cite this repository".

## Use of AI

The core math in `src/three_phase_lindistflow/` was written almost entirely by humans. The
examples (`examples/`), the experiment scripts (`experiments/`) and the Markdown
documentation, this README included, were written by AI.

## Further reading

- [`docs/reference.md`](docs/reference.md) — the full `circuit_data` schema, the
  per-function support matrix, and the conventions and known limitations in detail.
- `examples/README.md` — a Jupyter notebook giving an end-to-end tour of the library,
  from parsing a feeder to comparing against the nonlinear solver.
- `data/README.md` — the bundled OpenDSS feeders, their provenance and licensing, and
  which ones are modified variants of the IEEE test feeders.
- `experiments/README.md` — the paper scripts. They are not part of the installed package.
  The test suite runs only `dss_experiments.run_experiments` (on `13Bus-DY`) and checks no
  table values.
- `LICENSE` — BSD-3-Clause, Copyright (c) 2026, California Institute of Technology. The
  OpenDSS-derived feeders in `data/` are under EPRI's OpenDSS license,
  `data/LICENSE-OpenDSS.txt`.
- `CITATION.cff` — how to cite the paper and the software.
