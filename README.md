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

`circuit_data` is a `list[dict]`, one dict per branch. The list defines the network: the
graph is built from the `source`/`target` fields and must be a tree oriented away from a
single root (see [Known limitations](#known-limitations)). Branch `e` of `circuit_data`
is branch `e` of the returned `edge_list`.

| Key | Type | Required | Meaning |
|---|---|---|---|
| `element_type` | `str` | yes | One of the strings in the [support matrix](#supported-element-types). Selects the component model. |
| `source` | hashable | yes | Name of the upstream (primary-side) bus. Any hashable works: `str`, `int`, ... |
| `target` | hashable | yes | Name of the downstream (secondary-side) bus. |
| `series_impedance` | `complex`, `(3,)`, or `(3,3)` array | yes | Series impedance in **ohms, referred to the source side**. A scalar means `z * I_3`; a `(3,)` array means `diag(z)`; a `(3,3)` array is used as-is (`convert_series_impedance_3x3`). Treat it as mandatory: for a `line` that declares `phases`, `validate_line_phase_structure` reads the key before any fallback runs, so **every** entry point raises `KeyError: 'series_impedance'` when it is missing. The warn-and-substitute-a-zero-matrix fallback in `component_model` / `three_phase_lindistflow*` and `gan_hxu_3pldf` is reachable only for a transformer, or for a `line` with no `phases` key; `single_phase_lindistflow` and `BIM_IV_model` have no fallback at all and always raise. |
| `phases` | `tuple[int, ...]` for lines; `[tuple, tuple]` for transformers | optional for the models, required by `determine_valid_phases` | 1-indexed phases (`(1, 2)` = phases A and B; `0` entries are ignored). For a transformer it is `[primary_phases, secondary_phases]`. For a `line` it must match the non-zero diagonal of `series_impedance` or `validate_line_phase_structure` raises; when absent, the active phases are inferred from that diagonal. |
| `turns_ratio` | `float` | yes for every transformer; optional for `line` | `a_jk`, the ratio of primary to secondary **internal winding** voltages (see [Conventions](#sign-and-unit-conventions)). Defaults to `1.0` for `line` only; a transformer without it raises `KeyError`. |
| `winding_connections` | `[str, str]` | no | Primary/secondary connection labels (`"delta"`, `"wye"`) as parsed from OpenDSS. Informational — `element_type` is what the models read. |
| `floating_neutral` | `[bool, bool]` | no | Transformers only: whether the primary and the secondary wye winding has a floating (ungrounded) neutral. Absent, every wye neutral is grounded. `BIM_IV_model`, `compute_branch_power_flow`, `four_parameter_branch_model`, `solve_power_flow` and `zero_sequence_groups` read it; the LinDistFlow models and the baselines do not. See [Known limitations](#known-limitations). |
| `split_phase` | `(pri, sec)` or `None` | yes for `*_split` types | The centre-tapped winding pair of an open/split-phase bank, as `(primary_phases, secondary_phases)`; e.g. `((1,), (1, 2))` for an open-wye/open-delta bank whose split leg is fed from phase A. Must also appear in `winding_pairing`. |
| `winding_pairing` | `tuple` of `(pri, sec)` pairs | yes for `openY_openD_split`, `openD_openD`, `openD_openD_split` | The two energized winding pairs of the bank, each mapping primary phases to secondary phases. Delta legs are written in the canonical order `(1,2)`, `(2,3)`, `(1,3)` (`ldf.STD_DELTA_ORDER`); wye legs as 1-tuples. |
| `open_phase` | `(pri, sec)` | yes for the same three types | The missing (open) winding pair, in the same notation. |
| `element_name` | `str` | no | Used only in warnings and error messages. |
| `S_rating` | `float` or `None` | no | Apparent-power rating carried through from OpenDSS, **not in SI**: the winding kVA for a transformer, and ampacity (A) times bus base kV for a line. Not read by any model; available for downstream constraints. |

Example of an open-wye/open-delta bank with a split (centre-tapped) leg, with the split leg
on phase A, the closed leg on phase B, and phase C open:

```python
{
    "element_type": "openY_openD_split",
    "source": "j", "target": "k",
    "series_impedance": np.diag([0.3 + 0.6j] * 3),
    "turns_ratio": 20.0,
    "winding_pairing": (((1,), (1, 2)), ((2,), (2, 3))),
    "split_phase":     ((1,), (1, 2)),
    "open_phase":      ((3,), (1, 3)),
}
```

`DataLoader.to_circuit_data()` emits exactly this schema. A parsed line carries
`element_name, element_type, source, target, phases, series_impedance, turns_ratio,
S_rating`; every transformer adds `floating_neutral`, one parsed from a single OpenDSS
`Transformer` object also `winding_connections`, and open/split banks `winding_pairing`,
`split_phase` and `open_phase`. Do not depend on `winding_connections` being present: parallel windings
between the same bus pair — a bank of single-phase transformers, or an open bank — are
consolidated into one branch, and the consolidated branch is rebuilt from scratch without
that key, its connection surviving only in `element_type`. The quickstart circuit above is
an example: its three-phase `DY_alt` unit carries `winding_connections`, its consolidated
`DY` bank does not. Disabled elements (`enabled=no`) are left out, as OpenDSS leaves them
out of the circuit. A two-phase transformer with a delta winding raises
`NotImplementedError`: OpenDSS gives the winding a grounded third conductor. So does a
conductor on any node other than 1-3 and 0 (ground), except a transformer's floating wye
neutral. The feeder is the subtree that the branches reach from `feeder_root` in their
`bus1` -> `bus2` (winding 1 -> winding 2) direction; a line or reactor below the root
written from its load side (seen from the voltage source) is turned around, and a
transformer written that way raises `NotImplementedError`.

## Supported element types

Support is **not** uniform across the models — a circuit the core model handles may be
rejected by the nonlinear solver, and vice versa. The table below was derived from the
source and verified by calling each function on a two-bus circuit of each type.

- **yes** — the element's connection is modeled explicitly.
- **approx** — a well-formed call succeeds, but the connection is not modeled: the
  element is reduced to a wye-wye (or, for the single-phase model, a one-phase) equivalent
  through a turns-ratio and impedance rescaling only. These two columns are reduced
  baselines, so this is by design — but they approximate silently instead of raising,
  which is easy to miss. *Well-formed* matters for `single_phase_lindistflow`: it needs a
  voltage base, so pass `per_unit=False` or `root_node_voltage=...` (see
  [Conventions](#sign-and-unit-conventions)). Called with neither it raises `ValueError`
  for every element type, `line` included — a units problem, not a coverage problem.
- **no** — raises `ValueError` (or `KeyError` for the dictionaries).

| `element_type` | core model<br>`component_model`,<br>`three_phase_lindistflow*` | `branch_pwr_relation`,<br>`branch_internal_pwr_relation` | `A_j_9x9_all`,<br>`A_k_9x9_all` | `gan_hxu_3pldf` | `single_phase_lindistflow` | `BIM_IV_model`,<br>`compute_branch_power_flow`,<br>`four_parameter_branch_model` | `solve_power_flow` |
|---|---|---|---|---|---|---|---|
| `line` | yes | yes | yes | yes | approx | yes | yes |
| `YY` | yes | yes | yes | yes | approx | yes | yes |
| `DY` | yes | yes | yes | approx | approx | yes | yes |
| `DY_alt` | yes | yes | yes | approx | approx | yes | yes |
| `YD` | yes | yes | yes | approx | approx | yes | yes (banks) |
| `YD_alt` | **no** | **no** | **no** | approx | approx | yes | yes (banks) |
| `DD` | yes | yes | yes | approx | approx | yes | yes |
| `DD_alt` | **no** | **no** | **no** | approx | approx | **no** | **no** |
| `openY_openY` | yes | yes | yes | approx | approx | yes | yes |
| `openY_openD_split` | yes (unverified) | yes | n/a | approx | approx | **no** | **no** |
| `openD_openD` | yes (unverified) | yes | n/a | approx | approx | **no** | **no** |
| `openD_openD_split` | yes (unverified) | yes | n/a | approx | approx | **no** | **no** |

Notes on the table:

- **n/a** in the `A_j_9x9_all` / `A_k_9x9_all` column: the open/split-phase types are not
  entries in those dictionaries. `component_model` builds their `A_j`, `A_k`, `B`, `B_H`
  from dedicated code paths instead, so looking them up directly raises `KeyError`.
- **`_alt` suffix**: `DY` and `DY_alt` (likewise `YD`/`YD_alt`) are the two winding
  pairings of the same transformer, i.e. the two possible ±30 degree phase shifts.
  `DY` pairs primary legs `(1,2), (2,3), (1,3)` with secondary phases `1, 2, 3`; `DY_alt`
  pairs `(1,3), (1,2), (2,3)` with `1, 2, 3`.
- **`YD_alt` is a gap in the core model.** The parser pairs the windings of a three-phase
  delta-wye or wye-delta bank the way OpenDSS connects them: the low-voltage side lags the
  high-voltage side by 30 degrees (`LeadLag=Lag`, the default) or leads it
  (`LeadLag=Lead`), taking winding 1 as the high-voltage side when the kV are equal. A
  step-down delta-wye bank is therefore `DY_alt` and a step-down wye-delta bank `YD`. A
  three-phase wye-delta bank parses to `YD_alt` when exactly one of the two holds: it steps
  up, or it has `LeadLag=Lead`. A bank of single-phase units gets the pairing its nodes
  give, which can be `YD_alt` as well. The core model rejects `YD_alt` with
  `ValueError: Unknown element type`. The parser itself rejects delta-wye connections that
  neither pairing describes: a three-phase bank whose two windings are not on nodes 1, 2, 3
  in the same order (a bare bus name means 1.2.3; the same cyclic order such as 2.3.1 on
  both windings keeps the pairing, the same anti-cyclic one such as 1.3.2 swaps it),
  and a single-phase unit whose two windings have opposite polarity, i.e. exactly one of
  them reversed: the wye written neutral first (`bus.0.p`, or `bus.4.p` for a floating
  neutral), or the delta running from p+1 to p (p-1 to p for the `_alt` pairing). The
  parser rejects a single-phase wye-wye unit with exactly one winding written neutral first
  the same way. A wye neutral on a spare node (`bus.1.2.3.4`) floats, as in OpenDSS (see
  [Known limitations](#known-limitations)).
- **`DD_alt` is not a supported type.** Only the two baselines recognize the string, and
  only to pick a turns-ratio scaling; every other model raises. Do not use it.
- **unverified** marks the open/split-phase component models, which carry TODO comments in
  `src/three_phase_lindistflow/branches.py` and `constants.py` saying they have not been
  validated (in particular the winding-pairing permutation and the sign of the open leg).
  They run, and the test suite exercises the surrounding machinery, but the numbers should
  not be trusted without an independent check. The core model issues a `UserWarning` when a
  circuit contains one.
- **The two baseline columns.** `gan_hxu_3pldf` is exact for `line` and `YY` only;
  every transformer is mapped to a wye-wye equivalent (`DY`/`DY_alt`: `a/sqrt(3)` and
  `z/3`; `YD`/`YD_alt`: `a*sqrt(3)`; `DD`/`DD_alt`: `z/3`; everything else: `a` unchanged).
  It does raise `ValueError` for any element that is neither a `line` nor carries a
  `turns_ratio`, regardless of `element_type`. `single_phase_lindistflow` applies the same
  `sqrt(3)` corrections for `DY`/`DY_alt` and `YD`/`YD_alt`, takes the positive-sequence
  impedance of each branch, and never raises on `element_type` — an element it does not
  recognize keeps its turns ratio as given (`T = a**2`, since `T` acts on squared
  voltages); only a branch carrying no `turns_ratio` key at all gets `T = 1`. So the real
  asymmetry between the two baselines is that `gan_hxu_3pldf` raises `ValueError` for
  a non-`line` element without a `turns_ratio` where `single_phase_lindistflow` silently
  treats it as a unit-ratio branch. They also disagree on `DD`/`DD_alt`:
  `gan_hxu_3pldf` divides the series impedance by 3, `single_phase_lindistflow` does
  not (it divides by 3 only for `DY`/`DY_alt`).
- `solve_power_flow` additionally requires the circuit to be radial, the slack bus to be
  the root, and an explicit voltage scale: pass either `V_init` or `v0` (a scalar
  line-to-neutral magnitude, or a `(3,)` phasor). There is no default flat start, because
  a 1.0 V start diverges on a circuit modeled in volts. Loads are constant power.

## Sign and unit conventions

- **`turns_ratio` is `a_jk` = primary internal winding voltage : secondary internal
  winding voltage.** It relates the voltages *across the windings themselves*, not the
  bus line-to-ground or line-to-line voltages. For a three-phase delta-wye unit rated
  12.47 kV (L-L) / 480 V (L-L) this is `12470 / (480/sqrt(3)) = 45.0`, not `12470/480`.
  `DataLoader` applies exactly this conversion: it multiplies the OpenDSS kV ratio by
  `sqrt(3)` for `DY`/`DY_alt` and divides by `sqrt(3)` for `YD`/`YD_alt`, because OpenDSS
  kV ratings for three-phase windings are line-to-line.
- **Nodal power injections are positive into the node.** Loads are negative `p`, `q`;
  generation is positive.
- **Units are SI throughout the models, with one exception.** Voltages in volts
  (line-to-ground phasors), real power in watts, reactive power in vars, impedances in
  ohms. The exception is `single_phase_lindistflow`, whose `per_unit` argument defaults to
  **`True`**: by default it returns `C_tilde_0`, `R` and `X` in per-unit of the voltage
  base it computes from the turns ratios and also returns (`V_base`, its 6th return
  value). Per-unit mode needs that base, so pass
  `root_node_voltage=<line-to-neutral volts at the root>`; with neither
  `root_node_voltage` nor a `nominal_voltage` key on the first downstream branch (which
  `DataLoader.to_circuit_data` does not emit) the call raises `ValueError`. Pass
  `per_unit=False` for SI ohms and V^2, as the test suite and
  `experiments/dss_experiments.py` do. The two modes differ by a factor on the order of
  `V_base**2 / s_base`, so never compare or mix their outputs.
- **Series impedance is referred to the source (primary) side** of a transformer.
- **The state variable is squared voltage magnitude, in V^2.** `C_0 v_0 + R p + X q`
  returns `|V|^2` per bus and phase; take `sqrt` for volts. The complex form
  (`three_phase_lindistflow`) works with `vec(V V^H)` 9-vectors, so its voltage reference
  is `ldf.vectorize(np.outer(V0, V0.conj()))`, while `gan_hxu_3pldf` takes the
  3-vector `np.abs(V0)**2`.
- **`single_phase_lindistflow` returns R and X averaged over the three phases, not
  summed.** Drive it with per-phase `p`, `q` scaled by 2 — see
  `tests/test_model_agreement.py::test_single_phase_matches_ground_truth`, which exists
  precisely to pin this down.
- The one non-SI quantity is `S_rating`, which no model reads (see the schema table).

## Known limitations

- **Radial networks only.** `check_network_validity` asserts a single root, `|E| = |V| - 1`,
  in-degree 1 for every non-root bus, and edge directions consistent with BFS from the
  root. The BFS-orientation check runs before the `|E| = |V| - 1` one, so a mesh that
  still has a feeder head — a closed tie switch, say — fails with `AssertionError: Edge
  directions are not consistently outward from the root (some edges contradict BFS
  orientation).` rather than with a message naming the extra edge. It is only when no bus
  has in-degree 0, as in a pure cycle, that you get `AssertionError: Expected exactly one
  root (in_degree==0), got: []`; a two-source circuit reaches the same assertion with a
  non-empty list, e.g. `got: ['s1', 's2']`. Branch orientation must be downstream.
- **The open/split-phase transformer models are unverified.** `branches.py` carries
  `TODO: The following two components have not been verified. Write test cases. In
  particular, winding pairing matching needs to be re-designed.` and
  `TODO: The sign matters (+1 vs. -1). Right now we just ignored them.`; `constants.py`
  notes that the open/split-phase types still use the external power injection for their
  internal power relation. Treat `openY_openD_split`, `openD_openD` and
  `openD_openD_split` results as provisional; the core model warns when it meets one.
- **`BIM_IV_model` cannot be solved directly on a delta-delta network.** The delta-delta
  admittance block has no ground reference, so the assembled `Y` is singular: for a
  two-bus `DD` circuit it has rank 2 out of 3 per block (condition number ~2e16), against
  rank 3 for the same circuit with `YY`. Adding a grounded element, or reducing against a
  reference, is up to the caller. This affects the bus-injection cross-check, not the
  LinDistFlow model itself.
- **The delta-delta external power relation is a linearization limitation, not a bug.**
  `branch_pwr_relation['DD'] = I_9`, i.e. per-phase power is treated as passing through a
  delta-delta transformer unchanged. Compared against the nonlinear backward/forward
  sweep on an imbalanced circuit the per-phase branch powers differ by up to ~26%. This
  is expected behaviour of the linearization and is intentional; it is not an
  implementation error, and it should not be "fixed".
- **`YD_alt` wye-delta transformers are not implemented in the core model**, although the
  parser emits them: for a three-phase bank that steps up or has `LeadLag=Lead` but not both
  (the other way round with an anti-cyclic node order), and for single-phase units paired
  that way. See the support matrix above.
- **`solve_power_flow` takes wye-delta elements only as three-phase banks** (a three-phase
  transformer, or three single-phase units consolidated into one branch), with a non-zero
  leakage impedance; it raises `ValueError` for a lone single-phase unit, which the parser
  also types `YD`/`YD_alt`.
- **Wye neutrals are grounded, or float where the data says so.** A transformer branch
  carries `floating_neutral = [primary, secondary]`; without it, both wye neutrals are
  grounded. `DataLoader` floats a wye neutral that is on a spare node (`bus.1.2.3.4`, or any
  node above 3; a single-phase unit of two windings may name it first, `bus.4.1`, which
  reverses the winding as `bus.0.1` does, and must match the other winding's polarity)
  that nothing but the neutrals of the bank's units connects to, as OpenDSS
  does; one on node 0 (or a bare bus) is grounded, and so is one with `Rneut=0` and
  `Xneut=0`, which OpenDSS grounds solidly, with every other neutral on its node. It raises
  `NotImplementedError` for a neutral grounded through an impedance (`Rneut`/`Xneut`), for
  an `Rneut` of 0 or more on a spare-node neutral written first (`bus.4.1`: OpenDSS applies
  it to the winding's last conductor, there its phase), for
  anything else on its node, for units that share a floating neutral without forming one
  bank, for a single-phase unit whose neutral floats alone (it has no return path) and for
  a single two-phase transformer whose neutral floats (it gives one a fictitious third
  winding), and `ValueError` for a bank whose units do not all float, or all ground, their
  neutrals. Where they differ:
  - `BIM_IV_model` eliminates a floating neutral (Kron reduction), so the bank passes no
    zero-sequence current: its series admittance `y` becomes `y - y 1 1^T y / (1^T y 1)`.
    For a wye-delta bank of identical units, grounding adds a zero-sequence shunt of the
    leakage admittance at the primary bus, `(y_s / 3) 1 1^T`, and changes nothing else.
  - In `solve_power_flow`, a grounded wye-delta bank draws a zero-sequence current that
    circulates in its delta, as a grounding bank does; a floating one draws none. Below a
    delta winding or a floating neutral, there is no zero-sequence reference: the sweep
    gives the secondary no zero-sequence voltage, and drops the zero-sequence part of the
    current drawn below it, which the bank cannot carry. `I_bus = Y @ V` then fails by that
    part at the secondary bus. A grounded wye-delta bank below a delta winding or a
    floating neutral, i.e. a grounding bank on an ungrounded system, raises
    `NotImplementedError`.
  - The linear models and the baselines do not read `floating_neutral`. In the three-phase
    LinDistFlow model (`three_phase_lindistflow*`), wye-delta branches have no zero-sequence
    path, as with a floating neutral; wye-wye branches pass zero sequence, and delta-wye
    branches carry it on their wye side, as with grounded neutrals. `gan_hxu_3pldf`
    maps every transformer to a wye-wye equivalent, so it passes zero sequence through all
    of them, and `single_phase_lindistflow` has none.
  - `ldf.zero_sequence_islands(circuit_data)` lists the parts of the network that no
    zero-sequence current reaches. A three-phase load split over the phases unequally, as
    `phase_weights` does, draws zero-sequence current there;
    `ldf.remove_zero_sequence_load_current` gives such loads the nearest per-phase powers
    that draw none at balanced voltages (keeping their total), and raises for loads on fewer
    phases there. `experiments/dss_experiments.py` applies it after
    `build_imbalanced_load_profile`.
- **No ideal (zero-impedance) branches.** An admittance cannot represent one, so
  `BIM_IV_model`, `compute_branch_power_flow` and `solve_power_flow` raise `ValueError` for a
  branch whose series impedance is zero on every phase (for example a transformer rated
  0 kVA, which the parser gives no impedance). Give such a branch a small impedance.
- **No shunt elements.** Line charging (the OpenDSS `CMatrix`) is parsed but never used,
  the shunt terms in `bim.py` are hard-wired to zero, `solve_power_flow` documents that it
  assumes no physical shunt, and capacitors appear in `dss_data["capacitors"]` but never
  in `circuit_data`. Model a capacitor as a reactive injection at its bus instead.
- **Voltage magnitudes only.** The linear model solves for `|V|^2`; phase angles are not
  recovered. Use `solve_power_flow` or `BIM_IV_model` when you need phasors.
- Loads are not part of `circuit_data`; you always supply `p` and `q` yourself.
  `ldf.build_imbalanced_load_profile(dss_data, node_list, phase_weights)` can give you a
  starting point, but it is a synthetic test-profile generator, not a faithful conversion
  of the parsed DSS load table: it deliberately skews each load across the phases by
  `phase_weights` (a length-3 array; the argument is required and positional). Its
  injections are in W and var, and on `data/IEEE_123_Bus-DY` the caveats are: a
  phase-to-phase load is emitted as two injections of *opposite* sign, so it nets zero and
  one of its phases comes out **generating**; a load whose parsed `phases` list is empty is
  dropped even when it is three-phase; and the totals therefore do not match the feeder
  (3.490 MW of DSS load becomes 2.750 MW of net injection at `phase_weights=[1, 1, 1]`).
  It also **mutates `dss_data`** — each load's `kw`/`kvar` are overwritten with the
  per-phase sum *in watts* — so pass a `copy.deepcopy` of the parsed data and never call it
  twice on the same dict.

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

If you use this code, please cite the paper:

```bibtex
@misc{xie2026threephase,
  title  = {Three-Phase {DistFlow} Models With Transformers: Structure and Closed-Form Solutions},
  author = {Xie, Yiheng and Xu, Han and Low, Steven},
  year   = {2026}
}
```

`CITATION.cff` carries the same reference, which GitHub shows under "Cite this repository".

## Use of AI

The core math in `src/three_phase_lindistflow/` was written almost entirely by humans. The
examples (`examples/`), the experiment scripts (`experiments/`) and the Markdown
documentation, this README included, were written by AI.

## Further reading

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
