# Experiments

Scripts that reproduce the paper's experiments and figures. They are **not** part of the
installed package (`pyproject.toml` ships only `src/`), and they are held to looser standards
than `src/` — they are research code kept for reproducibility. The test suite runs only
`dss_experiments.run_experiments`, on `13Bus-DY` (`tests/test_dss_experiments.py` and
`tests/test_private_feeders.py`, which also cover the private-feeder plumbing and clean-up).
No test checks the table values or runs the other scripts.

Run them from the repository root, with the package installed:

```bash
pip install -e ".[experiments]"
python -m experiments.dss_experiments
```

## What each script does

| Script | Produces | Notes |
|---|---|---|
| `dss_experiments.py` | Accuracy tables comparing the three-phase model, Gan et al., and single-phase LinDistFlow against a BIM ground truth | Runs `IEEE_123_Bus-DY` (balanced and skewed load), `IEEE_123_Bus-DY-balanced`, `34Bus-DY` (balanced and skewed load), `34Bus-DY-balanced`, `13Bus-DY` (balanced and skewed load), and the private utility feeder (balanced and skewed load; only where it is configured, see below). Prints to stdout, ending with the LaTeX table rows. Branch power errors exclude zero-flow branches by default, and the 13- and 34-bus and utility-feeder loads are scaled; see below. The single-phase model takes the per-phase average injection and is scored against every phase. |
| `utility_feeder.py` | Nothing on its own: `prepare_utility_feeder`, the clean-up `dss_experiments.py` applies to the utility feeder | See [Private feeders](#private-feeders). |
| `private_feeders.py` | Nothing on its own: `private_feeder_rows`, which reads the private feeders' rows for `dss_experiments.py` | See [Private feeders](#private-feeders). |
| `imbalance_sweep.py` | Figures: voltage and branch power error of the four models vs. the imbalance of the load injections | Sweeps `phase_weights = 1 + s*[1.0, -0.4, -0.6]` on `34Bus-DY-balanced` and `IEEE_123_Bus-DY-balanced`, evaluating each point with `run_experiments`. Writes PNG+PDF and `results.csv` per feeder to `temp/imbalance_sweep/`. Configuration is via module-level constants. |
| `2_bus_ablation.py` | Paper figures: voltage/current/power error vs. imbalance for four sequence-injection cases | Writes PNG+PDF to `temp/2_bus_ablation_w_1p/` (or `_no_1p` when `OMIT_SINGLE_PHASE=True`). Configuration is via module-level constants at the top of the file. |
| `make_balanced_34bus.py` | Regenerates `data/34Bus-DY-balanced/` from `data/34Bus-DY/` | Data-generation tool, not an experiment. |
| `make_13bus_variants.py` | Regenerates `data/13Bus-DY/` from `data/13Bus/` | Data-generation tool, not an experiment. Deterministic: rerunning it rewrites byte-identical files. |

## Ground truth

In `dss_experiments.py` and `imbalance_sweep.py` the ground truth is the backward/forward-sweep
power flow (`solve_power_flow`), refit to the bus-injection model `I = Y V` by the weighted
least-squares fit of `solve_bim_ground_truth`. numpy solves that fit directly, with one step
of iterative refinement, to about 1e-11 relative accuracy on the bundled feeders. Their
default tables (zero-flow branches excluded) and the sweep figure therefore do not depend on
solver versions, the BLAS/LAPACK build or the thread count. The all-branch averages do (see
below).

`2_bus_ablation.py` still fits its two-bus ground truth with cvxpy and SCS, which is why the
`experiments` extra keeps cvxpy. Its Delta-Y results, behind the paper's figures, change by
less than 1e-5 relative between SCS 3.2.11 and 3.3.2. Some of its wye-delta diagnostics change
more.

## Branch power errors and zero-flow branches

Branch power errors are percentages of each branch's ground-truth flow. Some branches carry
numerically no flow: unloaded laterals and tie stubs (e.g. `l60`, `l108`, `xfm1` on the
123-bus feeders). Their flow is around 1e-5 VA against about 1e6 VA at the feeder head, so
their percent error is rounding noise, and it dominated the mean and max of the original
tables (e.g. Gan et al. on `IEEE_123_Bus-DY` at `[1,1,1]`: 12.68% with them under the original
SCS-based fit, 1.14% without). The all-branch averages change with anything that moves that
noise (the solver, the BLAS/LAPACK build, even the thread count), so the original all-branch
numbers cannot be reproduced.

`dss_experiments.py` therefore leaves out branches whose flow is below
`ZERO_FLOW_BRANCH_FRACTION` (1e-6) of the largest branch flow, and names them in its report.
On these feeders the zero-flow branches carry at most 2e-8 of the head flow and the lightest
loaded branch about 7e-4, so the threshold is not critical. Voltage errors are unaffected.

## Load levels

`run_experiments(..., load_scale=k)` scales every load. The IEEE 34-bus feeders cannot carry
their full load here, because their voltage regulators and capacitor banks are not modeled
(at full load the power flow does not converge), so the paper configurations scale
their loads so that the lowest bus-phase voltage is 0.92 pu: `34Bus-DY` by 0.205 at `[1, 1, 1]`
and 0.121 at `[2.0, 0.6, 0.4]`, `34Bus-DY-balanced` by 0.169 at `[1.2, 0.8, 0.6]`, and in `imbalance_sweep.py`
`34Bus-DY-balanced` by 0.185 (0.92 pu at `s = 0`). The IEEE 13-bus feeder has the same
problem, less severely (at full load and `[1, 1, 1]`, `13Bus-DY` bottoms out at 0.911 pu),
and is scaled the same way: `13Bus-DY` by 0.905 at `[1, 1, 1]` and 0.374 at
`[2.0, 0.6, 0.4]`. The utility feeder (whose regulators and capacitor are not modeled
either) is scaled by 0.437 at `[1, 1, 1]` and 0.198 at `[2.0, 0.6, 0.4]`; at full load it
bottoms out at 0.790 pu, and does not converge at `[2.0, 0.6, 0.4]`. Its pu is relative to
the no-load voltage, i.e. the root voltage carried through the turns ratios, which is what
pu means on the IEEE feeders as well. On the utility feeder that is 4.8% above the 240 V
voltage base on the service secondaries, whose transformers are rated 4.8% below the
primary voltage. Each factor is truncated to three decimals, so the lowest voltage is just above
0.92 pu (in the backward/forward sweep, before the BIM fit). The 123-bus feeders run at full
load.

```bash
python -m experiments.dss_experiments                               # zero-flow branches excluded (current paper table)
python -m experiments.dss_experiments --include-zero-flow-branches   # all branches (noise-dominated, see above)
```

In code, the toggle is `run_experiments(..., exclude_zero_flow_branches=False)`.

## Private feeders

Feeders that may not be redistributed (see `data/README.md`) are not named anywhere in the
repository. `dss_experiments.py` runs them only if the gitignored file
`data/private/dss_experiments.json` lists them, and otherwise says that their rows are
skipped:

```json
{
  "feeders": [
    {
      "label": "utility feeder",
      "path": "<feeder directory, relative to data/private/>",
      "root": "<feeder_root bus passed to load_dss_feeder>",
      "prepare": "utility_feeder",
      "rows": [
        {"phase_weights": [1.0, 1.0, 1.0], "load_scale": 0.437},
        {"phase_weights": [2.0, 0.6, 0.4], "load_scale": 0.198}
      ]
    }
  ]
}
```

A private feeder's rows are reported under its `label`, and the names of its excluded
zero-flow branches are not printed. `prepare` names the clean-up applied before
`run_experiments` (a key of `FEEDER_PREPARATION` in `private_feeders.py`; omit it for none),
and `root` may be written as in the DSS files (it is lowercased). The file is checked before
any row runs.

### The utility feeder

The paper's utility feeder is a real utility model with about 1000 buses and 2.1 MW of load.
As exported, it cannot go through `run_experiments`, so `prepare_utility_feeder` (in
`utility_feeder.py`) cleans it up with generic rules, naming no element:

- **Ties to placeholder buses.** The spare ways of its switchgear tie into one load-free
  bus, touched only by switches, that stands in for the neighbouring feeders. That closes
  11 loops. The 12 switches into it are opened, which leaves the feeder radial.
- **Open-delta and split-phase service banks** (every open or split-phase type except
  `openY_openY`; this feeder has 4 `openY_openD_split`) are dropped, with the secondaries
  and the 66 kW (3.2%) of load they serve. Their open-delta, 120/240 V split-phase
  secondaries have no A/B/C phases to score the baselines against phase by phase, and the
  ground truth (BIM and power flow) does not model them. Open wye-wye banks (`openY_openY`)
  are modeled throughout and kept.
- **Near-zero impedances** are raised to 0.001 ohm, the resistance of the feeder's own
  switches. That covers 49 switchgear busbar jumpers (0.1 ft, about 2e-8 ohm), which make
  the least-squares BIM fit of the ground truth fail (93% current residual); 12 cable
  sections of 1.6 to 10 ft; and the 2 voltage regulator banks, rated 0 kVA and so given no
  impedance at all, which the BIM and the power flow reject. At the calibrated loads 0.001 ohm drops
  about 0.1 V. The regulators' taps are not modeled, as on the IEEE feeders.

What remains has 1018 buses: 944 lines and switches; 70 wye-wye transformers (68
single-phase service transformers and the 2 regulator banks); the 2 substation banks
(`DY_alt`, one of which carries no load); and a bank of three single-phase wye-delta units
(`YD`) serving all 64 three-phase loads (330 kW).

That bank's wye neutral floats in the data (it is on a spare node), and so it does in the
ground truth: the bank draws no zero-sequence current from its primary, as in the linear
models. (Grounded, it would act as a grounding bank, circulating zero-sequence current in
its delta, which the linear models cannot represent.) Below the delta nothing can supply zero-sequence
current, so `run_experiments` removes the zero-sequence part that the phase skew gives the
currents of the 64 loads there (`remove_zero_sequence_load_current`): each keeps its total
power, with per-phase powers that a delta-connected load of that total draws. At
`[2.0, 0.6, 0.4]` their real power then splits 50.9/19.2/29.9% over phases A/B/C instead of
66.7/20.0/13.3%. Without that, the BIM fit of the ground truth had to cut those loads by 40%,
with a 60% current residual. Now its residual is 1.0% at `[2.0, 0.6, 0.4]` (0.03% at
`[1, 1, 1]`), and it matches the load profile to 0.01% in real and 0.03% in reactive power.

A run takes about 3 minutes and 12 GB of memory per row, mostly for the dense `9N x 9N`
matrices of `three_phase_lindistflow`.

## Results not reproduced here

The SoCal 28-bus rows of the paper's Table V (model errors on the test systems) come from
measured data and a data loader that are not part of this repository.

## Note on figure output

Figures are written under `temp/`, which is gitignored. Point the scripts elsewhere if
you want to keep them.
