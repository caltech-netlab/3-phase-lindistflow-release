# Examples

[`quickstart.ipynb`](quickstart.ipynb) is an end-to-end tour of the library: it parses an
OpenDSS feeder with `DataLoader(...).parse()` / `.to_circuit_data(...)`, explains the
`circuit_data` branch schema and builds an equivalent circuit by hand without OpenDSS,
extracts the linear model matrices `C_0, R, X, C_inv`, solves for per-unit voltage
magnitudes from nodal `p`/`q` injections, checks the result against the nonlinear
backward/forward-sweep solver (`solve_power_flow`) on the IEEE 123-bus feeder, and plots the
per-phase voltage profile along the main trunk. It runs in a couple of seconds on the small
feeders bundled in `data/`, and it is saved with its outputs, so you can read it on GitHub
without running it.

To run it from a checkout:

```bash
pip install -e ".[plot]"    # core deps plus matplotlib
pip install jupyter
jupyter notebook examples/quickstart.ipynb
```

The notebook prepends `<repo>/src` to `sys.path` if the package is not installed, so it also
works straight from a clone without `pip install`. Of the `plot` extra it only needs
`matplotlib`; `pygraphviz` (used by `ldf.plot_nx_graph`, not by this notebook) needs the
system Graphviz headers, so `pip install -e . matplotlib jupyter` is enough if that install
gives you trouble.
