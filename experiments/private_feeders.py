"""Feeders that may not be redistributed, and how dss_experiments.py finds them.

They are not named anywhere in the repository (see data/README.md). Their rows come from the
gitignored data/private/dss_experiments.json, if it exists; its format is described in
experiments/README.md. This module needs only the package's own dependencies, so the test
suite can check it without the experiments extra.
"""

import json
from pathlib import Path

import numpy as np

from experiments.utility_feeder import prepare_utility_feeder

PRIVATE_FEEDERS = Path(__file__).resolve().parents[1] / "data" / "private" / "dss_experiments.json"
# Clean-up a private feeder's model needs before run_experiments, by its "prepare" key.
FEEDER_PREPARATION = {"utility_feeder": prepare_utility_feeder}


def private_feeder_rows(config_path=PRIVATE_FEEDERS):
    """Experiment rows of the private feeders listed in config_path; none if it does not exist.

    Each row is a dict with the feeder directory, root bus, phase weights and load scale,
    plus the label it is reported under and the name of its clean-up (or None). Mistakes in
    the file raise here, before any row runs, and without echoing a private name.
    """
    if not config_path.exists():
        return []
    config = json.loads(config_path.read_text())
    for feeder in config["feeders"]:
        if not (config_path.parent / feeder["path"]).is_dir():
            raise ValueError(f"The directory of private feeder {feeder['label']!r} does not exist")
        if feeder.get("prepare") not in (None, *FEEDER_PREPARATION):
            raise ValueError(f"Private feeder {feeder['label']!r} has an unknown 'prepare': "
                             f"{feeder['prepare']!r}; expected one of {sorted(FEEDER_PREPARATION)}")
    return [
        # Bus names are lowercase once parsed; load_dss_feeder lowercases the root, the
        # clean-up does not.
        {"feeder": str(config_path.parent / feeder["path"]), "root": feeder["root"].lower(),
         "label": feeder["label"], "prepare": feeder.get("prepare"),
         "phase_weights": np.array(row["phase_weights"], dtype=float), "load_scale": row["load_scale"]}
        for feeder in config["feeders"] for row in feeder["rows"]
    ]
