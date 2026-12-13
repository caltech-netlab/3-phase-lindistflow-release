"""Shared pytest configuration.

`pythonpath` in pyproject.toml puts `src/` and the repo root on sys.path for pytest
runs, so tests import the package exactly as an installed user would
(`import three_phase_lindistflow`). This module additionally exposes absolute paths
to the bundled test feeders so tests do not depend on the working directory.
"""

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "data"
TESTS_DIR = REPO_ROOT / "tests"

# Also valid when a test module is executed directly rather than through pytest.
for _path in (str(SRC_DIR), str(REPO_ROOT), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def feeder(name):
    """Absolute path to a bundled test feeder directory."""
    path = DATA_DIR / name
    if not path.exists():
        path = TESTS_DIR / name
    return str(path)


def write_dss_feeder(directory, files):
    """Write a small OpenDSS feeder for DataLoader and return its path.

    ``files`` maps file names to their DSS text. DataLoader only requires Master.dss to exist,
    so a placeholder is written. It compiles the other .dss files in alphabetical order (line
    and wire definitions first), except Run_*.dss, bus coordinate files, and files whose names
    contain "device", "regcontrol", "swt" or "energy", which it skips silently: put controls
    such as SwtControl in a file named otherwise, sorting after what they control.
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "Master.dss").write_text("! DataLoader compiles the other files, not this one.\n")
    for name, text in files.items():
        (directory / name).write_text(text)
    return str(directory)
