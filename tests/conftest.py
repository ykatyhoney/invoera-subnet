"""Test setup: find invoera-datasets, or fall back to the stand-in shipped with the tests.

invoera/workspace.py looks for the real checkout next to this repo, or where INVOERA_DATASETS points.
When neither exists, the tests run against tests/standin/invoera-datasets, a small reconstruction of the
schema and qc.py (see its README). This must happen before any test imports invoera.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STANDIN = Path(__file__).resolve().parent / "standin" / "invoera-datasets"
REAL = Path(os.environ.get("INVOERA_DATASETS", ROOT.parent / "invoera-datasets"))

if not (REAL / "tools" / "qc.py").is_file():
    os.environ["INVOERA_DATASETS"] = str(STANDIN)


def pytest_report_header(config):
    used = Path(os.environ.get("INVOERA_DATASETS", REAL))
    note = " (the stand-in: results do not vouch for the real schema and qc.py)" if used == STANDIN else ""
    return f"invoera-datasets: {used}{note}"
