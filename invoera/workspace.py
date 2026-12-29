"""Where this repo finds invoera-datasets.

invoera-datasets is private to the subnet owner: the invoice-v1 schema, qc.py and the pools. The repos sit
side by side in one workspace folder:

  <workspace>/invoera-subnet/     this repo
  <workspace>/invoera-datasets/   invoice-v1 schema and qc.py (or set INVOERA_DATASETS)

Importing this module puts invoera-datasets/tools on sys.path when the checkout is there, so `import qc`
works. Scoring needs it and calls require(), which stops without it. Miners do not have it: checking,
submitting and loading their own training pools (benchmark.py) work without it.
"""
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DATASETS_REPO = Path(os.environ.get("INVOERA_DATASETS", WORKSPACE / "invoera-datasets"))
FOUND = (DATASETS_REPO / "tools" / "qc.py").is_file()

if FOUND:
    sys.path.insert(0, str(DATASETS_REPO / "tools"))


def require() -> None:
    """Stop unless invoera-datasets is there: scoring is defined by its schema and qc.py."""
    if not FOUND:
        sys.exit(f"invoera-datasets not found at {DATASETS_REPO}: scoring needs its schema and qc.py, which only "
                 "the subnet owner's validator has (check it out next to this repo or set INVOERA_DATASETS)")
