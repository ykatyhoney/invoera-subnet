"""python -m invoera.baselines <C|B1|B2|B3|entry> <case.json> <answer.json> [--seed S]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from invoera.answers import answer_bytes
from invoera.baselines import entries
from invoera.baselines.panel import METHODS, answer
from invoera.schema import CaseError, load_case


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m invoera.baselines")
    ap.add_argument("method", choices=METHODS + tuple(entries.ENTRIES))
    ap.add_argument("case", type=Path)
    ap.add_argument("answer", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        record = load_case(a.case)
    except CaseError as e:
        print(e, file=sys.stderr)
        return 2
    out = entries.answer(a.method, record, a.seed) if a.method in entries.ENTRIES else answer(a.method, record, a.seed)
    a.answer.write_bytes(answer_bytes(out) + b"\n")       # as the validator reads it back: no NaN, ASCII
    return 0


if __name__ == "__main__":
    sys.exit(main())
