"""python -m invoera.schema <case.json> [<answer.json>]: check a case, and an answer to it (a regular file)."""
import sys

from invoera.answers import entries_for
from invoera.schema import AnswerError, CaseError, load_answer, load_case


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print("usage: python -m invoera.schema <case.json> [<answer.json>]", file=sys.stderr)
        return 2
    try:
        record = load_case(argv[0])
        if len(argv) == 2:
            parsed = load_answer(argv[1], record)
            if parsed.void:
                print(parsed.void)
                return 1
            bad = [qid for qid, paths in entries_for(parsed, record).items() if paths is None]
            if bad:
                print(f"answer: malformed for {', '.join(bad)}")
                return 1
    except (CaseError, AnswerError) as e:
        print(e)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
