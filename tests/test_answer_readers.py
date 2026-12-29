"""One reader of a miner's answer file everywhere: the validator's store, the local check (python -m
invoera.scorecheck) and python -m invoera.schema give the same verdict on the same bytes."""
from __future__ import annotations

import ast
import copy
import json
import random
import sys
from pathlib import Path

import pytest

from invoera import scorecheck
from invoera.answers import answer_bytes, answer_cap, entries_for, parse_answer_file
from invoera.schema import AnswerError, _read_answer, check_case, load_answer, load_case
from invoera.weekrecord import AnswerStore

ROOT = Path(__file__).resolve().parents[1]
TOY_CASE = ROOT / "invoera" / "schema" / "toy_case_1.json"
TOY_ANSWER = (ROOT / "invoera" / "schema" / "toy_answer_1.json").read_bytes()


# The source: every json.load / json.loads in the package and the neurons, and why none of them reads an answer.

SITES = {
    # (file, enclosing function): what it reads
    ("invoera/adapter.py", "parse_config"): "an adapter's config file",
    ("invoera/adapter.py", "safetensors_header"): "a safetensors header",
    ("invoera/benchmark.py", "load_annotation"): "an invoice annotation (the earlier contract)",
    ("invoera/benchmark.py", "_read"): "an invoice pool manifest (the earlier contract)",
    ("invoera/cases.py", "_json"): "a case file",
    ("invoera/chain.py", "__init__"): "the local chain stand-in's state",
    ("invoera/contract.py", "load"): "the contract",
    ("invoera/contract.py", "with_exam"): "the exam file",
    ("invoera/contract.py", "load_world"): "the world-model contract, when that change is in",
    ("invoera/dupcheck.py", "_probe_case"): "a probe case file",
    ("invoera/dupcheck.py", "_stored"): "a stored verdict record",
    ("invoera/hub.py", "_api"): "a Hugging Face API reply",
    ("invoera/model_files.py", "verify"): "the model-file cache",
    ("invoera/panelfmt.py", "_decode"): "a panel index or done.json (never an answer file)",
    ("invoera/panelset.py", "read_cases"): "a case file, for the panel command",
    ("invoera/prompt.py", "page_text"): "an invoice page's OCR text (the earlier contract)",
    ("invoera/runner.py", "parse_config"): "the runner's config, from its launcher",
    ("invoera/schema/__init__.py", "load_case"): "a case file",
    ("invoera/scorecheck.py", "_read_truth"): "a truth file",
    ("invoera/scoring.py", "parse_output"): "an invoice model's output (the earlier contract)",
    ("invoera/scoring.py", "load_documents"): "an invoice pool manifest (the earlier contract)",
    ("invoera/scoring.py", "main"): "a latency file (the earlier contract)",
    ("invoera/signer.py", "handle"): "a signer request",
    ("invoera/signer.py", "call"): "a signer reply",
    ("invoera/weekrecord.py", "_strict_json"): "the week record, the index, the scores file and the journal",
    ("neurons/validator.py", "__init__"): "the validator's state file",
}


def _json_sites():
    """(file, enclosing function, its source) of every json.load and json.loads call under invoera/ and neurons/."""
    found = []
    for path in sorted([*(ROOT / "invoera").rglob("*.py"), *(ROOT / "neurons").glob("*.py")]):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        parent = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("load", "loads")
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "json"):
                fn = node
                while fn in parent and not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn = parent[fn]
                name = getattr(fn, "name", "<module>")
                found.append((str(path.relative_to(ROOT)), name, ast.get_source_segment(src, fn) or ""))
    return found


def test_no_json_module_reads_an_answer_file():
    """Walks invoera/ (the baselines and reference models included) and neurons/. Each json.load(s) call must be a
    site listed above with what it reads, and its function must not touch an answer: a new site has to be looked at
    and listed. An answer file is read only by invoera.answers, whose parser is its own."""
    sites = _json_sites()
    assert {(f, n) for f, n, _ in sites} <= set(SITES), {(f, n) for f, n, _ in sites} - set(SITES)
    for f, n, src in sites:
        assert "answer" not in src.lower(), (f, n)
    assert not any(f == "invoera/answers.py" for f, _, _ in sites)


def test_the_package_readers_of_an_answer_file_go_through_the_one_reader():
    src = {p: (ROOT / p).read_text(encoding="utf-8") for p in ("invoera/scorecheck.py", "invoera/schema/__init__.py")}
    assert all("parse_answer_file(" in text for text in src.values())


# The verdict of each reader: the ids of the queries scored at twice R0, every id when the case is void.

def _ids(record):
    return sorted(q["id"] for q in record.queries)


def _bad(parsed, record):
    return sorted(q for q, a in entries_for(parsed, record).items() if a is None)


def _verdicts(case_path, record, data: bytes, folder: Path, store: AnswerStore) -> dict:
    path = folder / "answer.json"
    path.write_bytes(data)
    out = {}
    rec, answer, _ = scorecheck.load_triple(case_path, path, path)
    out["scorecheck"] = sorted(scorecheck.unusable(rec, answer))
    out["schema"] = _bad(load_answer(path, record), record)
    out["store"] = _bad(parse_answer_file(store.get(store.put(data)), record), record)
    return out


def _lenient(record, data: bytes):
    """What the json module and the scenario reader alone made of the file (the readers before this one)."""
    try:
        return sorted(q for q, a in _read_answer(json.loads(data), record).items() if a is None)
    except (ValueError, AnswerError):
        return _ids(record)


@pytest.fixture
def no_truth(monkeypatch):
    monkeypatch.setattr(scorecheck, "_read_truth", lambda record, path: {})   # the verdict needs no truths


def _first_prob(answer: dict) -> dict:
    return next(e for e in answer["answers"] if "prob" in e)


def disputed_answer_files():
    """The four files on which the json module's readers and the validator disagreed."""
    toy = json.loads(TOY_ANSWER)
    prob = _first_prob(toy)["prob"]
    text = answer_bytes(toy).decode()
    at = f'"prob":{json.dumps(prob)}'
    assert text.count(at) == 1
    return {"a duplicate prob key": text.replace(at, f'"prob":0.99,{at}').encode(),
            "prob 1e-400": text.replace(at, '"prob":1e-400').encode(),
            "prob 1e999": text.replace(at, '"prob":1e999').encode(),
            "prob NaN": text.replace(at, '"prob":NaN').encode()}


@pytest.mark.parametrize("name", list(disputed_answer_files()))
def test_disputed_answer_files_void_the_case_in_every_reader(tmp_path, no_truth, name):
    record = load_case(TOY_CASE)
    data = disputed_answer_files()[name]
    got = _verdicts(TOY_CASE, record, data, tmp_path, AnswerStore(tmp_path / "state"))
    assert got == {"scorecheck": _ids(record), "schema": _ids(record), "store": _ids(record)}
    assert _lenient(record, data) != _ids(record)              # the json module's readers had it otherwise


def test_lost_without_baskets_voids_the_case_in_every_reader(tmp_path, no_truth):
    pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "tests"))
    import baseline_world as bw
    from invoera.baselines import entries
    case, _, _ = bw.make(3)
    case = copy.deepcopy(case)
    record = check_case(case)
    assert not record.has_baskets
    answer = entries.answer("T2-share", record, 3)
    remove = next(q for q in record.queries if q["scenario"] == "remove")
    entry = next(e for e in answer["answers"] if e["id"] == remove["id"])
    entry["lost"] = [0] * remove["n"]                         # a key the scenario does not use
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case))
    data = answer_bytes(answer)
    got = _verdicts(case_path, record, data, tmp_path, AnswerStore(tmp_path / "state"))
    assert got == {"scorecheck": _ids(record), "schema": _ids(record), "store": _ids(record)}
    assert _lenient(record, data) == []                        # read_answer alone ignored the extra
    del entry["lost"]
    assert _verdicts(case_path, record, answer_bytes(answer), tmp_path,
                     AnswerStore(tmp_path / "state2"))["store"] == []


HOSTILE = [b"NaN", b"Infinity", b"1e999", b"1e-400", b"4.9e-324", b"-0", b"01", b"1" * 40, b"null", b"true", b"[]",
           b"{}", b"[[[[[[[1]]]]]]]", b'"', b"\\u0041", b"\xff", b"\x00", b"  ", b",", b":", b'"prob":0.5,',
           b'"lost":[0],', b'"id":"q_7",', b'"format":"cwm-answer/1",', b"}", b"]", b'"case":"c_0000000000000000",']


def _corrupt(data: bytes, rng: random.Random) -> bytes:
    out = bytearray(data)
    for _ in range(rng.randint(1, 3)):
        at = rng.randrange(len(out) + 1)
        op = rng.randrange(7)
        if op == 0 and out:
            out[min(at, len(out) - 1)] = rng.randrange(256)                          # one byte changed
        elif op == 1:
            del out[at:at + rng.randint(1, 40)]                                       # a span removed
        elif op == 2:
            span = bytes(out[at:at + rng.randint(1, 200)])
            out[at:at] = span                                                         # a span repeated
        elif op == 3:
            out[at:at] = rng.choice(HOSTILE)                                          # a hostile token put in
        elif op == 4:
            m = [i for i in range(len(out)) if out[i:i + 1] in (b",", b":")]
            if m:
                i = rng.choice(m)
                out[i + 1:i + 1] = rng.choice(HOSTILE)                                # a token after a separator
        elif op == 5:
            m = [i for i in range(len(out) - 1) if out[i:i + 1] in (b",", b"[", b":") and out[i + 1] in b"123456789"]
            if m:
                i = rng.choice(m)
                out[i + 1:i + 1] = b"-"                                               # a number made negative
        else:
            del out[at:]                                                              # cut short
    return bytes(out)


def test_a_thousand_corruptions_get_one_verdict_from_every_reader(tmp_path, no_truth):
    record = load_case(TOY_CASE)
    store = AnswerStore(tmp_path / "state")
    rng = random.Random(320)
    differ_from_lenient = 0
    kinds = set()
    for i in range(1000):
        data = _corrupt(TOY_ANSWER, rng)
        got = _verdicts(TOY_CASE, record, data, tmp_path, store)
        assert got["scorecheck"] == got["schema"] == got["store"], (i, data[:200])
        kinds.add("void" if got["store"] == _ids(record) else "partial" if got["store"] else "whole")
        differ_from_lenient += got["store"] != _lenient(record, data)
    assert kinds == {"void", "partial", "whole"}               # the corruptions reach every kind of verdict
    assert differ_from_lenient > 0


def test_the_byte_cap_is_checked_before_parsing_on_every_path(tmp_path, no_truth):
    """A file over the cap is refused for its size before a byte of it is parsed (a reader that parsed first would
    void it for its whitespace), on every path; at the cap the same bytes reach the parser."""
    record = load_case(TOY_CASE)
    cap = answer_cap(record)
    body = TOY_ANSWER.rstrip()[:-1]                                              # without its final brace
    data = body + b" " * (cap - len(body)) + b"}"                                # one byte over
    assert len(data) == cap + 1
    assert parse_answer_file(data, record).void == f"answer: more than {cap} bytes for this case"
    got = _verdicts(TOY_CASE, record, data, tmp_path, AnswerStore(tmp_path / "state"))
    assert got == {"scorecheck": _ids(record), "schema": _ids(record), "store": _ids(record)}
    at_cap = data[:cap - 1] + b"}"
    assert len(at_cap) == cap
    assert parse_answer_file(at_cap, record).void.startswith("answer: whitespace (an answer file has none")
    assert parse_answer_file(TOY_ANSWER.rstrip() + b"\n", record).void is None      # one final line feed is read
    trailing = TOY_ANSWER.rstrip() + b" " * (cap + 1 - len(TOY_ANSWER.rstrip()))   # whose first cap bytes are valid
    got = _verdicts(TOY_CASE, record, trailing, tmp_path, AnswerStore(tmp_path / "state2"))
    assert got == {"scorecheck": _ids(record), "schema": _ids(record), "store": _ids(record)}


def test_the_local_check_says_why_a_case_is_void(tmp_path, capsys):
    toy = [ROOT / "invoera" / "schema" / n for n in ("toy_case_1.json", "toy_answer_1.json", "toy_truth_1.json")]
    bad = tmp_path / "answer.json"
    bad.write_bytes(disputed_answer_files()["a duplicate prob key"])
    assert scorecheck.main([str(toy[0]), str(bad), str(toy[2])]) == 0
    out = capsys.readouterr().out
    assert "the case is void: answer: the key prob twice in one object" in out
    assert "missing or malformed, scored at twice R0: " + ", ".join(q["id"] for q in load_case(toy[0]).queries) in out
    assert scorecheck.main([str(toy[0]), str(bad), str(toy[2]), "--json"]) == 0
    assert "the key prob twice" in json.loads(capsys.readouterr().out)["void"][0]
