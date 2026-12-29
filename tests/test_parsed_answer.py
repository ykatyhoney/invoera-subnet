"""The parsed answer: the only thing a scorer takes, made only from an answer file's bytes by parse_answer_file."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import pickle
import random
import stat
import time
from pathlib import Path

import pytest

from invoera import answers, cases, detscore, scorecheck, scores
from invoera.answers import (NO_REPLY, VOID_TEXT_LIMIT, AnswerBindingError, ParsedAnswer, answer_bytes, answer_cap,
                             entries_for, parse_answer, parse_answer_file, read_answer_path)
from invoera.detscore import ScoreError
from invoera.schema import AnswerError, _read_answer, check_case, check_truth, load_case
from invoera.weekrecord import AnswerStore, StoreError

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "invoera" / "schema"


def toy1():
    record = load_case(TOY / "toy_case_1.json")
    data = (TOY / "toy_answer_1.json").read_bytes()
    truths = check_truth(record, json.loads((TOY / "toy_truth_1.json").read_text()))
    return record, data, truths


# Every scorer entry, called with an answer (anything a caller may hand it).

TOY0_TRUTHS = {"q_7": [1, 0, 0, 0, 0], "q_2": [2, 1, 1, 0], "q_4": [1, 2, 0, 3, 1, 2]}


def _entries(record, truths):
    record0 = load_case(TOY / "toy_case.json")                         # score_case scores cwm-events/0 cases
    return {
        "scores.score_case": lambda a: scores.score_case(record0, a, TOY0_TRUTHS),
        "scores.score_parts": lambda a: scores.score_parts(record, a, truths),
        "detscore.score_parts": lambda a: detscore.score_parts(record, a, truths),
        "detscore.CaseScorer.parts": lambda a: detscore.CaseScorer(record, truths).parts(a),
        "scorecheck.unusable": lambda a: scorecheck.unusable(record, a),
        "scorecheck.score": lambda a: scorecheck.score([(record, a, truths)]),
        "scorecheck.report": lambda a: scorecheck.report([(record, a, truths)]),
        "answers.entries_for": lambda a: entries_for(a, record),
    }


# The three ways around the old source scan: each read the answer file as a dict, and every scorer scored that dict.

def _bypass_from_json_import_loads(data, record):
    from json import loads
    return loads(data)


def _bypass_json_imported_as(data, record):
    import json as _j
    return _j.loads(data)


def _bypass_the_generic_reader(data, record):
    return cases._json(data, "answer")


BYPASSES = {"from json import loads": _bypass_from_json_import_loads, "import json as _j": _bypass_json_imported_as,
            "cases._json": _bypass_the_generic_reader}


@pytest.mark.parametrize("bypass", list(BYPASSES))
def test_an_answer_read_around_the_one_reader_is_refused_by_every_scorer(bypass):
    record, data, truths = toy1()
    values = BYPASSES[bypass](data, record)
    assert values["case"] == record.case["case"]                      # the bypass did read the file
    for name, call in _entries(record, truths).items():
        with pytest.raises(TypeError, match="parse_answer_file"):
            call(values)
    for other in (_read_answer(values, record), parse_answer(data, answers.answer_value_limit(record)), None, {}):
        for name, call in _entries(record, truths).items():
            with pytest.raises(TypeError):
                call(other)


def test_the_one_reader_is_taken_by_every_scorer():
    record, data, truths = toy1()
    parsed = parse_answer_file(data, record)
    for name, call in _entries(record, truths).items():
        if name != "scores.score_case":
            call(parsed)
    record0 = load_case(TOY / "toy_case.json")
    model, reference = scores.score_case(record0, parse_answer_file((TOY / "toy_answer.json").read_bytes(), record0),
                                         TOY0_TRUTHS)
    assert 0 < model and 0 < reference


# The object cannot be made, changed, subclassed or copied outside invoera.answers.

def test_the_object_is_made_only_by_parse_answer_file():
    record, data, _ = toy1()
    real = parse_answer_file(data, record)
    for args in ((), (object(), record, real.sha256, None, entries_for(real, record))):
        with pytest.raises(TypeError, match="made only by"):
            ParsedAnswer(*args)
        with pytest.raises(TypeError, match="made only by"):
            type(real)(*args)
    blank = object.__new__(ParsedAnswer)                               # not made by parse_answer_file
    for read in (lambda: entries_for(blank, record), lambda: blank.sha256, lambda: blank.case, lambda: blank.void,
                 lambda: blank.no_reply):
        with pytest.raises(TypeError, match="parse_answer_file"):
            read()
    assert "not made" in repr(blank)
    with pytest.raises(TypeError, match="cannot be subclassed"):
        type("Twin", (ParsedAnswer,), {})


def test_a_look_alike_is_refused():
    """The exact type and the module's own record of what it made are checked: an object of another class with the
    same attributes is refused."""
    from types import SimpleNamespace
    record, data, _ = toy1()
    real = parse_answer_file(data, record)
    twin = SimpleNamespace(case=real.case, case_sha256=real.case_sha256, sha256=real.sha256, void=None,
                           _record=record, _entries=entries_for(real, record))
    with pytest.raises(TypeError, match="parse_answer_file"):
        entries_for(twin, record)


def test_the_object_holds_nothing_so_nothing_set_on_it_is_scored():
    """Whatever is done to the object, what a scorer gets is what parse_answer_file read from its bytes: the object
    has no field (only its weak-reference slot), so object.__setattr__ finds nothing to set, a re-run __init__ makes
    nothing, and the properties read the module's own record."""
    record, data, truths = toy1()
    real = parse_answer_file(data, record)
    stored, sha = entries_for(real, record), real.sha256
    before = scores.score_parts(record, real, truths)
    assert ParsedAnswer.__slots__ == ("__weakref__",) and not hasattr(real, "__dict__")
    for name in ("case", "case_sha256", "sha256", "void", "no_reply", "_entries", "_record", "_made", "other",
                 "__class__"):
        with pytest.raises((AttributeError, TypeError)):
            object.__setattr__(real, name, None)
    for target in (object.__new__(type(real)), real):
        with pytest.raises(TypeError, match="made only by"):
            type(real).__init__(target, object(), record, "0" * 64, None, stored)
    assert entries_for(real, record) is stored and real.sha256 == sha and real.void is None
    assert scores.score_parts(record, real, truths) == before


def test_what_the_module_keeps_goes_with_the_object():
    import gc
    record, data, _ = toy1()
    gc.collect()
    kept = len(answers._FACTS)
    made = [parse_answer_file(data, record) for _ in range(5)]
    assert len(answers._FACTS) == kept + 5
    del made
    gc.collect()
    assert len(answers._FACTS) == kept


def test_the_record_it_was_parsed_with_is_not_hashed_again(monkeypatch):
    """entries_for with the very record the answer was parsed with costs nothing; another record object is hashed
    (about 2 ms) and compared."""
    record, data, _ = toy1()
    parsed = parse_answer_file(data, record)
    calls = []
    real = answers.case_hash
    monkeypatch.setattr(answers, "case_hash", lambda case: calls.append(1) or real(case))
    entries_for(parsed, record)
    assert calls == []
    entries_for(parsed, load_case(TOY / "toy_case_1.json"))
    assert calls == [1]


def test_the_object_cannot_be_changed():
    record, data, _ = toy1()
    parsed = parse_answer_file(data, record)
    for name in ("case", "case_sha256", "sha256", "void", "no_reply", "_entries", "_record", "_made",
                 "__weakref__"):
        with pytest.raises(AttributeError, match="cannot be changed"):
            setattr(parsed, name, None)
        with pytest.raises(AttributeError, match="cannot be changed"):
            delattr(parsed, name)
    with pytest.raises(AttributeError):
        parsed.extra = 1


@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle 0", "pickle 2", "pickle 5", "reduce", "reduce_ex"])
def test_the_object_is_not_copied_or_pickled(how):
    record, data, _ = toy1()
    parsed = parse_answer_file(data, record)
    call = {"copy": lambda: copy.copy(parsed), "deepcopy": lambda: copy.deepcopy(parsed),
            "pickle 0": lambda: pickle.dumps(parsed, 0), "pickle 2": lambda: pickle.dumps(parsed, 2),
            "pickle 5": lambda: pickle.dumps(parsed, 5), "reduce": lambda: parsed.__reduce__(),
            "reduce_ex": lambda: parsed.__reduce_ex__(4)}[how]
    with pytest.raises(TypeError, match="send the answer file's bytes and call parse_answer_file"):
        call()


def test_the_entries_are_frozen_so_the_hash_describes_what_is_scored():
    record, data, _ = toy1()
    parsed = parse_answer_file(data, record)
    got = entries_for(parsed, record)
    with pytest.raises(TypeError):
        got["q_3"] = 0.5
    seen = 0
    todo = list(got.values())
    while todo:
        x = todo.pop()
        assert not isinstance(x, (list, dict))
        if isinstance(x, tuple):
            todo.extend(x)
            seen += 1
        elif x is not None and not isinstance(x, (int, float)):
            with pytest.raises(TypeError):
                x["units"] = ()
            todo.extend(x.values())
    assert seen > 100
    assert parsed.sha256 == hashlib.sha256(data).hexdigest()


def test_freezing_keeps_every_value_and_its_nesting():
    deep = [[1, [2.5, [3, []]], []], 4, [[[[5]]]]]
    assert answers._tuples(deep) == (((1, (2.5, (3, ())), ()), 4, ((((5,),),),)))
    assert answers._tuples(7) == 7 and answers._tuples([]) == () and answers._tuples(None) is None
    frozen = answers._freeze({"units": [[1, 2], [3]], "lost": None})
    assert dict(frozen) == {"units": ((1, 2), (3,)), "lost": None}


# What the object carries, and where it comes from.

def test_the_case_comes_from_the_record_and_the_hash_from_the_bytes():
    record, data, _ = toy1()
    parsed = parse_answer_file(bytearray(data), record)
    assert (parsed.case, parsed.case_sha256) == (record.case["case"], answers.case_hash(record.case))
    assert parsed.sha256 == hashlib.sha256(data).hexdigest() and parsed.void is None and not parsed.no_reply
    other = data.replace(record.case["case"].encode(), b"c_0000000000000000")
    named = parse_answer_file(other, record)                           # the file names another case
    assert named.void == f"answer: case must be {record.case['case']!r}, got c_0000000000000000"
    assert named.case == record.case["case"] and named.case_sha256 == parsed.case_sha256
    assert named.sha256 == hashlib.sha256(other).hexdigest()
    assert all(v is None for v in entries_for(named, record).values())


def test_no_reply_is_a_void_object_without_a_hash():
    record, _, truths = toy1()
    parsed = parse_answer_file(None, record)
    for void in (parsed, parse_answer_file(b"{}", record)):         # the entries of a void object are read-only too
        with pytest.raises(TypeError):
            entries_for(void, record)["q_3"] = 0.5
    assert parsed.no_reply and parsed.sha256 is None and parsed.void == NO_REPLY
    assert scorecheck.unusable(record, parsed) == [q["id"] for q in record.queries]
    assert all(p.model == 2 * p.reference for p in detscore.score_parts(record, parsed, truths))
    assert "void='no answer file'" in repr(parsed)


def test_only_our_own_inputs_raise():
    record, data, _ = toy1()
    for bad in ("text", 3, [1], memoryview(data)):
        with pytest.raises(TypeError, match="bytes"):
            parse_answer_file(bad, record)
    for bad in (record.case, None, "case"):
        with pytest.raises(TypeError, match="Record"):
            parse_answer_file(data, bad)


def test_anything_but_an_answer_error_propagates(monkeypatch):
    """Only AnswerError means the file voids the case; any other exception is our own bug and is not turned into a
    void (it would hide a fault of ours behind a miner's score)."""
    record, data, _ = toy1()
    for exc in (RuntimeError("ours"), ValueError("ours"), KeyError("ours")):
        def boom(values, rec, exc=exc):
            raise exc
        monkeypatch.setattr(answers, "_read_answer", boom)
        with pytest.raises(type(exc)):
            parse_answer_file(data, record)


def test_a_void_reason_leaves_only_as_safe_text(monkeypatch):
    record, data, _ = toy1()

    def refuse(values, rec):
        raise AnswerError("answer: \x1b[31mred\n‮" + "x" * 500)
    monkeypatch.setattr(answers, "_read_answer", refuse)
    void = parse_answer_file(data, record).void
    assert void.startswith("answer: \\x1b[31mred\\n\\u202e") and void.endswith("...")
    assert len(void) == VOID_TEXT_LIMIT and all(" " <= c <= "~" for c in void)


# The binding: an object is read only with the record it was parsed for, and no bytes can break that.

def test_an_object_given_with_another_case_is_our_wiring():
    record, data, truths = toy1()
    parsed = parse_answer_file(data, record)
    same = load_case(TOY / "toy_case_1.json")                          # another object, the same case: accepted
    assert same is not record and entries_for(parsed, same) is entries_for(parsed, record)
    case = copy.deepcopy(record.case)
    case["queries"] = case["queries"][:-1]                             # the same case id, another case
    other = check_case(case)
    toy0 = load_case(TOY / "toy_case.json")
    for wrong in (other, toy0):
        with pytest.raises(AnswerBindingError, match="another case's record"):
            entries_for(parsed, wrong)
        with pytest.raises(AnswerBindingError):
            scores.score_parts(wrong, parsed, truths)
    with pytest.raises(AnswerBindingError):
        entries_for(parsed, record.case)
    t2 = check_truth(other, {**json.loads((TOY / "toy_truth_1.json").read_text()),
                             "case_sha256": answers.case_hash(other.case),
                             "truths": {k: v for k, v in truths.items() if k in {q["id"] for q in other.queries}}})
    with pytest.raises(ScoreError, match="another case's record"):
        detscore.score_parts(other, parsed, t2)
    assert not issubclass(AnswerBindingError, (AnswerError, ValueError))


# Whatever bytes a miner sends: a void, partly malformed or whole answer, never another exception.

HOSTILE = [b"NaN", b"Infinity", b"-Infinity", b"1e999", b"1e-400", b"4.9e-324", b"-0", b"01", b"1" * 40, b"9" * 33,
           b"null", b"true", b"false", b"[]", b"{}", b"[[[[[[[1]]]]]]]", b'"', b"\\u0041", b"\xff", b"\x00", b"  ",
           b",", b":", b'"prob":0.5,', b'"lost":[0],', b'"id":"q_7",', b'"format":"cwm-answer/1",', b"}", b"]",
           b'"case":"c_0000000000000000",', b'"case":"c_5d0c47e21a9b3f86",', b'"answers":[],', b"\xef\xbb\xbf",
           b'"' + b"a" * 70 + b'"', b"-", b"1.", b".5", b"1e", b"\t\r\n"]


def _corrupt(data: bytes, rng: random.Random) -> bytes:
    out = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        at = rng.randrange(len(out) + 1)
        op = rng.randrange(7)
        if op == 0 and out:
            out[min(at, len(out) - 1)] = rng.randrange(256)                          # one byte changed
        elif op == 1:
            del out[at:at + rng.randint(1, 40)]                                       # a span removed
        elif op == 2:
            out[at:at] = bytes(out[at:at + rng.randint(1, 200)])                      # a span repeated
        elif op == 3:
            out[at:at] = rng.choice(HOSTILE)                                          # a hostile token put in
        elif op == 4:
            seps = [i for i in range(len(out)) if out[i:i + 1] in (b",", b":", b"[")]
            if seps:
                i = rng.choice(seps)
                out[i + 1:i + 1] = rng.choice(HOSTILE)                                # a token after a separator
        elif op == 5:
            numbers = [i for i in range(len(out) - 1) if out[i:i + 1] in (b",", b"[") and out[i + 1:i + 2].isdigit()]
            if numbers:
                i = rng.choice(numbers) + 1
                j = i
                while j < len(out) and out[j:j + 1] not in (b",", b"]"):
                    j += 1
                out[i:j] = rng.choice(HOSTILE)                                        # a number replaced
        else:
            del out[at:]                                                              # cut short
    return bytes(out)


def test_a_miner_s_bytes_never_raise_and_never_break_the_binding():
    """Seeded: 1,200 corruptions of the toy answer (byte flips, cut and repeated spans, hostile tokens, numbers
    replaced, another case named). Each is parsed into an object and scored by both scorers with the record it was
    parsed for: nothing raises, and every kind of verdict is reached."""
    record, data, truths = toy1()
    scorer = detscore.CaseScorer(record, truths)
    rng = random.Random(5)
    kinds = {}
    for i in range(1200):
        bad = _corrupt(data, rng)
        parsed = parse_answer_file(bad, record)
        assert type(parsed) is ParsedAnswer and parsed.sha256 == hashlib.sha256(bad).hexdigest()
        assert parsed.case_sha256 == answers.case_hash(record.case)
        none = [q for q, a in entries_for(parsed, record).items() if a is None]
        kind = "void" if parsed.void else "partial" if none else "whole"
        kinds[kind] = kinds.get(kind, 0) + 1
        assert parsed.void is None or len(none) == len(record.queries)
        assert all(" " <= c <= "~" for c in parsed.void or "")
        if kind != "void" or i % 50 == 0:                     # a void scores every query alike: a few suffice
            scorer.parts(parsed)
            scores.score_parts(record, parsed, truths)
    assert set(kinds) == {"void", "partial", "whole"}, kinds


def test_a_panel_answer_s_bytes_never_raise():
    pytest.importorskip("numpy")
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    import baseline_world as bw
    _, truths, record = bw.make(2)
    data = answer_bytes(scorecheck.panel_answer("T4-clim", record, 2))
    rng = random.Random(9)
    for _ in range(60):
        parsed = parse_answer_file(_corrupt(data, rng), record)
        if parsed.void is None:
            scores.score_parts(record, parsed, truths)
            detscore.score_parts(record, parsed, truths)


# answer_bytes: what the panel's answers are written with.

def test_answer_bytes_writes_what_json_writes_and_reads_back_exactly():
    record, data, _ = toy1()
    obj = json.loads(data)
    assert answer_bytes(obj) == json.dumps(obj, separators=(",", ":")).encode()
    assert parse_answer(answer_bytes(obj), 10 ** 6) == obj
    odd = {"a": [0.1, 1e-300, 2.2250738585072014e-308, -0.0, 123456789012345678, 1.7976931348623157e308],
           "b": [True, False, None, "x/y:z-1.2_3"], "c": [[], {}, [[1], (2, 3)]], "d": {},
           "e": {"p": 0.1 + 0.2, "q": [1e-300, "x", -2.2250738585072014e-308]}}                 # floats outside a row of numbers
    assert answer_bytes(odd) == json.dumps(odd, separators=(",", ":")).encode()
    assert answer_bytes([10 ** 31, 1.5]) == b"[" + str(10 ** 31).encode() + b",1.5]"   # a long int is no float
    assert [float(x).hex() for x in json.loads(answer_bytes(odd))["a"]] == [float(x).hex() for x in odd["a"]]


@pytest.mark.parametrize("bad", [[float("nan")], [1.0, float("inf")], {"q": ["x", -float("inf")]}, float("nan")])
def test_answer_bytes_names_nan_and_infinity(bad):
    # Said as such, in a row of numbers or outside one, not left to fail as some other literal would.
    with pytest.raises(ValueError, match="an answer holds NaN or an infinity"):
        answer_bytes(bad)


def test_whatever_answer_bytes_writes_parse_answer_file_reads_back_whole():
    """The one writer never writes what the one reader voids, and refuses nothing the reader takes: on answers with
    numbers swapped for values at every edge of the reader's number rule, answer_bytes refuses exactly where
    parse_answer_file voids the same text as the json module writes it, and what it writes reads back to the last bit
    (written again, the same bytes): whole exactly when every count is a whole number of at most 9 characters and every
    other number at most 24 (the layout, which answer_bytes cannot see without the case), void for its layout
    otherwise."""
    record, data, _ = toy1()
    base = json.loads(data)
    leaves = [(i, k) for i, x in enumerate(_containers(base))     # (container's place, key) of every number
              for k, v in (x.items() if isinstance(x, dict) else enumerate(x)) if type(v) in (int, float)]
    rng = random.Random(11)
    tiny = 2.2250738585072014e-308

    def value():
        kind = rng.randrange(8)
        if kind == 0:
            return rng.choice([0, 0.0, -0.0, tiny, -tiny, 5e-324, tiny / 2, 1.7976931348623157e308, 1e-300])
        if kind == 1:
            return rng.uniform(-1, 1) * 10.0 ** rng.randint(-330, 308)
        if kind == 2:
            return rng.choice([-1, 1]) * rng.randrange(10 ** rng.randint(0, 40))
        if kind == 3:
            return math.nextafter(tiny, rng.choice([0.0, 1.0]))
        return rng.random() * rng.choice([1, 10, 1000])
    written = refused = off_layout = 0
    for _ in range(250):
        obj = json.loads(data)
        places = _containers(obj)
        for i, k in rng.sample(leaves, rng.randint(1, 4)):
            places[i][k] = value()
        as_json = json.dumps(obj, separators=(",", ":")).encode()
        try:
            out = answer_bytes(obj)
        except ValueError:
            refused += 1
            assert parse_answer_file(as_json, record).void is not None
            continue
        written += 1
        assert out == as_json
        parsed = parse_answer_file(out, record)
        assert answer_bytes(parse_answer(out, 10 ** 6)) == out
        if _laid_out_as_written(obj):
            assert parsed.void is None, parsed.void
        else:
            off_layout += 1
            assert "is not of its shape, or holds something other than numbers" in parsed.void, parsed.void
    assert written > 50 and refused > 50 and 10 < off_layout < written - 10


def _laid_out_as_written(obj) -> bool:
    """Every count (paths, units, loss) of obj a whole number written in at most 9 characters, every other number in
    at most 24: the layout parse_answer_file holds an answer to, written out here from its documented rule."""
    def leaves(x):
        return [y for v in x for y in leaves(v)] if isinstance(x, list) else [x]
    for entry in obj["answers"]:
        for key, value in entry.items():
            for x in ([] if key == "id" else leaves(value)):
                count = key in ("paths", "units", "loss")
                if len(repr(x)) > (9 if count else 24) or (count and not float(x).is_integer()):
                    return False
    return True


def _containers(x):
    """Every dict and list in x, in a fixed order."""
    out, todo = [], [x]
    while todo:
        y = todo.pop()
        out.append(y)
        todo.extend(reversed([v for v in (y.values() if isinstance(y, dict) else y) if isinstance(v, (dict, list))]))
    return out


def test_answer_bytes_writes_numpy_floats_as_floats():
    np = pytest.importorskip("numpy")
    assert answer_bytes([np.float64(0.1), [np.float64(2.5), 1]]) == b"[0.1,[2.5,1]]"


@pytest.mark.parametrize("bad, kind", [
    ([float("nan")], ValueError), ([1.0, float("inf")], ValueError), ({"a": [[-float("inf")]]}, ValueError),
    (float("nan"), ValueError), ({"k": "a b"}, ValueError), (["é"], ValueError), ({"x\"": 1}, ValueError),
    ({1: 2}, TypeError), ([object()], TypeError), ({"a": {1, 2}}, TypeError), (b"bytes", TypeError),
    # what the reader would void the file for: never written, in a row of numbers or anywhere else
    ([1.0, 1e-310], ValueError), ([5e-324], ValueError), ({"q": ["x", -5e-324]}, ValueError),
    ([1, 10 ** 32], ValueError), ({"q": [None, -10 ** 31]}, ValueError), (["a" * 65], ValueError),
    ({"k" * 65: 1}, ValueError)])
def test_answer_bytes_refuses_what_an_answer_cannot_hold(bad, kind):
    with pytest.raises(kind):
        answer_bytes(bad)


def test_answer_bytes_does_not_recurse():
    deep = 1
    for _ in range(5000):
        deep = [deep]
    assert answer_bytes(deep) == b"[" * 5000 + b"1" + b"]" * 5000


# The file reader: regular files only, never more than cap + 1 bytes.

def test_a_huge_regular_file_is_read_only_to_cap_plus_one(tmp_path):
    record, _, _ = toy1()
    big = tmp_path / "big.json"
    with open(big, "wb") as f:
        f.truncate(1 << 30)                                             # a sparse 1 GiB file
    start = time.monotonic()
    got = read_answer_path(big, record)
    assert len(got) == answer_cap(record) + 1 and time.monotonic() - start < 5
    assert parse_answer_file(got, record).void == f"answer: more than {answer_cap(record)} bytes for this case"
    small = tmp_path / "small.json"
    small.write_bytes(b"x" * 10)
    assert read_answer_path(small, record) == b"x" * 10


def test_a_pipe_a_device_or_a_folder_is_refused_at_once(tmp_path, capsys):
    record, _, _ = toy1()
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for path in (fifo, Path("/dev/zero"), tmp_path):
        start = time.monotonic()
        with pytest.raises(OSError) as e:
            read_answer_path(path, record)
        assert e.value.strerror == "not a regular file" and time.monotonic() - start < 1
    start = time.monotonic()
    assert scorecheck.main([str(TOY / "toy_case_1.json"), str(fifo), str(TOY / "toy_truth_1.json")]) == 1
    assert capsys.readouterr().out.strip().endswith("not a regular file") and time.monotonic() - start < 5
    from invoera.schema.__main__ import main
    assert main([str(TOY / "toy_case_1.json"), str(fifo)]) == 1
    assert "not a regular file" in capsys.readouterr().out
    assert stat.S_ISFIFO(os.stat(fifo).st_mode)


def test_the_reader_opens_without_blocking_and_closes_on_exec(tmp_path, monkeypatch):
    record, data, _ = toy1()
    path = tmp_path / "answer.json"
    path.write_bytes(data)
    flags, real = [], os.open
    monkeypatch.setattr(os, "open", lambda p, f, *a, **k: flags.append(f) or real(p, f, *a, **k))
    assert read_answer_path(path, record) == data
    assert flags and all(f & os.O_NONBLOCK and f & os.O_CLOEXEC and not f & (os.O_WRONLY | os.O_RDWR) for f in flags)


def test_the_reader_reads_in_pieces_up_to_the_limit(tmp_path, monkeypatch):
    record, _, _ = toy1()
    path = tmp_path / "answer.json"
    path.write_bytes(b"y" * (answer_cap(record) + 50))
    sizes, real = [], os.read
    monkeypatch.setattr(os, "read", lambda fd, n: sizes.append(n) or real(fd, min(n, 7)))   # short reads
    assert read_answer_path(path, record) == b"y" * (answer_cap(record) + 1)
    limit = answer_cap(record) + 1                                      # asks only for what is still wanted
    assert sizes == [limit - 7 * k for k in range(len(sizes))] and 1 <= sizes[-1] <= 7


# The answer store: one open store per folder in a process, let go by close() or a with block.

def test_a_with_block_lets_the_folder_go_even_when_its_exception_is_kept(tmp_path):
    kept = []
    try:
        with AnswerStore(tmp_path / "state") as store:
            sha = store.put(b"x")
            raise RuntimeError("boom")
    except RuntimeError as e:
        kept.append(e)                                                  # its traceback holds the store
    assert kept and kept[0].__traceback__ is not None
    with AnswerStore(tmp_path / "state") as again:
        assert again.get(sha) == b"x"


def test_a_second_open_store_is_refused_with_what_to_do(tmp_path):
    first = AnswerStore(tmp_path / "state")
    with pytest.raises(StoreError, match="close the other store, or open it with `with`"):
        AnswerStore(tmp_path / "state")
    first.close()
    first.close()                                                       # twice is fine
    second = AnswerStore(tmp_path / "state")
    first.close()                                                       # the old one cannot let the new one's go
    with pytest.raises(StoreError, match="another answer store"):
        AnswerStore(tmp_path / "state")
    second.close()
    AnswerStore(tmp_path / "state").close()


def test_a_closed_store_refuses_every_call(tmp_path):
    store = AnswerStore(tmp_path / "state")
    sha = store.put(b"x")
    store.close()
    key = ("5" + "F" * 47, "a" * 64, "conf")
    for call in (lambda: store.put(b"y"), lambda: store.get(sha), lambda: store.is_complete(1, *key),
                 lambda: store.add_pack(1, *key, []), lambda: store.seal(1, network="finney", netuid=123)):
        with pytest.raises(StoreError, match="closed"):
            call()


# The source: names below the type barrier are used only where they live.

BELOW_THE_BARRIER = {
    # name or name prefix: the files that may use it
    "_PARTS": {"invoera/scores.py"}, "_parts_": {"invoera/scores.py"},
    "_PREP": {"invoera/detscore.py"}, "_prep_": {"invoera/detscore.py"},
    "_read_answer": {"invoera/schema/__init__.py", "invoera/answers.py"},
    "_read_entry": {"invoera/schema/__init__.py"},
    "_freeze": {"invoera/answers.py"}, "_tuples": {"invoera/answers.py"},
    # what parse_answer_file keeps of each object it made, and its one maker
    "_FACTS": {"invoera/answers.py"}, "_Facts": {"invoera/answers.py"}, "_facts": {"invoera/answers.py"},
    "_new_parsed": {"invoera/answers.py"},
    # the fields an earlier ParsedAnswer held: nothing holds them now, and nothing may reach for them
    "_entries": {"invoera/answers.py"}, "_record": {"invoera/answers.py"},
    # the other makers' tokens, in their own modules only
    "_made": {"invoera/contract.py", "invoera/pay.py"}, "_MADE": {"invoera/contract.py"},
    # the losses below score_case and score_parts, which take raw values
    "_query_loss": {"invoera/scores.py"}, "_entry_loss": {"invoera/scores.py"},
}


def _used_names(tree):
    """(name, line) of every attribute and imported name in the tree (a module's private name reaches another module
    only so; a bare name there is that module's own), every call of ParsedAnswer, and the generic ways to build or
    change an object behind its class's back: object.__setattr__, object.__new__, an explicit __init__ call other than
    super().__init__, and a call of type(...)'s result."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "object" and node.attr in (
                "__setattr__", "__new__", "__delattr__"):
            yield f"object.{node.attr}", node.lineno
        if isinstance(node, ast.Attribute) and node.attr == "__init__" and not (
                isinstance(node.value, ast.Call) and getattr(node.value.func, "id", None) == "super"):
            yield "__init__ called", node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and getattr(node.func.func, "id", None) == "type":
            yield "type()()", node.lineno
        if isinstance(node, ast.Attribute):
            yield node.attr, node.lineno
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield alias.name, node.lineno
        if isinstance(node, ast.Call):
            f = node.func
            if getattr(f, "id", None) == "ParsedAnswer" or getattr(f, "attr", None) == "ParsedAnswer":
                yield "ParsedAnswer()", node.lineno
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "cases" and node.attr == "_json":
            yield "cases._json", node.lineno
        if isinstance(node, ast.ImportFrom) and node.module == "invoera.cases" and any(
                a.name == "_json" for a in node.names):
            yield "cases._json", node.lineno
        if isinstance(node, ast.ImportFrom) and node.module == "json":
            yield "from json import", node.lineno
        if isinstance(node, ast.Import) and any(a.name == "json" and a.asname for a in node.names):
            yield "import json as", node.lineno


def _offences_in(rel: str, src: str) -> list:
    allowed = {**BELOW_THE_BARRIER, "ParsedAnswer()": {"invoera/answers.py"}, "cases._json": {"invoera/cases.py"},
               "from json import": set(), "import json as": set(), "object.__setattr__": set(),
               "object.__delattr__": set(), "object.__new__": {"invoera/answers.py"}, "__init__ called": set(),
               "type()()": set()}
    found = []
    for name, line in _used_names(ast.parse(src)):
        for key, files in allowed.items():
            if (name == key or (key.endswith("_") and name.startswith(key))) and rel not in files:
                found.append((rel, line, name))
    return found


def _offences() -> list:
    return [x for path in sorted([*(ROOT / "invoera").rglob("*.py"), *(ROOT / "neurons").glob("*.py")])
            for x in _offences_in(str(path.relative_to(ROOT)), path.read_text(encoding="utf-8"))]


def test_nothing_reaches_below_the_type_barrier():
    """No module uses a scorer's per-entry function, the private scenario reader, the token or the constructor
    outside the module it lives in, nor reads JSON through an alias of the json module or the case reader."""
    assert _offences() == []


def test_the_raw_losses_are_not_public():
    """The losses below score_case and score_parts take raw values, not a parsed answer: private, and not exported."""
    assert not hasattr(scores, "query_loss") and not hasattr(scores, "entry_loss")
    assert all(not name.startswith("_") for name in scores.__all__)
    assert callable(scores._query_loss) and callable(scores._entry_loss)


def test_the_source_check_sees_each_way_around():
    lines = ["from json import loads", "import json as _j", "from invoera import cases, scores, detscore, answers",
             "from invoera.schema import _read_answer", "x = cases._json", "y = scores._parts_remove",
             "z = scores._PARTS", "w = detscore._PREP['event']", "t = contracts._MADE",
             "u = answers.ParsedAnswer(None, None, None, None, None)", "from invoera.cases import _json",
             "v = answers._freeze([])",
             # the ways around the barrier that name no private token: a second line behind the code's own refusal
             "b4 = type(p)(p._made, r, s, None, e)", "type(p).__init__(blank, None)",
             "object.__setattr__(p, 'x', e)", "object.__delattr__(p, 'x')", "blank = object.__new__(answers.ParsedAnswer)",
             "e = p._entries", "r = p._record", "f = answers._FACTS[p]", "g = answers._facts(p)",
             "h = answers._new_parsed(r, s, None, e)", "from invoera.answers import _Facts",
             "q = scores._query_loss(a, y)", "from invoera.scores import _entry_loss"]
    got = {name for _, _, name in _offences_in("invoera/somewhere.py", "\n".join(lines))}
    assert got == {"from json import", "import json as", "_read_answer", "cases._json", "_parts_remove", "_PARTS",
                   "_PREP", "_MADE", "ParsedAnswer()", "_freeze", "type()()", "_made", "__init__ called",
                   "object.__setattr__", "object.__delattr__", "object.__new__", "_entries", "_record", "_FACTS",
                   "_facts", "_new_parsed", "_Facts", "_query_loss", "_entry_loss"}
    assert _offences_in("invoera/scores.py", "y = _parts_remove\nz = _PARTS\nq = _query_loss(a, y)") == []
    assert _offences_in("invoera/answers.py", "f = _FACTS[p]\nu = object.__new__(ParsedAnswer)\n"
                                              "from invoera.schema import _read_answer") == []
    assert _offences_in("invoera/pay.py", "ok = base._made is _BASE\nsuper().__init__(code, message)") == []
    assert _offences_in("invoera/contract.py", "ok = contract._made is _MADE") == []


# The commands say why a case is void, and only when it is.

def test_the_commands_name_the_void_reason_and_only_for_a_void_file(tmp_path, capsys):
    from invoera.schema.__main__ import main
    record, data, _ = toy1()
    bad = tmp_path / "bad.json"
    bad.write_bytes(data.replace(b'"format"', b'"format":"x","format"', 1))
    assert main([str(TOY / "toy_case_1.json"), str(bad)]) == 1
    assert capsys.readouterr().out.strip() == "answer: the key format twice in one object at byte 15"
    notes = []
    scorecheck.load_triple(TOY / "toy_case_1.json", TOY / "toy_answer_1.json", TOY / "toy_truth_1.json", notes)
    assert notes == []
    scorecheck.load_triple(TOY / "toy_case_1.json", bad, TOY / "toy_truth_1.json", notes)
    assert notes == [f"{bad}: the case is void: answer: the key format twice in one object at byte 15"]
