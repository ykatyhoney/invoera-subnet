"""The validator's answer parser (invoera.answers), its limits, the room an answer may take, and safe_text."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from invoera import answers, schema
from invoera.answers import LIMITS, AnswerParseError, answer_cap, answer_value_limit, parse_answer, parse_answer_file
from invoera.safetext import safe_text
from invoera.schema import AnswerError, CaseError, _read_answer, check_case, load_case

ROOT = Path(__file__).resolve().parents[1]
TOY_ANSWER = (ROOT / "invoera" / "schema" / "toy_answer_1.json").read_bytes()
HEAD = b'{"format":"cwm-answer/1","case":"c_0123456789abcdef","answers":[{"id":"q_1","prob":'
TAIL = b"}]}"


def value(text: bytes) -> bytes:
    """An answer file whose one event probability is the literal text."""
    return HEAD + text + TAIL


def parse(data, max_values: int = 10 ** 9):
    """parse_answer with a value limit no grammar test reaches."""
    return parse_answer(data, max_values)


def count_values(x) -> int:
    """Every JSON value in x: numbers, strings, words, and each object and array."""
    if isinstance(x, dict):
        return 1 + sum(count_values(v) for v in x.values())
    if isinstance(x, list):
        return 1 + sum(count_values(v) for v in x)
    return 1


def printable(text: str) -> bool:
    return all(" " <= c <= "~" for c in text)


def test_limits_are_named_once_with_the_contract_names():
    assert set(LIMITS) == {"answer_max_bytes", "answer_max_depth", "answer_max_number_chars",
                           "answer_max_string_chars", "answer_max_keys"}
    assert LIMITS == {"answer_max_bytes": 2 * 1024 * 1024, "answer_max_depth": 6, "answer_max_number_chars": 32,
                      "answer_max_string_chars": 64, "answer_max_keys": 8}


def test_the_toy_answer_reads_as_json_reads_it():
    assert parse(TOY_ANSWER) == json.loads(TOY_ANSWER)


def test_a_file_is_refused_at_the_first_value_beyond_max_values():
    record = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    n = count_values(json.loads(TOY_ANSWER))
    assert answer_value_limit(record) == n + answers.ANSWER_EXTRA_VALUES * (len(record.queries) + 1)   # exact
    assert parse_answer(TOY_ANSWER, n) == json.loads(TOY_ANSWER)
    with pytest.raises(AnswerParseError, match=f"more than {n - 1} values"):
        parse_answer(TOY_ANSWER, n - 1)
    for bad in (None, 0, -1, 1.5, True):
        with pytest.raises(ValueError):
            parse_answer(TOY_ANSWER, bad)


@pytest.mark.parametrize("data, n", [
    (b'{"format":"x","answers":[{"id":"q","units":[1,[]]}]}', 7),        # value 8, the last, is an array
    (b'{"answers":[{"id":"a"},{}]}', 4),                                 # value 5, the last, is an object
])
def test_the_value_past_the_limit_may_be_an_array_or_an_object(data, n):
    assert parse_answer(data, n + 10) == json.loads(data) and count_values(json.loads(data)) == n + 1
    parse_answer(data, count_values(json.loads(data)))
    with pytest.raises(AnswerParseError, match=f"more than {n} values"):
        parse_answer(data, n)


@pytest.mark.parametrize("filler", [b"0", b"[]", b'"a"', b"null", b"0.0"])
def test_a_hostile_file_stops_where_an_honest_answer_would_end(filler):
    """A file of short values is refused after max_values of them, wherever the bytes go on."""
    import time
    head = b'{"format":"cwm-answer/1","case":"c_0123456789abcdef","answers":[{"id":"q_1","paths":['
    data = head + b",".join([filler] * (2_000_000 // (len(filler) + 1))) + b"]}]}"
    assert len(data) <= LIMITS["answer_max_bytes"]                     # refused by its values, not its size
    start = time.perf_counter()
    with pytest.raises(AnswerParseError, match="more than 30000 values") as e:
        parse_answer(data, 30_000)
    assert time.perf_counter() - start < 2.0
    assert int(str(e.value).rsplit(" ", 1)[1]) < 30_010 * (len(filler) + 1) + len(head)


def test_panel_answers_read_in_the_compact_layout_only_and_fit_their_case():
    """What the panel writes (answer_bytes, and its command line's one final line feed) reads as the json module reads
    it, whole, within the case's bound; the same answer with any whitespace in it is void."""
    pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "tests"))
    import baseline_world as bw
    from invoera.baselines import entries
    case, _, _ = bw.make(3)
    case = copy.deepcopy(case)
    next(q for q in case["queries"] if q["scenario"] == "continue")["h"] = 28
    record = check_case(case)
    for name in ("T2-share", "T3-ets", "T4-sim"):
        a = entries.answer(name, record, 3)
        compact = answers.answer_bytes(a)
        assert compact == json.dumps(a, separators=(",", ":")).encode()
        for data in (compact, compact + b"\n"):
            assert parse_answer(data, answer_value_limit(record)) == json.loads(data)
            assert parse_answer_file(data, record).void is None
            assert len(data) <= schema.case_answer_bytes(record) == answer_cap(record)
        assert answer_value_limit(record) == count_values(a) + answers.ANSWER_EXTRA_VALUES * (len(record.queries) + 1)
        for text in (json.dumps(a), json.dumps(a, indent=2), json.dumps(a, indent="\t"), compact.decode() + "\n\n",
                     compact.decode() + "\r\n", " " + compact.decode()):
            void = parse_answer_file(text.encode(), record).void          # over the cap first, when it is
            assert void.startswith(("answer: whitespace", f"answer: more than {answer_cap(record)} bytes")), void


def test_answer_cap_is_the_case_bound():
    record = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    assert answers.answer_values(record) == schema.case_values(record) == len(_numbers(json.loads(TOY_ANSWER)))
    assert answer_cap(record) == schema.case_answer_bytes(record)
    assert len(TOY_ANSWER) < answer_cap(record) < LIMITS["answer_max_bytes"]


def test_answer_cap_never_exceeds_answer_max_bytes(monkeypatch):
    record = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    monkeypatch.setattr(answers, "case_answer_bytes", lambda r: 10 ** 7)
    assert answer_cap(record) == LIMITS["answer_max_bytes"]


COUNT = 1e6                          # a count at its longest: repr "1000000.0" (COUNT_CHARS)
FLOAT = -2.2250738585072014e-308     # a float at its longest repr (FLOAT_CHARS; the layout reads one below 0)


def shape(products: int, hours: int, h: int, loss: bool = True, events: int = 6, baskets: bool = True,
          qid: str = "q_{}", extra: list | None = None):
    """A stand-in for a case with the pool's queries (what case_values, case_answer_bytes and answer_cap read)."""
    qs = []
    if hours:
        qs.append({"scenario": "remove", "hours": list(range(hours)), "n": 100})
    qs.append({"scenario": "continue", "h": h, "n": 100})
    if loss:
        qs.append({"scenario": "state_loss", "n": 100})
    qs += [{"scenario": "event"} for _ in range(events)] + (extra or [])
    for i, q in enumerate(qs):
        q["id"] = qid.format(i)
    return SimpleNamespace(products=[f"p{i}" for i in range(products)], queries=qs, has_baskets=baskets,
                           case={"case": "c_0123456789abcdef"})


def worst_answer(record) -> dict:
    """The record's complete answer with every count at COUNT and every other number at FLOAT: with answer_bytes and
    one final line feed, the longest file the reader accepts for its case."""
    n_p, out = len(record.products), []
    for q in record.queries:
        n, sc, e = q.get("n") or 0, q["scenario"], {"id": q["id"]}
        if sc == "no_stockout":
            e["paths"] = [[COUNT] * len(q["hours"]) for _ in range(n)]
        elif sc == "remove":
            e["units"] = [[[COUNT] * len(q["hours"]) for _ in range(n_p - 1)] for _ in range(n)]
            if record.has_baskets:
                e["lost"] = [FLOAT] * n
        elif sc == "continue":
            e["units"] = [[[COUNT] * q["h"] for _ in range(n_p)] for _ in range(n)]
            e["cost"] = [[FLOAT] * q["h"] for _ in range(n)]
        elif sc == "state_loss":
            e["loss"] = [[COUNT] * n_p for _ in range(n)]
        else:
            e["prob"] = FLOAT
        out.append(e)
    return {"format": "cwm-answer/1", "case": record.case["case"], "answers": out}


def test_the_longest_numbers_are_the_widths_the_bound_counts():
    import random
    import struct
    assert len(repr(COUNT)) == schema.COUNT_CHARS and len(str(int(COUNT))) < schema.COUNT_CHARS
    assert len(repr(FLOAT)) == schema.FLOAT_CHARS
    rng = random.Random(7)
    for _ in range(200_000):         # floats of either sign drawn over every exponent: none has a longer repr
        x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        assert x != x or x == float("inf") or len(repr(x)) <= schema.FLOAT_CHARS
    assert max(len(repr(float(c))) for c in range(0, int(schema.VALUE_CAP) + 1, 997)) <= schema.COUNT_CHARS


@pytest.mark.parametrize("args", [(40, 16, 28), (44, 16, 28), (12, 7, 1), (2, 1, 1), (1, 3, 7), (5, 0, 7),
                                  (3, 2, 1, False, 0, False), (7, 4, 28, True, 2, True, "a-much-longer-id-{}"),
                                  (3, 1, 1, True, 1, False, "q_{}", [{"scenario": "no_stockout", "hours": [9, 10],
                                                                       "n": 100}])])
def test_case_answer_bytes_is_the_longest_answer_the_reader_accepts_exactly(args):
    record = shape(*args)
    data = answers.answer_bytes(worst_answer(record)) + b"\n"
    assert len(data) == schema.case_answer_bytes(record)
    assert len(data) <= answer_cap(record)
    parsed = parse_answer(data, answer_value_limit(record))
    assert parsed == json.loads(data)
    answers._check_layout(parsed, record)                 # the layout parse_answer_file holds it to


def test_the_worst_answer_at_answer_values_max_fits_answer_max_bytes():
    """The sizing in invoera.schema: the pool's largest case, and the same shape at ANSWER_VALUES_MAX, with every
    number at its longest, written as answer_bytes writes it."""
    assert LIMITS["answer_max_bytes"] == schema.ANSWER_BYTES_MAX == 2 * 1024 * 1024
    largest, at_limit, over = shape(40, 16, 28), shape(44, 16, 28), shape(45, 16, 28)
    assert schema.case_values(largest) == 181_306 and schema.case_answer_bytes(largest) == 1_873_522
    assert schema.case_values(over) > schema.ANSWER_VALUES_MAX >= schema.case_values(at_limit) == 199_306
    data = answers.answer_bytes(worst_answer(at_limit)) + b"\n"
    assert len(data) == schema.case_answer_bytes(at_limit) == 2_055_122 <= LIMITS["answer_max_bytes"]
    assert answer_cap(at_limit) == 2_055_122
    parsed = parse_answer(data, answer_value_limit(at_limit))
    assert parsed == json.loads(data)
    answers._check_layout(parsed, at_limit)
    short = shape(999, 1, 1, False)          # rows of one number: more bytes per number than the pool's
    assert schema.case_values(short) <= schema.ANSWER_VALUES_MAX
    assert schema.case_answer_bytes(short) == 2_402_400 > schema.ANSWER_BYTES_MAX


def test_the_bound_counts_each_id_at_its_length():
    """Ids at the reader's longest (64 characters) on many queries: still the longest accepted file, to the byte."""
    record = shape(3, 2, 1, extra=[{"scenario": "event"} for _ in range(300)], qid="q" * 61 + "{:03d}")
    data = answers.answer_bytes(worst_answer(record)) + b"\n"
    assert len(data) == schema.case_answer_bytes(record) == answer_cap(record) < LIMITS["answer_max_bytes"]
    short = shape(3, 2, 1, extra=[{"scenario": "event"} for _ in range(300)], qid="q{:03d}")
    assert schema.case_answer_bytes(record) - schema.case_answer_bytes(short) == 60 * len(record.queries)


def _toy_record():
    return load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")


def test_the_longest_answer_the_reader_accepts_is_case_answer_bytes():
    """On a real case through parse_answer_file: the longest answer it reads whole is exactly case_answer_bytes (the
    answer cap), and each way to write it one step longer is void (a longer number, a value more, a key more, a byte of
    whitespace, a second line feed)."""
    record = _toy_record()
    worst = worst_answer(record)
    data = answers.answer_bytes(worst) + b"\n"
    assert len(data) == schema.case_answer_bytes(record) == answer_cap(record)
    assert parse_answer_file(data, record).void is None
    longer = {}
    w = copy.deepcopy(worst)
    w["answers"][0]["paths"][0][0] = 10.0 ** 9                       # "1000000000.0": a count of 12 characters
    longer["a longer count"] = w
    w = copy.deepcopy(worst)
    w["answers"][0]["paths"][0][0] = 1000000000                      # a whole count of 10 digits
    longer["a count of 10 digits"] = w
    w = copy.deepcopy(worst)
    cost = next(e for e in w["answers"] if "cost" in e)
    cost["cost"][0][0] = 10 ** 24                                    # an integer of 25 digits
    longer["a number of 25 characters"] = w
    w = copy.deepcopy(worst)
    w["answers"][0]["paths"][0].append(COUNT)
    longer["a value more in a row"] = w
    w = copy.deepcopy(worst)
    w["answers"][0]["paths"].append(w["answers"][0]["paths"][0])
    longer["a path more"] = w
    w = copy.deepcopy(worst)
    next(e for e in w["answers"] if "prob" in e)["paths"] = [[0]]
    longer["a key the scenario does not use"] = w
    w = copy.deepcopy(worst)
    w["answers"].append({"id": "q_99", "prob": 0.5})
    longer["an entry for no query"] = w
    for name, obj in longer.items():
        got = parse_answer_file(answers.answer_bytes(obj), record).void
        assert got is not None and "answer: " in got, name
    for extra in (b"\n", b" ", b"\r"):
        assert parse_answer_file(data + extra, record).void is not None
    assert parse_answer_file(data + b"\n", record).void == f"answer: more than {len(data)} bytes for this case"
    spaced = TOY_ANSWER.replace(b",", b", ", 1)
    assert parse_answer_file(spaced, record).void.startswith("answer: whitespace")


LAYOUT = {   # what the layout voids, written as answer_bytes writes it: (where, the value put there)
    "a count not whole": ("q_7", "paths", 1.5),
    "a bool in a row": ("q_7", "paths", True),
    "a string in a row": ("q_7", "paths", "1"),
    "null in a row": ("q_7", "paths", None),
    "a row where a number goes": ("q_7", "paths", [1]),
    "a count of 10 characters, a float": ("q_7", "paths", 1e7),         # "10000000.0"
    "a count of 10 digits": ("q_7", "paths", 10 ** 9),
    "a cost of 25 digits": ("q_1", "cost", 10 ** 24),
}


@pytest.mark.parametrize("name", list(LAYOUT))
def test_the_layout_voids_the_case(name):
    record = _toy_record()
    toy = json.loads(TOY_ANSWER)
    qid, key, x = LAYOUT[name]
    entry = next(e for e in toy["answers"] if e["id"] == qid)
    entry[key][0][0] = x
    data = answers.answer_bytes(toy)
    assert len(data) < answer_cap(record) // 2                  # far below its cap: only the layout can void it
    got = parse_answer_file(data, record)
    assert got.void == (f"answer: {key} of {qid} is not of its shape, or holds something other than numbers of the "
                        f"length allowed ({schema.COUNT_CHARS} characters for a whole count, {schema.FLOAT_CHARS} for "
                        "any other)")


def _row_longer(t):
    t["answers"][0]["paths"][0].append(1)


def _row_shorter(t):
    t["answers"][0]["paths"][0].pop()


def _path_more(t):
    t["answers"][0]["paths"].append(t["answers"][0]["paths"][0])


def _path_fewer(t):
    t["answers"][0]["paths"].pop()


def _number_for_a_row(t):
    t["answers"][0]["paths"][0] = 1


def _unknown_entry(t):
    t["answers"].append({"id": "q_99", "prob": 0.5})


def _unused_key(t):
    next(e for e in t["answers"] if "prob" in e)["paths"] = [[0]]


SHAPES = {   # on a file far below its cap, so only the layout can void it: (edit, the reason given)
    "a row a value longer": (_row_longer, "paths of q_7 is not of its shape"),
    "a row a value shorter": (_row_shorter, "paths of q_7 is not of its shape"),
    "a path more": (_path_more, "paths of q_7 is not of its shape"),
    "a path fewer": (_path_fewer, "paths of q_7 is not of its shape"),
    "a number where a row goes": (_number_for_a_row, "paths of q_7 is not of its shape"),
    "an entry for no query of the case": (_unknown_entry, "an entry for q_99, which is not a query of this case"),
    "a key its scenario does not use": (_unused_key, "the key paths in the entry for q_3, which its scenario does not "
                                                     "use"),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_an_answer_not_of_its_cases_shapes_is_void(name):
    record = _toy_record()
    toy = json.loads(TOY_ANSWER)
    edit, reason = SHAPES[name]
    edit(toy)
    data = answers.answer_bytes(toy)
    assert len(data) < answer_cap(record) // 2
    assert parse_answer_file(data, record).void.startswith("answer: " + reason)


@pytest.mark.parametrize("value", [-1, 2 * 10 ** 6, -1.0, 2e6])
def test_a_number_out_of_range_still_marks_only_its_query(value):
    record = _toy_record()
    toy = json.loads(TOY_ANSWER)
    next(e for e in toy["answers"] if e["id"] == "q_7")["paths"][0][0] = value
    got = parse_answer_file(answers.answer_bytes(toy), record)
    assert got.void is None
    from invoera.answers import entries_for
    assert [q for q, a in entries_for(got, record).items() if a is None] == ["q_7"]


@pytest.mark.parametrize("text, ok", [("q" * 64, True), ("q" * 65, False), ("A-z_0.9/:", True), ("q 1", False),
                                      ('q"1', False), ("q\\1", False), ("q_\u00e9", False), ("q\n", False), ("", True)])
def test_readable_string_is_what_the_reader_reads(text, ok):
    assert answers.readable_string(text) is ok
    data = value(b'"' + text.encode() + b'"')
    if ok:
        assert parse(data)["answers"][0]["prob"] == text
    else:
        with pytest.raises(AnswerParseError):
            parse(data)


def test_readable_string_takes_only_a_str():
    for x in (None, 1, b"q_1", ["q_1"]):
        assert answers.readable_string(x) is False


def _toy_case():
    return json.loads((ROOT / "invoera" / "schema" / "toy_case_1.json").read_text())


@pytest.mark.parametrize("qid, ok", [("q" * 64, True), ("q" * 65, False), ("q 1", False), ("q_\u00e9", False),
                                     ("q+1", False)])
def test_check_case_refuses_a_query_id_an_answer_cannot_hold(qid, ok):
    case = _toy_case()
    case["queries"][0]["id"] = qid
    if ok:
        assert check_case(case).queries[0]["id"] == qid
    else:
        with pytest.raises(CaseError, match="queries\\[0\\]: id must be a string an answer file can hold"):
            check_case(case)


@pytest.mark.parametrize("cid, ok", [("c_" + "0" * 62, True), ("c_" + "0" * 63, False), ("c_0 1", False)])
def test_check_case_refuses_a_case_id_an_answer_cannot_hold(monkeypatch, cid, ok):
    """The case id's own format (c_ and 16 hex digits) is narrower than the reader's rule; with it widened, the
    reader's rule still holds."""
    import re
    monkeypatch.setattr(schema, "_CASE_ID", re.compile(r"c_.*"))
    case = _toy_case()
    case["case"] = cid
    if ok:
        check_case(case)
    else:
        with pytest.raises(CaseError, match="case: id must be a string an answer file can hold"):
            check_case(case)


def test_the_id_rule_names_the_readers_limit():
    assert f"at most {LIMITS['answer_max_string_chars']} characters" in schema._ID_RULE


def test_check_case_refuses_a_case_over_either_limit(monkeypatch):
    case = json.loads((ROOT / "invoera" / "schema" / "toy_case_1.json").read_text())
    record = check_case(case)
    values, size = schema.case_values(record), schema.case_answer_bytes(record)
    assert answers.answer_values(record) == values
    monkeypatch.setattr(schema, "ANSWER_VALUES_MAX", values)
    monkeypatch.setattr(schema, "ANSWER_BYTES_MAX", size)
    check_case(case)
    monkeypatch.setattr(schema, "ANSWER_VALUES_MAX", values - 1)
    with pytest.raises(CaseError, match=f"queries: a complete answer would hold {values} numbers, more than "
                                        f"ANSWER_VALUES_MAX \\({values - 1}\\)"):
        check_case(case)
    monkeypatch.setattr(schema, "ANSWER_VALUES_MAX", values)
    monkeypatch.setattr(schema, "ANSWER_BYTES_MAX", size - 1)
    with pytest.raises(CaseError, match=f"queries: a complete answer could take {size} bytes, more than "
                                        f"ANSWER_BYTES_MAX \\({size - 1}\\)"):
        check_case(case)


def _numbers(x):
    if isinstance(x, dict):
        return [n for k, v in x.items() if k not in ("id", "format", "case") for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    return [x]


GOOD = [(b"0", 0), (b"1", 1), (b"-7", -7), (b"0.25", 0.25), (b"-0.0", -0.0), (b"0.0", 0.0), (b"1e-05", 1e-05),
        (b"0.001", 0.001), (b"1e+16", 1e16), (b"2.2250738585072014e-308", 2.2250738585072014e-308),
        (b"1.7976931348623157e+308", 1.7976931348623157e308),
        (b"12345678901234567890123456789012", 12345678901234567890123456789012), (b"true", True), (b"null", None)]


@pytest.mark.parametrize("text, expected", GOOD)
def test_numbers_and_words_that_are_read(text, expected):
    got = parse(value(text))["answers"][0]["prob"]
    assert got == expected and type(got) is type(expected)


BAD = {
    "NaN": value(b"NaN"), "Infinity": value(b"Infinity"), "-Infinity": value(b"-Infinity"),
    "1e400 (rounds to inf)": value(b"1e400"), "1e-400 (rounds to 0)": value(b"1e-400"),
    "4.9e-324 (subnormal)": value(b"4.9e-324"), "33-digit number": value(b"1" * 33),
    "5000-digit number": value(b"7" * 5000), "a number run of a million digits": value(b"9" * 1_000_000),
    "leading zero": value(b"01"), "plus sign": value(b"+1"), "bare fraction": value(b".5"),
    "trailing dot": value(b"1."), "hex": value(b"0x10"), "escape in a string": value(b'"\\u0041"'),
    "quote-free word": value(b"yes"), "non-ASCII byte": value(b'"\xc3\xa9"'),
    "BOM": b"\xef\xbb\xbf" + value(b"1"), "NUL byte": value(b"1\x00"), "form feed": value(b"1\x0c"),
    "string with a space": value(b'"a b"'), "65-character string": value(b'"' + b"a" * 65 + b'"'),
    "duplicate key": b'{"format":"cwm-answer/1","format":"cwm-answer/1"}',
    "unknown top key": b'{"format":"cwm-answer/1","extra":1}',
    "unknown entry key": HEAD + b'0.5,"note":"x"' + TAIL,
    "9 keys in one object": b'{"answers":[{' + b",".join(b'"k%d":1' % i for i in range(9)) + b"}]}",
    "depth 7": b'{"answers":[{"units":[[[[1]]]]}]}',
    "a million open brackets": b'{"answers":' + b"[" * 1_000_000,
    "top-level array": b"[]", "top-level number": b"1", "empty": b"", "whitespace only": b" \n",
    "trailing comma": b'{"format":"cwm-answer/1",}', "trailing bytes": value(b"1") + b"x",
    "-0 (an integer)": value(b"-0"), "0.000 (written 0.0)": value(b"0.000"), "0e5 (written 0.0)": value(b"0e5"),
    "1e-3 (written 0.001)": value(b"1e-3"), "1e308 without its + (written 1e+308)": value(b"1e308"),
    "100000.0 written 1e5": value(b"1e5"), "a trailing zero": value(b"0.50"), "a capital E": value(b"1E+16"),
    "1.0 written 1.00": value(b"1.00"), "a space before a value": HEAD + b" 1" + TAIL,
    "a space after a comma": b'{"format":"cwm-answer/1", "case":"c_0123456789abcdef"}',
    "a tab": b'{"format":\t"x"}', "a line feed inside": b'{"format":"x",\n"case":"c"}',
    "two final line feeds": value(b"1") + b"\n\n", "a final carriage return": value(b"1") + b"\r\n",
    "a space at the end": value(b"1") + b" ", "a line feed first": b"\n" + value(b"1"),
    "a second object": value(b"1") + b"{}", "missing colon": b'{"format" "x"}', "unclosed": b'{"format":"x"',
    "closing the wrong bracket": b'{"answers":[}', "key without value": b'{"format":}',
    "an array closed by a brace": b'{"answers":[1}}', "an object closed by a bracket": b'{"format":"x"]',
    "a comma first in an array": b'{"answers":[,1]}', "two commas": b'{"answers":[1,,2]}',
    "a comma first in an object": b'{,"format":"x"}', "a colon in an array": b'{"answers":[1:2]}',
    "a second colon": b'{"format"::"x"}', "a key where a value goes": b'{"format":"x" "case"}',
    "over answer_max_bytes": value(b"1" + b" " * (2 * 1024 * 1024)),
    "an object inside an entry's value": b'{"answers":[{"units":{"k":1}}]}',
    "an object as the format": b'{"format":{}}', "an object in an array in answers": b'{"answers":[[{}]]}',
    "an object in an entry's array": b'{"answers":[{"units":[{}]}]}', "an array as an entry": b'{"answers":[[]]}',
    "a top key in an entry": b'{"answers":[{"format":"x"}]}', "an entry key at the top": b'{"id":"q_1"}',
    "an object in the format's array": b'{"format":[{"id":"x"}]}', "an object in the case's array": b'{"case":[{}]}',
}


@pytest.mark.parametrize("name", list(BAD))
def test_refused(name):
    with pytest.raises(AnswerParseError):
        parse(BAD[name])


def _keys(n, width=2):
    return b"{" + b",".join(b'"k%0*d":1' % (width, i) for i in range(n)) + b"}"


# Each limit at its edge: the value at the limit passes the limit (and is read, or refused only by another rule),
# one more is refused by the limit.
EDGES = {
    "answer_max_string_chars (key)": (b'{"answers":[{"' + b"k" * 64 + b'":1}]}', "unknown key",
                                      b'{"answers":[{"' + b"k" * 65 + b'":1}]}', "longer than 64"),
    "answer_max_string_chars (value)": (value(b'"' + b"a" * 64 + b'"'), None, value(b'"' + b"a" * 65 + b'"'),
                                        "longer than 64"),
    "answer_max_number_chars": (value(b"1" * 32), None, value(b"1" * 33), "longer than 32"),
    "answer_max_depth": (b'{"answers":[{"units":[[[1]]]}]}', None, b'{"answers":[{"units":[[[[1]]]]}]}',
                         "deeper than 6"),
    "answer_max_bytes": (value(b"1" + b" " * (2 * 1024 * 1024 - len(value(b"1")))), "whitespace",
                         value(b"1" + b" " * (2 * 1024 * 1024 - len(value(b"1")) + 1)), "more than 2097152 bytes"),
}


@pytest.mark.parametrize("name", list(EDGES))
def test_each_limit_at_its_edge(name):
    ok, ok_refusal, bad, message = EDGES[name]
    if ok_refusal is None:
        parse(ok)
    else:
        with pytest.raises(AnswerParseError, match=ok_refusal):
            parse(ok)
    with pytest.raises(AnswerParseError, match=message):
        parse(bad)


def test_the_closed_key_sets_fit_answer_max_keys():
    """No object can hold more keys than its closed set (a key repeats or is unknown first), so the sets are what
    keep every object within answer_max_keys."""
    assert max(len(answers.TOP_KEYS), len(answers.ENTRY_KEYS)) <= LIMITS["answer_max_keys"]
    with pytest.raises(AnswerParseError, match="unknown key k"):
        parse(b'{"answers":[{' + b",".join(b'"%s":1' % k.encode() for k in sorted(answers.ENTRY_KEYS))
              + b',"k":1}]}')


def test_a_refusal_is_an_answer_error_with_one_printable_line():
    for name, data in BAD.items():
        try:
            parse(data)
        except AnswerError as e:
            assert printable(str(e)) and len(str(e)) < 200, name


def test_not_bytes_is_refused():
    with pytest.raises(AnswerParseError):
        parse("{}")


CORPUS = [TOY_ANSWER] + list(BAD.values())[:-2] + [value(text) for text, _ in GOOD]

PROBE = """
import hashlib, json, sys
sys.path.insert(0, {root!r})
from invoera.answers import parse_answer, AnswerParseError
{setup}
corpus = json.load(open({corpus!r}))
out = []
for hexdata in corpus:
    try:
        out.append(repr(parse_answer(bytes.fromhex(hexdata), 10 ** 9)))
    except AnswerParseError as e:
        out.append("refused: " + str(e))
print(hashlib.sha256("\\n".join(out).encode()).hexdigest())
"""


def _digest(tmp_path, args, setup=""):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([d.hex() for d in CORPUS]))
    script = PROBE.format(root=str(ROOT), setup=setup, corpus=str(corpus))
    out = subprocess.run([sys.executable, *args, "-c", script], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_the_same_result_under_any_interpreter_setting(tmp_path):
    """-X int_max_str_digits (its lowest, 640, and off), -X dev, -O, a tiny recursion limit, a hash seed: one
    digest of what every file of the corpus parses to or why it is refused."""
    base = _digest(tmp_path, [])
    assert _digest(tmp_path, ["-X", "int_max_str_digits=640"]) == base
    assert _digest(tmp_path, ["-X", "int_max_str_digits=0"]) == base
    assert _digest(tmp_path, ["-X", "dev", "-O"]) == base
    assert _digest(tmp_path, [], "sys.setrecursionlimit(40)") == base


def test_no_recursion_by_construction():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(answers))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    calls = {fn.name: {c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
             for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)}
    for name, called in calls.items():
        assert name not in called, name                                  # no function calls itself
    for callee in calls["parse_answer"] & defined:
        assert "parse_answer" not in calls[callee], callee               # nor does parse_answer through another
    assert "json" not in {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                          for a in n.names} | {getattr(n, "module", None) for n in ast.walk(tree)}


# safe_text: one function for every miner string; a test per output stream.

NASTY = "\x1b[31mred\x1b[0m\nINFO forged line\r\x00‮evil\\x41" + "A" * 5000


def test_safe_text_is_printable_short_and_unambiguous():
    out = safe_text(NASTY)
    assert printable(out) and len(out) <= 120 and out.endswith("...")
    assert "\\x1b" in out and "\\n" in out and "\\u202e" in out and "\\\\x41" in out
    assert safe_text(b"\xff\x1b") == "\\xff\\x1b"
    assert safe_text(10 ** 5000).startswith("<an integer of")
    assert safe_text("plain") == "plain"
    assert safe_text("a\\b\x7f~ ") == "a\\\\b\\x7f~ "      # backslash doubled, DEL escaped, tilde and space kept
    assert printable(safe_text(object()))


def test_stream_error_message_of_the_answer_reader(caplog):
    """The scenario reader's refusal names the miner's case id: escaped and cut. (Such a case id cannot be written
    in an answer file's grammar, so the private reader is tested directly: its dict reaches no scorer.)"""
    record = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    for bad in ({"format": "cwm-answer/1", "case": NASTY, "answers": []},
                {"format": "cwm-answer/1", "case": record.case["case"],
                 "answers": [{"id": NASTY, "prob": 1}, {"id": NASTY, "prob": 1}]}):
        with pytest.raises(AnswerError) as e:
            _read_answer(bad, record)
        assert printable(str(e.value)) and len(str(e.value)) < 200
