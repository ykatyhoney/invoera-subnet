"""Tests for the event format cwm-events/0 and the answer format cwm-answer/0 (invoera/schema); /1 is in test_cwm_v1.py."""
import json
from pathlib import Path

import pytest

from invoera import schema
from invoera.answers import answer_bytes
from invoera.schema import AnswerError, CaseError, _read_answer, check_case, load_answer, load_case
from parsed_answer import parsed
from invoera.schema.__main__ import main

TOY = Path(schema.__file__).with_name("toy_case.json")


def toy():
    return json.loads(TOY.read_text())


def test_toy_case_is_valid():
    record = load_case(TOY)
    assert record.days == 14 and record.products == ["p_e071", "p_3a9f"]
    assert sorted(record.open) == [d for d in range(14) if d not in (3, 10)]  # closed on Sundays
    assert [q["hours"] for q in record.queries] == [[9, 10, 11, 12, 13], [10, 11, 12, 13], [8, 9, 10, 11, 12, 13]]


def test_readers_ignore_unknown_kinds_and_fields():
    case = toy()
    case["events"].insert(3, {"k": "purchase", "t": 8, "b": "x"})
    case["events"][1]["b"] = "basket"
    case["note"] = "later field"
    check_case(case)


def find(case, **match):
    return next(i for i, e in enumerate(case["events"]) if all(e.get(k) == v for k, v in match.items()))


def edit(fn):
    case = toy()
    fn(case)
    return case


BROKEN = [
    (lambda c: c.update(format="cwm-events/2"), "format must be 'cwm-events/0' or 'cwm-events/1'"),
    (lambda c: c.update(case="c_XYZ"), "case id must be c_ and 16 hex digits"),
    (lambda c: c["calendar"].update(weekday0=7), "weekday0 must be an integer from 0 to 6"),
    (lambda c: c["recorded"].remove("price"), "must list open, sale and price"),
    (lambda c: c["recorded"].remove("count"), "kind 'count' is not listed in recorded"),
    (lambda c: c["products"][0].update(unit="kg"), "unit must be 'each'"),
    (lambda c: c["products"].append({"p": "p_e071", "unit": "each"}), "product p_e071 is listed twice"),
    (lambda c: c["events"].insert(2, c["events"].pop(4)), "events are not in order"),
    (lambda c: c["events"][find(c, k="sale")].update(t=7), "sale at t=7 is outside the open hours of day 0"),
    (lambda c: c["events"][find(c, k="sale", t=8)].update(q=True), "q must be an integer of at least 1"),
    (lambda c: c["events"][find(c, k="sale", t=8)].pop("k"), "k must be a string"),
    (lambda c: c["events"][find(c, k="count", t=8)].update(p="p_ffff"), "product 'p_ffff' is not in products"),
    (lambda c: c["events"].insert(find(c, k="count", t=8), dict(c["events"][find(c, k="count", t=8)])),
     "duplicate count record for p_3a9f at t=8"),
    (lambda c: c["events"].insert(find(c, k="open", d=1),
                                  {"k": "sale", "t": 20, "p": "p_3a9f", "q": 1, "v": 350}),
     "sale at t=20 is outside the open hours of day 0"),
    (lambda c: c["events"].insert(find(c, k="open", d=1), {"k": "avail", "t": 13, "p": "p_3a9f", "v": 1}),
     "avail of p_3a9f at t=13 does not change it"),
    (lambda c: c["events"].pop(find(c, k="avail", p="p_e071")),
     "p_e071 needs its first avail record at the first open slot t=8"),
    (lambda c: c["events"].insert(find(c, k="open", d=1), {"k": "avail", "t": 13, "p": "p_3a9f", "v": 0}),
     "sale of p_3a9f at t=13 while it is not on sale"),
    (lambda c: c["events"].insert(find(c, k="open", d=1), {"k": "open", "d": 0, "from": 8, "to": 14}),
     "day 0 has two open records"),
    (lambda c: c["queries"][0].update(hours=[8, 9, 10, 11, 12, 13]), "hours must be [9, 10, 11, 12, 13]"),
    (lambda c: c["queries"][0].update(n=20), "n must be 100"),
    (lambda c: c["queries"][0].update(d=14), "d must be an integer from 0 to 13"),
    (lambda c: c["queries"][0].update(d=10), "day 10 is closed"),
    (lambda c: c["queries"][1].update(d=0), "p_3a9f sold in the last 2 open hours of day 0"),
    (lambda c: c["queries"][1].update(id="q_7"), "query id 'q_7' is used twice"),
    (lambda c: c["queries"][0].update(scenario="promotion"), "unknown scenario 'promotion'"),
]


@pytest.mark.parametrize("mutate, message", BROKEN)
def test_broken_cases_are_refused_with_one_line(mutate, message):
    with pytest.raises(CaseError) as info:
        check_case(edit(mutate))
    assert message in str(info.value)
    assert "\n" not in str(info.value)


def test_a_query_day_is_older_than_two_weeks():
    case = toy()
    case["calendar"]["days"] = 30
    with pytest.raises(CaseError, match="d must be an integer from 16 to 29"):
        check_case(case)


def test_second_query_on_the_same_product_day():
    case = toy()
    case["queries"].append(dict(case["queries"][2], id="q_9"))
    with pytest.raises(CaseError, match="a second query on p_3a9f day 8"):
        check_case(case)


def test_unreadable_case_file(tmp_path):
    bad = tmp_path / "case.json"
    bad.write_text('{"format": "cwm-events/0",')
    with pytest.raises(CaseError, match="^case: cannot read") as info:
        load_case(bad)
    assert "\n" not in str(info.value)


def answer(paths_by_id, case_id="c_5d0c47e21a9b3f86"):
    return {"format": "cwm-answer/0", "case": case_id,
            "answers": [{"id": qid, "paths": paths} for qid, paths in paths_by_id.items()]}


def good_paths(n_hours):
    return [[1.0] * n_hours for _ in range(100)]


def test_read_answer_marks_each_malformed_query():
    """The scenario reader (private: its dict reaches no scorer), on values an answer file cannot hold (NaN) too."""
    record = check_case(toy())
    nan = good_paths(6)
    nan[3][2] = float("nan")
    got = _read_answer(answer({"q_7": good_paths(5), "q_2": good_paths(3), "q_4": nan, "q_x": []}), record)
    assert got["q_7"] == good_paths(5) and got["q_2"] is None and got["q_4"] is None
    assert set(got) == {"q_7", "q_2", "q_4"}  # unknown ids are ignored, a missing one is None

    for bad in ([[-1.0] * 5] * 100, [[1e6 + 1] * 5] * 100, [[True] * 5] * 100, good_paths(5)[:99], "x"):
        assert _read_answer(answer({"q_7": bad}), record)["q_7"] is None
    assert _read_answer(answer({"q_7": [[0, 1e6, 2, 3, 4]] * 100}), record)["q_7"] is not None


@pytest.mark.parametrize("bad, message", [
    ({"format": "cwm-answer/2"}, "format must be 'cwm-answer/0' or 'cwm-answer/1'"),
    (answer({}, case_id="c_0000000000000000"), "case must be 'c_5d0c47e21a9b3f86'"),
    ({"format": "cwm-answer/0", "case": "c_5d0c47e21a9b3f86", "answers": [{"paths": []}]}, "string id"),
    ({"format": "cwm-answer/0", "case": "c_5d0c47e21a9b3f86",
      "answers": [{"id": "q_7", "paths": []}, {"id": "q_7", "paths": []}]}, "answered twice"),
])
def test_answers_that_void_the_case(bad, message):
    with pytest.raises(AnswerError, match=message):
        _read_answer(bad, check_case(toy()))
    got = parsed(bad, check_case(toy()))                  # from bytes: a void object with the reason, never a raise
    assert got.void is not None and message in got.void and got.sha256 is not None


def test_unparseable_answer_file_voids_the_case(tmp_path):
    bad = tmp_path / "answer.json"
    bad.write_text("not json")
    assert load_answer(bad, check_case(toy())).void == "answer: unexpected bytes at byte 0"
    with pytest.raises(AnswerError, match="cannot read"):
        load_answer(tmp_path / "missing.json", check_case(toy()))


def test_command_line(tmp_path, capsys):
    assert main([str(TOY)]) == 0
    good = tmp_path / "answer.json"
    good.write_bytes(answer_bytes(answer({"q_7": good_paths(5), "q_2": good_paths(4), "q_4": good_paths(6)})))
    assert main([str(TOY), str(good)]) == 0
    partial = tmp_path / "partial.json"
    partial.write_bytes(answer_bytes(answer({"q_7": good_paths(5)})))
    assert main([str(TOY), str(partial)]) == 1
    broken = tmp_path / "case.json"
    broken.write_text(json.dumps(edit(lambda c: c.update(format="x"))))
    assert main([str(broken)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == ["ok", "ok", "answer: malformed for q_2, q_4", "case: format must be 'cwm-events/0' or 'cwm-events/1', got 'x'"]
