"""python -m invoera.scorecheck: per-track scaled losses and skill against R0 and the panel's bar, on the toy cases.
The right numbers are worked out here from the definitions (closed forms), not read back from the command."""
import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

from invoera import schema, scorecheck
from invoera.answers import parse_answer_file
from invoera.schema import check_case, check_truth, load_case
from parsed_answer import parsed

HERE = Path(schema.__file__).parent
TOY = [HERE / n for n in ("toy_case.json", "toy_answer.json", "toy_truth.json")]
TOY1 = [HERE / n for n in ("toy_case_1.json", "toy_answer_1.json", "toy_truth_1.json")]
W = {"T2": {"units": 0.5, "lost": 0.5}, "T3": {"units": 0.5, "revenue": 0.25, "cost": 0.25},
     "T4": {"loss": 0.5, "brier": 0.25, "log": 0.25}, "T1": {"crps": 1.0}}


def triple(paths):
    return scorecheck.load_triple(*paths)


def answer_of(paths):
    return json.loads(Path(paths[1]).read_text())


def with_answer(paths, answer):
    record, _, truths = triple(paths)
    return [(record, parsed(answer, record), truths)]


def test_the_shipped_toy_files_are_valid():
    for case, answer, truth in (TOY, TOY1):
        record = load_case(case)
        assert set(check_truth(record, json.loads(truth.read_text()))) == {q["id"] for q in record.queries}
        assert scorecheck.unusable(record, parse_answer_file(answer.read_bytes(), record)) == []


# The event parts in closed form. q_3 says 0.4 and its truth's two futures are 1 and 0; q_8 says 0.05 and both
# are 0. Brier: ((0.6^2 + 0.4^2) / 2) + 0.05^2 = 0.2625. Log: (-ln 0.4 - ln 0.6) / 2 - ln 0.95.
def test_c1_event_losses_in_closed_form():
    t4 = scorecheck.score([triple(TOY1)])["T4"]["parts"]
    assert t4["brier"][0] == pytest.approx(0.2625)
    assert t4["log"][0] == pytest.approx((-math.log(0.4) - math.log(0.6)) / 2 - math.log(0.95))


# A track's skill is the weighted sum of its parts' 1 - model / R0 (one warm case: one stratum per track).
def test_c2_skill_is_the_weighted_ratio_of_totals():
    tracks = scorecheck.score([triple(TOY1)])
    assert set(tracks) == {"T1", "T2", "T3", "T4"}
    for track, t in tracks.items():
        want = sum(W[track][k] * (1 - m / r) for k, (m, r) in t["parts"].items())
        assert t["skill"] == pytest.approx(want)


# Constant paths on T1. The fair CRPS of n equal samples c against y is |c - y|; a query's loss is the sum over
# its hours divided by the product's mean units per open hour over the record.
def test_c3_constant_paths_on_t1():
    record, _, truths = triple(TOY)
    answer = copy.deepcopy(answer_of(TOY))
    for e in answer["answers"]:
        e["paths"] = [[1] * len(e["paths"][0])] * 100
    want = 0.0
    for q in record.queries:
        p = q["p"]
        hours = sum(b - a for a, b in record.open.values())
        rate = max(0.25, sum(record.sales[p].values()) / hours)
        want += sum(abs(1 - y) for y in truths[q["id"]]) / rate
    got = scorecheck.score([(record, parsed(answer, record), truths)])["T1"]["parts"]["crps"][0]
    assert got == pytest.approx(want)


# Answers that equal a one-draw truth lose nothing on that part: T2 units and lost, T4 loss score 1.
def test_c4_perfect_answers_where_the_truth_is_one_draw():
    answer = copy.deepcopy(answer_of(TOY1))
    entries = {e["id"]: e for e in answer["answers"]}
    entries["q_5"].update(units=[[[1, 0, 0, 1]]] * 100, lost=[3] * 100)
    entries["q_6"].update(loss=[[1, 2]] * 100)
    tracks = scorecheck.score(with_answer(TOY1, answer))
    assert tracks["T2"]["parts"]["units"][0] == 0 and tracks["T2"]["parts"]["lost"][0] == 0
    assert tracks["T2"]["skill"] == pytest.approx(1)
    assert tracks["T4"]["parts"]["loss"][0] == 0


# No answers at all score twice R0 on every part: skill -1 on every track, and every query is named.
def test_c5_missing_answers_score_minus_one():
    record, _, truths = triple(TOY1)
    empty = {"format": "cwm-answer/1", "case": record.case["case"], "answers": []}
    rep = scorecheck.report([(record, parsed(empty, record), truths)])
    assert all(t["skill"] == pytest.approx(-1) for t in rep["tracks"].values())
    assert sorted(rep["unusable"][record.case["case"]]) == sorted(q["id"] for q in record.queries)


# Skill is a ratio of totals over every case given: the same case twice doubles each total, not the skill;
# toy and toy 1 share their T1 queries and truths, so T1's totals add up.
def test_c6_totals_over_several_cases():
    one, two = scorecheck.score([triple(TOY1)]), scorecheck.score([triple(TOY1), triple(TOY1)])
    for track in one:
        assert two[track]["skill"] == pytest.approx(one[track]["skill"])
        for k, (m, r) in one[track]["parts"].items():
            assert two[track]["parts"][k] == pytest.approx([2 * m, 2 * r])
    both = scorecheck.score([triple(TOY), triple(TOY1)])["T1"]["parts"]["crps"]
    t0, t1 = (scorecheck.score([triple(x)])["T1"]["parts"]["crps"] for x in (TOY, TOY1))
    assert both == pytest.approx([t0[0] + t1[0], t0[1] + t1[1]])


def test_groups_are_cold_or_warm():
    record = check_case(json.loads(TOY1[0].read_text()))
    assert scorecheck.group_of(record) == scorecheck.WARM


# The bar is the best skill of the panel members on each track, each judged on its own track only.
@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="the panel needs numpy")
def test_p1_the_bar_is_the_best_panel_member():
    cases = [triple(TOY1)]
    rep = scorecheck.report(cases, panel=True)
    members, left = scorecheck.panel_candidates()
    for track, t in rep["tracks"].items():
        skills = {name: scorecheck.score([(r, scorecheck.panel_parsed(name, r, scorecheck.panel_seed(r)), y)
                                          for r, _, y in cases])[track]
                  ["skill"] for name in members[track]}
        assert t["bar"] == pytest.approx(max(skills.values())) and skills[t["bar_by"]] == t["bar"]
    if importlib.util.find_spec("lightgbm") is None:
        assert rep["left_out"] == ["B3", "T3-gbt"]
        assert "B3" not in members["T1"] and "T3-gbt" not in members["T3"]


def test_the_panel_seed_is_the_rule_a_miner_can_check():
    # the first 7 hex digits of the case's case_hash, read here from the truth file's case_sha256
    for paths in (TOY, TOY1):
        record = load_case(paths[0])
        assert scorecheck.panel_seed(record) == int(json.loads(paths[2].read_text())["case_sha256"][:7], 16)
    assert scorecheck.panel_seed(load_case(TOY[0])) != scorecheck.panel_seed(load_case(TOY1[0]))


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="the panel needs numpy")
def test_every_panel_member_answers_each_case_with_its_panel_seed(monkeypatch):
    seen, real = [], scorecheck.panel_answer

    def spy(name, record, seed):
        seen.append((name, record.case["case"], seed))
        return real(name, record, seed)
    monkeypatch.setattr(scorecheck, "panel_answer", spy)
    cases = [triple(TOY), triple(TOY1)]
    scorecheck.report(cases, panel=True)
    want = {r.case["case"]: scorecheck.panel_seed(r) for r, _, _ in cases}
    assert seen and all(seed == want[case] for _, case, seed in seen)
    members, _ = scorecheck.panel_candidates()
    assert {name for name, _, _ in seen} == {m for names in members.values() for m in names}


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="the panel needs numpy")
def test_two_runs_give_the_same_bar_to_the_last_digit():
    import os
    import subprocess
    import sys
    cases = [triple(TOY), triple(TOY1)]
    one, two = (scorecheck.report(cases, panel=True)["tracks"] for _ in range(2))
    assert {t: (v["bar"], v["bar_by"]) for t, v in one.items()} == {t: (v["bar"], v["bar_by"]) for t, v in two.items()}
    # and in a fresh interpreter with another hash seed: the JSON floats are exact (repr), so == is to the last digit
    args = [sys.executable, "-m", "invoera.scorecheck", *map(str, TOY + TOY1), "--panel", "--json"]
    root = Path(scorecheck.__file__).resolve().parents[1]
    runs = [json.loads(subprocess.run(args, capture_output=True, text=True, check=True, cwd=root,
                                      env={**os.environ, "PYTHONHASHSEED": h}).stdout)["tracks"] for h in ("1", "2")]
    for run in runs:
        assert {t: (v["bar"], v["bar_by"]) for t, v in run.items()} == {t: (v["bar"], v["bar_by"])
                                                                         for t, v in one.items()}


def test_a_panel_answer_the_validator_voids_is_a_fault_not_a_silent_void(monkeypatch):
    record = triple(TOY)[0]
    monkeypatch.setattr(scorecheck, "panel_answer", lambda name, record, seed: {"format": "x"})
    with pytest.raises(RuntimeError, match=f"panel member X answered case {record.case['case']} with a file the "
                                           "validator voids .*format.*: no bar from it"):
        scorecheck.panel_parsed("X", record, 1)
    whole = json.loads(TOY[1].read_text())
    monkeypatch.setattr(scorecheck, "panel_answer", lambda name, record, seed: whole)
    assert scorecheck.panel_parsed("X", record, 1).void is None


def test_a_bar_with_a_panel_member_missing_is_refused_unless_allowed(monkeypatch):
    calls = []
    monkeypatch.setattr(scorecheck, "panel_candidates", lambda: ({"T4": ["X"]}, ["B3", "T3-gbt"]))
    answer = json.loads(TOY[1].read_text())                 # a whole answer to the case: a void one is a fault
    monkeypatch.setattr(scorecheck, "panel_answer", lambda name, record, seed: calls.append(name) or answer)
    monkeypatch.setattr(scorecheck, "score", lambda answered: {"T4": {"skill": 0.25}})
    with pytest.raises(RuntimeError, match="cannot run B3, T3-gbt here"):
        scorecheck.bars([triple(TOY)], ["T4"])
    assert calls == []  # refused before any member answers
    assert scorecheck.bars([triple(TOY)], ["T4"], allow_missing=True) == {"T4": (0.25, "X")}


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="the panel needs numpy")
def test_the_command_prints_skill_against_the_bar(capsys):
    assert scorecheck.main([str(p) for p in TOY1] + ["--panel"]) == 0
    out = capsys.readouterr().out
    assert out.count("against bar") == 4 and "T2    skill" in out
    if importlib.util.find_spec("lightgbm") is None:
        # the tracks that lost a member say so on a line of their own, right under their bar
        lines = out.splitlines()
        marked = [lines[i - 1].split()[0] for i, line in enumerate(lines) if "panel incomplete" in line]
        assert marked == ["T1", "T3"] and all("against bar" in lines[i - 1] for i, line in enumerate(lines)
                                               if "panel incomplete" in line)
        assert "T1    panel incomplete: this bar is without B3, so the full panel's bar may be higher" in lines


def test_the_tracks_that_lost_a_member(monkeypatch):
    from invoera.baselines import entries
    monkeypatch.setattr(scorecheck, "panel_candidates", lambda: (
        {"T1": ["C", "B1", "B2"], "T2": list(entries.TRACK_ENTRIES["T2"]), "T3": ["T3-snaive", "T3-ets", "T3-stock"],
         "T4": list(entries.TRACK_ENTRIES["T4"])}, ["B3", "T3-gbt"]))
    left = scorecheck.panel_left_by_track()
    assert left["T1"] == ["B3"] and "T2" not in left and "T4" not in left
    assert left["T3"] == ["T3-gbt"]


def test_the_command_reports_json_and_refuses_bad_files(capsys, tmp_path):
    assert scorecheck.main([str(p) for p in TOY] + ["--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["tracks"]["T1"]["skill"] == pytest.approx(scorecheck.score([triple(TOY)])["T1"]["skill"])
    bad = tmp_path / "truth.json"
    bad.write_text(json.dumps(dict(json.loads(TOY[2].read_text()), case_sha256="ab" * 32)))
    assert scorecheck.main([str(TOY[0]), str(TOY[1]), str(bad)]) == 1
    out = capsys.readouterr().out.strip()
    assert "\n" not in out and "case_sha256 is not the hash of this case" in out
    with pytest.raises(SystemExit):
        scorecheck.main([str(TOY[0]), str(TOY[1])])
    with pytest.raises(SystemExit):  # the panel's seed is the rule's, never an option
        scorecheck.main([str(p) for p in TOY] + ["--seed", "3"])
