"""Tests for cwm-events/1, cwm-answer/1, cwm-truth/1 and their scores. Expected values are exact,
or exact up to float rounding where a square root is taken."""
import copy
import json
import math
import random
from fractions import Fraction as F
from pathlib import Path

import pytest

from invoera import schema, scores
from invoera.schema import (KINDS_1, CaseError, TruthError, case_hash, cash_threshold, check_case,
                            check_truth, truth_hash)
from invoera.schema.__main__ import main
from invoera.answers import entries_for
from parsed_answer import parsed
from invoera.scores import (Part, block_loss, brier, crps_fair, crps_poisson, energy_fair, log_loss, r0_continue,
                            r0_event, r0_remove, r0_state_loss, remove_identifiable, revenue_paths, score_case,
                            score_parts, skill, totals, track_skill, track_skills, variogram)

TOY0 = Path(schema.__file__).with_name("toy_case.json")
TOY1 = Path(schema.__file__).with_name("toy_case_1.json")
ORDER = {k: i for i, k in enumerate(KINDS_1)}


def toy0():
    return json.loads(TOY0.read_text())


def toy1():
    return json.loads(TOY1.read_text())


def resort(case):
    def key(e):
        return (24 * e["d"], 0, "") if e["k"] == "open" else (e["t"], ORDER[e["k"]], e.get("p", ""))
    case["events"].sort(key=key)
    return case


def find(case, **match):
    return next(i for i, e in enumerate(case["events"]) if all(e.get(k) == v for k, v in match.items()))


def query(case, qid):
    return next(q for q in case["queries"] if q["id"] == qid)


# A /0 case is still valid as /0, valid again as /1, and its T1 scores do not move.

def test_v1_zero_case_unchanged_and_valid_as_one():
    case = toy0()
    truths = {"q_7": [1, 0, 0, 0, 0], "q_2": [2, 1, 1, 0], "q_4": [1, 2, 0, 3, 1, 2]}
    answer = {"format": "cwm-answer/0", "case": case["case"], "answers": [
        {"id": qid, "paths": [[float(v + k % 3) for v in y] for k in range(100)]} for qid, y in truths.items()]}
    record = check_case(case)
    before = score_case(record, parsed(answer, record), truths)
    relabelled = check_case(dict(case, format="cwm-events/1"))
    after = score_case(relabelled, parsed(answer, relabelled), truths)
    assert before == after
    parts = score_parts(relabelled, parsed(dict(answer, format="cwm-answer/1"), relabelled), truths)
    assert [p.part for p in parts] == ["crps"] * 3
    assert sum(p.model for p in parts) == pytest.approx(before[0])
    assert sum(p.reference for p in parts) == pytest.approx(before[1])


def test_zero_case_ignores_the_new_kinds_and_scenarios():
    case = toy0()
    case["events"].insert(3, {"k": "purchase", "t": 8, "p": "nonsense"})
    check_case(case)
    case["queries"].append({"id": "q_9", "scenario": "continue", "h": 7, "n": 100})
    with pytest.raises(CaseError, match="unknown scenario 'continue'"):
        check_case(case)


def test_toy_one_is_valid():
    record = check_case(toy1())
    assert record.has_baskets and record.has_plan
    assert record.baskets[1009] == (9, frozenset({"p_e071", "p_3a9f"}))
    assert [q["scenario"] for q in record.queries] == ["no_stockout"] * 3 + ["remove", "continue", "state_loss",
                                                                               "event", "event"]
    # regression values of the rule; its parts are checked on hand cases below (test_cash_threshold_*)
    assert [cash_threshold(record, k) for k in (7, 14, 28)] == [8787, -26838, -147952]
    assert main([str(TOY1)]) == 0


# The scores.

@pytest.mark.parametrize("samples, y, fair", [
    ([3] * 100, 5, 2), ([0, 2], 1, 0), ([0, 2], 5, 3), ([0] * 50 + [2] * 50, 1, F(49, 99)),
    (list(range(100)), 0, F(98, 3)), ([0] + [4] * 99, 4, 0)])
def test_v2_energy_in_one_dimension_is_fair_crps(samples, y, fair):
    assert crps_fair([F(x) for x in samples], y) == fair
    assert energy_fair([(x,) for x in samples], (y,)) == pytest.approx(float(fair), abs=1e-9)


def test_v3_energy_score():
    paths = [(0, 0), (3, 4)]
    assert energy_fair(paths, (0, 0)) == 0
    assert energy_fair(paths, (3, 0)) == 1
    assert energy_fair([(1, 2)] * 2, (4, 6)) == 5  # a point forecast scores its distance
    with pytest.raises(ValueError, match="at least 2"):
        energy_fair([(0, 0)], (0, 0))


def test_v4_v5_variogram_score():
    assert variogram([(0, 4), (0, 0)], (1, 2)) == 0
    assert variogram([(0, 4), (0, 0)], (0, 0)) == 1
    assert variogram([(5,), (7,)], (1,)) == 0
    assert variogram([(0, 1, 4)] * 2, (0, 0, 0)) == pytest.approx(1 + 4 / 2 + 3, abs=1e-12)


def test_plug_in_variogram_has_no_negative_loss():
    # the bias-corrected form would give -1 here: spreading the increments would buy a loss below 0
    assert variogram([(0, 4), (0, 0)], (1, 2)) >= 0


def test_v6_brier_and_log_loss():
    assert brier(0.8, [1]) == pytest.approx(0.04, abs=1e-15)
    assert log_loss(0.8, [1]) == pytest.approx(0.223143551, abs=1e-9)
    assert brier(0, [1]) == 1 and log_loss(0, [1]) == pytest.approx(6.907755279, abs=1e-9)
    assert log_loss(1, [0]) == pytest.approx(6.907755279, abs=1e-9)
    assert brier(F(1, 4), [1, 0, 0, 0]) == F(3, 16)
    assert log_loss(0.25, [1, 0, 0, 0]) == pytest.approx(0.562335145, abs=1e-9)


def test_brier_is_proper_on_exact_frequencies():
    ys = [1] * 3 + [0] * 7
    expected = {q: F(3, 10) * (1 - q) ** 2 + F(7, 10) * q ** 2 for q in (F(1, 10), F(3, 10), F(1, 2))}
    assert {q: brier(q, ys) for q in expected} == expected
    assert min(expected, key=expected.get) == F(3, 10)


def test_v7_mean_over_truth_draws():
    assert block_loss([[[0]], [[2]]], [[[1]], [[5]]], 0) == 1.5
    assert block_loss([[[0]], [[2]]], [[[1]], [[5]]], 1) == 1.5  # one time step: no variogram pairs


# The reference R0.

def hand_case(days=14, counts=(), deliveries=(), sales=None, avail=(), extra_recorded=(), queries=()):
    """A /1 case, one product p_0a0a open 8 to 14 every day, priced 100."""
    sales = sales if sales is not None else {d: 4 for d in range(13)}
    events = [{"k": "price", "t": 8, "p": "p_0a0a", "v": 100}]
    for d in range(days):
        events.append({"k": "open", "d": d, "from": 8, "to": 14})
        if sales.get(d):
            events.append({"k": "sale", "t": 24 * d + 9, "p": "p_0a0a", "q": sales[d], "v": 100})
    events += [{"k": "count", "t": t, "p": "p_0a0a", "q": q} for t, q in counts]
    events += [{"k": "delivery", "t": t, "p": "p_0a0a", "q": q} for t, q in deliveries]
    events += [{"k": "avail", "t": t, "p": "p_0a0a", "v": v} for t, v in avail]
    case = {"format": "cwm-events/1", "case": "c_00000000000000aa", "calendar": {"days": days, "weekday0": 0},
            "currency": {"code": "x", "minor": 100},
            "recorded": ["open", "sale", "price", "count", "delivery"] + list(extra_recorded),
            "products": [{"p": "p_0a0a", "unit": "each"}], "events": events, "queries": list(queries)}
    return check_case(resort(case))


def test_v8_state_loss_r0_is_the_book_arithmetic():
    # counted at the first opening (30) and at the last close (10); 40 delivered; 52 sold: 8 left
    # unsold over 14 days, 42 of the 84 open hours in the period: a point at 4
    record = hand_case(counts=[(8, 30), (24 * 13 + 14, 10)], deliveries=[(128, 40)])
    assert r0_state_loss(record, "p_0a0a", 7) == ("point", 4)
    # the last count is at day 12's opening: 30 + 40 - 48 - 16 = 6 over 72 open hours: Poisson 3.5
    record = hand_case(counts=[(8, 30), (24 * 12 + 8, 16)], deliveries=[(128, 40)])
    assert r0_state_loss(record, "p_0a0a", 7) == ("poisson", 3.5)
    # one count: 2% of 7 days at 52/14 a day
    kind, rate = r0_state_loss(hand_case(counts=[(8, 30)]), "p_0a0a", 7)
    assert kind == "poisson" and rate == pytest.approx(0.02 * 7 * 52 / 14, abs=1e-12)


def test_v8_exact_counts_add_nothing_to_r0():
    record = hand_case(counts=[(8, 30), (24 * 13 + 14, 10)], deliveries=[(128, 40)])
    case = copy.deepcopy(record.case)
    case["queries"] = [{"id": "q_0", "scenario": "state_loss", "from_d": 7, "n": 100}]
    record = check_case(case)
    [part] = score_parts(record, parsed({}, record), {"q_0": [4]})
    assert part.reference == 0 and part.model == 0 and part.identifiable


def test_v9_bootstrap_indices():
    got = [scores._bootstrap_index("c_5d0c47e21a9b3f86", "q_3", k, 0, 2) for k in range(4)]
    assert got == [1, 0, 1, 0]


def test_r0_continue_copies_whole_days_of_the_same_weekday():
    record = check_case(toy1())
    q = query(record.case, "q_1")
    paths = r0_continue(record, q)
    assert len(paths) == 100
    planned = {14: 30000}
    for k, (units, cost) in enumerate(paths[:10]):
        for j in range(7):
            target = 14 + j
            if target % 7 == 3:  # a Sunday: the plan keeps it closed
                assert [row[j] for row in units] == [0, 0] and cost[j] == planned.get(target, 0)
                continue
            same = [e for e in sorted(record.open) if e % 7 == target % 7]
            e = same[scores._bootstrap_index(record.case["case"], "q_1", k, j, len(same))]
            assert [row[j] for row in units] == [record.day_units(p, e) for p in record.products]
            bought = sum(qq * c for p in record.products for t, qq, c in record.purchases[p] if t // 24 == e)
            assert cost[j] == bought + planned.get(target, 0)


def test_r0_continue_new_product_uses_its_mean_since_launch():
    # on sale from day 7 only: a drawn day before that takes its mean units per open day since
    sales = {d: 3 for d in range(7, 14)}
    record = hand_case(sales=sales, avail=[(8, 0), (24 * 7 + 8, 1)], extra_recorded=["avail"])
    case = copy.deepcopy(record.case)
    case["plan"] = {"days": 28, "events": [{"k": "open", "d": d, "from": 8, "to": 14} for d in range(14, 42)]}
    case["queries"] = [{"id": "q_0", "scenario": "continue", "h": 7, "n": 100}]
    record = check_case(case)
    for units, _ in r0_continue(record, case["queries"][0]):
        assert units[0] == [3] * 7


def test_v10_event_r0_shrinks_to_the_prior():
    record = hand_case(days=12, counts=[(8, 0)])  # a count of 0 in day 0's open hours
    q = {"event": "stockout", "p": "p_0a0a", "k": 7}
    assert r0_event(record, q) == pytest.approx((1 + 2 * 0.1) / (6 + 2), abs=1e-15)  # 0.15
    assert r0_event(hand_case(days=5), q) == pytest.approx(0.1, abs=1e-15)


def test_event_r0_without_avail_or_count_uses_the_no_stockout_sign():
    events = check_case(toy0())  # avail and count are recorded in the toy
    assert scores._stockout_days(events, "p_3a9f") == {4, 7, 8, 12, 13}
    bare = toy0()
    bare["recorded"] = ["open", "sale", "price"]
    bare["events"] = [e for e in bare["events"] if e["k"] in bare["recorded"]]
    record = check_case(bare)
    assert scores._stockout_days(record, "p_3a9f") == {d for d in record.open
                                                       if record.day_units("p_3a9f", d) > 0
                                                       and all(record.units("p_3a9f", d, h) == 0
                                                               for h in record.open_hours(d)[-2:])}


# Skill and malformed answers.

def test_v11_track_skill():
    weights = {"a": F(1, 2), "b": F(1, 2)}
    assert track_skill({"g": {"a": (3, 4), "b": (6, 4)}}, weights) == F(-1, 8)
    # a stratum without a part re-weights the others within it
    assert track_skill({"g": {"a": (3, 4)}}, weights) == F(1, 4)
    assert track_skill({"g1": {"a": (3, 4)}, "g2": {"a": (3, 4), "b": (6, 4)}}, weights) == F(1, 16)


def toy1_truth():
    return {"q_7": [1, 0, 0, 0, 0], "q_2": [2, 1, 1, 0], "q_4": [1, 2, 0, 3, 1, 2],
            "q_5": {"units": [[1, 0, 0, 1]], "lost": 3},
            "q_1": [{"units": [[1, 2, 1, 0, 1, 1, 0], [5, 3, 0, 0, 4, 2, 3]],
                     "revenue": [2890, 3300, 1290, 0, 2610, 1950, 990], "cost": [30000, 0, 0, 0, 0, 2400, 0]},
                    {"units": [[0, 1, 1, 0, 2, 1, 0], [4, 4, 1, 0, 3, 2, 2]],
                     "revenue": [1280, 2610, 1620, 0, 3570, 1950, 660], "cost": [30000, 3600, 0, 0, 0, 0, 0]}],
            "q_6": [1, 2], "q_3": [1, 0], "q_8": [0, 0]}


def full_truth(record):
    return {"format": "cwm-truth/1", "case": record.case["case"], "case_sha256": case_hash(record.case),
            "salt": "cd" * 32,
            "draws": 2, "truths": toy1_truth()}


def toy1_answer(record):
    rng = random.Random(7)
    n = 100
    return {"format": "cwm-answer/1", "case": record.case["case"], "answers": [
        {"id": "q_7", "paths": [[rng.randint(0, 2) for _ in range(5)] for _ in range(n)]},
        {"id": "q_2", "paths": [[rng.randint(0, 2) for _ in range(4)] for _ in range(n)]},
        {"id": "q_4", "paths": [[rng.randint(0, 3) for _ in range(6)] for _ in range(n)]},
        {"id": "q_5", "units": [[[rng.randint(0, 1) for _ in range(4)]] for _ in range(n)],
         "lost": [rng.randint(0, 5) for _ in range(n)]},
        {"id": "q_1", "units": [[[rng.randint(0, 2) for _ in range(7)], [rng.randint(0, 5) for _ in range(7)]]
                                for _ in range(n)],
         "cost": [[rng.choice([0, 30000]) for _ in range(7)] for _ in range(n)]},
        {"id": "q_6", "loss": [[rng.randint(0, 3), rng.randint(0, 3)] for _ in range(n)]},
        {"id": "q_3", "prob": 0.4}, {"id": "q_8", "prob": 0.05}]}


def test_score_parts_on_the_toy():
    record = check_case(toy1())
    truths = check_truth(record, full_truth(record))
    parts = score_parts(record, parsed(toy1_answer(record), record), truths)
    assert [(p.qid, p.part) for p in parts] == [
        ("q_7", "crps"), ("q_2", "crps"), ("q_4", "crps"), ("q_5", "units"), ("q_5", "lost"), ("q_1", "units"),
        ("q_1", "revenue"), ("q_1", "cost"), ("q_6", "loss"), ("q_3", "brier"), ("q_3", "log"), ("q_8", "brier"),
        ("q_8", "log")]
    assert all(p.model >= 0 and p.reference >= 0 for p in parts)
    by = {(p.qid, p.part): p for p in parts}
    assert by["q_1", "units"].h == 7 and by["q_5", "units"].identifiable is False
    assert by["q_3", "brier"].model == pytest.approx((0.36 + 0.16) / 2)
    # R0 for lost: the four visits of day 9 bought only p_3a9f; truth 3; daily scale of p_3a9f
    assert by["q_5", "lost"].reference == pytest.approx(1 / scores.daily_scale(record, "p_3a9f"))
    tracks = totals(parts)
    assert set(tracks) == {"T1", "T2", "T3", "T4"} and set(tracks["T4"]) == {"loss", "brier", "log"}
    for track, cell in tracks.items():
        assert math.isfinite(track_skill({track: cell}, scores.WEIGHTS[track]))


def test_v12_missing_answers_score_twice_r0_on_every_part():
    record = check_case(toy1())
    truths = check_truth(record, full_truth(record))
    for answer in ({"format": "cwm-answer/1", "case": record.case["case"], "answers": []}, {"format": "nope"}):
        parts = score_parts(record, parsed(answer, record), truths)
        assert len(parts) == 13 and all(p.model == 2 * p.reference for p in parts)


def test_a_perfect_answer_scores_zero_where_the_truth_is_one_draw():
    record = check_case(toy1())
    truths = check_truth(record, full_truth(record))
    answer = toy1_answer(record)
    entries = {e["id"]: e for e in answer["answers"]}
    entries["q_5"].update(units=[[[1, 0, 0, 1]]] * 100, lost=[3] * 100)
    entries["q_6"].update(loss=[[1, 2]] * 100)
    by = {(p.qid, p.part): p for p in score_parts(record, parsed(answer, record), truths)}
    assert by["q_5", "units"].model == 0 and by["q_5", "lost"].model == 0 and by["q_6", "loss"].model == 0


# The format's new rules, each refused with one line.

def edit(fn):
    case = toy1()
    fn(case)
    return case


def off_sale_on_day_11(case):
    """p_3a9f goes off sale at day 11's fourth hour and back on at day 12's opening."""
    case["events"].extend([{"k": "avail", "t": 275, "p": "p_3a9f", "v": 0},
                           {"k": "avail", "t": 296, "p": "p_3a9f", "v": 1}])
    resort(case)


def set_query(qid, **changes):
    return lambda c: query(c, qid).update(**changes)


BROKEN = [
    (lambda c: c["events"][find(c, k="sale", t=8)].pop("b"), "b must be an integer of at least 0"),
    (lambda c: c["recorded"].remove("basket"), "b is given but basket is not recorded"),
    (lambda c: c["events"][find(c, k="sale", t=11)].update(b=1009), "basket 1009 has lines at t=9 and t=11"),
    (lambda c: c["events"][find(c, k="sale", t=11)].update(v=999), "is at 999, not the shelf price 350"),
    (lambda c: c["events"][find(c, k="purchase")].update(c=0), "c must be an integer from 1 to 1000000000000"),
    (lambda c: c["events"][find(c, k="purchase")].update(c=10 ** 40), "c must be an integer from 1 to"),
    (lambda c: c["events"][find(c, k="sale", t=11)].update(q=2_000_000), "q must be an integer from 1 to 1000000"),
    (lambda c: c["recorded"].remove("purchase"), "kind 'purchase' is not listed in recorded"),
    (lambda c: c["events"].insert(find(c, k="expense"), dict(c["events"][find(c, k="expense")])),
     "duplicate expense record at t=8"),
    (lambda c: c["events"][find(c, k="balance")].update(v=1.5), "v must be an integer from -1000000000000"),
    (lambda c: c["plan"]["events"][0].update(k=["open"]), "must be an open, price or expense record"),
    (lambda c: next(e for e in c["plan"]["events"] if e["k"] == "price").update(p=["p_3a9f"]),
     "product ['p_3a9f'] is not in products"),
    (lambda c: c["events"][find(c, k="purchase")].update(p={"x": 1}), "product {'x': 1} is not in products"),
    (set_query("q_3", p=["p_3a9f"]), "product ['p_3a9f'] is not in products"),
    (set_query("q_5", p=["p_3a9f"]), "product ['p_3a9f'] is not in products"),
    (lambda c: c["plan"].update(days=27), "must be an object with days 28"),
    (lambda c: c["plan"]["events"][0].update(d=13), "d must be an integer from 14 to 41"),
    (lambda c: c["plan"]["events"].reverse(), "plan events are not in order"),
    (lambda c: next(e for e in c["plan"]["events"] if e["k"] == "price").update(t=24 * 15 + 9),
     "a planned price must be at the first open slot"),
    (lambda c: c["plan"]["events"].append({"k": "count", "t": 24 * 41, "p": "p_3a9f", "q": 1}),
     "must be an open, price or expense record"),
    (lambda c: c.pop("plan"), "a continue query needs the case's plan"),
    (set_query("q_1", h=5), "h must be one of [1, 7, 28]"),
    (set_query("q_1", n=50), "n must be 100"),
    (lambda c: c["queries"].append({"id": "q_9", "scenario": "continue", "h": 1, "n": 100}), "a second continue"),
    (set_query("q_6", from_d=6), "from_d must be an integer from 7 to 7"),
    (set_query("q_8", v=0), "v must be -26838, got 0"),
    (lambda c: c["recorded"].remove("delivery") or c.update(events=[e for e in c["events"] if e["k"] != "delivery"]),
     "a state_loss query needs delivery recorded"),
    (set_query("q_3", event="flood"), "unknown event 'flood'"),
    (set_query("q_3", k=10), "k must be one of [7, 14, 28]"),
    (set_query("q_3", p="p_ffff"), "product 'p_ffff' is not in products"),
    (set_query("q_5", d=13, hours=[8, 9, 10, 11, 12, 13]), "p_3a9f sold nothing on day 13"),
    (set_query("q_5", hours=[10, 11, 12]), "hours must be [9, 10, 11, 12]"),
    (lambda c: c["queries"].append(dict(query(c, "q_5"), id="q_9")), "a second remove query on p_3a9f day 9"),
    (lambda c: off_sale_on_day_11(c) or set_query("q_5", d=11, hours=[8, 9, 10, 11, 12, 13])(c),
     "p_3a9f was off sale during day 11"),
]


@pytest.mark.parametrize("mutate, message", BROKEN)
def test_broken_one_cases_are_refused_with_one_line(mutate, message):
    with pytest.raises(CaseError) as info:
        check_case(edit(mutate))
    assert message in str(info.value)
    assert "\n" not in str(info.value)


def test_cash_below_needs_balances():
    case = toy1()
    case["events"] = [e for e in case["events"] if e["k"] != "balance"]
    with pytest.raises(CaseError, match="cash_below needs balance and expense recorded"):
        check_case(case)


def test_state_loss_needs_seven_days():
    case = hand_case(days=6).case
    case["queries"] = [{"id": "q_0", "scenario": "state_loss", "from_d": 0, "n": 100}]
    with pytest.raises(CaseError, match="needs 7 days of history"):
        check_case(case)


# Derived revenue, identifiability, the answer and truth formats.

def test_v14_revenue_is_units_times_the_planned_price():
    record = check_case(toy1())
    ones = [[1] * 7, [1] * 7]  # p_e071 at 1290, p_3a9f at 320, then 330 from day 15
    assert revenue_paths(record, [ones], 7) == [[1610, 1620, 1620, 1620, 1620, 1620, 1620]]


def test_v14_remove_r0_and_identifiability():
    record = check_case(toy1())
    q = query(record.case, "q_5")
    assert r0_remove(record, q) == ([[0, 0, 0, 0]], 4)
    assert remove_identifiable(record, q) is False
    case = edit(off_sale_on_day_11)
    record = check_case(case)
    assert remove_identifiable(record, query(case, "q_5")) is True


def test_answer_shapes():
    record = check_case(toy1())
    answer = toy1_answer(record)
    got = entries_for(parsed(answer, record), record)
    assert got["q_3"] == 0.4 and set(got["q_5"]) == {"units", "lost"} and set(got["q_1"]) == {"units", "cost"}
    entries = {e["id"]: e for e in answer["answers"]}
    entries["q_3"]["prob"] = 1.01
    entries["q_5"].pop("lost")
    entries["q_1"]["cost"][0][0] = 1e13
    entries["q_6"]["loss"][0][0] = -1
    got = entries_for(parsed(answer, record), record)
    assert [qid for qid, a in got.items() if a is None] == ["q_5", "q_1", "q_6", "q_3"]
    assert parsed(dict(answer, format="cwm-answer/2"), record).void.startswith("answer: format must be")


def test_truth_file():
    record = check_case(toy1())
    truth = full_truth(record)
    assert set(check_truth(record, truth)) == {q["id"] for q in record.queries}
    digest = truth_hash(truth)
    assert len(digest) == 64 and digest == truth_hash(json.loads(json.dumps(truth)))
    assert truth_hash(dict(truth, salt="ce" * 32)) != digest
    bad = [
        (dict(truth, format="cwm-truth/0"), "format must be"),
        (dict(truth, salt="short"), "salt must be 64"),
        (dict(truth, case_sha256="ab" * 32), "case_sha256 is not the hash of this case"),
        (dict(truth, draws=3), "the truth of q_1 does not fit"),
        (dict(truth, truths={k: v for k, v in truth["truths"].items() if k != "q_8"}), "exactly the case's query ids"),
    ]
    t = copy.deepcopy(truth)
    t["truths"]["q_6"] = [1, -2]
    bad.append((t, "the truth of q_6 does not fit"))
    t = copy.deepcopy(truth)
    t["truths"]["q_5"]["lost"] = None
    bad.append((t, "the truth of q_5 does not fit"))
    for obj, message in bad:
        with pytest.raises(TruthError, match=message):
            check_truth(record, obj)



@pytest.mark.parametrize("draws", [schema.TRUTH_DRAWS_MAX, schema.TRUTH_DRAWS_MAX + 1])
def test_truth_draws_are_bounded(draws):
    """A truth holds at most TRUTH_DRAWS_MAX draws (the generator's most): the settle's time bound per answer is sized
    for it."""
    assert schema.TRUTH_DRAWS_MAX == 16
    record = check_case(toy1())
    truth = full_truth(record)
    for q in record.queries:
        if q["scenario"] in ("continue", "event"):              # one item per draw
            t = truth["truths"][q["id"]]
            truth["truths"][q["id"]] = (t * draws)[:draws]
    truth["draws"] = draws
    if draws <= schema.TRUTH_DRAWS_MAX:
        assert set(check_truth(record, truth)) == {q["id"] for q in record.queries}
    else:
        with pytest.raises(TruthError, match="draws must be an integer from 1 to TRUTH_DRAWS_MAX \\(16\\)"):
            check_truth(record, truth)


# The true distribution scores best.

def test_v15_true_distribution_scores_lowest():
    rng = random.Random(20261221)

    def draw(shift=0.0, sd=1.0):  # a 4-day path, each day the last plus noise
        x, out = 0.0, []
        for _ in range(4):
            x += rng.gauss(0, 1) * sd + shift
            out.append(x)
        return out

    losses = {"true": 0.0, "shifted": 0.0, "narrow": 0.0, "wide": 0.0}
    crps = {"true": 0.0, "shifted": 0.0, "narrow": 0.0}
    for _ in range(150):
        y = draw()
        models = {"true": [draw() for _ in range(40)], "shifted": [draw(0.5) for _ in range(40)],
                  "narrow": [draw(sd=0.4) for _ in range(40)], "wide": [draw(sd=2.0) for _ in range(40)]}
        for name, paths in models.items():
            losses[name] += block_loss([[p] for p in paths], [[y]], 1.0)
            if name in crps:
                crps[name] += crps_fair([p[-1] for p in paths], y[-1])
    assert min(losses, key=losses.get) == "true"
    assert min(crps, key=crps.get) == "true"


def test_part_is_a_record():
    p = Part("q", "event", "brier", None, True, 1.0, 2.0)
    assert totals([p, p]) == {"T4": {"brier": (2.0, 4.0)}}


def test_case_hash_is_canonical():
    case = toy1()
    assert case_hash(case) == case_hash(json.loads(json.dumps(case, indent=2)))
    assert case_hash(dict(case, case="c_8e3b19d04f6a2c76")) != case_hash(case)


def test_unhashable_values_are_refused_with_one_line(tmp_path, capsys):
    rng = random.Random(237)
    junk = [["x"], {"a": 1}, None, 1.5, -1, "p_3a9f", True, 10 ** 13]
    base = toy1()
    slots = [("events", i) for i in range(len(base["events"]))] + \
            [("plan", i) for i in range(len(base["plan"]["events"]))] + \
            [("queries", i) for i in range(len(base["queries"]))]
    for _ in range(1500):
        case = toy1()
        where, i = rng.choice(slots)
        obj = case["plan"]["events"][i] if where == "plan" else case[where][i]
        obj[rng.choice(sorted(obj))] = rng.choice(junk)
        try:
            check_case(case)
        except CaseError as e:
            assert "\n" not in str(e)
    broken = tmp_path / "case.json"
    broken.write_text(json.dumps(edit(set_query("q_3", p=["p_3a9f"]))))
    assert main([str(broken)]) == 1
    assert capsys.readouterr().out.splitlines() == ["queries[6]: product ['p_3a9f'] is not in products"]


# Poisson CRPS at any rate (R0 of T1 and of state_loss).

@pytest.mark.parametrize("lam, y, value", [
    (300, 0, 290.229986242606), (300, 290, 6.222362521385), (50, 250, 196.015573383789),
    (1000, 1000, 7.389096718059), (1, 0, 0.476222388197), (2, 3, 0.664529576806)])
def test_poisson_crps_at_high_rates(lam, y, value):
    # values from a 60-digit decimal sum over k = 0..2999
    assert crps_poisson(lam, y) == pytest.approx(value, abs=1e-9)


def test_poisson_crps_does_not_underflow():
    lam = 1e5
    sigma = math.sqrt(lam)  # near normal: CRPS at the mean is sigma (2 phi(0) - 1 / sqrt(pi))
    at_mean = sigma * (2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))
    assert crps_poisson(lam, lam) == pytest.approx(at_mean, rel=1e-2)
    assert crps_poisson(lam, 0) == pytest.approx(lam - math.sqrt(lam / math.pi), rel=1e-3)
    # far above the mass: y - lambda - E|X - X'|/2, and E|X - X'|/2 = 0.5 - CRPS(0.5, 0) = 0.336835011
    assert crps_poisson(0.5, 10 ** 6) == pytest.approx(10 ** 6 - 0.5 - 0.336835011, abs=1e-6)


# Strata and a zero R0 total.

def test_zero_r0_total():
    assert skill(0, 0) == 0 and skill(1, 0) == -1 and skill(F(1), F(0)) == -1
    weights = {"a": F(1, 2), "b": F(1, 2)}
    assert track_skill({"g": {"a": (0, 0), "b": (3, 4)}}, weights) == F(1, 4)  # no information: left out
    assert track_skill({"g": {"a": (0, 0)}}, weights) == 0
    assert track_skill({"g": {"a": (2, 0), "b": (3, 4)}}, weights) == F(-3, 8)


def test_exactly_counted_state_loss_does_not_crash_the_skill():
    record = hand_case(counts=[(8, 30), (24 * 13 + 14, 10)], deliveries=[(128, 40)])
    case = copy.deepcopy(record.case)
    case["queries"] = [{"id": "q_0", "scenario": "state_loss", "from_d": 7, "n": 100}]
    record = check_case(case)
    perfect = {"format": "cwm-answer/1", "case": case["case"], "answers": [{"id": "q_0", "loss": [[4]] * 100}]}
    assert track_skills([("G1", score_parts(record, parsed(perfect, record), {"q_0": [4]}))]) == {"T4": 0}
    void = parsed({}, record)
    assert track_skills([("G1", score_parts(record, void, {"q_0": [4]}))]) == {"T4": 0}  # 2 x 0 is still 0


def part(scenario, name, model, ref, h=None, ident=True):
    return Part("q", scenario, name, h, ident, model, ref)


def test_strata_are_tier_group_and_horizon():
    g1 = [part("continue", "units", 3, 4, 7), part("continue", "revenue", 3, 4, 7), part("continue", "cost", 3, 4, 7),
          part("continue", "units", 6, 4, 28), part("continue", "revenue", 6, 4, 28),
          part("continue", "cost", 6, 4, 28),
          part("state_loss", "loss", 1, 2), part("event", "brier", 1, 2), part("event", "log", 3, 2)]
    g3 = [part("event", "brier", 1, 4), part("event", "log", 2, 4), part("state_loss", "loss", 9, 1, ident=False)]
    got = track_skills([("G1", g1), ("G3", g3)])
    # T3: the (G1, 7) stratum has skill 1/4, the (G1, 28) stratum -1/2: the mean is -1/8 whatever their sizes
    assert got["T3"] == F(-1, 8)
    # T4: G1 = 1/2 x 1/2 + 1/4 x 1/2 + 1/4 x (-1/2) = 1/4; G3 = loss -8 x 1/2 + (3/4 x 1/4 + 1/2 x 1/4) = -3.6875
    assert got["T4"] == pytest.approx((F(1, 4) + F(-59, 16)) / 2)
    # paying only on identifiable parts: G3 has no loss part, so its T4 is Brier 1/2 and log 1/2
    only = track_skills([("G1", g1), ("G3", g3)], identifiable_only=True)
    assert only["T4"] == pytest.approx((F(1, 4) + (F(1, 2) * F(3, 4) + F(1, 2) * F(1, 2))) / 2)


# Cold start: decided from the record, a fixed share of each track; the cash threshold from the plan.

def with_cash(days, history_expenses=(), plan_expenses=(), purchases=(), closed=()):
    """A hand case (4 units at 100 sold at 9 every day) with a balance of 40000 at day 0's opening, the given
    expenses and purchases (slot, value), a plan open 8 to 14 except on `closed` days, and a cash_below query."""
    case = copy.deepcopy(hand_case(days=days, sales={d: 4 for d in range(days)}).case)
    case["recorded"] += ["purchase", "expense", "balance"]
    case["events"] += [{"k": "balance", "t": 8, "v": 40000}]
    case["events"] += [{"k": "expense", "t": t, "v": v} for t, v in history_expenses]
    case["events"] += [{"k": "purchase", "t": t, "p": "p_0a0a", "q": 1, "c": c} for t, c in purchases]
    plan = [{"k": "open", "d": d, "from": 8, "to": 14} for d in range(days, days + 28) if d not in closed]
    plan += [{"k": "expense", "t": t, "v": v} for t, v in plan_expenses]
    case["plan"] = {"days": 28, "events": sorted(plan, key=lambda e: (24 * e["d"], 0) if e["k"] == "open"
                                                 else (e["t"], 2))}
    resort(case)
    record = check_case(case)
    case["queries"] = [{"id": "q_0", "scenario": "event", "event": "cash_below", "k": 28,
                        "v": cash_threshold(record, 28)}]
    return check_case(case)


def test_cash_threshold_is_the_low_of_the_pace_path():
    # 5 days at 400 a day, nothing bought: cash now 40000 + 5 x 400 = 42000. Window days 1 to 4, flat, so
    # no spread. The pace adds 1600 / 4 = 400 an open day; the plan takes 2000 on its day 1 and 9000 on its
    # day 3: c = 40400, 40800, 32200, 32600, ... so v = 42000 - 11000 + 3 x 400 = 32200 for every k
    record = with_cash(5, plan_expenses=[(24 * 5 + 13, 2000), (24 * 7 + 13, 9000)])
    assert [cash_threshold(record, k) for k in (7, 14, 28)] == [32200] * 3


def test_cash_threshold_spread_is_the_window_daily_flow():
    # 20 days; a purchase of 800 on every even day: daily flow +400 on odd and -400 on even days. Cash now
    # 40000 + 8000 - 10 x 800 = 40000; the window is days 6 to 19 (14 days, 7 of each), so the pace path is
    # flat at 40000 and n sum f^2 - (sum f)^2 = 14 x 14 x 160000
    record = with_cash(20, purchases=[(24 * d + 8, 800) for d in range(0, 20, 2)])
    want = {k: 40000 - schema.CASH_Z_PERCENT[k] * math.isqrt(k * 14 * 14 * 160000) // (100 * 14)
            for k in (7, 14, 28)}
    assert [cash_threshold(record, k) for k in (7, 14, 28)] == [want[7], want[14], want[28]]
    assert want[7] == 40000 - 65 * 14816 // 1400 == 39313
    # what lies before the window moves only the cash now: an expense of 500 on day 2
    moved = with_cash(20, history_expenses=[(24 * 2 + 12, 500)], purchases=[(24 * d + 8, 800) for d in range(0, 20, 2)])
    assert [cash_threshold(moved, k) for k in (7, 14, 28)] == [want[k] - 500 for k in (7, 14, 28)]


def test_cash_threshold_leaves_day_0_out_of_the_pace():
    # a new shop pays 20000 for its opening stock on day 0: cash now 40000 + 1600 - 20000 = 21600. The
    # window is days 1 to 3 (no purchase, no spread). The plan is closed on its first two days and takes
    # 3000 on day 1: c = 18600, 18600, 19000, ... so v = 18600, not a path falling 20000 / 4 a day
    record = with_cash(4, purchases=[(8, 20000)], plan_expenses=[(24 * 4 + 12, 3000)], closed=(4, 5))
    assert [cash_threshold(record, k) for k in (7, 14, 28)] == [18600] * 3


def test_cash_threshold_counts_from_the_last_balance():
    # a second balance of 39000 at day 3's opening: cash now 39000 + 2 x 400 (the sales of days 3 and 4);
    # the expense of 700 on day 1 is before it, so it moves only the spread: f = -300, 400, 400, 400
    case = copy.deepcopy(with_cash(5, history_expenses=[(24 + 12, 700)]).case)
    case["events"].append({"k": "balance", "t": 24 * 3 + 8, "v": 39000})
    case["queries"] = []
    record = check_case(resort(case))
    spread = math.isqrt(7 * (4 * (300 ** 2 + 3 * 400 ** 2) - 900 ** 2))
    assert cash_threshold(record, 7) == 39000 + 800 + 400 - 65 * spread // 400 == 39679


def test_cold_start_is_decided_by_the_record():
    assert schema.is_cold_start(hand_case(days=13)) and not schema.is_cold_start(hand_case(days=14))
    assert scores.case_group(hand_case(days=5), 2) == scores.COLD == "cold"
    assert scores.case_group(check_case(toy1()), 2) == 2


def test_cold_start_weighs_a_fixed_share_of_each_track():
    warm = [part("event", "brier", F(3), 4), part("event", "log", F(3), 4)]   # skill 1/4
    cold = [part("event", "brier", F(6), 4), part("event", "log", F(6), 4)]   # skill -1/2
    assert scores.COLD_WEIGHT == F(1, 5)
    assert track_skills([(1, warm), ("cold", cold)])["T4"] == F(4, 5) * F(1, 4) + F(1, 5) * F(-1, 2)
    # however many cold cases there are: their totals form one stratum per horizon
    assert track_skills([(1, warm), ("cold", cold), ("cold", cold), ("cold", cold)])["T4"] == F(1, 10)
    assert track_skills([(1, warm), (2, warm), ("cold", cold)])["T4"] == F(1, 10)
    # one side alone takes the whole track
    assert track_skills([("cold", cold)])["T4"] == F(-1, 2) and track_skills([(3, warm)])["T4"] == F(1, 4)
    # T3: the cold side is the mean of its horizons
    t3 = [part("continue", name, F(m), 4, h) for h, m in ((7, 3), (28, 6)) for name in ("units", "revenue", "cost")]
    assert track_skills([(1, t3), ("cold", t3)])["T3"] == F(-1, 8)
