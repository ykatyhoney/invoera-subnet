"""Test vectors for the scores of sampled futures (invoera/scores.py). Every expected value is exact."""
import copy
import json
import math
from fractions import Fraction as F
from pathlib import Path

import pytest

from invoera import detscore, schema, scores
from invoera.schema import check_case
from parsed_answer import parsed
from invoera.scores import (crps_fair, crps_poisson, r0_loss, r0_rate, scale,
                            scaled_total, score_case, scored_hours, skill)

TOY = Path(schema.__file__).with_name("toy_case.json")


def plain_crps(x, y):
    n = len(x)
    return sum(abs(v - y) for v in x) / n - sum(abs(a - b) for a in x for b in x) / (2 * n * n)


def make_case(days, opens, sales, queries=(), weekday0=0):
    """A case with one product; opens maps day -> (from, to), sales maps (day, hour) -> units."""
    events = []
    for d in sorted(opens):
        events.append({"k": "open", "d": d, "from": opens[d][0], "to": opens[d][1]})
        for h in range(*opens[d]):
            t = 24 * d + h
            if (d, h) in sales:
                events.append({"k": "sale", "t": t, "p": "p_0a0a", "q": sales[d, h], "v": 100})
            if t == 24 * min(opens) + opens[min(opens)][0]:
                events.append({"k": "price", "t": t, "p": "p_0a0a", "v": 100})
    return {"format": "cwm-events/0", "case": "c_0123456789abcdef", "calendar": {"days": days, "weekday0": weekday0},
            "currency": {"code": "cur_x", "minor": 100}, "recorded": ["sale", "open", "price"],
            "products": [{"p": "p_0a0a", "unit": "each"}], "events": events, "queries": list(queries)}


@pytest.mark.parametrize("name, samples, y, fair", [
    ("T1", [3] * 100, 5, F(2)),
    ("T2", [0, 2], 1, F(0)),
    ("T3", [0, 2], 5, F(3)),
    ("T4", [0] * 50 + [2] * 50, 1, F(49, 99)),
    ("T5", list(range(100)), 0, F(98, 3)),
    ("T6", [0] + [4] * 99, 4, F(0)),
])
def test_fair_crps_vectors(name, samples, y, fair):
    exact = crps_fair([F(v) for v in samples], F(y))
    assert exact == fair
    assert crps_fair([float(v) for v in samples], float(y)) == pytest.approx(float(fair), abs=1e-12)
    # the order of the samples does not matter
    assert crps_fair(list(reversed(samples)), y) == pytest.approx(float(fair), abs=1e-12)


@pytest.mark.parametrize("samples, y, plain", [
    ([3] * 100, 5, F(2)), ([0, 2], 1, F(1, 2)), ([0, 2], 5, F(7, 2)),
    ([0] * 50 + [2] * 50, 1, F(1, 2)), (list(range(100)), 0, F(6567, 200)), ([0] + [4] * 99, 4, F(1, 2500)),
])
def test_plain_crps_contrast(samples, y, plain):
    # the plain form of the same vectors, as in the table: it would reward under-dispersion
    assert plain_crps([F(v) for v in samples], F(y)) == plain


def test_fair_crps_needs_two_samples():
    with pytest.raises(ValueError):
        crps_fair([1.0], 1.0)


@pytest.mark.parametrize("lam, y, value", [
    (1, 0, 0.476222388), (2, 3, 0.664529577), (0.5, 0, 0.163164989), (3, 3, 0.388124170)])
def test_t7_poisson_crps(lam, y, value):
    assert crps_poisson(lam, y) == pytest.approx(value, abs=5e-10)


def test_poisson_crps_at_rate_zero_is_the_distance():
    assert crps_poisson(0, 0) == 0
    assert crps_poisson(0, 3) == 3


def test_t8_aggregation():
    q1 = scores._query_loss([[F(2), F(2), F(1)]] * 50 + [[F(2), F(4), F(1)]] * 50, [2, 3, 0])
    assert q1 == F(148, 99)
    q2 = scores._query_loss([[F(0), F(0)]] * 100, [0, 1])
    assert q2 == 1
    r0 = [F(3), F(9, 10)]
    scales = [F(2), F(1, 4)]
    model = scaled_total([q1, q2], scales)
    assert model == F(74, 99) + 4
    reference = scaled_total(r0, scales)
    assert reference == F(51, 10)
    assert skill(model, reference) == F(349, 5049)
    assert float(skill(model, reference)) == pytest.approx(0.069123, abs=5e-7)


def test_t9_malformed_query_scores_twice_r0():
    q1 = F(148, 99)
    q2 = scores._entry_loss(None, [0, 1], F(9, 10))  # 99 paths: malformed
    assert q2 == F(9, 5)
    model = scaled_total([q1, q2], [F(2), F(1, 4)])
    assert model == F(74, 99) + F(36, 5)
    assert float(skill(model, F(51, 10))) == pytest.approx(-0.558328, abs=5e-7)


def test_t10_scored_hours():
    sales = {(1, 8): 1, (1, 10): 2}
    record = check_case(make_case(2, {0: (8, 14), 1: (8, 14)}, sales))
    assert scored_hours(record, "p_0a0a", 1) == [10, 11, 12, 13]
    assert scored_hours(record, "p_0a0a", 0) == [8, 9, 10, 11, 12, 13]  # no sale that day
    # 1, 0, 2, 0, 0, 1 ends with a sale, so it is never queried
    bad = make_case(2, {0: (8, 14), 1: (8, 14)}, {**sales, (1, 13): 1},
                    [{"id": "q_0", "scenario": "no_stockout", "p": "p_0a0a", "d": 1, "hours": [13], "n": 100}])
    with pytest.raises(schema.CaseError, match="sold in the last 2 open hours of day 1"):
        check_case(bad)


def r0_record():
    # 15 days from a Monday, open 8 to 10; day 14 (a Monday) also opens to 12
    opens = {d: (8, 10) for d in range(14)} | {14: (8, 12)}
    return opens, {(0, 8): 2, (7, 8): 4, (1, 8): 1, (3, 9): 3}


def test_r0_same_weekday():
    opens, sales = r0_record()
    assert r0_rate(check_case(make_case(15, opens, sales)), "p_0a0a", 14, 8) == 3  # days 0 and 7


def test_r0_falls_back_to_other_open_days():
    opens, sales = r0_record()
    del opens[0]  # one other Monday left
    record = check_case(make_case(15, opens, {k: v for k, v in sales.items() if k[0] != 0}))
    assert r0_rate(record, "p_0a0a", 14, 8) == pytest.approx(5 / 13)  # days 1 to 13: 1 + 4


def test_r0_falls_back_to_mean_per_open_hour():
    opens, sales = r0_record()
    record = check_case(make_case(15, opens, sales))
    # no other day opens at 11: 10 units over 14 x 2 + 4 open hours
    assert r0_rate(record, "p_0a0a", 14, 11) == pytest.approx(10 / 32)
    assert scale(record, "p_0a0a") == pytest.approx(10 / 32)
    assert scale(check_case(make_case(15, opens, {(0, 8): 1})), "p_0a0a") == 0.25  # the floor


def toy():
    return json.loads(TOY.read_text())


def test_toy_case_scores():
    case = toy()
    record = check_case(case)
    truths = {"q_7": [1, 0, 0, 0, 0], "q_2": [2, 1, 1, 0], "q_4": [1, 2, 0, 3, 1, 2]}
    q4 = case["queries"][2]
    # day 8 is a Friday and only day 1 is another, so R0 falls back to every other day open at that
    # hour: 9 days open 8 to 14 and, from 9 to 13, the two Saturdays
    rates = [8 / 9, 9 / 11, 10 / 11, 9 / 11, 8 / 11, 6 / 9]
    assert [r0_rate(record, "p_3a9f", 8, h) for h in q4["hours"]] == pytest.approx(rates, abs=1e-12)
    assert r0_loss(record, q4, truths["q_4"]) == pytest.approx(
        sum(crps_poisson(r, y) for r, y in zip(rates, truths["q_4"])), abs=1e-12)

    perfect = {"format": "cwm-answer/0", "case": case["case"], "answers": [
        {"id": qid, "paths": [list(map(float, y))] * 100} for qid, y in truths.items()]}
    model, reference = score_case(record, parsed(perfect, record), truths)
    assert model == 0 and reference > 0 and skill(model, reference) == 1

    void = copy.deepcopy(perfect)
    void["answers"].append(void["answers"][0])  # a repeated id voids the case
    model, reference = score_case(record, parsed(void, record), truths)
    assert skill(model, reference) == pytest.approx(-1)

    short = copy.deepcopy(perfect)
    short["answers"][1]["paths"][0] = [0.0, 0.0, 0.0]  # not of its shape: the layout voids the case
    model, reference = score_case(record, parsed(short, record), truths)
    assert skill(model, reference) == pytest.approx(-1)

    one_bad = copy.deepcopy(perfect)
    one_bad["answers"][1]["paths"][0] = [-1.0, 0.0, 0.0, 0.0]  # out of range: q_2 alone is malformed
    model, reference = score_case(record, parsed(one_bad, record), truths)
    s = scale(record, "p_3a9f")
    assert model == pytest.approx(2 * r0_loss(record, case["queries"][1], truths["q_2"]) / s)


def test_truth_must_fit_the_hours():
    record = check_case(toy())
    with pytest.raises(ValueError, match="truth"):
        score_case(record, parsed({}, record), {"q_7": [1, 0], "q_2": [0] * 4, "q_4": [0] * 6})


# A fair score is at least 0 in exact arithmetic; as a difference of two float sums it can round a few ulps below.
# Each vector below does so in plain float arithmetic (worked out here, as the kernel works it), and the kernel gives
# 0.0, as invoera.detscore does: a loss below 0 would be refused by pay as a fault of the week.

def test_crps_fair_that_rounds_below_zero_counts_zero():
    x, y = [0.4, 1.697], 0.68                              # y between the two samples: exactly 0
    accuracy = sum(abs(v - y) for v in x) / 2
    spread = sum((2 * i - 3) * v for i, v in enumerate(x, start=1)) / 2
    assert accuracy - spread < 0
    assert crps_fair(x, y) == 0.0 and detscore.crps_fair(x, y) == 0.0


def test_energy_fair_and_block_loss_that_round_below_zero_count_zero():
    paths, y = [(5.9, 11.8), (9.0, 18.0)], (5.969, 11.938)   # y on the segment between the two: exactly 0
    assert scores._energy_accuracy(paths, y) - scores._energy_spread(paths) < 0
    assert scores.energy_fair(paths, y) == 0.0 and detscore.energy_fair(paths, y) == 0.0
    matrices, truths = [[list(p)] for p in paths], [[list(y)]]
    assert scores.block_loss(matrices, truths, 0) == 0.0 and detscore.block_loss(matrices, truths, 0) == 0.0
    assert scores.block_loss(matrices, truths, 0.5) == scores.variogram([list(p) for p in paths], list(y)) * 0.5


def test_a_nan_is_never_floored_to_the_best_loss():
    assert math.isnan(scores._floor0(float("nan"))) and scores._floor0(2.5) == 2.5
    for x in (-0.0, -1e-300, 0.0):
        assert scores._floor0(x) == 0.0 and math.copysign(1, scores._floor0(x)) == 1
    assert scores._floor0(F(0)) == 0 and type(scores._floor0(F(0))) is F and scores._floor0(F(-1, 7)) == 0
