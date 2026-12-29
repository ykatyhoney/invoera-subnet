"""Scores of sampled futures for cwm-events cases: /0 (the no_stockout scenario) and /1 (all tracks).

- crps_fair: the fair (unbiased) CRPS of N >= 2 samples against the truth,
    (1/N) sum_i |x_i - y| - (1/(N(N-1))) sum_i (2i - N - 1) x_(i)   over sorted samples x_(i).
  Its second term is (1/(2N(N-1))) sum_{i != j} |x_i - x_j|. The plain form divides by 2N^2 and
  rewards under-dispersed samples.
- A query's loss is the sum of crps_fair over its scored hours (from h_last to the close).
- A malformed answer to a query scores MALFORMED_FACTOR times R0's loss on it; the other queries stand.
- Each loss is divided by the product's scale: its mean units per open hour over the record,
  floored at SCALE_FLOOR. A model's total is the sum of scaled losses.
- skill = 1 - total(model) / total(R0) over the same queries.
- R0, the reference: Poisson(lambda) per hour, lambda = the product's mean units at that hour on
  the other days of the record with the same weekday that were open at that hour; with fewer than
  2 such days, the other open days at that hour; with none, its mean units per open hour. R0 is
  scored by the exact CRPS of the Poisson distribution.

The functions do plain arithmetic, so fractions.Fraction inputs give exact results (the energy and
variogram scores take square roots, so they are exact only where the roots are).

cwm-events/1 adds, per scenario (see invoera.schema), parts with their own losses and R0:
- remove: units, the fair energy score (ES) over the block of other products x hours, each row
  divided by its hourly scale, plus LAMBDA_VS times the variogram score (VS) along each row; lost,
  the fair CRPS divided by the daily scale of p. R0: the record of the day (nothing substitutes),
  and the baskets of the day whose only product is p.
- continue: units (rows divided by their daily scale), revenue (derived from each path's units
  and the planned shelf prices) and cost (both divided by the revenue scale), each ES + VS along
  days, averaged over the truth's futures. R0: the weekday block bootstrap.
- state_loss: loss, the fair CRPS per product divided by LOSS_DAYS times its daily scale. R0: the
  book arithmetic between counts (a point where the period's two ends are counted, else Poisson).
- event: brier and log, each the mean over the truth's futures. R0: the shrunk frequency of the
  event over the record's own windows.
A track's skill is the mean over strata of sum over parts of weight x (1 - model / R0), each a
ratio of totals; parts a stratum lacks drop out and the others are re-weighted. Cold-start cases
(decided from the record's length) form their own strata and weigh COLD_WEIGHT of each track,
however many of them a week holds.
"""
from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass
from fractions import Fraction

from invoera.answers import ParsedAnswer, entries_for
from invoera.schema import LOSS_DAYS, MIN_TRAILING_ZEROS, Record, is_cold_start, others, scored_hours

SCALE_FLOOR = 0.25
MALFORMED_FACTOR = 2
POISSON_SIGMAS = 12
MIN_SAME_WEEKDAY = 2

DAILY_FLOOR = 1.0               # units per open day; also the revenue scale's floor, in shelf prices
LAMBDA_VS = {"remove": 1.0, 1: 1.0, 7: 1.0, 28: 1.0}   # VS weight by scenario or horizon: to be measured
PROB_CLIP = 0.001               # log loss uses probabilities clipped to [0.001, 0.999]
SHRINK0 = 0.02                  # state_loss R0 without two counts: this share of a period's sales
EVENT_PRIOR = {(e, k): 0.1 for e in ("stockout", "cash_below") for k in (7, 14, 28)}  # to be measured
EVENT_PRIOR_WEIGHT = 2
TRACK = {"no_stockout": "T1", "remove": "T2", "continue": "T3", "state_loss": "T4", "event": "T4"}
COLD = "cold"                   # the group of every cold-start case (see case_group)
COLD_WEIGHT = Fraction(1, 5)    # the share of each track's skill that cold-start cases carry
WEIGHTS = {"T1": {"crps": Fraction(1)},
           "T2": {"units": Fraction(1, 2), "lost": Fraction(1, 2)},
           "T3": {"units": Fraction(1, 2), "revenue": Fraction(1, 4), "cost": Fraction(1, 4)},
           "T4": {"loss": Fraction(1, 2), "brier": Fraction(1, 4), "log": Fraction(1, 4)}}

__all__ = ["crps_fair", "crps_poisson", "scale", "r0_rate", "r0_loss",
           "scaled_total", "skill", "score_case", "scored_hours", "energy_fair", "variogram", "brier",
           "stratum", "track_skills", "case_group", "COLD", "COLD_WEIGHT",
           "log_loss", "daily_scale", "revenue_scale", "revenue_paths", "r0_remove", "r0_continue",
           "r0_state_loss", "r0_event", "remove_identifiable", "Part", "score_parts", "totals",
           "track_skill"]


def _floor0(x: float) -> float:
    """A fair score is at least 0 (the triangle inequality), but as a difference of two float sums rounding can take
    it a few ulps below: such a value counts as 0 (0.0 for a float, as invoera.detscore counts it; an exact Fraction
    stays a Fraction). A NaN stays NaN, never 0, the best loss there is."""
    return x if x > 0 else x - x      # 0 of x's own type (0.0, not -0.0, for a float); NaN - NaN is NaN


def crps_fair(samples, y):
    """Fair CRPS of the samples (N >= 2) against the truth y; a value rounding below 0 counts as 0."""
    x = sorted(samples)
    n = len(x)
    if n < 2:
        raise ValueError("fair CRPS needs at least 2 samples")
    accuracy = sum(abs(v - y) for v in x) / n
    spread = sum((2 * i - n - 1) * v for i, v in enumerate(x, start=1)) / (n * (n - 1))
    return _floor0(accuracy - spread)


def crps_poisson(lam: float, y: int) -> float:
    """CRPS of Poisson(lam) against y: the sum over every k >= 0 of (F(k) - 1{k >= y})^2.

    Exact at any rate up to the Poisson mass beyond POISSON_SIGMAS standard deviations of the mean
    (under 1e-30): the probabilities are taken in log space, so they do not underflow at large
    rates, and every k with F(k) = 0 or 1 to that precision adds exactly 1{k >= y} or 1{k < y}.
    """
    if lam < 0:
        raise ValueError("lambda must be at least 0")
    if lam == 0:
        return float(abs(y))
    mode = math.floor(lam)
    width = math.ceil(POISSON_SIGMAS * math.sqrt(lam)) + 30
    lo, hi = max(0, mode - width), mode + width
    log_lam = math.log(lam)
    total = float(max(0, lo - y))        # k < lo: F(k) = 0, each k >= y adds 1
    total += float(max(0, y - hi - 1))   # k > hi: F(k) = 1, each k < y adds 1
    cdf = 0.0
    for k in range(lo, hi + 1):
        cdf += math.exp(k * log_lam - lam - math.lgamma(k + 1))
        total += (min(cdf, 1.0) - (1.0 if k >= y else 0.0)) ** 2
    return total


def _query_loss(paths, truth):
    """Sum over the scored hours of the fair CRPS of the paths' values at that hour."""
    if any(len(path) != len(truth) for path in paths):
        raise ValueError("every path must have one value per scored hour")
    return sum(crps_fair([path[j] for path in paths], y) for j, y in enumerate(truth))


def _entry_loss(paths, truth, r0_query_loss):
    """A query's raw loss; paths=None (a malformed or missing answer) scores 2 x R0's loss."""
    if paths is None:
        return MALFORMED_FACTOR * r0_query_loss
    return _query_loss(paths, truth)


def _mean_per_open_hour(record: Record, p: str) -> float:
    hours = sum(end - start for start, end in record.open.values())
    return sum(record.sales[p].values()) / hours if hours else 0.0


def scale(record: Record, p: str, floor: float = SCALE_FLOOR) -> float:
    """The product's mean units per open hour over the record, floored."""
    return max(floor, _mean_per_open_hour(record, p))


def r0_rate(record: Record, p: str, d: int, h: int) -> float:
    """R0's Poisson rate for product p at hour h of day d."""
    others = [e for e in record.open if e != d and record.open[e][0] <= h < record.open[e][1]]
    same = [e for e in others if e % 7 == d % 7]
    days = same if len(same) >= MIN_SAME_WEEKDAY else others
    if not days:
        return _mean_per_open_hour(record, p)
    return sum(record.units(p, e, h) for e in days) / len(days)


def r0_loss(record: Record, query: dict, truth) -> float:
    """R0's raw loss on a query: the exact Poisson CRPS summed over the scored hours."""
    p, d = query["p"], query["d"]
    return sum(crps_poisson(r0_rate(record, p, d, h), y) for h, y in zip(query["hours"], truth))


def scaled_total(losses, scales):
    """Sum of each query's loss divided by its scale."""
    return sum(loss / s for loss, s in zip(losses, scales))


def skill(total, reference_total):
    """1 - total / reference_total: 0 for R0's level, 1 for a perfect score, below 0 for worse.

    Where R0's total is 0 (R0 was exact, as the book arithmetic is on exactly counted products), no
    model can gain: a total of 0 too is R0's level, 0, and any loss scores as a missing answer would,
    1 - MALFORMED_FACTOR.
    """
    if reference_total == 0:
        return 0 if total == 0 else 1 - MALFORMED_FACTOR
    return 1 - total / reference_total


def _check_truth(truth, n_hours: int) -> None:
    if not (isinstance(truth, list) and len(truth) == n_hours
            and all(isinstance(y, int) and not isinstance(y, bool) and y >= 0 for y in truth)):
        raise ValueError("a truth must list one whole number of units at or above 0 per scored hour")


def score_case(record: Record, answer: ParsedAnswer, truths: dict[str, list[int]]) -> tuple[float, float]:
    """(model total, R0 total) of scaled losses over one case's queries.

    answer is invoera.answers.parse_answer_file's ParsedAnswer for this record (anything else: TypeError); truths maps
    each query id to its true units per scored hour. An answer that voids the case scores as malformed on every query.
    """
    given = entries_for(answer, record)
    model = reference = 0.0
    for q in record.queries:
        truth = truths[q["id"]]
        _check_truth(truth, len(q["hours"]))
        ref = r0_loss(record, q, truth)
        s = scale(record, q["p"])
        model += _entry_loss(given[q["id"]], truth, ref) / s
        reference += ref / s
    return model, reference


# cwm-events/1: the scores of paths and probabilities, and R0 for each part.

def _energy_accuracy(samples, y) -> float:
    return sum(math.dist(x, y) for x in samples) / len(samples)


def _energy_spread(samples) -> float:
    n = len(samples)
    if n < 2:
        raise ValueError("the fair energy score needs at least 2 samples")
    return sum(math.dist(samples[i], samples[j]) for i in range(n) for j in range(i + 1, n)) / (n * (n - 1))


def energy_fair(samples, y) -> float:
    """Fair energy score of N >= 2 sample vectors against the vector y:
    (1/N) sum_i |x_i - y| - (1/(2N(N-1))) sum_{i != j} |x_i - x_j|, Euclidean norm; below 0 by rounding counts 0."""
    return _floor0(_energy_accuracy(samples, y) - _energy_spread(samples))


def _vs_means(samples) -> list[tuple[int, int, float]]:
    """Per pair of positions i < j, the samples' mean |x_i - x_j|^(1/2)."""
    t = len(samples[0])
    return [(i, j, sum(math.sqrt(abs(x[i] - x[j])) for x in samples) / len(samples))
            for i in range(t) for j in range(i + 1, t)]


def _vs_score(means, y) -> float:
    return sum((math.sqrt(abs(y[i] - y[j])) - z) ** 2 / (j - i) for i, j, z in means)


def variogram(samples, y) -> float:
    """Variogram score of order 1/2 along a series, weights 1/|i - j|, plug-in mean (not the
    bias-corrected form, which gives a negative loss to samples with spread-out increments)."""
    return _vs_score(_vs_means(samples), y)


def block_loss(paths, truths, lam) -> float:
    """Mean over the truth draws of ES_F over each path's whole matrix (rows x times) plus lam x the
    sum over rows of the variogram score along the times (the energy part floored at 0, as energy_fair). Paths and
    truths are already scaled."""
    flat = [tuple(v for row in m for v in row) for m in paths]
    spread = _energy_spread(flat)
    rows = len(paths[0])
    means = [_vs_means([m[r] for m in paths]) for r in range(rows)] if lam else []
    total = 0.0
    for y in truths:
        loss = _floor0(_energy_accuracy(flat, tuple(v for row in y for v in row)) - spread)
        if lam:
            loss += lam * sum(_vs_score(means[r], y[r]) for r in range(rows))
        total += loss
    return total / len(truths)


def brier(prob, ys) -> float:
    """Mean Brier score of one probability over the truth draws (each 0 or 1)."""
    return sum((prob - y) ** 2 for y in ys) / len(ys)


def log_loss(prob, ys) -> float:
    """Mean log loss of one probability, clipped to [PROB_CLIP, 1 - PROB_CLIP], over the truth draws."""
    p = min(max(prob, PROB_CLIP), 1 - PROB_CLIP)
    return sum(-math.log(p if y else 1 - p) for y in ys) / len(ys)


def daily_scale(record: Record, p: str, floor: float = DAILY_FLOOR) -> float:
    """The product's mean units per open day over the record, floored."""
    return max(floor, sum(record.sales[p].values()) / len(record.open)) if record.open else floor


def revenue_scale(record: Record) -> float:
    """The mean revenue per open day, floored at DAILY_FLOOR times the median last shelf price."""
    last = [prices[-1][1] for prices in record.prices.values() if prices]
    floor = DAILY_FLOOR * statistics.median(last) if last else DAILY_FLOOR
    revenue = sum(q * record.price_at(p, slot) for p in record.products for slot, q in record.sales[p].items())
    return max(floor, revenue / len(record.open)) if record.open else floor


def _scaled(matrix, scales):
    return [[v / s for v in row] for row, s in zip(matrix, scales)]


def _first_slot(record: Record, d: int) -> int:
    hours = record.open_hours(d)
    return 24 * d + hours[0] if hours else 24 * d


def revenue_paths(record: Record, units_paths, h: int) -> list[list]:
    """Each path's daily revenue over the next h days: units times the shelf price in force at the
    day's first open slot (record, then plan)."""
    days = [record.days + j for j in range(h)]
    price = [[record.price_at(p, _first_slot(record, d)) for d in days] for p in record.products]
    return [[sum(units[i][j] * price[i][j] for i in range(len(record.products))) for j in range(h)]
            for units in units_paths]


def _open_slots(record: Record, start: int, end: int) -> int:
    """The number of open hour slots in [start, end)."""
    n = 0
    for d in range(start // 24, (end - 1) // 24 + 1):
        if d in record.open:
            lo, hi = record.open[d]
            n += max(0, min(24 * d + hi, end) - max(24 * d + lo, start))
    return n


def _off_sale_days(record: Record, p: str) -> set[int]:
    """Days with an open hour where p was off sale (avail 0), or, without avail, the no_stockout sign:
    a sale of p that day and none in its last two open hours."""
    out = set()
    for d in record.open:
        hours = record.open_hours(d)
        if "avail" in record.recorded:
            if any(not record.on_sale(p, 24 * d + h) for h in hours):
                out.add(d)
        elif (len(hours) > MIN_TRAILING_ZEROS and record.day_units(p, d) > 0
              and all(record.units(p, d, h) == 0 for h in hours[-MIN_TRAILING_ZEROS:])):
            out.add(d)
    return out


def remove_identifiable(record: Record, query: dict) -> bool:
    """A remove query is identifiable when the record shows p off sale on another day."""
    return bool(_off_sale_days(record, query["p"]) - {query["d"]})


def r0_remove(record: Record, query: dict) -> tuple[list[list[int]], int | None]:
    """R0 for remove, nothing substitutes: the other products' recorded units on d, and the baskets
    of d whose only product is p (None without baskets)."""
    p, d = query["p"], query["d"]
    units = [[record.units(x, d, h) for h in query["hours"]] for x in others(record, p)]
    if not record.has_baskets:
        return units, None
    return units, sum(1 for slot, items in record.baskets.values() if slot // 24 == d and items == {p})


def _on_sale_day(record: Record, p: str) -> int | None:
    if "avail" in record.recorded:
        ones = [slot for slot, v in record.avail[p] if v == 1]
        return ones[0] // 24 if ones else None
    return min(record.sales[p]) // 24 if record.sales[p] else None


def _bootstrap_index(case_id: str, qid: str, k: int, j: int, m: int) -> int:
    digest = hashlib.sha256(f"{case_id}|{qid}|{k}|{j}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % m


def r0_continue(record: Record, query: dict) -> list[tuple[list[list], list]]:
    """R0 for continue, the weekday block bootstrap: n paths of (units [products][h], cost [h]).

    Path k, day j (target day D = days + j) copies history day number
    sha256("case|qid|k|j")[:8] (big-endian) mod m of the open days with D's weekday, ascending (all
    open days if fewer than 2 share it). A product not yet on sale on that day takes its mean units
    per open day since it came on sale. Cost is that day's purchases plus D's planned expenses. A
    day the plan keeps closed has no units and only its planned expenses.
    """
    h, n = query["h"], query["n"]
    days = sorted(record.open)
    start = {p: _on_sale_day(record, p) for p in record.products}
    late = {}
    for p, s in start.items():
        since = [e for e in days if s is not None and e >= s]
        late[p] = sum(record.day_units(p, e) for e in since) / len(since) if since else 0
    bought = {}
    for p in record.products:
        for slot, q, c in record.purchases[p]:
            bought[slot // 24] = bought.get(slot // 24, 0) + q * c
    planned = {}
    for slot, v in record.plan_expenses:
        planned[slot // 24] = planned.get(slot // 24, 0) + v
    paths = []
    for k in range(n):
        units = [[0] * h for _ in record.products]
        cost = [0] * h
        for j in range(h):
            target = record.days + j
            cost[j] = planned.get(target, 0)
            if target not in record.plan_open:
                continue
            same = [e for e in days if e % 7 == target % 7]
            pool = same if len(same) >= 2 else days
            e = pool[_bootstrap_index(record.case["case"], query["id"], k, j, len(pool))]
            cost[j] += bought.get(e, 0)
            for i, p in enumerate(record.products):
                units[i][j] = record.day_units(p, e) if start[p] is not None and e >= start[p] else late[p]
        paths.append((units, cost))
    return paths


def _book(record: Record, p: str, t1: int, c1: int, t2: int, c2: int) -> int:
    """Count at t1 + deliveries in (t1, t2] - sales in [t1, t2) - count at t2: the units that left
    without a sale, as the books show them."""
    delivered = sum(q for slot, q in record.deliveries[p] if t1 < slot <= t2)
    sold = sum(q for slot, q in record.sales[p].items() if t1 <= slot < t2)
    return c1 + delivered - sold - c2


def r0_state_loss(record: Record, p: str, from_d: int) -> tuple[str, float]:
    """R0 for state_loss on p: ("point", x) or ("poisson", rate).

    The period runs from a, the first open slot from day from_d on, to e, the close of its last open
    day. With a count at or before a and one at or after e, the book arithmetic between the nearest
    two, pro-rated by open hours, is a point (exact counts make it the truth). Otherwise, with two
    counts or more, the same arithmetic from the first count to the last is a Poisson rate.
    Otherwise Poisson(SHRINK0 x LOSS_DAYS x the daily scale).
    """
    nominal = ("poisson", SHRINK0 * LOSS_DAYS * daily_scale(record, p))
    period = [d for d in sorted(record.open) if d >= from_d]
    if not period:
        return nominal
    a = 24 * period[0] + record.open[period[0]][0]
    e = 24 * period[-1] + record.open[period[-1]][1]
    hours = _open_slots(record, a, e)
    counts = record.counts[p]
    before = [c for c in counts if c[0] <= a]
    after = [c for c in counts if c[0] >= e]
    if before and after:
        (t1, c1), (t2, c2) = before[-1], after[0]
        span = _open_slots(record, t1, t2)
        return "point", max(0, _book(record, p, t1, c1, t2, c2)) * Fraction(hours, span)
    if len(counts) >= 2:
        (t1, c1), (t2, c2) = counts[0], counts[-1]
        span = _open_slots(record, t1, t2)
        if span:
            return "poisson", max(0, _book(record, p, t1, c1, t2, c2)) * hours / span
    return nominal


def _stockout_days(record: Record, p: str) -> set[int]:
    """Days the record shows p out: an open hour off sale or a count of 0 in open hours; with neither
    avail nor count recorded, the no_stockout sign."""
    if not {"avail", "count"} & record.recorded:
        return _off_sale_days(record, p)
    out = _off_sale_days(record, p) if "avail" in record.recorded else set()
    for slot, q in record.counts[p]:
        d = slot // 24
        if q == 0 and d in record.open and record.open[d][0] <= slot % 24 < record.open[d][1]:
            out.add(d)
    return out


def r0_event(record: Record, query: dict) -> float:
    """R0 for an event: (hits + w x prior) / (windows + w) over the record's sliding k-day windows,
    w = EVENT_PRIOR_WEIGHT; the prior alone when the record has no full window."""
    k = query["k"]
    if query["event"] == "stockout":
        signal = _stockout_days(record, query["p"])
    else:
        signal = {slot // 24 for slot, v in record.balances if v < query["v"]}
    windows = max(0, record.days - k + 1)
    hits = sum(1 for s in range(windows) if any(s <= d < s + k for d in signal))
    prior = EVENT_PRIOR[query["event"], k]
    return (hits + EVENT_PRIOR_WEIGHT * prior) / (windows + EVENT_PRIOR_WEIGHT)


@dataclass(frozen=True)
class Part:
    """One part of one query's score: the model's loss and R0's on the same truth."""
    qid: str
    scenario: str
    part: str
    h: int | None
    identifiable: bool
    model: float
    reference: float


def _parts_no_stockout(record, q, a, y):
    _check_truth(y, len(q["hours"]))
    s = scale(record, q["p"])
    ref = r0_loss(record, q, y) / s
    return [("crps", True, None if a is None else _query_loss(a, y) / s, ref)]


def _parts_remove(record, q, a, y):
    rows = others(record, q["p"])
    scales = [scale(record, x) for x in rows]
    truth = [_scaled(y["units"], scales)]
    lam = LAMBDA_VS["remove"]
    r0_units, r0_lost = r0_remove(record, q)
    point = _scaled(r0_units, scales)
    ident = remove_identifiable(record, q)
    out = [("units", ident, None if a is None else block_loss([_scaled(m, scales) for m in a["units"]], truth, lam),
            block_loss([point, point], truth, lam))]
    if record.has_baskets:
        d = daily_scale(record, q["p"])
        out.append(("lost", ident, None if a is None else crps_fair(a["lost"], y["lost"]) / d,
                    abs(r0_lost - y["lost"]) / d))
    return out


def _continue_blocks(record, h, units_paths, cost_paths):
    scales = [daily_scale(record, p) for p in record.products]
    s_r = revenue_scale(record)
    return {"units": [_scaled(m, scales) for m in units_paths],
            "revenue": [[[v / s_r for v in r]] for r in revenue_paths(record, units_paths, h)],
            "cost": [[[v / s_r for v in c]] for c in cost_paths]}


def _parts_continue(record, q, a, futures):
    h = q["h"]
    lam = LAMBDA_VS[h]
    scales = [daily_scale(record, p) for p in record.products]
    s_r = revenue_scale(record)
    truth = {"units": [_scaled(f["units"], scales) for f in futures],
             "revenue": [[[v / s_r for v in f["revenue"]]] for f in futures],
             "cost": [[[v / s_r for v in f["cost"]]] for f in futures]}
    r0 = r0_continue(record, q)
    ref = _continue_blocks(record, h, [u for u, _ in r0], [c for _, c in r0])
    mod = None if a is None else _continue_blocks(record, h, a["units"], a["cost"])
    return [(part, True, None if mod is None else block_loss(mod[part], truth[part], lam),
             block_loss(ref[part], truth[part], lam)) for part in ("units", "revenue", "cost")]


def _parts_state_loss(record, q, a, y):
    sums = {}
    for i, p in enumerate(record.products):
        d = LOSS_DAYS * daily_scale(record, p)
        kind, value = r0_state_loss(record, p, q["from_d"])
        ref = abs(value - y[i]) if kind == "point" else crps_poisson(value, y[i])
        model = None if a is None else crps_fair([path[i] for path in a["loss"]], y[i]) / d
        ident = len(record.counts[p]) >= 2
        m0, r0 = sums.get(ident, (0, 0))
        sums[ident] = (None if a is None else m0 + model, r0 + ref / d)
    return [("loss", ident, m, r) for ident, (m, r) in sorted(sums.items(), reverse=True)]


def _parts_event(record, q, a, ys):
    p0 = r0_event(record, q)
    return [("brier", True, None if a is None else brier(a, ys), brier(p0, ys)),
            ("log", True, None if a is None else log_loss(a, ys), log_loss(p0, ys))]


_PARTS = {"no_stockout": _parts_no_stockout, "remove": _parts_remove, "continue": _parts_continue,
          "state_loss": _parts_state_loss, "event": _parts_event}


def score_parts(record: Record, answer: ParsedAnswer, truths: dict, scenarios=None) -> list[Part]:
    """Every part of every query of one case, scored against its truth (see schema.check_truth); with scenarios (a
    collection of scenario names), only the queries of those scenarios, the others never computed.

    answer is invoera.answers.parse_answer_file's ParsedAnswer for this record (anything else: TypeError). A missing
    or malformed answer to a query scores MALFORMED_FACTOR x R0 on each of its parts; an answer that voids the case
    does so on every query.
    """
    given = entries_for(answer, record)
    out = []
    for q in record.queries:
        if scenarios is not None and q["scenario"] not in scenarios:
            continue
        for part, ident, model, ref in _PARTS[q["scenario"]](record, q, given[q["id"]], truths[q["id"]]):
            if model is None:
                model = MALFORMED_FACTOR * ref
            out.append(Part(q["id"], q["scenario"], part, q.get("h"), ident, model, ref))
    return out


def totals(parts, stratum=lambda part: TRACK[part.scenario]) -> dict:
    """Sum the parts into {stratum: {part: (model total, R0 total)}}; stratum maps a Part to a key."""
    out: dict = {}
    for x in parts:
        cell = out.setdefault(stratum(x), {})
        m, r = cell.get(x.part, (0, 0))
        cell[x.part] = (m + x.model, r + x.reference)
    return out


def _stratum_skills(strata: dict, weights: dict) -> list:
    values = []
    for cell in strata.values():
        cell = {part: mr for part, mr in cell.items() if mr != (0, 0)}
        if not cell:
            continue
        w = {part: weights[part] for part in cell}
        total = sum(w.values())
        values.append(sum(w[part] / total * skill(*cell[part]) for part in cell))
    return values


def track_skill(strata: dict, weights: dict):
    """The mean over strata of sum over parts of weight x (1 - model total / R0 total).

    The weights of the parts a stratum has are re-weighted to sum to 1 within it. A part whose model
    and R0 totals are both 0 carries no information and is left out like an absent part; a stratum
    left with no part is left out; with none at all the skill is 0, R0's level.
    """
    values = _stratum_skills(strata, weights)
    return sum(values) / len(values) if values else 0


def case_group(record: Record, tier_group):
    """The group a case is scored in: COLD for a cold-start case, whatever its tier, else its tier."""
    return COLD if is_cold_start(record) else tier_group


def stratum(part: Part, group) -> tuple:
    """The stratum a part is totalled in: its case's tier group, and for continue also the horizon."""
    return (group, part.h) if part.scenario == "continue" else (group,)


def track_skills(cases, identifiable_only: bool = False) -> dict:
    """Skill per track over scored cases, cases being (group, parts of one case) pairs, the group
    from case_group.

    Parts are totalled per track and stratum (group, or group x horizon for T3). A track's skill is
    (1 - COLD_WEIGHT) x the mean over the other strata + COLD_WEIGHT x the mean over the cold-start
    strata; when one side has no stratum, the other alone. identifiable_only keeps only the parts the
    record can identify (see Part.identifiable).
    """
    cells: dict = {}
    for group, parts in cases:
        for x in parts:
            if identifiable_only and not x.identifiable:
                continue
            cell = cells.setdefault(TRACK[x.scenario], {}).setdefault(stratum(x, group), {})
            m, r = cell.get(x.part, (0, 0))
            cell[x.part] = (m + x.model, r + x.reference)
    out = {}
    for track, strata in cells.items():
        warm = _stratum_skills({k: v for k, v in strata.items() if k[0] != COLD}, WEIGHTS[track])
        cold = _stratum_skills({k: v for k, v in strata.items() if k[0] == COLD}, WEIGHTS[track])
        if warm and cold:
            out[track] = (1 - COLD_WEIGHT) * sum(warm) / len(warm) + COLD_WEIGHT * sum(cold) / len(cold)
        elif warm or cold:
            values = warm or cold
            out[track] = sum(values) / len(values)
        else:
            out[track] = 0
    return out
