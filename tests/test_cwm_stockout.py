"""Which products a stockout query can name (invoera.schema.stockout_products), on hand-built records whose
eligible set is known by reading the rule: with avail recorded and without."""
import json
from pathlib import Path

from invoera import schema
from invoera.schema import KINDS_1, _pool_off_days, check_case, stockout_products

ORDER = {k: i for i, k in enumerate(KINDS_1)}
A, B, C, D, E = "p_000a", "p_000b", "p_000c", "p_000d", "p_000e"


def case(days, open_days, sales, avail=None, deliveries=(), hours=(8, 14)):
    """A cwm-events/1 case: open_days open from hours[0] to hours[1]; sales {p: [(d, h, q)]}; avail {p: [(slot, v)]}
    (None: avail not recorded); deliveries [(p, d)] at the day's opening. Prices are 100 throughout."""
    products = sorted(sales)
    first = 24 * min(open_days) + hours[0]
    events = [{"k": "open", "d": d, "from": hours[0], "to": hours[1]} for d in open_days]
    events += [{"k": "price", "t": first, "p": p, "v": 100} for p in products]
    events += [{"k": "sale", "t": 24 * d + h, "p": p, "q": q, "v": 100} for p in products for d, h, q in sales[p]]
    events += [{"k": "delivery", "t": 24 * d + hours[0], "p": p, "q": 5} for p, d in deliveries]
    recorded = ["open", "sale", "price"] + (["delivery"] if deliveries else [])
    if avail is not None:
        recorded.append("avail")
        for p in products:
            events += [{"k": "avail", "t": s, "p": p, "v": v} for s, v in avail.get(p, [(first, 1)])]

    def key(e):
        return (24 * e["d"], 0, "") if e["k"] == "open" else (e["t"], ORDER[e["k"]], e.get("p", ""))
    events.sort(key=key)
    return {"format": "cwm-events/1", "case": "c_00000000000000aa", "calendar": {"days": days, "weekday0": 0},
            "currency": {"code": "XTS", "minor": 100}, "recorded": recorded,
            "products": [{"p": p, "unit": "each"} for p in products], "events": events, "queries": []}


def eligible(c):
    return stockout_products(check_case(c))


def every_hour(days, until=lambda d: 14):
    return [(d, h, 1) for d in days for h in range(8, until(d))]


# The five shapes on one 30-day record. With avail, the record shows C off every afternoon and D out at the cut.
# Without, it cannot: C sells one a day at 9 and nothing later at its pace, and D's three quiet hours on the last day
# should have sold 3 x 27/28 = 2.9 units, below STOCKOUT_QUIET_UNITS (4).
def test_s1_recent_cut_and_chronic_with_and_without_avail():
    days = range(30)
    sales = {A: every_hour(days),                                   # always on: eligible
             B: [(d, 9, 1) for d in range(20)],                     # no sale in the last 7 open days
             C: [(d, 9, 1) for d in days],                          # one sale a day, early
             D: every_hour(days, lambda d: 14 if d < 29 else 10),   # stops early on the last day
             E: [(d, h, 1) for d in days if d % 5 for h in (11, 13)]}   # slow and intermittent: eligible
    av = {C: [x for d in days for x in ((24 * d + 8, 1), (24 * d + 10, 0))],
          D: [(8, 1), (24 * 29 + 10, 0)]}
    assert eligible(case(30, days, sales, av)) == [A, E]
    assert eligible(case(30, days, sales)) == [A, C, D, E]


# At most a tenth of the last 28 open days: 2 off days of 28 pass, 3 do not; with 10 open days, 1 passes, 2 do not.
def test_s2_a_tenth_of_the_window():
    def with_off(n_days, off):
        days = range(n_days)
        av = [(8, 1)]
        for d in off:
            av += [(24 * d + 12, 0), (24 * (d + 1) + 8, 1)]
        return case(n_days, days, {A: every_hour(days, lambda d: 12 if d in off else 14)}, {A: av})
    assert eligible(with_off(40, [30, 35])) == [A]
    assert eligible(with_off(40, [5, 6, 7, 30, 35])) == [A]          # off days before the window do not count
    assert eligible(with_off(40, [30, 33, 35])) == []
    assert eligible(with_off(10, [4])) == [A]
    assert eligible(with_off(10, [3, 4])) == []

    # without avail: 2 an hour, and on an off day nothing after 9, so 10 to 12 should have sold 3 x 2 x 25/28 = 5.4
    def till(off):
        days = range(40)
        return case(40, days, {A: [(d, h, 2) for d in days for h in ((8, 9) if d in off else range(8, 14))]})
    assert eligible(till([30, 35])) == [A]
    assert eligible(till([30, 33, 35])) == []
    assert eligible(till([5, 6, 7, 30, 35])) == [A]


# Days are open days: closed days neither count toward the 7 nor the 28.
def test_s3_open_days_only():
    days = [d for d in range(40) if d % 7 not in (5, 6)]            # two closed days a week: 30 open days
    assert (days[-8], days[-7]) == (30, 31)                         # 8 and 7 open days back, 10 and 9 calendar days
    assert eligible(case(40, days, {A: [(30, 11, 1), (30, 13, 1)], B: [(31, 11, 1), (31, 13, 1)]})) == [B]


# Without avail, a whole day without a sale is off sale only when it should have sold 4 or more.
def test_s4_whole_days_without_a_sale():
    days = range(30)

    def shop(per_hour, gaps):
        return case(30, days, {A: [(d, h, per_hour) for d in days if d not in gaps for h in range(8, 14)]})
    assert eligible(shop(1, [24, 26, 28])) == []      # 8 to 12 should have sold 5 x 25/28 = 4.5, three times
    assert eligible(shop(1, [24, 26])) == [A]         # two of 28: still eligible
    slow = case(30, days, {A: [(d, h, 1) for d in days if d not in (24, 26, 28) for h in (11, 13)]})
    assert eligible(slow) == [A]                      # 2 a day: an empty day should have sold 25/28, no sign


# Without avail, each day is judged on its own: no outage runs on, and deliveries change nothing.
def test_s5_days_on_their_own():
    days = range(30)
    short = {A: [(d, h, 2) for d in days if d not in (21, 22) for h in ((8, 9) if d == 20 else range(8, 14))]}
    assert eligible(case(30, days, short)) == []                                     # off on 20, 21, 22
    assert eligible(case(30, days, short, deliveries=[(A, 21)])) == []               # the same with a delivery
    two = {A: [(d, h, 2) for d in days if d != 21 for h in ((8, 9) if d == 20 else range(8, 14))]}
    assert eligible(case(30, days, two)) == [A]                                      # off on 20 and 21 only


# Without avail, the last open hour is left out (a till may ring sales at the close).
def test_s6_the_last_hour_is_left_out():
    days = range(30)
    lump = {A: [(d, h, 2) for d in days for h in ((8, 13) if d in (23, 25, 27) else range(8, 14))]}
    assert eligible(case(30, days, lump)) == []       # quiet 9 to 12 at 2 x 25/28 an hour, whatever the close shows
    late = {A: [(d, h, 2) for d in days for h in ((8, 12) if d in (23, 25, 27) else range(8, 14))]}
    assert eligible(case(30, days, late)) == [A]      # a sale in the last hour of the stretch: nothing quiet after it
    lone = {A: [(d, 13, 1) for d in days]}
    assert eligible(case(30, days, lone)) == [A]      # only ever sells at the close: its pace in 8 to 12 is 0


# With avail, on sale at the cut means on sale in the last open hour: a product that sells out during it is
# still eligible (its avail of 0 falls at the closing slot); one that sold out an hour earlier is not.
def test_s7_the_cut_is_the_last_open_hour():
    days = range(30)
    sales = {A: every_hour(days)}
    assert eligible(case(30, days, sales, {A: [(8, 1), (24 * 29 + 14, 0)]})) == [A]
    early = {A: every_hour(days, lambda d: 14 if d < 29 else 13)}
    assert eligible(case(30, days, early, {A: [(8, 1), (24 * 29 + 13, 0)]})) == []


# Short days: a day of one open hour has no stretch; one of two has its first hour.
def test_s8_short_days():
    days = range(30)
    busy = {A: [(d, h, 5) for d in days if d not in (24, 26, 28) for h in (8, 9)]}
    assert eligible(case(30, days, busy, hours=(8, 10))) == []      # 8 should have sold 5 x 25/28 = 4.5
    one = {A: [(d, 8, 5) for d in days if d not in (24, 26, 28)]}
    assert eligible(case(30, days, one, hours=(8, 9))) == [A]       # nothing to judge


# The threshold is exact and inclusive: 12 of 28 days sell 1 at 8 only, the other 16 sell x at 11 and y at 12;
# on the 12 days hours 11 and 12 should have sold (x + y) x 16/28, which is 4 exactly when x + y = 7.
def test_s9_the_threshold_is_exact():
    days = range(28)
    off = set(range(0, 24, 2))

    def offs(x, y):
        sales = {A: [(d, 8, 1) for d in off] + [(d, h, q) for d in days if d not in off for h, q in ((11, x), (12, y))]}
        record = check_case(case(28, days, sales))
        return _pool_off_days(record, A, list(days))
    assert offs(3, 4) == off
    assert offs(3, 3) == set()


def test_the_toy_stockout_query_names_an_eligible_product():
    record = check_case(json.loads(Path(schema.__file__).with_name("toy_case_1.json").read_text()))
    asked = [q["p"] for q in record.queries if q.get("event") == "stockout"]
    assert asked and set(asked) <= set(stockout_products(record))


def test_the_rule_is_in_the_format_text():
    text = schema.__doc__
    assert "stockout_products(record)" in text and "whatever" not in text
    for name in ("STOCKOUT_RECENT_DAYS", "STOCKOUT_WINDOW_DAYS", "STOCKOUT_QUIET_UNITS"):
        assert name in text
    assert (schema.STOCKOUT_RECENT_DAYS, schema.STOCKOUT_WINDOW_DAYS, schema.STOCKOUT_QUIET_UNITS) == (7, 28, 4)
