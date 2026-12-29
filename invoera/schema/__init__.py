"""The event formats cwm-events/0 and /1, the answer formats cwm-answer/0 and /1, and cwm-truth/1.

A case is one JSON object: a small business's record, hour by hour, and the questions asked
about it. Time is an integer hour slot t = 24*d + h, where d is the day (from 0) and h the local
hour (0 to 23); a record at t covers [t, t+1).

  python -m invoera.schema <case.json> [<answer.json>]

checks a case (and an answer to it) and prints "ok" or one line saying what is wrong.

Event kinds, in their canonical order within a slot:
  open      day d trades in hours from <= h < to; a day with no open record is closed
  sale      q >= 1 units of p rung by the till in slot t at unit price v (one record per t, p, v).
            The till's log, not a census of what left the shelf: a sale can be rung as another
            product or quantity, keyed at a later open hour of the same day than it was made, or
            not rung at all (the till was down: open hours with no record while the cash is still
            taken, so balances include it). None of these is marked in the case
  price     the shelf price of p from t until its next price record (v > 0, minor units)
  count     the stock of p counted at the start of slot t, after that slot's deliveries, before
            trading. A count is what was counted: it can be wrong, and counts need not be daily
            nor cover every product. "Complete" means every count taken is recorded
  delivery  q >= 1 units of p received at the start of slot t, as entered from the delivery note:
            a note can be entered twice, a day late, or for more than arrived
  avail     from t on, p is (v = 1) or is not (v = 0) on sale: one record per product at the
            first open slot, then one per change
open, sale and price are always recorded; the others only when listed in "recorded". A kind
listed there is complete as a log: every record the business made of that kind is in the case,
and a record can be wrong only in the ways its kind states. A kind not listed means "not
recorded", never "did not happen". Truths are about what happened, not what was recorded: units
are the units sold, rung or not, at the hour they were sold.
Readers ignore event kinds and fields they do not know.

Events are sorted by slot (an open record sorts at 24*d), then by kind in the order above, then
by product.

cwm-events/1 keeps every rule of /0 and adds:
  purchase  q >= 1 units of p invoiced by a supplier at slot t at unit cost c >= 1 (one per t, p)
  expense   a payment v >= 1 at slot t that buys no stock: rent, wages, repairs (one per slot)
  balance   the cash position (till and bank) at the start of slot t, any integer (one per slot)
  b         on every sale when "basket" is in "recorded": the visit it belongs to. Lines of one
            visit share b and the slot; one record per (t, p, v, b)
  plan      a case field: the next PLAN_DAYS days as the business has scheduled them, with open,
            price (only at a day's first open slot) and expense records
These kinds sort after avail, expense and balance as product "". In /1 every sale is at the shelf
price in force. A /0 case still ignores the /1 kinds, as any reader ignores kinds it does not know.

Scenarios (every query has an id; n is the number of sampled paths, PATHS):
  no_stockout  {p, d, hours, n}: the hourly units of p sold on day d had p been available all day.
               hours run from h_last, the last hour of d with a recorded sale of p, to the close
               (every open hour of d if p sold nothing that day); p sold nothing in at least the
               last two open hours of d. Answer: paths [n][hours].
  remove       {p, d, hours, n} (/1): the hourly units of every other product on day d had p been
               off sale all of d, and the visits lost. hours are every open hour of d; p was on
               sale through them and sold on d. Answer: units [n][products - 1][hours] in the
               case's product order without p, and lost [n] when baskets are recorded.
  continue     {h, n} (/1): the next h days (h in HORIZONS) under the plan. Answer: units
               [n][products][h] and cost [n][h], cost being purchases plus expenses. Revenue is
               not answered: it is units times the planned shelf price.
  state_loss   {from_d, n} (/1): the units of each product lost to theft or waste over the
               last LOSS_DAYS days, from_d = days - LOSS_DAYS; asked only where deliveries are
               recorded. Errors in the books (a delivery note entered twice, late or for more
               than arrived, a miscount, a sale the till missed or rang as another product) are
               not loss. Answer: loss [n][products].
  event        {event, k, p or v} (/1): the probability that, within the next k days (k in
               EVENT_DAYS), p is out of stock ("stockout", below), or the cash position at a
               day's close is below v ("cash_below", v fixed by cash_threshold from the record's
               cash now, its recent pace and spread, and the plan). Answer: prob.
Every value in an answer is an integer or a finite float that is 0 or at least 2.2250738585072014e-308 in size
(no subnormal), units and loss in [0, 1e6], cost in [0, 1e12], prob in [0, 1]. The file is read by
invoera.answers.parse_answer_file, in the one layout invoera.answers.answer_bytes writes: no whitespace (one final
line feed allowed), each number in Python's shortest repr of its value, an entry only for a query of the case with
only its scenario's keys, each array exactly of its shape, a count (COUNT_KEYS) whole and at most COUNT_CHARS
characters, any other number at most FLOAT_CHARS. Anything else voids the whole case, so leave out what a scenario
does not use (lost in a case without baskets); a number out of its range marks only its query malformed.
A case is refused when its complete answer would hold more than ANSWER_VALUES_MAX numbers (case_values), or take
more than ANSWER_BYTES_MAX bytes written compactly with every number at its longest (case_answer_bytes), or when its
case id or a query id is a string an answer file cannot hold (invoera.answers.readable_string: at most 64 of A-Z
a-z 0-9 _ . / : -), so every answer to a case that loads fits the answer file's limits.

The stockout event. With D = calendar.days, the next k days are days D to D+k-1, closed days
included. The event happens when the stock of p is 0 at the start of an hour the shop is open on
one of them: the units of p the shop holds at the start of that slot, after the slot's deliveries
and before trading, as a correct count would find them (not as counted or recorded). It is about
the shelf, not the shop's intent: a product the shop no longer reorders counts when it sells out,
and so does one that is out at the cut and not restocked by the next opening. A product that
sells its last unit in a day's last open hour and is restocked before the next open hour does
not count.

Which products a stockout query can name: those the record does not already settle,
stockout_products(record), in product order. p can be named when, over the case's open days:
  - p has a sale on one of the last STOCKOUT_RECENT_DAYS open days;
  - p is on sale at the cut: with avail recorded, on sale in the last open hour of the record;
    without, the last open day is not an off-sale day of p;
  - p is off sale on at most a tenth of the last STOCKOUT_WINDOW_DAYS open days (of every open
    day when the record has fewer).
An open day is an off-sale day of p, for this rule:
  - with avail recorded: when p is off sale at one of its open hours;
  - without avail: when p's quiet stretch at the end of the day should, at p's usual pace, have
    sold STOCKOUT_QUIET_UNITS or more units. The stretch is the day's open hours but the last one
    (a till may ring some sales at the close) that come after p's last sale among them, or all of
    them when p sold nothing there. p's usual pace in an hour of the day is its units in that
    hour over the last STOCKOUT_WINDOW_DAYS open days, divided by the number of those days open
    in that hour (0 when none is), summed exactly over the stretch's hours. A slow seller's quiet
    evening is no sign; a fast seller's quiet afternoon is.
The rule reads the record only. Each stockout query draws its p uniformly from these products,
independently of the other queries and of anything the record does not show, so being asked
tells nothing a model could not read from the record. Validators do not re-derive it.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from invoera.safetext import safe_text

FORMAT = "cwm-events/0"
FORMAT_1 = "cwm-events/1"
FORMATS = (FORMAT, FORMAT_1)
ANSWER_FORMAT = "cwm-answer/0"
ANSWER_FORMAT_1 = "cwm-answer/1"
ANSWER_FORMATS = (ANSWER_FORMAT, ANSWER_FORMAT_1)
TRUTH_FORMAT = "cwm-truth/1"
KINDS = ("open", "sale", "price", "count", "delivery", "avail")
KINDS_1 = KINDS + ("purchase", "expense", "balance")
ALWAYS = frozenset({"open", "sale", "price"})
SCENARIOS = ("no_stockout",)
SCENARIOS_1 = ("no_stockout", "remove", "continue", "state_loss", "event")
EVENTS = ("stockout", "cash_below")
PATHS = 100              # n: sampled paths per query
QUERY_WINDOW_DAYS = 14   # day queries are about the last 14 days of the record
MIN_TRAILING_ZEROS = 2   # open hours at the end of a no_stockout day with no sale of p
VALUE_CAP = 1e6
# The most numbers a complete answer to one case may hold (case_values): a case over it is refused, so every answer
# and the time to score it stay within one bound. The pool's largest case (40 products, 16 open hours, a 28-day
# continue query, a remove query with baskets, state_loss and 6 events) holds 181,306; rounded up.
ANSWER_VALUES_MAX = 200_000
# The most bytes an answer file to one case may take (case_answer_bytes: the longest file the answer reader accepts
# for the case), and so the largest answer file read (invoera.answers.LIMITS["answer_max_bytes"]); a case over it is
# refused too. The pool's largest case takes at most 1,873,522 bytes; the same shape at ANSWER_VALUES_MAX (44
# products, 199,306 numbers) 2,055,122, so 2 MiB, the smallest whole MiB above it. Rows shorter than the pool's (a
# remove query on a day open one hour, a 1-day continue query, hundreds of products) cost more bytes per number, up
# to 2,402,400 at ANSWER_VALUES_MAX: such a case is refused here, and the pool never makes one.
ANSWER_BYTES_MAX = 2 * 1024 * 1024
# The longest number the answer reader accepts in each place (invoera.answers: a number is written as Python's
# shortest repr writes it, so its length follows from its value). A count (the arrays under COUNT_KEYS) is a whole
# number written in at most COUNT_CHARS characters ("1000000" or "1000000.0", VALUE_CAP); any other number (cost,
# lost, prob) at most FLOAT_CHARS, the longest repr of any float ("-2.2250738585072014e-308": a value below 0 is
# read, and marks its query malformed).
COUNT_KEYS = frozenset({"paths", "units", "loss"})
COUNT_CHARS = 9
FLOAT_CHARS = 24
# The most draws a truth file may hold (check_truth): the generator's (16) futures per case. A step's time grows
# with them (each loss runs over every draw), so ANSWER_SECONDS is measured at this many.
TRUTH_DRAWS_MAX = 16
MONEY_CAP = 1e12
PLAN_DAYS = 28
HORIZONS = (1, 7, 28)
EVENT_DAYS = (7, 14, 28)
LOSS_DAYS = 7
COLD_START_DAYS = (3, 13)       # history length of a cold-start case
CASH_WINDOW_DAYS = 14                     # cash_below: the record's last days that set the pace and spread
CASH_Z_PERCENT = {7: 65, 14: 85, 28: 115}  # cash_below with window k: v sits this % of the spread below the pace
STOCKOUT_RECENT_DAYS = 7      # a stockout query's p sold on one of the record's last 7 open days
STOCKOUT_WINDOW_DAYS = 28     # and was off sale on at most a tenth of its last 28 open days
STOCKOUT_QUIET_UNITS = 4      # without avail, a day is off sale when p's quiet end of day should have sold 4

_CASE_ID = re.compile(r"c_[0-9a-f]{16}")
_PRODUCT_ID = re.compile(r"p_[0-9a-f]{4}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class CaseError(ValueError):
    """A case that does not follow its format. The message is one line."""


class AnswerError(ValueError):
    """An answer that voids the whole case (unparseable, wrong case, duplicate query id)."""


class TruthError(ValueError):
    """A truth file that does not fit its case. The message is one line."""


@dataclass
class Record:
    """A checked case, indexed for scoring."""
    case: dict
    days: int
    weekday0: int
    products: list[str]
    open: dict[int, tuple[int, int]]                                   # day -> (from, to)
    sales: dict[str, dict[int, int]] = field(default_factory=dict)    # p -> slot -> units
    queries: list[dict] = field(default_factory=list)
    format: str = FORMAT
    recorded: frozenset = frozenset()
    prices: dict[str, list[tuple[int, int]]] = field(default_factory=dict)     # p -> [(slot, v)]
    avail: dict[str, list[tuple[int, int]]] = field(default_factory=dict)      # p -> [(slot, v)]
    counts: dict[str, list[tuple[int, int]]] = field(default_factory=dict)     # p -> [(slot, q)]
    deliveries: dict[str, list[tuple[int, int]]] = field(default_factory=dict)  # p -> [(slot, q)]
    purchases: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)  # p -> [(slot, q, c)]
    expenses: list[tuple[int, int]] = field(default_factory=list)              # [(slot, v)]
    balances: list[tuple[int, int]] = field(default_factory=list)              # [(slot, v)]
    baskets: dict[int, tuple[int, frozenset]] = field(default_factory=dict)    # b -> (slot, products)
    plan_open: dict[int, tuple[int, int]] = field(default_factory=dict)
    plan_prices: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    plan_expenses: list[tuple[int, int]] = field(default_factory=list)
    has_plan: bool = False

    def open_hours(self, d: int) -> list[int]:
        start, end = self.open.get(d, self.plan_open.get(d, (0, 0)))
        return list(range(start, end))

    def units(self, p: str, d: int, h: int) -> int:
        return self.sales[p].get(24 * d + h, 0)

    def day_units(self, p: str, d: int) -> int:
        return sum(self.units(p, d, h) for h in self.open_hours(d))

    def price_at(self, p: str, slot: int) -> int:
        """The shelf price of p in force at slot (record, then plan); 0 if p never had one."""
        v = 0
        for s, price in self.prices.get(p, []) + self.plan_prices.get(p, []):
            if s <= slot:
                v = price
        return v

    def on_sale(self, p: str, slot: int) -> bool:
        """Whether p is on sale at slot; always true when avail is not recorded."""
        if "avail" not in self.recorded:
            return True
        state = 0
        for s, v in self.avail[p]:
            if s <= slot:
                state = v
        return state == 1

    @property
    def has_baskets(self) -> bool:
        return self.format == FORMAT_1 and "basket" in self.recorded


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


_ID_RULE = "id must be a string an answer file can hold (invoera.answers.readable_string: at most 64 characters, " \
           "each one of A-Z a-z 0-9 _ . / : -)"


def _readable_id(x) -> bool:
    """The answer reader's own rule for a string (invoera.answers.readable_string): an answer names its case and each
    query by these ids, so a case whose ids it cannot hold could never be answered."""
    from invoera.answers import readable_string   # imported here: invoera.answers imports this module
    return readable_string(x)


def _need(cond: bool, where: str, message: str) -> None:
    if not cond:
        raise CaseError(f"{where}: {message}")


def _get_int(obj: dict, key: str, where: str, lo: int | None, hi: int | None = None) -> int:
    x = obj.get(key)
    ok = _int(x) and (lo is None or x >= lo) and (hi is None or x <= hi)
    if lo is None:
        bound = "" if hi is None else f" of at most {hi}"
    else:
        bound = f" from {lo} to {hi}" if hi is not None else f" of at least {lo}"
    _need(ok, where, f"{key} must be an integer{bound}, got {x!r}")
    return x


def scored_hours(record: Record, p: str, d: int) -> list[int]:
    """The scored hours of a no_stockout query: from h_last to the close, or the whole day."""
    hours = record.open_hours(d)
    sold = [h for h in hours if record.units(p, d, h) > 0]
    return hours[hours.index(sold[-1]):] if sold else hours


def cash_threshold(record: Record, k: int) -> int:
    """The v of a cash_below query with window k: the lowest close of the next k days if the shop kept the
    pace of its recent record, less a share of its day-to-day spread. All in integers, from the case alone:

      now      the last balance, plus every sale (q v), less every purchase (q c) and expense at or after
               its slot: the cash the record says the shop holds at the end of its history
      window   the record's last CASH_WINDOW_DAYS days, never day 0 (a first day can carry the opening
               stock); day 0 alone when the record has one day. n days, of which o are open
      S, P     the sales and the purchases of the window; f_d each window day's sales less purchases less
               expenses
      path     c_j = now - E_j + floor(O_j S / o) - floor(j P / n) for j = 1..k, where E_j is the plan's
               expenses and O_j its open days over its first j days (the sales term is 0 when o = 0)
      spread   floor(sqrt(k (n sum f_d^2 - (sum f_d)^2)))
      v        min_j c_j - floor(CASH_Z_PERCENT[k] spread / (100 n))

    The pace is a crude forecast on purpose: a model that only repeats it states the same probability for
    every case. What the event rewards is knowing where the pace is wrong: invoices falling due, the plan's
    rent days, a cost rise, a trend. A fixed distance below the balance was settled by the end state
    instead, since a shop's drift over k days dwarfs its day-to-day noise.
    """
    t_b, now = record.balances[-1]
    days = record.days
    sold, bought, spent = [0] * days, [0] * days, [0] * days
    for p, by_slot in record.sales.items():
        prices, i, price = record.prices.get(p, []), 0, 0
        for slot in sorted(by_slot):
            while i < len(prices) and prices[i][0] <= slot:
                price, i = prices[i][1], i + 1
            sold[slot // 24] += by_slot[slot] * price
            now += by_slot[slot] * price if slot >= t_b else 0
    for rows in record.purchases.values():
        for slot, q, c in rows:
            bought[slot // 24] += q * c
            now -= q * c if slot >= t_b else 0
    for slot, v in record.expenses:
        spent[slot // 24] += v
        now -= v if slot >= t_b else 0
    first = max(1, days - CASH_WINDOW_DAYS) if days > 1 else 0
    window = range(first, days)
    n, o = len(window), sum(1 for d in window if d in record.open)
    s, pur = sum(sold[d] for d in window), sum(bought[d] for d in window)
    f = [sold[d] - bought[d] - spent[d] for d in window]
    planned = [0] * PLAN_DAYS
    for slot, v in record.plan_expenses:
        planned[slot // 24 - days] += v
    low, e_j, o_j = None, 0, 0
    for j in range(1, k + 1):
        e_j += planned[j - 1]
        o_j += (days + j - 1) in record.plan_open
        c = now - e_j + (o_j * s // o if o else 0) - j * pur // n
        low = c if low is None else min(low, c)
    spread = math.isqrt(k * (n * sum(x * x for x in f) - sum(f) ** 2))
    return low - CASH_Z_PERCENT[k] * spread // (100 * n)


def _pool_off_days(record: Record, p: str, days: list[int]) -> set[int]:
    """The open days that are off-sale days of p for stockout_products (not R0's signal)."""
    if "avail" in record.recorded:
        return {d for d in days if any(not record.on_sale(p, 24 * d + h) for h in record.open_hours(d))}
    units: dict[int, int] = {}
    seen: dict[int, int] = {}
    for d in days[-STOCKOUT_WINDOW_DAYS:]:
        for h in record.open_hours(d):
            units[h] = units.get(h, 0) + record.units(p, d, h)
            seen[h] = seen.get(h, 0) + 1
    pace = {h: Fraction(units[h], seen[h]) for h in seen}
    out: set[int] = set()
    for d in days:
        stretch = record.open_hours(d)[:-1]
        sold = [h for h in stretch if record.units(p, d, h) > 0]
        if sold:
            stretch = [h for h in stretch if h > sold[-1]]
        if sum((pace.get(h, Fraction(0)) for h in stretch), Fraction(0)) >= STOCKOUT_QUIET_UNITS:
            out.add(d)
    return out


def stockout_products(record: Record) -> list[str]:
    """The products a stockout query can name (see the module text), in the case's product order."""
    days = sorted(record.open)
    if not days:
        return []
    recent, window, last = days[-STOCKOUT_RECENT_DAYS:], days[-STOCKOUT_WINDOW_DAYS:], days[-1]
    out = []
    for p in record.products:
        if not any(record.day_units(p, d) > 0 for d in recent):
            continue
        off = _pool_off_days(record, p, days)
        on_at_cut = (record.on_sale(p, 24 * last + record.open[last][1] - 1) if "avail" in record.recorded
                     else last not in off)
        if on_at_cut and 10 * sum(d in off for d in window) <= len(window):
            out.append(p)
    return out


def is_cold_start(record: Record) -> bool:
    """A cold-start case: at most COLD_START_DAYS[1] days of history. Decided from the record alone."""
    return record.days <= COLD_START_DAYS[1]


def _check_header(case) -> tuple[str, int, int, list[str], list]:
    _need(isinstance(case, dict), "case", "must be a JSON object")
    fmt = case.get("format")
    _need(fmt in FORMATS, "case", f"format must be {FORMAT!r} or {FORMAT_1!r}, got {fmt!r}")
    cid = case.get("case")
    _need(isinstance(cid, str) and _CASE_ID.fullmatch(cid) is not None, "case",
          f"case id must be c_ and 16 hex digits, got {cid!r}")
    _need(_readable_id(cid), "case", _ID_RULE)
    cal = case.get("calendar")
    _need(isinstance(cal, dict), "calendar", "must be an object")
    days = _get_int(cal, "days", "calendar", 1)
    weekday0 = _get_int(cal, "weekday0", "calendar", 0, 6)
    cur = case.get("currency")
    _need(isinstance(cur, dict) and isinstance(cur.get("code"), str) and cur["code"] != "",
          "currency", "must be an object with a non-empty code")
    _get_int(cur, "minor", "currency", 1)
    recorded = case.get("recorded")
    _need(isinstance(recorded, list) and all(isinstance(k, str) for k in recorded)
          and len(set(recorded)) == len(recorded), "recorded", "must be a list of distinct kinds")
    _need(ALWAYS <= set(recorded), "recorded", "must list open, sale and price")
    products = case.get("products")
    _need(isinstance(products, list) and products != [], "products", "must be a non-empty list")
    ids = []
    for i, prod in enumerate(products):
        where = f"products[{i}]"
        _need(isinstance(prod, dict), where, "must be an object")
        pid = prod.get("p")
        _need(isinstance(pid, str) and _PRODUCT_ID.fullmatch(pid) is not None, where,
              f"p must be p_ and 4 hex digits, got {pid!r}")
        _need(pid not in ids, where, f"product {pid} is listed twice")
        _need(prod.get("unit") == "each", where, f"unit must be 'each', got {prod.get('unit')!r}")
        ids.append(pid)
    return fmt, days, weekday0, ids, recorded


def _check_events(case: dict, record: Record, recorded: list) -> None:
    v1 = record.format == FORMAT_1
    kinds = KINDS_1 if v1 else KINDS
    units_cap = int(VALUE_CAP) if v1 else None   # /1 caps quantities and money; /0 is left as it was
    money_cap = int(MONEY_CAP) if v1 else None
    order = {kind: i for i, kind in enumerate(kinds)}
    known = set(record.products)
    days = record.days
    events = case.get("events")
    _need(isinstance(events, list), "events", "must be a list")
    seen: set = set()
    last_key = None
    sale_events: list[tuple[str, int, str, int]] = []
    for i, ev in enumerate(events):
        where = f"events[{i}]"
        _need(isinstance(ev, dict), where, "must be an object")
        kind = ev.get("k")
        _need(isinstance(kind, str), where, "k must be a string")
        if kind not in order:
            continue  # a later kind: readers ignore it
        _need(kind in recorded, where, f"kind {kind!r} is not listed in recorded")
        if kind == "open":
            d = _get_int(ev, "d", where, 0, days - 1)
            start = _get_int(ev, "from", where, 0, 23)
            end = _get_int(ev, "to", where, start + 1, 24)
            _need(d not in record.open, where, f"day {d} has two open records")
            record.open[d] = (start, end)
            key, slot, p = (24 * d, 0, ""), 24 * d, None
        else:
            slot = _get_int(ev, "t", where, 0, 24 * days - 1)
            if kind in ("expense", "balance"):
                p = ""
            else:
                p = ev.get("p")
                _need(isinstance(p, str) and p in known, where, f"product {p!r} is not in products")
            key = (slot, order[kind], p)
        _need(last_key is None or key >= last_key, where,
              "events are not in order (slot, then kind, then product)")
        last_key = key
        if kind == "open":
            continue
        if kind == "sale":
            q = _get_int(ev, "q", where, 1, units_cap)
            v = _get_int(ev, "v", where, 1, money_cap)
            ident = (kind, slot, p, v)
            if record.has_baskets:
                b = _get_int(ev, "b", where, 0)
                ident = (kind, slot, p, v, b)
                if b in record.baskets:
                    bslot, bset = record.baskets[b]
                    _need(bslot == slot, where, f"basket {b} has lines at t={bslot} and t={slot}")
                    record.baskets[b] = (slot, bset | {p})
                else:
                    record.baskets[b] = (slot, frozenset({p}))
            elif v1:
                _need("b" not in ev, where, "b is given but basket is not recorded")
            start, end = record.open.get(slot // 24, (0, 0))
            _need(start <= slot % 24 < end, where, f"sale at t={slot} is outside the open hours of day {slot // 24}")
            sale_events.append((where, slot, p, v))
            record.sales[p][slot] = record.sales[p].get(slot, 0) + q
        elif kind == "price":
            record.prices[p].append((slot, _get_int(ev, "v", where, 1, money_cap)))
            ident = (kind, slot, p)
        elif kind == "count":
            record.counts[p].append((slot, _get_int(ev, "q", where, 0, units_cap)))
            ident = (kind, slot, p)
        elif kind == "delivery":
            record.deliveries[p].append((slot, _get_int(ev, "q", where, 1, units_cap)))
            ident = (kind, slot, p)
        elif kind == "avail":
            v = _get_int(ev, "v", where, 0, 1)
            state = record.avail[p][-1][1] if record.avail[p] else None
            _need(state != v, where, f"avail of {p} at t={slot} does not change it")
            record.avail[p].append((slot, v))
            ident = (kind, slot, p)
        elif kind == "purchase":
            record.purchases[p].append((slot, _get_int(ev, "q", where, 1, units_cap),
                                        _get_int(ev, "c", where, 1, money_cap)))
            ident = (kind, slot, p)
        elif kind == "expense":
            record.expenses.append((slot, _get_int(ev, "v", where, 1, money_cap)))
            ident = (kind, slot)
        else:  # balance
            record.balances.append((slot, _get_int(ev, "v", where, -money_cap, money_cap)))
            ident = (kind, slot)
        what = f"{kind} record for {p} at t={slot}" if p else f"{kind} record at t={slot}"
        _need(ident not in seen, where, f"duplicate {what}")
        seen.add(ident)

    if "avail" in recorded:
        _need(record.open != {}, "events", "avail is recorded but no day is open")
        d0 = min(record.open)
        first_slot = 24 * d0 + record.open[d0][0]
        for p in record.products:
            firsts = record.avail[p]
            _need(firsts != [] and firsts[0][0] == first_slot, "events",
                  f"{p} needs its first avail record at the first open slot t={first_slot}")
        for where, slot, p, _ in sale_events:  # avail applies from its own slot, so check after the loop
            _need(record.on_sale(p, slot), where, f"sale of {p} at t={slot} while it is not on sale")
    if v1:
        for where, slot, p, v in sale_events:
            shelf = record.price_at(p, slot)
            _need(v == shelf, where, f"sale of {p} at t={slot} is at {v}, not the shelf price {shelf}")


def _check_plan(case: dict, record: Record) -> None:
    plan = case.get("plan")
    if plan is None:
        return
    _need(isinstance(plan, dict) and plan.get("days") == PLAN_DAYS and isinstance(plan.get("events"), list),
          "plan", f"must be an object with days {PLAN_DAYS} and a list of events")
    record.has_plan = True
    first, last = record.days, record.days + PLAN_DAYS - 1
    order = {"open": 0, "price": 1, "expense": 2}
    known = set(record.products)
    last_key = None
    seen: set = set()
    for i, ev in enumerate(plan["events"]):
        where = f"plan.events[{i}]"
        _need(isinstance(ev, dict) and isinstance(ev.get("k"), str) and ev["k"] in order, where,
              "must be an open, price or expense record")
        kind = ev["k"]
        if kind == "open":
            d = _get_int(ev, "d", where, first, last)
            start = _get_int(ev, "from", where, 0, 23)
            end = _get_int(ev, "to", where, start + 1, 24)
            _need(d not in record.plan_open, where, f"day {d} has two open records")
            record.plan_open[d] = (start, end)
            key, ident = (24 * d, 0, ""), None
        else:
            slot = _get_int(ev, "t", where, 24 * first, 24 * last + 23)
            v = _get_int(ev, "v", where, 1, int(MONEY_CAP))
            if kind == "price":
                p = ev.get("p")
                _need(isinstance(p, str) and p in known, where, f"product {p!r} is not in products")
                d = slot // 24
                _need(d in record.plan_open and slot == 24 * d + record.plan_open[d][0], where,
                      f"a planned price must be at the first open slot of an open day, got t={slot}")
                record.plan_prices[p].append((slot, v))
            else:
                p = ""
                record.plan_expenses.append((slot, v))
            key, ident = (slot, order[kind], p), (kind, slot, p)
        _need(last_key is None or key >= last_key, where,
              "plan events are not in order (slot, then kind, then product)")
        last_key = key
        _need(ident is None or ident not in seen, where, f"duplicate planned {kind} at t={key[0]}")
        seen.add(ident)


def _check_day_query(q: dict, record: Record, where: str, scenario: str) -> tuple:
    p = q.get("p")
    _need(isinstance(p, str) and p in record.sales, where, f"product {p!r} is not in products")
    d = _get_int(q, "d", where, max(0, record.days - QUERY_WINDOW_DAYS), record.days - 1)
    _need(q.get("n") == PATHS, where, f"n must be {PATHS}, got {q.get('n')!r}")
    open_hours = record.open_hours(d) if d in record.open else []
    if scenario == "no_stockout":
        _need(len(open_hours) >= MIN_TRAILING_ZEROS, where, f"day {d} is closed or open under 2 hours")
        tail = open_hours[-MIN_TRAILING_ZEROS:]
        _need(all(record.units(p, d, h) == 0 for h in tail), where,
              f"{p} sold in the last {MIN_TRAILING_ZEROS} open hours of day {d}")
        want = scored_hours(record, p, d)
    else:  # remove
        _need(open_hours != [], where, f"day {d} is closed")
        _need(record.day_units(p, d) > 0, where, f"{p} sold nothing on day {d}")
        _need(all(record.on_sale(p, 24 * d + h) for h in open_hours), where,
              f"{p} was off sale during day {d}")
        want = open_hours
    _need(q.get("hours") == want, where, f"hours must be {want}, got {q.get('hours')!r}")
    return (scenario, p, d)


def _check_queries(case: dict, record: Record) -> None:
    v1 = record.format == FORMAT_1
    queries = case.get("queries")
    _need(isinstance(queries, list), "queries", "must be a list")
    qids: set = set()
    keys: set = set()
    for i, q in enumerate(queries):
        where = f"queries[{i}]"
        _need(isinstance(q, dict), where, "must be an object")
        qid = q.get("id")
        _need(isinstance(qid, str) and qid != "", where, "id must be a non-empty string")
        _need(_readable_id(qid), where, _ID_RULE)
        _need(qid not in qids, where, f"query id {qid!r} is used twice")
        qids.add(qid)
        scenario = q.get("scenario")
        _need(scenario in (SCENARIOS_1 if v1 else SCENARIOS), where, f"unknown scenario {scenario!r}")
        if scenario in ("no_stockout", "remove"):
            key = _check_day_query(q, record, where, scenario)
            _need(key not in keys, where, f"a second {scenario} query on {key[1]} day {key[2]}"
                  if scenario != "no_stockout" else f"a second query on {key[1]} day {key[2]}")
        elif scenario == "continue":
            _need(record.has_plan, where, "a continue query needs the case's plan")
            _get_int(q, "h", where, 1, PLAN_DAYS)
            _need(q["h"] in HORIZONS, where, f"h must be one of {list(HORIZONS)}, got {q['h']}")
            _need(q.get("n") == PATHS, where, f"n must be {PATHS}, got {q.get('n')!r}")
            _need(record.open != {}, where, "a continue query needs at least one open day")
            key = (scenario,)
            _need(key not in keys, where, "a second continue query")
        elif scenario == "state_loss":
            _need(record.days >= LOSS_DAYS, where, f"a state_loss query needs {LOSS_DAYS} days of history")
            _need("delivery" in record.recorded, where, "a state_loss query needs delivery recorded")
            _get_int(q, "from_d", where, record.days - LOSS_DAYS, record.days - LOSS_DAYS)
            _need(q.get("n") == PATHS, where, f"n must be {PATHS}, got {q.get('n')!r}")
            key = (scenario,)
            _need(key not in keys, where, "a second state_loss query")
        else:  # event
            _need(record.has_plan, where, "an event query needs the case's plan")
            event = q.get("event")
            _need(event in EVENTS, where, f"unknown event {event!r}")
            k = q.get("k")
            _need(k in EVENT_DAYS and _int(k), where, f"k must be one of {list(EVENT_DAYS)}, got {k!r}")
            if event == "stockout":
                _need(isinstance(q.get("p"), str) and q["p"] in record.sales, where,
                      f"product {q.get('p')!r} is not in products")
                key = (scenario, event, q["p"], k)
            else:
                _need({"balance", "expense"} <= record.recorded and record.balances != [], where,
                      "cash_below needs balance and expense recorded and at least one balance")
                want = cash_threshold(record, k)
                _need(q.get("v") == want, where, f"v must be {want}, got {q.get('v')!r}")
                key = (scenario, event, "", k)
            _need(key not in keys, where, f"a second {event} query with k={k}")
        keys.add(key)
        record.queries.append(q)


def answer_shapes(record: Record) -> dict:
    """{query id: {key: dimensions}}: the keys of each query's answer entry besides its id, and the dimensions of each
    value (() for one number), as the scenarios give them. The one place these shapes are written down for sizing:
    case_values, case_answer_bytes and the answer reader's layout check read them here."""
    n_p, out = len(record.products), {}
    for q in record.queries:
        n, scenario = q.get("n") or 0, q["scenario"]
        if scenario == "no_stockout":
            shape = {"paths": (n, len(q["hours"]))}
        elif scenario == "remove":
            shape = {"units": (n, n_p - 1, len(q["hours"]))}
            if record.has_baskets:
                shape["lost"] = (n,)
        elif scenario == "continue":
            shape = {"units": (n, n_p, q["h"]), "cost": (n, q["h"])}
        elif scenario == "state_loss":
            shape = {"loss": (n, n_p)}
        else:
            shape = {"prob": ()}
        out[q["id"]] = shape
    return out


def case_values(record: Record) -> int:
    """How many numbers a complete answer to the case holds (answer_shapes)."""
    return sum(math.prod(dims) for shape in answer_shapes(record).values() for dims in shape.values())


def _nested_bytes(dims: tuple, leaf: int) -> int:
    """The compact bytes of a nested list of these dimensions with every value leaf characters long."""
    if not dims:
        return leaf
    d = dims[0]
    return 2 + d * _nested_bytes(dims[1:], leaf) + max(d - 1, 0)


def _key_bytes(key: str, value: int) -> int:
    """',"key":' and its value's bytes."""
    return 1 + len(key) + 3 + value


def case_answer_bytes(record: Record) -> int:
    """The longest answer file the answer reader accepts for the case: its complete answer in the one layout the reader
    takes (invoera.answers: compact JSON, numbers as Python's shortest repr, each entry only its scenario's keys in
    answer_shapes's shapes, one entry per query at most, and a final line feed), every count COUNT_CHARS long and
    every other number FLOAT_CHARS long. A file the reader accepts is never longer: an entry or a key left out, or a
    shorter number, only makes it shorter."""
    total = len('{"format":"",') + max(len(f) for f in ANSWER_FORMATS) + len('"case":,"answers":[]}\n')
    total += len(json.dumps(record.case["case"])) + max(len(record.queries) - 1, 0)
    for qid, shape in answer_shapes(record).items():
        total += len('{"id":}') + len(json.dumps(qid))
        for key, dims in shape.items():
            total += _key_bytes(key, _nested_bytes(dims, COUNT_CHARS if key in COUNT_KEYS else FLOAT_CHARS))
    return total


def check_case(case) -> Record:
    """Check a parsed case against its format and index it; a case whose complete answer would hold more than
    ANSWER_VALUES_MAX numbers, or take more than ANSWER_BYTES_MAX bytes (case_answer_bytes), is refused. Raises
    CaseError (one line)."""
    fmt, days, weekday0, ids, recorded = _check_header(case)
    record = Record(case, days, weekday0, ids, {}, {p: {} for p in ids}, format=fmt,
                    recorded=frozenset(recorded))
    for table in (record.prices, record.avail, record.counts, record.deliveries, record.purchases,
                  record.plan_prices):
        table.update({p: [] for p in ids})
    _check_events(case, record, recorded)
    if fmt == FORMAT_1:
        _check_plan(case, record)
    _check_queries(case, record)
    values = case_values(record)
    _need(values <= ANSWER_VALUES_MAX, "queries",
          f"a complete answer would hold {values} numbers, more than ANSWER_VALUES_MAX ({ANSWER_VALUES_MAX})")
    size = case_answer_bytes(record)
    _need(size <= ANSWER_BYTES_MAX, "queries",
          f"a complete answer could take {size} bytes, more than ANSWER_BYTES_MAX ({ANSWER_BYTES_MAX})")
    return record


def load_case(path: str | Path) -> Record:
    """Read and check a case file. Raises CaseError (one line)."""
    try:
        case = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise CaseError(f"case: cannot read {path}: {str(e).splitlines()[0]}") from None
    return check_case(case)


def _number_ok(x, lo: float, hi: float) -> bool:
    """x is an int or a float in [lo, hi] (finite bounds): a float not subnormal, an int compared without conversion
    (so a huge integer is refused, never converted). The range refuses inf and nan (nan compares false)."""
    if type(x) is int:
        return lo <= x <= hi
    return type(x) is float and lo <= x <= hi and (x == 0 or abs(x) >= sys.float_info.min)


def _array_ok(x, dims: tuple, lo: float, hi: float) -> bool:
    """x is a nested list of the given dimensions with every value a finite number in [lo, hi]."""
    if not dims:
        return _number_ok(x, lo, hi)
    return isinstance(x, list) and len(x) == dims[0] and all(_array_ok(y, dims[1:], lo, hi) for y in x)


def _path_ok(path, length: int) -> bool:
    return _array_ok(path, (length,), 0, VALUE_CAP)


def others(record: Record, p: str) -> list[str]:
    """The products a remove query on p scores, in the case's order."""
    return [x for x in record.products if x != p]


def _read_entry(q: dict, e: dict | None, record: Record):
    """A query's answer in its scenario's shape, or None when it is missing or malformed."""
    if e is None:
        return None
    scenario, n = q["scenario"], q.get("n")
    if scenario == "no_stockout":
        paths = e.get("paths")
        ok = isinstance(paths, list) and len(paths) == n and all(_path_ok(x, len(q["hours"])) for x in paths)
        return paths if ok else None
    if scenario == "remove":
        units = e.get("units")
        ok = _array_ok(units, (n, len(record.products) - 1, len(q["hours"])), 0, VALUE_CAP)
        if record.has_baskets:
            ok = ok and _array_ok(e.get("lost"), (n,), 0, VALUE_CAP)
        return {"units": units, "lost": e.get("lost") if record.has_baskets else None} if ok else None
    if scenario == "continue":
        units, cost = e.get("units"), e.get("cost")
        ok = (_array_ok(units, (n, len(record.products), q["h"]), 0, VALUE_CAP)
              and _array_ok(cost, (n, q["h"]), 0, MONEY_CAP))
        return {"units": units, "cost": cost} if ok else None
    if scenario == "state_loss":
        loss = e.get("loss")
        return {"loss": loss} if _array_ok(loss, (n, len(record.products)), 0, VALUE_CAP) else None
    prob = e.get("prob")  # event
    return prob if _number_ok(prob, 0, 1) else None


def _read_answer(answer, record: Record) -> dict:
    """Map each query id of the case to its answer, or None where that answer is malformed.

    A no_stockout answer is its list of paths; a remove, continue or state_loss answer a dict of its
    arrays; an event answer its probability. A query is malformed when its id is missing, an array
    has the wrong shape, or a value is out of range or not finite. An answer that is not a
    cwm-answer object for this case, or that repeats a query id, voids the case: AnswerError.

    Private: only invoera.answers.parse_answer_file calls it, on its own parser's output; no scorer takes the dict it
    returns.
    """
    if not isinstance(answer, dict) or answer.get("format") not in ANSWER_FORMATS:
        raise AnswerError(f"answer: format must be {ANSWER_FORMAT!r} or {ANSWER_FORMAT_1!r}")
    if answer.get("case") != record.case["case"]:
        raise AnswerError(f"answer: case must be {record.case['case']!r}, got {safe_text(answer.get('case'), 40)}")
    entries = answer.get("answers")
    if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str)
                                                for e in entries):
        raise AnswerError("answer: answers must be a list of objects with a string id")
    given: dict = {}
    for e in entries:
        if e["id"] in given:
            raise AnswerError(f"answer: query id {safe_text(e['id'], 40)} is answered twice")
        given[e["id"]] = e
    return {q["id"]: _read_entry(q, given.get(q["id"]), record) for q in record.queries}


def load_answer(path: str | Path, record: Record):
    """Read the answer file at path (a regular file) as the validator reads its bytes: invoera.answers'
    ParsedAnswer, void (with the reason) when the file is refused. AnswerError when the path cannot be read."""
    from invoera.answers import parse_answer_file, read_answer_path
    try:
        data = read_answer_path(path, record)
    except OSError as e:
        raise AnswerError(f"answer: cannot read {path}: {e.strerror}") from None
    return parse_answer_file(data, record)


# The truth file cwm-truth/1: private to the validator, never published. Only truth_hash leaves.

def _counts_ok(x, dims: tuple) -> bool:
    """A nested list of the given dimensions of whole numbers at or above 0."""
    if not dims:
        return _int(x) and x >= 0
    return isinstance(x, list) and len(x) == dims[0] and all(_counts_ok(y, dims[1:]) for y in x)


def check_truth(record: Record, truth) -> dict:
    """Check a cwm-truth/1 object against its case and return its truths by query id.

    {format, case, case_sha256 (case_hash of the case), salt, draws, truths}. Per query: no_stockout [hours]; remove
    {units [products - 1][hours], lost (null without baskets)}; continue [draws] of {units
    [products][h], revenue [h], cost [h]}; state_loss [products]; event [draws] of 0 or 1. Every
    value is a whole number at or above 0. Raises TruthError (one line).
    """
    def need(cond: bool, message: str) -> None:
        if not cond:
            raise TruthError(f"truth: {message}")

    need(isinstance(truth, dict) and truth.get("format") == TRUTH_FORMAT, f"format must be {TRUTH_FORMAT!r}")
    need(truth.get("case") == record.case["case"], f"case must be {record.case['case']!r}")
    for key in ("case_sha256", "salt"):
        need(isinstance(truth.get(key), str) and _HEX64.fullmatch(truth[key]) is not None,
             f"{key} must be 64 lowercase hex digits")
    need(truth["case_sha256"] == case_hash(record.case), "case_sha256 is not the hash of this case")
    m = truth.get("draws")
    need(_int(m) and 1 <= m <= TRUTH_DRAWS_MAX,
         f"draws must be an integer from 1 to TRUTH_DRAWS_MAX ({TRUTH_DRAWS_MAX})")
    truths = truth.get("truths")
    need(isinstance(truths, dict) and set(truths) == {q["id"] for q in record.queries},
         "truths must give exactly the case's query ids")
    n_p = len(record.products)
    for q in record.queries:
        y, scenario = truths[q["id"]], q["scenario"]
        if scenario == "no_stockout":
            ok = _counts_ok(y, (len(q["hours"]),))
        elif scenario == "remove":
            ok = (isinstance(y, dict) and _counts_ok(y.get("units"), (n_p - 1, len(q["hours"])))
                  and (_counts_ok(y.get("lost"), ()) if record.has_baskets else y.get("lost") is None))
        elif scenario == "continue":
            h = q["h"]
            ok = isinstance(y, list) and len(y) == m and all(
                isinstance(f, dict) and _counts_ok(f.get("units"), (n_p, h)) and _counts_ok(f.get("revenue"), (h,))
                and _counts_ok(f.get("cost"), (h,)) for f in y)
        elif scenario == "state_loss":
            ok = _counts_ok(y, (n_p,))
        else:
            ok = isinstance(y, list) and len(y) == m and all(_int(v) and v in (0, 1) for v in y)
        need(ok, f"the truth of {q['id']} does not fit its {scenario} query")
    return truths


def _canonical_sha256(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def case_hash(case: dict) -> str:
    """sha256 of the case's canonical JSON (sorted keys, no spaces): the truth file's case_sha256."""
    return _canonical_sha256(case)


def truth_hash(truth: dict) -> str:
    """sha256 of the truth file's canonical JSON (sorted keys, no spaces): fixed before scoring."""
    return _canonical_sha256(truth)
