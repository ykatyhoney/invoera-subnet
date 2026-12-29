"""The features every listed architecture reads, and the request a runner gets: our code, run once per case.

A pack never sees a case's bytes. For each case our code computes, from the public case record and the baseline
panel's stored answers to it (read through invoera.answers.entries_for, never from a dict), one row of numbers per
question a head answers, and sends the runner only those numbers. The runner replies with each head's outputs for
each row, and our sampler turns them into the answer file. So the reply's length is known
before the runner is asked, and nothing of the case is parsed in the runner.

Heads, in this order (HEADS), with the features F of each row and the outputs O a pack gives for it:
  event     one row per event query                              F 43  O 1  the logit of the event's probability
  cont      one row per product of each continue query           F 28  O 1  the log factor on the bar's mean units
  rm_units  one row per other product of each remove query       F 31  O 1  the day's change against T2-share
  rm_lost   one row per remove query, in a case with baskets     F 30  O 5  quantiles .1 .3 .5 .7 .9 of lost visits
  loss      one row per product of each state_loss query         F 33  O 5  quantiles .1 .3 .5 .7 .9 of units lost
no_stockout queries have no head (T1 pays nothing under contract-v2.0). A feature that does not apply is -9.

The record features (View) are those of the trained stack the panel's bar is measured against: the shop's size and
what it records, each product's recent sales, purchase cycle, counts, stock estimate, availability and planned
price, the cash position and its recent flows, and the purchase identity over the loss window. The panel columns are
the bar members' answers (T4-sim, T4-clim, T3-stock, T2-share, T2-choice) and R0's event probability.

For architectures that read the history itself (series=True), the request also holds, per product, the last
SERIES_DAYS days as SERIES_CHANNELS float32 channels (series()), and for each row the index of the product it is
about (product_index()): the product of a stockout event, of a continue or state_loss row, of a remove query's other
product (rm_units) or of the removed one (rm_lost); -1 for a row about no product (a cash event).

The request (format REQUEST_FORMAT), all little-endian:
  8 bytes   REQUEST_FORMAT
  5 x u32   the rows of each head, in HEADS order
  u32       P, the products of the series, or 0 when the request holds none
  then each head's rows as float64 [rows, F], in HEADS order; then, when P > 0, the series as float32
  [P, SERIES_DAYS, SERIES_CHANNELS] and each head's product indexes as int32 [rows], in HEADS order, each in
  [-1, P).
The reply is each head's outputs as float64 [rows, O], in HEADS order: exactly reply_length(rows) bytes.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from invoera import scores
from invoera.answers import entries_for
from invoera.schema import Record, others

HEADS = (("event", 43, 1), ("cont", 28, 1), ("rm_units", 31, 1), ("rm_lost", 30, 5), ("loss", 33, 5))
HEAD_NAMES = tuple(h for h, _, _ in HEADS)
FEATURES = {h: f for h, f, _ in HEADS}
OUTPUTS = {h: o for h, _, o in HEADS}
PANEL_MEMBERS = ("T2-choice", "T2-share", "T3-stock", "T4-sim", "T4-clim")
T3_BASE, T2_BASE = "T3-stock", "T2-share"     # the bar members the outputs correct
REQUEST_FORMAT = b"cwmreq01"
_HEADER = struct.Struct("<8s5II")
SERIES_DAYS = 182
SERIES_CHANNELS = 9
NA = -9.0

__all__ = ["FEATURES", "HEADS", "HEAD_NAMES", "OUTPUTS", "PANEL_MEMBERS", "REQUEST_FORMAT", "SERIES_CHANNELS",
           "SERIES_DAYS", "FeatureError", "Request", "decode_request", "product_index", "reply_length", "request", "rows_for", "series"]


class FeatureError(RuntimeError):
    """Our own fault: a panel answer missing or void for a query it must answer, or a feature that is not finite.
    No miner byte reaches this module."""


# -- record features -----------------------------------------------------------------------------------------------
class View:
    """What the trees read of one record."""

    def __init__(self, record):
        from invoera.baselines.daily import Daily
        self.r = record
        self.dl = Daily(record)
        dl = self.dl
        self.open_days = dl.open_days
        self.cold = record.days <= 13
        self.flags = [float(k in record.recorded) for k in ("avail", "count", "delivery", "basket")]
        self.revenue = np.zeros(record.days)
        for p in record.products:
            for slot, q in record.sales[p].items():
                self.revenue[slot // 24] += q * record.price_at(p, slot)
        nopen = max(1, len(self.open_days))
        self.rev_daily = max(1.0, self.revenue.sum() / nopen)
        self.exp_daily = max(1.0, dl.expense.sum() / nopen)

    def common(self) -> list:
        r = self.r
        return [r.days, float(self.cold), len(r.products), *self.flags, len(self.open_days) / max(1, r.days)]

    def product(self, p: str, upto: int | None = None) -> list:
        dl, r = self.dl, self.r
        i = dl.index[p]
        od = [d for d in self.open_days if upto is None or d < upto]
        u = dl.units[i]
        last7 = np.mean([u[d] for d in od[-7:]]) if od else 0.0
        last28 = np.mean([u[d] for d in od[-28:]]) if od else 0.0
        allm = np.mean([u[d] for d in od]) if od else 0.0
        zero14 = np.mean([u[d] == 0 for d in od[-14:]]) if od else 1.0
        trail = 0
        for d in reversed(od):
            if u[d] > 0:
                break
            trail += 1
        sold_days = [d for d in od if u[d] > 0]
        since_first = (od[-1] - sold_days[0]) if sold_days else -1
        pdays = [d for d in od if dl.purchase_q[i, d] > 0]
        since_buy = (od[-1] - pdays[-1]) if pdays else -1
        cycle = float(np.mean(np.diff(pdays))) if len(pdays) > 1 else -1.0
        last_q = dl.purchase_q[i, pdays[-1]] if pdays else 0.0
        sold_since = sum(u[d] for d in od if pdays and d >= pdays[-1])
        cyc_sales = [sum(u[d] for d in od if a <= d < b) for a, b in zip(pdays, pdays[1:])]
        max_cyc = max(cyc_sales) if cyc_sales else 0.0
        cnt = [q for s, q in r.counts.get(p, []) if upto is None or s // 24 < upto]
        level = float(np.median(cnt)) if cnt else -1.0
        last_cnt = cnt[-1] if cnt else -1.0
        level_est = level if level >= 0 else max_cyc
        stock_est = level_est - sold_since
        out_state = -1.0
        if "avail" in r.recorded and r.avail.get(p):
            out_state = float(r.avail[p][-1][1])
        price_now = r.price_at(p, 24 * r.days)
        plan = [v for s, v in r.plan_prices.get(p, [])]
        plan_ratio = (np.mean(plan) / price_now) if plan and price_now else 1.0
        return [last7, last28, allm, zero14, trail, since_first, since_buy, cycle, last_q, sold_since, max_cyc,
                level, last_cnt, stock_est, out_state, plan_ratio, price_now / max(1.0, self.rev_daily)]

    def plan_ratio_h(self, p: str, h: int) -> float:
        r = self.r
        now = r.price_at(p, 24 * r.days)
        if not now:
            return 1.0
        vals = []
        for j in range(h):
            d = r.days + j
            if d in r.plan_open:
                vals.append(r.price_at(p, 24 * d + r.plan_open[d][0]) / now)
        return float(np.mean(vals)) if vals else 1.0

    def cash(self, q: dict) -> list:
        r, dl = self.r, self.dl
        bal = r.balances
        b_last = bal[-1][1] if bal else 0
        b_day = bal[-1][0] // 24 if bal else 0
        since = range(b_day, r.days)
        flow_rev = sum(self.revenue[d] for d in since)
        flow_buy = sum(dl.purchase_cost[:, d].sum() for d in since)
        flow_exp = sum(dl.expense[d] for d in since)
        k = q["k"]
        plan_k = dl.planned_expense[:k].sum()
        trend = (bal[-1][1] - bal[-2][1]) / max(1, (bal[-1][0] - bal[-2][0]) // 24) if len(bal) > 1 else 0.0
        steps = np.diff([v for _, v in bal]) if len(bal) > 2 else np.zeros(1)
        bmin = min(v for _, v in bal) if bal else 0
        buy_daily = dl.purchase_cost.sum() / max(1, len(self.open_days))
        s = self.rev_daily
        return [(b_last - q["v"]) / s, (r.days - b_day), flow_rev / s, flow_buy / s, flow_exp / s,
                (flow_rev - flow_buy - flow_exp) / s, plan_k / s, trend / s, float(np.std(steps)) / s,
                (b_last - bmin) / s, buy_daily / s, self.exp_daily / s, len(bal)]



def _paths_mean(entry, key: str) -> np.ndarray:
    return np.asarray(entry[key], dtype=float).mean(0)


def _cooccur(record, p: str) -> dict:
    out: dict = {}
    if not record.has_baskets:
        return out
    for _, (s, items) in record.baskets.items():
        if p in items:
            for x in items:
                if x != p:
                    out[x] = out.get(x, 0) + 1
    return out


def _identity(v: View, p: str, a: int) -> list:
    """The purchase identity: over a cycle between two purchases, what was re-ordered less what was sold is the
    loss (and short deliveries). Returns the window's share of it, its rate over the history, and the last
    count's book gap in the window."""
    dl, r = v.dl, v.r
    i = dl.index[p]
    od = v.open_days
    last = od[-1] if od else 0
    pdays = [d for d in od if dl.purchase_q[i, d] > 0]
    win, tot, nights = 0.0, 0.0, 0
    for d1, d2 in zip(pdays, pdays[1:]):
        L = dl.purchase_q[i, d2] - sum(dl.units[i, d] for d in od if d1 <= d < d2)
        ns = [d for d in od if d1 <= d < d2]
        if not ns:
            continue
        tot += L
        nights += len(ns)
        inside = sum(1 for d in ns if a <= d < last)
        win += L * inside / len(ns)
    wn = sum(1 for d in od if a <= d < last)
    rate = tot / nights * wn if nights else -1.0
    covered = sum(1 for d in od if a <= d < last and pdays and pdays[0] <= d < pdays[-1])
    return [win, rate, covered / max(1, wn), wn]



# -- per query rows ------------------------------------------------------------------------------------------------
def _panel_entries(record: Record, panel) -> dict:
    out = {}
    for name in PANEL_MEMBERS:
        if name not in panel:
            raise FeatureError(f"the panel answer of {name} is missing")
        parsed = panel[name]
        out[name] = entries_for(parsed, record)        # TypeError for anything parse_answer_file did not make
        if parsed.void is not None:
            raise FeatureError(f"the stored panel answer of {name} is void")
    return out


def _need(pa: dict, name: str, qid: str):
    entry = pa[name].get(qid)
    if entry is None:
        raise FeatureError(f"the panel answer of {name} has no answer to a query it must answer")
    return entry


def rows_for(record: Record, panel) -> dict:
    """{head: [(features, context)]} for one case, in the order of record.queries. panel: member -> the ParsedAnswer
    of its stored answer file for this case. context is the query id, or (query id, product index) for a row per
    product, in the case's product order (for remove: the order of the other products)."""
    v = View(record)
    com = v.common()
    pa = _panel_entries(record, panel)
    out: dict = {h: [] for h in HEAD_NAMES}
    for q in record.queries:
        sc, qid = q["scenario"], q["id"]
        if sc == "event":
            p_sim, p_clim = _need(pa, "T4-sim", qid), _need(pa, "T4-clim", qid)   # an event answer is its probability
            p_r0 = scores.r0_event(record, q)
            f = [float(q["event"] == "stockout"), q["k"], p_sim, p_clim, p_r0, *com]
            f += v.product(q["p"]) if q["event"] == "stockout" else [NA] * 17
            f += v.cash(q) if q["event"] == "cash_below" else [NA] * 13
            out["event"].append((f, qid))
        elif sc == "state_loss":
            sh = np.asarray(_need(pa, "T4-sim", qid)["loss"], dtype=float)
            a = q["from_d"]
            for j, p in enumerate(record.products):
                ident = _identity(v, p, a)
                col = sh[:, j]
                f = [col.mean(), np.percentile(col, 10), np.percentile(col, 90), *ident, *com, *v.product(p),
                     len(record.counts.get(p, []))]
                out["loss"].append((f, (qid, j)))
        elif sc == "continue":
            h = q["h"]
            ets = np.asarray(_need(pa, T3_BASE, qid)["units"], dtype=float)      # paths x products x h
            for j, p in enumerate(record.products):
                m = ets[:, j, :].mean()
                out["cont"].append(([m, h, v.plan_ratio_h(p, h), *com, *v.product(p)], (qid, j)))
        elif sc == "remove":
            p, d = q["p"], q["d"]
            rows = others(record, p)
            fact = np.array([[record.units(x, d, hh) for hh in q["hours"]] for x in rows], dtype=float)
            base = _paths_mean(_need(pa, T2_BASE, qid), "units")
            ch = _paths_mean(_need(pa, "T2-choice", qid), "units") - fact
            shr = base - fact
            pday = record.day_units(p, d)
            co = _cooccur(record, p)
            ptot = max(1, sum(1 for _, (s, items) in record.baskets.items() if p in items)) if record.has_baskets else 1
            for j, x in enumerate(rows):
                f = [ch[j].sum(), shr[j].sum(), fact[j].sum(), pday, co.get(x, 0) / ptot,
                     co.get(x, 0), *com, *v.product(x)]
                out["rm_units"].append((f, (qid, j)))
            if record.has_baskets:
                vis = [items for s, items in record.baskets.values() if s // 24 == d and p in items]
                f = [len(vis), sum(1 for it in vis if it == {p}), np.mean(_need(pa, "T2-choice", qid)["lost"]),
                     np.mean(_need(pa, "T2-share", qid)["lost"]), pday, *com, *v.product(p)]
                out["rm_lost"].append((f, qid))
    return out


# -- the history, for architectures that read it -------------------------------------------------------------------
def series(record: Record) -> np.ndarray:
    """float32 [P, SERIES_DAYS, SERIES_CHANNELS]: per product, the record's last SERIES_DAYS days, left-padded with
    zeros. Channels: units sold; open (0/1); shelf price at the day's last hour / price now (0 without a price);
    units purchased; the day's last count (-1 none); units delivered (-1 when deliveries are not recorded); on sale
    at the day's last hour (0/1, -1 when availability is not recorded); the shop's expenses / its mean daily revenue;
    1 for a day of the record (0 for padding)."""
    from invoera.baselines.daily import Daily
    dl = Daily(record)
    P, D = len(record.products), record.days
    out = np.zeros((P, SERIES_DAYS, SERIES_CHANNELS), dtype=np.float32)
    rev = np.zeros(D)
    for p in record.products:
        for slot, q in record.sales[p].items():
            rev[slot // 24] += q * record.price_at(p, slot)
    rev_daily = max(1.0, rev.sum() / max(1, len(dl.open_days)))
    first = max(0, D - SERIES_DAYS)
    deliv = "delivery" in record.recorded
    avail = "avail" in record.recorded
    for i, p in enumerate(record.products):
        now = record.price_at(p, 24 * D)
        counts = {}
        for s, q in record.counts.get(p, []):
            counts[s // 24] = q
        dq = np.zeros(D)
        for s, q in record.deliveries.get(p, []):
            if 0 <= s // 24 < D:
                dq[s // 24] += q
        for d in range(first, D):
            k = SERIES_DAYS - D + d
            last = 24 * d + 23
            price = record.price_at(p, last)
            out[i, k] = (dl.units[i, d], float(dl.is_open[d]), price / now if now else 0.0, dl.purchase_q[i, d],
                         counts.get(d, -1), dq[d] if deliv else -1, float(record.on_sale(p, last)) if avail else -1,
                         dl.expense[d] / rev_daily, 1.0)
    return out


def product_index(record: Record, head: str, contexts) -> np.ndarray:
    """int32 [rows]: for each row of head (its rows_for contexts), the index in record.products of the product the
    row is about, or -1 for none."""
    qs = {q["id"]: q for q in record.queries}
    pos = {p: i for i, p in enumerate(record.products)}
    out = []
    for c in contexts:
        if head == "event":
            q = qs[c]
            out.append(pos[q["p"]] if q["event"] == "stockout" else -1)
        elif head == "rm_lost":
            out.append(pos[qs[c]["p"]])
        elif head == "rm_units":
            qid, j = c
            out.append(pos[others(record, qs[qid]["p"])[j]])
        else:
            out.append(c[1])
    return np.array(out, dtype="<i4")


# -- the request -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Request:
    data: bytes                    # the request's bytes, as the runner gets them
    rows: MappingProxyType         # head -> number of rows
    contexts: MappingProxyType     # head -> tuple of each row's context (rows_for)
    products: int                  # P of the series, 0 without one


def reply_length(rows) -> int:
    """The exact length of the reply to a request with these rows per head."""
    return sum(rows[h] * OUTPUTS[h] * 8 for h in HEAD_NAMES)


def request(record: Record, panel, *, with_series: bool) -> Request:
    """The request for one case: its rows (rows_for), and the series when the architecture reads it."""
    rows = rows_for(record, panel)
    parts, counts, ctx = [], {}, {}
    for h in HEAD_NAMES:
        x = np.array([f for f, _ in rows[h]], dtype="<f8").reshape(len(rows[h]), FEATURES[h])
        if not np.isfinite(x).all():
            raise FeatureError(f"a {h} feature that is not finite")
        parts.append(x.tobytes())
        counts[h] = len(rows[h])
        ctx[h] = tuple(c for _, c in rows[h])
    P = 0
    if with_series:
        with np.errstate(over="ignore"):
            s = series(record).astype("<f4")
        if not np.isfinite(s).all():
            raise FeatureError("a series value that is not finite as float32")
        P = s.shape[0]
        parts.append(s.tobytes())
        parts += [product_index(record, h, ctx[h]).tobytes() for h in HEAD_NAMES]
    head = _HEADER.pack(REQUEST_FORMAT, *(counts[h] for h in HEAD_NAMES), P)
    return Request(head + b"".join(parts), MappingProxyType(counts), MappingProxyType(ctx), P)


def decode_request(data: bytes, *, max_rows: int = 100_000, max_products: int = 4096):
    """({head: float64 [rows, F]}, series float32 [P, SERIES_DAYS, SERIES_CHANNELS] or None, {head: int32 [rows]}
    or None) from a request's bytes, or ValueError when they are not one (a product index outside [-1, P)
    included); the arrays are read-only views."""
    if type(data) is not bytes or len(data) < _HEADER.size:
        raise ValueError("a request is shorter than its header")
    magic, *rest = _HEADER.unpack_from(data)
    counts, P = rest[:5], rest[5]
    if magic != REQUEST_FORMAT or any(c > max_rows for c in counts) or P > max_products:
        raise ValueError("not a request of this format, or over its bounds")
    size = _HEADER.size + sum(c * FEATURES[h] * 8 for c, h in zip(counts, HEAD_NAMES)) \
        + (P * SERIES_DAYS * SERIES_CHANNELS * 4 + sum(counts) * 4 if P else 0)
    if len(data) != size:
        raise ValueError("a request's length does not match its header")
    at, heads = _HEADER.size, {}
    for c, h in zip(counts, HEAD_NAMES):
        heads[h] = np.frombuffer(data, "<f8", c * FEATURES[h], at).reshape(c, FEATURES[h])
        at += c * FEATURES[h] * 8
    if not P:
        return heads, None, None
    s = np.frombuffer(data, "<f4", P * SERIES_DAYS * SERIES_CHANNELS, at).reshape(P, SERIES_DAYS, SERIES_CHANNELS)
    at += P * SERIES_DAYS * SERIES_CHANNELS * 4
    index = {}
    for c, h in zip(counts, HEAD_NAMES):
        index[h] = np.frombuffer(data, "<i4", c, at)
        at += c * 4
        if c and (index[h].min() < -1 or index[h].max() >= P):
            raise ValueError("a product index outside the request's products")
    return heads, s, index
