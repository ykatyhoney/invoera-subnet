"""Track T4: `state_loss` (units lost to theft or waste over the last LOSS_DAYS days) and `event`.

state_loss, robust shrinkage on counted gaps, and the purchase identity. Every gap between two
counts of a product gives a book residual R = count + deliveries - sales - next count. R is the loss
of the gap plus count errors (their spread grows with the counts) plus book errors (a pack missed or
entered twice, a short delivery). Per case:
  - the relative count error s and the loss per unit sold (the shop's) are fitted on all gaps:
    s by moments of the residuals around the shop's loss rate, the rate by a Huber mean;
  - each product's loss per open hour is a precision-weighted Huber mean of its gaps' rates,
    shrunk to the shop's loss per unit sold times its sales (SHRINK_HOURS of evidence);
  - the purchase identity: a shop that orders up to a level re-orders what it sold and lost since
    its last order, so over a purchase cycle (two purchase lines of a product, both at the same
    price) L = units bought at the end less units sold in the cycle is the cycle's loss, plus a
    short delivery or a mis-rung sale now and then. With IDENTITY_MIN_CYCLES cycles or more, the
    product's loss per night is a Huber mean of its cycles, the spread per night is its own,
    shrunk to the shop's (IDENTITY_SHRINK_NIGHTS), and the period's nights are covered by the
    cycles that overlap them (each cycle's own L, pro rata, combined by precision with the rate,
    IDENTITY_RATE_WEIGHT) and by the rate where no cycle has closed yet. This replaces the
    count-based rate as the period's prior (variance times IDENTITY_VAR_SCALE);
  - the period: where both its ends are counted, its own book residual (noise s^2 (c1^2 + c2^2)
    plus the book-error spread) and the prior are combined by precision; otherwise the prior
    alone. Draws are Gamma with that mean and variance, so never below 0.
event, two methods:
  clim  climatology from the record: the share of the record's k-day windows with the event, as R0,
        but shrunk to the shop's own pooled share over every product (stockout) instead of a
        constant; with no full window, the daily rate turned into a k-day chance. BASE_RATE, when
        set, replaces the pooled share as the prior: by default the event's rate in simulated shops
        per event and k, with POOL_WEIGHT windows of weight, so the prior dominates.
  sim   by simulation of the shop's books, blended with the climatology. cash_below: the shop
        pays an invoice TERMS days after its date (its opening stock at once); each candidate is
        weighed by its prior (TERMS_PRIOR) and by how well it explains the moves between recorded
        balances (Gaussian residuals, at least TERMS_NOISE of a day's sales), and what the balances
        keep missing per open day (takings not rung, money taken out) is a drift, shrunk to 0 by
        DRIFT_SHRINK_DAYS. The cash now is the last balance plus the recorded takings, less the
        expenses and the invoices due, since it; each of SIM_PATHS paths draws the terms, then the
        T3 model's sampled sales, expenses and purchases, pays the record's open invoices and the
        new ones when due, and counts whether a day closes below v within k (BLEND). stockout: the
        shop restocks each product up to a level on a
        cycle of open days, so an invoice refills what was sold and lost since the last one. The
        level is the largest of the invoices, the units sold in one cycle, and (where counted) the
        median count plus the units sold since the delivery; the stock now is that level less the
        units sold and lost since the last invoice (or the closing count, if there is one). Sampled
        T3 demand runs it forward on the purchase cycle, and the event is counted as the format states
        it: stock 0 at the start of an open hour, after that hour's deliveries (Event.stockout_sim;
        STOCK_BLEND). The simulated probability is then re-read with what the record says of the
        product's stock at the cut (end_state: recent pace, purchase cycle, units sold since the last
        purchase, the estimated stock, the last availability and count, trailing days without a sale):
        one logistic per k, for warm and cold cases apart, on the logit of the simulated probability and
        those readings (link_inputs). Its coefficients (STOCKOUT_LINK) are fixed in this file, fitted
        once on simulated practice shops, never on the worlds a bar is measured on; the simulation alone
        misses part of what the end state tells, and a model that adds that reading to the simulation is
        a baseline, not a gain (Event.stockout_link).
"""
from __future__ import annotations

import math

import numpy as np

from invoera import scores
from invoera.baselines.daily import Daily
from invoera.baselines.t3 import restock
from invoera.schema import is_cold_start

SETTINGS = {
    "loss": {"shrink_hours": 480.0, "huber": 2.0, "count_error": (0.0, 0.3), "book_error_units": 8.0,
             "identity": True, "identity_min_cycles": 2, "identity_shrink_nights": 14.0, "identity_rate_weight": 1.0,
             "identity_var_scale": 1.0},
    "event": {"pool_weight": 256.0, "sim_paths": 200, "blend": 0.97, "stock_blend": 0.95,
              "terms": (0, 7, 14, 30), "terms_prior": (0.3, 0.3, 0.3, 0.1), "terms_noise": 0.05,
              "drift_shrink_days": 7.0, "last_share_units": 20.0, "last_share_scale": 0.0, "delist_cycles": 2.0,
              "level_scale": 0.95,
              "base_rate": {"stockout/7": 0.065, "stockout/14": 0.114, "stockout/28": 0.191,
                            "cash_below/7": 0.219, "cash_below/14": 0.213, "cash_below/28": 0.207},
              # STOCKOUT_LINK: per "k/warm" or "k/cold", the intercept then the weights of link_inputs
              "stockout_link": {
                  "7/warm": (0.789805, 0.725129, 0.01312, -0.041191, 0.0, -0.048419, -0.021713, 0.010905,
                      -0.013298, -0.957917, -0.489344, -0.003582, -0.166389, 0.321544, -0.249462, -0.025228,
                      0.182189, -0.52723, 0.070078, 0.707283, -0.034668),
                  "7/cold": (0.598879, 0.504632, 0.010699, -0.131617, -0.05123, -0.444144, -0.011212, -0.003219,
                      -0.007917, -0.180397, -0.705126, -0.000289, 0.182877, 0.339772, -0.085773, -0.148444,
                      -0.288147, 0.528092, 0.089976, 0.471426, 0.101992),
                  "14/warm": (1.138905, 0.734178, 0.023172, -0.167459, 0.0, -0.048674, -0.01761, 0.008619,
                      -0.00726, -0.520393, -0.336732, -0.005001, 0.102998, 0.140682, -0.421088, -0.012297,
                      0.104824, -0.108199, -0.171166, 0.95471, 0.009184),
                  "14/cold": (0.67682, 0.488418, 0.017825, -0.149562, -1.959899, -0.361076, -0.009258, -0.00824,
                      0.006422, 3.568195, -0.176866, 0.003137, -0.164245, 0.056723, -0.243101, -0.084934,
                      -0.018221, 0.44161, 0.934407, 0.935628, -0.012188),
                  "28/warm": (1.380015, 0.629209, 0.044861, -0.087452, 0.477891, -0.058983, -0.028829, 0.010693,
                      -0.026053, -1.22199, -0.205645, 0.000249, -0.315403, -0.034217, -0.39433, -0.013085,
                      -0.288391, -0.18964, 0.416396, 0.782644, -0.063168),
                  "28/cold": (0.577006, 0.46526, 0.051086, -0.10739, -0.587274, -0.113273, -0.016142, -0.014604,
                      -0.007407, -1.842404, -0.053985, -0.001208, 1.4e-05, 0.211474, -0.095749, -0.049329,
                      -0.208202, -0.248321, 0.300902, 0.383405, 0.031253)},
              # STOCKOUT_RANGE: per cell, the range of each reading of LINK_RAW over the 9,000 stockout queries of a
              # simulated set of the fit set's size, never scored (the cycle's over a second such set); link_inputs
              # clips the readings a record has to it
              "stockout_range": {
                  "7/warm": {"last7": (0.142857, 88.571429), "cycle": (1.0, 10.181819), "since_buy": (0.0, 23.0),
                      "sold_since": (0.0, 148.0), "max_cycle": (1.0, 348.0), "stock_est": (-60.0, 275.5),
                      "count": (0.0, 375.0), "trail_zero": (0.0, 6.0)},
                  "7/cold": {"last7": (0.142857, 90.0), "cycle": (0.0, 11.0), "since_buy": (0.0, 9.0),
                      "sold_since": (0.0, 218.0), "max_cycle": (0.0, 231.0), "stock_est": (-92.0, 330.0),
                      "count": (0.0, 420.0), "trail_zero": (0.0, 5.0)},
                  "14/warm": {"last7": (0.142857, 81.714286), "cycle": (1.0, 10.5), "since_buy": (0.0, 14.0),
                      "sold_since": (0.0, 201.0), "max_cycle": (1.0, 337.0), "stock_est": (-41.0, 341.5),
                      "count": (0.0, 414.0), "trail_zero": (0.0, 6.0)},
                  "14/cold": {"last7": (0.142857, 85.25), "cycle": (0.0, 8.0), "since_buy": (0.0, 9.0),
                      "sold_since": (0.0, 155.0), "max_cycle": (0.0, 245.0), "stock_est": (-94.0, 239.0),
                      "count": (0.0, 279.0), "trail_zero": (0.0, 6.0)},
                  "28/warm": {"last7": (0.142857, 82.857143), "cycle": (1.0, 10.928572), "since_buy": (0.0, 23.0),
                      "sold_since": (0.0, 170.0), "max_cycle": (1.0, 346.0), "stock_est": (-61.0, 367.5),
                      "count": (0.0, 481.0), "trail_zero": (0.0, 6.0)},
                  "28/cold": {"last7": (0.142857, 98.714286), "cycle": (0.0, 8.0), "since_buy": (0.0, 9.0),
                      "sold_since": (0.0, 160.0), "max_cycle": (0.0, 351.0), "stock_est": (-139.0, 296.0),
                      "count": (0.0, 366.0), "trail_zero": (0.0, 6.0)}}},
}


def _huber_mean(x: np.ndarray, w: np.ndarray, c: float) -> float:
    if not len(x):
        return 0.0
    m = float(np.average(x, weights=w))
    scale = float(np.sqrt(np.average((x - m) ** 2, weights=w))) or 1.0
    for _ in range(20):
        r = (x - m) / (c * scale)
        ww = w * np.where(np.abs(r) <= 1, 1.0, 1.0 / np.maximum(np.abs(r), 1e-9))
        m = float(np.average(x, weights=ww))
    return m


class Loss:
    def __init__(self, dl: Daily, settings=None):
        self.dl = dl
        self.s = s = {**SETTINGS["loss"], **(settings or {})}
        rec = dl.record
        gaps = []                                            # (product, R, span hours, c1, c2, sold)
        for i, p in enumerate(dl.products):
            counts = rec.counts.get(p, [])
            for (t1, c1), (t2, c2) in zip(counts, counts[1:]):
                span = scores._open_slots(rec, t1, t2)
                if span <= 0:
                    continue
                sold = sum(q for slot, q in rec.sales[p].items() if t1 <= slot < t2)
                gaps.append((i, scores._book(rec, p, t1, c1, t2, c2), span, c1, c2, sold))
        self.gaps = gaps
        if gaps:
            R = np.array([g[1] for g in gaps], float)
            sold = np.array([g[5] for g in gaps], float)
            c2sum = np.array([g[3] ** 2 + g[4] ** 2 for g in gaps], float)
            per_sold = R / np.maximum(sold, 1.0)
            self.shop_rate = max(0.0, _huber_mean(per_sold, np.maximum(sold, 1.0), s["huber"]))
            resid = R - self.shop_rate * sold
            excess = np.maximum(resid ** 2 - np.maximum(self.shop_rate * sold, 0) - s["book_error_units"] ** 2, 0)
            s2 = excess.sum() / max(c2sum.sum(), 1.0)
            self.count_error = float(np.clip(math.sqrt(s2), *s["count_error"]))
        else:
            self.shop_rate, self.count_error = 0.0, 0.05
        hours_total = sum(scores._open_slots(rec, 24 * d + rec.open[d][0], 24 * d + rec.open[d][1])
                          for d in dl.open_days) or 1
        self.sales_rate = dl.units.sum(1) / hours_total      # units sold per open hour
        self.cycles = self._cycles()
        self.rate = np.zeros(dl.P)                          # loss per open hour
        for i in range(dl.P):
            prior = self.shop_rate * self.sales_rate[i]
            mine = [g for g in gaps if g[0] == i]
            if not mine:
                self.rate[i] = prior
                continue
            x = np.array([g[1] / g[2] for g in mine])
            noise = np.array([self.count_error ** 2 * (g[3] ** 2 + g[4] ** 2) + s["book_error_units"] ** 2
                              + max(prior * g[2], 0.5) for g in mine])
            w = np.array([g[2] ** 2 for g in mine]) / noise
            own = _huber_mean(x, w, s["huber"])
            evidence = float(np.sum([g[2] for g in mine]))
            k = s["shrink_hours"]
            self.rate[i] = max(0.0, (own * evidence + prior * k) / (evidence + k))

    def _cycles(self) -> list:
        """Per product, its purchase cycles (d1, d2, L, open days in [d1, d2)): L = the units bought at d2 less
        the units sold from d1 to d2. Cycles whose two ends have different prices are left out (the shop
        orders up to a level that follows its price)."""
        dl = self.dl
        out = []
        for i in range(dl.P):
            days = [d for d in dl.open_days if dl.purchase_q[i, d] > 0]
            rows = []
            for d1, d2 in zip(days, days[1:]):
                nights = [d for d in dl.open_days if d1 <= d < d2]
                if not nights or dl.price(i, d1) != dl.price(i, d2):
                    continue
                rows.append((d1, d2, float(dl.purchase_q[i, d2] - dl.units[i, d1:d2].sum()), nights))
            out.append(rows)
        return out

    def identity(self, i: int, window: list) -> tuple[float, float] | None:
        """(mean, variance) of product i's loss over the nights `window` from its purchase cycles, or None."""
        s, rows = self.s, self.cycles[i]
        if len(rows) < s["identity_min_cycles"]:
            return None
        if not hasattr(self, "_id_rate"):              # each product's loss per night; the shop's spread per night
            self._id_rate, res, nights = {}, 0.0, 0
            for j, rr in enumerate(self.cycles):
                if len(rr) < s["identity_min_cycles"]:
                    continue
                nj = np.array([len(c[3]) for c in rr], float)
                Lj = np.array([c[2] for c in rr], float)
                self._id_rate[j] = max(0.0, _huber_mean(Lj / nj, nj, s["huber"]))
                res += float(((Lj - self._id_rate[j] * nj) ** 2).sum())
                nights += int(nj.sum())
            self._night_var = res / max(nights, 1)
        n = np.array([len(c[3]) for c in rows], float)
        L = np.array([c[2] for c in rows], float)
        r = self._id_rate[i]
        k = s["identity_shrink_nights"]
        vn = (float(((L - r * n) ** 2).sum()) + k * self._night_var) / (n.sum() + k) + 0.25
        var_r = vn / n.sum()
        wset, covered = set(window), set()
        mean = var = 0.0
        for d1, d2, Lc, nights in rows:
            inside = [d for d in nights if d in wset]
            if not inside:
                continue
            covered.update(inside)
            f = len(inside) / len(nights)
            v_own, v_rate = vn * len(nights) * f ** 2, var_r * len(inside) ** 2 + vn * len(inside)
            w = (1 / v_own) / (1 / v_own + s["identity_rate_weight"] / v_rate)
            mean += w * Lc * f + (1 - w) * r * len(inside)
            var += 1 / (1 / v_own + s["identity_rate_weight"] / v_rate)
        u = len(wset - covered)
        mean += r * u
        var += vn * u + var_r * u ** 2
        return mean, var

    def moments(self, from_d: int) -> tuple[np.ndarray, np.ndarray]:
        dl, rec, s = self.dl, self.dl.record, self.s
        period = [d for d in sorted(rec.open) if d >= from_d]
        mean, var = np.zeros(dl.P), np.zeros(dl.P)
        if not period:
            return mean, var
        window = period[:-1]                                  # the nights in the period: all but the last day's
        a = 24 * period[0] + rec.open[period[0]][0]
        e = 24 * period[-1] + rec.open[period[-1]][1]
        hours = scores._open_slots(rec, a, e)
        for i, p in enumerate(dl.products):
            m0 = self.rate[i] * hours
            v0 = m0 + (0.5 * m0) ** 2 + 0.25
            ident = self.identity(i, window) if s["identity"] else None
            if ident is not None:
                m0, v0 = ident[0], ident[1] * s["identity_var_scale"] + 0.25
            counts = rec.counts.get(p, [])
            before = [c for c in counts if c[0] <= a]
            after = [c for c in counts if c[0] >= e]
            if before and after:
                (t1, c1), (t2, c2) = before[-1], after[0]
                span = scores._open_slots(rec, t1, t2)
                book = scores._book(rec, p, t1, c1, t2, c2) * hours / max(span, 1)
                vb = self.count_error ** 2 * (c1 ** 2 + c2 ** 2) + s["book_error_units"] ** 2 + 0.25
                prec = 1 / v0 + 1 / vb
                m = (m0 / v0 + book / vb) / prec
                mean[i], var[i] = max(m, 0.0), 1 / prec
            else:
                mean[i], var[i] = m0, v0
        return mean, var

    def draw(self, from_d: int, rng: np.random.Generator) -> np.ndarray:
        if not hasattr(self, "_m") or self._m[0] != from_d:
            self._m = (from_d, *self.moments(from_d))
        _, mean, var = self._m
        out = np.zeros(self.dl.P)
        for i in range(self.dl.P):
            if mean[i] <= 1e-6:
                continue
            shape = mean[i] ** 2 / max(var[i], 1e-9)
            out[i] = rng.gamma(shape, mean[i] / shape)
        return np.round(out)


END_STATE = ("last7", "cycle", "since_buy", "sold_since", "max_cycle", "stock_est", "avail_last", "count_last",
             "trail_zero", "cold")


def end_state(dl: Daily, i: int) -> list[float]:
    """What the record says of product i's stock at the cut, in END_STATE's order, from the record alone.

    last7       mean units sold per open day over the last 7 open days
    cycle       mean days between the product's purchase days (-1 with fewer than 2)
    since_buy   days from the last purchase day to the last open day, at least 0 (-1 without a purchase)
    sold_since  units sold on open days from the last purchase day on (0 without a purchase)
    max_cycle   the most units sold on open days between two consecutive purchase days (0 with fewer than 2)
    stock_est   the stock level (the median count, else max_cycle) less sold_since
    avail_last  the last recorded availability of the product (1 or 0; -1 when not recorded)
    count_last  the last stock count (-1 without one)
    trail_zero  open days at the end of the record on which the product sold nothing
    cold        1 for a cold-start case (schema.is_cold_start), else 0
    A purchase day is any day of the record with a purchase of the product, open or not.
    """
    rec = dl.record
    od = dl.open_days
    u = dl.units[i]
    last7 = float(np.mean([u[d] for d in od[-7:]])) if od else 0.0
    trail = 0
    for d in reversed(od):
        if u[d] > 0:
            break
        trail += 1
    pdays = [d for d in range(dl.D) if dl.purchase_q[i, d] > 0]
    since_buy = float(max(od[-1] - pdays[-1], 0)) if pdays and od else -1.0
    cycle = float(np.mean(np.diff(pdays))) if len(pdays) > 1 else -1.0
    sold_since = float(sum(u[d] for d in od if pdays and d >= pdays[-1]))
    per_cycle = [sum(u[d] for d in od if a <= d < b) for a, b in zip(pdays, pdays[1:])]
    max_cycle = float(max(per_cycle)) if per_cycle else 0.0
    counts = [q for _, q in rec.counts.get(dl.products[i], [])]
    level = float(np.median(counts)) if counts else max_cycle
    avail = rec.avail.get(dl.products[i]) if "avail" in rec.recorded else None
    return [last7, cycle, since_buy, sold_since, max_cycle, level - sold_since,
            float(avail[-1][1]) if avail else -1.0, float(counts[-1]) if counts else -1.0, float(trail),
            float(is_cold_start(rec))]


LINK_RAW = ("last7", "cycle", "since_buy", "sold_since", "max_cycle", "stock_est", "count", "trail_zero")


def link_inputs(state: list[float], p: float, ranges: dict | None = None) -> list[float]:
    """The stockout link's inputs, in STOCKOUT_LINK's coefficient order after the intercept: the logit of the
    simulated probability, then the end state (END_STATE) as it is and in ratios to the recent pace. First the
    eight readings in units or days (LINK_RAW) are clipped to `ranges` ({name: (low, high)}), the ranges the
    coefficients were fitted on, so a shop outside them is read as the nearest shop inside; every term below,
    the logs and ratios included, uses the clipped values. A reading the record does not have is never clipped:
    it keeps the value the coefficients were fitted with, as the fit set held such shops. That is the cycle (0)
    and max_cycle (0) with fewer than 2 purchase days, since_buy (-1) without a purchase, and the count (0)
    without one. The indicators (cycle unknown or known, the last availability, count unknown) read the record
    as it is."""
    last7, cyc, since_buy, sold_since, max_cycle, stock_est, avail_last, count_last, trail = state[:9]
    q = min(max(p, 1e-4), 1 - 1e-4)
    ranges = ranges or {}

    def raw(name: str, v: float) -> float:
        return min(max(v, ranges[name][0]), ranges[name][1]) if name in ranges else v
    has_cycle, has_buy, has_count = cyc >= 0, since_buy >= 0, count_last >= 0
    last7_c, sold_c, stock_c = raw("last7", last7), raw("sold_since", sold_since), raw("stock_est", stock_est)
    cyc_c = raw("cycle", cyc) if has_cycle else 0.0
    maxc_c = raw("max_cycle", max_cycle) if has_cycle else max_cycle
    since_c = raw("since_buy", since_buy) if has_buy else since_buy
    count_c = raw("count", count_last) if has_count else 0.0
    trail_c = raw("trail_zero", trail)
    return [math.log(q / (1 - q)),
            last7_c, cyc_c, float(cyc < 0), since_c, sold_c, maxc_c, stock_c,
            float(avail_last == 0), float(avail_last == 1), count_c, float(count_last < 0), trail_c,
            math.log1p(last7_c), min(max(stock_c / max(last7_c, 0.1), -30.0), 60.0),
            min(max(sold_c / max(maxc_c, 1.0), 0.0), 5.0),
            min(max(since_c / max(cyc_c, 1.0), 0.0), 10.0) * float(cyc > 0), math.log1p(trail_c),
            float(stock_c <= 0), min(max(count_c / max(last7_c, 0.1), 0.0), 60.0)]


class Event:
    def __init__(self, dl: Daily, method: str, settings=None, demand=None):
        self.dl, self.method = dl, method
        self.s = {**SETTINGS["event"], **(settings or {})}
        self.demand = demand
        self._pool: dict = {}

    def _windows(self, signal: set, k: int) -> tuple[int, int]:
        n = max(0, self.dl.D - k + 1)
        return sum(1 for s in range(n) if any(s <= d < s + k for d in signal)), n

    def _days_rate(self, signal: set) -> float:
        return len(signal) / max(1, len(self.dl.open_days))

    def _pooled(self, k: int) -> float:
        """The shop's share of k-day windows with a stockout, over every product."""
        if k not in self._pool:
            hits = n = 0
            rate = []
            for p in self.dl.products:
                sig = scores._stockout_days(self.dl.record, p)
                h, m = self._windows(sig, k)
                hits, n = hits + h, n + m
                rate.append(self._days_rate(sig))
            if n:
                self._pool[k] = (hits + 1) / (n + 2)
            else:
                q = float(np.mean(rate)) if rate else 0.1
                self._pool[k] = 1 - (1 - q) ** k
        return self._pool[k]

    def clim(self, q: dict) -> float:
        k, event = q["k"], q["event"]
        base = self.s["base_rate"].get(f"{event}/{k}")
        w = self.s["pool_weight"]
        if event == "stockout":
            sig = scores._stockout_days(self.dl.record, q["p"])
            prior = base if base is not None else self._pooled(k)
        else:
            sig = {slot // 24 for slot, v in self.dl.record.balances if v < q["v"]}
            prior = base if base is not None else scores.EVENT_PRIOR[event, k]
        hits, n = self._windows(sig, k)
        if n:
            return (hits + w * prior) / (n + w)
        days = self._days_rate(sig) if self.dl.open_days else 0.0
        own = 1 - (1 - days) ** k
        span = len(self.dl.open_days)
        return (own * span + w * k * prior) / (span + w * k)

    def books(self) -> dict | None:
        """The cash books read from the record, or None without a balance. The shop pays its invoices `terms`
        days after their date (the opening stock at once); each candidate in TERMS is weighed by how well it
        explains the moves between recorded balances (prior TERMS_PRIOR, Gaussian residuals), and what the
        balances keep missing per open day (till takings not rung, money taken out) is a drift, shrunk to 0."""
        if hasattr(self, "_books"):
            return self._books
        dl, rec, s = self.dl, self.dl.record, self.s
        self._books = None
        if not rec.balances or not dl.open_days:
            return None
        D = dl.D
        rev = np.zeros(D)
        for p in rec.products:
            for slot, q in rec.sales[p].items():
                rev[slot // 24] += q * rec.price_at(p, slot)
        inv = dl.purchase_cost.sum(0)
        opening = dl.open_days[0]
        bals = [(slot // 24, float(v)) for slot, v in rec.balances]
        terms, prior = list(s["terms"]), np.asarray(s["terms_prior"], float)
        pays = []
        for tau in terms:
            pay = np.zeros(D + max(terms) + 30)
            for d in range(D):
                if inv[d]:
                    pay[d if d == opening else d + tau] += inv[d]
            pays.append(pay)
        scale = max(1.0, float(rev[dl.open_days].mean()))
        sse, resid_sum = np.zeros(len(terms)), np.zeros(len(terms))
        n_open = 0
        for (d1, v1), (d2, v2) in zip(bals, bals[1:]):
            for t, pay in enumerate(pays):
                r = (v2 - v1) - float((rev[d1:d2] - dl.expense[d1:d2] - pay[d1:d2]).sum())
                sse[t] += r * r
                resid_sum[t] += r
            n_open += sum(1 for d in range(d1, d2) if dl.is_open[d])
        n_int = len(bals) - 1
        if n_int:
            sigma2 = max(float(sse.min()) / n_int, (s["terms_noise"] * scale) ** 2)
            logw = np.log(np.maximum(prior, 1e-12)) - 0.5 * (sse - sse.min()) / sigma2
        else:
            logw = np.log(np.maximum(prior, 1e-12))
        w = np.exp(logw - logw.max())
        w /= w.sum()
        d_last, v_last = bals[-1]
        since_open = sum(1 for d in range(d_last, D) if dl.is_open[d])
        drift = resid_sum / (n_open + s["drift_shrink_days"])            # per open day, by terms
        now = np.array([v_last + float((rev[d_last:] - dl.expense[d_last:] - pay[d_last:D]).sum()) + drift[t] * since_open
                        for t, pay in enumerate(pays)])
        self._books = {"terms": terms, "weight": w, "pays": pays, "now": now, "drift": drift, "D": D}
        return self._books

    def sim(self, q: dict, rng: np.random.Generator) -> float:
        books = self.books()
        if q["event"] != "cash_below" or books is None or self.demand is None:
            return self.clim(q)
        k, dl = q["k"], self.dl
        D = books["D"]
        price = np.array([[dl.price(i, D + j) for j in range(k)] for i in range(dl.P)], float)
        below = 0
        for _ in range(self.s["sim_paths"]):
            t = int(rng.choice(len(books["terms"]), p=books["weight"]))
            tau, pay = books["terms"][t], books["pays"][t]
            units, _ = self.demand.draw(k, rng)
            expenses, bought = self.demand.cost.draw(units, rng, split=True)
            due = pay[D:D + k].copy()                                       # invoices of the record falling due
            for j in range(k):
                if bought[j] and j + tau < k:
                    due[j + tau] += bought[j]
            flow = (units * price).sum(0) - expenses - due + books["drift"][t] * dl.future_open[:k]
            closes = books["now"][t] + np.cumsum(flow)
            below += bool((closes < q["v"]).any())
        p_sim = (below + 0.5) / (self.s["sim_paths"] + 1)
        b = self.s["blend"]
        return b * p_sim + (1 - b) * self.clim(q)

    def _stock(self, i: int):
        """(level, stock now, loss per open day) of product i, or None without purchases (t3.restock)."""
        if not hasattr(self, "_stocks"):
            self._stocks = {}
        if i not in self._stocks:
            self._stocks[i] = restock(self.dl, i)
        return self._stocks[i]

    def _last_share(self, i: int) -> float:
        """The share of product i's day units sold in the day's last open hour (shrunk to the shop's)."""
        rec, dl = self.dl.record, self.dl
        own = [0.0, 0.0]
        shop = [0.0, 0.0]
        for d in dl.open_days:
            lo, hi = rec.open[d]
            if hi - lo < 2:
                continue
            for x, p in enumerate(dl.products):
                day = rec.day_units(p, d)
                last = rec.units(p, d, hi - 1)
                shop[0] += last
                shop[1] += day
                if x == i:
                    own[0] += last
                    own[1] += day
        f_shop = shop[0] / shop[1] if shop[1] else 0.1
        w = self.s["last_share_units"]
        return (own[0] + w * f_shop) / (own[1] + w)

    def stockout_sim(self, q: dict, rng: np.random.Generator) -> float:
        """The stockout event as the format states it: the stock of p is 0 at the start of an open hour of days
        D to D+k-1, after that hour's deliveries. Per path and open day: a delivery day refills to the level at
        the opening; a stock of 0 at the opening is the event; so is a day whose demand before its last open
        hour (the day's units less LAST_SHARE_SCALE times the product's last-hour share) reaches the stock;
        what the day sells and the night loses carries over (a sell-out in the last hour counts only if the
        next opening is not a delivery). A product with no purchase for DELIST_CYCLES cycles is no longer
        restocked. The level and the stock now are scaled by LEVEL_SCALE (the level read from the record
        is an upper reading). Both scales were fitted on practice shops by Brier score: the daily demand
        draws are too narrow within a day, so taking the last hour out (LAST_SHARE_SCALE 1) made the
        probabilities too low, and 0 scores best."""
        i, k, dl = self.dl.index[q["p"]], q["k"], self.dl
        st = self._stock(i)
        cost = getattr(self.demand, "cost", None)
        if st is None or cost is None or cost.last_idx[i] is None:
            return self.clim(q)
        level, now, loss = st
        level, now = level * self.s["level_scale"], now * self.s["level_scale"]
        cyc, last = cost.cycle[i], cost.last_idx[i]
        pos = {d: n for n, d in enumerate(dl.open_days)}
        bought = [pos[d] for d in dl.open_days if dl.purchase_q[i, d] > 0]
        delisted = len(dl.open_days) - 1 - bought[-1] > self.s["delist_cycles"] * cyc
        refill = [not delisted and dl.future_open[j] and (cost.future_idx[j] - last) % cyc == 0 for j in range(k)]
        f_last = self._last_share(i) * self.s["last_share_scale"]
        n, hits = self.s["sim_paths"], 0
        for _ in range(n):
            units, _ = self.demand.draw(k, rng)
            stock = now
            for j in range(k):
                if not dl.future_open[j]:
                    continue
                if refill[j]:
                    stock = level
                if stock <= 0 or units[i, j] * (1.0 - f_last) >= stock:
                    hits += 1
                    break
                stock = max(0.0, stock - units[i, j] - loss)
        b = self.s["stock_blend"]
        return b * (hits + 0.5) / (n + 1) + (1 - b) * self.clim(q)

    def stockout_link(self, q: dict, p: float) -> float:
        """The simulated stockout probability p, re-read with what the record says of the product's stock at the
        cut: sigmoid(a + w . link_inputs), with (a, w) fixed per k and per warm or cold case (STOCKOUT_LINK) and
        the readings the record has clipped to that cell's fit ranges (STOCKOUT_RANGE).
        Without coefficients for the cell, p itself."""
        key = f"{q['k']}/{'cold' if is_cold_start(self.dl.record) else 'warm'}"
        coef = (self.s.get("stockout_link") or {}).get(key)
        if coef is None:
            return p
        x = link_inputs(end_state(self.dl, self.dl.index[q["p"]]), p, (self.s.get("stockout_range") or {}).get(key))
        z = coef[0] + sum(c * v for c, v in zip(coef[1:], x))
        return 1.0 / (1.0 + math.exp(-min(max(z, -30.0), 30.0)))

    def prob(self, q: dict, rng: np.random.Generator) -> float:
        if self.method == "sim" and q["event"] == "stockout":
            return float(self.stockout_link(q, min(max(self.stockout_sim(q, rng), 0.0), 1.0)))
        p = self.sim(q, rng) if self.method == "sim" else self.clim(q)
        return float(min(max(p, 0.0), 1.0))
