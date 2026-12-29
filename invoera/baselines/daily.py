"""A cwm-events/1 record by product and day, and the pieces the T2 to T4 baselines share.

Daily(record) holds the daily units, the open days, weekdays, purchases, expenses, balances,
the visits (baskets) and the plan's next days. It also fits the shared day level: each product's
weekday profile, a shop-wide day factor and its AR(1) persistence, and the residual correlation
between products, so that sampled futures move together the way the record does.
"""
from __future__ import annotations

import math

import numpy as np

from invoera.schema import Record


class Daily:
    def __init__(self, record: Record):
        self.record = record
        self.products = list(record.products)
        self.index = {p: i for i, p in enumerate(self.products)}
        P, D = len(self.products), record.days
        self.P, self.D = P, D
        w0 = record.weekday0
        self.weekday = np.array([(w0 + d) % 7 for d in range(D)])
        self.is_open = np.array([d in record.open for d in range(D)])
        self.open_days = [d for d in range(D) if self.is_open[d]]
        self.units = np.zeros((P, D))
        for i, p in enumerate(self.products):
            for slot, q in record.sales[p].items():
                self.units[i, slot // 24] += q
        self.purchase_q = np.zeros((P, D))
        self.purchase_cost = np.zeros((P, D))
        self.last_cost = np.zeros(P)
        for i, p in enumerate(self.products):
            for slot, q, c in record.purchases.get(p, []):
                self.purchase_q[i, slot // 24] += q
                self.purchase_cost[i, slot // 24] += q * c
                self.last_cost[i] = c
        self.expense = np.zeros(D)
        for slot, v in record.expenses:
            self.expense[slot // 24] += v
        self.start = np.full(P, -1)                      # first day on sale (avail 1, else first sale)
        for i, p in enumerate(self.products):
            if "avail" in record.recorded and record.avail.get(p):
                ones = [s for s, v in record.avail[p] if v == 1]
                self.start[i] = ones[0] // 24 if ones else D
            elif record.sales[p]:
                self.start[i] = self.open_days[0] if self.open_days else 0
            else:
                self.start[i] = D
        # the plan
        self.future = [record.days + j for j in range(28)]
        self.future_open = np.array([d in record.plan_open for d in self.future])
        self.future_weekday = np.array([(w0 + d) % 7 for d in self.future])
        self.planned_expense = np.zeros(28)
        for slot, v in record.plan_expenses:
            j = slot // 24 - record.days
            if 0 <= j < 28:
                self.planned_expense[j] += v

    # -- prices --------------------------------------------------------------------------------------------------
    def price(self, i: int, d: int) -> int:
        hours = self.record.open_hours(d)
        slot = 24 * d + (hours[0] if hours else 0)
        return self.record.price_at(self.products[i], slot)

    # -- visits --------------------------------------------------------------------------------------------------
    def visits(self, d: int) -> dict:
        """The visits of day d: b -> (hour, {product index: units})."""
        if not hasattr(self, "_visits"):
            self._visits: dict = {}
            for ev in self.record.case["events"]:
                if ev.get("k") == "sale" and "b" in ev:
                    day = self._visits.setdefault(ev["t"] // 24, {})
                    _, lines = day.setdefault(ev["b"], (ev["t"] % 24, {}))
                    i = self.index[ev["p"]]
                    lines[i] = lines.get(i, 0) + ev["q"]
        return self._visits.get(d, {})


class DayLevel:
    """Per product: a weekday profile shrunk to the shop's, and a level; a shared day factor with AR(1)
    persistence; the residual correlation between products. Fitted on the open days on sale."""

    def __init__(self, daily: Daily, beta: float = 3.0):
        dl = daily
        P = dl.P
        on = np.zeros((P, dl.D), dtype=bool)
        for i in range(P):
            on[i] = dl.is_open & (np.arange(dl.D) >= dl.start[i])
        self.on = on
        Y = dl.units
        shop, seen = np.ones(7), []
        for w in range(7):
            m = on & (dl.weekday[None, :] == w)
            if m.any():
                shop[w] = Y[m].sum() / max(1, m.sum())
                seen.append(w)
        if seen:                                         # a weekday the record never saw open: the mean of the others
            shop[[w for w in range(7) if w not in seen]] = shop[seen].mean()
        shop = shop / max(1e-9, np.mean([shop[w] for w in set(dl.weekday[dl.is_open])] or [1.0]))
        self.level = np.array([Y[i, on[i]].mean() if on[i].any() else 0.0 for i in range(P)])
        prof = np.ones((P, 7))
        for i in range(P):
            for w in range(7):
                m = on[i] & (dl.weekday == w)
                obs, exp = Y[i, m].sum(), self.level[i] * shop[w] * m.sum()
                prof[i, w] = shop[w] * (obs + beta * self.level[i]) / (exp + beta * self.level[i]) if self.level[i] else shop[w]
        # renormalise each product's profile to mean 1 over the open weekdays
        open_w = sorted(set(dl.weekday[dl.is_open])) or list(range(7))
        prof /= np.maximum(prof[:, open_w].mean(1, keepdims=True), 1e-9)
        self.profile = prof
        self.fitted = self.level[:, None] * prof[:, dl.weekday]
        # shared day factor: log(total units / total fitted) on open days
        days = [d for d in dl.open_days if self.fitted[on[:, d], d].sum() > 0]
        f = np.array([math.log((Y[on[:, d], d].sum() + 1) / (self.fitted[on[:, d], d].sum() + 1)) for d in days])
        self.sigma = float(np.clip(f.std(), 0.02, 1.0)) if len(f) > 2 else 0.15
        self.rho = float(np.clip(np.corrcoef(f[:-1], f[1:])[0, 1], 0.0, 0.95)) if len(f) > 4 and f.std() > 0 else 0.3
        # recent level: the shared factor of the last 7 open days, shrunk
        recent = f[-7:] if len(f) else np.zeros(1)
        self.last_factor = float(f[-1]) if len(f) else 0.0
        self.recent = float(recent.mean() * len(recent) / (len(recent) + 3))
        # product dispersion (negative binomial) on the cells, after the day factor
        fac = np.ones(dl.D)
        for d, x in zip(days, f):
            fac[d] = math.exp(x)
        mu = self.fitted * fac[None, :]
        m = on & (mu > 0)
        v = (((Y - mu) ** 2 - mu)[m]).sum() / max(1e-9, (mu[m] ** 2).sum())
        self.dispersion = float(np.clip(v, 0.0, 3.0))

    def factors(self, rng: np.random.Generator, h: int) -> np.ndarray:
        """A shared day factor path for the next h days (AR(1) in logs from the last day's value)."""
        x, out = self.last_factor, np.empty(h)
        s = self.sigma * math.sqrt(max(1e-9, 1 - self.rho ** 2))
        for j in range(h):
            x = self.rho * x + s * rng.standard_normal()
            out[j] = math.exp(x - 0.5 * self.sigma ** 2 * (1 - self.rho ** (2 * (j + 1))))
        return out


def negbin_draw(rng: np.random.Generator, mu: np.ndarray, dispersion: float) -> np.ndarray:
    """Counts with mean mu and variance mu + dispersion mu^2 (Poisson at dispersion 0)."""
    mu = np.maximum(mu, 0.0)
    if dispersion <= 1e-6:
        return rng.poisson(mu).astype(float)
    shape = 1.0 / dispersion
    return rng.poisson(rng.gamma(shape, mu / shape)).astype(float)
