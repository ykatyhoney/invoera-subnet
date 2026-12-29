"""The till's log, repaired: a record shows what the till rang, which is not quite what the shop sold.

Two errors a cwm-events/1 record can carry, both read from the record alone:
  outage    a run of open hours in which nothing at all is rung while the shop is open. A run of hours
            with no line in the whole shop is an outage with the posterior chance
            OUTAGE_PRIOR / (OUTAGE_PRIOR + (1 - OUTAGE_PRIOR) exp(-OUTAGE_SCALE mu)), mu the units the till
            would ring there in a usual day: the shop's weekday-hour means, times the day's level read from
            its other hours (OUTAGE_SCALE < 1: quiet hours are emptier than Poisson).
  batching  a share of visits keyed at the last open hour of the day. Only where `avail` is not recorded
            (an avail log pins every sale before the product ran out). Pooled over the record's days of at
            least MIN_HOURS open hours, the last hour's units L, the other hours' units M over n hours:
            with batched share b and r = b / (1 - b), L = KAPPA m (1 + r) + r M, m = M / n, KAPPA the last
            hour's usual size against the mean of the others. r is read from that, less MARGIN (the
            spread of KAPPA between shops), and a unit rung in the last hour was batched with chance
            PI = r M / L.
The settings were fitted on simulated practice shops (the posterior's calibration; KAPPA the median of
shops without batching).
A repaired day, one path at a time: each unit rung in the last hour (each visit, with baskets) is moved
back with chance PI to an earlier open hour, drawn by the product's hour profile; each outage run is,
with its chance, filled with Poisson draws of every product's usual units in those hours.
"""
from __future__ import annotations

import math

import numpy as np

from invoera.baselines.daily import Daily

SETTINGS = {"outage_prior": 0.01, "outage_scale": 0.5, "kappa": 0.75, "margin": 0.0, "min_hours": 3, "level_k": 5.0}


class Till:
    def __init__(self, dl: Daily, settings: dict | None = None):
        self.dl, self.s = dl, {**SETTINGS, **(settings or {})}
        rec = dl.record
        P = dl.P
        self.rung = np.zeros((P, dl.D, 24))
        for i, p in enumerate(dl.products):
            for slot, q in rec.sales[p].items():
                self.rung[i, slot // 24, slot % 24] += q
        self.hours = {d: rec.open[d] for d in dl.open_days}
        # weekday-hour means of what the till rings, per product
        self.mean = np.zeros((P, 7, 24))
        pooled = np.zeros((P, 24))
        n_all = np.zeros(24)
        for w in range(7):
            days = [d for d in dl.open_days if dl.weekday[d] == w]
            cnt = np.zeros(24)
            tot = np.zeros((P, 24))
            for d in days:
                lo, hi = self.hours[d]
                cnt[lo:hi] += 1
                tot[:, lo:hi] += self.rung[:, d, lo:hi]
            self.mean[:, w] = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
            pooled += tot
            n_all += cnt
        pooled = np.where(n_all > 0, pooled / np.maximum(n_all, 1), 0.0)
        seen = np.array([any(dl.weekday[d] == w for d in dl.open_days) for w in range(7)])
        for w in range(7):
            if not seen[w]:
                self.mean[:, w] = pooled
        self.pi, self.r = self._batching()

    def _batching(self):
        dl, s = self.dl, self.s
        if "avail" in dl.record.recorded:
            return 0.0, 0.0
        L = M = m = 0.0
        for d in dl.open_days:
            lo, hi = self.hours[d]
            if hi - lo < s["min_hours"]:
                continue
            day = self.rung[:, d]
            L += day[:, hi - 1].sum()
            M += day[:, lo:hi - 1].sum()
            m += day[:, lo:hi - 1].sum() / (hi - lo - 1)
        if L <= 0 or M <= 0:
            return 0.0, 0.0
        k = s["kappa"]
        r = max(0.0, (L - k * m) / (k * m + M) - s["margin"])
        return float(min(1.0, r * M / L)), float(r)

    def expected(self, d: int) -> np.ndarray:
        """Each product's usual rung units per hour of day d [P][24], times the day's level."""
        dl = self.dl
        base = self.mean[:, dl.weekday[d]]
        lo, hi = self.hours[d]
        hrs = [h for h in range(lo, hi) if self.rung[:, d, h].sum() > 0]
        obs, exp = self.rung[:, d, hrs].sum(), base[:, hrs].sum()
        k = self.s["level_k"]
        return base * (obs + k) / (exp + k)

    def outages(self, d: int) -> list:
        """[(hours, chance)]: the runs of open hours of day d with nothing rung, and the chance each is an outage."""
        lo, hi = self.hours[d]
        tot = self.rung[:, d].sum(0)
        exp = self.expected(d).sum(0)
        runs, h = [], lo
        prior = self.s["outage_prior"]
        while h < hi:
            if tot[h] == 0:
                a = h
                while h < hi and tot[h] == 0:
                    h += 1
                mu = float(exp[a:h].sum())
                post = prior / (prior + (1 - prior) * math.exp(-self.s["outage_scale"] * mu))
                if post > 1e-3:
                    runs.append((list(range(a, h)), post))
            else:
                h += 1
        return runs

    def profile(self, d: int, i: int | None = None) -> np.ndarray:
        """The hour weights of day d's open hours before the last (one product's, shrunk to the shop's)."""
        lo, hi = self.hours[d]
        base = self.mean[:, self.dl.weekday[d], lo:hi - 1]
        shop = base.sum(0) + 1e-9
        if i is None:
            return shop / shop.sum()
        own = base[i]
        w = own / max(own.sum(), 1e-9) * own.sum() / (own.sum() + 3.0) + shop / shop.sum() * 3.0 / (own.sum() + 3.0)
        return w / w.sum()

    def fill(self, d: int, hours: list, rng: np.random.Generator) -> np.ndarray:
        """One draw of the units the outages of day d hid [P][len(hours)] (zeros where there is none)."""
        col = {h: k for k, h in enumerate(hours)}
        out = np.zeros((self.dl.P, len(hours)))
        runs = self.outages(d)
        if not runs:
            return out
        exp = self.expected(d)
        if self.pi:                                      # the earlier hours ring 1 / (1 + r) of their units,
            lo, hi = self.hours[d]                       # the last hour 1 / (1 - PI) of its own
            exp[:, lo:hi - 1] *= 1.0 + self.r
            exp[:, hi - 1] *= 1.0 - self.pi
        for run, post in runs:
            if rng.random() >= post:
                continue
            for h in run:
                if h in col:
                    out[:, col[h]] = rng.poisson(exp[:, h])
        return out

    def unbatch(self, d: int, hours: list, units: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Units [P][len(hours)] with the last hour's batched units moved back (no baskets)."""
        if not self.pi or len(hours) < 2:
            return units
        lo, hi = self.hours[d]
        if hours[-1] != hi - 1 or hours[0] != lo:
            return units
        units = units.copy()
        for i in range(units.shape[0]):
            k = int(units[i, -1])
            if k:
                m = rng.binomial(k, self.pi)
                if m:
                    units[i, -1] -= m
                    units[i, :-1] += rng.multinomial(m, self.profile(d, i))
        return units

    def visit_hour(self, d: int, hour: int, lines: dict, rng: np.random.Generator) -> int:
        """The hour a visit rung at `hour` was made: moved back with chance PI if rung in the last hour."""
        lo, hi = self.hours[d]
        if not self.pi or hour != hi - 1 or hi - lo < 2 or rng.random() >= self.pi:
            return hour
        w = sum(self.profile(d, x) * n for x, n in lines.items())
        return lo + int(rng.choice(len(w), p=w / w.sum()))
