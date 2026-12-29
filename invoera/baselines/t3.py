"""Track T3, `continue`: the next h days of every product's units and the business's cost.

Three demand methods, each a forecast of the mean per product and day plus a way to draw paths:
  snaive  seasonal naive: the mean of the product's last SNAIVE_WEEKS same-weekday open days;
          negative binomial cells, independent.
  ets     exponential smoothing: the product's weekday profile (shrunk to the shop's) times a level
          smoothed from its deseasonalised days (the smoothing weight chosen per product by one-step
          error), with the shop's shared day factor taken out; paths add the shared AR(1) day factor
          and negative binomial cells.
  gbt     a per-day quantile model: LightGBM quantile regressions at QUANTILES, trained on rolling
          origins of the case's history (recent means, same-weekday mean, weekday, days ahead);
          days and products are linked by a Gaussian copula fitted on the record: a shared AR(1)
          day component (its persistence and weight measured on the residuals) plus a product part.
          The trees are fitted on one thread with LightGBM's deterministic mode and row-wise histograms
          forced (left to itself, LightGBM picks row- or column-wise by timing both), so the same record
          and seed give the same answers byte for byte on a machine, whatever its load or cores.
  stock   ets demand run through the shelf and the shop's orders (StockSim): units sold are capped by
          the stock, and the purchases are the orders up to the level on the delivery cycle.
Cost (all methods): the plan's scheduled expenses, plus each product's purchases on its delivery
cycle (the median gap between its recorded purchases, in open days, at the commonest phase, so that
one late delivery does not move the schedule), the quantity being the path's
units sold since the last purchase times the product's purchase-to-sales ratio, at the last unit
cost; plus unscheduled expenses (every recorded amount the plan does not schedule: repairs and the like)
at their recorded rate, shrunk to PRIOR_RATE with PRIOR_WEIGHT_DAYS of weight, drawn from the recorded
amounts (with none recorded, PRIOR_AMOUNT_DAYS of the plan's mean daily expenses).
A day the plan keeps closed sells nothing and costs only its scheduled expenses.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from invoera.baselines.daily import Daily, DayLevel, negbin_draw

SETTINGS = {
    "snaive": {"weeks": 12},
    "ets": {"alphas": (0.03, 0.08, 0.15, 0.3, 0.5), "beta_weekday": 30.0},
    "stock": {"alphas": (0.03, 0.08, 0.15, 0.3, 0.5), "beta_weekday": 30.0, "uncensor_k": 10.0, "elasticity": -0.8},
    "gbt": {"quantiles": (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95), "rounds": 120, "learning_rate": 0.05,
            "num_leaves": 7, "min_data_in_leaf": 150, "max_rows": 60_000, "min_origin": 7, "min_days": 21},
}
COST = {"prior_rate": 0.02, "prior_weight_days": 30.0, "prior_amount_days": 4.0}
_PHI = NormalDist()


class Cost:
    """Purchases on each product's cycle, scheduled and unscheduled expenses."""

    def __init__(self, dl: Daily, settings: dict | None = None):
        self.dl = dl
        rec = dl.record
        self.has_purchases = "purchase" in rec.recorded
        pos = {d: k for k, d in enumerate(dl.open_days)}
        self.cycle, self.last_idx, self.ratio, self.since = [], [], [], []
        for i in range(dl.P):
            days = [d for d in dl.open_days if dl.purchase_q[i, d] > 0]
            idx = [pos[d] for d in days]
            gaps = np.diff(idx)
            cyc = int(max(1, round(float(np.median(gaps))))) if len(gaps) else 7
            self.cycle.append(cyc)
            if idx:                                      # the schedule's phase: the commonest, a late delivery aside
                phases = [x % cyc for x in idx]
                ph = max(set(phases), key=lambda v: (phases.count(v), max(x for x in idx if x % cyc == v)))
                self.last_idx.append(max(x for x in idx if x % cyc == ph))
            else:
                self.last_idx.append(None)
            if len(days) >= 2:
                sold = dl.units[i, days[0]:days[-1]].sum()
                bought = dl.purchase_q[i, days[1]:days[-1] + 1].sum()
                self.ratio.append(float(np.clip(bought / sold, 0.5, 2.0)) if sold > 0 else 1.0)
            else:
                self.ratio.append(1.0)
            self.since.append(float(dl.units[i, days[-1]:].sum()) if days else 0.0)
        c = {**COST, **(settings or {})}
        planned = {v for _, v in rec.plan_expenses}
        extra = [v for _, v in rec.expenses if v not in planned]      # an amount the plan does not schedule
        n_open = max(1, len(dl.open_days))
        daily = float(dl.planned_expense[dl.future_open[:28]].sum()) / max(1, int(dl.future_open[:28].sum()))
        self.unscheduled = extra or ([max(1, round(c["prior_amount_days"] * daily))] if daily > 0 else [])
        w = c["prior_weight_days"]
        self.unscheduled_rate = (len(extra) + w * c["prior_rate"]) / (n_open + w) if self.unscheduled else 0.0
        n_hist = len(dl.open_days)
        self.future_idx = {}
        k = n_hist
        for j in range(28):
            if dl.future_open[j]:
                self.future_idx[j] = k
                k += 1

    def draw(self, units: np.ndarray, rng: np.random.Generator, split: bool = False):
        """Cost per day for one path of units [P][h]; with split, (expenses, purchases) per day."""
        dl, h = self.dl, units.shape[1]
        cost = dl.planned_expense[:h].copy()
        for j in range(h):
            if dl.future_open[j] and self.unscheduled and rng.random() < self.unscheduled_rate:
                cost[j] += self.unscheduled[rng.integers(len(self.unscheduled))]
        if split:
            expenses, cost = cost, np.zeros(h)
        if not self.has_purchases:
            return (expenses, cost) if split else cost
        for i in range(dl.P):
            if self.last_idx[i] is None:
                continue
            since, nxt = self.since[i], self.last_idx[i] + self.cycle[i]
            for j in range(h):
                k = self.future_idx.get(j)
                if k is None:
                    continue
                if k >= nxt:
                    cost[j] += round(self.ratio[i] * since) * dl.last_cost[i]
                    since = 0.0
                    while nxt <= k:
                        nxt += self.cycle[i]
                since += units[i, j]
        return (expenses, cost) if split else cost


def _same_weekday_mean(dl: Daily, on: np.ndarray, i: int, w: int, before: int, weeks: int) -> float:
    days = [d for d in range(before - 1, -1, -1) if on[i, d] and dl.weekday[d] == w][:weeks]
    if days:
        return float(dl.units[i, days].mean())
    rest = [d for d in range(before) if on[i, d]]
    return float(dl.units[i, rest].mean()) if rest else 0.0


class Demand:
    """Base: the mean per product and future day, drawn as negative binomial cells times a day factor."""

    shared = True

    def __init__(self, dl: Daily, settings: dict):
        self.dl, self.s = dl, settings
        self.level = DayLevel(dl, settings.get("beta_weekday", 3.0))
        self.cost = Cost(dl, settings.get("cost"))

    def mean(self, h: int) -> np.ndarray:
        raise NotImplementedError

    def draw(self, h: int, rng: np.random.Generator):
        mu = self.mean(h) * self.dl.future_open[None, :h]
        if self.shared:
            mu = mu * self.level.factors(rng, h)[None, :]
        units = negbin_draw(rng, mu, self.level.dispersion)
        return units, self.cost.draw(units, rng)


class SeasonalNaive(Demand):
    shared = False

    def _by_weekday(self) -> np.ndarray:
        """[P][7]: each product's same-weekday mean, from the record only, so worked out once and kept (a draw asks
        for the mean every path, and the event scenario draws many paths)."""
        if not hasattr(self, "_table"):
            dl, on = self.dl, self.level.on
            self._table = np.array([[_same_weekday_mean(dl, on, i, w, dl.D, self.s["weeks"]) for w in range(7)]
                                    for i in range(dl.P)], dtype=float).reshape(dl.P, 7)
        return self._table

    def mean(self, h):
        n = len(self.dl.future_weekday)
        if not 1 <= h <= n:
            raise ValueError(f"h must be 1 to {n} days (the plan's days), not {h}")
        return self._by_weekday()[:, self.dl.future_weekday[:h]]


class Ets(Demand):
    def __init__(self, dl, settings):
        super().__init__(dl, settings)
        lv = self.level
        fac = np.ones(dl.D)
        for d in dl.open_days:
            m = lv.on[:, d]
            f = lv.fitted[m, d].sum()
            if f > 0:
                fac[d] = (dl.units[m, d].sum() + 1) / (f + 1)
        self.state = np.zeros(dl.P)
        for i in range(dl.P):
            days = [d for d in dl.open_days if lv.on[i, d]]
            if not days:
                continue
            z = [dl.units[i, d] / max(1e-9, lv.profile[i, dl.weekday[d]] * fac[d]) for d in days]
            best = None
            for a in settings["alphas"]:
                x = float(np.mean(z[:7]))
                sse = 0.0
                for v in z:
                    sse += (v - x) ** 2
                    x += a * (v - x)
                if best is None or sse < best[0]:
                    best = (sse, x)
            self.state[i] = best[1]

    def mean(self, h):
        dl = self.dl
        return self.state[:, None] * self.level.profile[:, dl.future_weekday[:h]]


class QuantileGbt(Demand):
    """Quantile trees per level, linked across days and products by a fitted Gaussian copula."""

    def __init__(self, dl, settings, seed: int = 0):
        super().__init__(dl, settings)
        import lightgbm as lgb

        s, lv = settings, self.level
        X, y = [], []
        origins = list(range(s["min_origin"], dl.D))
        rng = np.random.default_rng(seed)
        rng.shuffle(origins)
        for o in origins:
            for i in range(dl.P):
                feats = self._features(i, o)
                for j in range(min(28, dl.D - o)):
                    t = o + j
                    if lv.on[i, t]:
                        X.append(feats + [j, dl.weekday[t], _same_weekday_mean(dl, lv.on, i, dl.weekday[t], o, 4)])
                        y.append(dl.units[i, t])
            if len(y) >= s["max_rows"]:
                break
        self.models = []
        if len(y) < 50 or dl.D < s["min_days"]:             # too short a record to learn from: ets instead
            return
        X, y = np.asarray(X, float), np.asarray(y, float)
        for a in s["quantiles"]:
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=s["rounds"],
                                  learning_rate=s["learning_rate"], num_leaves=s["num_leaves"],
                                  min_child_samples=s["min_data_in_leaf"], subsample=0.8, subsample_freq=1,
                                  random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True,
                                  verbose=-1)
            m.fit(X, y)
            self.models.append(m)
        # the copula's weight on the shared day component: the mean correlation of product residuals
        res = []
        for i in range(dl.P):
            d = [x for x in dl.open_days if lv.on[i, x]]
            if len(d) > 3:
                r = dl.units[i, d] - lv.fitted[i, d]
                sd = r.std()
                if sd > 0:
                    full = np.full(dl.D, np.nan)
                    full[d] = r / sd
                    res.append(full)
        w = 0.0
        if len(res) >= 2:
            R = np.array(res)
            cols = ~np.isnan(R).any(0)
            if cols.sum() > 3:
                C = np.corrcoef(R[:, cols])
                w = float(np.nanmean(C[~np.eye(len(C), dtype=bool)]))
        self.link = float(np.clip(w, 0.0, 0.9))

    def _features(self, i, o):
        dl, on = self.dl, self.level.on
        hist = [d for d in range(o) if on[i, d]]
        last7, last28 = hist[-7:], hist[-28:]
        m7 = float(dl.units[i, last7].mean()) if last7 else 0.0
        m28 = float(dl.units[i, last28].mean()) if last28 else 0.0
        zero = float((dl.units[i, last28] == 0).mean()) if last28 else 1.0
        return [m7, m28, zero, len(hist)]

    def quantiles(self, h):
        dl, lv = self.dl, self.level
        q = np.zeros((dl.P, h, len(self.models)))
        rows = []
        for i in range(dl.P):
            feats = self._features(i, dl.D)
            for j in range(h):
                w = dl.future_weekday[j]
                rows.append(feats + [j, w, _same_weekday_mean(dl, lv.on, i, w, dl.D, 4)])
        X = np.asarray(rows, float)
        for k, m in enumerate(self.models):
            q[:, :, k] = m.predict(X).reshape(dl.P, h)
        return np.maximum(np.sort(q, axis=2), 0.0)

    def draw(self, h, rng):
        dl = self.dl
        if not self.models:
            if not hasattr(self, "_ets"):
                self._ets = Ets(dl, SETTINGS["ets"])
            return self._ets.draw(h, rng)
        if not hasattr(self, "_q") or self._q.shape[1] < h:
            self._q = self.quantiles(h)
        q, levels = self._q[:, :h], np.asarray(self.s["quantiles"])
        rho, w = self.level.rho, self.link
        c = np.empty(h)
        x = rng.standard_normal()
        for j in range(h):
            c[j] = x
            x = rho * x + math.sqrt(1 - rho ** 2) * rng.standard_normal()
        z = math.sqrt(w) * c[None, :] + math.sqrt(1 - w) * rng.standard_normal((dl.P, h))
        u = np.vectorize(_PHI.cdf)(z)
        units = np.zeros((dl.P, h))
        for i in range(dl.P):
            for j in range(h):
                if not dl.future_open[j]:
                    continue
                units[i, j] = round(_inverse(u[i, j], levels, q[i, j]))
        return units, self.cost.draw(units, rng)


def _inverse(u: float, levels: np.ndarray, q: np.ndarray) -> float:
    """Piecewise-linear quantile function through (0, 0), the fitted levels, and a linear upper tail."""
    if u <= levels[0]:
        return q[0] * u / levels[0]
    if u >= levels[-1]:
        slope = (q[-1] - q[-2]) / (levels[-1] - levels[-2])
        return q[-1] + slope * (u - levels[-1])
    k = int(np.searchsorted(levels, u)) - 1
    return q[k] + (q[k + 1] - q[k]) * (u - levels[k]) / (levels[k + 1] - levels[k])


def restock(dl: Daily, i: int):
    """(level, stock now, loss per open day) of product i from its purchase lines, or None without any.
    The shop restocks up to a level on a cycle of open days, so an invoice refills what was sold and lost
    since the last one. The level is the largest of the invoices, the units sold in one cycle, and (where
    counted) the median count plus the units sold since the delivery; the stock now is that level less the
    units sold and lost since the last invoice (or the closing count, if there is one)."""
    rec = dl.record
    days = [d for d in dl.open_days if dl.purchase_q[i, d] > 0]
    if not days:
        return None
    qs = [float(dl.purchase_q[i, d]) for d in days]
    cycle_sales = [float(dl.units[i, a:b].sum()) for a, b in zip(days, days[1:])]
    refill = [q - s for q, s in zip(qs[1:], cycle_sales)]
    spans = [sum(1 for d in dl.open_days if a <= d < b) for a, b in zip(days, days[1:])]
    loss = float(np.median([max(0.0, r) / max(1, n) for r, n in zip(refill, spans)])) if refill else 0.0
    level = max(qs + cycle_sales)
    last, now = days[-1], None
    counted = []
    for slot, c in rec.counts.get(dl.products[i], []):
        d = slot // 24
        prev = [x for x in days if x <= d]
        hours = rec.open_hours(d)
        if hours and slot % 24 == hours[-1] + 1 and d == dl.open_days[-1]:
            now = float(c)                               # a closing count on the last day
        elif prev and hours and slot % 24 == hours[0]:
            counted.append(c + float(dl.units[i, prev[-1]:d].sum()) + loss * sum(
                1 for x in dl.open_days if prev[-1] <= x < d))
    if counted:
        level = max(level, float(np.median(counted)))
    if now is not None:
        level = max(level, now)
    else:
        since = sum(1 for d in dl.open_days if d >= last)
        now = max(0.0, level - float(dl.units[i, last:].sum()) - loss * since)
    return level, now, loss


class StockSim(Ets):
    """ets demand run through the shop's stock: each product's demand (its ets mean, raised by the share
    the record's stockouts hid, UNCENSOR_K days of weight, and moved by the plan's price against the last
    one with elasticity ELASTICITY) sells what is on the shelf; on its delivery cycle the shop orders up to
    its level (restock), scaled by the last purchase's price over the day's price (a shop orders more of
    what it puts on promotion), and pays the units ordered at the last unit cost. The stock now is the
    level less what was sold and lost since the last order (the purchase identity: a count is noisier).
    Expenses as Cost."""

    def __init__(self, dl, settings):
        super().__init__(dl, settings)
        from invoera.baselines.shop import IN_STOCK, Shop

        shop = Shop(dl.record)
        s = self.s
        self.up = np.ones(dl.P)
        for i in range(dl.P):
            on = [d for d in dl.open_days if self.level.on[i, d]]
            ins = [d for d in on if shop.state[i, d] == IN_STOCK]
            if len(on) < 7 or len(ins) == len(on) or not ins:
                continue
            fit = self.level.fitted[i]
            r_in = dl.units[i, ins].sum() / max(1e-9, fit[ins].sum())
            r_all = dl.units[i, on].sum() / max(1e-9, fit[on].sum())
            if r_all > 0:
                w = len(ins) / (len(ins) + s["uncensor_k"])
                self.up[i] = float(np.clip(1.0 + w * (r_in / r_all - 1.0), 1.0, 2.0))
        self.stock = []
        for i in range(dl.P):                            # the stock now by the purchase identity (a count is noisy)
            st = restock(dl, i)
            if st is not None:
                last = max(d for d in dl.open_days if dl.purchase_q[i, d] > 0)
                since = sum(1 for d in dl.open_days if d >= last)
                st = (st[0], max(0.0, st[0] - float(dl.units[i, last:].sum()) - st[2] * since), st[2])
            self.stock.append(st)
        last = dl.open_days[-1] if dl.open_days else dl.D - 1
        self.p_last = np.array([max(1, dl.price(i, last)) for i in range(dl.P)], float)
        pdays = [[d for d in dl.open_days if dl.purchase_q[i, d] > 0] for i in range(dl.P)]
        self.p_buy = np.array([max(1, dl.price(i, pd[-1])) if pd else 1 for i, pd in enumerate(pdays)], float)
        self.p_fut = np.array([[max(1, dl.price(i, dl.D + j)) for j in range(28)] for i in range(dl.P)], float)

    def mean(self, h):
        e = self.s["elasticity"]
        return super().mean(h) * self.up[:, None] * (self.p_fut[:, :h] / self.p_last[:, None]) ** e

    def draw(self, h: int, rng: np.random.Generator):
        dl, cost = self.dl, self.cost
        mu = self.mean(h) * dl.future_open[None, :h] * self.level.factors(rng, h)[None, :]
        demand = negbin_draw(rng, mu, self.level.dispersion)
        expenses, bought = cost.draw(demand, rng, split=True)
        if not cost.has_purchases:
            return demand, expenses
        units, bought = demand.copy(), np.zeros(h)
        for i in range(dl.P):
            st = self.stock[i]
            if st is None or cost.last_idx[i] is None:
                continue
            level, stock, loss = st
            cyc, last = cost.cycle[i], cost.last_idx[i]
            for j in range(h):
                if not dl.future_open[j]:
                    continue
                if (cost.future_idx[j] - last) % cyc == 0:
                    target = math.ceil(level * self.p_buy[i] / self.p_fut[i, j] - 1e-9)
                    q = max(0, target - round(stock))
                    bought[j] += q * dl.last_cost[i]
                    stock = stock + q
                units[i, j] = min(units[i, j], max(0.0, math.floor(stock)))
                stock = max(0.0, stock - units[i, j] - loss)
        return units, expenses + bought


METHODS = {"snaive": SeasonalNaive, "ets": Ets, "gbt": QuantileGbt, "stock": StockSim}


def fit(method: str, dl: Daily, settings=None, seed: int = 0) -> Demand:
    s = {**SETTINGS[method], **(settings or {})}
    return QuantileGbt(dl, s, seed) if method == "gbt" else METHODS[method](dl, s)
