"""The baseline panel for the no_stockout scenario (track T1, hidden demand).

Each method answers from one case's record only, fitted on that case's history, with nothing kept
between cases. A query on a day the record shows the product did not run out is answered with the
record itself (its right answer). Otherwise the paths are the record plus the units the empty hours
would have sold, mixed with the record itself by the chance that the product really ran out.

  C   the record, as a point forecast (100 equal paths).
  B1  the empty hours filled from R0's rates, scaled by the day's level: the other products' units
      over R0's expectation for them that day, (obs + k) / (exp + k). Poisson; the stockout hour
      gets half an hour more. Where the record cannot tell (no count, no avail), it fills with the
      fixed chance FILL_UNKNOWN.
  B2  a censored-Poisson model fitted by backfitting: rate = product x hour x weekday x day level
      x product-hour x product-weekday, the last two shrunk to 1 (pseudo-counts BETA_HOUR,
      BETA_WEEKDAY), the day level shrunk by K_LEVEL. Hours after a stockout are left out; where
      the record cannot tell, an EM gives each day's chance of a stockout (the zero run against the
      fitted rate). The product's level on the queried day is a Gamma posterior from its units
      before the stockout (overdispersion fitted on daily totals), so the hours are negative
      binomial. The stockout hour's remaining share follows the arrival time of its last unit.
      A query's chance of a stockout, where unknown, uses the prior QUERY_OUT_PRIOR.
  B3  gradient-boosted trees (LightGBM, Poisson loss) trained by synthetic censoring of the case's
      history: every clean product-day is cut at every open hour, and the trees learn the units of
      each later hour from the units before the cut, the hour, the weekday, B2's base rate and the
      other products' level that day. Negative binomial around the trees' mean; B2's stockout chance.
      The trees are fitted on one thread with LightGBM's deterministic mode and row-wise histograms forced,
      as T3-gbt's, so the same case and seed give the same answer byte for byte whatever the load or cores.

The settings below were tuned on simulated practice worlds; SETTINGS lists them.
"""
from __future__ import annotations

import math

import numpy as np

from invoera import scores
from invoera.baselines import dist
from invoera.baselines.shop import IN_STOCK, OUT, UNKNOWN, Shop
from invoera.schema import ANSWER_FORMAT, PATHS, Record

SETTINGS = {
    "B1": {"k_level": 1.0, "stockout_hour_share": 0.5, "fill_unknown": 0.85},
    "B2": {"beta_hour": 20.0, "beta_weekday": 40.0, "k_level": 2.0, "iterations": 12, "query_out_prior": 0.3,
           "dispersion_range": (0.01, 2.0)},
    "B3": {"learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 100, "rounds": 150, "subsample": 0.8,
           "colsample": 0.9, "max_rows": 150_000, "dispersion_range": (0.01, 5.0)},
}
METHODS = ("C", "B1", "B2", "B3")


def _t1(record: Record) -> list:
    """The record's no_stockout queries (a cwm-events/1 case may ask other scenarios too)."""
    return [q for q in record.queries if q.get("scenario") == "no_stockout"]


def _paths(pmfs) -> list:
    return dist.quantile_paths(pmfs, PATHS)


def _record_paths(shop: Shop, i: int, d: int, hours) -> list:
    row = [float(shop.sales[i, d, h]) for h in hours]
    return [list(row) for _ in range(PATHS)]


def _hour_pmfs(shop, i, d, hours, out_chance, extra):
    """The record mixed with record + extra units: extra(h) gives the extra units' pmf at hour h."""
    pmfs = []
    for h in hours:
        rec = int(shop.sales[i, d, h])
        filled = dist.shift(extra(h), rec)
        pmfs.append(out_chance * filled + (1 - out_chance) * dist.point(rec, len(filled) - 1))
    return pmfs


# -- C ----------------------------------------------------------------------------------------------------------
def answer_c(record: Record, seed: int = 0) -> dict:
    shop = Shop(record)
    out = [{"id": q["id"], "paths": _record_paths(shop, shop.index[q["p"]], q["d"], q["hours"])}
           for q in _t1(record)]
    return {"format": ANSWER_FORMAT, "case": record.case["case"], "answers": out}


# -- B1 ---------------------------------------------------------------------------------------------------------
def _day_r0(record: Record, shop: Shop, d: int) -> np.ndarray:
    rates = np.zeros((shop.P, 24))
    for i, p in enumerate(shop.products):
        for h in range(shop.lo[d], shop.hi[d]):
            rates[i, h] = scores.r0_rate(record, p, d, h)
    return rates


def answer_b1(record: Record, seed: int = 0, settings=None) -> dict:
    s = {**SETTINGS["B1"], **(settings or {})}
    shop = Shop(record)
    w = shop.exposure()
    out = []
    for q in _t1(record):
        i, d, hours = shop.index[q["p"]], q["d"], q["hours"]
        if shop.state[i, d] == IN_STOCK:
            out.append({"id": q["id"], "paths": _record_paths(shop, i, d, hours)})
            continue
        r0 = _day_r0(record, shop, d)
        others = np.arange(shop.P) != i
        obs = (shop.sales[others, d] * w[others, d]).sum()
        exp = (r0[others] * w[others, d]).sum()
        level = (obs + s["k_level"]) / (exp + s["k_level"])
        sold = shop.last_sale[i, d] >= 0

        def extra(h):
            share = s["stockout_hour_share"] if sold and h == shop.cut[i, d] else 1.0
            return dist.poisson(r0[i, h] * level * share)
        chance = 1.0 if shop.state[i, d] == OUT else s["fill_unknown"]
        out.append({"id": q["id"], "paths": _paths(_hour_pmfs(shop, i, d, hours, chance, extra))})
    return {"format": ANSWER_FORMAT, "case": record.case["case"], "answers": out}


# -- B2 ---------------------------------------------------------------------------------------------------------
class CensoredPoisson:
    """rate[p, d, h] = a[p] g[h] wk[weekday d] L[d] rh[p, h] rw[p, weekday d], fitted on uncensored hours."""

    def __init__(self, shop: Shop, settings=None):
        self.s = s = {**SETTINGS["B2"], **(settings or {})}
        self.shop = shop
        P, D = shop.P, shop.D
        wd = shop.weekday
        self.a, self.g, self.wk = np.ones(P), np.ones(24), np.ones(7)
        self.L, self.rh, self.rw = np.ones(D), np.ones((P, 24)), np.ones((P, 7))
        self.out_share = np.zeros((P, D))
        candidate = (shop.state == UNKNOWN) & (shop.cut < shop.hi[None, :] - 1) & (shop.hi[None, :] > 0)
        hours = np.arange(24)
        first = shop.cut + (shop.last_sale >= 0)        # the first empty hour after the stockout hour
        tail = (hours[None, None, :] >= first[:, :, None]) & shop.is_open[None]
        prior = 0.3
        S = shop.sales
        for it in range(s["iterations"]):
            W = shop.exposure(self.out_share)
            SW = S * W
            def base():
                return (self.a[:, None, None] * self.g[None, None, :] * self.wk[wd][None, :, None]
                        * self.L[None, :, None] * self.rh[:, None, :] * self.rw[:, wd][:, :, None])
            E = base() * W
            self.a = self.a * (SW.sum((1, 2)) + 0.1) / (E.sum((1, 2)) + 0.1)
            E = base() * W
            self.g = np.where(E.sum((0, 1)) > 0, self.g * SW.sum((0, 1)) / np.maximum(E.sum((0, 1)), 1e-12), 1.0)
            E = base() * W
            for k in range(7):
                m = wd == k
                if E[:, m].sum() > 0:
                    self.wk[k] *= SW[:, m].sum() / E[:, m].sum()
            E = base() * W
            self.L = (SW.sum((0, 2)) + s["k_level"]) / (E.sum((0, 2)) / self.L + s["k_level"])   # shrunk to 1
            E = base() * W
            self.rh = (SW.sum(1) + s["beta_hour"]) / (E.sum(1) / self.rh + s["beta_hour"])
            E = base() * W
            sw, ew = np.zeros((P, 7)), np.zeros((P, 7))
            for k in range(7):
                m = wd == k
                sw[:, k], ew[:, k] = SW[:, m].sum((1, 2)), E[:, m].sum((1, 2))
            self.rw = (sw + s["beta_weekday"]) / (ew / self.rw + s["beta_weekday"])
            if candidate.any():
                lam = (base() * tail).sum(2)
                r = prior / (prior + (1 - prior) * np.exp(-lam))
                self.out_share = np.where(candidate, r, 0.0)
                prior = float(np.clip(self.out_share[candidate].mean(), 0.01, 0.99))
        self.rate = base()
        W = shop.exposure(self.out_share)
        full = (W.sum(2) >= shop.is_open.sum(1)[None, :] - 1e-9) & (shop.hi[None, :] > 0)
        e_day, s_day = self.rate.sum(2)[full], S.sum(2)[full]
        v = ((s_day - e_day) ** 2 - e_day).sum() / max((e_day ** 2).sum(), 1e-9)
        self.dispersion = float(np.clip(v, *s["dispersion_range"]))

    def base_rate(self) -> np.ndarray:
        """The rate without the day level."""
        return self.rate / np.where(self.L > 0, self.L, 1.0)[None, :, None]

    def out_chance(self, i: int, d: int, gamma_mean: float = 1.0) -> float:
        shop = self.shop
        if shop.state[i, d] == OUT:
            return 1.0
        if shop.state[i, d] == IN_STOCK:
            return 0.0
        lam = sum(self.rate[i, d, h] for h in shop.tail(i, d)) * gamma_mean
        prior = self.s["query_out_prior"]
        return prior / (prior + (1 - prior) * math.exp(-lam))

    def day_posterior(self, i: int, d: int) -> tuple[float, float]:
        """Gamma(shape, rate) of the product's level on day d, from its units before the stockout hour."""
        shop = self.shop
        before = range(shop.lo[d], shop.cut[i, d])
        k0 = 1.0 / self.dispersion
        return k0 + sum(shop.sales[i, d, h] for h in before), k0 + sum(self.rate[i, d, h] for h in before)


def _filled(shop, i, d, means, shape, out_chance, hours):
    """Paths from per-hour means (the stockout hour's share left after the stockout is mixed in)."""
    sold = shop.last_sale[i, d] >= 0

    def extra(h):
        if sold and h == shop.cut[i, d]:
            fr, wt = dist.stockout_fractions(int(shop.sales[i, d, h]), means[h])
            return dist.mix([dist.negbin(means[h] * f, shape, dist.KMAX) for f in fr], wt)
        return dist.negbin(means[h], shape)
    return _paths(_hour_pmfs(shop, i, d, hours, out_chance, extra))


def answer_b2(record: Record, seed: int = 0, settings=None, model: CensoredPoisson | None = None) -> dict:
    shop = model.shop if model else Shop(record)
    model = model or CensoredPoisson(shop, settings)
    out = []
    for q in _t1(record):
        i, d, hours = shop.index[q["p"]], q["d"], q["hours"]
        if shop.state[i, d] == IN_STOCK:
            out.append({"id": q["id"], "paths": _record_paths(shop, i, d, hours)})
            continue
        shape, rate = model.day_posterior(i, d)
        means = {h: model.rate[i, d, h] * shape / rate for h in hours}
        chance = model.out_chance(i, d, shape / rate)
        out.append({"id": q["id"], "paths": _filled(shop, i, d, means, shape, chance, hours)})
    return {"format": ANSWER_FORMAT, "case": record.case["case"], "answers": out}


# -- B3 ---------------------------------------------------------------------------------------------------------
def _features(shop, base, level, i, d, c, hs):
    lo, hi = shop.lo[d], shop.hi[d]
    pre_units = shop.sales[i, d, lo:c].sum()
    pre_base = base[i, d, lo:c].sum()
    return [[h, shop.weekday[d], h - c, hi - h, hi - lo, c - lo, pre_units, pre_base, base[i, d, h],
             level[i, d], (pre_units + 1) / (pre_base * level[i, d] + 1)] for h in hs]


def answer_b3(record: Record, seed: int = 0, settings=None) -> dict:
    import lightgbm as lgb

    s = {**SETTINGS["B3"], **(settings or {})}
    shop = Shop(record)
    b2 = CensoredPoisson(shop)
    base = b2.base_rate()
    W = shop.exposure(b2.out_share)
    # the other products' level on each day: their units over their base expectation
    sw, ew = (shop.sales * W).sum(2), (base * W).sum(2)
    level = ((sw.sum(0)[None, :] - sw) + 5.0) / ((ew.sum(0)[None, :] - ew) + 5.0)
    clean = ((shop.state == IN_STOCK) | ((shop.state == UNKNOWN) & (b2.out_share < 0.1))) & (shop.hi[None, :] > 0)
    rng = np.random.default_rng(seed)
    pairs = np.argwhere(clean)
    rng.shuffle(pairs)
    X, y, n = [], [], 0
    for i, d in pairs:
        lo, hi = shop.lo[d], shop.hi[d]
        for c in range(lo, hi):
            hs = range(c, hi)
            X.extend(_features(shop, base, level, i, d, c, hs))
            y.extend(shop.sales[i, d, h] for h in hs)
            n += len(hs)
        if n >= s["max_rows"]:
            break
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    trees = lgb.LGBMRegressor(objective="poisson", learning_rate=s["learning_rate"], num_leaves=s["num_leaves"],
                              min_child_samples=s["min_data_in_leaf"], n_estimators=s["rounds"],
                              subsample=s["subsample"], subsample_freq=1, colsample_bytree=s["colsample"],
                              random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
    trees.fit(X, y)
    mu = trees.predict(X)
    alpha = ((y - mu) ** 2 - mu).sum() / max((mu ** 2).sum(), 1e-9)
    shape = 1.0 / float(np.clip(alpha, *s["dispersion_range"]))
    out = []
    for q in _t1(record):
        i, d, hours = shop.index[q["p"]], q["d"], q["hours"]
        if shop.state[i, d] == IN_STOCK:
            out.append({"id": q["id"], "paths": _record_paths(shop, i, d, hours)})
            continue
        c = shop.cut[i, d]
        pred = trees.predict(np.asarray(_features(shop, base, level, i, d, c, hours), dtype=float))
        means = dict(zip(hours, pred))
        g_shape, g_rate = b2.day_posterior(i, d)
        chance = b2.out_chance(i, d, g_shape / g_rate)
        out.append({"id": q["id"], "paths": _filled(shop, i, d, means, shape, chance, hours)})
    return {"format": ANSWER_FORMAT, "case": record.case["case"], "answers": out}


ANSWER = {"C": answer_c, "B1": answer_b1, "B2": answer_b2, "B3": answer_b3}


def answer(method: str, record: Record, seed: int = 0, settings=None) -> dict:
    if method == "C":
        return answer_c(record, seed)
    return ANSWER[method](record, seed, settings)
