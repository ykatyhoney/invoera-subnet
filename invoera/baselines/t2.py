"""Track T2, `remove`: the other products' hours, and the visits lost, had p been off sale all of day d.

Day d is first taken as the shop sold it, not as the till logged it (TILL, invoera.baselines.till): per
path, the visits keyed at the close are moved back to their hours and the hours of a till outage filled.

Two methods; both start from the record of day d, take p's units out, and move each of p's units
to another product x with chance div[x] (a multinomial per hour, sum of div at most 1):
  share   div[x] = ALPHA x the share of x in the other products' units: switching in proportion to
          popularity, the classic share model with no fitted choice.
  choice  div[x] fitted on the record's own natural experiments: the hours of other days with p off
          sale (avail 0, or after its last sale on a day with the stockout sign, weighted by the
          censored-Poisson model's chance of a stockout). There, x's units above its expected units
          (its weekday-hour mean over the hours p was on sale, times the day's level read from those
          hours), per expected unit of p, estimate div[x], with Poisson noise plus a relative error MODEL_ERROR of
          the expectation. A sparse prior (few
          products are substitutes): x is one with chance SLAB_P, its share then N(SLAB_MEAN,
          SLAB_SD^2), else the prior below; div[x] is the posterior mean, cut at 0.
          The prior reads p's kind from the record (KIND): a product of the same kind comes from the same
          supplier, so its purchase days match p's (Jaccard at least KIND_JACCARD over the purchase days
          before d), and sits near p's price. kin[x] = exp(-|log price ratio| / KIND_NEAR) on those
          products, 0 elsewhere; the prior is KIND_ALPHA x ((1 - KIND_STRAY) kin / sum kin + KIND_STRAY x
          share), and x's slab chance is SLAB_P + KIND_SLAB x kin[x] / max kin. Without purchases recorded
          the supplier test is dropped; with no product of p's kind, the share model's ALPHA x share.
With baskets recorded, each visit of d holding p is lost as a whole: a visit with p alone with chance
SINGLE_LOSS (by default, the chance its units do not switch), a visit with other lines with chance MULTI_LOSS, and then its other lines go
too. `lost` counts the visits lost; without baskets only units are answered.
"""
from __future__ import annotations

import numpy as np

from invoera.baselines.daily import Daily
from invoera.baselines.panel import CensoredPoisson
from invoera.baselines.shop import OUT, UNKNOWN, Shop
from invoera.baselines.till import Till

SETTINGS = {
    "share": {"alpha": 0.2, "multi_loss": 0.0, "single_loss": None, "till": True, "till_settings": None},
    "choice": {"alpha": 0.2, "slab_p": 0.02, "slab_mean": 0.2, "slab_sd": 0.25, "model_error": 2.0,
               "multi_loss": 0.0, "single_loss": None, "till": True, "till_settings": None,
               "kind": True, "kind_alpha": 0.1, "kind_near": 0.15, "kind_jaccard": 0.6, "kind_stray": 0.15,
               "kind_slab": 0.0},
}


class Remove:
    def __init__(self, dl: Daily, method: str, settings=None, model: CensoredPoisson | None = None):
        self.dl, self.method = dl, method
        self.s = {**SETTINGS[method], **(settings or {})}
        self.shop = Shop(dl.record)
        self.model = model if method == "choice" else None
        if method == "choice" and self.model is None:
            self.model = CensoredPoisson(self.shop)
        self.till = Till(dl, self.s["till_settings"]) if self.s["till"] else None

    def diversion(self, i: int, d: int) -> np.ndarray:
        """div[x] over every product (0 at i)."""
        dl, s = self.dl, self.s
        share = dl.units.sum(1).astype(float)
        share[i] = 0.0
        share = share / share.sum() if share.sum() > 0 else share
        prior = s["alpha"] * share
        if self.method == "share":
            return prior
        slab_p = np.full(dl.P, s["slab_p"])
        kin = self._kin(i, d) if s["kind"] else None
        if kin is not None and kin.sum() > 0:
            prior = s["kind_alpha"] * ((1 - s["kind_stray"]) * kin / kin.sum() + s["kind_stray"] * share)
            slab_p = np.clip(slab_p + s["kind_slab"] * kin / kin.max(), 0.0, 0.95)
        shop = self.shop
        rec = dl.record
        w = np.zeros((dl.D, 24))
        p = dl.products[i]
        for e in dl.open_days:
            if e == d:
                continue
            lo, hi = rec.open[e]
            if "avail" in rec.recorded:
                for h in range(lo, hi):
                    if not rec.on_sale(p, 24 * e + h):
                        w[e, h] = 1.0
            elif shop.state[i, e] in (OUT, UNKNOWN):
                chance = 1.0 if shop.state[i, e] == OUT else self.model.out_share[i, e]
                for h in shop.tail(i, e):
                    w[e, h] = chance
        if not w.any():
            return prior
        expected = self._expected(w)
        exp_p = float((w * expected[i]).sum())
        if exp_p <= 0:
            return prior
        uplift = ((shop.sales - expected) * w[None]).sum((1, 2))
        exp_x = (expected * w[None]).sum((1, 2))
        est = uplift / exp_p
        var = (exp_x + 1.0 + (s["model_error"] * exp_x) ** 2) / exp_p ** 2    # Poisson noise + model error
        # sparse prior: x is a substitute (slab N(SLAB_MEAN, SLAB_SD^2)) with chance SLAB_P, else 0
        m, t2_ = s["slab_mean"], s["slab_sd"] ** 2
        like_slab = np.exp(-0.5 * (est - m) ** 2 / (var + t2_)) / np.sqrt(var + t2_)
        like_null = np.exp(-0.5 * est ** 2 / var) / np.sqrt(var)
        post = slab_p * like_slab / (slab_p * like_slab + (1 - slab_p) * like_null + 1e-300)
        div = post * (est / var + m / t2_) / (1.0 / var + 1.0 / t2_) + (1 - post) * prior
        div[i] = 0.0
        div = np.maximum(div, 0.0)
        total = div.sum()
        return div / total if total > 1 else div

    def _kin(self, i: int, d: int) -> np.ndarray:
        """kin[x]: how much x looks like a product of p's kind (same supplier, near price), from the record."""
        dl, s = self.dl, self.s
        rec = dl.record
        lp = np.log(np.maximum([dl.price(x, d) for x in range(dl.P)], 1))
        kin = np.exp(-np.abs(lp - lp[i]) / s["kind_near"])
        if "purchase" in rec.recorded:
            days = [set(np.nonzero(dl.purchase_q[x, :d] > 0)[0].tolist()) for x in range(dl.P)]
            a = days[i]
            for x in range(dl.P):
                b = days[x]
                jac = len(a & b) / len(a | b) if a | b else 0.0
                if jac < s["kind_jaccard"]:
                    kin[x] = 0.0
        kin[i] = 0.0
        return kin

    def _expected(self, w: np.ndarray) -> np.ndarray:
        """Each product's expected units per day and hour had p been on sale: its mean at that weekday
        and hour over the control hours (p on sale; weight 1 - w), times the day's level, read from
        every product in that day's control hours."""
        shop, dl = self.shop, self.dl
        ctrl = (1.0 - w) * shop.is_open
        Y = shop.sales
        base = np.zeros((dl.P, 7, 24))
        for wd in range(7):
            days = dl.weekday == wd
            if not days.any():
                continue
            c = ctrl[days].sum(0)
            base[:, wd] = np.where(c > 0, (Y[:, days] * ctrl[days][None]).sum(1) / np.maximum(c, 1e-9), 0.0)
        allc = ctrl.sum(0)
        pooled = np.where(allc > 0, (Y * ctrl[None]).sum(1) / np.maximum(allc, 1e-9), 0.0)
        base = np.where(base > 0, base, pooled[:, None, :])
        exp = base[:, dl.weekday]                                   # P, D, 24
        obs_day = (Y * ctrl[None]).sum((0, 2))
        exp_day = (exp * ctrl[None]).sum((0, 2))
        level = (obs_day + 5.0) / (exp_day + 5.0)
        return exp * level[None, :, None]

    def draw(self, q: dict, rng: np.random.Generator):
        """One path: (units [P - 1][H], lost visits or None)."""
        dl = self.dl
        i, d, hours = dl.index[q["p"]], q["d"], q["hours"]
        if not hasattr(self, "_div") or self._div[0] != (i, d):
            self._div = ((i, d), self.diversion(i, d))
        div = self._div[1]
        keep = [x for x in range(dl.P) if x != i]
        col = {h: k for k, h in enumerate(hours)}
        units = np.array([[self.shop.sales[x, d, h] for h in hours] for x in range(dl.P)], dtype=float)
        till = self.till
        visits = []
        if dl.record.has_baskets:
            for _, (hour, lines) in sorted(dl.visits(d).items()):
                if hour not in col:
                    continue
                if till is not None:
                    new = till.visit_hour(d, hour, lines, rng)
                    if new != hour and new in col:
                        for x, n in lines.items():
                            units[x, col[hour]] -= n
                            units[x, col[new]] += n
                        hour = new
                visits.append((hour, lines))
        elif till is not None:
            units = till.unbatch(d, hours, units, rng)
        if till is not None:
            hidden = till.fill(d, hours, rng)
            units += hidden
            if dl.record.has_baskets:                        # a hidden unit is a visit of its own
                for x, k in zip(*np.nonzero(hidden)):
                    visits.extend((hours[k], {int(x): 1}) for _ in range(int(hidden[x, k])))
        p_units = units[i].copy()
        units[i] = 0.0
        lost = None
        switch = div.sum()
        with_none = np.append(div, max(0.0, 1.0 - switch))
        with_none = with_none / with_none.sum()
        if dl.record.has_baskets and switch > 0:
            only_switch = np.append(div / switch, 0.0)
        else:
            only_switch = with_none
        moved = [(int(n), with_none) for n in p_units]       # without baskets: each unit switches or not
        if dl.record.has_baskets:
            lost = 0
            moved = [(0, with_none) for _ in hours]
            for hour, lines in visits:
                if i not in lines:
                    continue
                k = col[hour]
                if len(lines) == 1:                          # p alone: the visit switches or is lost
                    single = self.s["single_loss"]
                    if rng.random() < (1.0 - switch if single is None else single):
                        lost += 1
                    else:
                        units[:, k] += rng.multinomial(lines[i], only_switch)[:-1]
                elif rng.random() < self.s["multi_loss"]:    # the whole visit walks out
                    lost += 1
                    for x, n in lines.items():
                        if x != i:
                            units[x, k] -= n
                else:                                        # the visit stays; p's units switch or not
                    units[:, k] += rng.multinomial(lines[i], with_none)[:-1]
        for k, (n, probs) in enumerate(moved):
            if n:
                units[:, k] += rng.multinomial(n, probs)[:-1]
        return np.maximum(units[keep], 0.0), lost
