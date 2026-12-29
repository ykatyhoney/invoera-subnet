"""Panel entries for cwm-events/1 cases: each answers every query of a case from its record alone.

An entry names one method per scenario; scenarios it does not name use DEFAULT. Its skill on a
track is measured on that track's queries, so the panel's bar on a track is its best entry there:
  T1 (no_stockout) B2 (invoera.baselines.panel), its paths the quantiles of its distribution
  T2 (remove)      share, choice                  (invoera.baselines.t2)
  T3 (continue)    snaive, ets, gbt, stock        (invoera.baselines.t3)
  T4 (state_loss)  shrink;  (event) clim, sim     (invoera.baselines.t4)
Entry.draw(query, rng) gives one sampled answer to one query (a runner may call it once per path
with a fresh seed); answer(name, record, seed) gives the whole cwm-answer/1 with n paths per query,
path k of query number j drawn with numpy's generator seeded (seed, j, k).
Each method's SETTINGS (in its module) were tuned, per track, on simulated cwm-events/1 practice
shops (never the worlds a bar is measured on).
"""
from __future__ import annotations

import numpy as np

from invoera.baselines import panel, t2, t3, t4
from invoera.baselines.daily import Daily
from invoera.schema import ANSWER_FORMAT_1, Record

DEFAULT = {"no_stockout": "B2", "remove": "choice", "continue": "ets", "state_loss": "shrink", "event": "sim"}
ENTRIES = {
    "T2-share": {"remove": "share"},
    "T2-choice": {"remove": "choice"},
    "T3-snaive": {"continue": "snaive"},
    "T3-ets": {"continue": "ets"},
    "T3-gbt": {"continue": "gbt"},
    "T3-stock": {"continue": "stock"},
    "T4-clim": {"state_loss": "shrink", "event": "clim"},
    "T4-sim": {"state_loss": "shrink", "event": "sim"},
}
TRACK_ENTRIES = {"T2": ("T2-share", "T2-choice"), "T3": ("T3-snaive", "T3-ets", "T3-gbt", "T3-stock"),
                 "T4": ("T4-clim", "T4-sim")}
NEEDS_LIGHTGBM = ("T3-gbt",)


class Entry:
    """A fitted entry for one case. Fitting reads the record only."""

    def __init__(self, name: str, record: Record, seed: int = 0, settings: dict | None = None):
        self.name, self.record, self.seed = name, record, seed
        self.methods = {**DEFAULT, **ENTRIES[name]}
        self.settings = settings or {}
        self.daily = Daily(record)
        self._fitted: dict = {}

    def _get(self, key, make):
        if key not in self._fitted:
            self._fitted[key] = make()
        return self._fitted[key]

    def _b2(self):
        return self._get("b2", lambda: panel.CensoredPoisson(panel.Shop(self.record), self.settings.get("B2")))

    def _demand(self):
        m = self.methods["continue"]
        return self._get("demand", lambda: t3.fit(m, self.daily, self.settings.get(m), self.seed))

    def draw(self, q: dict, rng: np.random.Generator):
        sc = self.methods[q["scenario"]] if q["scenario"] in self.methods else None
        if q["scenario"] == "remove":
            model = self._get("remove", lambda: t2.Remove(self.daily, sc, self.settings.get(sc), self._b2()
                                                           if sc == "choice" else None))
            units, lost = model.draw(q, rng)
            return {"units": units.tolist(), **({"lost": float(lost)} if lost is not None else {})}
        if q["scenario"] == "continue":
            units, cost = self._demand().draw(q["h"], rng)
            return {"units": units.tolist(), "cost": [float(c) for c in cost]}
        if q["scenario"] == "state_loss":
            model = self._get("loss", lambda: t4.Loss(self.daily, self.settings.get("loss")))
            return {"loss": model.draw(q["from_d"], rng).tolist()}
        if q["scenario"] == "event":
            demand = self._demand() if sc == "sim" else None
            model = self._get("event", lambda: t4.Event(self.daily, sc, self.settings.get("event"), demand))
            return {"prob": model.prob(q, rng)}
        raise ValueError(f"no draw for {q['scenario']}")

    def answer_query(self, j: int, q: dict) -> dict:
        if q["scenario"] == "no_stockout":
            t1 = self._get("t1", lambda: {a["id"]: a for a in panel.answer_b2(
                self.record, self.seed, self.settings.get("B2"), self._b2())["answers"]})
            return t1[q["id"]]
        if q["scenario"] == "event":
            return {"id": q["id"], **self.draw(q, np.random.default_rng([self.seed, j]))}
        paths = [self.draw(q, np.random.default_rng([self.seed, j, k])) for k in range(q["n"])]
        out = {"id": q["id"]}
        for key in paths[0]:
            out[key] = [p[key] for p in paths]
        return out


def answer(name: str, record: Record, seed: int = 0, settings: dict | None = None) -> dict:
    entry = Entry(name, record, seed, settings)
    return {"format": ANSWER_FORMAT_1, "case": record.case["case"],
            "answers": [entry.answer_query(j, q) for j, q in enumerate(record.queries)]}
