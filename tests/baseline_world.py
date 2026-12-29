"""A small simulated shop in cwm-events/1, with its exact answers, for the baseline tests.

Six products, 56 days, open 8 to 18 except on weekday 6. Demand is Poisson by hour: a product rate times a
weekday factor times a shared AR(1) day factor. Product 0 goes off sale from 14:00 on random days, and
60% of its customers then buy product 1. Stock is delivered every 3 days up to a level, with a noisy
weekly count, a steady loss (theft) of product 2, and one delivery note entered with a pack too many.
Wages are paid every weekday 4 (scheduled, so in the plan); other expenses come at random. The answers
come from the same simulation: the twin with product 0 off sale for remove, and 16 futures.
"""
from __future__ import annotations

import json
import math

import numpy as np

from invoera.schema import KINDS_1, cash_threshold, check_case

P, D, FUT, M = 6, 56, 14, 16
OPEN, CLOSE = 8, 18
BASE = np.array([12.0, 6.0, 10.0, 3.0, 8.0, 2.0])
PRICE = [300, 450, 200, 900, 250, 1200]
COST = [180, 270, 120, 540, 150, 720]
WEEKDAY = np.array([1.0, 0.9, 0.95, 1.05, 1.2, 1.4, 1.0])
LEVEL, WAGES, START_CASH = 120, 9000, 40000
IDS = [f"p_{0xa000 + i:04x}" for i in range(P)]
ORDER = {k: i for i, k in enumerate(KINDS_1)}


def _open(d: int) -> bool:
    return d % 7 != 6


def _day(rng, fac, d, off0: bool, units_out: np.ndarray):
    """One day's demand by product and hour; product 0's off-sale customers switch to 1 with chance 0.6."""
    lam = BASE[:, None] * WEEKDAY[d % 7] * fac / (CLOSE - OPEN) * np.ones((P, CLOSE - OPEN))
    dem = rng.poisson(lam)
    sales = dem.copy()
    if off0:
        cut = 14 - OPEN
        moved = rng.binomial(dem[0, cut:], 0.6)
        sales[0, cut:] = 0
        sales[1, cut:] += moved
    units_out[:] = dem
    return sales


def make(seed: int = 1, terms: int = 0):
    """(case dict, truths by query id, the record) for one simulated shop. `terms`: the history's invoices
    after the first day are paid that many days after their date (the futures always pay at once)."""
    rng = np.random.default_rng(seed)
    x, factors = 0.0, []
    for _ in range(D + FUT):
        x = 0.5 * x + math.sqrt(1 - 0.25) * 0.2 * rng.standard_normal()
        factors.append(math.exp(x - 0.02))
    events = []
    stock = np.full(P, LEVEL)
    cash = START_CASH
    hist_units = np.zeros((P, D))
    days_off = set()
    remove_day = None
    loss = np.zeros((P, D))
    twin = None
    payable: dict = {}
    for d in range(D):
        due = payable.pop(d, 0)
        if not _open(d):
            cash -= due
            continue
        t0 = 24 * d + OPEN
        events.append({"k": "open", "d": d, "from": OPEN, "to": CLOSE})
        open_idx = sum(1 for e in range(d) if _open(e))
        if d % 7 == 0:
            events.append({"k": "balance", "t": t0, "v": int(cash)})
        cash -= due
        if open_idx % 3 == 0:
            for i in range(P):
                q = int(LEVEL - stock[i])
                if q > 0:
                    noted = q + 6 if (i == 3 and d == 51) else q
                    events.append({"k": "delivery", "t": t0, "p": IDS[i], "q": noted})
                    events.append({"k": "purchase", "t": t0, "p": IDS[i], "q": noted, "c": COST[i]})
                    if terms and d > 0:
                        payable[d + terms] = payable.get(d + terms, 0) + noted * COST[i]
                    else:
                        cash -= noted * COST[i]
                    stock[i] += q
        if d % 7 == 0 or d == 49:
            for i in range(P):
                events.append({"k": "count", "t": t0, "p": IDS[i],
                               "q": max(0, int(round(stock[i] * (1 + 0.04 * rng.standard_normal()))))})
        if d == 0:
            for i in range(P):
                events.append({"k": "price", "t": t0, "p": IDS[i], "v": PRICE[i]})
                events.append({"k": "avail", "t": t0, "p": IDS[i], "v": 1})
        off0 = d >= 3 and rng.random() < 0.2 and d != D - 3
        dem = np.zeros((P, CLOSE - OPEN), dtype=int)
        sales = _day(rng, factors[d], d, off0, dem)
        if d == D - 3:
            remove_day = d
            moved = rng.binomial(dem[0], 0.6)
            twin = sales.copy()
            twin[1] += moved
        if off0:
            days_off.add(d)
            events.append({"k": "avail", "t": 24 * d + 14, "p": IDS[0], "v": 0})
            if _open(d + 1):
                events.append({"k": "avail", "t": 24 * (d + 1) + OPEN, "p": IDS[0], "v": 1})
            elif d + 2 < D:
                events.append({"k": "avail", "t": 24 * (d + 2) + OPEN, "p": IDS[0], "v": 1})
        for i in range(P):
            for j in range(CLOSE - OPEN):
                if sales[i, j]:
                    events.append({"k": "sale", "t": t0 + j, "p": IDS[i], "q": int(sales[i, j]), "v": PRICE[i]})
            stock[i] -= sales[i].sum()
            hist_units[i, d] = sales[i].sum()
            cash += sales[i].sum() * PRICE[i]
        theft = rng.poisson([0.1, 0.1, 1.5, 0.1, 0.1, 0.1])
        theft = np.minimum(theft, stock)
        stock -= theft
        loss[:, d] = theft
        if d % 7 == 4:
            events.append({"k": "expense", "t": t0, "v": WAGES})
            cash -= WAGES
        elif rng.random() < 0.08:
            v = int(rng.integers(500, 2500))
            events.append({"k": "expense", "t": t0 + 1, "v": v})
            cash -= v
    for i in range(P):                                   # closing counts on the last day
        events.append({"k": "count", "t": 24 * (D - 2) + CLOSE, "p": IDS[i],
                       "q": max(0, int(round(stock[i] * (1 + 0.04 * rng.standard_normal()))))})
    plan = []
    for j in range(28):
        d = D + j
        if _open(d):
            plan.append({"k": "open", "d": d, "from": OPEN, "to": CLOSE})
            if d % 7 == 4:
                plan.append({"k": "expense", "t": 24 * d + OPEN, "v": WAGES})
    hours = list(range(OPEN, CLOSE))
    queries = [{"id": "q_r", "scenario": "remove", "p": IDS[0], "d": remove_day, "hours": hours, "n": 100},
               {"id": "q_c", "scenario": "continue", "h": 7, "n": 100},
               {"id": "q_l", "scenario": "state_loss", "from_d": D - 7, "n": 100},
               {"id": "q_s", "scenario": "event", "event": "stockout", "p": IDS[0], "k": 7}]
    case = {"format": "cwm-events/1", "case": f"c_{seed:016x}", "calendar": {"days": D, "weekday0": 0},
            "currency": {"code": "x", "minor": 100},
            "recorded": ["open", "sale", "price", "count", "delivery", "avail", "purchase", "expense", "balance"],
            "products": [{"p": p, "unit": "each"} for p in IDS], "events": events,
            "plan": {"days": 28, "events": plan}, "queries": queries}

    def key(e):
        return (24 * e["d"], 0, "") if e["k"] == "open" else (e["t"], ORDER[e["k"]], e.get("p", ""))
    case["events"].sort(key=key)
    record = check_case(json.loads(json.dumps(case)))
    v = cash_threshold(record, 14)
    case["queries"].append({"id": "q_m", "scenario": "event", "event": "cash_below", "k": 14, "v": int(v)})
    record = check_case(json.loads(json.dumps(case)))
    # the futures
    futures, outs, below = [], [], []
    for _ in range(M):
        r = np.random.default_rng(rng.integers(1 << 32))
        xs, fstock, fcash, units, rev, cost, out0, low = x, stock.copy(), cash, [], [], [], 0, 0
        open_idx = sum(1 for e in range(D) if _open(e))
        for j in range(FUT):
            d = D + j
            xs = 0.5 * xs + math.sqrt(0.75) * 0.2 * r.standard_normal()
            u, c = np.zeros(P, dtype=int), 0
            if _open(d):
                if open_idx % 3 == 0:
                    for i in range(P):
                        q = int(LEVEL - fstock[i])
                        if q > 0:
                            c += q * COST[i]
                            fstock[i] += q
                open_idx += 1
                off = r.random() < 0.2
                dem = np.zeros((P, CLOSE - OPEN), dtype=int)
                s = _day(r, math.exp(xs - 0.02), d, off, dem)
                if off and j < 7:
                    out0 = 1
                u = s.sum(1)
                fstock -= u
                if d % 7 == 4:
                    c += WAGES
            fcash += int((u * np.array(PRICE)).sum()) - c
            low |= fcash < v
            units.append(u.tolist())
            rev.append(int((u * np.array(PRICE)).sum()))
            cost.append(int(c))
        futures.append({"units": [[units[j][i] for j in range(7)] for i in range(P)], "revenue": rev[:7],
                        "cost": cost[:7]})
        outs.append(out0)
        below.append(int(low))
    truths = {"q_r": {"units": [[int(v_) for v_ in row] for row in twin[1:]], "lost": None},
              "q_c": futures, "q_l": [int(v_) for v_ in loss[:, D - 7:].sum(1)], "q_s": outs, "q_m": below}
    return case, truths, record
