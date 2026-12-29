"""A case's record as arrays, and what it says about stockouts.

Shop(record) indexes a checked cwm-events/0 record (invoera.schema.Record) by product, day and
hour. A day's stock state of a product is read from the record where the record allows it:
  - with `count`: the stock at the opening less the day's sales; nothing left means it ran out,
    in the hour of its last sale (or before the opening, if it opened with none);
  - with `avail` only: a change to 0 during the day, or 0 at the opening;
  - otherwise unknown (-1).
In cwm-events/1 counts can be wrong and are not taken every day, so `avail` is read first, and a count
is used only when one is taken at that day's opening.
The stockout hour, `cut`, is the last hour with a sale, or the opening hour without one.
"""
from __future__ import annotations

import numpy as np

from invoera.schema import Record

OUT, IN_STOCK, UNKNOWN = 1, 0, -1


class Shop:
    def __init__(self, record: Record):
        case = record.case
        self.record = record
        self.products = [x["p"] for x in case["products"]]
        self.index = {p: i for i, p in enumerate(self.products)}
        P, D = len(self.products), record.days
        self.P, self.D = P, D
        self.recorded = set(case["recorded"])
        self.lo = np.zeros(D, dtype=int)
        self.hi = np.zeros(D, dtype=int)
        for d, (a, b) in record.open.items():
            self.lo[d], self.hi[d] = a, b
        self.is_open = np.zeros((D, 24), dtype=bool)
        for d in range(D):
            self.is_open[d, self.lo[d]:self.hi[d]] = True
        self.weekday = np.array([(case["calendar"]["weekday0"] + d) % 7 for d in range(D)])
        self.sales = np.zeros((P, D, 24))
        for p, slots in record.sales.items():
            for t, q in slots.items():
                self.sales[self.index[p], t // 24, t % 24] += q
        self.count = np.full((P, D), -1)
        avail0 = np.full((P, D), -1)
        v1 = case.get("format") == "cwm-events/1"
        for e in case["events"]:
            k = e.get("k")
            if k == "count" and (not v1 or e["t"] % 24 == self.lo[e["t"] // 24]):
                self.count[self.index[e["p"]], e["t"] // 24] = e["q"]
            elif k == "avail" and e["v"] == 0:
                i, d = self.index[e["p"]], e["t"] // 24
                if avail0[i, d] < 0:
                    avail0[i, d] = e["t"] % 24
        sold = self.sales > 0
        hours = np.arange(24)
        self.last_sale = np.where(sold.any(axis=2), np.where(sold, hours, -1).max(axis=2), -1)
        self.cut = np.where(self.last_sale >= 0, self.last_sale, self.lo[None, :])
        self.state = np.full((P, D), UNKNOWN)
        for d in range(D):
            if not self.hi[d]:
                continue
            if v1 and "avail" in self.recorded:            # /1 counts can be wrong and sparse: avail first
                self.state[:, d] = np.where(avail0[:, d] >= 0, OUT, IN_STOCK)
            elif "count" in self.recorded:
                left = self.count[:, d] - self.sales[:, d].sum(axis=1)
                state = np.where(left <= 0, OUT, IN_STOCK)
                self.state[:, d] = np.where(self.count[:, d] >= 0, state, UNKNOWN) if v1 else state
            elif "avail" in self.recorded:
                self.state[:, d] = np.where(avail0[:, d] >= 0, OUT, IN_STOCK)

    def open_days(self):
        return [d for d in range(self.D) if self.hi[d]]

    def tail(self, i: int, d: int) -> list[int]:
        """The hours after the stockout hour, to the close (the hours a stockout leaves empty)."""
        start = self.cut[i, d] + (1 if self.last_sale[i, d] >= 0 else 0)
        return list(range(start, self.hi[d]))

    def exposure(self, out_share: np.ndarray | None = None) -> np.ndarray:
        """Weight in [0, 1] of each product-day-hour as an uncensored observation of demand: 1 in
        open hours, 0 from the stockout hour on when the product ran out, and 1 - out_share there
        when the record cannot tell (out_share: the chance it ran out, per product-day)."""
        w = np.broadcast_to(self.is_open, (self.P, self.D, 24)).astype(float).copy()
        hours = np.arange(24)
        after = hours[None, None, :] >= self.cut[:, :, None]
        share = np.where(self.state == OUT, 1.0, 0.0)
        if out_share is not None:
            share = np.where(self.state == UNKNOWN, out_share, share)
        w[after] *= (1.0 - np.broadcast_to(share[:, :, None], w.shape))[after]
        return w
