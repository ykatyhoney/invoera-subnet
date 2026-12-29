"""invoera.arch.features: the rows every architecture reads, the history series, and the request's bytes."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_world as bw  # noqa: E402

from invoera import scores  # noqa: E402
from invoera.answers import AnswerBindingError, answer_bytes, parse_answer_file  # noqa: E402
from invoera.arch import features as F  # noqa: E402
from invoera.baselines.daily import Daily  # noqa: E402
from invoera.schema import load_case, others  # noqa: E402
from invoera.scorecheck import panel_answer, panel_seed  # noqa: E402

PINNED = "d676b1ebb7ee4ab158478486406682d41406879b5b69d72a82cb6bf2ebe794f6"
TOY = Path(__file__).resolve().parents[1] / "invoera" / "schema" / "toy_case_1.json"


def panel_of(record):
    seed = panel_seed(record)
    return {m: parse_answer_file(answer_bytes(panel_answer(m, record, seed)), record) for m in F.PANEL_MEMBERS}


@pytest.fixture(scope="module")
def cases():
    recs = [load_case(TOY)] + [bw.make(s)[2] for s in (1, 2)]
    return [(r, panel_of(r)) for r in recs]


def test_heads_are_the_designs():
    assert F.HEADS == (("event", 43, 1), ("cont", 28, 1), ("rm_units", 31, 1), ("rm_lost", 30, 5), ("loss", 33, 5))
    assert F.reply_length({"event": 2, "cont": 3, "rm_units": 0, "rm_lost": 1, "loss": 4}) == (2 + 3 + 5 + 20) * 8


def test_one_row_per_question_a_head_answers(cases):
    for record, panel in cases:
        rows = F.rows_for(record, panel)
        want = {h: [] for h in F.HEAD_NAMES}
        P = len(record.products)
        for q in record.queries:
            sc, qid = q["scenario"], q["id"]
            if sc == "event":
                want["event"].append(qid)
            elif sc == "continue":
                want["cont"] += [(qid, j) for j in range(P)]
            elif sc == "state_loss":
                want["loss"] += [(qid, j) for j in range(P)]
            elif sc == "remove":
                want["rm_units"] += [(qid, j) for j in range(P - 1)]
                if record.has_baskets:
                    want["rm_lost"].append(qid)
        for h in F.HEAD_NAMES:
            assert [c for _, c in rows[h]] == want[h]
            assert all(len(f) == F.FEATURES[h] for f, _ in rows[h])
    assert any(r.has_baskets for r, _ in cases) and any(not r.has_baskets for r, _ in cases)


def test_panel_columns_are_the_bar_members_answers(cases):
    for record, panel in cases:
        rows = F.rows_for(record, panel)
        seed = panel_seed(record)
        raw = {m: {a["id"]: a for a in panel_answer(m, record, seed)["answers"]} for m in F.PANEL_MEMBERS}
        qs = {q["id"]: q for q in record.queries}
        for f, qid in rows["event"]:
            q = qs[qid]
            assert f[:5] == [float(q["event"] == "stockout"), q["k"], raw["T4-sim"][qid]["prob"],
                             raw["T4-clim"][qid]["prob"], scores.r0_event(record, q)]
            assert (f[13:30] == [F.NA] * 17) == (q["event"] != "stockout")
            assert (f[30:] == [F.NA] * 13) == (q["event"] != "cash_below")
        for f, (qid, j) in rows["cont"]:
            units = np.asarray(raw["T3-stock"][qid]["units"], dtype=float)
            assert f[0] == units[:, j, :].mean() and f[1] == qs[qid]["h"]
        for f, (qid, j) in rows["loss"]:
            col = np.asarray(raw["T4-sim"][qid]["loss"], dtype=float)[:, j]
            assert f[:3] == [col.mean(), np.percentile(col, 10), np.percentile(col, 90)]
            assert f[-1] == len(record.counts.get(record.products[j], []))
        for f, (qid, j) in rows["rm_units"]:
            q = qs[qid]
            x = others(record, q["p"])[j]
            fact = sum(record.units(x, q["d"], hh) for hh in q["hours"])
            share = np.asarray(raw["T2-share"][qid]["units"], dtype=float).mean(0)[j].sum()
            assert f[2] == fact and abs(f[1] - (share - fact)) < 1e-9


def test_common_and_product_columns(cases):
    record, panel = cases[1]
    rows = F.rows_for(record, panel)
    v = F.View(record)
    com = v.common()
    assert com[:3] == [record.days, float(record.days <= 13), len(record.products)]
    for f, (qid, j) in rows["cont"]:
        assert f[3:11] == com and f[11:] == v.product(record.products[j])


def test_requests_are_deterministic_and_decode_to_the_rows(cases):
    for record, panel in cases:
        for with_series in (False, True):
            a = F.request(record, panel, with_series=with_series)
            b = F.request(record, panel_of(record), with_series=with_series)
            assert a.data == b.data
            heads, s, index = F.decode_request(a.data)
            rows = F.rows_for(record, panel)
            for h in F.HEAD_NAMES:
                assert heads[h].shape == (len(rows[h]), F.FEATURES[h]) == (a.rows[h], F.FEATURES[h])
                assert heads[h].tobytes() == np.array([f for f, _ in rows[h]], "<f8").reshape(-1, F.FEATURES[h]).tobytes()
                assert not heads[h].flags.writeable
                assert a.contexts[h] == tuple(c for _, c in rows[h])
            if with_series:
                assert a.products == len(record.products) and s.tobytes() == F.series(record).tobytes()
                for h in F.HEAD_NAMES:
                    assert index[h].tobytes() == F.product_index(record, h, a.contexts[h]).tobytes()
                    assert not index[h].flags.writeable
            else:
                assert a.products == 0 and s is None and index is None


def test_the_toy_request_is_pinned():
    """A change to any feature changes this hash: a new hash is a new feature set, and so a new architecture version."""
    record = load_case(TOY)
    r = F.request(record, panel_of(record), with_series=True)
    assert dict(r.rows) == {"event": 2, "cont": 2, "rm_units": 1, "rm_lost": 1, "loss": 2}
    assert hashlib.sha256(r.data).hexdigest() == PINNED


def test_series(cases):
    for record, _ in cases:
        s = F.series(record)
        D, P = record.days, len(record.products)
        assert s.shape == (P, F.SERIES_DAYS, F.SERIES_CHANNELS) and s.dtype == np.float32
        k0 = F.SERIES_DAYS - D
        assert (s[:, :k0] == 0).all() and (s[:, k0:, 8] == 1).all()
        dl = Daily(record)
        assert (s[:, k0:, 0] == dl.units.astype(np.float32)).all()
        assert (s[:, k0:, 1] == dl.is_open.astype(np.float32)[None, :]).all()
        assert (s[:, k0:, 3] == dl.purchase_q.astype(np.float32)).all()
        if "delivery" not in record.recorded:
            assert (s[:, k0:, 5] == -1).all()
        if "avail" not in record.recorded:
            assert (s[:, k0:, 6] == -1).all()
        for i, p in enumerate(record.products):
            counted = {slot // 24 for slot, _ in record.counts.get(p, [])}
            assert all((s[i, k0 + d, 4] >= 0) == (d in counted) for d in range(D))


def test_a_missing_or_void_panel_answer_is_our_fault(cases):
    record, panel = cases[0]
    for m in F.PANEL_MEMBERS:
        short = {k: v for k, v in panel.items() if k != m}
        with pytest.raises(F.FeatureError, match="missing"):
            F.rows_for(record, short)
        void = dict(panel, **{m: parse_answer_file(b"not an answer", record)})
        with pytest.raises(F.FeatureError, match="void"):
            F.rows_for(record, void)
    seed = panel_seed(record)
    ans = panel_answer("T4-sim", record, seed)
    ev = next(q["id"] for q in record.queries if q["scenario"] == "event")
    ans["answers"] = [a for a in ans["answers"] if a["id"] != ev]
    with pytest.raises(F.FeatureError, match="no answer"):
        F.rows_for(record, dict(panel, **{"T4-sim": parse_answer_file(answer_bytes(ans), record)}))


def test_the_panel_is_read_only_through_the_one_reader(cases):
    record, panel = cases[0]
    seed = panel_seed(record)
    with pytest.raises(TypeError):
        F.rows_for(record, dict(panel, **{"T4-sim": panel_answer("T4-sim", record, seed)}))
    other, other_panel = cases[1]
    with pytest.raises(AnswerBindingError):
        F.rows_for(record, other_panel)


@pytest.mark.parametrize("mutate", ["magic", "short", "long", "rows", "products"])
def test_decode_refuses_what_is_not_a_request(cases, mutate):
    record, panel = cases[0]
    data = bytearray(F.request(record, panel, with_series=True).data)
    if mutate == "magic":
        data[0] ^= 1
    elif mutate == "short":
        data = data[:-1]
    elif mutate == "long":
        data += b"\0"
    elif mutate == "rows":
        data[8:12] = (10 ** 6).to_bytes(4, "little")
    else:
        data[28:32] = (10 ** 6).to_bytes(4, "little")
    with pytest.raises(ValueError):
        F.decode_request(bytes(data))
    with pytest.raises(ValueError):
        F.decode_request(b"")


def test_series_channels_follow_what_is_recorded(cases):
    import dataclasses
    for record, _ in cases:
        k0 = F.SERIES_DAYS - record.days
        s = F.series(record)
        for i, p in enumerate(record.products):
            now = record.price_at(p, 24 * record.days)
            for d in range(record.days):
                last = 24 * d + 23
                want = record.price_at(p, last) / now if now else 0.0
                assert s[i, k0 + d, 2] == np.float32(want)
                if "delivery" in record.recorded:
                    assert s[i, k0 + d, 5] == sum(q for slot, q in record.deliveries.get(p, []) if slot // 24 == d)
                if "avail" in record.recorded:
                    assert s[i, k0 + d, 6] == float(record.on_sale(p, last))
        bare = dataclasses.replace(record, recorded=record.recorded - {"delivery", "avail"})
        b = F.series(bare)
        assert (b[:, k0:, 5] == -1).all() and (b[:, k0:, 6] == -1).all()
        p0 = record.products[0]
        unpriced = dataclasses.replace(record, prices={**record.prices, p0: []},
                                       plan_prices={**record.plan_prices, p0: []})
        assert (F.series(unpriced)[0, k0:, 2] == 0).all()
    assert any("delivery" in r.recorded for r, _ in cases) and any("avail" in r.recorded for r, _ in cases)


def test_a_feature_that_is_not_finite_is_our_fault(cases, monkeypatch):
    record, panel = cases[0]
    real = F.View.common
    monkeypatch.setattr(F.View, "common", lambda self: [float("nan")] + real(self)[1:])
    with pytest.raises(F.FeatureError, match="not finite"):
        F.request(record, panel, with_series=False)


def test_decode_bounds(cases):
    record, panel = cases[1]
    data = F.request(record, panel, with_series=True).data
    heads, s, index = F.decode_request(data, max_rows=6, max_products=6)
    with pytest.raises(ValueError):
        F.decode_request(data, max_rows=5)
    with pytest.raises(ValueError):
        F.decode_request(data, max_products=5)


# where each head's row holds View.product of its product
PRODUCT_COLUMNS = {"event": 13, "cont": 11, "rm_units": 14, "rm_lost": 13, "loss": 15}


def test_each_row_names_the_product_its_features_are_about(cases):
    kinds = set()
    for record, panel in cases:
        v = F.View(record)
        qs = {q["id"]: q for q in record.queries}
        rows = F.rows_for(record, panel)
        for h in F.HEAD_NAMES:
            ctx = [c for _, c in rows[h]]
            idx = F.product_index(record, h, ctx)
            assert idx.dtype == np.dtype("<i4") and len(idx) == len(ctx)
            for (f, c), i in zip(rows[h], idx):
                q = qs[c if h in ("event", "rm_lost") else c[0]]
                if h == "event" and q["event"] != "stockout":
                    assert i == -1
                    assert f[13:30] == [F.NA] * 17
                    kinds.add("cash")
                    continue
                want = {"event": lambda: q["p"], "rm_lost": lambda: q["p"],
                        "rm_units": lambda: others(record, q["p"])[c[1]],
                        "cont": lambda: record.products[c[1]], "loss": lambda: record.products[c[1]]}[h]()
                assert record.products[i] == want
                at = PRODUCT_COLUMNS[h]
                assert f[at:at + 17] == v.product(want)
                kinds.add("stockout" if h == "event" else h)
    assert kinds == {"stockout", "cash", "cont", "rm_units", "rm_lost", "loss"}


@pytest.mark.parametrize("bad", [-2, "P"])
def test_decode_refuses_a_product_index_outside_the_products(cases, bad):
    record, panel = cases[1]
    r = F.request(record, panel, with_series=True)
    data = bytearray(r.data)
    v = r.products if bad == "P" else bad
    data[-4:] = int(v).to_bytes(4, "little", signed=True)
    with pytest.raises(ValueError, match="product index"):
        F.decode_request(bytes(data))
    data[-4:] = (r.products - 1).to_bytes(4, "little", signed=True)
    assert F.decode_request(bytes(data))[2]["loss"][-1] == r.products - 1
    data[-4:] = (-1).to_bytes(4, "little", signed=True)
    assert F.decode_request(bytes(data))[2]["loss"][-1] == -1


def test_a_series_value_that_is_not_finite_as_float32_is_our_fault(cases, monkeypatch):
    record, panel = cases[0]
    real = F.series

    def big(rec):
        s = real(rec).astype(np.float64)
        s[0, -1, 7] = 1e39                 # finite in float64, inf after the cast
        return s
    monkeypatch.setattr(F, "series", big)
    with pytest.raises(F.FeatureError, match="series"):
        F.request(record, panel, with_series=True)
    F.request(record, panel, with_series=False)


def _edited_toy():
    """The toy case with, for p_3a9f: a second count on day 4 (t 110, 7 units), a price of 360 at day 4's last hour
    (t 119, back to 350 at t 120), a second delivery on day 5 (t 130, 5 units), and a planned price of 400 at the
    first hour after the history (day 14 opens at hour 0)."""
    import json
    from invoera.schema import check_case
    c = json.loads(TOY.read_text())
    ev = c["events"]

    def put(events, e):
        at = max(j for j, x in enumerate(events) if x.get("t", x.get("d", 0) * 24) <= e["t"]) + 1
        events.insert(at, e)
    for e in ({"k": "count", "t": 110, "p": "p_3a9f", "q": 7}, {"k": "price", "t": 119, "p": "p_3a9f", "v": 360},
              {"k": "price", "t": 120, "p": "p_3a9f", "v": 350}, {"k": "delivery", "t": 130, "p": "p_3a9f", "q": 5}):
        put(ev, e)
    c["plan"]["events"][0] = {"k": "open", "d": 14, "from": 0, "to": 14}
    put(c["plan"]["events"], {"k": "price", "t": 336, "p": "p_3a9f", "v": 400})
    return c, check_case(c)


def test_the_series_values_by_hand():
    """Each channel against values read off the case by hand (D = 14, so day d is row 168 + d): units, open, the
    price at the day's last hour over the price at slot 24 D (the plan's 400), purchases, the day's last count (-1
    for none), the day's deliveries summed, on sale, and the mask."""
    _, r = _edited_toy()
    s = F.series(r)
    i = r.products.index("p_3a9f")
    want = {0: [9, 1, 350 / 400, 20, 20, 20, 1], 1: [9, 1, 350 / 400, 0, 11, 0, 1], 3: [0, 0, 350 / 400, 0, -1, 0, 1],
            4: [0, 1, 360 / 400, 0, 7, 0, 1], 5: [9, 1, 350 / 400, 18, 18, 23, 1], 7: [0, 1, 320 / 400, 0, 0, 0, 1]}
    for d, row in want.items():
        assert s[i, 168 + d, [0, 1, 2, 3, 4, 5, 6, 8]].tolist() == np.array(row + [1], dtype=np.float32).tolist(), d
    assert (s[:, :168] == 0).all()


def test_the_expense_channel_of_a_shop_with_no_sales_divides_by_one():
    import dataclasses
    toy = load_case(TOY)
    r = dataclasses.replace(toy, sales={p: {} for p in toy.products})
    s = F.series(r)
    assert s[0, 168, 7] == 50000.0                 # day 0's expense, over a mean daily revenue floored at 1


def test_the_window_keeps_the_last_182_days():
    import dataclasses
    r = dataclasses.replace(load_case(TOY), days=190)
    s = F.series(r)
    assert (s[:, :, 8] == 1).all()                  # days 8 to 189 fill all 182 rows


def test_decode_takes_bytes_only(cases):
    record, panel = cases[0]
    data = F.request(record, panel, with_series=True).data
    for other in (bytearray(data), memoryview(data)):
        with pytest.raises(ValueError):
            F.decode_request(other)
