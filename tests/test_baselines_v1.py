"""The T2 to T4 baselines: every entry answers every query of a cwm-events/1 case, and on a small
simulated shop each beats R0 where its method has something to find."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import baseline_world as bw
from invoera import schema, scores
from invoera.baselines import entries, t2, t3, t4
from invoera.baselines.daily import Daily
from invoera.baselines.shop import UNKNOWN, Shop
from invoera.answers import entries_for, parse_answer_file
from invoera.schema import check_case, load_case
from parsed_answer import parsed

TOY1 = Path(schema.__file__).with_name("toy_case_1.json")


def _has_lightgbm():
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def _entries():
    return [pytest.param(n, marks=pytest.mark.skipif(not _has_lightgbm(), reason="T3-gbt needs LightGBM"))
            if n in entries.NEEDS_LIGHTGBM else n for n in entries.ENTRIES]


# The defaults are tuned on simulated shops whose stock runs out and whose substitutes are weak; the toy
# shop takes product 0 off sale at random and has one strong substitute, so these tests set the priors
# for it: what they check is that each method finds what the toy plants.
TOY_CHOICE = {"alpha": 0.4, "slab_p": 0.25, "slab_mean": 0.4, "model_error": 0.15, "multi_loss": 0.3}
TOY_SHARE = {"alpha": 0.4, "multi_loss": 0.3}
TOY_EVENT = {"pool_weight": 4.0, "base_rate": {}}


@pytest.fixture(scope="module")
def worlds():
    return [bw.make(s) for s in (1, 2, 3)]


def _skills(name, worlds, settings=None):
    acc = {}
    for _, truths, record in worlds:
        for x in scores.score_parts(record, parsed(entries.answer(name, record, 0, settings), record), truths):
            m, r = acc.get((scores.TRACK[x.scenario], x.part, x.qid), (0.0, 0.0))
            acc[scores.TRACK[x.scenario], x.part, x.qid] = (m + x.model, r + x.reference)
    return {k: 1 - m / r for k, (m, r) in acc.items()}


@pytest.mark.parametrize("name", _entries())
def test_every_entry_answers_every_query_of_the_toy(name):
    record = load_case(TOY1)
    ans = entries.answer(name, record, seed=3)
    given = entries_for(parsed(ans, record), record)
    assert set(given) == {q["id"] for q in record.queries}
    assert all(v is not None for v in given.values())
    assert ans == entries.answer(name, record, seed=3)


def test_entries_cover_every_scenario():
    for name in entries.ENTRIES:
        methods = {**entries.DEFAULT, **entries.ENTRIES[name]}
        assert set(methods) == set(schema.SCENARIOS_1)


def test_t2_choice_finds_the_substitute_and_beats_r0_and_the_share_model(worlds):
    case, truths, record = worlds[0]
    dl = Daily(record)
    model = t2.Remove(dl, "choice", TOY_CHOICE)
    div = model.diversion(0, record.queries[0]["d"])
    assert int(np.argmax(div)) == 1 and 0.35 < div[1] < 0.85 and div[1] > 1.5 * div[2:].max()
    choice = _skills("T2-choice", worlds, {"choice": TOY_CHOICE})
    share = _skills("T2-share", worlds, {"share": TOY_SHARE})
    assert choice["T2", "units", "q_r"] > 0.3
    assert choice["T2", "units", "q_r"] > share["T2", "units", "q_r"] + 0.2


def test_t3_ets_and_cost_beat_r0(worlds):
    s = _skills("T3-ets", worlds)
    assert s["T3", "units", "q_c"] > 0 and s["T3", "cost", "q_c"] > 0.1


def test_t3_cost_keeps_the_planned_expenses():
    case, truths, record = bw.make(4)
    dl = Daily(record)
    cost = t3.Cost(dl)
    cost.has_purchases, cost.unscheduled = False, []
    out = cost.draw(np.zeros((dl.P, 7)), np.random.default_rng(0))
    assert out.tolist() == dl.planned_expense[:7].tolist() and out.sum() > 0


@pytest.mark.skipif(not _has_lightgbm(), reason="T3-gbt needs LightGBM")
def test_t3_quantile_model_is_ordered_and_linked(worlds):
    _, _, record = worlds[0]
    model = t3.fit("gbt", Daily(record))
    q = model.quantiles(7)
    assert (np.diff(q, axis=2) >= 0).all() and 0 <= model.link <= 0.9


def test_t3_snaive_mean_is_each_products_same_weekday_mean(worlds):
    for _, _, record in worlds:
        dl = Daily(record)
        model = t3.fit("snaive", dl)
        on, weeks = model.level.on, t3.SETTINGS["snaive"]["weeks"]
        for h in schema.HORIZONS:
            direct = np.array([[t3._same_weekday_mean(dl, on, i, dl.future_weekday[j], dl.D, weeks) for j in range(h)]
                               for i in range(dl.P)])
            got = model.mean(h)
            assert got.dtype == direct.dtype and got.shape == direct.shape and got.tobytes() == direct.tobytes()
            assert model.mean(h).tobytes() == got.tobytes()


def test_t3_snaive_mean_refuses_a_horizon_beyond_the_plan(worlds):
    _, _, record = worlds[0]
    model = t3.fit("snaive", Daily(record))
    assert model.mean(schema.PLAN_DAYS).shape == (len(record.products), schema.PLAN_DAYS)
    for h in (0, -1, schema.PLAN_DAYS + 1, 60):
        with pytest.raises(ValueError, match="h must be 1 to 28"):
            model.mean(h)


@pytest.mark.skipif(not _has_lightgbm(), reason="T3-gbt needs LightGBM")
def test_t3_quantile_trees_are_single_threaded_and_deterministic(worlds):
    _, _, record = worlds[0]
    a, b = t3.fit("gbt", Daily(record)), t3.fit("gbt", Daily(record))
    params = a.models[0].get_params()
    assert (params["n_jobs"], params["deterministic"], params["force_row_wise"]) == (1, True, True)
    assert a.quantiles(28).tobytes() == b.quantiles(28).tobytes()


def test_t4_loss_shrinkage_beats_the_book_arithmetic(worlds):
    s = _skills("T4-clim", worlds)
    assert s["T4", "loss", "q_l"] > 0.3


def test_t4_loss_ignores_a_pack_entered_twice():
    _, truths, record = bw.make(1)
    model = t4.Loss(Daily(record))
    mean, _ = model.moments(record.days - 7)
    book = scores.r0_state_loss(record, bw.IDS[3], record.days - 7)[1]
    assert abs(mean[3] - truths["q_l"][3]) < abs(book - truths["q_l"][3])


def test_t4_sim_beats_r0_on_cash_and_clim_on_stockout(worlds):
    sim, clim = _skills("T4-sim", worlds), _skills("T4-clim", worlds, {"event": TOY_EVENT})
    assert sim["T4", "brier", "q_m"] > 0.3 and sim["T4", "log", "q_m"] > 0.3
    assert clim["T4", "brier", "q_s"] > -0.05


def test_event_climatology_without_a_window_uses_the_daily_rate():
    case = json.loads(TOY1.read_text())
    record = check_case(case)
    ev = t4.Event(Daily(record), "clim")
    q = {"event": "stockout", "p": record.products[0], "k": 28}
    assert 0 < ev.clim(q) < 1


def test_sparse_counts_leave_the_stock_state_unknown():
    case, _, record = bw.make(1)
    shop = Shop(record)
    d = 50                                               # no count at day 50's opening
    assert shop.state[2, d] in (0, 1) and Shop(_without_avail(case)).state[2, d] == UNKNOWN


def _without_avail(case):
    case = json.loads(json.dumps(case))
    case["recorded"] = [k for k in case["recorded"] if k != "avail"]
    case["events"] = [e for e in case["events"] if e["k"] != "avail"]
    case["queries"] = [q for q in case["queries"] if q["scenario"] in ("continue", "state_loss")]
    return check_case(case)


def test_the_command_runs_an_entry(tmp_path):
    from invoera.baselines.__main__ import main
    out = tmp_path / "answer.json"
    assert main(["T4-clim", str(TOY1), str(out)]) == 0
    record = load_case(TOY1)
    got = parse_answer_file(out.read_bytes(), record)
    assert got.void is None and all(v is not None for v in entries_for(got, record).values())


def test_stock_simulation_finds_the_restock_level_and_cycle(worlds):
    _, _, record = worlds[0]
    entry = entries.Entry("T4-sim", record, 0)
    ev = t4.Event(entry.daily, "sim", None, entry._demand())
    for i in range(1, bw.P):
        level, now, _ = ev._stock(i)
        assert abs(level - bw.LEVEL) <= 0.1 * bw.LEVEL and 0 <= now <= level
        assert ev.demand.cost.cycle[i] == 3
    q = {"event": "stockout", "p": record.products[1], "k": 7}
    assert 0 < ev.stockout_sim(q, np.random.default_rng(0)) < 1


def test_a_weekday_the_record_never_saw_open_gets_an_average_profile(worlds):
    """A short record (a new shop) may miss an open weekday: its profile is the average, not the
    raw default, which would read as a fraction of a unit against the others' mean units."""
    from invoera.baselines.daily import DayLevel
    _, _, record = worlds[0]
    dl = Daily(record)
    unseen = dl.weekday == 2
    dl.is_open = dl.is_open & ~unseen
    dl.open_days = [d for d in dl.open_days if not unseen[d]]
    level = DayLevel(dl)
    assert np.all(np.abs(level.profile[:, 2] - 1.0) < 0.35)


def test_t4_purchase_identity_reads_the_steady_loss():
    """The toy restocks to a level every 3 open days, so each purchase less the units sold since the
    last one is the cycle's loss: product 2 loses 1.5 units a night, the others 0.1; product 3's
    note with a pack too many is one cycle out of many."""
    _, truths, record = bw.make(1)
    model = t4.Loss(Daily(record))
    window = [d for d in sorted(record.open) if d >= record.days - 7][:-1]
    mean, var = model.identity(2, window)
    assert abs(model._id_rate[2] - 1.5) < 0.35 and model._id_rate[3] < 0.5
    assert abs(mean - truths["q_l"][2]) < 3 * math.sqrt(var)


def test_t4_identity_needs_purchase_cycles():
    _, _, record = bw.make(1)
    model = t4.Loss(Daily(record), {"identity_min_cycles": 10 ** 6})
    assert model.identity(2, [record.days - 2]) is None


@pytest.mark.parametrize("terms", [0, 7])
def test_t4_books_find_the_payment_terms(terms):
    _, _, record = bw.make(1, terms=terms)
    entry = entries.Entry("T4-sim", record, 0)
    books = t4.Event(entry.daily, "sim", None, entry._demand()).books()
    assert books["terms"][int(np.argmax(books["weight"]))] == terms


def _till_errors(case, seed=7, outage=None, batch=0.0):
    """The toy case as a till with errors would log it: an outage (day, from, to) rings nothing, and a share
    `batch` of the sales is keyed at the last open hour (the avail log dropped, as batching needs)."""
    rng = np.random.default_rng(seed)
    case = json.loads(json.dumps(case))
    events = []
    for e in case["events"]:
        if batch and e["k"] == "avail":
            continue
        if e["k"] == "sale":
            d, h = divmod(e["t"], 24)
            if outage and d == outage[0] and outage[1] <= h < outage[2]:
                continue
            if batch:
                late = int(rng.binomial(e["q"], batch))
                if late:
                    events.append(dict(e, t=24 * d + bw.CLOSE - 1, q=late))
                if e["q"] - late:
                    events.append(dict(e, q=e["q"] - late))
                continue
        events.append(e)
    if batch:
        case["recorded"] = [k for k in case["recorded"] if k != "avail"]
    merged, rest = {}, []
    for e in events:
        if e["k"] == "sale":
            key = (e["t"], e["p"])
            merged[key] = dict(e, q=merged[key]["q"] + e["q"]) if key in merged else e
        else:
            rest.append(e)
    case["events"] = sorted(rest + list(merged.values()), key=lambda e: (24 * e["d"], 0, "") if e["k"] == "open"
                            else (e["t"], bw.ORDER[e["k"]], e.get("p", "")))
    return case


def test_till_finds_an_outage_and_the_batched_share():
    from invoera.baselines.till import Till

    case, _, _ = bw.make(1)
    till = Till(Daily(check_case(_till_errors(case, outage=(22, 9, 13)))))
    runs = {d: till.outages(d) for d in till.dl.open_days}
    assert any(r == [9, 10, 11, 12] and post > 0.8 for r, post in runs[22])
    assert not any(post > 0.5 for d, rs in runs.items() if d != 22 for _, post in rs)
    assert till.pi == 0.0                                # avail recorded: nothing is batched
    till = Till(Daily(check_case(_till_errors(case, batch=0.3))))
    assert 0.25 < till.r < 0.65                          # r = b / (1 - b) = 0.43


def test_t2_repairs_the_batched_last_hour():
    acc = {}
    for seed in (1, 2, 3):
        case, truths, _ = bw.make(seed)
        record = check_case(_till_errors(case, batch=0.3))
        for till in (True, False):
            ans = entries.answer("T2-share", record, 0, {"share": {**TOY_SHARE, "till": till}})
            for x in scores.score_parts(record, parsed(ans, record), truths):
                if x.part == "units":
                    m, r = acc.get(till, (0.0, 0.0))
                    acc[till] = (m + x.model, r + x.reference)
    skill = {k: 1 - m / r for k, (m, r) in acc.items()}
    assert skill[True] > skill[False] + 0.05


def test_t3_stock_orders_up_to_the_level_and_caps_sales(worlds):
    _, _, record = worlds[0]
    dl = Daily(record)
    sim = t3.fit("stock", dl)
    level, now, _ = sim.stock[0]
    assert abs(level - bw.LEVEL) <= 0.15 * bw.LEVEL     # the toy orders up to LEVEL every 3 open days
    assert sim.cost.cycle[0] == 3
    units, cost = sim.draw(14, np.random.default_rng(0))
    assert units.shape == (dl.P, 14) and (units >= 0).all()
    assert (units[:, ~dl.future_open[:14]] == 0).all()
    assert (cost >= dl.planned_expense[:14] - 1e-9).all()
    assert _skills("T3-stock", worlds)[("T3", "cost", "q_c")] > 0.0


def test_t2_choice_reads_the_kind_from_purchase_days_and_price():
    _, _, record = bw.make(1)
    model = t2.Remove(Daily(record), "choice")
    kin = model._kin(0, record.days - 3)
    assert kin[0] == 0.0 and kin.argmax() == 4           # every toy product shares the supplier; 4 is nearest in price
    record = check_case({**record.case, "recorded": [k for k in record.case["recorded"] if k != "purchase"],
                         "events": [e for e in record.case["events"] if e["k"] != "purchase"],
                         "queries": [x for x in record.case["queries"] if x.get("event") != "cash_below"]})
    assert t2.Remove(Daily(record), "choice")._kin(0, record.days - 3).argmax() == 4


class _Demand:
    """A fixed demand path for the stockout simulation: product 0 sells `units` a day; deliveries every 2 days."""

    def __init__(self, dl, units, cycle=2, last=None):
        self.units = units
        self.cost = type("C", (), {})()
        self.cost.cycle = [cycle] * dl.P
        self.cost.last_idx = [last if last is not None else len(dl.open_days) - 1] * dl.P
        self.cost.future_idx = {}
        k = len(dl.open_days)
        for j in range(28):
            if dl.future_open[j]:
                self.cost.future_idx[j] = k
                k += 1

    def draw(self, k, rng):
        u = np.zeros((len(self.units), k))
        u[:, :] = np.asarray(self.units)[:, None]
        return u, np.zeros(k)


def test_stockout_sim_counts_stock_zero_at_an_open_hour():
    _, _, record = bw.make(1)
    dl = Daily(record)
    q = {"event": "stockout", "p": dl.products[0], "k": 7}
    settings = {**TOY_EVENT, "sim_paths": 20, "stock_blend": 1.0, "level_scale": 1.0, "last_share_scale": 1.0}

    def prob(units, now, level, cycle=2, last=None, delist=2.0):
        ev = t4.Event(dl, "sim", {**settings, "delist_cycles": delist},
                      _Demand(dl, [units] + [0] * (dl.P - 1), cycle, last))
        ev._stocks = {0: (level, now, 0.0)}
        ev._last_share = lambda i: 0.1
        return ev.stockout_sim(q, np.random.default_rng(0))

    assert prob(units=10, now=10, level=10, cycle=1) < 0.05   # sells out in the last hour, refilled next opening
    assert prob(units=10, now=10, level=10, cycle=50) > 0.95   # not refilled: out at the next opening
    assert prob(units=12, now=10, level=10) > 0.95        # out before the last hour
    assert prob(units=8, now=40, level=40) < 0.05         # restocked every 2 days, never out
    # the toy's last purchase is 2 open days back: more than 0.5 cycles, so delisted, not restocked, out
    assert prob(units=8, now=40, level=40, delist=0.5) > 0.95



def _hand_case(days, avail=True):
    """A small shop for the end state's golden values: 3 products, closed on days 6, 13, 18 and 19 (so the record
    ends on closed days); p_a001 sells 3 a day until day 14, is bought on days 0, 6 (closed) and 12, counted on days
    0 and 10 and marked unavailable on day 15; p_a002 sells 1 on even days and is never bought or counted; p_a003
    sells 2 on days 3 and 9 and is bought once, on day 4; p_a004 sells 1 on days 1 and 2 and is bought on day 1 and on
    day 19, after the last open day."""
    closed = {6, 13, 18, 19}
    a, b, c, e4 = "p_a001", "p_a002", "p_a003", "p_a004"
    ev = [{"k": "open", "d": d, "from": 8, "to": 14} for d in range(days) if d not in closed]
    ev += [{"k": "price", "t": 8, "p": x, "v": 100} for x in (a, b, c, e4)]
    ev += [{"k": "count", "t": 8, "p": a, "q": 20}, {"k": "count", "t": 24 * 10 + 8, "p": a, "q": 8}]
    ev += [{"k": "avail", "t": 8, "p": x, "v": 1} for x in (a, b, c, e4)]
    ev += [{"k": "avail", "t": 24 * 15 + 8, "p": a, "v": 0}]
    ev += [{"k": "purchase", "t": t, "p": x, "q": q, "c": 50}
           for t, x, q in ((8, a, 20), (24 * 6 + 10, a, 12), (24 * 12 + 8, a, 15), (24 * 4 + 8, c, 10),
                           (24 + 8, e4, 5), (24 * 19 + 10, e4, 5))]
    for d in range(days):
        if d in closed:
            continue
        ev += [{"k": "sale", "t": 24 * d + 9, "p": a, "q": 3, "v": 100}] if d < 15 else []
        ev += [{"k": "sale", "t": 24 * d + 10, "p": b, "q": 1, "v": 100}] if d % 2 == 0 else []
        ev += [{"k": "sale", "t": 24 * d + 11, "p": c, "q": 2, "v": 100}] if d in (3, 9) else []
        ev += [{"k": "sale", "t": 24 * d + 12, "p": e4, "q": 1, "v": 100}] if d in (1, 2) else []
    rank = {"open": 0, "price": 1, "count": 2, "avail": 3, "purchase": 4, "sale": 5}
    ev = sorted((e for e in ev if e.get("t", 24 * e.get("d", 0)) < 24 * days and (avail or e["k"] != "avail")),
                key=lambda e: (e.get("t", 24 * e.get("d", 0)), rank[e["k"]], e.get("p", "")))
    return check_case({"format": "cwm-events/1", "case": "c_00000000000000a1",
                       "calendar": {"days": days, "weekday0": 0},
                       "currency": {"code": "cur_u", "minor": 100},
                       "recorded": ["sale", "open", "price", "count", "purchase"] + (["avail"] if avail else []),
                       "products": [{"p": x, "unit": "each"} for x in (a, b, c, e4)], "events": ev, "queries": []})


# END_STATE order: last7, cycle, since_buy, sold_since, max_cycle, stock_est, avail_last, count_last, trail_zero, cold
END_STATE_GOLDEN = {
    (20, True): [[12 / 7, 6.0, 5.0, 6.0, 18.0, 8.0, 0.0, 8.0, 3.0, 0.0],      # bought on a closed day too
                 [4 / 7, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0],     # never bought, never counted
                 [0.0, -1.0, 13.0, 2.0, 0.0, -2.0, 1.0, -1.0, 7.0, 0.0],      # bought once, not counted
                 [0.0, 18.0, 0.0, 0.0, 2.0, 2.0, 1.0, -1.0, 13.0, 0.0]],      # bought after the last open day
    (10, True): [[3.0, 6.0, 3.0, 9.0, 18.0, 11.0, 1.0, 20.0, 0.0, 1.0],       # a cold start
                 [3 / 7, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0],
                 [4 / 7, -1.0, 5.0, 2.0, 0.0, -2.0, 1.0, -1.0, 0.0, 1.0],
                 [1 / 7, -1.0, 8.0, 2.0, 0.0, -2.0, 1.0, -1.0, 6.0, 1.0]],
    (20, False): [[12 / 7, 6.0, 5.0, 6.0, 18.0, 8.0, -1.0, 8.0, 3.0, 0.0],    # availability not recorded
                  [4 / 7, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 0.0],
                  [0.0, -1.0, 13.0, 2.0, 0.0, -2.0, -1.0, -1.0, 7.0, 0.0],
                  [0.0, 18.0, 0.0, 0.0, 2.0, 2.0, -1.0, -1.0, 13.0, 0.0]],
}


@pytest.mark.parametrize("days,avail", list(END_STATE_GOLDEN))
def test_end_state_golden_values(days, avail):
    dl = Daily(_hand_case(days, avail))
    for i, want in enumerate(END_STATE_GOLDEN[days, avail]):
        assert t4.end_state(dl, i) == pytest.approx(want, abs=1e-12)


LINK_STATE = [12 / 7, 6.0, 5.0, 6.0, 18.0, 8.0, 0.0, 8.0, 3.0, 0.0]
TEST_RANGES = {"cycle": (2.0, 8.0), "since_buy": (1.0, 9.0), "max_cycle": (2.0, 300.0), "count": (2.0, 50.0)}


@pytest.mark.parametrize("state,p,ranges,want", [
    (LINK_STATE, 0.2, None,
     [-1.3862943611198906, 1.7142857142857142, 6.0, 0.0, 5.0, 6.0, 18.0, 8.0, 1.0, 0.0, 8.0, 0.0, 3.0,
      0.9985288301111271, 4.666666666666667, 0.3333333333333333, 0.8333333333333334, 1.3862943611198906, 0.0,
      4.666666666666667]),
    (LINK_STATE, 1.0, None,
     [9.21024036697596, 1.7142857142857142, 6.0, 0.0, 5.0, 6.0, 18.0, 8.0, 1.0, 0.0, 8.0, 0.0, 3.0,
      0.9985288301111271, 4.666666666666667, 0.3333333333333333, 0.8333333333333334, 1.3862943611198906, 0.0,
      4.666666666666667]),
    ([1.0, -1.0, -1.0, 0.0, 0.0, 100.0, 1.0, -1.0, 0.0, 1.0], 0.9, None,
     [2.1972245773362196, 1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.6931471805599453, 60.0,
      0.0, 0.0, 0.0, 0.0, 0.0]),
    (LINK_STATE, 1e-6,
     {"last7": (2.0, 5.0), "cycle": (0.0, 4.0), "sold_since": (0.0, 4.0), "trail_zero": (0.0, 2.0)},
     [-9.21024036697585, 2.0, 4.0, 0.0, 5.0, 4.0, 18.0, 8.0, 1.0, 0.0, 8.0, 0.0, 2.0, 1.0986122886681096, 4.0,
      0.2222222222222222, 1.25, 1.0986122886681096, 0.0, 4.0]),
    # The stock indicator reads the clipped estimate: -3 is read as 5, not as stock at or below zero.
    ([4.0, 6.0, 3.0, 10.0, 30.0, -3.0, 1.0, 25.0, 1.0, 0.0], 0.2, {"stock_est": (5.0, 50.0)},
     [-1.3862943611198906, 4.0, 6.0, 0.0, 3.0, 10.0, 30.0, 5.0, 0.0, 1.0, 25.0, 0.0, 1.0, 1.6094379124341003, 1.25,
      0.3333333333333333, 0.5, 0.6931471805599453, 0.0, 6.25]),
    # Readings the record does not have keep the fitted value, whatever the ranges: no cycle (0, max_cycle 0), no
    # purchase (since_buy -1), no count (0).
    ([3.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 2.0, 0.0], 0.2, TEST_RANGES,
     [-1.3862943611198906, 3.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.3862943611198906, 0.0,
      0.0, 0.0, 1.0986122886681096, 1.0, 0.0]),
    # The ratios' floors without ranges: last7 0 is read as 0.1 under count and stock, a cycle of 0.5 as 1.
    ([0.0, 0.5, 3.0, 10.0, 30.0, 20.0, 1.0, 5.0, 1.0, 0.0], 0.2, None,
     [-1.3862943611198906, 0.0, 0.5, 0.0, 3.0, 10.0, 30.0, 20.0, 0.0, 1.0, 5.0, 0.0, 1.0, 0.0, 60.0,
      0.3333333333333333, 3.0, 0.6931471805599453, 0.0, 50.0]),
    # The same readings present and below their ranges are clipped up: cycle 1.5, since_buy 0, max_cycle 1, count 1.
    ([3.0, 1.5, 0.0, 4.0, 1.0, 6.0, 1.0, 1.0, 2.0, 0.0], 0.2, TEST_RANGES,
     [-1.3862943611198906, 3.0, 2.0, 0.0, 1.0, 4.0, 2.0, 6.0, 0.0, 1.0, 2.0, 0.0, 2.0, 1.3862943611198906, 2.0,
      2.0, 0.5, 1.0986122886681096, 0.0, 0.6666666666666666]),
])
def test_link_inputs_golden_values(state, p, ranges, want):
    assert t4.link_inputs(state, p, ranges) == pytest.approx(want, abs=1e-12)


# The linked probability for p = 0.2 in the 14/warm cell, with the published coefficients and ranges, on a shop
# inside every range (CLIP_BASE) and on the same shop with one reading moved outside its range, on each side the
# record can reach with the reading present (a cycle is at least 1 day, since_buy at least 0, and sold_since, count
# and trail_zero cannot fall below their lower bound of 0; the low sides of cycle, since_buy and count are in the
# link_inputs cases above). Where a ratio cap would hide the clip, a second reading is moved inside its range.
CLIP_BASE = [4.0, 6.0, 3.0, 10.0, 30.0, 20.0, 1.0, 25.0, 1.0, 0.0]
CLIP_BASE_P = 0.10523396040283743


@pytest.mark.parametrize("name,change,want", [
    ("inside", {}, CLIP_BASE_P),
    ("last7 low", {0: 0.0}, 0.14295477702795323),
    ("last7 high", {0: 200.0}, 0.17986690541044123),
    ("cycle high", {1: 20.0}, 0.0536182664192266),
    ("since_buy high", {2: 30.0}, 0.05344605967076926),
    ("sold_since high", {3: 500.0, 4: 300.0}, 0.041428882914596996),
    ("max_cycle low", {4: 0.0}, 0.12997853713537746),
    ("max_cycle high", {4: 1000.0}, 0.6162889093650035),
    ("stock_est low", {5: -100.0}, 0.36464098272670104),
    ("stock_est high", {0: 20.0, 5: 1000.0}, 0.007373826520667863),
    ("count high", {0: 20.0, 7: 1000.0}, 0.0157132450359019),
    ("trail_zero high", {8: 15.0}, 0.16092027951221163),
    # Inside the ranges, where a ratio's cap or floor decides: since/cycle 12 is read as 10, stock/last7 -70 as -30,
    # count/last7 over last7 1/7 (above the floor 0.1) is 35, and since/cycle over a cycle of 1.5 (above its floor 1)
    # is 2.
    ("since/cycle cap", {1: 1.0, 2: 12.0}, 0.05902043350694305),
    ("stock/last7 lower cap", {0: 1 / 7, 5: -10.0}, 0.6197005951162398),
    ("count/last7 over last7 1/7", {0: 1 / 7, 7: 5.0}, 0.1278010939080792),
    ("since/cycle over cycle 1.5", {1: 1.5, 2: 3.0}, 0.17521496313877136),
])
def test_stockout_link_clips_each_reading(name, change, want):
    state = list(CLIP_BASE)
    for i, v in change.items():
        state[i] = v
    s = t4.SETTINGS["event"]
    coef, ranges = s["stockout_link"]["14/warm"], s["stockout_range"]["14/warm"]
    z = coef[0] + sum(c * x for c, x in zip(coef[1:], t4.link_inputs(state, 0.2, ranges)))
    assert 1 / (1 + math.exp(-z)) == pytest.approx(want, abs=1e-12)


# A reading the record does not have is never clipped: in 28/warm, whose fit set held products without a cycle,
# the shop above without a cycle (fewer than 2 purchase days: cycle -1, max_cycle 0), without any purchase (also
# since_buy -1, sold_since 0) and without a count gets exactly the fitted model's answer, the one without ranges.
@pytest.mark.parametrize("name,change,want", [
    ("no cycle", {1: -1.0, 4: 0.0}, 0.09086978167703647),
    ("no purchase", {1: -1.0, 2: -1.0, 3: 0.0, 4: 0.0}, 0.4165666307031024),
    ("no count", {7: -1.0}, 0.15966843362376537),
])
def test_stockout_link_keeps_missing_readings(name, change, want):
    state = list(CLIP_BASE)
    for i, v in change.items():
        state[i] = v
    s = t4.SETTINGS["event"]
    coef, ranges = s["stockout_link"]["28/warm"], s["stockout_range"]["28/warm"]

    def linked(r):
        z = coef[0] + sum(c * x for c, x in zip(coef[1:], t4.link_inputs(state, 0.2, r)))
        return 1 / (1 + math.exp(-z))
    assert linked(ranges) == pytest.approx(want, abs=1e-12)
    assert linked(ranges) == linked(None)


# The linked probability for p = 0.2 on the shop above: p_a001 of the 20-day record (warm) and of the 10-day one
# (cold), and p_a003 of the 20-day record, whose last7 (0) and trail_zero (7) lie outside the published warm
# ranges and whose cycle (none) and count (none) keep their fitted value 0.
LINK_GOLDEN = {7: (0.1744244027009389, 0.046938033776706835, 0.8745276951135426),
               14: (0.12327862577517916, 0.06177360179712728, 0.7366324675320154),
               28: (0.10219567699592864, 0.14183015553253203, 0.6547604274908876)}


@pytest.mark.parametrize("k", list(LINK_GOLDEN))
def test_stockout_link_golden_values(k):
    warm, cold = Daily(_hand_case(20)), Daily(_hand_case(10))
    for dl, p, want in ((warm, "p_a001", LINK_GOLDEN[k][0]), (cold, "p_a001", LINK_GOLDEN[k][1]),
                        (warm, "p_a003", LINK_GOLDEN[k][2])):
        got = t4.Event(dl, "sim").stockout_link({"event": "stockout", "p": p, "k": k}, 0.2)
        assert got == pytest.approx(want, abs=1e-12)


def test_stockout_link_numbers_are_the_published_ones():
    import hashlib
    s = t4.SETTINGS["event"]
    text = json.dumps({"stockout_link": s["stockout_link"], "stockout_range": s["stockout_range"]}, sort_keys=True,
                      separators=(",", ":"))
    assert hashlib.sha256(text.encode()).hexdigest() == "dce2299e07797ecc969d1eb337f1f8049ca192d902ee1e6b97f17abd30a0ff2b"


def test_stockout_link_reads_the_published_coefficients(worlds):
    _, _, record = worlds[0]
    entry = entries.Entry("T4-sim", record, 0)
    q = {"event": "stockout", "p": record.products[1], "k": 7}
    key = "7/warm"
    p_sim = t4.Event(entry.daily, "sim", {"stockout_link": None}, entry._demand()).prob(q, np.random.default_rng(0))
    assert 0 <= p_sim <= 1

    def linked(coef):
        ev = t4.Event(entry.daily, "sim", {"stockout_link": {key: coef}}, entry._demand())
        return ev.prob(q, np.random.default_rng(0))

    n = len(t4.link_inputs([0.0] * 10, 0.5))
    assert linked((0.0, 1.0) + (0.0,) * (n - 1)) == pytest.approx(min(max(p_sim, 1e-4), 1 - 1e-4))
    assert linked((2.0,) + (0.0,) * n) == pytest.approx(1 / (1 + math.exp(-2.0)))
    # z is clamped to [-30, 30] before the logistic
    assert linked((-40.0,) + (0.0,) * n) == pytest.approx(1 / (1 + math.exp(30.0)), rel=1e-9, abs=0)
    assert 1 - linked((40.0,) + (0.0,) * n) == pytest.approx(1 - 1 / (1 + math.exp(-30.0)), rel=1e-3, abs=0)
    x = t4.link_inputs(t4.end_state(entry.daily, 1), p_sim)
    coef = t4.SETTINGS["event"]["stockout_link"][key]
    assert len(coef) == n + 1
    z = coef[0] + sum(c * v for c, v in zip(coef[1:], x))
    assert linked(coef) == pytest.approx(1 / (1 + math.exp(-z)))
