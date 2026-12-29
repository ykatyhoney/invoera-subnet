"""The T1 baseline panel: answers are well formed, read the record's stock state, and stay deterministic."""
import json
from pathlib import Path

import numpy as np
import pytest

from invoera import schema
from invoera.baselines import dist
from invoera.baselines.__main__ import main
from invoera.baselines.panel import METHODS, CensoredPoisson, answer
from invoera.baselines.shop import IN_STOCK, OUT, UNKNOWN, Shop
from invoera.answers import entries_for, parse_answer_file
from invoera.schema import check_case, load_case
from parsed_answer import parsed
from invoera.scores import score_case

TOY = Path(schema.__file__).with_name("toy_case.json")


def _methods():
    out = []
    for m in METHODS:
        if m == "B3":
            out.append(pytest.param(m, marks=pytest.mark.skipif(
                not _has_lightgbm(), reason="B3 needs LightGBM, which the subnet's environment does not hold")))
        else:
            out.append(m)
    return out


def _has_lightgbm():
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def _shop_case(recorded, days=21):
    """Two products open 8 to 14 every day. p_0a0a sells 2 an hour; on day 18 it sells 3 by 10 and stops
    (runs out); on day 19 it sells 2 an hour, then nothing from 12 on although stock is left. p_0b0b
    sells 1 an hour all along. Stock: 20 at each opening for p_0a0a (3 on day 18), 10 for p_0b0b."""
    events = []
    for d in range(days):
        t0 = 24 * d + 8
        events.append({"k": "open", "d": d, "from": 8, "to": 14})
        rows = {"p_0a0a": [2] * 6, "p_0b0b": [1] * 6}
        if d == 18:
            rows["p_0a0a"] = [1, 2, 0, 0, 0, 0]
        if d == 19:
            rows["p_0a0a"] = [2, 2, 2, 2, 0, 0]
        stock = {"p_0a0a": 3 if d == 18 else 20, "p_0b0b": 10}
        for p in ("p_0a0a", "p_0b0b"):
            if d == 0:
                events.append({"k": "price", "t": t0, "p": p, "v": 100})
            if "count" in recorded:
                events.append({"k": "count", "t": t0, "p": p, "q": stock[p]})
            if "avail" in recorded and d == 0:
                events.append({"k": "avail", "t": t0, "p": p, "v": 1})
            if "avail" in recorded and p == "p_0a0a" and d == 18:
                events.append({"k": "avail", "t": 24 * d + 10, "p": p, "v": 0})
            if "avail" in recorded and p == "p_0a0a" and d == 19:
                events.append({"k": "avail", "t": t0, "p": p, "v": 1})
            for j, q in enumerate(rows[p]):
                if q:
                    events.append({"k": "sale", "t": t0 + j, "p": p, "q": q, "v": 100})
    order = {k: i for i, k in enumerate(schema.KINDS)}
    events.sort(key=lambda e: (e.get("t", 24 * e.get("d", 0)), order[e["k"]], e.get("p", "")))
    queries = [{"id": "q_0", "scenario": "no_stockout", "p": "p_0a0a", "d": 18, "hours": [9, 10, 11, 12, 13], "n": 100},
               {"id": "q_1", "scenario": "no_stockout", "p": "p_0a0a", "d": 19, "hours": [11, 12, 13], "n": 100}]
    return {"format": schema.FORMAT, "case": "c_0123456789abcdef", "calendar": {"days": days, "weekday0": 0},
            "currency": {"code": "cur_x", "minor": 100}, "recorded": ["sale", "open", "price", *recorded],
            "products": [{"p": "p_0a0a", "unit": "each"}, {"p": "p_0b0b", "unit": "each"}], "events": events,
            "queries": queries}


@pytest.mark.parametrize("method", _methods())
def test_every_method_answers_the_toy_case_in_the_answer_format(method):
    record = load_case(TOY)
    ans = answer(method, record, seed=0)
    given = entries_for(parsed(ans, record), record)
    assert all(v is not None for v in given.values())
    assert all(len(v) == schema.PATHS for v in given.values())


@pytest.mark.parametrize("method", _methods())
def test_same_seed_same_answer(method):
    record = load_case(TOY)
    assert answer(method, record, seed=1) == answer(method, record, seed=1)


@pytest.mark.parametrize("recorded, state18, state19", [
    (["count", "delivery", "avail"], OUT, IN_STOCK),
    (["count", "delivery"], OUT, IN_STOCK),
    (["avail"], OUT, IN_STOCK),
    ([], UNKNOWN, UNKNOWN),
])
def test_the_stock_state_is_read_from_what_the_record_holds(recorded, state18, state19):
    shop = Shop(check_case(_shop_case(recorded)))
    i = shop.index["p_0a0a"]
    assert (shop.state[i, 18], shop.state[i, 19]) == (state18, state19)
    assert shop.cut[i, 18] == 9 and shop.tail(i, 18) == [10, 11, 12, 13]


@pytest.mark.parametrize("method", [m for m in _methods() if m != "C"])
def test_a_day_that_did_not_run_out_is_answered_with_the_record(method):
    record = check_case(_shop_case(["count", "delivery"]))
    ans = {a["id"]: a["paths"] for a in answer(method, record)["answers"]}
    assert all(path == [2.0, 0.0, 0.0] for path in ans["q_1"])
    # the stockout is filled: about 2 units an hour after 10
    mean_after = np.mean([path[2:] for path in ans["q_0"]])
    assert 1.2 < mean_after < 3.0


def test_where_the_record_cannot_tell_b2_mixes_in_the_record():
    record = check_case(_shop_case([]))
    paths = {a["id"]: a["paths"] for a in answer("B2", record)["answers"]}
    # a 2-an-hour product with 4 empty hours has almost surely run out; the record stays possible on day 19
    assert np.mean([p[-1] for p in paths["q_0"]]) > 1.0
    assert 0 < np.mean([p[-1] for p in paths["q_1"]]) < 2.0


def test_b2_leaves_out_the_hours_after_a_stockout():
    shop = Shop(check_case(_shop_case(["count", "delivery"])))
    i = shop.index["p_0a0a"]
    w = shop.exposure()
    assert w[i, 18, 8] == 1.0 and (w[i, 18, 9:14] == 0).all() and (w[i, 19, 8:14] == 1).all()
    model = CensoredPoisson(shop)
    assert model.rate[i, 18, 12] > 1.4


def test_b2_beats_r0_and_c_on_its_own_world():
    record = check_case(_shop_case(["count", "delivery"]))
    truths = {"q_0": [2, 2, 2, 2, 2], "q_1": [2, 0, 0]}
    m_c, r0 = score_case(record, parsed(answer("C", record), record), truths)
    m_b2, _ = score_case(record, parsed(answer("B2", record), record), truths)
    assert m_b2 < m_c and m_b2 < r0


def test_quantile_paths_follow_the_marginals():
    pmf = dist.poisson(3.0)
    assert pmf.sum() == pytest.approx(1.0) and (np.arange(len(pmf)) * pmf).sum() == pytest.approx(3.0)
    nb = dist.negbin(3.0, 2.0)
    var = (np.arange(len(nb)) ** 2 * nb).sum() - 9.0
    assert var == pytest.approx(3.0 + 9.0 / 2.0, rel=1e-6)
    paths = dist.quantile_paths([dist.point(4), pmf], n=100)
    assert all(p[0] == 4.0 for p in paths) and paths[0][1] <= paths[50][1] <= paths[99][1]
    assert dist.shift(dist.point(1), 2)[3] == 1.0
    fr, wt = dist.stockout_fractions(3, 2.0)
    assert wt.sum() == pytest.approx(1.0) and ((fr > 0) & (fr < 1)).all()


def test_the_entry_writes_an_answer(tmp_path):
    out = tmp_path / "answer.json"
    assert main(["B2", str(TOY), str(out)]) == 0
    record = load_case(TOY)
    got = parse_answer_file(out.read_bytes(), record)
    assert got.void is None and all(v is not None for v in entries_for(got, record).values())


@pytest.mark.skipif(not _has_lightgbm(), reason="B3 needs LightGBM, which the subnet's environment does not hold")
def test_b3_trees_are_single_threaded_and_deterministic(monkeypatch):
    import lightgbm as lgb
    seen = []
    fit = lgb.LGBMRegressor.fit

    def spy(self, X, y, **kw):
        seen.append(self.get_params())
        return fit(self, X, y, **kw)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    record = load_case(TOY)
    first = answer("B3", record, seed=5)
    assert seen and all((p["n_jobs"], p["deterministic"], p["force_row_wise"]) == (1, True, True) for p in seen)
    assert json.dumps(first) == json.dumps(answer("B3", record, seed=5))
