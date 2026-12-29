"""invoera.arch.sample: a runner's reply to the answer file, seeded per query, total case by case."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_world as bw  # noqa: E402
from image_env import image_only  # noqa: E402

from invoera.answers import entries_for, parse_answer_file  # noqa: E402
from invoera.arch import features as F  # noqa: E402
from invoera.arch import image as I  # noqa: E402
from invoera.arch import sample as S  # noqa: E402
from invoera.schema import (ANSWER_BYTES_MAX, ANSWER_VALUES_MAX, VALUE_CAP, case_hash, case_values,  # noqa: E402
                            load_case, others)
from invoera.scorecheck import panel_answer, panel_seed  # noqa: E402
from invoera.answers import answer_bytes  # noqa: E402

TOY = Path(__file__).resolve().parents[1] / "invoera" / "schema" / "toy_case_1.json"
PINNED = "3539807991488e0f44fc1763da142d03d377435f6cf3efafad0d092620846c64"


def panel_of(record):
    seed = panel_seed(record)
    return {m: parse_answer_file(answer_bytes(panel_answer(m, record, seed)), record) for m in F.PANEL_MEMBERS}


@pytest.fixture(scope="module", autouse=True)
def worker():
    """This test process stands for a sampling worker whose start passed. The start itself needs the image and its
    exact environment, so it is tested in a child (test_arch_image) and below with the barrier stood in for. The
    process's mappings stand in as one fixed set (a test process maps what its other tests import)."""
    before = S._started, S._mapped, I.executable_set
    I.executable_set = lambda maps="/proc/self/maps": SAME_MAPPINGS
    S._started, S._mapped = os.getpid(), SAME_MAPPINGS
    yield
    S._started, S._mapped, I.executable_set = before


SAME_MAPPINGS = frozenset({("400000-401000", "/usr/bin/python3.12", 8, 1, 7)})


@pytest.fixture
def barrier_passes(monkeypatch):
    """The image's barrier stood in for (it is tested in test_arch_image): what follows it is under test."""
    monkeypatch.setattr(I, "set_maths", lambda: None)
    monkeypatch.setattr(I, "check", lambda **_: I.LIBC_VERSION)


@pytest.fixture(scope="module")
def cases():
    recs = [load_case(TOY)] + [bw.make(s)[2] for s in (1, 2, 3)]
    out = []
    for r in recs:
        panel = panel_of(r)
        out.append((r, panel, F.request(r, panel, with_series=False)))
    return out


def reply(req, fill):
    """The reply bytes: fill(head, rows, O) -> array."""
    return b"".join(np.asarray(fill(h, req.rows[h], F.OUTPUTS[h]), dtype="<f8").reshape(req.rows[h], F.OUTPUTS[h])
                    .tobytes() for h in F.HEAD_NAMES)


def zeros(h, n, o):
    return np.zeros((n, o))


def randn(seed):
    rng = np.random.default_rng(seed)
    return lambda h, n, o: np.sort(rng.normal(size=(n, o)) * 3 + (5 if o == 5 else 0), axis=1)


def parsed(record, data):
    p = parse_answer_file(data, record)
    assert p.void is None
    return entries_for(p, record)


def test_every_query_but_no_stockout_is_answered_and_well_formed(cases):
    for record, panel, req in cases:
        for fill in (zeros, randn(1)):
            e = parsed(record, S.answer_file(record, panel, req, reply(req, fill)))
            for q in record.queries:
                assert (e[q["id"]] is None) == (q["scenario"] == "no_stockout"), q["scenario"]
    kinds = {q["scenario"] for r, _, _ in cases for q in r.queries}
    assert {"event", "continue", "remove", "state_loss"} <= kinds


def test_zero_outputs_answer_the_bar_members_own_paths(cases):
    """z = 0: the event at 0.5, T3-stock's units and cost, T2-share's units (and lost without a rm_lost row)."""
    for record, panel, req in cases:
        pa = {m: entries_for(panel[m], record) for m in F.PANEL_MEMBERS}
        e = parsed(record, S.answer_file(record, panel, req, reply(req, zeros)))
        for q in record.queries:
            sc, qid = q["scenario"], q["id"]
            if sc == "event":
                assert e[qid] == 0.5
            elif sc == "continue":
                assert e[qid]["units"] == pa["T3-stock"][qid]["units"] and e[qid]["cost"] == pa["T3-stock"][qid]["cost"]
            elif sc == "remove":
                assert e[qid]["units"] == pa["T2-share"][qid]["units"]


def test_the_event_probability_is_the_clipped_sigmoid_on_the_grid(cases):
    """The clipped sigmoid, rounded to 10^-6: 1/(1+e^-2) = 0.88079707797... is written as 0.880797."""
    record, panel, req = next(c for c in cases if c[2].rows["event"])
    for z, want in ((0.0, 0.5), (2.0, 0.880797), (-2.0, 0.119203), (-1e300, 0.002), (1e300, 0.998),
                    (-6.2, 0.002025), (5e-7, 0.5), (3e-6, 0.500001)):
        a = S.answer(record, panel, req, reply(req, lambda h, n, o: np.full((n, o), z)))
        probs = [x["prob"] for x in a["answers"] if "prob" in x]
        assert probs and all(p == want for p in probs), (z, probs[:1])


@pytest.mark.parametrize("ulps", [-2, -1, 1, 2])
def test_an_exp_a_few_units_off_writes_the_same_event(monkeypatch, ulps):
    """The grid absorbs a C library whose exp differs in the last places: 20,000 z values, exp moved by up to two
    units in the last place, the same written probability (a half-step of the grid lies within reach of none)."""
    z = np.random.default_rng(4).normal(scale=3.0, size=20000)
    base = [S._event(v) for v in z]
    real = np.exp

    def moved(x):
        y = real(x)
        for _ in range(abs(ulps)):
            y = np.nextafter(y, np.inf if ulps > 0 else -np.inf)
        return y

    monkeypatch.setattr(S.np, "exp", moved)
    assert [S._event(v) for v in z] == base
    monkeypatch.setattr(S, "EVENT_DIGITS", 17)
    assert [S._event(v) for v in z] != [round(float(np.clip(1 / (1 + real(-v)), 0.002, 0.998)), 17) for v in z]


def test_continue_scales_each_products_paths_and_rounds_at_random(cases):
    record, panel, req = next(c for c in cases if c[2].rows["cont"])
    pa = entries_for(panel["T3-stock"], record)
    rows = list(req.contexts["cont"])
    j0 = rows[0][1]

    def fill(h, n, o):
        z = np.zeros((n, o))
        if h == "cont":
            z[0, 0] = np.log(2.5)                                # the first product of the first query x 2.5
        return z
    a = S.answer(record, panel, req, reply(req, fill))
    qid = rows[0][0]
    got = np.asarray(next(x for x in a["answers"] if x["id"] == qid)["units"], dtype=float)
    base = np.asarray(pa[qid]["units"], dtype=float)
    want = base[:, j0, :] * 2.5
    assert (np.abs(got[:, j0, :] - want) < 1).all()
    assert (got[:, j0, :] == np.floor(want)).any() or (got[:, j0, :] == np.ceil(want)).any()
    if base[:, j0, :].sum() > 10:
        assert got[:, j0, :].sum() == pytest.approx(want.sum(), rel=0.1)
    others_ = [j for j in range(base.shape[1]) if j != j0]
    assert (got[:, others_, :] == base[:, others_, :]).all()
    huge = S.answer(record, panel, req, reply(req, lambda h, n, o: np.full((n, o), 1e300)))
    assert huge is not None                                     # exp(5) at most, counts within the cap


def test_remove_adds_or_thins_the_other_products(cases):
    record, panel, req = next(c for c in cases if c[2].rows["rm_units"])
    pa = entries_for(panel["T2-share"], record)
    qid = req.contexts["rm_units"][0][0]
    q = next(x for x in record.queries if x["id"] == qid)
    base = np.asarray(pa[qid]["units"], dtype=float)
    for z, cmp in ((4.0, "more"), (-1e6, "none")):
        def fill(h, n, o, z=z):
            v = np.zeros((n, o))
            if h == "rm_units":
                v[[i for i, c in enumerate(req.contexts[h]) if c[0] == qid], 0] = z
            return v
        a = S.answer(record, panel, req, reply(req, fill))
        got = np.asarray(next(x for x in a["answers"] if x["id"] == qid)["units"], dtype=float)
        assert got.shape == (q["n"], len(others(record, q["p"])), len(q["hours"]))
        if cmp == "more":
            added = (got - base).sum(2)
            assert (added >= 0).all() and added.mean() == pytest.approx(4.0, rel=0.25)
        else:
            assert got.sum() == 0


def test_quantile_draws():
    rng = np.random.default_rng(0)
    qs = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    x = S.quantile_draws(qs, 1000, rng)
    assert x.min() >= 0 and np.percentile(x, 50) == pytest.approx(5.0, abs=0.1)
    assert np.percentile(x, 10) == pytest.approx(1.0, abs=0.1) and np.percentile(x, 90) == pytest.approx(9.0, abs=0.1)
    assert S.quantile_draws(qs[::-1], 1000, np.random.default_rng(0)).tolist() == x.tolist()   # sorted first
    assert (S.quantile_draws(np.array([-5.0, -4, -3, -2, -1]), 50, rng) == 0).all()


def test_each_query_has_its_own_key_the_same_for_every_pack(cases):
    record = cases[0][0]
    q = record.queries[0]["id"]
    d = hashlib.sha256(f"cwm-sample/1|{case_hash(record.case)}/{q}".encode()).digest()
    want = np.random.Generator(np.random.Philox(key=int.from_bytes(d[:16], "little"))).random(4)
    assert S.query_rng(record, q).random(4).tolist() == want.tolist()
    assert S.query_rng(record, record.queries[1]["id"]).random(4).tolist() != want.tolist()


def test_the_same_reply_gives_the_same_bytes_and_one_querys_outputs_touch_only_it(cases):
    record, panel, req = cases[1]
    r = reply(req, randn(2))
    a, b = S.answer_file(record, panel, req, r), S.answer_file(record, panel, req, r)
    assert a == b
    x = np.frombuffer(r, "<f8").copy()
    x[0] += 1.0                                                  # the first output of the first head with rows
    first = next(h for h in F.HEAD_NAMES if req.rows[h])
    c = req.contexts[first][0]
    qid = c if type(c) is str else c[0]
    ea, ec = S.answer(record, panel, req, r)["answers"], S.answer(record, panel, req, x.tobytes())["answers"]
    for u, v in zip(ea, ec):
        assert (u == v) == (u["id"] != qid) or u["id"] == qid


def test_the_toy_answer_is_pinned(cases):
    """A change to the sampling (or its keys) changes these bytes: a new sampling version."""
    record, panel, req = cases[0]
    data = S.answer_file(record, panel, req, reply(req, randn(3)))
    assert hashlib.sha256(data).hexdigest() == PINNED


@pytest.mark.parametrize("bad", ["short", "long", "nan", "inf", "str", "none"])
def test_a_reply_that_is_not_one_voids_the_case(cases, bad):
    record, panel, req = cases[1]
    r = reply(req, zeros)
    x = np.frombuffer(r, "<f8").copy()
    data = {"short": r[:-8], "long": r + b"\0" * 8, "str": r.decode("latin-1"), "none": None}.get(bad)
    if bad in ("nan", "inf"):
        x[-1] = np.nan if bad == "nan" else np.inf
        data = x.tobytes()
    assert S.answer_file(record, panel, req, data) is None
    assert S.outputs(req, data) is None


def test_an_exception_while_sampling_is_ours_not_a_void_case(cases, monkeypatch):
    record, panel, req = cases[1]
    monkeypatch.setattr(S, "_state_loss", lambda *a: 1 / 0)
    for f in (S.answer, S.answer_file):
        with pytest.raises(F.FeatureError, match="sampling failed on finite outputs: ZeroDivisionError"):
            f(record, panel, req, reply(req, zeros))

    def oom(*a):
        raise MemoryError

    monkeypatch.setattr(S, "_state_loss", oom)
    with pytest.raises(MemoryError):
        S.answer_file(record, panel, req, reply(req, zeros))


@pytest.mark.parametrize("bad, said", [
    (lambda e: e.update(loss=[[0.5] * len(e["loss"][0])] * len(e["loss"])), "loss of .* is not of its shape"),
    (lambda e: e.update(loss=e["loss"][:-1]), "loss of .* is not of its shape"),
    (lambda e: e.update(units=[[[0]]]), "the key units in the entry"),
])
def test_an_answer_outside_the_readers_layout_is_ours_before_it_is_written(cases, monkeypatch, bad, said):
    """A sampler bug that writes a wrong shape, a key the scenario does not use, or a fractional count: ours."""
    record, panel, req = cases[1]
    real = S._state_loss

    def broken(*a):
        e = real(*a)
        bad(e)
        return e

    monkeypatch.setattr(S, "_state_loss", broken)
    written = []
    monkeypatch.setattr(S, "answer_bytes", lambda a: written.append(a) or b"")
    with pytest.raises(F.FeatureError, match="the sampler's answer is not in the reader's layout: .*" + said):
        S.answer_file(record, panel, req, reply(req, zeros))
    assert written == []


FINITE_EXTREMES = (np.finfo(np.float64).max, -np.finfo(np.float64).max, np.finfo(np.float64).tiny,
                   -np.finfo(np.float64).tiny, 5e-324, 0.0, -0.0, 1e300, -1e300, 1e16, 709.8, -745.2)


@pytest.mark.parametrize("seed", range(6))
def test_every_finite_reply_is_answered_in_the_layout(cases, seed):
    """Only a non-finite output voids a case (the pack's). Any finite reply, extremes mixed at random in every head
    and every column, gives an answer the reader takes, with every count within its cap."""
    rng = np.random.default_rng(seed)

    def fill(h, n, o):
        if seed == 0:
            return np.full((n, o), FINITE_EXTREMES[0])
        if seed == 1:
            return np.full((n, o), FINITE_EXTREMES[1])
        pick = rng.integers(0, len(FINITE_EXTREMES), (n, o))
        return np.asarray(FINITE_EXTREMES)[pick] * (rng.random((n, o)) if seed > 3 else 1.0)

    seen = 0
    for record, panel, req in cases:
        data = S.answer_file(record, panel, req, reply(req, fill))
        e = parsed(record, data)
        assert len(data) <= S.answer_cap(record)
        counts = [np.asarray(e[q["id"]][key], dtype=np.float64).ravel() for q in record.queries
                  if hasattr(e.get(q["id"]), "keys") for key in ("loss", "units", "lost")
                  if e[q["id"]].get(key) is not None]
        assert all(((c >= 0) & (c <= VALUE_CAP)).all() for c in counts)
        seen += len(counts)
    assert seen > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_output_voids_the_case(cases, bad):
    record, panel, req = cases[1]

    def fill(h, n, o):
        a = np.zeros((n, o))
        if a.size:
            a.flat[-1] = bad
        return a
    assert S.answer(record, panel, req, reply(req, fill)) is None
    assert S.answer_file(record, panel, req, reply(req, fill)) is None


def test_extreme_outputs_stay_within_the_value_cap(cases):
    for record, panel, req in cases:
        for z in (1e300, -1e300, 1e6):
            e = parsed(record, S.answer_file(record, panel, req, reply(req, lambda h, n, o: np.full((n, o), z))))
            for q in record.queries:
                v = e[q["id"]]
                if q["scenario"] == "state_loss":
                    assert max(max(row) for row in v["loss"]) <= VALUE_CAP


def test_a_missing_or_void_panel_answer_is_ours_not_a_void_case(cases):
    record, panel, req = cases[1]
    r = reply(req, zeros)
    with pytest.raises(F.FeatureError):
        S.answer(record, {k: v for k, v in panel.items() if k != "T2-share"}, req, r)
    void = parse_answer_file(None, record)
    with pytest.raises(F.FeatureError):
        S.answer(record, {**panel, "T3-stock": void}, req, r)


def test_the_dispatch_check(monkeypatch):
    env = {**os.environ, "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}
    root = Path(__file__).resolve().parents[1]
    code = "import sys; sys.path.insert(0, sys.argv[1]); from invoera.arch import sample; sample.check_dispatch()"
    out = subprocess.run([sys.executable, "-I", "-c", code, str(root)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    from numpy._core import _multiarray_umath as M
    monkeypatch.setattr(M, "__cpu_features__", {**M.__cpu_features__, "X86_V3": False})
    with pytest.raises(RuntimeError, match="dispatches"):
        S.check_dispatch()
    monkeypatch.setattr(M, "__cpu_features__", {**M.__cpu_features__, "X86_V3": True, "X86_V4": True})
    with pytest.raises(RuntimeError, match="dispatches"):
        S.check_dispatch()


def test_a_case_from_request_to_scores_through_both_architectures(cases):
    """The request's bytes decoded as a runner would, each architecture's forward, the reply's bytes, the sampler,
    the parser and the scorer."""
    import arch_packs as AP
    from invoera import scores
    from invoera.arch import gbt, seq
    rng = np.random.default_rng(13)
    models = {gbt: gbt.build(AP.gbt_tensors(rng, 5, 8)), seq: seq.build(AP.seq_tensors(rng, 32, 1, 64))}
    record, panel, _ = cases[1]
    for module, model in models.items():
        req = F.request(record, panel, with_series=module.SERIES)
        heads, s, index = F.decode_request(req.data)
        out = module.forward(model, heads, s, index)
        r = b"".join(np.ascontiguousarray(out[h], dtype="<f8").tobytes() for h in F.HEAD_NAMES)
        assert len(r) == F.reply_length(req.rows)
        p = parse_answer_file(S.answer_file(record, panel, req, r), record)
        assert p.void is None
        truths = bw.make(1)[1]                                   # cases[1] is baseline world 1
        parts = scores.score_parts(record, p, truths)
        assert parts and all(np.isfinite(float(x.model)) for x in parts)


def test_counts_are_whole_and_within_zero_and_the_cap():
    assert S._counts(np.array([-3.0, 2.4, 2.6, 2e6])).tolist() == [0, 2, 3, int(VALUE_CAP)]


def test_the_continue_factor_is_clipped_at_exp_5(cases):
    record, panel, req = next(c for c in cases if c[2].rows["cont"])
    pa = entries_for(panel["T3-stock"], record)
    a = S.answer(record, panel, req, reply(req, lambda h, n, o: np.full((n, o), 10.0 if h == "cont" else 0.0)))
    for qid, _ in req.contexts["cont"]:
        got = np.asarray(next(x for x in a["answers"] if x["id"] == qid)["units"], dtype=float)
        want = np.minimum(np.asarray(pa[qid]["units"], dtype=float) * np.exp(S.FACTOR_LOG), VALUE_CAP)
        assert (np.abs(got - want) < 1).all()


def test_remove_additions_follow_the_removed_products_hours(cases):
    found = 0
    for record, panel, req in cases:
        pa = entries_for(panel["T2-share"], record)
        for q in record.queries:
            if q["scenario"] != "remove":
                continue
            pw = np.array([record.units(q["p"], q["d"], hh) for hh in q["hours"]], dtype=float) + 0.05
            if pw.max() / pw.min() < 3:
                continue
            found += 1
            big = reply(req, lambda h, n, o: np.full((n, o), 500.0 if h == "rm_units" else 0.0))
            a = S.answer(record, panel, req, big)
            got = np.asarray(next(x for x in a["answers"] if x["id"] == q["id"])["units"], dtype=float)
            added = (got - np.asarray(pa[q["id"]]["units"], dtype=float)).sum((0, 1))
            np.testing.assert_allclose(added / added.sum(), pw / pw.sum(), atol=0.01)
    assert found


def test_a_panel_answer_missing_one_query_is_ours_not_a_void_case(cases):
    record, panel, req = next(c for c in cases if c[2].rows["cont"])
    seed = panel_seed(record)
    ans = panel_answer("T3-stock", record, seed)
    drop = req.contexts["cont"][0][0]
    ans = {**ans, "answers": [e for e in ans["answers"] if e["id"] != drop]}
    holed = {**panel, "T3-stock": parse_answer_file(answer_bytes(ans), record)}
    assert holed["T3-stock"].void is None
    with pytest.raises(F.FeatureError):
        S.answer(record, holed, req, reply(req, zeros))


def _every_branch(h, n, o):
    """A fixed reply: events up and down, continue up and down, remove additions small (Poisson by inversion) and
    large (PTRS) and thinning, rm_lost and state_loss quantiles."""
    z = {"event": [0.7, -1.2], "cont": [0.4, -0.6, 1.1, -2.0, 0.0, 3.0], "rm_units": [3.0, -0.8, 25.0, -40.0, 0.6],
         "rm_lost": [[0.0, 1.0, 2.0, 4.0, 7.0]]}
    if h == "loss":
        return np.tile([0.0, 1.0, 3.0, 6.0, 12.0], (n, 1))
    return np.resize(np.asarray(z[h], dtype=float), (n, o))


PINNED_BRANCHES = {"toy": "f681cedf11183f7c56b8b1e70a3e43ff8d02a085a8604e63fd79b870f28c444b",
                   "world 1": "18bcced99706845f480aa59e2540be9ecca80274358ff18235a55499581403a0"}


@pytest.mark.parametrize("which", [0, 1])
def test_every_sampling_branch_is_pinned(cases, which):
    """Plain rounding in place of the Poisson addition, or any other change to a branch, changes these bytes."""
    record, panel, req = cases[which]
    data = S.answer_file(record, panel, req, reply(req, _every_branch))
    assert hashlib.sha256(data).hexdigest() == PINNED_BRANCHES[("toy", "world 1")[which]]


def test_a_writer_that_fails_is_ours(cases, monkeypatch):
    record, panel, req = cases[1]
    monkeypatch.setattr(S, "answer_bytes", lambda a: (_ for _ in ()).throw(ValueError("x")))
    with pytest.raises(F.FeatureError, match="the answer writer failed: ValueError"):
        S.answer_file(record, panel, req, reply(req, zeros))


@pytest.mark.parametrize("which", [0, 1])
def test_an_answer_file_at_its_cap_is_written_and_one_byte_over_is_ours(cases, monkeypatch, which):
    record, panel, req = cases[which]
    data = S.answer_file(record, panel, req, reply(req, _every_branch))
    assert 0 < len(data) <= S.answer_cap(record) <= ANSWER_BYTES_MAX
    monkeypatch.setattr(S, "answer_cap", lambda r: len(data))
    assert S.answer_file(record, panel, req, reply(req, _every_branch)) == data
    monkeypatch.setattr(S, "answer_cap", lambda r: len(data) - 1)
    with pytest.raises(F.FeatureError, match=f"the answer file takes {len(data)} bytes, more than answer_cap "
                                             f"\\({len(data) - 1}\\)"):
        S.answer_file(record, panel, req, reply(req, _every_branch))


@pytest.mark.parametrize("which", [0, 1])
def test_a_case_at_the_values_limit_is_sampled_and_one_over_is_ours_before_any_draw(cases, monkeypatch, which):
    record, panel, req = cases[which]
    n = case_values(record)
    assert 0 < n <= ANSWER_VALUES_MAX
    want = S.answer_file(record, panel, req, reply(req, _every_branch))
    monkeypatch.setattr(S, "ANSWER_VALUES_MAX", n)
    assert S.answer_file(record, panel, req, reply(req, _every_branch)) == want
    monkeypatch.setattr(S, "ANSWER_VALUES_MAX", n - 1)
    drawn = []
    monkeypatch.setattr(S, "query_rng", lambda *a: drawn.append(a))
    monkeypatch.setattr(S, "_panel_entries", lambda *a: drawn.append(a))
    for f in (S.answer, S.answer_file):
        with pytest.raises(F.FeatureError, match=f"would hold {n} numbers, more than ANSWER_VALUES_MAX \\({n - 1}\\)"):
            f(record, panel, req, b"")             # a reply that would void the case: the limit is checked first
    assert drawn == []


class _Off:
    """A Generator whose one draw kind is changed (numpy's Generator itself cannot be patched)."""

    def __init__(self, real, name):
        self._real, self._name = real, name

    def __getattr__(self, attr):
        f = getattr(self._real, attr)
        if attr != self._name:
            return f

        def off(*a, **kw):
            out = f(*a, **kw)
            if attr == "shuffle":
                a[0][:] = a[0][::-1]
                return None
            return out * 0.5 if attr == "random" else out + 1
        return off


def _off(monkeypatch, name):
    real = np.random.Generator
    monkeypatch.setattr(np.random, "Generator", lambda bitgen: _Off(real(bitgen), name))


@image_only
def test_the_known_answer_and_the_worker_start(monkeypatch, barrier_passes):
    """On the image, the known answer holds; a draw kind that changes breaks it, and the worker start with it."""
    assert S.known_answer() == S.libc_version() != ""
    monkeypatch.setattr(S, "_started", None)
    assert S.worker_start() == S.libc_version() and S._started == os.getpid()
    _off(monkeypatch, "poisson")
    with pytest.raises(I.Refusal, match="known answer"):
        S.known_answer()
    monkeypatch.setattr(S, "_started", None)
    with pytest.raises(I.Refusal, match="known answer"):
        S.worker_start()
    assert S._started is None


def test_draws_that_differ_from_the_known_answer_are_the_barriers_refusal(monkeypatch):
    """On any machine: a changed draw kind gives image.Refusal, what the image tests skip on, never another error."""
    _off(monkeypatch, "poisson")
    with pytest.raises(RuntimeError) as e:
        S.known_answer()
    assert type(e.value) is I.Refusal and "differ from the known answer" in str(e.value)


@pytest.mark.parametrize("name", ["poisson", "binomial", "multinomial", "random", "shuffle"])
def test_the_known_answer_covers_every_draw_kind(monkeypatch, name):
    """Each draw kind the sampler makes changes the known bytes when it changes."""
    base = S._known_bytes()
    _off(monkeypatch, name)
    assert S._known_bytes() != base


def _removal(has_baskets, lost_q):
    shop = SimpleNamespace(products=["a", "b", "c"], has_baskets=has_baskets, units=lambda p, d, hh: hh)
    base = {"units": [[[1, 0, 2], [0, 3, 0]]] * 4, "lost": [2.0, 0.0, 5.0, 1.0]}
    query = {"id": "r", "p": "a", "d": 0, "hours": [0, 1, 2]}
    return S._remove(shop, query, {0: np.array([1.0]), 1: np.array([-0.5])}, lost_q, base,
                     np.random.default_rng(5))


@pytest.mark.parametrize("lost_q, want", [((-9.0, -8.0, -7.0, -6.0, -5.0), 0.0),
                                          ((2e6, 3e6, 4e6, 5e6, 6e6), VALUE_CAP)])
def test_the_lost_count_of_a_removal_is_clipped_to_the_caps(lost_q, want):
    """The runner's lost quantiles past either cap give lost counts at the cap, never below 0 or above VALUE_CAP."""
    assert _removal(True, np.array(lost_q))["lost"] == [want] * 4


def test_a_removal_without_a_lost_head_keeps_the_bases_lost_counts():
    """A shop with baskets and no lost row for the query: the panel base's lost counts, path for path; a shop with no
    baskets has no lost field."""
    assert _removal(True, None)["lost"] == [2.0, 0.0, 5.0, 1.0]
    assert "lost" not in _removal(False, np.array((0.0, 1.0, 2.0, 3.0, 4.0)))


def test_thinning_a_product_whose_mean_is_below_one_unit():
    """keep = 1 - min(1, -delta / mean) with the mean itself, not floored at 1: mean 0.5 and delta -0.5 keep none of
    it; delta -0.25 keeps about half."""
    shop = SimpleNamespace(products=["a", "b"], has_baskets=False, units=lambda p, d, hh: 1)
    base = {"units": [[[1, 0, 0]], [[0, 0, 0]]] * 200}                    # product b: 1 unit on half the paths
    query = {"id": "r", "p": "a", "d": 0, "hours": [0, 1, 2]}
    rng = np.random.default_rng(9)
    gone = S._remove(shop, query, {0: np.array([-0.5])}, None, base, rng)["units"]
    assert sum(p[0][0] for p in gone) == 0
    half = S._remove(shop, query, {0: np.array([-0.25])}, None, base, rng)["units"]
    assert 70 <= sum(p[0][0] for p in half) <= 130


@pytest.mark.parametrize("started", [None, 1])
def test_a_process_where_the_worker_start_has_not_passed_samples_nothing(cases, monkeypatch, started):
    """Never started, or started in another process (a fork's parent): answer() and answer_file() raise, ours."""
    record, panel, req = cases[0]
    monkeypatch.setattr(S, "_started", started)
    for f in (S.answer, S.answer_file):
        with pytest.raises(RuntimeError, match="worker_start\\(\\) has not passed"):
            f(record, panel, req, reply(req, zeros))


def test_a_process_that_has_mapped_code_since_its_start_samples_nothing(cases, monkeypatch):
    """The barrier checked what was mapped at worker_start(); a mapping since (a library loaded) refuses, ours."""
    record, panel, req = cases[0]
    assert S.answer(record, panel, req, reply(req, zeros)) is not None
    later = SAME_MAPPINGS | {("7f0000000000-7f0000001000", "/opt/libnew.so", 8, 1, 9)}
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": later)
    for f in (S.answer, S.answer_file):
        with pytest.raises(I.Refusal, match="mapped executable code since worker_start\\(\\)"):
            f(record, panel, req, reply(req, zeros))
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": SAME_MAPPINGS - SAME_MAPPINGS)
    with pytest.raises(I.Refusal, match="since worker_start"):
        S.answer(record, panel, req, reply(req, zeros))


@pytest.mark.parametrize("void", [False, True])
def test_a_mapping_made_during_the_call_refuses_that_call(cases, monkeypatch, void):
    """A library mapped while a case is sampled (here: on the first draw) refuses that very call, answered or void."""
    record, panel, req = cases[1]
    now = {"set": SAME_MAPPINGS}
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": now["set"])
    later = SAME_MAPPINGS | {("7f0000000000-7f0000001000", "/opt/libnew.so", 8, 1, 9)}
    real_rng, real_outputs = S.query_rng, S.outputs

    def mapping_rng(*a):
        now["set"] = later
        return real_rng(*a)

    def mapping_outputs(*a):
        now["set"] = later
        return None

    if void:
        monkeypatch.setattr(S, "outputs", mapping_outputs)
    else:
        monkeypatch.setattr(S, "query_rng", mapping_rng)
    for f in (S.answer, S.answer_file):
        now["set"] = SAME_MAPPINGS
        with pytest.raises(I.Refusal, match="mapped executable code while it sampled this case"):
            f(record, panel, req, reply(req, zeros))
    monkeypatch.setattr(S, "query_rng", real_rng)
    monkeypatch.setattr(S, "outputs", real_outputs)
    now["set"] = SAME_MAPPINGS
    assert S.answer_file(record, panel, req, reply(req, zeros))



def test_a_mapping_that_goes_away_during_the_call_refuses_that_call(cases, monkeypatch):
    """The recheck after the call asks for the same mappings, not a subset: one unmapped while the case is sampled
    refuses that call too."""
    record, panel, req = cases[1]
    now = {"set": SAME_MAPPINGS}
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": now["set"])
    real_rng = S.query_rng

    def unmapping_rng(*a):
        now["set"] = frozenset()
        return real_rng(*a)

    monkeypatch.setattr(S, "query_rng", unmapping_rng)
    with pytest.raises(I.Refusal, match="mapped executable code while it sampled this case"):
        S.answer(record, panel, req, reply(req, zeros))


def test_a_mapping_made_during_a_call_that_fails_refuses_it_and_is_not_a_feature_error(cases, monkeypatch):
    """The recheck runs on the exception path too: a call that maps a library and then fails in its sampling (ours,
    a FeatureError) raises the barrier's Refusal, with the failure chained under it."""
    record, panel, req = cases[1]
    now = {"set": SAME_MAPPINGS}
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": now["set"])
    later = SAME_MAPPINGS | {("7f0000000000-7f0000001000", "/opt/libnew.so", 8, 1, 9)}

    def mapping_then_failing_rng(*a):
        now["set"] = later
        raise ValueError("a draw failed")

    monkeypatch.setattr(S, "query_rng", mapping_then_failing_rng)
    with pytest.raises(I.Refusal, match="mapped executable code while it sampled this case") as e:
        S.answer(record, panel, req, reply(req, zeros))
    assert isinstance(e.value.__context__, F.FeatureError)
    later = SAME_MAPPINGS                         # the same failure with no mapping: ours, a FeatureError
    now["set"] = SAME_MAPPINGS
    with pytest.raises(F.FeatureError, match="sampling failed"):
        S.answer(record, panel, req, reply(req, zeros))

def test_the_worker_start_records_the_mappings_after_its_checks(monkeypatch, barrier_passes):
    calls = []
    monkeypatch.setattr(I, "check", lambda **_: calls.append("check") or I.LIBC_VERSION)
    monkeypatch.setattr(S, "known_answer", lambda: calls.append("known") or I.LIBC_VERSION)
    monkeypatch.setattr(I, "executable_set", lambda maps="/proc/self/maps": calls.append("maps") or frozenset({1}))
    monkeypatch.setattr(S, "_started", None)
    monkeypatch.setattr(S, "_mapped", None)
    S.worker_start()
    assert calls == ["check", "known", "maps"] and S._mapped == frozenset({1}) and S._started == os.getpid()


def test_a_worker_start_that_fails_leaves_the_process_unable_to_sample(cases, monkeypatch, barrier_passes):
    record, panel, req = cases[0]
    monkeypatch.setattr(S, "_started", None)

    def wrong():
        raise RuntimeError("this machine's draws differ from the known answer")

    with monkeypatch.context() as m:
        m.setattr(S, "known_answer", wrong)
        with pytest.raises(RuntimeError, match="known answer"):
            S.worker_start()
    assert S._started is None
    with pytest.raises(RuntimeError, match="has not passed"):
        S.answer(record, panel, req, reply(req, zeros))
    monkeypatch.setattr(S, "known_answer", lambda: I.LIBC_VERSION)
    S.worker_start()
    assert S._started == os.getpid() and S.answer(record, panel, req, reply(req, zeros)) is not None
