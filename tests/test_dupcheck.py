"""invoera.dupcheck: the duplicate check at submission (signature, distance, scale, verdicts, records, what is shown)."""
import hashlib
import inspect
import json
import logging
import math
import os
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_world as bw  # noqa: E402

from invoera import contract as contracts  # noqa: E402
from invoera import dupcheck as dc  # noqa: E402
from invoera import pay  # noqa: E402
from invoera.answers import answer_bytes, parse_answer_file  # noqa: E402
from invoera.arch import features as F  # noqa: E402
from invoera.arch import image as I  # noqa: E402
from invoera.arch import sample as S  # noqa: E402
from invoera.chain import Standing, identity  # noqa: E402
from invoera.champions import references  # noqa: E402
from invoera.schema import load_case  # noqa: E402
from invoera.scorecheck import panel_answer, panel_seed  # noqa: E402

TOY = Path(__file__).resolve().parents[1] / "invoera" / "schema" / "toy_case_1.json"
SHIPPED = json.loads(contracts.WORLD_PATH.read_text(encoding="utf-8"))
PAYING = ("T2", "T3", "T4")



@pytest.fixture(scope="module", autouse=True)
def worker():
    """This test process stands for a sampling worker whose start passed (the start itself needs the image: it is
    tested in test_arch_sample and test_arch_image). Its mappings stand in as one fixed set."""
    before = S._started, S._mapped, I.executable_set
    I.executable_set = lambda maps="/proc/self/maps": MAPPINGS
    S._started, S._mapped = os.getpid(), MAPPINGS
    yield
    S._started, S._mapped, I.executable_set = before


MAPPINGS = frozenset({("400000-401000", "/usr/bin/python3.12", 8, 1, 7)})

def make_key(i: int) -> str:
    """A valid SS58 address (prefix 42) of the 32-byte key [i] * 32."""
    data = bytes([42]) + bytes([i]) * 32
    raw = data + hashlib.blake2b(b"SS58PRE" + data).digest()[:2]
    alphabet, n, text = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz", int.from_bytes(raw, "big"), ""
    while n:
        n, r = divmod(n, 58)
        text = alphabet[r] + text
    return text


def sha(name) -> str:
    return hashlib.sha256(str(name).encode()).hexdigest()


# -- the divergences: closed-form vectors ---------------------------------------------------------------------------

def test_identical_sample_sets_give_exactly_zero():
    assert dc.cramer2((0, 2), (0, 2)) == 0.0
    rng = random.Random(7)
    for n in (2, 3, 17, 64):
        xs = [rng.gauss(0, 1e3) for _ in range(n)]
        assert dc.cramer2(xs, xs) == 0.0
        vs = [tuple(rng.gauss(0, 5) for _ in range(6)) for _ in range(n)]
        assert dc.energy2(vs, vs) == 0.0 and dc.variogram2(vs, vs) == 0.0
        assert dc._cross(xs, xs) == dc._within(xs) and dc._cross(vs, vs) == dc._within(vs)


def test_the_same_values_reordered_estimate_minus_two_clamped_to_a_copy():
    # X = (0, 2), Y = (2, 0): the cross term over i != j is 0, each within term 2: 1/2 (0 - 2 - 2) = -2.
    assert dc.cramer2((0, 2), (2, 0)) == -2.0
    assert dc.energy2([(0,), (2,)], [(2,), (0,)]) == -2.0
    assert dc.ratio_ppm(-2.0, 1.0) == 0                    # clamped: r = 0, below any copy ratio


def test_point_masses_and_the_brier_and_variogram_vectors():
    assert dc.energy2([(0, 0)] * 5, [(3, 4)] * 5) == 5.0   # 1/2 (2 x 5 - 0 - 0): the halved energy distance
    assert dc.cramer2([1.5] * 3, [4.0] * 3) == 2.5
    assert dc.brier2(Fraction(3, 10), Fraction(1, 10)) == Fraction(1, 25)
    assert dc.brier2(0.75, 0.25) == 0.25
    assert dc.variogram2([(0, 1), (0, 1)], [(0, 4), (0, 4)]) == 1.0          # (1 - 2)^2 / 1
    assert dc.variogram2([(0, 1, 0), (0, 1, 0)], [(0, 4, 0), (0, 4, 0)]) == 2.0   # lags 1, 1 and 2 (0 - 0)


def test_a_set_of_another_size_or_fewer_than_two_is_ours():
    for xs, ys in (((1, 2), (1, 2, 3)), ((1,), (2,))):
        with pytest.raises(dc.VerdictFault) as e:
            dc.cramer2(xs, ys)
        assert e.value.code == "input"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_stops_as_ours(bad, caplog):
    with caplog.at_level(logging.CRITICAL, "invoera.dupcheck"):
        with pytest.raises(dc.VerdictFault) as e:
            dc._Set([1.0, bad])
    assert e.value.code == "nonfinite" and "nonfinite" in caplog.text
    for call in (lambda: dc.scale_of(bad, 0.5, 0.5), lambda: dc.ratio_ppm(bad, 1.0), lambda: dc.ratio_ppm(1.0, bad),
                 lambda: dc._Prob(bad)):
        with pytest.raises(dc.VerdictFault) as e:
            call()
        assert e.value.code == "nonfinite"


def test_a_ratio_that_overflows_is_ours():
    with pytest.raises(dc.VerdictFault) as e:
        dc.ratio_ppm(1e300, 1e-300)
    assert e.value.code == "nonfinite"


# -- the scale: the A.1 vectors -----------------------------------------------------------------------------------

@pytest.mark.parametrize("d, gap, c, scale", [(5, 3, 0.5, 4.0), (5, 4.5, 0.5, 2.5), (2, 0, 0.5, 2.0), (0, 3, 0.5, 0.0)])
def test_the_scale_vectors(d, gap, c, scale):
    assert dc.scale_of(float(d * d), gap, c) == scale


def test_the_scale_clamps_a_negative_estimate_and_the_ratio_is_exact():
    assert dc.scale_of(-0.3, 0.5, 0.5) == 0.0
    assert dc.scale_of(1.0, 0.0, 1.0) == 1.0              # c = 1: never below d(q, I)
    assert dc.ratio_ppm(1.0, 4.0) == 250000               # r = 0.25 exactly
    assert dc.ratio_ppm(1.0, 3.0) == 333333               # floor, never rounded up
    for d2 in (0.0, 1.0, -1.0):                          # a scale of 0 is never used: c x G stands in for it
        with pytest.raises(dc.VerdictFault):
            dc.ratio_ppm(d2, 0.0)


# -- the contract fields --------------------------------------------------------------------------------------------

FIELDS = {"probe_cases": 4, "probe_min_valid": 3, "probe_digest": "ab" * 32, "divergence_version": dc.DIVERGENCE_VERSION,
          "copy_ratio_ppm": 250000, "close_ratio_ppm": 500000,
          "probe_gap": {"T2": "0.5", "T3": "0.5", "T4": "0.5"}, "probe_floor_ppm": 500000,
          "public_refs": {sha("base"): "base", sha("neutral"): "neutral", sha("panel"): "panel:T2-share",
                          sha("kit"): "kit:cwm-gbt/1:mean"}}
TRACKS = {"T1": {"weight_ppm": None, "g_full_micro": None, "strata": None},
          **{t: {"weight_ppm": 300000, "g_full_micro": 35000, "strata": None} for t in PAYING}}


def world(tmp_path, **changes):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({**SHIPPED, "tracks": TRACKS, **FIELDS, **changes}), encoding="utf-8")
    return contracts.load_world(path)


def test_the_shipped_contract_leaves_every_field_null_and_loads():
    c = contracts.load_world()
    assert all(getattr(c, n) is None for n in contracts.PROBE_FIELDS)


def test_the_fields_load_read_only_and_the_digest_covers_them(tmp_path):
    c = world(tmp_path)
    assert c.probe_gap["T3"] == "0.5" and c.public_refs[sha("base")] == "base"
    with pytest.raises(TypeError):
        c.probe_gap["T3"] = "0.1"
    contracts.check_world(c)
    other = world(tmp_path, probe_gap={"T2": "0.5", "T3": "0.25", "T4": "0.5"})
    assert other._digest != c._digest


@pytest.mark.parametrize("changes, message", [
    ({"probe_gap": {"T2": "0.5", "T3": "0.5"}}, "T4 missing"),
    ({"probe_gap": {"T2": "-0.5", "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": "inf", "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": "nan", "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": "0.50", "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": "1e-05", "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": 1, "T3": "0.5", "T4": "0.5"}}, "probe_gap of T2"),
    ({"probe_gap": {"T2": "0.5", "T3": "0.5", "T4": "0.5", "T9": "0.5"}}, "probe_gap must be null or"),
    ({"probe_gap": ["0.5"]}, "probe_gap must be null or"),
    ({"probe_floor_ppm": 0}, "probe_floor_ppm must be"),
    ({"probe_floor_ppm": 1000001}, "probe_floor_ppm must be"),
    ({"copy_ratio_ppm": 0}, "copy_ratio_ppm must be null"),
    ({"close_ratio_ppm": 1000001}, "close_ratio_ppm must be null"),
    ({"copy_ratio_ppm": 500000}, "copy_ratio_ppm must be below close_ratio_ppm"),
    ({"probe_cases": 0}, "probe_cases must be"),
    ({"probe_cases": 4097}, "probe_cases must be"),
    ({"probe_min_valid": 5}, "probe_min_valid must be"),
    ({"probe_min_valid": 0}, "probe_min_valid must be"),
    ({"probe_digest": "AB" * 32}, "probe_digest must be"),
    ({"divergence_version": "cwm div"}, "divergence_version must be"),
    ({"public_refs": {sha("n"): "neutral"}}, "the base model exactly once"),
    ({"public_refs": {sha("a"): "base", sha("b"): "base"}}, "the base model exactly once"),
    ({"public_refs": {sha("a"): "base", sha("b"): "panel:"}}, "public_refs must be null or"),
    ({"public_refs": {sha("a"): "base", sha("b"): "kit:cwm-gbt:1"}}, "public_refs must be null or"),
    ({"public_refs": {"ab": "base"}}, "public_refs must be null or"),
    ({"public_refs": {}}, "public_refs must be null or"),
    ({"public_refs": {sha(i): "base" if i == 0 else f"panel:m{i}" for i in range(65)}}, "public_refs must be null or"),
])
def test_each_field_is_refused_out_of_its_range(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        world(tmp_path, **changes)


@pytest.mark.parametrize("text, ok", [("0.0", False), ("0.5", True), ("1.25", True), ("0.1", True), ("0.30000000000000004", True),
                                      ("0.3000000000000000", False), ("0", False), ("-0.0", False), ("1.0e3", False),
                                      (" 0.5", False), (0.5, False), (None, False)])
def test_a_gap_is_the_shortest_decimal_text_of_its_float(text, ok):
    assert contracts.gap_ok(text) is ok


def test_a_pay_start_needs_every_field(tmp_path):
    problems = contracts.world_problems({**SHIPPED, "first_week": 10})
    assert any("probe_cases" in p and "public_refs" in p and "probe_gap" in p and "probe_floor_ppm" in p
               for p in problems)


# -- the probe digest -----------------------------------------------------------------------------------------------

def panel_of(record):
    seed = panel_seed(record)
    return {m: parse_answer_file(answer_bytes(panel_answer(m, record, seed)), record) for m in F.PANEL_MEMBERS}


def panel_files(record):
    seed = panel_seed(record)
    return {m: answer_bytes(panel_answer(m, record, seed)) for m in F.PANEL_MEMBERS}


@pytest.fixture(scope="module")
def probe():
    """Four probe cases: (records, panels, requests, the probe tuples, I's answers)."""
    recs = [load_case(TOY)] + [bw.make(s)[2] for s in (1, 2, 3)]
    panels = [panel_of(r) for r in recs]
    reqs = [F.request(r, p, with_series=False) for r, p in zip(recs, panels)]
    tuples = [(r.case["case"], q.data, json.dumps(r.case).encode(), panel_files(r)) for r, q in zip(recs, reqs)]
    reference = {r.case["case"]: S.answer_file(r, p, q, reply(q, filler(99))) for r, p, q in zip(recs, panels, reqs)}
    return recs, panels, reqs, tuples, reference


def reply(req, fill):
    return b"".join(np.asarray(fill(h, req.rows[h], F.OUTPUTS[h]), dtype="<f8").reshape(req.rows[h], F.OUTPUTS[h])
                    .tobytes() for h in F.HEAD_NAMES)


def filler(seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return lambda h, n, o: np.sort(rng.normal(size=(n, o)) * 3 * scale + (5 if o == 5 else 0), axis=1)


def test_the_probe_digest_is_pinned(probe):
    *_, tuples, reference = probe
    fixed = [("c1", b"request", b"record", {m: m.encode() for m in F.PANEL_MEMBERS})]
    assert dc.probe_digest(fixed, {"c1": b"answers"}) == \
        "40f9ab5cf7a043b20debb2ea651b04d53224fb731a4a4a6c08482993342749b6"
    assert dc.probe_digest(tuples, reference) == dc.probe_digest(list(tuples), dict(reference))


def test_every_input_moves_the_probe_digest(probe, monkeypatch):
    *_, tuples, reference = probe
    base = dc.probe_digest(tuples, reference)
    cid, req, rec, panel = tuples[1]
    # one base value in one panel answer file (a T2-share path count)
    text = panel[F.T2_BASE].decode()
    i = next(i for i, ch in enumerate(text) if ch.isdigit() and text[i - 1] in "[,")
    bumped = text[:i] + str((int(text[i]) + 1) % 10) + text[i + 1:]
    changes = [
        [tuples[0], (cid, req, rec, {**panel, F.T2_BASE: bumped.encode()}), *tuples[2:]],
        [tuples[0], (cid, req, rec.replace(b'"case"', b'"case" ', 1), panel), *tuples[2:]],
        [tuples[0], (cid, req + b"\0", rec, panel), *tuples[2:]],
        [tuples[1], tuples[0], *tuples[2:]],
    ]
    for changed in changes:
        assert dc.probe_digest(changed, reference) != base
    other = dict(reference)
    other[cid] = other[cid] + b" "
    assert dc.probe_digest(tuples, other) != base
    monkeypatch.setattr(dc, "SAMPLE_FORMAT", "cwm-sample/2")
    assert dc.probe_digest(tuples, reference) != base
    monkeypatch.setattr(dc, "SAMPLE_FORMAT", S.SAMPLE_FORMAT)
    monkeypatch.setattr(dc, "DIVERGENCE_VERSION", "cwm-div/2")
    assert dc.probe_digest(tuples, reference) != base


def test_a_probe_case_without_every_panel_file_or_a_repeated_id_is_ours(probe):
    *_, tuples, reference = probe
    cid, req, rec, panel = tuples[0]
    for cases in ([(cid, req, rec, {k: v for k, v in panel.items() if k != F.T3_BASE})], [tuples[0], tuples[0]], []):
        with pytest.raises(dc.VerdictFault):
            dc.probe_digest(cases, {cid: reference[cid]})
    with pytest.raises(dc.VerdictFault):
        dc.probe_digest(tuples[:1], {})
    with pytest.raises(dc.VerdictFault):
        dc.probe_digest([], {})
    with pytest.raises(dc.VerdictFault):
        dc.probe_digest(tuples[:1], {cid: reference[cid], "extra": b"x"})
    m = {"a": b"1", "b": b"2"}
    assert dc.reference_digest(["a", "b"], m) != dc.reference_digest(["b", "a"], m)


def test_a_probe_record_naming_another_case_or_a_void_reference_is_ours(probe):
    *_, tuples, reference = probe
    (c0, q0, r0, p0), (c1, *_rest) = tuples[0], tuples[1]
    with pytest.raises(dc.VerdictFault, match="names another case"):
        dc.ProbeSet([(c1, q0, r0, p0)], {c1: reference[c0]})
    with pytest.raises(dc.VerdictFault, match="every probe case"):
        dc.ProbeSet(tuples[:2], {c0: reference[c0], c1: b"not an answer"})


# -- the sampler and the signature ----------------------------------------------------------------------------------

def _numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _numbers(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x


def test_the_sampler_gives_finite_values_for_every_finite_reply(probe):
    """A miner cannot stop a verdict: every finite reply gives finite answers (and a non-finite one voids the case)."""
    recs, panels, reqs, *_ = probe
    rng = np.random.default_rng(5)
    extremes = np.array([0.0, -0.0, 1e-308, -1e-308, 5e-324, 1e308, -1e308, np.finfo(float).max,
                         -np.finfo(float).max, 709.8, -745.2, 50.0, -50.0, 5.0, -5.0, 1e5, -1e5])
    for k in range(60):
        for r, p, q in zip(recs, panels, reqs):
            def fill(h, n, o, k=k):
                if k % 3 == 0:
                    return rng.choice(extremes, size=(n, o))
                if k % 3 == 1:
                    return rng.normal(size=(n, o)) * 10.0 ** rng.integers(-300, 300, size=(n, o))
                return np.sort(rng.normal(size=(n, o)) * 1e6, axis=1)
            a = S.answer(r, p, q, reply(q, fill))
            assert a is not None
            assert all(math.isfinite(v) for v in _numbers(a))


def test_identical_replies_give_distance_zero_and_others_do_not(probe):
    recs, panels, reqs, tuples, reference = probe
    probes = dc.ProbeSet(tuples, reference)
    files = lambda seed, scale=1.0: {r.case["case"]: S.answer_file(r, p, q, reply(q, filler(seed, scale)))
                                     for r, p, q in zip(recs, panels, reqs)}
    a, b, c = (dc.AnswerSignature(probes, files(s)) for s in (1, 1, 2))
    assert a.valid == frozenset(probes.ids) and a.digest == b.digest != c.digest
    for t in PAYING:
        assert a.d2(b, t) == 0.0
        assert a.d2(c, t) > 0.0 and a.d2(c, t) == c.d2(a, t)
        assert a.d2(probes.reference, t) > 0.0 and a.spread(probes.reference, t) >= 0.0
    void = files(1)
    void[probes.ids[2]] = None
    v = dc.AnswerSignature(probes, void)
    assert v.valid == frozenset(probes.ids) - {probes.ids[2]}
    assert v.d2(a, "T3") == 0.0 and a.d2(v, "T3") == 0.0   # over the cases both answered only
    bad = files(1)
    cid = probes.ids[1]
    doc = json.loads(bad[cid])
    event = next(x for x in doc["answers"] if "prob" in x)
    event["prob"] = 2.0                                     # one malformed query: the case counts as void
    bad[cid] = json.dumps(doc).encode()
    m = dc.AnswerSignature(probes, bad)
    assert m.valid == frozenset(probes.ids) - {cid}


def test_a_signature_must_cover_exactly_the_probe_cases(probe):
    *_, tuples, reference = probe
    probes = dc.ProbeSet(tuples, reference)
    with pytest.raises(dc.VerdictFault):
        dc.AnswerSignature(probes, {k: v for k, v in reference.items() if k != probes.ids[0]})


def test_a_tiny_change_the_sampler_keeps_is_distance_zero(probe):
    """A rescaled output past the event clip gives byte-identical answers, so the distance is exactly 0."""
    recs, panels, reqs, tuples, reference = probe
    probes = dc.ProbeSet(tuples, reference)
    def files(z):
        def fill(h, n, o):
            out = filler(3)(h, n, o)
            if h == "event":
                out[:] = z
            return out
        return {r.case["case"]: S.answer_file(r, p, q, reply(q, fill)) for r, p, q in zip(recs, panels, reqs)}
    a, b = dc.AnswerSignature(probes, files(60.0)), dc.AnswerSignature(probes, files(900.0))
    assert a.d2(b, "T4") == 0.0


# -- the check, against fakes ---------------------------------------------------------------------------------------

DIM = 40
IDS = ("c0", "c1", "c2", "c3")
G = 0.5


class VecSig:
    """A signature as a point per track: d2 is the squared distance (minus `noise` on each side, so an estimate can be
    below 0), or a value set for one other signature."""

    def __init__(self, vec, valid=IDS, noise=0.0, fixed=None, name=None, se=0.0):
        self.vec = {t: np.asarray(vec[t] if isinstance(vec, dict) else vec, dtype=float) for t in PAYING}
        self.valid, self.noise, self.fixed, self.se = frozenset(valid), noise, fixed or {}, se
        self.digest = sha(("sig", name, tuple(tuple(v) for v in self.vec.values()), tuple(sorted(self.valid))))

    def d2(self, other, track):
        if not self.valid & other.valid:
            return None
        if id(other) in self.fixed:
            return self.fixed[id(other)]
        return float(np.sum((self.vec[track] - other.vec[track]) ** 2)) - self.noise - other.noise

    def spread(self, other, track):
        return self.se


def unit(i):
    v = np.zeros(DIM)
    v[i] = 1.0
    return v


FSTAR = G * unit(0)                     # where honest models gather, at G from the reference I (the origin)


def honest(i, s=1.0):
    return FSTAR + s * unit(i)


class Probes:
    def __init__(self, digest="ab" * 32):
        self.digest, self.ids, self.reference = digest, IDS, VecSig(np.zeros(DIM), name="I")


class Chain:
    """The identity a hotkey's receipt keeps (invoera.chain.identity): each hotkey its own uid, in the order first
    seen, registered at the last block of reg[hotkey] (default [0]) at or before the receipt's. took[hotkey] = k: the
    hotkey took k's uid and registration by a swap; a value that is not an address is given back as it is."""

    def __init__(self):
        self.took, self.reg, self.uids = {}, {}, {}

    def identity(self, hotkey, block):
        key = self.took.get(hotkey, hotkey)
        if not pay._address(key):
            return key
        uid = self.uids.setdefault(key, len(self.uids))
        return identity(Standing(uid, max(b for b in self.reg.get(key, [0]) if b <= block)))


class Store:
    def __init__(self):
        self.data = {}

    def put(self, key, data):
        if key in self.data:
            raise KeyError(key)
        self.data[key] = data

    def items(self):
        return list(self.data.items())


class Sigs:
    def __init__(self):
        self.by = {sha("base"): VecSig(FSTAR + 2.0 * unit(39), name="base"),
                   sha("neutral"): VecSig(FSTAR + 3.0 * unit(38), name="neutral"),
                   sha("panel"): VecSig(FSTAR + 2.5 * unit(37), name="panel"),
                   sha("kit"): VecSig(FSTAR + 1.5 * unit(36), name="kit")}

    def signature(self, s):
        return self.by[s]


class Bench:
    """A check with fakes; add(name, vec) registers a pack's signature, send(...) judges a receipt."""

    def __init__(self, tmp_path, base_miner=None, retained=None, **changes):
        self.contract = world(tmp_path, **changes)
        self.chain, self.sigs, self.store = Chain(), Sigs(), Store()
        self.base_miner, self.retained = base_miner, retained
        self.block = 100
        self.check = self.make()

    def make(self):
        base = None if self.base_miner is None else self.chain.identity(self.base_miner, 0)
        return dc.DuplicateCheck(self.contract, Probes(), chain=self.chain, signatures=self.sigs, store=self.store,
                                 base_miner=base, retained=self.retained)

    def add(self, name, sig):
        self.sigs.by[sha(name)] = sig if isinstance(sig, VecSig) else VecSig(sig, name=name)
        return sha(name)

    def send(self, name, hotkey, binding=True):
        self.block += 1
        return self.check.judge(dc.Receipt(sha(name) if len(str(name)) != 64 else name, hotkey, self.block, 0,
                                           binding))


A, B, C, BASE_MINER, HOTKEY_H = (make_key(i) for i in (1, 2, 3, 4, 5))


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def test_honest_packs_are_new_and_their_scale_is_their_own(bench):
    bench.add("q", honest(1))
    bench.add("p", honest(2))
    q = bench.send("q", A)
    p = bench.send("p", B)
    assert q["kind"] == p["kind"] == "new"
    for t in PAYING:
        assert q["tracks"][t] == {"d_reference": repr(math.sqrt(1.25)), "D": repr(1.0)}
    assert {(x["with"], x["track"], x["r_ppm"]) for x in p["pairs"] if x["with"] == sha("q")} == \
        {(sha("q"), t, math.floor(Fraction(math.sqrt(2.0)) * 10 ** 6)) for t in PAYING}


def test_a_copy_of_another_identity_is_refused_and_names_the_earliest(bench):
    bench.add("q", honest(1))
    bench.add("q2", honest(1) + 0.05 * unit(3))
    bench.add("p", honest(1) + 0.1 * unit(2))
    bench.send("q", A)
    bench.send("q2", A)                                    # A's own near-repeat: a repeat, in R
    p = bench.send("p", B)
    assert (p["kind"], p["of"], p["of_hotkey"]) == ("copy", sha("q"), A)
    assert dc.public_at_submission(p) == {"refused": "copy", "of": A, "text": f"same model as an earlier pack: {A}"}


def test_one_copied_track_refuses_the_whole_pack(bench):
    bench.add("q", honest(1))
    bench.add("p", {"T2": honest(2), "T3": honest(1) + 0.1 * unit(5), "T4": honest(3)})
    bench.send("q", A)
    assert bench.send("p", B)["kind"] == "copy"


def test_the_reordered_vector_estimate_is_a_copy(bench):
    """An estimate of -2 (X = (0, 2), Y = (2, 0)) is clamped to 0: r = 0, copy, never NaN and never new."""
    q = VecSig(honest(1), name="q")
    p = VecSig(honest(9), name="p")
    p.fixed[id(q)] = dc.cramer2((0, 2), (2, 0))
    bench.add("q", q)
    bench.add("p", p)
    bench.send("q", A)
    rec = bench.send("p", B)
    assert rec["kind"] == "copy" and {x["r_ppm"] for x in rec["pairs"] if x["with"] == sha("q")} == {0}
    assert {x["d"] for x in rec["pairs"] if x["with"] == sha("q")} == {"0.0"}


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_writes_nothing_and_the_queue_waits(bench, bad, caplog):
    q = VecSig(honest(1), name="q")
    p = VecSig(honest(2), name="p")
    p.fixed[id(q)] = bad
    bench.add("q", q)
    bench.add("p", p)
    bench.send("q", A)
    before = dict(bench.store.data)
    with caplog.at_level(logging.CRITICAL, "invoera.dupcheck"):
        with pytest.raises(dc.VerdictFault) as e:
            bench.send("p", B)
    assert e.value.code == "nonfinite" and bench.store.data == before and caplog.records
    del p.fixed[id(q)]                                     # our fault fixed: the same receipt is judged then
    rec = bench.check.judge(dc.Receipt(sha("p"), B, bench.block, 0, True))
    assert rec["kind"] == "new"


def test_a_scale_that_is_not_finite_writes_nothing(bench):
    q = VecSig(honest(1), name="q")
    q.fixed[id(bench.check.probes.reference)] = math.nan
    bench.add("q", q)
    with pytest.raises(dc.VerdictFault) as e:
        bench.send("q", A)
    assert e.value.code == "nonfinite" and bench.store.data == {}


def test_a_copy_only_of_a_public_part_is_not_a_copy(bench):
    base = bench.sigs.by[sha("base")].vec["T2"]
    bench.add("q", {"T2": base, "T3": honest(1), "T4": honest(2)})
    bench.add("p", {"T2": base, "T3": honest(3), "T4": honest(4)})
    q = bench.send("q", A)
    assert q["kind"] == "new" and q["public_tracks"] == ["T2"]
    p = bench.send("p", B)
    assert p["kind"] == "new" and p["public_tracks"] == ["T2"]


def test_no_own_work_by_digest_or_by_behaviour_is_refused_with_the_public_name(bench):
    for name, public in (("base", "base"), ("panel", "panel:T2-share"), ("kit", "kit:cwm-gbt/1:mean")):
        rec = bench.send(name, A)
        assert (rec["kind"], rec["of"]) == ("no-own-work", public)
        assert dc.public_at_submission(rec)["refused"] == "no-own-work"
    near = bench.sigs.by[sha("neutral")].vec["T3"] + 0.05 * unit(4)
    bench.add("n", near)
    rec = bench.send("n", B)
    assert (rec["kind"], rec["of"]) == ("no-own-work", "neutral")
    assert dc.public_at_submission(rec) == {"refused": "no-own-work", "of": "neutral",
                                            "text": "no own work beyond neutral"}


def test_the_base_miners_exact_base_digest_is_the_one_exception(tmp_path):
    bench = Bench(tmp_path, base_miner=BASE_MINER)
    assert bench.send("base", BASE_MINER)["kind"] == "new"
    assert bench.send("base", A)["kind"] == "no-own-work"
    bench.add("b2", bench.sigs.by[sha("base")].vec["T2"])
    assert bench.send("b2", BASE_MINER)["kind"] == "no-own-work"   # only the exact digest
    assert bench.check.eligible(sha("base"), lambda s: True) is False


def test_the_base_miners_own_honest_pack_after_the_base_is_new_not_a_repeat(tmp_path):
    """The base pack is in R with no own track (every track public); a later pack of the same identity is never a
    repeat of it, whatever it is close to."""
    bench = Bench(tmp_path, base_miner=BASE_MINER)
    assert bench.send("base", BASE_MINER)["kind"] == "new"
    bench.add("own", honest(1))
    rec = bench.send("own", BASE_MINER)
    assert (rec["kind"], rec["of"]) == ("new", None)


def test_a_restored_pack_is_never_its_own_shadow_reference(bench):
    bench.add("x", honest(1))
    bench.add("s", honest(1) + 0.1 * unit(2))
    bench.send("x", B)
    s = bench.send("s", A)
    restored = bench.check.overturn(*s["receipt"])[0]
    assert restored["shadows"] == [] and restored["receipt"] == s["receipt"]
    assert all(x.get("with") != sha("s") for x in restored["pairs"])


def test_exact_digest_repeat_copy_and_a_new_registration(bench):
    bench.add("q", honest(1))
    bench.send("q", A)
    assert (bench.send("q", B)["kind"], bench.check.records[(bench.block, 0)]["of"]) == ("copy", sha("q"))
    assert bench.send("q", A)["kind"] == "repeat"
    bench.chain.reg[A] = [0, bench.block + 1]               # A registered again: a new miner
    again = bench.send("q", A)
    assert (again["kind"], again["of"], again["identity"]) == ("copy", sha("q"), f"0@{bench.block}")


def test_a_repeat_needs_every_own_track_within_the_copy_ratio(bench):
    bench.add("q", honest(1))
    bench.add("p", {"T2": honest(1), "T3": honest(1) + 0.1 * unit(5), "T4": honest(1) + 0.4 * unit(6)})
    bench.add("r", honest(1) + 0.1 * unit(7))
    bench.send("q", A)
    assert bench.send("p", A)["kind"] == "close"            # T4 at r 0.4: close, not a repeat
    assert (bench.send("r", A)["kind"], dc.public_at_submission(bench.check.records[(bench.block, 0)])) == \
        ("repeat", {"repeat": sha("q")})


def test_close_and_what_is_shown_when(bench):
    bench.add("q", honest(1))
    bench.add("p", honest(1) + 0.4 * unit(2))
    bench.send("q", A)
    p = bench.send("p", B)
    assert (p["kind"], p["close"]) == ("close", [sha("q")])
    assert dc.public_at_submission(p) is None
    assert dc.public_after_settle(p) == {"verdict": "close", "measured_against": [sha("q")]}
    bench.add("n", honest(5))
    assert dc.public_after_settle(bench.send("n", C)) == {"verdict": "new"}


def test_nothing_shown_holds_a_distance_or_a_ratio(bench):
    bench.add("q", honest(1))
    bench.add("p", honest(1) + 0.4 * unit(2))
    bench.add("c", honest(1) + 0.1 * unit(3))
    recs = [bench.send("q", A), bench.send("p", B), bench.send("c", C), bench.send("base", C)]
    for rec in recs:
        for shown in (dc.public_at_submission(rec), dc.public_after_settle(rec)):
            text = json.dumps(shown)
            assert "r_ppm" not in text and "pairs" not in text and "d_reference" not in text and '"D"' not in text
            assert not any(isinstance(v, (int, float)) for v in _numbers(shown))


def test_few_valid_probe_cases_is_never_new_copy_or_repeat(bench):
    bench.add("q", honest(1))
    bench.add("p", VecSig(honest(1), valid=IDS[:2], name="p"))       # a copy of q on 2 cases, under N_min 3
    bench.add("far", VecSig(honest(6), valid=IDS[:1], name="far"))
    bench.send("q", A)
    p = bench.send("p", B)
    assert (p["kind"], p["close"], p["few_valid"]) == ("close", [sha("q")], True)
    far = bench.send("far", C)
    assert far["kind"] == "close" and far["close"] == [sha("q")]   # its nearest, never new


def test_the_same_miners_exact_digest_is_a_repeat_by_digest_even_with_few_valid_cases(bench):
    """Rule 2 decides an exact digest before any distance: of the same miner (here across a hotkey swap) it is a
    repeat even when too few probe cases were answered to compare behaviour; of another miner, a copy."""
    bench.add("p", VecSig(honest(1), valid=IDS[:2], name="p"))
    bench.send("p", A)
    bench.chain.took[HOTKEY_H] = A
    assert (bench.send("p", HOTKEY_H)["kind"], bench.check.records[(bench.block, 0)]["of"]) == ("repeat", sha("p"))
    assert bench.send("p", B)["kind"] == "copy"


def test_a_pair_with_few_common_cases_is_never_a_copy(bench):
    bench.add("q", VecSig(honest(1), valid=IDS[:3], name="q"))
    bench.add("p", VecSig(honest(1) + 0.1 * unit(2), valid=IDS[1:], name="p"))   # 2 in common
    bench.send("q", A)
    p = bench.send("p", B)
    assert p["kind"] == "close" and p["close"] == [sha("q")]


def test_a_binding_that_did_not_verify_is_never_judged_and_never_first(bench):
    bench.add("q", honest(1))
    assert bench.send("q", A, binding=False) is None
    assert bench.store.data == {}
    assert bench.send("q", B)["kind"] == "new"                     # B is first


def test_receipts_are_judged_in_strict_order_and_a_bad_one_is_ours(bench):
    bench.add("q", honest(1))
    bench.send("q", A)
    for rc in (dc.Receipt(sha("q"), B, bench.block, 0, True), dc.Receipt(sha("q"), B, bench.block - 1, 5, True)):
        with pytest.raises(dc.VerdictFault) as e:
            bench.check.judge(rc)
        assert e.value.code == "order"
    bench.chain.took["bob"] = A                             # a hotkey that is no address is refused before the chain
    for rc in (dc.Receipt("x" * 64, B, 999, 0, True), dc.Receipt(sha("q"), "bob", 999, 0, True),
               dc.Receipt(sha("q"), B, -1, 0, True), dc.Receipt(sha("q"), B, 999, 0, 1), (sha("q"), B, 999, 0, True)):
        with pytest.raises(dc.VerdictFault) as e:
            bench.check.judge(rc)
        assert e.value.code == "input"


def test_a_pack_no_longer_retained_is_not_compared(tmp_path):
    gone = set()
    bench = Bench(tmp_path, retained=lambda s, at: s not in gone)
    bench.add("q", honest(1))
    bench.add("p", honest(1) + 0.1 * unit(2))
    bench.send("q", A)
    gone.add(sha("q"))
    assert bench.send("p", B)["kind"] == "new"


def test_d_depends_on_nothing_another_miner_submits(bench):
    """Packs of other identities, before or after q, never change D(q); packs after q never change its record."""
    rng = np.random.default_rng(3)
    bench.add("q", honest(1, 0.7))
    q = bench.send("q", A)
    for k in range(12):
        bench.add(f"x{k}", honest(1, 0.7) + rng.normal(size=DIM) * rng.choice([0.01, 0.3, 2.0]))
        bench.send(f"x{k}", make_key(20 + k))
    assert bench.check.records[tuple(q["receipt"])] == q
    expected = {t: repr(dc.scale_of(0.25 + 0.49, G, 0.5)) for t in PAYING}
    assert {t: q["tracks"][t]["D"] for t in PAYING} == expected


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("k", range(1, 9))
def test_the_decoy_ladder_changes_nothing(tmp_path, k, before):
    """k decoys under other identities, each just outside the close band of the one before, placed before or
    after q. D(q) stays its own, and copies of q at 0.1, 0.05 and 0.02 of D(q) stay copies."""
    bench = Bench(tmp_path)
    q_vec = honest(1)
    scale = dc.scale_of(float(np.sum(q_vec ** 2)), G, 0.5)
    decoys, prev = [], q_vec
    for i in range(k):
        prev = prev + 1.01 * 0.5 * scale * unit(10 + i)    # just outside the close band of the one before
        decoys.append(bench.add(f"d{i}", prev))
    bench.add("q", q_vec)
    order = ([(f"d{i}", make_key(40 + i)) for i in range(k)] + [("q", A)] if before
             else [("q", A)] + [(f"d{i}", make_key(40 + i)) for i in range(k)])
    for name, hk in order:
        rec = bench.send(name, hk)
        if name == "q":
            q_rec = rec
            assert {t: rec["tracks"][t]["D"] for t in PAYING} == {t: repr(scale) for t in PAYING}
    for j, frac in enumerate((0.1, 0.05, 0.02)):
        bench.add(f"c{j}", q_vec + frac * scale * unit(30))
        rec = bench.send(f"c{j}", make_key(60 + j))
        assert rec["kind"] == "copy"
        if not before:
            assert rec["of"] == sha("q")
    if not before:
        assert q_rec["kind"] == "new"


def test_shadow_references_and_their_overturn(bench):
    bench.add("x", honest(1))
    bench.add("s", honest(1) + 0.1 * unit(2))              # A's copy of X: refused
    bench.add("p", honest(1) + 0.55 * unit(2))             # r 0.45 from s, 0.55 from X: close only through s
    bench.send("x", B)
    s = bench.send("s", A)
    assert s["kind"] == "copy"
    p = bench.send("p", A)
    assert (p["kind"], p["close"], p["shadows"]) == ("close", [sha("x")], [s["receipt"]])
    bench.add("o", honest(1) + 0.55 * unit(2) + 0.01 * unit(5))
    o = bench.send("o", C)                                  # another identity: the shadow is not its
    assert o["shadows"] == [] and sha("x") not in o["close"]
    redone = bench.check.overturn(*s["receipt"])
    assert [r["sha"] for r in redone] == [sha("s"), sha("p"), sha("o")]
    restored = redone[0]
    assert (restored["kind"], restored["close"], restored["restored"], restored["overturned"], restored["version"]) \
        == ("close", [sha("x")], True, True, 1)
    assert bench.check.records[tuple(s["receipt"])] is restored
    # p is now measured against s itself, in R from its original receipt, and no shadow is left
    assert (redone[1]["kind"], redone[1]["close"], redone[1]["shadows"], redone[1]["version"]) == \
        ("close", [sha("s")], [], 1)
    assert len(bench.store.data) == 7                       # every version written once, none rewritten
    with pytest.raises(dc.VerdictFault):
        bench.check.overturn(*s["receipt"])
    with pytest.raises(dc.VerdictFault):
        bench.check.overturn(*p["receipt"])


def test_records_round_trip_exactly_and_a_restart_reads_them(bench):
    bench.add("q", honest(1, 0.731))
    bench.add("p", honest(1, 0.731) + 0.37 * unit(2))
    bench.send("q", A)
    p = bench.send("p", B)
    for key, data in bench.store.items():
        rec = json.loads(data)
        assert dc._record_bytes(rec) == data
    again = bench.make()
    assert again.records == bench.check.records and again._last == bench.check._last
    with pytest.raises(dc.VerdictFault):
        again.judge(dc.Receipt(sha("q"), C, *p["receipt"], True))
    # Check re-derives every r from the stored d and D, exactly
    q = bench.check.records[(p["receipt"][0] - 1, 0)]
    for x in p["pairs"]:
        if x["with"] == sha("q"):
            scale = float(q["tracks"][x["track"]]["D"])
            assert math.floor(Fraction(float(x["d"]) / scale) * 10 ** 6) == x["r_ppm"]
    assert p["contract"] == bench.contract._digest and p["probe"] == "ab" * 32


def test_the_store_refusing_a_record_is_ours(bench):
    bench.add("q", honest(1))
    bench.store.put(dc._key(bench.block + 1, 0, 0), b"{}")
    with pytest.raises(dc.VerdictFault) as e:
        bench.send("q", A)
    assert e.value.code == "store"


def test_the_leak_and_d_zero_alerts_never_change_a_verdict(bench, caplog):
    bench.add("leak", FSTAR * 0.2 + 0.05 * unit(3))        # far closer to I than G: out of reach without the data
    bench.add("i", np.zeros(DIM))
    with caplog.at_level(logging.CRITICAL, "invoera.dupcheck"):
        rec = bench.send("leak", A)
        assert "possible leak" in caplog.text and rec["kind"] == "new"
        caplog.clear()
        rec = bench.send("i", B)
        assert "exactly as the reference does" in caplog.text and rec["kind"] == "new"
    assert rec["tracks"]["T3"] == {"d_reference": "0.0", "D": repr(0.5 * 0.5)}     # c x G in place of 0


def test_a_copy_of_a_pack_whose_own_scale_is_zero_is_still_a_copy(bench):
    """D(q) = 0 never means far: q's pairs use c x G (0.25 here), so copies of q are judged copy, a pack far from it
    is not, and nothing stops the queue."""
    bench.add("i", np.zeros(DIM))
    bench.send("i", B)
    for name, vec, kind in (("same", np.zeros(DIM), "copy"), ("near", 0.01 * unit(4), "copy"),
                            ("edge", 0.06 * unit(5), "copy"), ("band", 0.1 * unit(6), "close"),
                            ("far", honest(5), "new")):
        bench.add(name, vec)
        rec = bench.send(name, make_key(80 + len(name)))
        assert rec["kind"] == kind, name
        if kind != "new":
            assert sha("i") in ([rec["of"]] if kind == "copy" else rec["close"])


@pytest.mark.parametrize("changes, code", [
    ({"probe_gap": None}, "contract"), ({"public_refs": None}, "contract"), ({"divergence_version": "cwm-div/9"}, "contract"),
    ({"probe_digest": "cd" * 32}, "digest"), ({"probe_cases": 5}, "contract"),
    ({"tracks": {**TRACKS, **{t: {"weight_ppm": None, "g_full_micro": None, "strata": None} for t in PAYING}},
      "probe_gap": {}}, "contract"),
])
def test_a_check_without_its_constants_or_on_other_probe_files_refuses_to_run(tmp_path, changes, code):
    with pytest.raises(dc.VerdictFault) as e:
        Bench(tmp_path, **changes)
    assert e.value.code == code


# --- one identity across the chain's key swaps and registrations -------------------------------------------------

class Registrations:
    """The check's chain read from a fake chain's uids (holds: [[uid, hotkey, registered, from, last or None], ...]):
    a hotkey's identity is chain.identity of its standing at the receipt's block, as the receipts keep it."""

    def __init__(self, tmp_path, holds):
        from invoera.chain import FakeChain
        self.node = FakeChain(tmp_path / "chain.json")
        self.node.data.update(block=10 ** 6, holds=holds)

    def identity(self, hotkey, block):
        return identity(self.node.standing(hotkey, block))


class FirstReceipts:
    """The pack store's first submitter of each digest, from the check's own records, earliest receipt first."""

    def __init__(self, check):
        self.first = {}
        for at, rec in sorted(check.records.items()):
            self.first.setdefault(rec["sha"], rec)

    def first_identity(self, s):
        return self.first[s]["identity"]


def lives(tmp_path, holds, sent):
    """Judge `sent` [(block, pack, hotkey)] in order on the chain `holds`: the bench, and each (kind, of)."""
    bench = Bench(tmp_path)
    bench.chain = Registrations(tmp_path, holds)
    bench.check = bench.make()
    bench.add("q", honest(1))
    bench.add("p", honest(2))
    found = []
    for block, name, hotkey in sent:
        bench.block = block - 1
        rec = bench.send(name, hotkey)
        found.append((rec["kind"], None if rec["of"] is None else [k for k in "pq" if sha(k) == rec["of"]][0]))
    return bench, found


def copies_of(bench, tested):
    """champions.copies for tested {hotkey: (pack, its receipt block)}, each hotkey's identity read at its receipt."""
    from invoera import champions
    return champions.copies({h: sha(n) for h, (n, _) in tested.items()}, packs=FirstReceipts(bench.check),
                            identities={h: bench.chain.identity(h, b) for h, (_, b) in tested.items()})


def test_a_root_key_registered_again_and_swapped_on_is_another_miner_than_its_first_successor(tmp_path):
    """A swaps to B (uid 0); A registers again (uid 5, block 103) and swaps to D. B and D are different miners: a
    copy between them is a copy, and each one's repeat of its own line is a repeat."""
    D = make_key(6)
    holds = [[0, A, 0, 0, 101], [0, B, 0, 102, None], [5, A, 103, 103, 104], [5, D, 103, 105, None]]
    bench, found = lives(tmp_path, holds, [(101, "q", A), (102, "q", B), (103, "q", A), (104, "p", A),
                                           (105, "p", D), (106, "q", D), (107, "p", B)])
    assert found == [("new", None), ("repeat", "q"), ("copy", "q"), ("new", None), ("repeat", "p"), ("copy", "q"),
                     ("copy", "p")]
    assert copies_of(bench, {B: ("p", 107), D: ("q", 106)}) == sorted([B, D])
    assert copies_of(bench, {B: ("q", 102), D: ("p", 105)}) == []


def test_a_swap_destination_registered_again_is_another_miner(tmp_path):
    """A swaps to B, B to C (uid 0); B registers again on uid 6: its copy of C's pack is a copy, C's is a repeat."""
    holds = [[0, A, 0, 0, 101], [0, B, 0, 102, 102], [0, C, 0, 103, None], [6, B, 104, 104, None]]
    bench, found = lives(tmp_path, holds, [(101, "q", A), (102, "q", B), (103, "q", C), (104, "q", B),
                                           (105, "q", C)])
    assert found == [("new", None), ("repeat", "q"), ("repeat", "q"), ("copy", "q"), ("repeat", "q")]
    assert copies_of(bench, {B: ("q", 104), C: ("q", 105)}) == [B]


def test_a_released_root_key_registered_by_another_coldkey_copies_when_it_sends_its_old_miners_model(tmp_path):
    """A swaps to B; A is released and registered by a stranger (uid 7, block 104). A copy of B's model sent from A
    is a copy (refused at submission, zero in the tested file), whoever owns the key."""
    holds = [[0, A, 0, 0, 101], [0, B, 0, 102, None], [7, A, 104, 104, None]]
    bench, found = lives(tmp_path, holds, [(101, "q", A), (102, "p", B), (104, "p", A), (105, "q", A)])
    assert found == [("new", None), ("new", None), ("copy", "p"), ("copy", "q")]
    assert copies_of(bench, {A: ("p", 104), B: ("p", 102)}) == [A]


def test_an_honest_swap_keeps_one_miner_and_a_registration_again_starts_another(tmp_path):
    """A swaps to B: B's resubmission of A's pack is a repeat, never a copy. B, deregistered and registered again on
    the same uid, is a new miner: its old pack is then a copy."""
    holds = [[0, A, 0, 0, 101], [0, B, 0, 102, 103], [0, B, 104, 104, None]]
    bench, found = lives(tmp_path, holds, [(101, "q", A), (102, "q", B), (104, "q", B)])
    assert found == [("new", None), ("repeat", "q"), ("copy", "q")]
    assert copies_of(bench, {B: ("q", 102)}) == [] and copies_of(bench, {B: ("q", 104)}) == [B]


def test_the_closeness_view_is_what_champions_reads(bench):
    bench.add("q", honest(1))
    bench.add("p", honest(1) + 0.4 * unit(2))
    bench.add("g", {"T2": bench.sigs.by[sha("base")].vec["T2"], "T3": honest(7), "T4": honest(8)})
    bench.send("q", A)
    bench.send("p", B)
    bench.send("g", C)
    bench.add("cp", honest(1) + 0.05 * unit(9))
    assert bench.send("cp", C)["kind"] == "copy"
    bench.send("base", C)
    view = bench.check.closeness(lambda s: s != sha("g"))
    assert view.close(sha("p")) == [sha("q")] and view.close(sha("q")) == [] and view.close(sha("base")) == []
    assert view.eligible(sha("q")) and view.eligible(sha("p"))
    assert not view.eligible(sha("g")) and not view.eligible(sha("base")) and not view.eligible(sha("none"))
    assert not view.eligible(sha("cp")) and view.close(sha("cp")) == []

    class Packs:
        def first_submitter(self, s):
            return {sha("q"): A, sha("p"): B}[s]

        def first_identity(self, s):
            return {sha("q"): bench.chain.identity(A, 101), sha("p"): bench.chain.identity(B, 102)}[s]

        def receipt(self, s):
            return {sha("q"): (101, 0), sha("p"): (102, 0)}[s]

        def verify(self, s):
            return True

    class Ranks:
        def rank_input(self, s):
            return (0, 1)

    refs, *_ = references({B: sha("p")}, 2, packs=Packs(), near=view, ranks=Ranks(),
                          identities={B: bench.chain.identity(B, 102)})
    assert refs[B][1:] == [sha("q")]


def test_the_kit_seed_is_secret_per_run_and_the_kit_never_commits_a_public_model(tmp_path):
    assert inspect.signature(dc.kit_seed).parameters == {}
    seeds = {dc.kit_seed() for _ in range(64)}
    assert len(seeds) == 64 and all(0 <= s < 2 ** 128 for s in seeds)
    c = world(tmp_path)
    assert dc.kit_may_commit(c, sha("own")) is True
    assert not any(dc.kit_may_commit(c, s) for s in FIELDS["public_refs"])
    assert dc.kit_may_commit(contracts.load_world(), sha("base")) is True     # no public models listed yet


def _scaled_rows(matrix, scales):
    return [[v / s for v in row] for row, s in zip(matrix, scales)]


def test_the_track_distance_is_the_scores_own_divergence_recomputed_apart(probe):
    """d_t^2 recomputed here from the answer files with the plain divergences: T4 (state loss per product over
    LOSS_DAYS x its daily scale, events by Brier, half and half) and T2 (the scaled block's energy distance plus the
    variogram term along each row, and the lost visits over p's daily scale, half and half)."""
    from invoera import scores
    from invoera.answers import entries_for
    from invoera.schema import LOSS_DAYS, others
    recs, panels, reqs, tuples, reference = probe
    monkey = pytest.MonkeyPatch()
    monkey.setitem(scores.LAMBDA_VS, "remove", 3.0)       # the variogram weight is read, not assumed 1
    probes = dc.ProbeSet(tuples, reference)
    files = {s: {r.case["case"]: S.answer_file(r, p, q, reply(q, filler(s))) for r, p, q in zip(recs, panels, reqs)}
             for s in (11, 12)}
    a, b = (dc.AnswerSignature(probes, files[s]) for s in (11, 12))
    parts = {"loss": [], "event": [], "units": [], "lost": []}
    for r in recs:
        cid = r.case["case"]
        ea, eb = (entries_for(parse_answer_file(files[s][cid], r), r) for s in (11, 12))
        for q in r.queries:
            x, y = ea[q["id"]], eb[q["id"]]
            if q["scenario"] == "state_loss":
                parts["loss"].append(math.fsum(
                    dc.cramer2([row[i] / (LOSS_DAYS * scores.daily_scale(r, p)) for row in x["loss"]],
                               [row[i] / (LOSS_DAYS * scores.daily_scale(r, p)) for row in y["loss"]])
                    for i, p in enumerate(r.products)))
            elif q["scenario"] == "event":
                parts["event"].append(dc.brier2(x, y))
            elif q["scenario"] == "remove":
                sc = [scores.scale(r, o) for o in others(r, q["p"])]
                ma, mb = ([_scaled_rows(m, sc) for m in z["units"]] for z in (x, y))
                flat = lambda ms: [tuple(v for row in m for v in row) for m in ms]
                vs = math.fsum(dc.variogram2([m[k] for m in ma], [m[k] for m in mb]) for k in range(len(ma[0])))
                parts["units"].append(dc.energy2(flat(ma), flat(mb)) + scores.LAMBDA_VS["remove"] * vs)
                if r.has_baskets:
                    d = scores.daily_scale(r, q["p"])
                    parts["lost"].append(dc.cramer2([v / d for v in x["lost"]], [v / d for v in y["lost"]]))
    mean = {k: sum(v) / len(v) for k, v in parts.items()}
    assert a.d2(b, "T4") == pytest.approx(0.5 * mean["loss"] + 0.5 * mean["event"], rel=1e-12)
    assert a.d2(b, "T2") == pytest.approx(0.5 * mean["units"] + 0.5 * mean["lost"], rel=1e-12)
    assert a.d2(b, "T3") > 0.0
    assert mean["loss"] > 0 and mean["event"] > 0 and mean["units"] > 0 and mean["lost"] > 0
    # without baskets the lost part is absent and units carry the whole track
    plain = dc.ProbeSet(tuples[1:], {k: v for k, v in reference.items() if k != recs[0].case["case"]})
    pa, pb = (dc.AnswerSignature(plain, {k: v for k, v in files[s].items() if k != recs[0].case["case"]})
              for s in (11, 12))
    units = [u for u in parts["units"][1:]]
    assert pa.d2(pb, "T2") == pytest.approx(sum(units) / len(units), rel=1e-12)
    monkey.undo()


def test_the_track_distance_is_pinned(probe):
    recs, panels, reqs, tuples, reference = probe
    probes = dc.ProbeSet(tuples, reference)
    a, b = (dc.AnswerSignature(probes, {r.case["case"]: S.answer_file(r, p, q, reply(q, filler(s)))
                                        for r, p, q in zip(recs, panels, reqs)}) for s in (11, 12))
    got = {t: a.d2(b, t) for t in PAYING} | {"spread": a.spread(probes.reference, "T3")}
    assert got == PINNED_D2


def test_honest_packs_raise_no_alert(bench, caplog):
    bench.add("q", honest(1))
    with caplog.at_level(logging.CRITICAL, "invoera.dupcheck"):
        bench.send("q", A)
    assert caplog.records == []


PINNED_D2 = {"T2": 21.626457394726874, "T3": 424.89237694219116, "T4": 0.03127891171351213,
             "spread": 155.68448010184167}   # filler(11) against filler(12), events on the 6-decimal grid: a pin


def test_a_value_that_is_not_a_number_and_a_set_too_small_or_unequal_are_ours():
    for x in (None, "1", True, 1j):
        with pytest.raises(dc.VerdictFault):
            dc._finite(x, "x")
    with pytest.raises(dc.VerdictFault) as e:
        dc._Set([1.0])
    assert e.value.code == "input"
    with pytest.raises(dc.VerdictFault) as e:
        dc._Set([1.0, 2.0]).div(dc._Set([1.0, 2.0, 3.0]))
    assert e.value.code == "input"


def test_the_leak_alert_needs_d_squared_below_g_squared_by_its_spread(bench, caplog):
    # G^2 = 0.25: d^2 0.3 (between G^2 and G) raises nothing; d^2 0.16 with a spread 0.04 x 3 = 0.12 still does
    # not (0.28); with no spread it does.
    bench.add("mid", math.sqrt(0.3) * unit(0))
    bench.add("wide", VecSig(0.4 * unit(0), se=0.04, name="wide"))
    bench.add("tight", VecSig(0.4 * unit(0) + 0.001 * unit(7), name="tight"))
    with caplog.at_level(logging.CRITICAL, "invoera.dupcheck"):
        bench.send("mid", A)
        bench.send("wide", B)
        assert caplog.records == []
        bench.send("tight", C)
        assert "possible leak" in caplog.text


def test_a_spread_that_is_not_finite_is_ours(bench):
    bench.add("q", VecSig(honest(1), se=math.nan, name="q"))
    with pytest.raises(dc.VerdictFault) as e:
        bench.send("q", A)
    assert e.value.code == "nonfinite" and bench.store.data == {}


def test_no_own_work_names_the_nearest_public_model_and_the_copy_ratio_is_strict(bench):
    base, kit = bench.sigs.by[sha("base")].vec["T2"], bench.sigs.by[sha("kit")].vec["T2"]
    bench.add("between", base + 0.2 * (kit - base) / np.linalg.norm(kit - base))   # r 0.1 from base, far from kit
    rec = bench.send("between", A)
    assert (rec["kind"], rec["of"]) == ("no-own-work", "base")
    bench.add("kitish", kit + 0.1 * unit(5))
    assert bench.send("kitish", A)["of"] == "kit:cwm-gbt/1:mean"
    # D(base) = 2 exactly (e 4.25, G 0.5): at 0.5 from it, r is 0.25 = the copy ratio, which is not below it
    bench.add("edge", base + 0.5 * unit(6))
    rec = bench.send("edge", B)
    assert {x["r_ppm"] for x in rec["pairs"] if x["with"] == "base"} == {250000}
    assert (rec["kind"], rec["public_tracks"]) == ("new", [])


def test_a_pack_with_few_answered_cases_near_a_public_model_is_close_not_refused(bench):
    bench.add("q", honest(1))
    bench.send("q", A)
    bench.add("p", VecSig(bench.sigs.by[sha("base")].vec["T2"], valid=IDS[:2], name="p"))
    rec = bench.send("p", B)
    assert rec["kind"] == "close" and rec["few_valid"]


def test_the_first_pack_with_few_answered_cases_is_close_to_nothing_never_new(bench):
    bench.add("p", VecSig(honest(1), valid=IDS[:1], name="p"))
    rec = bench.send("p", A)
    assert (rec["kind"], rec["close"]) == ("close", [])


def test_a_bad_identity_from_the_chain_is_ours(bench):
    bench.add("q", honest(1))
    bench.chain.took[A] = "not-an-address"
    with pytest.raises(dc.VerdictFault) as e:
        bench.send("q", A)
    assert e.value.code == "input"


def test_a_repeat_needs_enough_common_cases_and_a_new_registration_copies(bench):
    bench.add("q", VecSig(honest(1), valid=IDS[:3], name="q"))
    bench.add("p", VecSig(honest(1) + 0.05 * unit(2), valid=IDS[1:], name="p"))   # 2 cases in common
    bench.send("q", A)
    assert bench.send("p", A)["kind"] == "close"
    bench.add("r", honest(1) + 0.05 * unit(3))
    bench.chain.reg[A] = [0, bench.block + 1]
    rec = bench.send("r", A)                                # a near-copy of its pack from an earlier registration
    assert (rec["kind"], rec["of"]) == ("copy", sha("q"))


def test_a_copy_needs_exactly_the_least_common_cases(bench):
    bench.add("q", VecSig(honest(1), valid=IDS[:3], name="q"))
    bench.add("p", VecSig(honest(1) + 0.05 * unit(2), valid=IDS[:3], name="p"))    # 3 in common = N_min
    bench.send("q", A)
    assert bench.send("p", B)["kind"] == "copy"


def test_close_on_one_track_is_enough(bench):
    bench.add("q", honest(1))
    bench.add("p", {"T2": honest(2), "T3": honest(1) + 0.4 * unit(5), "T4": honest(3)})
    bench.send("q", A)
    assert bench.send("p", B)["close"] == [sha("q")]


def test_an_exact_resubmission_from_a_new_registration_is_a_copy_and_from_a_swap_a_repeat(bench):
    """A swaps to H (the same uid and registration): H sending A's pack again is a repeat. A, registered again, is a
    new miner: its own old pack from it is a copy, refused."""
    bench.add("q", honest(1))
    bench.send("q", A)
    bench.chain.took[HOTKEY_H] = A
    assert (bench.send("q", HOTKEY_H)["kind"], bench.check.records[(bench.block, 0)]["of"]) == ("repeat", sha("q"))
    bench.chain.reg[A] = [0, bench.block + 1]
    rec = bench.send("q", A)
    assert (rec["kind"], rec["of"], rec["of_hotkey"]) == ("copy", sha("q"), A)


def test_a_shadow_is_only_its_own_identitys_and_names_only_a_pack_still_in_r(tmp_path):
    gone = set()
    bench = Bench(tmp_path, retained=lambda s, at: s not in gone)
    bench.add("x", honest(1))
    bench.add("s", honest(1) + 0.1 * unit(2))
    bench.add("o", honest(1) + 0.55 * unit(2))
    bench.send("x", B)
    bench.send("s", A)
    o = bench.send("o", C)                                  # near A's refused copy, but C's own: no shadow
    assert (o["kind"], o["shadows"]) == ("new", [])
    gone.add(sha("x"))
    bench.add("p2", honest(1) + 0.1 * unit(2) + 0.3 * unit(11))
    p = bench.send("p2", A)                                 # through its shadow, but X is no longer in R
    assert p["shadows"] and sha("x") not in p["close"]


def test_a_paying_track_without_a_probe_query_refuses_to_run(tmp_path, monkeypatch):
    class Blind(VecSig):
        def d2(self, other, track):
            return None if track == "T3" else super().d2(other, track)
    monkeypatch.setattr(sys.modules[__name__], "Probes", type("P", (), {
        "__init__": lambda self: setattr(self, "digest", "ab" * 32) or setattr(self, "ids", IDS)
        or setattr(self, "reference", Blind(np.zeros(DIM), name="I"))}))
    with pytest.raises(dc.VerdictFault) as e:
        Bench(tmp_path)
    assert e.value.code == "contract"


def test_public_refs_name_each_model_once(tmp_path):
    with pytest.raises(ValueError, match="each public model once"):
        world(tmp_path, public_refs={sha("a"): "base", sha("b"): "neutral", sha("c"): "neutral"})


def test_no_own_work_names_the_nearest_of_two_public_models_within_the_ratio(tmp_path):
    refs = {**FIELDS["public_refs"], sha("twin"): "panel:twin"}
    bench = Bench(tmp_path, public_refs=refs)
    base = bench.sigs.by[sha("base")].vec["T2"]
    bench.sigs.by[sha("twin")] = VecSig(base + 0.3 * unit(35), name="twin")
    bench.add("p", base + 0.05 * unit(35))                  # r 0.025 from base, about 0.12 from the twin
    rec = bench.send("p", A)
    assert (rec["kind"], rec["of"]) == ("no-own-work", "base")


def test_an_overturned_copy_is_restored_at_its_original_receipt_and_later_verdicts_are_run_again(bench):
    bench.add("x", honest(1))
    bench.add("s", honest(1) + 0.2 * unit(2))              # r 0.2 from x: refused as a copy (our error, say)
    bench.add("c", honest(1) + 0.2 * unit(2) + 0.2 * unit(5))   # r 0.28 from x, 0.196 from s
    bench.add("n", honest(9))
    bench.send("x", B)
    s = bench.send("s", A)
    c = bench.send("c", C)
    n = bench.send("n", make_key(30))
    assert (s["kind"], c["kind"], c["close"], n["kind"]) == ("copy", "close", [sha("x")], "new")
    redone = bench.check.overturn(*s["receipt"])
    assert [r["receipt"] for r in redone] == [s["receipt"], c["receipt"], n["receipt"]]
    assert redone[0]["kind"] in dc.ACCEPTED and redone[0]["restored"] is True
    assert (redone[1]["kind"], redone[1]["of"], redone[1]["of_hotkey"]) == ("copy", sha("s"), A)   # as if s had passed
    assert redone[2]["kind"] == "new" and redone[2]["version"] == 1
    assert bench.check.close(sha("s")) == [sha("x")] and bench.check.eligible(sha("s"), lambda x: True)
    # a restart reads the restored state
    again = bench.make()
    assert again.records == bench.check.records
    bench.add("later", honest(1) + 0.2 * unit(2) + 0.2 * unit(7))      # a copy of s only, s now in R
    assert (bench.send("later", make_key(31))["of"]) == sha("s")


def test_an_overturned_no_own_work_refusal_is_restored_and_stays_restored_when_run_again(bench):
    bench.add("x", honest(1))
    bench.add("s", honest(1) + 0.1 * unit(2))
    bench.send("x", B)
    s = bench.send("s", C)
    near = bench.sigs.by[sha("neutral")].vec["T3"] + 0.05 * unit(4)
    bench.add("n", near)
    n = bench.send("n", A)                                  # after s: run again when s is restored
    assert n["kind"] == "no-own-work"
    first = bench.check.overturn(*n["receipt"])
    assert first[0]["kind"] in dc.ACCEPTED and first[0]["restored"]
    bench.check.overturn(*s["receipt"])                    # n is run again here: it stays restored
    assert bench.check.records[tuple(n["receipt"])]["restored"] is True
    assert bench.check.records[tuple(n["receipt"])]["kind"] in dc.ACCEPTED
    with pytest.raises(dc.VerdictFault):
        bench.check.overturn(*n["receipt"])


def test_a_restored_public_digest_or_exact_copy_is_not_refused_again(bench):
    k = bench.send("kit", A)
    assert k["kind"] == "no-own-work"
    assert bench.check.overturn(*k["receipt"])[0]["kind"] in dc.ACCEPTED
    bench.add("x", honest(1))
    bench.send("x", B)
    c = bench.send("x", C)                                  # the same digest from another identity
    assert c["kind"] == "copy"
    restored = bench.check.overturn(*c["receipt"])[0]
    assert restored["kind"] in dc.ACCEPTED and restored["restored"]


def test_only_a_copy_refusal_is_a_shadow_reference(bench):
    """An accepted pack of one's own that names another (a repeat names the pack it repeats) is no shadow: a later pack
    close to the repeat is measured against the repeat, not, through it, against the pack it repeats."""
    bench.add("q", honest(1))
    bench.add("r", honest(1) + 0.2 * unit(2))              # A's repeat of q (r 0.2)
    bench.add("p", honest(1) + 0.65 * unit(2))             # r 0.44 from the repeat, 0.65 from q
    bench.send("q", A)
    assert bench.send("r", A)["kind"] == "repeat"
    p = bench.send("p", A)
    assert (p["kind"], p["close"], p["shadows"]) == ("close", [sha("r")], [])
