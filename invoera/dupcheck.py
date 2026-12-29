"""The duplicate check at submission: whether a pack is the same model as an earlier one, decided offline, in receipt
order, before the pack is examined.

The signature. Each pack is run on a fixed, secret probe set (cases like an exam's, never published), and our sampler
(invoera.arch.sample) turns its replies into answer files with the same random numbers for every pack. The signature
is those answer files. Two packs whose replies the sampler treats alike give byte-identical answers, so a change the
sampler throws away (a rescaled output past a clip, a value on a row with no base units) changes nothing here.

The distance, per paying track t, in answer space. For each probe query the divergence of the very score that pays
it, on the values the score reads, scaled as the score scales them:
  single quantity (fair CRPS)   the Cramer distance 1/2 (2 E|X - Y| - E|X - X'| - E|Y - Y'|) of the two sample sets
  path (fair energy score)      the energy distance, the same formula on the path vectors, plus the variogram score's
                                weight times sum_{i<j} (E|X_i - X_j|^(1/2) - E|Y_i - Y_j|^(1/2))^2 / (j - i)
  probability (Brier, log)      (p - q)^2
Every expectation over two sample sets averages over the pairs i != j only (the two sets always have the same size
n), each sum is taken with math.fsum and divided by n(n - 1): identical sets give exactly 0, and the common random
numbers of sample i of both sets do not pull the cross term down. d_t^2(a, b) is the mean divergence of each part of
the track over the probe cases both packs answered, weighted as the track weighs its parts. The estimate can be below
0 at a near-copy: d = sqrt(max(d^2, 0)), so "not distinguishable at this sample size" is distance 0.

The scale. The probe set holds our own reference answers I to the same probe cases (private, held with it). A pack
q's scale is
  D_t(q) = sqrt(max(e - G_t^2, c^2 e, 0)),  e = max(d_t(q, I)^2, 0),
with G_t (probe_gap, a scale constant per paying track that the subnet owner measures for each contract version) and
c (probe_floor_ppm) contract constants. D depends on q's own signature and the contract only: nothing another miner
submits enters it, so no number of packs or identities moves it. A pair's ratio is r_t(p, q) = d_t(p, q) / D_t(q), q always the earlier pack,
kept as r_ppm = floor(r x 10^6) exactly, and compared with the contract's copy_ratio_ppm and close_ratio_ppm. When
the formula gives D_t(q) = 0 (q answers exactly as I does, out of reach without leaked data) a critical alert goes to
the operator and q's pairs use c x G_t instead: a copy of q is still a copy, and nothing stops the queue.

Any value that is not finite (a sample, a d^2, a D or an r) stops the verdict as our fault (VerdictFault "nonfinite",
a critical alert): no record is written and the receipt queue waits. The sampler gives finite values for every finite
reply, and a reply that is not finite voids its probe case, so no miner can cause it.

The verdicts, first match wins, for a pack p received from a hotkey of identity i (the miner its hotkey's registration
at the receipt block makes, invoera.chain.identity: a hotkey swap keeps it, any new registration is a new miner):
  0. the base-model miner's identity committing exactly the base model's digest: new;
  1. no-own-work(name): p's digest is a public model's (contract public_refs: the base model, the neutral pack, the
     baseline panel's members, the kit's reference models and their seed mean), or on every paying track p is within
     the copy ratio of some public model. Refused, never examined;
  2. an exact digest of an earlier pack in R: of another identity, copy(of); of i, repeat(of);
  3. copy(of): some pack q in R of another identity and a paying track where q's part is not public, with at least
     probe_min_valid probe cases both answered, and r_t(p, q) below the copy ratio. of is the earliest such q. One
     track is enough. Refused;
  4. repeat(of): i's own pack q within the copy ratio on every track where q has own
     work;
  5. close(list): every q in R within the close ratio on some paying track where q's part is not public. i's own
     standing copy refusals are shadow references: when p is within the close ratio of one, the pack that refusal
     named joins the list. A pack with fewer than probe_min_valid answered probe cases is never new, never a copy and
     never a repeat: it is close to what it is close to, or to its nearest pack in R;
  6. new.
R is every earlier receipt whose binding verified, judged new, close or repeat, and still retained. A pack whose
binding did not verify is never judged and never enters R. A refusal later overturned (our error) is restored as if
it had passed at its original receipt, and every verdict received after it is judged again. Every verdict is written
once, as a record holding every d, r, D and d(q, I) it read, so it can be checked again exactly.

What is public: at submission only refusals ("same model as an earlier pack: <hotkey or public name>") and a repeat
to its own hotkey; close or new only after the week settles, the close list only in the settled week record; r, d
and D never.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Mapping, Protocol, Sequence

from invoera import pay
from invoera.answers import entries_for, parse_answer_file
from invoera.arch.features import PANEL_MEMBERS
from invoera.arch.sample import SAMPLE_FORMAT
from invoera.identity import is_identity
from invoera.contract import PPM, WorldContract, check_world
from invoera.safetext import safe_text
from invoera.schema import LOSS_DAYS, Record, check_case, others
from invoera import scores

__all__ = ["DIVERGENCE_VERSION", "RECORD_FORMAT", "FAULT_CODES", "KINDS", "REFUSED", "ACCEPTED", "PARTS",
           "VerdictFault", "Receipt", "Signature", "Signatures", "Chain", "RecordStore", "ProbeSet", "AnswerSignature",
           "cramer2", "energy2", "variogram2", "brier2", "scale_of", "ratio_ppm", "probe_digest", "reference_digest",
           "DuplicateCheck", "Verdicts", "public_at_submission", "public_after_settle", "kit_seed", "kit_may_commit"]

log = logging.getLogger("invoera.dupcheck")

DIVERGENCE_VERSION = "cwm-div/1"
RECORD_FORMAT = "cwm-verdict/2"
FAULT_CODES = ("nonfinite", "digest", "contract", "input", "order", "store")
KINDS = ("new", "close", "repeat", "copy", "no-own-work")
REFUSED = ("copy", "no-own-work")
ACCEPTED = ("new", "close", "repeat")
LEAK_Z = 3          # d(q, I)^2 this many standard errors below G^2: a critical alert to the operator, never a verdict
_W = scores.WEIGHTS
# Each paying track's parts and weights: the track score's own; T4's event parts (Brier and log) share one divergence.
PARTS = {"T2": {"units": float(_W["T2"]["units"]), "lost": float(_W["T2"]["lost"])},
         "T3": {p: float(_W["T3"][p]) for p in ("units", "revenue", "cost")},
         "T4": {"loss": float(_W["T4"]["loss"]), "event": float(_W["T4"]["brier"] + _W["T4"]["log"])}}
_DIGEST = re.compile(r"[0-9a-f]{64}")


class VerdictFault(RuntimeError):
    """Ours, never the miner's: a value that is not finite, probe files that do not give the contract's digest, a
    contract without the check's constants, wiring that hands over something else than it should, receipts out of
    order, or a store that refuses a record. Nothing is written; the receipt queue waits. Logged as critical."""

    def __init__(self, code: str, detail: str):
        if code not in FAULT_CODES:
            raise ValueError(f"a verdict fault's code is one of {FAULT_CODES}")
        super().__init__(f"duplicate check: {code}: {safe_text(detail, 200)}")
        self.code = code
        log.critical("%s", self)


def _finite(x, what: str) -> float:
    if type(x) not in (int, float) or not math.isfinite(x):
        raise VerdictFault("nonfinite", f"{what} is not a finite number")
    return float(x)


# -- the divergences ------------------------------------------------------------------------------------------------

def _diff(a, b) -> float:
    return math.dist(a, b) if type(a) is tuple else abs(a - b)


def _within(xs) -> float:
    """E|X - X'| over i != j: twice the sum over i < j (each pair's distance is symmetric, so this is exactly the
    fsum over the ordered pairs), divided by n(n - 1)."""
    n = len(xs)
    return 2 * math.fsum(_diff(xs[i], xs[j]) for i in range(n) for j in range(i + 1, n)) / (n * (n - 1))


def _cross(xs, ys) -> float:
    n = len(xs)
    return math.fsum(_diff(x, ys[j]) for i, x in enumerate(xs) for j in range(n) if i != j) / (n * (n - 1))


def _sizes(xs, ys) -> None:
    if len(xs) != len(ys) or len(xs) < 2:
        raise VerdictFault("input", "two sample sets of one query must have the same size, at least 2")


def cramer2(xs: Sequence[float], ys: Sequence[float]) -> float:
    """The estimate of the Cramer distance between two sets of n >= 2 numbers: 1/2 (2 E|X - Y| - E|X - X'| -
    E|Y - Y'|), each over the pairs i != j. Below 0 at a near-copy (clamped where it is used)."""
    xs, ys = list(xs), list(ys)
    _sizes(xs, ys)
    return 0.5 * (2 * _cross(xs, ys) - _within(xs) - _within(ys))


def energy2(xs: Sequence[Sequence[float]], ys: Sequence[Sequence[float]]) -> float:
    """The same estimate on vectors, with the Euclidean norm (the energy distance, halved as the Cramer form)."""
    xs, ys = [tuple(x) for x in xs], [tuple(y) for y in ys]
    _sizes(xs, ys)
    return 0.5 * (2 * _cross(xs, ys) - _within(xs) - _within(ys))


def _vs_means(xs) -> list:
    n, t = len(xs), len(xs[0])
    return [math.fsum(math.sqrt(abs(x[i] - x[j])) for x in xs) / n for i in range(t) for j in range(i + 1, t)]


def _vs_div(ma, mb, t) -> float:
    lags = [j - i for i in range(t) for j in range(i + 1, t)]
    return math.fsum((a - b) ** 2 / lag for a, b, lag in zip(ma, mb, lags))


def variogram2(xs: Sequence[Sequence[float]], ys: Sequence[Sequence[float]]) -> float:
    """The variogram score's divergence along a series: sum over i < j of (mean |x_i - x_j|^(1/2) - the same for
    ys)^2 / (j - i). Never below 0."""
    xs, ys = [tuple(x) for x in xs], [tuple(y) for y in ys]
    _sizes(xs, ys)
    return _vs_div(_vs_means(xs), _vs_means(ys), len(xs[0]))


def brier2(p: float, q: float) -> float:
    """The Brier score's divergence between two probabilities: (p - q)^2."""
    return (p - q) ** 2


def scale_of(d2_reference: float, gap: float, floor: float) -> float:
    """D = sqrt(max(e - gap^2, floor^2 e, 0)), e = max(d2_reference, 0): a pack's scale from its own d(q, I)^2 and two
    contract constants (gap finite, floor at most 1, as the contract holds them). VerdictFault "nonfinite" for a
    d2_reference that is not finite; the result then always is."""
    d2 = _finite(d2_reference, "d(q, I)^2")
    e = max(d2, 0.0)
    return math.sqrt(max(e - gap * gap, floor * floor * e, 0.0))


def ratio_ppm(d2: float, scale: float) -> int:
    """floor(10^6 x d / D) exactly, d = sqrt(max(d2, 0)). D is above 0 (a scale the check uses never is 0: see
    DuplicateCheck._scales); VerdictFault for one that is not."""
    d = math.sqrt(max(_finite(d2, "d^2"), 0.0))
    if not _finite(scale, "D") > 0.0:
        raise VerdictFault("input", "a pair's scale must be above 0")
    r = _finite(d / scale, "r")
    return math.floor(Fraction(r) * PPM)


# -- terms: what one query of one answer gives a track's part --------------------------------------------------------

class _Set:
    """n samples of one quantity (floats) or of one path (tuples), with what depends on one set alone kept."""
    __slots__ = ("xs", "within", "rows", "means", "lam")

    def __init__(self, xs, rows=None, lam: float = 0.0):
        for x in xs:
            for v in (x if type(x) is tuple else (x,)):
                _finite(v, "a sampled value")
        if len(xs) < 2:
            raise VerdictFault("input", "a query's sample set has fewer than 2 samples")
        self.xs, self.within, self.lam = xs, _within(xs), lam
        self.rows = rows                                    # per row of a block: its samples (tuples), for VS
        self.means = None if rows is None else [_vs_means(r) for r in rows]

    def div(self, other: "_Set") -> float:
        if len(self.xs) != len(other.xs) or (self.rows is None) != (other.rows is None):
            raise VerdictFault("input", "two answers to one query differ in shape")
        out = 0.5 * (2 * _cross(self.xs, other.xs) - self.within - other.within)
        if self.rows is not None:
            if len(self.rows) != len(other.rows):
                raise VerdictFault("input", "two answers to one query differ in shape")
            out += self.lam * math.fsum(_vs_div(a, b, len(r[0])) for a, b, r in zip(self.means, other.means,
                                                                                        self.rows))
        return out


class _Prob:
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = _finite(p, "a probability")

    def div(self, other: "_Prob") -> float:
        return brier2(self.p, other.p)


def _block(mats, lam: float) -> _Set:
    flat = [tuple(v for row in m for v in row) for m in mats]
    rows = [[tuple(m[r]) for m in mats] for r in range(len(mats[0]))] if lam else None
    return _Set(flat, rows, lam)


def _terms(record: Record, q: dict, a) -> dict:
    """{(track, part): [terms]} for one answered query, read as the track's score reads it."""
    sc = q["scenario"]
    if sc == "remove":
        rows = others(record, q["p"])
        scales = [scores.scale(record, x) for x in rows]
        out = {("T2", "units"): [_block([scores._scaled(m, scales) for m in a["units"]], scores.LAMBDA_VS["remove"])]}
        if record.has_baskets:
            d = scores.daily_scale(record, q["p"])
            out[("T2", "lost")] = [_Set([v / d for v in a["lost"]])]
        return out
    if sc == "continue":
        blocks = scores._continue_blocks(record, q["h"], a["units"], a["cost"])
        lam = scores.LAMBDA_VS[q["h"]]
        return {("T3", part): [_block(blocks[part], lam)] for part in ("units", "revenue", "cost")}
    if sc == "state_loss":
        terms = []
        for i, p in enumerate(record.products):
            d = LOSS_DAYS * scores.daily_scale(record, p)
            terms.append(_Set([path[i] / d for path in a["loss"]]))
        return {("T4", "loss"): terms}
    if sc == "event":
        return {("T4", "event"): [_Prob(a)]}
    return {}                                               # no_stockout: T1 is not answered


# -- the probe set -------------------------------------------------------------------------------------------------

def _sha(data: bytes) -> str:
    if type(data) is not bytes:
        raise VerdictFault("input", "probe files are bytes")
    return hashlib.sha256(data).hexdigest()


def reference_digest(ids: Sequence[str], reference: Mapping[str, bytes]) -> str:
    """sha-256 of the canonical list [[case id, sha-256 of I's answer file], ...] in probe order."""
    if set(reference) != set(ids):
        raise VerdictFault("input", "the reference answers do not cover exactly the probe cases")
    body = [[cid, _sha(reference[cid])] for cid in ids]
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def probe_digest(cases: Sequence[tuple], reference: Mapping[str, bytes]) -> str:
    """The probe set's digest: sha-256 of the canonical JSON of, for each probe case in order, [case id, sha-256 of its
    request bytes, of its record bytes, [of each probe-panel answer file in PANEL_MEMBERS order]]; then the reference
    answers' digest, the divergence version and SAMPLE_FORMAT. cases: [(case id, request, record, {member: file})]."""
    body, ids = [], []
    for case in cases:
        if not (type(case) is tuple and len(case) == 4 and type(case[0]) is str and isinstance(case[3], Mapping)):
            raise VerdictFault("input", "a probe case is (case id, request bytes, record bytes, {member: file})")
        cid, request, record, panel = case
        if set(panel) != set(PANEL_MEMBERS):
            raise VerdictFault("input", f"probe case {cid} does not hold exactly the panel's answer files")
        body.append([cid, _sha(request), _sha(record), [_sha(panel[m]) for m in PANEL_MEMBERS]])
        ids.append(cid)
    if len(set(ids)) != len(ids) or not ids:
        raise VerdictFault("input", "probe case ids must be distinct, at least one")
    whole = {"cases": body, "reference": reference_digest(ids, reference), "divergence": DIVERGENCE_VERSION,
             "sample": SAMPLE_FORMAT}
    return hashlib.sha256(json.dumps(whole, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _probe_case(cid: str, data: bytes) -> Record:
    """A probe case's record from its file (ours: any failure is our fault)."""
    try:
        record = check_case(json.loads(data))
    except Exception as e:                                  # noqa: BLE001 - our own file: a fault of ours
        raise VerdictFault("input", f"probe record {cid} does not load: {e}") from None
    if record.case.get("case") != cid:
        raise VerdictFault("input", f"probe record {cid} names another case")
    return record


class ProbeSet:
    """The probe cases as the scoring machine holds them: request, record and panel files per case, and I's answers.
    digest is probe_digest of exactly these bytes."""

    def __init__(self, cases: Sequence[tuple], reference: Mapping[str, bytes]):
        self.digest = probe_digest(cases, reference)
        self.ids = tuple(c[0] for c in cases)
        self.records: dict = {}
        for cid, _, data, _ in cases:
            self.records[cid] = _probe_case(cid, data)
        self.reference = AnswerSignature(self, reference)
        if self.reference.valid != frozenset(self.ids):
            raise VerdictFault("input", "the reference answers must answer every probe case")


# -- signatures ----------------------------------------------------------------------------------------------------

class Signature(Protocol):
    """A pack's signature on the probe set."""
    digest: str                 # sha-256 of what it was made from
    valid: frozenset            # the probe case ids it answered (not void)

    def d2(self, other: "Signature", track: str) -> float | None:
        """The estimate of d_t^2 over the cases both answered (may be below 0); None when no query of the track is
        among them."""

    def spread(self, other: "Signature", track: str) -> float:
        """The jackknife standard error of d2 over those cases (0 when it cannot be estimated)."""


class AnswerSignature:
    """A pack's signature: its answer file per probe case (None for a void case), read as the scores read it."""

    def __init__(self, probes: ProbeSet, answers: Mapping[str, bytes | None]):
        if not isinstance(answers, Mapping) or set(answers) != set(probes.ids):
            raise VerdictFault("input", "a signature must give one answer file (or None) for every probe case")
        self.ids = probes.ids
        body = [[cid, None if answers[cid] is None else _sha(answers[cid])] for cid in probes.ids]
        self.digest = hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()
        self._cases: dict = {}
        for cid in probes.ids:
            record = probes.records[cid]
            given = entries_for(parse_answer_file(answers[cid], record), record)   # every id None: a void case
            terms: dict = {}
            for q in record.queries:
                if q["scenario"] == "no_stockout":
                    continue
                if given[q["id"]] is None:                  # a malformed query: the case counts as void
                    terms = None
                    break
                for key, ts in _terms(record, q, given[q["id"]]).items():
                    terms.setdefault(key, []).append(ts)
            if terms is not None:
                self._cases[cid] = terms
        self.valid = frozenset(self._cases)

    def _sums(self, other: "AnswerSignature", track: str) -> dict:
        """{part: [(sum of the case's query divergences, number of queries)] per case both answered, in probe order}."""
        if not isinstance(other, AnswerSignature) or other.ids != self.ids:
            raise VerdictFault("input", "two signatures of another probe set")
        out: dict = {}
        for cid in self.ids:
            if cid not in self.valid or cid not in other.valid:
                continue
            a, b = self._cases[cid], other._cases[cid]
            for part in PARTS[track]:
                qa, qb = a.get((track, part), []), b.get((track, part), [])
                if len(qa) != len(qb):
                    raise VerdictFault("input", "two answers to one case differ in their queries")
                if qa:
                    vals = [math.fsum(x.div(y) for x, y in zip(ta, tb)) for ta, tb in zip(qa, qb)]
                    out.setdefault(part, []).append((math.fsum(vals), len(vals)))
        return out

    @staticmethod
    def _combine(sums: dict, track: str, skip: int | None = None) -> float | None:
        num, den = [], []
        for part in sorted(sums):
            rows = [x for i, x in enumerate(sums[part]) if i != skip]
            count = sum(n for _, n in rows)
            if count:
                w = PARTS[track][part]
                num.append(w * (math.fsum(s for s, _ in rows) / count))
                den.append(w)
        return math.fsum(num) / math.fsum(den) if den else None

    def d2(self, other, track: str) -> float | None:
        return self._combine(self._sums(other, track), track)

    def spread(self, other, track: str) -> float:
        sums = self._sums(other, track)
        cases = max((len(v) for v in sums.values()), default=0)
        if cases < 2 or len({len(v) for v in sums.values()}) != 1:
            return 0.0
        values = [self._combine(sums, track, skip=k) for k in range(cases)]
        if any(v is None for v in values):
            return 0.0
        mean = math.fsum(values) / cases
        return math.sqrt((cases - 1) / cases * math.fsum((v - mean) ** 2 for v in values))


# -- the check -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Receipt:
    """A submission as the chain recorded it: the pack's digest, the hotkey, (block, event), and whether its binding
    (sha256(pack digest + hotkey)) verified."""
    sha: str
    hotkey: str
    block: int
    event: int
    binding: bool


class Chain(Protocol):
    def identity(self, hotkey: str, block: int) -> str:
        """The hotkey's identity at the block (invoera.chain.identity of its standing there, as its receipt keeps
        it)."""


class Signatures(Protocol):
    def signature(self, sha: str) -> Signature:
        """The signature of the pack (or public model) with this digest, run on the probe set (ours: any failure
        is a fault of ours, raised before a verdict)."""


class RecordStore(Protocol):
    """Write-once: put refuses a key it holds."""

    def put(self, key: str, data: bytes) -> None: ...

    def items(self) -> Iterable[tuple[str, bytes]]: ...


def _key(block: int, event: int, version: int) -> str:
    return f"{block:012d}-{event:06d}-{version:04d}"


def _text(x: float | None) -> str | None:
    return None if x is None else repr(float(x))


def _stored(data: bytes) -> dict:
    """A verdict record as the store holds it (ours, written by _record_bytes)."""
    return json.loads(data)


def _record_bytes(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


class DuplicateCheck:
    """The verdicts, in receipt order, kept in a write-once store (the module docstring). contract: a WorldContract
    with every duplicate-check field set; probes: the ProbeSet on this machine (its digest must be the contract's);
    base_miner: the base-model miner's identity (our configuration, never the contract's); retained(sha, (block,
    event)): whether an earlier pack still counts for a receipt at (block, event), by the retention rule."""

    def __init__(self, contract: WorldContract, probes: ProbeSet, *, chain: Chain, signatures: Signatures,
                 store: RecordStore, base_miner: str | None = None,
                 retained: Callable[[str, tuple], bool] | None = None):
        check_world(contract)
        names = ("probe_cases", "probe_min_valid", "probe_digest", "divergence_version", "copy_ratio_ppm",
                 "close_ratio_ppm", "probe_gap", "probe_floor_ppm", "public_refs")
        unset = [n for n in names if getattr(contract, n) is None]
        if unset:
            raise VerdictFault("contract", f"the contract does not set {', '.join(unset)}")
        if contract.divergence_version != DIVERGENCE_VERSION:
            raise VerdictFault("contract", f"the contract's divergence is not {DIVERGENCE_VERSION}")
        if contract.probe_digest != probes.digest:
            raise VerdictFault("digest", "the probe files on this machine do not give the contract's probe_digest")
        if len(probes.ids) != contract.probe_cases:
            raise VerdictFault("contract", "the probe set does not hold probe_cases cases")
        self.paying = tuple(t for t, v in sorted(contract.tracks.items())
                            if v["weight_ppm"] is not None and v["g_full_micro"] is not None)
        if not self.paying or not set(self.paying) <= set(PARTS):
            raise VerdictFault("contract", "the duplicate check needs a paying track among " + ", ".join(PARTS))
        for t in self.paying:
            if probes.reference.d2(probes.reference, t) is None:
                raise VerdictFault("contract", f"the probe set holds no query of paying track {t}")
        self.contract, self.probes = contract, probes
        self.gap = {t: float(contract.probe_gap[t]) for t in self.paying}
        self.floor = contract.probe_floor_ppm / PPM
        self.copy_ppm, self.close_ppm = contract.copy_ratio_ppm, contract.close_ratio_ppm
        self.min_valid = contract.probe_min_valid
        self.refs = dict(contract.public_refs)
        self.base = next(sha for sha, name in self.refs.items() if name == "base")
        self.chain, self.signatures, self.store = chain, signatures, store
        self.base_miner = base_miner
        self.retained = retained or (lambda sha, at: True)
        self._sig: dict = {}
        self._scale: dict = {}
        self.records: dict = {}              # (block, event) -> its latest record
        self._last: tuple | None = None
        for key, data in sorted(store.items()):
            rec = _stored(data)
            at = tuple(rec["receipt"])
            self.records[at] = rec
            self._last = at if self._last is None or at > self._last else self._last

    # -- the pieces --
    def _signature(self, sha: str) -> Signature:
        if sha not in self._sig:
            sig = self.signatures.signature(sha)
            if not (isinstance(getattr(sig, "valid", None), frozenset) and isinstance(getattr(sig, "digest", None), str)):
                raise VerdictFault("input", f"the signature of {sha} is not one")
            self._sig[sha] = sig
        return self._sig[sha]

    def _scales(self, sha: str) -> dict:
        """{track: (d(q, I)^2 or None, D or None)} from the pack's own signature and the contract only. Where the
        formula gives D = 0 (the pack answers exactly as the reference does: the leak signal, a critical alert and
        never a verdict) the pack's pairs use c x G_t, contract constants only, so a copy of it is still a copy and the
        queue never stops."""
        if sha not in self._scale:
            sig, out = self._signature(sha), {}
            for t in self.paying:
                d2 = sig.d2(self.probes.reference, t)
                if d2 is None:
                    out[t] = (None, None)
                    continue
                scale = scale_of(d2, self.gap[t], self.floor)
                if scale == 0.0:
                    log.critical("duplicate check: pack %s answers track %s exactly as the reference does: a possible "
                                 "leak (an alert, never a verdict); its pairs use c x G", sha, t)
                    scale = self.floor * self.gap[t]
                out[t] = (d2, scale)
            self._scale[sha] = out
        return self._scale[sha]

    def _ratio(self, p: Signature, q_sha: str, track: str) -> tuple:
        """(d^2 of the pair or None, r_ppm or None): r against q's own scale."""
        _, scale = self._scales(q_sha)[track]
        if scale is None:
            return None, None
        d2 = p.d2(self._signature(q_sha), track)
        if d2 is None:
            return None, None
        d2 = _finite(d2, "a pair's d^2")
        return d2, ratio_ppm(d2, scale)

    def _alerts(self, sha: str) -> None:
        sig = self._signature(sha)
        for t in self.paying:
            d2, _ = self._scales(sha)[t]
            if d2 is None:
                continue
            se = _finite(sig.spread(self.probes.reference, t), "a spread")
            if d2 + LEAK_Z * se < self.gap[t] * self.gap[t]:
                log.critical("duplicate check: pack %s is closer to the reference on %s than the gap allows: a possible "
                             "leak (an alert, never a verdict)", sha, t)

    def _public_tracks(self, sig: Signature, pairs: list) -> dict:
        """{track: (r_ppm, name)} of the nearest public model on each paying track within the copy ratio."""
        near: dict = {}
        for ref, name in sorted(self.refs.items(), key=lambda kv: kv[1]):
            for t in self.paying:
                d2, r = self._ratio(sig, ref, t)
                if d2 is None:
                    continue
                pairs.append({"with": name, "track": t, "d": _text(math.sqrt(max(d2, 0.0))), "r_ppm": r})
                if r is not None and r < self.copy_ppm and (t not in near or r < near[t][0]):
                    near[t] = (r, name)
        return near

    def _in_r(self, at: tuple) -> list:
        """The records in R for a receipt at `at`, earliest first."""
        return [rec for k, rec in sorted(self.records.items())
                if k < at and rec["kind"] in ACCEPTED and self.retained(rec["sha"], at)]

    # -- the verdict --
    def _decide(self, rc: Receipt, version: int, restored: bool = False) -> dict:
        at = (rc.block, rc.event)
        ident = self.chain.identity(rc.hotkey, rc.block)
        if not is_identity(ident):
            raise VerdictFault("input", "the chain gave no identity")
        sig = self._signature(rc.sha)
        own = self._scales(rc.sha)
        self._alerts(rc.sha)
        pairs: list = []
        few = len(sig.valid) < self.min_valid
        near = self._public_tracks(sig, pairs)
        rec = {"format": RECORD_FORMAT, "version": version, "sha": rc.sha, "hotkey": rc.hotkey, "identity": ident,
               "receipt": [rc.block, rc.event], "valid": len(sig.valid), "few_valid": few,
               "signature": sig.digest, "contract": self.contract._digest, "probe": self.probes.digest,
               "tracks": {t: {"d_reference": _text(None if own[t][0] is None else math.sqrt(max(own[t][0], 0.0))),
                              "D": _text(own[t][1])} for t in self.paying},
               "public_tracks": sorted(near), "kind": "new", "of": None, "of_hotkey": None, "close": [],
               "shadows": [], "pairs": pairs}
        if restored:
            rec.update(overturned=True, restored=True)

        def verdict(kind, of=None, of_hotkey=None):
            rec.update(kind=kind, of=of, of_hotkey=of_hotkey)
            return rec

        if self.base_miner is not None and ident == self.base_miner and rc.sha == self.base:
            return verdict("new")                                               # rule 0
        if rc.sha in self.refs and not restored:
            rec["public_tracks"] = list(self.paying)
            return verdict("no-own-work", self.refs[rc.sha])                    # rule 1, by digest
        if not few and set(near) == set(self.paying) and not restored:
            rec["public_tracks"] = list(self.paying)
            r, name = min(near.values())
            return verdict("no-own-work", name)                                 # rule 1, by behaviour
        earlier = self._in_r(at)
        for q in earlier:                                                       # rule 2
            if q["sha"] != rc.sha:
                continue
            if q["identity"] != ident:
                if restored:
                    continue
                return verdict("copy", q["sha"], q["hotkey"])
            return verdict("repeat", q["sha"])
        ratios: dict = {}                                                       # (receipt, track) -> r_ppm
        for q in earlier:
            qat = tuple(q["receipt"])
            for t in self.paying:
                if t in q["public_tracks"]:
                    continue
                d2, r = self._ratio(sig, q["sha"], t)
                if d2 is None:
                    continue
                ratios[(qat, t)] = r
                pairs.append({"with": q["sha"], "receipt": q["receipt"], "track": t,
                              "d": _text(math.sqrt(max(d2, 0.0))), "r_ppm": r})

        def common(q):
            return len(sig.valid & self._signature(q["sha"]).valid)

        def under(q, t, ppm):
            r = ratios.get((tuple(q["receipt"]), t))
            return r is not None and r < ppm

        if not few and not restored:
            for q in earlier:                                                   # rule 3
                if q["identity"] != ident and common(q) >= self.min_valid and any(
                        under(q, t, self.copy_ppm) for t in self.paying):
                    return verdict("copy", q["sha"], q["hotkey"])
        if not few:
            for q in earlier:                                                   # rule 4
                mine = [t for t in self.paying if t not in q["public_tracks"]]
                if (q["identity"] == ident and mine and common(q) >= self.min_valid
                        and all(under(q, t, self.copy_ppm) for t in mine)):
                    return verdict("repeat", q["sha"])
        close = [q for q in earlier if any(under(q, t, self.close_ppm) for t in self.paying)]
        in_r = {q["sha"] for q in earlier}
        for s in self._shadows(ident, at):                                      # rule 5, shadow references
            hit = False
            for t in self.paying:
                d2, r = self._ratio(sig, s["sha"], t)
                if d2 is None:
                    continue
                pairs.append({"with": s["sha"], "receipt": s["receipt"], "track": t, "shadow": True,
                              "d": _text(math.sqrt(max(d2, 0.0))), "r_ppm": r})
                hit = hit or (r is not None and r < self.close_ppm)
            if hit:
                rec["shadows"].append(s["receipt"])
                if s["of"] in in_r:
                    close.append(next(q for q in earlier if q["sha"] == s["of"]))
        if few and not close:
            ranked = sorted((r, tuple(q["receipt"]), q["sha"]) for q in earlier for t in self.paying
                            if (r := ratios.get((tuple(q["receipt"]), t))) is not None)
            if ranked:
                close = [next(q for q in earlier if q["sha"] == ranked[0][2])]
        names = []
        for q in sorted(close, key=lambda q: tuple(q["receipt"])):
            if q["sha"] not in names and q["sha"] != rc.sha:
                names.append(q["sha"])
        rec["close"] = names
        if names or few:
            return verdict("close")                                             # rule 5
        return verdict("new")                                                   # rule 6

    def _shadows(self, ident: str, at: tuple) -> list:
        """The identity's own standing copy refusals received before `at` (never by coldkey)."""
        return [rec for k, rec in sorted(self.records.items())
                if k < at and rec["identity"] == ident and rec["kind"] == "copy"
                and rec["of"] is not None and _DIGEST.fullmatch(rec["of"])]

    def _check(self, rec: dict) -> None:
        for p in rec["pairs"]:
            if p["d"] is not None:
                _finite(float(p["d"]), "a stored d")
        for t in rec["tracks"].values():
            for v in t.values():
                if v is not None:
                    _finite(float(v), "a stored D or d(q, I)")

    def _write(self, rec: dict) -> dict:
        self._check(rec)
        key = _key(*rec["receipt"], rec["version"])
        try:
            self.store.put(key, _record_bytes(rec))
        except Exception as e:                              # noqa: BLE001 - the store is ours
            raise VerdictFault("store", f"the record {key} was not written: {e}") from None
        self.records[tuple(rec["receipt"])] = rec
        return rec

    def judge(self, rc: Receipt) -> dict | None:
        """The verdict record of one receipt, written once; None (nothing written, never in R) for a binding that
        did not verify. Receipts come in strict (block, event) order; VerdictFault for anything of ours."""
        if not (type(rc) is Receipt and type(rc.sha) is str and _DIGEST.fullmatch(rc.sha) and pay._address(rc.hotkey)
                and all(type(v) is int and v >= 0 for v in (rc.block, rc.event)) and type(rc.binding) is bool):
            raise VerdictFault("input", "a receipt is (pack sha-256, hotkey, block, event, binding verified)")
        at = (rc.block, rc.event)
        if self._last is not None and at <= self._last:
            raise VerdictFault("order", f"receipt {at} is not after the last judged, {self._last}")
        if not rc.binding:
            log.warning("duplicate check: receipt %s of %s: its binding did not verify; not judged", at, rc.hotkey)
            return None
        rec = self._decide(rc, 0)
        self._write(rec)
        self._last = at
        return rec

    def overturn(self, block: int, event: int) -> list:
        """A re-run or a dispute overturned the refusal at (block, event): the pack was refused by our error, so
        it is restored as if it had passed at its original receipt. It is judged again without the refusals (no own
        work, copy), its record is marked restored (the week examines it in the next exam it can reach), and it is in
        R from its original receipt on; it stops being a shadow reference. Every verdict received after it is then
        judged again, in receipt order, from the state at its own receipt. The new records are returned, the restored
        one first; the caller runs this before the next freeze. Weeks already settled stand: that is the caller's."""
        at = (block, event)
        rec = self.records.get(at)
        if rec is None or rec["kind"] not in REFUSED or rec.get("overturned"):
            raise VerdictFault("input", f"no standing refusal at {at}")
        out = [self._write(self._decide(Receipt(rec["sha"], rec["hotkey"], block, event, True), rec["version"] + 1,
                                        restored=True))]
        for k in sorted(self.records):
            if k > at:
                later = self.records[k]
                again = self._decide(Receipt(later["sha"], later["hotkey"], *k, True), later["version"] + 1,
                                     restored=bool(later.get("restored")))
                out.append(self._write(again))
        return out

    # -- what champions reads (invoera.champions.Closeness) --
    def _first_accepted(self, sha: str) -> dict | None:
        return next((rec for k, rec in sorted(self.records.items()) if rec["sha"] == sha and rec["kind"] in ACCEPTED),
                    None)

    def close(self, sha: str) -> list:
        rec = self._first_accepted(sha)
        return [] if rec is None else list(rec["close"])

    def eligible(self, sha: str, above_bar: Callable[[str], bool]) -> bool:
        """Accepted, with own work on at least one paying track, and above the bar on the exam (above_bar, the
        week's)."""
        rec = self._first_accepted(sha)
        return (rec is not None and len(rec["public_tracks"]) < len(self.paying) and above_bar(sha) is True)

    def closeness(self, above_bar: Callable[[str], bool]) -> "Verdicts":
        """The stored verdicts as invoera.champions reads them (its Closeness), with the week's above_bar."""
        return Verdicts(self, above_bar)


class Verdicts:
    """invoera.champions.Closeness over a DuplicateCheck's records."""

    def __init__(self, check: DuplicateCheck, above_bar: Callable[[str], bool]):
        self._check, self._above = check, above_bar

    def close(self, sha: str) -> list:
        return self._check.close(sha)

    def eligible(self, sha: str) -> bool:
        return self._check.eligible(sha, self._above)


def public_at_submission(rec: dict) -> dict | None:
    """What is shown when the verdict is made: a refusal, or a repeat to its own hotkey; nothing else."""
    if rec["kind"] == "copy":
        return {"refused": "copy", "of": rec["of_hotkey"], "text": f"same model as an earlier pack: {rec['of_hotkey']}"}
    if rec["kind"] == "no-own-work":
        return {"refused": "no-own-work", "of": rec["of"], "text": f"no own work beyond {rec['of']}"}
    if rec["kind"] == "repeat":
        return {"repeat": rec["of"]}
    return None


def public_after_settle(rec: dict) -> dict:
    """What the settled week record shows: close or new, and the packs a close one is measured against. Never r, d
    or D."""
    shown = public_at_submission(rec)
    if shown is not None:
        return shown
    if rec["kind"] == "close":
        return {"verdict": "close", "measured_against": list(rec["close"])}
    return {"verdict": "new"}


# -- the public kit ------------------------------------------------------------------------------------------------

def kit_seed() -> int:
    """A training run's seed: 128 secret random bits from os.urandom, drawn fresh for each run and kept locally. Never
    derived from a hotkey or anything public: anyone who knew the seed could rebuild another miner's default pack."""
    return int.from_bytes(os.urandom(16), "little")


def kit_may_commit(contract: WorldContract, sha: str) -> bool:
    """Whether the kit may commit a pack with this digest: never one of the contract's public models (it would be
    refused, and its fee kept)."""
    check_world(contract)
    return not (contract.public_refs is not None and sha in contract.public_refs)
