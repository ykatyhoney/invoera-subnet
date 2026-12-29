"""From a runner's reply to the answer file (cwm-answer/1): our code, seeded, total case by case.

The runner replies with each head's outputs for each row of the request (invoera.arch.features). This module turns
them into one answer file, reading the bar members' stored answers for the same case:

  event       prob = clip(sigmoid(z), PROB_MIN, PROB_MAX)
  continue    T3-stock's unit paths times exp(clip(z_j, -FACTOR_LOG, FACTOR_LOG)) for each product j, rounded at
              random to whole units; T3-stock's cost paths as they are
  remove      T2-share's unit paths, plus for each other product j with z_j > 0 a Poisson(z_j) count of units spread
              over the query's hours by the removed product's sales those hours (+0.05 each), or with z_j < 0 each
              path's units kept with probability 1 - min(1, -z_j / T2-share's mean units of j); "lost" (a case with
              baskets) drawn from the rm_lost row's 5 quantiles
  state_loss  each product's units lost drawn from its row's 5 quantiles, rounded, at least 0
  no_stockout not answered (T1 pays nothing under contract-v2.0)

Quantiles: the outputs at QUANTILES, sorted, with linear tails a tenth beyond the outer ones; n stratified uniform
draws in random order. Every count is clipped to [0, VALUE_CAP]. n is the query's n.

Seeding (SAMPLE_FORMAT): each query has its own numpy Generator(Philox(key)), key = the first 16 bytes, little-endian,
of sha-256 of "cwm-sample/1|" + the case's case_hash + "/" + the query id. The key is the same for every pack (common
random numbers), and the runner draws nothing: one pack's reply on one case gives one answer file.

Void only for the pack's own fault: a reply of the wrong length, or an output that is not finite, leaves the case
unanswered (answer_file returns None, a void case, the pack's). It never ends a run. Every finite output gives an
answer in the layout (a draw that overflows is infinite, and every count is clipped to [0, VALUE_CAP]), so any
other failure is ours and raises FeatureError: an exception while sampling, an answer object the reader's layout
refuses (invoera.answers._check_layout, run before the file is written), a writer that fails, or a file longer than
invoera.answers.answer_cap for its case. The panel itself is ours too: a missing or void stored panel answer raises
FeatureError before anything is sampled. A MemoryError is raised as it is.

The one answer limit (invoera.schema, as check_case holds every case to it): a case whose complete answer would hold
more than ANSWER_VALUES_MAX numbers raises FeatureError before anything is sampled. check_case refuses such a case
first; this and the file's cap are backstops.

Event probabilities are written on a grid of 10^-EVENT_DIGITS (Python's correctly rounded round()). numpy's exp
on this machine class is glibc's, so a C library whose exp differs in the last place would otherwise reach the
answer file; on the grid such a difference changes the bytes only where the probability lies within a few units in
the last place of a half-step (about one value in 10^10). The rounding moves a log score by at most 2.5e-4 nats (at
the PROB_MIN floor).

A worker that samples calls worker_start() before its first case, and answer() refuses (RuntimeError, ours) in any
process where it has not passed, a forked child included, and in a process that has mapped executable code since
(invoera.arch.image.executable_set, read again before each case: the barrier checked only what was mapped then).
worker_start() sets the maths settings (invoera.arch.image.set_maths), runs the barrier (invoera.arch.image.check:
the pinned C library, the exact environment of the machine class at the start and now, isolated mode, no preload,
every executable mapping hashed against the image's manifest, numpy's dispatch set and OpenBLAS's core and threads),
and then, as a second layer, known_answer(): fixed inputs through this module's every kind of draw compared with
KNOWN_ANSWER. The known answer alone detects only a machine that draws differently on those fixed inputs.
check_dispatch() is the dispatch check on its own. Every refusal is invoera.arch.image.Refusal (a RuntimeError),
ours: the validator refuses to score. A worker imports everything compiled it will use before worker_start(), and
never changes os.environ: it is a fresh `python3 -I` with exactly the machine class's environment.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np

from invoera.answers import _check_layout, answer_bytes, answer_cap
from invoera.arch.features import (HEAD_NAMES, OUTPUTS, T2_BASE, T3_BASE, FeatureError, Request, _need,
                                   _panel_entries, reply_length)
from invoera.schema import (ANSWER_FORMAT_1, ANSWER_VALUES_MAX, VALUE_CAP, AnswerError, Record, case_hash, case_values,
                            others)

SAMPLE_FORMAT = "cwm-sample/1"
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
PROB_MIN, PROB_MAX = 0.002, 0.998
FACTOR_LOG = 5.0
EVENT_DIGITS = 6
DISPATCH = ("X86_V3",)

__all__ = ["DISPATCH", "EVENT_DIGITS", "KNOWN_ANSWER", "QUANTILES", "SAMPLE_FORMAT", "answer", "answer_file",
           "check_dispatch", "known_answer", "libc_version", "outputs", "query_rng", "quantile_draws", "worker_start"]


def check_dispatch() -> None:
    """RuntimeError unless numpy's active run-time dispatch set is exactly DISPATCH (a worker's machine check)."""
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    active = tuple(f for f in __cpu_dispatch__ if __cpu_features__.get(f))
    if active != DISPATCH:
        from invoera.arch.image import Refusal

        raise Refusal(f"numpy dispatches {active}, the machine class needs {DISPATCH}")


def query_rng(record: Record, qid: str) -> np.random.Generator:
    """The query's own generator: the same for every pack."""
    digest = hashlib.sha256(f"{SAMPLE_FORMAT}|{case_hash(record.case)}/{qid}".encode()).digest()
    return np.random.Generator(np.random.Philox(key=int.from_bytes(digest[:16], "little")))


def quantile_draws(qs, n: int, rng, lo: float = 0.0) -> np.ndarray:
    """n draws from the distribution whose QUANTILES are qs: linear between them and in the tails."""
    qs = np.maximum.accumulate(np.maximum(np.sort(np.asarray(qs, dtype=np.float64)), lo))
    lo_tail = max(lo, qs[0] - (qs[1] - qs[0]) * 0.1 / 0.2)
    hi_tail = qs[-1] + (qs[-1] - qs[-2]) * 0.1 / 0.2
    u = (np.arange(n) + rng.random()) / n
    rng.shuffle(u)
    return np.interp(u, (0.0, *QUANTILES, 1.0), (lo_tail, *qs, hi_tail))


def outputs(request: Request, reply) -> dict | None:
    """{head: float64 [rows, O_h]} from the reply's bytes, or None when they are not a reply to request or hold a
    value that is not finite."""
    if type(reply) is not bytes or len(reply) != reply_length(request.rows):
        return None
    out, at = {}, 0
    for h in HEAD_NAMES:
        n = request.rows[h] * OUTPUTS[h]
        a = np.frombuffer(reply, "<f8", n, at).reshape(request.rows[h], OUTPUTS[h])
        at += n * 8
        if not np.isfinite(a).all():
            return None
        out[h] = a
    return out


def _counts(x) -> np.ndarray:
    return np.clip(np.round(x), 0, VALUE_CAP).astype(np.int64)


def _event(z: float) -> float:
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    return round(float(np.clip(p, PROB_MIN, PROB_MAX)), EVENT_DIGITS)


def _state_loss(record, q, rows, rng) -> dict:
    n, P = q["n"], len(record.products)
    mat = np.zeros((n, P), dtype=np.int64)
    for j in range(P):
        mat[:, j] = _counts(quantile_draws(rows[j], n, rng))
    return {"id": q["id"], "loss": mat.tolist()}


def _continue(q, rows, base, rng) -> dict:
    u = np.asarray(base["units"], dtype=np.float64)                         # paths x products x h
    for j, z in rows.items():
        x = np.minimum(u[:, j, :] * np.exp(np.clip(z[0], -FACTOR_LOG, FACTOR_LOG)), VALUE_CAP)
        fl = np.floor(x)
        u[:, j, :] = fl + (rng.random(x.shape) < (x - fl))
    return {"id": q["id"], "units": _counts(u).tolist(), "cost": [list(c) for c in base["cost"]]}


def _remove(record, q, rows, lost_q, base, rng) -> dict:
    p, d = q["p"], q["d"]
    pw = np.array([record.units(p, d, hh) for hh in q["hours"]], dtype=np.float64) + 0.05
    pw = pw / pw.sum()
    base_paths = np.asarray(base["units"], dtype=np.float64)                 # paths x others x hours
    mean = base_paths.sum(2).mean(0)
    delta = {j: float(np.clip(z[0], -VALUE_CAP, VALUE_CAP)) for j, z in rows.items()}
    paths = []
    for k in range(len(base_paths)):
        m = base_paths[k].copy()
        for j in range(len(others(record, p))):
            dlt = delta.get(j, 0.0)
            if dlt > 0:
                c = rng.poisson(dlt)
                if c:
                    m[j] += rng.multinomial(c, pw)
            elif dlt < 0 and m[j].sum() > 0:
                keep = 1 - min(1.0, -dlt / max(1e-9, mean[j]))
                m[j] = rng.binomial(m[j].astype(np.int64), keep)
        paths.append(_counts(m).tolist())
    out = {"id": q["id"], "units": paths}
    if record.has_baskets:
        if lost_q is not None:
            out["lost"] = [float(x) for x in np.clip(np.round(quantile_draws(lost_q, len(paths), rng)), 0, VALUE_CAP)]
        else:
            out["lost"] = list(base["lost"])
    return out


def answer(record: Record, panel, request: Request, reply) -> dict | None:
    """The answer object for a case from the runner's reply to its request, or None for a void case. panel: member
    -> the ParsedAnswer of its stored answer file for this case (as for the request). RuntimeError (ours) in a
    process where worker_start() has not passed, and Refusal (ours) when the process's executable mappings differ from
    those at worker_start(), before the case or by its end (a mapping made during the call refuses that call)."""
    if _started != os.getpid():
        raise RuntimeError("worker_start() has not passed in this process: it must not sample")
    from invoera.arch.image import Refusal, executable_set

    if executable_set() != _mapped:
        raise Refusal("this process has mapped executable code since worker_start(): it must not sample")
    try:
        return _answer(record, panel, request, reply)
    finally:
        if executable_set() != _mapped:
            raise Refusal("this process mapped executable code while it sampled this case: it must not sample")


def _answer(record: Record, panel, request: Request, reply) -> dict | None:
    values = case_values(record)
    if values > ANSWER_VALUES_MAX:                # ours: check_case refuses such a case first
        raise FeatureError(f"the case's complete answer would hold {values} numbers, more than ANSWER_VALUES_MAX "
                           f"({ANSWER_VALUES_MAX})")
    pa = _panel_entries(record, panel)            # ours: FeatureError / TypeError / AnswerBindingError, not a void
    base = {q["id"]: _need(pa, T3_BASE if q["scenario"] == "continue" else T2_BASE, q["id"])
            for q in record.queries if q["scenario"] in ("continue", "remove")}
    try:
        with np.errstate(all="ignore"):
            out = outputs(request, reply)
            if out is None:
                return None
            by = {h: {} for h in HEAD_NAMES}      # query id -> {product index or None: output row}
            for h in HEAD_NAMES:
                for c, row in zip(request.contexts[h], out[h]):
                    qid, j = (c, None) if type(c) is str else c
                    by[h].setdefault(qid, {})[j] = row
            answers = []
            for q in record.queries:
                sc, qid = q["scenario"], q["id"]
                if sc == "event":
                    answers.append({"id": qid, "prob": _event(by["event"][qid][None][0])})
                elif sc == "state_loss":
                    answers.append(_state_loss(record, q, by["loss"][qid], query_rng(record, qid)))
                elif sc == "continue":
                    answers.append(_continue(q, by["cont"].get(qid, {}), base[qid],
                                             query_rng(record, qid)))
                elif sc == "remove":
                    lost = by["rm_lost"].get(qid, {}).get(None)
                    answers.append(_remove(record, q, by["rm_units"].get(qid, {}), lost, base[qid],
                                           query_rng(record, qid)))
            return {"format": ANSWER_FORMAT_1, "case": record.case["case"], "answers": answers}
    except MemoryError:
        raise
    except Exception as e:                        # noqa: BLE001 - every finite output is answered: a failure is ours
        raise FeatureError(f"sampling failed on finite outputs: {type(e).__name__}") from e


def answer_file(record: Record, panel, request: Request, reply) -> bytes | None:
    """The answer file's bytes (invoera.answers.answer_bytes) for a case, or None for a void case (the pack's). An
    answer outside the reader's layout, a writer that fails, or a file longer than answer_cap(record) raises
    FeatureError (ours): the file is ours, not the pack's."""
    a = answer(record, panel, request, reply)
    if a is None:
        return None
    try:
        _check_layout(a, record)
    except AnswerError as e:
        raise FeatureError(f"the sampler's answer is not in the reader's layout: {e}") from e
    try:
        data = answer_bytes(a)
    except Exception as e:                        # noqa: BLE001 - any failure of our writer is ours
        raise FeatureError(f"the answer writer failed: {type(e).__name__}") from e
    cap = answer_cap(record)
    if len(data) > cap:
        raise FeatureError(f"the answer file takes {len(data)} bytes, more than answer_cap ({cap})")
    return data


# -- the known answer: every kind of draw this module makes, on fixed inputs -------------------------------------------
KNOWN_ANSWER = "40fe522d00abbacbe4d119cf5aa7788287b69d3d8d9fe3eb2a5279a32a842114"


def libc_version() -> str:
    """The C library's version (glibc's gnu_get_libc_version), for the boot line; "unknown" without glibc."""
    try:
        f = ctypes.CDLL(None).gnu_get_libc_version
    except (OSError, AttributeError):
        return "unknown"
    f.restype = ctypes.c_char_p
    return f().decode("ascii", "replace")


def _known_bytes() -> bytes:
    rng = np.random.Generator(np.random.Philox(key=int.from_bytes(hashlib.sha256(b"cwm-sample/1|known").digest()[:16],
                                                                  "little")))
    shop = SimpleNamespace(products=["a", "b", "c", "d"], has_baskets=True,
                           units=lambda p, d, hh: (0, 3, 1, 7, 0, 2)[hh % 6])
    out = {"event": [_event(z) for z in (-60.0, -3.3, -0.2, 0.0, 0.7, 4.1, 60.0)]}
    rows = {j: np.array(q) for j, q in enumerate(((0.5, 1.5, 2.0, 4.0, 9.0), (30.0, 10.0, 70.0, 50.0, 90.0),
                                                  (-2.0, -1.0, 0.0, 0.2, 0.3), (1e5, 2e5, 3e5, 4e5, 5e5)))}
    out["loss"] = _state_loss(shop, {"id": "l", "n": 40}, rows, rng)
    base = {"units": [[[3, 0, 5], [1, 2, 0], [0, 0, 0], [9, 4, 7]]] * 6, "cost": [[1.5, 2.5, 3.5]] * 6}
    out["cont"] = _continue({"id": "c"}, {0: np.array([0.37]), 1: np.array([-0.81]), 3: np.array([9.0])}, base, rng)
    rbase = {"units": [[[2, 0, 1, 3, 0, 1], [0, 0, 0, 0, 0, 0], [5, 6, 2, 1, 0, 3]]] * 8, "lost": [1.0] * 8}
    for name, z in (("small", (2.5, 0.4, -0.7)), ("ptrs", (40.0, 12.0, -3.0)), ("btpe", (-0.2, 600.0, -9.0))):
        query = {"id": "r", "p": "a", "d": 0, "hours": [0, 1, 2, 3, 4, 5]}
        heads = {j: np.array([v]) for j, v in enumerate(z)}
        out[f"remove-{name}"] = _remove(shop, query, heads, np.array([0.0, 1.0, 2.0, 4.0, 9.0]), rbase, rng)
    big = rng.binomial(np.array([5, 40, 1000, 10 ** 6]), np.array([0.3, 0.97, 0.5, 0.01]))
    out["binomial"] = big.tolist()
    out["poisson"] = rng.poisson(np.array([0.5, 3.0, 9.9, 10.0, 150.0, 1e4])).tolist()
    return json.dumps(out, sort_keys=True, separators=(",", ":")).encode()


def known_answer() -> str:
    """RuntimeError unless the fixed draws give KNOWN_ANSWER on this machine; else the C library's version."""
    got = hashlib.sha256(_known_bytes()).hexdigest()
    if got != KNOWN_ANSWER:
        from invoera.arch.image import Refusal

        raise Refusal(f"this machine's draws differ from the known answer (C library {libc_version()}): "
                      "it must not score")
    return libc_version()


_started = None             # the pid of the process in which worker_start() passed: answer() samples only there
_mapped = None              # its executable mappings then (invoera.arch.image.executable_set)


def worker_start() -> str:
    """What a sampling worker runs before its first case: the image's maths settings, its barrier (which holds the
    dispatch check), then known_answer(); the C library's version, or RuntimeError (ours)."""
    from invoera.arch import image

    global _started, _mapped
    image.set_maths()
    image.check()
    version = known_answer()
    _mapped = image.executable_set()
    _started = os.getpid()
    return version
