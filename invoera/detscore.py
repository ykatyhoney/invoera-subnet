"""The deterministic scorer: the scores of invoera.scores for the remove, continue, state_loss and event scenarios
(tracks T2 to T4), computed so that every validator gets the same bits from the same files.

invoera.scores states each score and is exact on fractions.Fraction inputs; this module computes the same scores
from floats, the way validators score, and gives the same result on every platform. The no_stockout scenario (T1)
is not scored here yet: score_parts leaves its queries out.

What makes a part's value the same everywhere:
- Floats pass only through operations that IEEE 754 rounds correctly and that every supported platform does the
  same way: + - * / and sqrt of doubles, abs, comparisons, sorting, int to float of integers below 2**53, and
  math.fsum, which is exactly rounded on every Python version. The builtin sum is not used on floats (from Python
  3.12 it compensates, so 3.11 and 3.12 give different totals), nor any libm function (log, exp, pow, lgamma,
  dist, hypot): a square is x * x, a distance sqrt(fsum(d * d)).
- ln and exp are those of the standard library's decimal, in the context decimal_context() builds with every field
  given (nothing is taken from decimal.DefaultContext or the thread's current context). The General Decimal
  Arithmetic specification rounds each result correctly, so any conforming implementation gives the same digits.
  The 40-digit result becomes a float once, by float(), which rounds correctly.
- The Poisson reference runs in that context from p_0 = exp(-lam) by p_k = p_(k-1) * lam / k: no factorial, no
  large integer, one exp a call.
- After the parts everything is exact: totals and skills are fractions.Fraction of the parts' floats (exact), and
  micro() turns a skill into an integer.

What does not make it deterministic: the rounding to millionths. Two values that differ before micro() differ
after it whenever a multiple of 1e-6 lies between them, so the integers are exactly as deterministic as the values
above, no more. The rounding makes the published integer and the one decisions read the same number.

The tie rule of micro(): x * 10**6 is computed exactly and rounded half to even (Python's round of a Fraction), so
0.5 micro gives 0, 1.5 gives 2, 2.5 gives 2, -0.5 gives 0 and -1.5 gives -2.

Conditions checked (PlatformError):
- once per process (self_test): decimal is the C implementation (the pure-Python one is refused); a 64-bit build;
  Python's own correctly rounded float parser (float_repr_style "short"); ln and exp give the pinned digits on
  GOLDEN_LN and GOLDEN_EXP, and the kernels the pinned floats;
- on every score, in the scoring thread (check_environment): the processor rounds to nearest and does not flush
  subnormal results or inputs to zero (a library loaded later, or a worker thread, can change either).
platform_record() gives the Python and libmpdec versions, the implementation, the machine, the build's bits and the
float parser, for the week's record.

Faults: ScoreError (our own value outside the domain) and PlatformError share the base ScorerFault, which is not a
ValueError: neither is ever a miner's fault, so neither may be caught per miner. A case whose R0 side cannot be
computed fails check_scorable(record, truths) before any answer is scored; CaseScorer keeps that R0 side and scores
any number of answers against it.

Inputs: a miner's values come only from invoera.answers.parse_answer_file's ParsedAnswer (the scorers refuse anything
else, TypeError; one parsed for another case is our own wiring, ScoreError), read in the scenarios' shapes by
invoera.schema, which refuses (scores as malformed) any value that
is not an int or float, not finite, out of its range or subnormal. Our own values are checked here: a truth is an
integer from 0 to 2**53, a Poisson rate a float from 0 to POISSON_RATE_MAX. Every kernel (crps_fair, energy_fair,
variogram, block_loss, brier, log_loss, crps_poisson, revenue_paths) refuses a value that is not finite in any of its
arguments, an overflow inside it and a result that is not finite, so a NaN can never come out as a loss of 0. Every
part's two losses are checked finite and at least 0 on the way out. A failed check on our side raises ScoreError: it
is our bug, never the miner's.
"""
from __future__ import annotations

import decimal
import functools
import hashlib
import itertools
import math
import operator
import platform
import sys
from dataclasses import replace
from fractions import Fraction

from invoera import scores
from invoera.scores import MALFORMED_FACTOR, PROB_CLIP, POISSON_SIGMAS, Part
from invoera.answers import AnswerBindingError, ParsedAnswer, entries_for
from invoera.schema import others

PRECISION = 40                 # decimal digits of every decimal operation
EXPONENT_LIMIT = 999_999       # Emax and -Emin: valid on 32-bit and 64-bit builds, far beyond exp(-POISSON_RATE_MAX)
POISSON_RATE_MAX = 100_000.0   # the largest Poisson rate the reference takes (k runs to about rate + 12 sqrt(rate))
INT_EXACT = 2 ** 53            # integers up to this convert to float exactly
SCENARIOS = ("remove", "continue", "state_loss", "event")   # the scenarios scored here
MICRO = 10 ** 6

__all__ = ["decimal_context", "self_test", "ensure_platform", "platform_record", "crps_fair", "crps_poisson",
           "energy_fair", "variogram", "block_loss", "brier", "log_loss", "revenue_paths", "score_parts",
           "track_skills", "exact_track_skills", "micro", "PlatformError", "ScoreError", "ScorerFault",
           "CaseScorer", "check_scorable", "check_environment", "SCENARIOS", "POISSON_RATE_MAX"]


class ScorerFault(RuntimeError):
    """The scorer cannot give a result every validator would give. Never one miner's fault: it stops the week's
    scoring, it is never caught per miner. Deliberately not a ValueError."""


class PlatformError(ScorerFault):
    """This process (or this thread) cannot score deterministically: do not score."""


class ScoreError(ScorerFault):
    """One of our own values is outside the scorer's domain (a bug, or a case the scorer cannot take)."""


def _show(x) -> str:
    """A value for a message: never the digits of a huge integer (Python may refuse to print one), never long."""
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x) if abs(x) < 10 ** 30 else f"<an integer of {x.bit_length()} bits>"
    return repr(x)[:80] if isinstance(x, (float, bool, type(None))) else f"<{type(x).__name__}>"


def decimal_context() -> decimal.Context:
    """A new decimal context with every field given: the only context this subnet computes in.

    A new object each call, so no caller can change another's. Use its methods (ctx.ln, ctx.multiply,
    ctx.to_sci_string, ...), never Decimal operators or str() of a Decimal, which read the thread's current context
    (str takes its capitals from there).
    """
    return decimal.Context(prec=PRECISION, rounding=decimal.ROUND_HALF_EVEN, Emin=-EXPONENT_LIMIT,
                           Emax=EXPONENT_LIMIT, capitals=1, clamp=0, flags=[],
                           traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow,
                                  decimal.Underflow, decimal.Subnormal, decimal.Clamped, decimal.FloatOperation])


def _dec(x: float) -> decimal.Decimal:
    """The exact decimal value of a finite float (no context involved)."""
    return decimal.Decimal.from_float(x)


def _to_float(ctx: decimal.Context, d: decimal.Decimal, what: str) -> float:
    """float(d), refused when it overflows to inf or a non-zero value underflows to a subnormal or 0."""
    f = float(d)                           # inf and nan stay inf and nan
    if not math.isfinite(f) or (not d.is_zero() and abs(f) < sys.float_info.min):
        raise ScoreError(f"{what}: {ctx.to_sci_string(d)} does not fit a float")
    return f


def _check_float(x, what: str, lo: float, hi: float) -> float:
    if type(x) is int and not isinstance(x, bool) and lo <= x <= hi and abs(x) <= INT_EXACT:
        return float(x)
    if type(x) is not float or not lo <= x <= hi or (x != 0 and abs(x) < sys.float_info.min):   # nan, inf: range
        raise ScoreError(f"{what} must be a finite number from {lo} to {hi}, got {_show(x)}")
    return x


def _check_count(y, what: str) -> int:
    if type(y) is not int or not 0 <= y <= INT_EXACT:
        raise ScoreError(f"{what} must be an integer from 0 to 2**53, got {_show(y)}")
    return y


def _out(x: float, what: str) -> float:
    if type(x) is not float or not math.isfinite(x) or x < 0:
        raise ScoreError(f"{what}: a loss must be finite and at least 0, got {_show(x)}")
    return x


# The kernels. Each refuses (ScoreError) a non-finite number in any argument, an overflow inside, and a result that
# is not finite: a NaN must never come out as a loss of 0.

def _flat(x):
    """The numbers of a number or of nested lists and tuples of numbers, as one iterable."""
    if not isinstance(x, (list, tuple)):
        return (x,)
    if not x or not isinstance(x[0], (list, tuple)):
        return x
    return itertools.chain.from_iterable(map(_flat, x))


def _check_finite(x, what: str) -> None:
    """Every number in x a float or an int (not a bool) of at most 2**53 in size, every one finite, and their sizes
    summing to a finite float (one exactly rounded pass)."""
    values = _flat(x)
    if not isinstance(values, (list, tuple)):
        values = list(values)
    kinds = set(map(type, values))
    if not kinds <= {float, int}:
        raise ScoreError(f"{what}: a value that is not a float or an int ({sorted(k.__name__ for k in kinds)})")
    if int in kinds and any(abs(v) > INT_EXACT for v in values if type(v) is int):
        raise ScoreError(f"{what}: an integer above 2**53")
    try:
        total = math.fsum(map(abs, values))
    except (OverflowError, ValueError):
        total = math.inf
    if not math.isfinite(total):
        raise ScoreError(f"{what}: a value that is not finite, or too large to sum")


def _floor0(x: float) -> float:
    """A fair score that rounding took below 0 counts as 0; a NaN or an infinity is refused (max(0.0, nan) would
    give 0.0, the best loss there is)."""
    if not math.isfinite(x):
        raise ScoreError(f"a loss that is not finite: {_show(x)}")
    return x if x > 0 else 0.0


def _kernel(*positions: int):
    """Check the numeric arguments at positions, the result, and turn an overflow inside into ScoreError."""
    def wrap(fn):
        @functools.wraps(fn)
        def checked(*args):
            for i in positions:
                _check_finite(args[i], f"{fn.__name__} argument {i}")
            try:
                out = fn(*args)
            except OverflowError:
                raise ScoreError(f"{fn.__name__}: an overflow inside") from None
            _check_finite(out, f"{fn.__name__} result")
            return out
        return checked
    return wrap


@_kernel(0, 1)
def crps_fair(samples, y) -> float:
    """Fair CRPS of N >= 2 samples against y (invoera.scores.crps_fair); a value rounding below 0 counts as 0."""
    x = sorted(samples)
    n = len(x)
    if n < 2:
        raise ScoreError("fair CRPS needs at least 2 samples")
    accuracy = math.fsum(abs(v - y) for v in x) / n
    spread = math.fsum((2 * i - n - 1) * v for i, v in enumerate(x, start=1)) / (n * (n - 1))
    return _floor0(accuracy - spread)


def _dist(a, b) -> float:
    if len(a) != len(b):
        raise ScoreError(f"vectors of {len(a)} and {len(b)} values")
    d = list(map(operator.sub, a, b))
    return math.sqrt(math.fsum(map(operator.mul, d, d)))


def _energy_accuracy(samples, y) -> float:
    return math.fsum(_dist(x, y) for x in samples) / len(samples)


def _energy_spread(samples) -> float:
    n = len(samples)
    if n < 2:
        raise ScoreError("the fair energy score needs at least 2 samples")
    return math.fsum(_dist(samples[i], samples[j]) for i in range(n) for j in range(i + 1, n)) / (n * (n - 1))


@_kernel(0, 1)
def energy_fair(samples, y) -> float:
    """Fair energy score of N >= 2 vectors against y (invoera.scores.energy_fair); below 0 by rounding counts 0."""
    return _floor0(_energy_accuracy(samples, y) - _energy_spread(samples))


def _vs_means(samples) -> list[tuple[int, int, float]]:
    t, n = len(samples[0]), len(samples)
    cols = [[x[i] for x in samples] for i in range(t)]
    return [(i, j, math.fsum(map(math.sqrt, map(abs, map(operator.sub, cols[i], cols[j])))) / n)
            for i in range(t) for j in range(i + 1, t)]


def _vs_score(means, y) -> float:
    def term(i, j, z):
        e = math.sqrt(abs(y[i] - y[j])) - z
        return e * e / (j - i)
    return math.fsum(term(i, j, z) for i, j, z in means)


@_kernel(0, 1)
def variogram(samples, y) -> float:
    """Variogram score of order 1/2 (invoera.scores.variogram)."""
    return _vs_score(_vs_means(samples), y)


@_kernel(0, 1, 2)
def block_loss(paths, truths, lam) -> float:
    """invoera.scores.block_loss: mean over the truth draws of ES_F over each whole matrix plus lam x the row-wise
    variogram scores."""
    flat = [tuple(v for row in m for v in row) for m in paths]
    spread = _energy_spread(flat)
    rows = len(paths[0])
    means = [_vs_means([m[r] for m in paths]) for r in range(rows)] if lam else []
    losses = []
    for y in truths:
        loss = _floor0(_energy_accuracy(flat, tuple(v for row in y for v in row)) - spread)
        if lam:
            loss += lam * math.fsum(_vs_score(means[r], y[r]) for r in range(rows))
        losses.append(loss)
    return math.fsum(losses) / len(truths)


@_kernel(0, 1)
def brier(prob, ys) -> float:
    """Mean Brier score of one probability over the truth draws (each 0 or 1)."""
    return math.fsum((prob - y) * (prob - y) for y in ys) / len(ys)


@_kernel(0, 1)
def log_loss(prob, ys) -> float:
    """Mean log loss of one probability clipped to [PROB_CLIP, 1 - PROB_CLIP] over the truth draws (0 or 1), with
    ln taken in decimal_context()."""
    p = min(max(prob, PROB_CLIP), 1 - PROB_CLIP)
    ones = sum(1 for y in ys if y)
    ctx = decimal_context()
    total = ctx.add(ctx.multiply(ones, ctx.ln(_dec(p))), ctx.multiply(len(ys) - ones, ctx.ln(_dec(1 - p))))
    return _to_float(ctx, ctx.minus(ctx.divide(total, len(ys))), "log loss")


@_kernel(0, 1)
def crps_poisson(lam, y) -> float:
    """CRPS of Poisson(lam) against y, the sum over k >= 0 of (F(k) - 1{k >= y})^2, in decimal_context().

    k runs from 0 to K = floor(lam) + ceil(POISSON_SIGMAS * sqrt(lam)) + 30, with p_0 = exp(-lam) and
    p_k = p_(k-1) * lam / k; each k beyond K below y adds 1 (F is 1 there to far below a double's precision), each
    k beyond K at or above y adds nothing. lam must be a float (or integer) from 0 to POISSON_RATE_MAX: a larger
    rate raises ScoreError rather than spend unbounded time (about 0.2 s at the bound). y is an integer from 0 to
    2**53.
    """
    lam = _check_float(lam, "Poisson rate", 0.0, POISSON_RATE_MAX)
    y = _check_count(y, "truth")
    if lam == 0:
        return float(y)
    big_k = math.floor(lam) + math.ceil(POISSON_SIGMAS * math.sqrt(lam)) + 30
    ctx = decimal_context()
    rate = _dec(lam)
    p = ctx.exp(ctx.minus(rate))
    cdf = total = decimal.Decimal(0)
    for k in range(big_k + 1):
        if k:
            p = ctx.divide(ctx.multiply(p, rate), k)
        cdf = ctx.add(cdf, p)
        gap = ctx.subtract(cdf, 1) if k >= y else cdf
        total = ctx.add(total, ctx.multiply(gap, gap))
    if y > big_k + 1:
        total = ctx.add(total, y - big_k - 1)
    return _to_float(ctx, total, "Poisson CRPS")


@_kernel(1)
def revenue_paths(record, units_paths, h: int) -> list[list[float]]:
    """invoera.scores.revenue_paths with exactly rounded sums."""
    days = [record.days + j for j in range(h)]
    price = [[record.price_at(p, scores._first_slot(record, d)) for d in days] for p in record.products]
    n_p = len(record.products)
    return [[math.fsum(units[i][j] * price[i][j] for i in range(n_p)) for j in range(h)] for units in units_paths]


# The parts of each scenario, as invoera.scores computes them.

def _floats(x):
    """A nested list or tuple of checked answer values, as lists of floats (ints below 2**53 convert exactly)."""
    return [_floats(v) for v in x] if isinstance(x, (list, tuple)) else float(x)


def _scaled(matrix, scales):
    if len(matrix) != len(scales):
        raise ScoreError(f"{len(matrix)} rows for {len(scales)} scales")
    return [[float(v) / s for v in row] for row, s in zip(matrix, scales)]


# Each scenario's parts, split in two: the R0 side, computed once per case (it does not depend on the answer), and
# the model side, computed per answer. _prep_<scenario>(record, q, truth) returns ([(part, identifiable, R0 loss)],
# model), model(answer entry) giving the model's loss for each of those parts, in the same order.

def _prep_remove(record, q, y):
    rows = others(record, q["p"])
    scales = [scores.scale(record, x) for x in rows]
    truth = [_scaled([[_check_count(v, "truth") for v in r] for r in y["units"]], scales)]
    lam = scores.LAMBDA_VS["remove"]
    r0_units, r0_lost = scores.r0_remove(record, q)
    point = _scaled(r0_units, scales)
    ident = scores.remove_identifiable(record, q)
    refs = [("units", ident, block_loss([point, point], truth, lam))]
    if record.has_baskets:
        d = scores.daily_scale(record, q["p"])
        lost = _check_count(y["lost"], "truth")
        refs.append(("lost", ident, abs(r0_lost - lost) / d))

    def model(a):
        out = [block_loss([_scaled(m, scales) for m in _floats(a["units"])], truth, lam)]
        if record.has_baskets:
            out.append(crps_fair(_floats(a["lost"]), lost) / d)
        return out
    return refs, model


def _continue_blocks(record, h, units_paths, cost_paths, scales, s_r):
    return {"units": [_scaled(m, scales) for m in units_paths],
            "revenue": [[[v / s_r for v in r]] for r in revenue_paths(record, units_paths, h)],
            "cost": [[[float(v) / s_r for v in c]] for c in cost_paths]}


def _prep_continue(record, q, futures):
    h = q["h"]
    lam = scores.LAMBDA_VS[h]
    scales = [scores.daily_scale(record, p) for p in record.products]
    s_r = scores.revenue_scale(record)

    def counts(xs):
        return [_check_count(v, "truth") for v in xs]
    truth = {"units": [_scaled([counts(r) for r in f["units"]], scales) for f in futures],
             "revenue": [[[v / s_r for v in counts(f["revenue"])]] for f in futures],
             "cost": [[[v / s_r for v in counts(f["cost"])]] for f in futures]}
    r0 = scores.r0_continue(record, q)
    ref = _continue_blocks(record, h, [[[float(v) for v in row] for row in u] for u, _ in r0], [c for _, c in r0],
                           scales, s_r)
    parts = ("units", "revenue", "cost")

    def model(a):
        mod = _continue_blocks(record, h, _floats(a["units"]), _floats(a["cost"]), scales, s_r)
        return [block_loss(mod[part], truth[part], lam) for part in parts]
    return [(part, True, block_loss(ref[part], truth[part], lam)) for part in parts], model


def _prep_state_loss(record, q, y):
    groups: dict = {}                       # identifiable -> [(product index, truth, its scale, R0 loss)]
    for i, p in enumerate(record.products):
        d = scores.LOSS_DAYS * scores.daily_scale(record, p)
        truth = _check_count(y[i], "truth")
        kind, value = scores.r0_state_loss(record, p, q["from_d"])
        ref = float(abs(value - truth)) if kind == "point" else crps_poisson(float(value), truth)
        groups.setdefault(len(record.counts[p]) >= 2, []).append((i, truth, d, ref / d))
    order = sorted(groups, reverse=True)

    def model(a):
        loss = _floats(a["loss"])
        return [math.fsum(crps_fair([path[i] for path in loss], truth) / d for i, truth, d, _ in groups[ident])
                for ident in order]
    return [("loss", ident, math.fsum(r for *_, r in groups[ident])) for ident in order], model


def _prep_event(record, q, ys):
    ys = [_check_count(v, "truth") for v in ys]
    p0 = _check_float(scores.r0_event(record, q), "R0 probability", 0.0, 1.0)

    def model(a):
        prob = float(a)
        return [brier(prob, ys), log_loss(prob, ys)]
    return [("brier", True, brier(p0, ys)), ("log", True, log_loss(p0, ys))], model


_PREP = {"remove": _prep_remove, "continue": _prep_continue, "state_loss": _prep_state_loss, "event": _prep_event}


class CaseScorer:
    """One case and its truths, ready to score answers: the R0 side is computed (and checked) here, once.

    CaseScorer(record, truths) raises ScoreError when the case cannot be scored at all (a Poisson rate above
    POISSON_RATE_MAX, a truth above 2**53, a loss that is not finite): that is a fault of the case, never of an
    answer, so it is found before any miner is scored (check_scorable). parts(answer) scores one answer.
    """

    def __init__(self, record, truths: dict):
        check_environment()
        ensure_platform()
        self.record = record
        self.queries = []
        for q in record.queries:
            if q["scenario"] in _PREP:
                refs, model = _PREP[q["scenario"]](record, q, truths[q["id"]])
                refs = [(part, ident, _out(ref, f"{q['id']} {part} R0")) for part, ident, ref in refs]
                self.queries.append((q, refs, model))

    def parts(self, answer: ParsedAnswer) -> list[Part]:
        """Every part of every remove, continue, state_loss and event query, for this answer: parse_answer_file's
        ParsedAnswer for this case (anything else: TypeError; one parsed for another case: ScoreError, our wiring).
        A missing or malformed answer to a query scores MALFORMED_FACTOR x R0 on each of its parts; an answer that
        voids the case does so on every query."""
        check_environment()
        try:
            given = entries_for(answer, self.record)
        except AnswerBindingError as e:
            raise ScoreError(str(e)) from None
        out = []
        for q, refs, model in self.queries:
            a = given[q["id"]]
            models = [None] * len(refs) if a is None else model(a)
            if len(models) != len(refs):
                raise ScoreError(f"{q['id']}: {len(models)} model parts for {len(refs)} R0 parts")
            for (part, ident, ref), m in zip(refs, models):
                m = MALFORMED_FACTOR * ref if m is None else _out(m, f"{q['id']} {part}")
                out.append(Part(q["id"], q["scenario"], part, q.get("h"), ident, m, ref))
        return out


def check_scorable(record, truths: dict) -> CaseScorer:
    """Raise ScoreError if the case cannot be scored whatever the answer (its R0 side fails); else its scorer.
    Run it over every case when a set is opened, before any miner is scored."""
    return CaseScorer(record, truths)


def score_parts(record, answer: ParsedAnswer, truths: dict) -> list[Part]:
    """Every part of every remove, continue, state_loss and event query of one case, scored against its truth:
    the parts invoera.scores.score_parts gives for those queries, computed deterministically. No_stockout queries
    are left out. CaseScorer(record, truths).parts(answer); a validator scoring many answers to one case keeps the
    CaseScorer, so the R0 side is computed once.

    answer is invoera.answers.parse_answer_file's ParsedAnswer for this record; truths are check_truth's. Checks the
    platform first (PlatformError).
    """
    return CaseScorer(record, truths).parts(answer)


def micro(x) -> int:
    """x in millionths, as an integer: x * 10**6 computed exactly, rounded half to even."""
    if isinstance(x, float) and not math.isfinite(x):
        raise ScoreError(f"micro: {_show(x)} is not finite")
    return round(Fraction(x) * MICRO)


def exact_track_skills(cases, identifiable_only: bool = False) -> dict:
    """invoera.scores.track_skills on parts from score_parts, in exact arithmetic: {track: Fraction}.

    Each part's floats become exact fractions, so totals, ratios and the weighted means are exact and do not depend
    on the order of the cases.
    """
    exact = [(group, [replace(x, model=Fraction(x.model), reference=Fraction(x.reference)) for x in parts])
             for group, parts in cases]
    return scores.track_skills(exact, identifiable_only)


def track_skills(cases, identifiable_only: bool = False) -> dict:
    """{track: skill in millionths}: micro() of exact_track_skills, the only rounding."""
    return {track: micro(s) for track, s in exact_track_skills(cases, identifiable_only).items()}


# The platform: checked once per process, before the first score.

GOLDEN_LN = ("0.001", "0.999", "0.5", "0.1", "0.3", "0.7", "0.9", "1", "2", "10",
             "0x1.0000000000001p+0", "0x1.0000000000002p+0", "0x1.000000000000ap+0", "0x1.fffffffffffffp-1",
             "0x1.ffffffffffffep-1", "0x1.ffffffffffff6p-1", "0x1.0p-1022", "0x0.0000000000001p-1022",
             "0x1.fffffffffffffp+1023", "0x1.0624dd2f1a9fcp-10", "0x1.ff7ced916872bp-1",
             # the hardest to round at 40 digits of 60,000 draws in [0.001, 0.999]
             "0x1.067c8728fcd7ep-1", "0x1.70fa6617c1537p-1", "0x1.c2801b4789af4p-3", "0x1.7340a9a0c10c4p-1",
             "0x1.c1d273fb638c0p-1", "0x1.89ec25dda657fp-2", "0x1.d1ef094a70cddp-1", "0x1.5615c54056bbcp-1",
             "0x1.8ebc139859cc9p-1", "0x1.76417cd0bbfc9p-1", "0x1.051a77bd50056p-1", "0x1.d211fdff3fe83p-2")
GOLDEN_EXP = ("0", "-1e-6", "-0.25", "-1", "-2.5", "-30", "-100", "-745", "-10000", "-100000",
              "0x1.0000000000001p-53", "-0x1.0000000000001p-53", "0x1.8p-53", "-0x1.8p-53", "0x1.4p-52",
              "0x1p-60", "-0x1p-60", "0x1.62e42fefa39efp-1", "-0x1.62e42fefa39efp+9", "1", "709.78",
              # the hardest to round at 40 digits of 60,000 draws in [-1e5, 0]
              "-0x1.3be5a265335c5p+5", "-0x1.98ef443d7cadfp+14", "-0x1.88f339584ad44p+1", "-0x1.859bfa8f8333dp+16",
              "-0x1.7111849879be6p+16", "-0x1.600c15bfeb2e0p+5", "-0x1.0b8bb3bf43f80p+5", "-0x1.8616a196232e9p+15",
              "-0x1.043589d8a51d7p+15", "-0x1.663ed26b8cf79p+5", "-0x1.dbf2ae966d7ffp+14", "-0x1.1fe51aaa7770cp+11")
# sha256 of the lines "ln <input> <result>" and "exp <input> <result>", joined by newlines
GOLDEN_SHA256 = "6af53842d08f6634328134176433818a39318bdd1915c9e25cb313220ddf58c2"
# kernels on fixed inputs, as float.hex
GOLDEN_KERNELS = {"crps_fair": "0x1.08561efb89523p-1", "crps_poisson": "0x1.d4b5fcc87faddp-1",
                  "crps_poisson_big": "0x1.1149fb0fb8e9bp+5", "log_loss": "0x1.6424e8874e57fp-1",
                  "brier": "0x1.ffffffffffffep-3", "block_loss": "0x1.2842b2df3486cp+2"}


def _golden_input(s: str) -> decimal.Decimal:
    return _dec(float.fromhex(s)) if s.startswith(("0x", "-0x")) else decimal.Decimal(s)


def golden_lines() -> list[str]:
    """The lines GOLDEN_SHA256 hashes, as this platform computes them."""
    ctx = decimal_context()
    text = ctx.to_sci_string               # str() would read the thread's context (its capitals)
    return ([f"ln {s} {text(ctx.ln(_golden_input(s)))}" for s in GOLDEN_LN]
            + [f"exp {s} {text(ctx.exp(_golden_input(s)))}" for s in GOLDEN_EXP])


def golden_kernels() -> dict:
    """The kernels GOLDEN_KERNELS pins, as this platform computes them (float.hex)."""
    xs = [(i * 37 % 53) / 10 for i in range(1, 41)]
    paths = [[[(i * 7 + j * 3 + r) % 11 * 0.25 for j in range(6)] for r in range(2)] for i in range(5)]
    truth = [[[(j * 5 + r) % 7 * 0.5 for j in range(6)] for r in range(2)]]
    return {"crps_fair": crps_fair(xs, 2.0).hex(), "crps_poisson": crps_poisson(3.7, 2).hex(),
            "crps_poisson_big": crps_poisson(2345.5, 2290).hex(), "log_loss": log_loss(0.3, [1, 0, 0, 1, 0]).hex(),
            "brier": brier(0.3, [1, 0, 0, 1, 0]).hex(), "block_loss": block_loss(paths, truth, 1.0).hex()}


def _rounds_to_nearest() -> bool:
    """True when the processor rounds float results to nearest, ties to even (the only mode IEEE results are pinned
    for); values made at run time, so nothing is folded at compile time."""
    one, tiny = float(len("a")), float.fromhex("0x1p-53")
    third = 3 * tiny / 2                   # 1.5 units of the last place below 1: nearest rounds away from 1
    return one + third == one + 2 * tiny and -one - third == -one - 2 * tiny   # upward, downward, toward 0 fail


def check_environment() -> None:
    """The floating-point environment of the calling thread: round to nearest, no flush-to-zero, no
    denormals-are-zero. Cheap (well under a microsecond), so it runs on every score, in the thread that scores:
    a library loaded later, or a worker thread, can change either."""
    if _flushes_to_zero():
        raise PlatformError("the processor flushes subnormal floats to zero in this thread (a library turned on "
                            "flush-to-zero or denormals-are-zero)")
    if not _rounds_to_nearest():
        raise PlatformError("the processor does not round to nearest in this thread (a library changed the "
                            "rounding mode)")


def _flushes_to_zero() -> bool:
    """True when the processor flushes subnormal results or treats subnormal inputs as zero."""
    smallest_normal, two = float.fromhex("0x1p-1022"), float(len("ab"))   # values made at run time, not folded
    half = smallest_normal / two           # a subnormal: flush-to-zero makes it 0
    return half * two != smallest_normal   # denormals-are-zero reads half as 0 here


def self_test() -> None:
    """Refuse (PlatformError) to score where results could differ from other validators'."""
    try:
        import _decimal
    except ImportError:
        raise PlatformError("decimal is not the C implementation (_decimal is missing)") from None
    if decimal.Context is not _decimal.Context or decimal.Decimal is not _decimal.Decimal:
        raise PlatformError("decimal is not the C implementation")
    if sys.maxsize <= 2 ** 32:
        raise PlatformError("a 32-bit build (its float arithmetic can round twice)")
    if sys.float_repr_style != "short":
        raise PlatformError("this Python parses floats with the platform's strtod, not its own correctly rounded "
                            "parser")
    check_environment()
    digest = hashlib.sha256("\n".join(golden_lines()).encode()).hexdigest()
    if digest != GOLDEN_SHA256:
        raise PlatformError(f"decimal's ln or exp differs from the pinned digits (libmpdec "
                            f"{decimal.__libmpdec_version__})")
    if golden_kernels() != GOLDEN_KERNELS:
        raise PlatformError("a scoring kernel differs from its pinned value")


_checked = False


def ensure_platform() -> None:
    """self_test once per process."""
    global _checked
    if not _checked:
        self_test()
        _checked = True


def platform_record() -> dict:
    """What a week's record holds about the scoring platform."""
    import _decimal
    return {"python": platform.python_version(), "libmpdec": decimal.__libmpdec_version__,
            "decimal": "C" if decimal.Context is _decimal.Context else "Python", "machine": platform.machine(),
            "bits": 64 if sys.maxsize > 2 ** 32 else 32, "float_repr": sys.float_repr_style}
