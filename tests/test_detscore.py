"""The deterministic scorer (invoera.detscore): the same values as invoera.scores, pinned bits, the decimal context,
the platform checks, the float boundary and the miner's untrusted values."""
from __future__ import annotations

import ast
import copy
import decimal
import hashlib
import inspect
import json
import math
import platform
import random
import subprocess
import sys
import textwrap
from fractions import Fraction as F
from pathlib import Path

import pytest

from invoera import detscore, scores
from invoera.detscore import PlatformError, ScoreError
from invoera.schema import _number_ok, case_hash as detscore_case_hash, check_case as scores_check_case
from invoera.answers import AnswerBindingError, parse_answer_file
from invoera.schema import _read_answer, check_truth, load_case
from parsed_answer import parsed

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "invoera" / "schema"

# Every part of the toy case's remove, continue, state_loss and event queries: (query, part, model, R0), float.hex.
GOLDEN_PARTS = [
    ("q_5", "units", "0x1.b2f718b449ef0p+2", "0x1.1a827999fcef3p+4"),
    ("q_5", "lost", "0x1.2421b619259f0p-3", "0x1.eb851eb851eb8p-3"),
    ("q_1", "units", "0x1.3e1154a3d9819p+2", "0x1.ba37f72382037p+2"),
    ("q_1", "revenue", "0x1.ce9d1e3baf58fp+0", "0x1.e3760418fb0dcp+0"),
    ("q_1", "cost", "0x1.65e0368ef1400p+5", "0x1.41562915ba7e8p+2"),
    ("q_6", "loss", "0x1.d64eeb2b64b3bp-5", "0x1.b101767dce434p-3"),
    ("q_3", "brier", "0x1.0a3d70a3d70a4p-2", "0x1.68db8bac710cap-2"),
    ("q_3", "log", "0x1.6d577f5b0fa65p-1", "0x1.e9cab5e39100bp-1"),
    ("q_8", "brier", "0x1.47ae147ae147cp-9", "0x1.23456789abcdfp-8"),
    ("q_8", "log", "0x1.a431d5bcc193ep-5", "0x1.1a9844eb18ef0p-4"),
]
GOLDEN_SKILLS = {"T2": 510372, "T3": -1826268, "T4": 493891}

# The digits of a few golden lines, written out (the rest are pinned by GOLDEN_SHA256).
GOLDEN_SAMPLE = ["ln 0.001 -6.907755278982137052053974364053092622803",
                 "ln 0.5 -0.6931471805599453094172321214581765680755",
                 "exp -0x1.1fe51aaa7770cp+11 5.630357696359745448588497228870681888986E-1001"]


def toy():
    record = load_case(TOY / "toy_case_1.json")
    answer = json.loads((TOY / "toy_answer_1.json").read_text())
    truths = check_truth(record, json.loads((TOY / "toy_truth_1.json").read_text()))
    return record, answer, truths


def as_hex(parts):
    return [(p.qid, p.part, p.model.hex(), p.reference.hex()) for p in parts]


def run_python(code: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter that imports this checkout's invoera."""
    return subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code],
                          capture_output=True, text=True, timeout=120)


# Same values as invoera.scores, and pinned bits.

def test_golden_parts_and_skills_are_pinned_bit_for_bit():
    record, answer, truths = toy()
    parts = detscore.score_parts(record, parsed(answer, record), truths)
    assert as_hex(parts) == GOLDEN_PARTS
    assert detscore.track_skills([("g", parts)]) == GOLDEN_SKILLS


def test_parts_agree_with_the_stated_scores():
    record, answer, truths = toy()
    want = [p for p in scores.score_parts(record, parsed(answer, record), truths) if p.scenario in detscore.SCENARIOS]
    got = detscore.score_parts(record, parsed(answer, record), truths)
    assert [(p.qid, p.part, p.identifiable) for p in got] == [(p.qid, p.part, p.identifiable) for p in want]
    for g, w in zip(got, want):
        assert g.model == pytest.approx(w.model, rel=1e-12) and g.reference == pytest.approx(w.reference, rel=1e-12)


def test_parts_agree_on_simulated_shops_answered_by_the_panel():
    pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "tests"))
    import baseline_world as bw
    from invoera.baselines import entries
    for seed in (1, 2):
        _, truths, record = bw.make(seed)
        for name in ("T2-share", "T4-clim", "T3-snaive"):
            answer = parsed(entries.answer(name, record, seed), record)
            want = [p for p in scores.score_parts(record, answer, truths) if p.scenario in detscore.SCENARIOS]
            got = detscore.score_parts(record, answer, truths)
            assert len(got) == len(want) > 0
            for g, w in zip(got, want):
                assert g.model == pytest.approx(w.model, rel=1e-12, abs=1e-15)
                assert g.reference == pytest.approx(w.reference, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("samples, y, fair", [
    ([3] * 100, 5, 2), ([0, 2], 1, 0), ([0, 2], 5, 3), ([0] * 50 + [2] * 50, 1, F(49, 99)),
    (list(range(100)), 0, F(98, 3)), ([0] + [4] * 99, 4, 0)])
def test_crps_fair_closed_form(samples, y, fair):
    assert detscore.crps_fair([float(v) for v in samples], y) == pytest.approx(float(fair), rel=1e-15, abs=1e-15)


def test_brier_and_log_loss_closed_form():
    assert detscore.brier(0.25, [1, 0, 0, 0]) == 3 / 16
    assert detscore.log_loss(0.5, [1, 0]) == math.log(2)            # ln 2, correctly rounded
    assert detscore.log_loss(0.0, [1]) == float(-decimal.Context(prec=60).ln(decimal.Decimal("0.001")))
    assert detscore.energy_fair([(0.0, 0.0), (3.0, 4.0)], (3.0, 0.0)) == (3 + 4) / 2 - 5 / 2


def test_no_stockout_queries_are_left_out():
    record, answer, truths = toy()
    assert {p.scenario for p in detscore.score_parts(record, parsed(answer, record), truths)} == set(detscore.SCENARIOS)
    assert any(q["scenario"] == "no_stockout" for q in record.queries)


# the decimal context, every field given.

def test_context_fields_are_all_explicit():
    ctx = detscore.decimal_context()
    assert (ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax, ctx.capitals, ctx.clamp) == (
        40, decimal.ROUND_HALF_EVEN, -999_999, 999_999, 1, 0)
    assert not any(ctx.flags.values())
    assert {s for s, on in ctx.traps.items() if on} == {
        decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow, decimal.Underflow, decimal.Subnormal,
        decimal.Clamped, decimal.FloatOperation}
    assert detscore.decimal_context() is not ctx


def _names_used(module) -> set[str]:
    """Every attribute and name the module's code uses (docstrings and comments are not code)."""
    tree = ast.parse(inspect.getsource(module))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            out.add(node.attr)
            if isinstance(node.value, ast.Name):
                out.add(f"{node.value.id}.{node.attr}")
        elif isinstance(node, ast.Name):
            out.add(node.id)
    return out


def test_module_never_reads_a_shared_context():
    used = _names_used(detscore)
    assert not used & {"getcontext", "setcontext", "localcontext", "DefaultContext", "BasicContext", "ExtendedContext"}


def test_changed_default_and_current_contexts_change_nothing():
    record, answer, truths = toy()
    want = as_hex(detscore.score_parts(record, parsed(answer, record), truths))
    out = run_python(textwrap.dedent(f"""
        import decimal, json
        decimal.DefaultContext.prec = 7
        decimal.DefaultContext.rounding = decimal.ROUND_DOWN
        decimal.DefaultContext.Emax = 9
        decimal.DefaultContext.traps[decimal.Inexact] = True
        decimal.DefaultContext.flags[decimal.Inexact] = True
        decimal.DefaultContext.traps[decimal.InvalidOperation] = False
        decimal.DefaultContext.Emin = -9
        decimal.DefaultContext.capitals = 0
        decimal.DefaultContext.clamp = 1
        c = decimal.getcontext()
        c.prec = 3; c.rounding = decimal.ROUND_UP; c.traps[decimal.FloatOperation] = True; c.Emin = -5
        from invoera import detscore
        from invoera.schema import load_case, check_truth
        r = load_case({str(TOY / 'toy_case_1.json')!r})
        from invoera.answers import parse_answer_file
        a = parse_answer_file(open({str(TOY / 'toy_answer_1.json')!r}, 'rb').read(), r)
        t = check_truth(r, json.load(open({str(TOY / 'toy_truth_1.json')!r})))
        ps = detscore.score_parts(r, a, t)
        print(json.dumps([[p.qid, p.part, p.model.hex(), p.reference.hex()] for p in ps]))
        print(json.dumps(detscore.track_skills([("g", ps)])))
        print(decimal.getcontext().prec, decimal.Context().prec)
        x = detscore.decimal_context()
        print(json.dumps([x.prec, str(x.rounding), x.Emin, x.Emax, x.capitals, x.clamp,
                          sorted(k.__name__ for k, v in x.flags.items() if v),
                          sorted(k.__name__ for k, v in x.traps.items() if v)]))
    """))
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert [tuple(x) for x in json.loads(lines[0])] == want
    assert json.loads(lines[1]) == GOLDEN_SKILLS
    assert lines[2] == "3 7"                       # the changes were in force
    assert json.loads(lines[3]) == [40, "ROUND_HALF_EVEN", -999_999, 999_999, 1, 0, [],
                                    ["Clamped", "DivisionByZero", "FloatOperation", "InvalidOperation", "Overflow",
                                     "Subnormal", "Underflow"]]


# the Poisson reference without factorials.

@pytest.mark.parametrize("lam", [1e-6, 0.03, 0.25, 1.0, 3.7, 12.5, 80.0, 999.5, 2345.5])
def test_crps_poisson_agrees_with_the_stated_score(lam):
    for y in sorted({0, 1, int(lam), int(lam) + 3, int(2 * lam) + 40, 10 ** 6}):
        assert detscore.crps_poisson(lam, y) == pytest.approx(scores.crps_poisson(lam, y), rel=1e-12, abs=1e-15)


def test_crps_poisson_closed_forms_and_bounds():
    assert detscore.crps_poisson(0.0, 7) == 7.0
    # Poisson(lam) against y = 0: sum_k (F(k) - 1)^2; at lam -> small it is (1 - e^-lam)^2 + ...
    lam = 1e-3
    exact = float(decimal.Context(prec=50).power(1 - decimal.Context(prec=50).exp(decimal.Decimal(-lam)), 2))
    assert detscore.crps_poisson(lam, 0) == pytest.approx(exact, rel=1e-3)
    assert detscore.crps_poisson(detscore.POISSON_RATE_MAX, 100_000) > 0
    for bad in (detscore.POISSON_RATE_MAX * (1 + 1e-15), math.inf, math.nan, -1.0, 5e-324, 10 ** 400, True, "3"):
        with pytest.raises(ScoreError):
            detscore.crps_poisson(bad, 0)
    for bad in (-1, 2 ** 53 + 1, 1.5, True):
        with pytest.raises(ScoreError):
            detscore.crps_poisson(2.0, bad)


def test_no_factorial_lgamma_or_libm_on_the_path():
    used = _names_used(detscore)
    assert not used & {"factorial", "lgamma", "math.log", "math.exp", "math.pow", "math.dist", "math.hypot",
                       "math.log1p", "math.expm1", "statistics", "sum.__call__"}
    # the only powers are of integer constants
    for node in ast.walk(ast.parse(inspect.getsource(detscore))):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            assert isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)


def test_no_builtin_sum_of_floats():
    """sum() is used only to count (on integers); floats go through math.fsum."""
    tree = ast.parse(inspect.getsource(detscore))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sum"]
    assert len(calls) == 1 and ast.unparse(calls[0]) == "sum((1 for y in ys if y))"


def test_crps_poisson_at_its_bound_is_bounded_in_time():
    import time
    t0 = time.perf_counter()
    detscore.crps_poisson(detscore.POISSON_RATE_MAX, 99_000)
    assert time.perf_counter() - t0 < 5


# implementation, golden digits, version.

def test_self_test_passes_here_and_the_record_names_the_platform():
    detscore.self_test()
    rec = detscore.platform_record()
    assert rec == {"python": platform.python_version(), "libmpdec": decimal.__libmpdec_version__, "decimal": "C",
                   "machine": platform.machine(), "bits": 64, "float_repr": "short"}


@pytest.mark.parametrize("attr, value, why", [("maxsize", 2 ** 31 - 1, "32-bit"), ("float_repr_style", "legacy",
                                                                                     "strtod")])
def test_platforms_the_golden_values_cannot_see_are_refused(monkeypatch, attr, value, why):
    monkeypatch.setattr(sys, attr, value)
    with pytest.raises(PlatformError, match=why):
        detscore.self_test()


def test_golden_lines_are_what_the_pure_python_decimal_computes():
    """Two implementations agree on every golden line: with correct rounding there is one right answer."""
    import _pydecimal
    ctx = _pydecimal.Context(prec=40, rounding=_pydecimal.ROUND_HALF_EVEN, Emin=-999_999, Emax=999_999,
                             capitals=1, clamp=0, flags=[], traps=[])

    def inp(s):
        return _pydecimal.Decimal.from_float(float.fromhex(s)) if s.startswith(("0x", "-0x")) else _pydecimal.Decimal(s)
    lines = ([f"ln {s} {ctx.ln(inp(s))}" for s in detscore.GOLDEN_LN]
             + [f"exp {s} {ctx.exp(inp(s))}" for s in detscore.GOLDEN_EXP])
    assert lines == detscore.golden_lines()
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == detscore.GOLDEN_SHA256
    assert set(GOLDEN_SAMPLE) <= set(lines)
    assert len(lines) == 66


@pytest.mark.parametrize("swap", ['sys.modules["_decimal"] = None',
                                  'import _pydecimal; sys.modules["decimal"] = _pydecimal'])
def test_pure_python_decimal_is_refused(swap):
    """Refused whether _decimal is missing (decimal falls back) or decimal itself is the pure-Python module."""
    out = run_python(swap + "\n" + textwrap.dedent("""
        import decimal, _pydecimal
        assert decimal.Context is _pydecimal.Context
        from invoera import detscore
        try:
            detscore.ensure_platform()
        except detscore.PlatformError as e:
            print("refused:", e)
    """))
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("refused: decimal is not the C implementation")


def test_a_wrong_digit_or_kernel_is_refused(monkeypatch):
    monkeypatch.setattr(detscore, "GOLDEN_SHA256", "0" * 64)
    with pytest.raises(PlatformError, match="pinned digits"):
        detscore.self_test()
    monkeypatch.undo()
    monkeypatch.setattr(detscore, "GOLDEN_KERNELS", {**detscore.GOLDEN_KERNELS, "brier": "0x1p-2"})
    with pytest.raises(PlatformError, match="kernel"):
        detscore.self_test()


def test_scoring_runs_the_self_test_first(monkeypatch):
    record, answer, truths = toy()
    monkeypatch.setattr(detscore, "_checked", False)
    monkeypatch.setattr(detscore, "GOLDEN_SHA256", "0" * 64)
    with pytest.raises(PlatformError):
        detscore.score_parts(record, parsed(answer, record), truths)


# the float boundary and flush-to-zero.

def test_no_library_imported_by_the_scorer_or_the_panel_turned_on_flush_to_zero():
    import invoera.baselines  # noqa: F401
    import invoera.scorecheck  # noqa: F401
    for name in ("numpy", "lightgbm"):
        try:
            __import__(name)
        except ImportError:
            pass
    assert not detscore._flushes_to_zero()
    detscore.self_test()


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64") or not sys.platform.startswith("linux"),
                    reason="sets the SSE control register through glibc's fenv_t layout (x86-64 Linux only)")
@pytest.mark.parametrize("mask", [0x8000, 0x40, 0x8040], ids=["FTZ", "DAZ", "both"])
def test_flush_to_zero_turned_on_by_a_library_is_refused(mask):
    out = run_python(f"MASK = {mask}\n" + textwrap.dedent("""
        import ctypes, struct
        libm = ctypes.CDLL("libm.so.6")
        env = ctypes.create_string_buffer(64)
        assert libm.fegetenv(env) == 0
        raw = bytearray(env.raw)
        struct.pack_into("<I", raw, 28, struct.unpack_from("<I", raw, 28)[0] | MASK)   # MXCSR FTZ 0x8000, DAZ 0x40
        assert libm.fesetenv(ctypes.create_string_buffer(bytes(raw), 64)) == 0
        from invoera import detscore
        try:
            detscore.ensure_platform()
        except detscore.PlatformError as e:
            print("refused:", e)
    """))
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("refused: the processor flushes subnormal floats")


def test_decimal_to_float_overflow_and_underflow_are_refused():
    ctx = detscore.decimal_context()
    assert detscore._to_float(ctx, decimal.Decimal("2.5"), "x") == 2.5
    assert detscore._to_float(ctx, decimal.Decimal(0), "x") == 0.0
    for bad in ("1e999", "1e-400", "1e-310", "Infinity", "NaN"):
        with pytest.raises(ScoreError):
            detscore._to_float(ctx, decimal.Decimal(bad), "x")


@pytest.mark.parametrize("bad", [math.inf, math.nan, -1e-9])
def test_a_loss_outside_its_range_fails_loudly(monkeypatch, bad):
    record, answer, truths = toy()
    monkeypatch.setattr(detscore, "brier", lambda prob, ys: bad)
    with pytest.raises(ScoreError, match="finite and at least 0"):
        detscore.score_parts(record, parsed(answer, record), truths)


@pytest.mark.parametrize("bad", [math.inf, math.nan, -1e-9])
def test_a_model_loss_outside_its_range_fails_loudly(monkeypatch, bad):
    """crps_fair scores only the model (the lost visits of remove, the losses of state_loss)."""
    record, answer, truths = toy()
    monkeypatch.setattr(detscore, "crps_fair", lambda samples, y: bad)
    with pytest.raises(ScoreError, match="finite and at least 0"):
        detscore.score_parts(record, parsed(answer, record), truths)


@pytest.mark.parametrize("field, value", [("units", 2 ** 53 + 1), ("units", -1), ("units", 1.5), ("lost", True)])
def test_our_truth_values_are_checked(field, value):
    record, answer, truths = toy()
    truths = copy.deepcopy(truths)
    if field == "units":
        truths["q_5"]["units"][0][0] = value
    else:
        truths["q_5"]["lost"] = value
    with pytest.raises(ScoreError):
        detscore.score_parts(record, parsed(answer, record), truths)


# Every kernel refuses a non-finite value in any argument, and an overflow inside.

_KERNEL_ARGS = {
    "crps_fair": ([1.0, 2.0, 4.0], 2.0),
    "energy_fair": ([(1.0, 2.0), (0.0, 1.0), (3.0, 3.0)], (1.0, 1.0)),
    "variogram": ([(1.0, 2.0, 0.0), (0.0, 1.0, 2.0)], (1.0, 1.0, 1.0)),
    "block_loss": ([[[1.0, 2.0], [0.0, 1.0]], [[2.0, 2.0], [1.0, 0.0]]], [[[1.0, 1.0], [1.0, 1.0]]], 1.0),
    "brier": (0.3, [1, 0, 1]),
    "log_loss": (0.3, [1, 0, 1]),
    "crps_poisson": (3.5, 2),
}


def _spots(value):
    """Every place a number sits in value, as index paths."""
    if isinstance(value, (list, tuple)):
        return [(i, *rest) for i, v in enumerate(value) for rest in _spots(v)]
    return [()]


def _replace(value, path, new):
    if not path:
        return new
    out = list(value)
    out[path[0]] = _replace(value[path[0]], path[1:], new)
    return type(value)(out) if isinstance(value, tuple) else out


KERNEL_CASES = [(name, i, path) for name, args in _KERNEL_ARGS.items() for i, a in enumerate(args)
                for path in _spots(a)]


def test_every_kernel_takes_its_clean_arguments():
    for name, args in _KERNEL_ARGS.items():
        assert math.isfinite(getattr(detscore, name)(*args))
    record, _, _ = toy()
    assert detscore.revenue_paths(record, [[[1.0] * 7 for _ in record.products]], 7)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("name, position, path", KERNEL_CASES)
def test_every_kernel_refuses_a_non_finite_value_in_every_position(name, position, path, bad):
    args = list(_KERNEL_ARGS[name])
    args[position] = _replace(args[position], path, bad)
    with pytest.raises(ScoreError):
        getattr(detscore, name)(*args)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("spot", [(0, 0, 0), (0, 0, 6)])
def test_revenue_paths_refuses_a_non_finite_unit(bad, spot):
    record, _, _ = toy()
    units = [[[1.0] * 7 for _ in record.products]]
    units[spot[0]][spot[1]][spot[2]] = bad
    with pytest.raises(ScoreError):
        detscore.revenue_paths(record, units, 7)


def test_a_nan_never_scores_as_a_perfect_loss_and_overflow_is_a_score_error():
    with pytest.raises(ScoreError):
        detscore.crps_fair([math.nan, 1.0], 0.0)
    with pytest.raises(ScoreError):
        detscore.crps_fair([1e308, -1e308], 0.0)                 # the sum of sizes overflows
    with pytest.raises(ScoreError):
        detscore.energy_fair([(1e200,), (-1e200,)], (0.0,))      # d * d overflows inside: an inf result
    with pytest.raises(ScoreError):
        detscore.variogram([(1e308, -1e308), (0.0, 0.0)], (0.0, 0.0))
    with pytest.raises(ScoreError, match="overflow inside"):
        detscore.crps_fair([0.0, 0.0], 1e308)                    # fsum of two finite 1e308: OverflowError inside
    with pytest.raises(ScoreError, match="result"):
        detscore.brier(1e200, [0])                               # a square that is inf: the result check
    with pytest.raises(ScoreError, match="too large to sum"):
        detscore._check_finite([[1e308], [1e308]], "x")          # finite values whose sizes overflow


def test_kernels_refuse_bools_huge_ints_and_unequal_vectors():
    for bad in ([True, 1.0], [1.0, False], [2 ** 53 + 1, 0.0]):
        with pytest.raises(ScoreError):
            detscore.crps_fair(bad, 0.0)
    assert detscore.crps_fair([2 ** 53, 0, 7], 3) >= 0                 # 2**53 itself is taken
    with pytest.raises(ScoreError):
        detscore.brier(True, [1])
    with pytest.raises(ScoreError, match="vectors"):
        detscore.energy_fair([(1.0, 2.0), (1.0,)], (0.0, 0.0))
    with pytest.raises(ScoreError):
        detscore.crps_fair([1.0], 0.0)


def test_messages_never_print_a_huge_integer():
    with pytest.raises(ScoreError) as e:
        detscore.crps_poisson(3.0, 10 ** 5000)
    assert len(str(e.value)) < 200
    with pytest.raises(ScoreError) as e:
        detscore._check_count(10 ** 5000, "truth")
    assert "bits" in str(e.value) and len(str(e.value)) < 200


def test_faults_are_not_value_errors():
    """A per-miner `except ValueError` must never swallow our fault."""
    assert issubclass(ScoreError, detscore.ScorerFault) and issubclass(PlatformError, detscore.ScorerFault)
    for fault in (detscore.ScorerFault, ScoreError, PlatformError):
        assert not issubclass(fault, ValueError)


# a case that cannot be scored is found before any answer.

def test_check_scorable_refuses_a_case_whose_reference_cannot_be_computed():
    record, answer, truths = toy()
    detscore.check_scorable(record, truths)
    case = copy.deepcopy(record.case)
    count = next(e for e in case["events"] if e["k"] == "count")
    count["q"] = 10 ** 6                                       # schema-valid; the R0 rate goes past the bound
    bad = scores_check_case(case)
    bad_truths = check_truth(bad, {**json.loads((TOY / "toy_truth_1.json").read_text()),
                                   "case_sha256": detscore_case_hash(case)})
    with pytest.raises(ScoreError, match="Poisson rate"):
        detscore.check_scorable(bad, bad_truths)
    with pytest.raises(ScoreError):
        detscore.score_parts(bad, parsed(answer, bad), bad_truths)


def test_check_scorable_checks_every_reference_loss(monkeypatch):
    record, _, truths = toy()
    monkeypatch.setattr(detscore, "brier", lambda prob, ys: -1e-9)
    with pytest.raises(ScoreError, match="R0"):
        detscore.check_scorable(record, truths)


def test_rows_and_scales_must_match():
    with pytest.raises(ScoreError, match="rows"):
        detscore._scaled([[1, 2]], [1.0, 2.0])


def test_state_loss_parts_come_identifiable_first_as_the_stated_scorer_gives_them():
    record, answer, truths = toy()
    case = copy.deepcopy(record.case)
    first = record.products[0]                                  # its group comes first in product order
    case["events"] = [e for e in case["events"] if not (e["k"] == "count" and e.get("p") == first)]
    rec = scores_check_case(case)
    raw = json.loads((TOY / "toy_truth_1.json").read_text())
    t = check_truth(rec, {**raw, "case_sha256": detscore_case_hash(case)})
    answer = parsed(answer, rec)                                # parsed for the case it is scored on
    want = [(p.qid, p.part, p.identifiable) for p in scores.score_parts(rec, answer, t) if p.scenario == "state_loss"]
    got = [(p.qid, p.part, p.identifiable) for p in detscore.score_parts(rec, answer, t) if p.scenario == "state_loss"]
    assert got == want and [x[2] for x in got] == [True, False]


def test_one_case_scorer_scores_many_answers_as_score_parts_does():
    record, answer, truths = toy()
    scorer = detscore.CaseScorer(record, truths)
    empty = {"format": "cwm-answer/1", "case": record.case["case"], "answers": []}
    for a in (answer, empty, None, answer):
        a = parsed(a, record)
        assert as_hex(scorer.parts(a)) == as_hex(detscore.score_parts(record, a, truths))
    assert as_hex(scorer.parts(parsed(answer, record))) == GOLDEN_PARTS


# the environment is checked on every score, in the scoring thread.

FENV = textwrap.dedent("""
    import ctypes, struct, json, threading
    libm = ctypes.CDLL("libm.so.6")
    def set_mode(change):
        if change == "upward":
            assert libm.fesetround(0x800) == 0           # FE_UPWARD on x86-64
        elif change == "toward_zero":
            assert libm.fesetround(0xc00) == 0
        elif change == "downward":
            assert libm.fesetround(0x400) == 0
        else:
            env = ctypes.create_string_buffer(64)
            assert libm.fegetenv(env) == 0
            raw = bytearray(env.raw)
            struct.pack_into("<I", raw, 28, struct.unpack_from("<I", raw, 28)[0] | 0x8040)
            assert libm.fesetenv(ctypes.create_string_buffer(bytes(raw), 64)) == 0
    from invoera import detscore
    from invoera.schema import load_case, check_truth
    from invoera.answers import parse_answer_file
    r = load_case(CASE); a = parse_answer_file(open(ANSWER, 'rb').read(), r); t = check_truth(r, json.load(open(TRUTH)))
    scorer = detscore.CaseScorer(r, t)
    detscore.score_parts(r, a, t)                          # the first score passes every check
    result = []
    def second():
        set_mode(CHANGE)
        try:
            scorer.parts(a) if KEPT else detscore.score_parts(r, a, t)
            result.append("scored")
        except detscore.PlatformError as e:
            result.append("refused: " + str(e))
    if WHERE == "thread":
        w = threading.Thread(target=second); w.start(); w.join()
    else:
        second()
    print(result[0])
""")


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64") or not sys.platform.startswith("linux"),
                    reason="sets the rounding mode and MXCSR through glibc (x86-64 Linux only)")
@pytest.mark.parametrize("kept", [False, True], ids=["new scorer", "kept scorer"])
@pytest.mark.parametrize("where", ["process", "thread"])
@pytest.mark.parametrize("change", ["upward", "downward", "toward_zero", "ftz_daz"])
def test_a_change_of_rounding_or_flush_after_the_first_score_is_refused(where, change, kept):
    head = (f"CASE, ANSWER, TRUTH = {str(TOY / 'toy_case_1.json')!r}, {str(TOY / 'toy_answer_1.json')!r}, "
            f"{str(TOY / 'toy_truth_1.json')!r}\nCHANGE, WHERE, KEPT = {change!r}, {where!r}, {kept!r}\n")
    out = run_python(head + FENV)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("refused: the processor"), out.stdout


@pytest.mark.parametrize("probe, bad", [("_rounds_to_nearest", False), ("_flushes_to_zero", True)])
def test_a_new_case_scorer_checks_the_environment_before_it_computes_the_reference(monkeypatch, probe, bad):
    # a scorer built in a bad thread must not keep reference losses computed there for a good thread to use
    record, answer, truths = toy()
    detscore.ensure_platform()
    monkeypatch.setattr(detscore, probe, lambda: bad)
    with pytest.raises(detscore.PlatformError):
        detscore.CaseScorer(record, truths)


def test_the_rounding_probe_and_the_flush_probe_pass_here():
    assert detscore._rounds_to_nearest() and not detscore._flushes_to_zero()
    detscore.check_environment()


# the floors at 0 and the Poisson tail.

def test_the_block_floor_refuses_inf_minus_inf_rather_than_returning_0():
    # paths near 1e200 pass the entry check, but their squared differences overflow: the energy terms are inf - inf
    paths = [[[1e200]], [[-1e200]]]
    with pytest.raises(detscore.ScoreError):
        detscore.block_loss(paths, [[[0.0]]], 0.0)
    with pytest.raises(detscore.ScoreError):
        detscore.block_loss(paths, [[[0.0]]], 1.0)


def _below_zero_pair():
    """Two samples and a truth between them whose fair CRPS rounds below 0 before the floor."""
    rng = random.Random(3190)
    for _ in range(100_000):
        x = [rng.uniform(0, 10), rng.uniform(0, 10)]
        y = rng.uniform(min(x), max(x))
        n = 2
        acc = math.fsum(abs(v - y) for v in sorted(x)) / n
        spread = math.fsum((2 * i - n - 1) * v for i, v in enumerate(sorted(x), 1)) / (n * (n - 1))
        if acc - spread < 0:
            return x, y
    raise AssertionError("no pair found")


def test_the_fair_crps_floor():
    x, y = _below_zero_pair()
    assert detscore.crps_fair(x, y) == 0.0


def test_the_fair_energy_floor():
    found = 0
    rng = random.Random(3191)
    for _ in range(20_000):
        x = [(rng.uniform(0, 10),), (rng.uniform(0, 10),)]
        y = (rng.uniform(min(x)[0], max(x)[0]),)
        raw = detscore._energy_accuracy(x, y) - detscore._energy_spread(x)
        if raw < 0:
            found += 1
            assert detscore.energy_fair(x, y) == 0.0
            assert detscore.block_loss([[[x[0][0]]], [[x[1][0]]]], [[[y[0]]]], 0.0) == 0.0     # the block floor
    assert found > 0


@pytest.mark.parametrize("lam", [0.5, 3.7, 40.0])
def test_crps_poisson_at_the_end_of_its_sum(lam):
    big_k = math.floor(lam) + math.ceil(scores.POISSON_SIGMAS * math.sqrt(lam)) + 30
    for y in (big_k, big_k + 1, big_k + 2, big_k + 3):
        assert detscore.crps_poisson(lam, y) == pytest.approx(scores.crps_poisson(lam, y), rel=1e-12)
    assert detscore.crps_poisson(lam, big_k + 3) - detscore.crps_poisson(lam, big_k + 2) == pytest.approx(1, rel=1e-9)


# integers, the tie rule, order.

def test_micro_rounds_half_to_even_exactly():
    assert [detscore.micro(F(k, 2 * 10 ** 6)) for k in (1, 3, 5, -1, -3, 7)] == [0, 2, 2, 0, -2, 4]
    assert detscore.micro(F(1, 3)) == 333333 and detscore.micro(F(-2, 3)) == -666667
    assert detscore.micro(0.1) == 100000           # the float 0.1 is just above 1/10, far from a half
    # exact, not through a float product: the float 2.5e-6 lies just above 5/2 millionths and 3.5e-6 just below
    # 7/2, while round(x * 1e6) in floats gives 2 and 4
    assert F(2.5e-6) * 10 ** 6 > F(5, 2) and F(3.5e-6) * 10 ** 6 < F(7, 2)
    assert (detscore.micro(2.5e-6), detscore.micro(3.5e-6)) == (3, 3)
    assert (round(2.5e-6 * 1e6), round(3.5e-6 * 1e6)) == (2, 4)
    assert detscore.micro(0) == 0 and detscore.micro(1) == 10 ** 6
    with pytest.raises(ScoreError):
        detscore.micro(math.nan)


def test_track_skills_are_exact_before_the_rounding():
    """Floats would add 2**53 + 1 + 1 to 2**53; the exact total is 2**53 + 2."""
    def part(m, r):
        return scores.Part("q", "event", "brier", None, True, m, r)
    parts = [part(2.0 ** 53, 2.0 ** 54), part(1.0, 0.0), part(1.0, 0.0)]
    skills = detscore.exact_track_skills([("g", parts)])
    assert skills == {"T4": 1 - F(2 ** 53 + 2, 2 ** 54)} and skills["T4"] != F(1, 2)


def test_track_skills_do_not_depend_on_case_order():
    record, answer, truths = toy()
    parts = detscore.score_parts(record, parsed(answer, record), truths)
    rng = random.Random(5)
    cases = [("g", parts), ("cold", parts[:4]), ("h", parts[3:]), ("g", parts[::2])]
    want = detscore.track_skills(cases)
    for _ in range(5):
        rng.shuffle(cases)
        assert detscore.track_skills(cases) == want
    # equal to the exact rational skill, rounded once
    exact = scores.track_skills([(g, [p.__class__(p.qid, p.scenario, p.part, p.h, p.identifiable, F(p.model),
                                                 F(p.reference)) for p in ps]) for g, ps in cases])
    assert want == {t: round(s * 10 ** 6) for t, s in exact.items()}


# The miner's untrusted values: where each is refused.

UNTRUSTED = {"inf": math.inf, "nan": math.nan, "subnormal": 5e-324, "huge exponent (float)": 1.7e308,
             "huge exponent (int)": 10 ** 400, "5000-digit number": 7 * (10 ** 5000 - 1) // 9, "negative subnormal": -1e-310}

# (query, where in its answer) for one query of each scenario the scorer reads
SPOTS = {"q_5": ("units", 0, 0, 0), "q_1": ("cost", 3, 2), "q_6": ("loss", 7, 1), "q_3": ("prob",)}


def _put(answer, qid, spot, value):
    entry = next(e for e in answer["answers"] if e["id"] == qid)
    key, *idx = spot
    if not idx:
        entry[key] = value
        return
    target = entry[key]
    for i in idx[:-1]:
        target = target[i]
    target[idx[-1]] = value


# Written into an answer file, these are refused by the file's grammar (a void case), except a finite float out of
# range, which the scenario reader refuses (that query alone is malformed).
LITERAL = {"inf": "Infinity", "nan": "NaN", "subnormal": "5e-324", "huge exponent (float)": "1.7e+308",
           "huge exponent (int)": "1" + "0" * 400, "5000-digit number": "7" * 5000, "negative subnormal": "-1e-310"}
REFUSED_BY_THE_GRAMMAR = {"inf", "nan", "subnormal", "huge exponent (int)", "5000-digit number", "negative subnormal"}


@pytest.mark.parametrize("name", list(UNTRUSTED))
@pytest.mark.parametrize("qid", list(SPOTS))
def test_an_untrusted_value_makes_only_its_query_malformed(name, qid):
    """In the scenario reader (invoera.schema._number_ok): the value makes its query malformed, every other query is
    read as before, and nothing raises. In an answer file, which is all a miner can send: the case is void where the
    grammar refuses the value, else that query alone scores MALFORMED_FACTOR x R0 on each part; both scorers agree,
    and nothing raises."""
    record, answer, truths = toy()
    clean = {(p.qid, p.part): p for p in detscore.score_parts(record, parsed(answer, record), truths)}
    bad = copy.deepcopy(answer)
    _put(bad, qid, SPOTS[qid], UNTRUSTED[name])
    read, base = _read_answer(bad, record), _read_answer(answer, record)
    assert read[qid] is None and all(read[q] == base[q] for q in base if q != qid)
    marked = copy.deepcopy(answer)
    _put(marked, qid, SPOTS[qid], "MARK")
    data = json.dumps(marked, separators=(",", ":")).replace('"MARK"', LITERAL[name]).encode()
    got_answer = parse_answer_file(data, record)
    assert (got_answer.void is not None) == (name in REFUSED_BY_THE_GRAMMAR)
    hit = {q for q, _ in clean} if name in REFUSED_BY_THE_GRAMMAR else {qid}
    got = detscore.score_parts(record, got_answer, truths)
    assert [(p.qid, p.part) for p in got] == list(clean)
    for p in got:
        if p.qid in hit:
            assert p.model == scores.MALFORMED_FACTOR * p.reference
        else:
            assert p == clean[p.qid, p.part]
    # the stated scorer gives the same verdict (a huge integer used to raise OverflowError there)
    stated = {(p.qid, p.part): p for p in scores.score_parts(record, got_answer, truths)}
    assert all(stated[q, part].model == scores.MALFORMED_FACTOR * stated[q, part].reference
               for q, part in clean if q in hit)


@pytest.mark.parametrize("name", list(UNTRUSTED))
def test_the_value_check_is_where_they_are_refused(name):
    assert not _number_ok(UNTRUSTED[name], 0, 1e12)


def test_the_value_check_keeps_honest_values():
    for x in (0, 0.0, 1, 2.2250738585072014e-308, 1e6, 999999.9999999999, 3.25):
        assert _number_ok(x, 0, 1e6)
    for x in (True, "1", None, [1], 1e6 + 1, 10 ** 6 + 1, -0.5):
        assert not _number_ok(x, 0, 1e6)
