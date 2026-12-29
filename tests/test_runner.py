"""invoera.runner through invoera.runpipe: the machine checks, boot, go, the load, ready and the serve loop."""
import errno
import hashlib
import os
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_packs as AP  # noqa: E402
from image_env import image_only  # noqa: E402

from invoera import runner as R  # noqa: E402
from invoera.arch import features as F  # noqa: E402
from invoera.arch import gbt, image, seq  # noqa: E402
from invoera.commitment import pack_digest  # noqa: E402
from invoera.runpipe import BOOT, GO, READY, LaunchFault, RunnerChannel, RunnerGone, frame, ready_payload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASS_ENV = dict(image.ENVIRONMENT)                  # the launcher's allow-list, exactly
# The launcher runs `python3 -I -m invoera.runner CONFIG`; under test the checkout's own code is put first on the path.
START = "import sys; sys.path[:0] = [sys.argv.pop(1)]; from invoera.runner import main; sys.exit(main(sys.argv[1:]))"
ARCH = [[gbt.ID, gbt.SPEC_SHA256], [seq.ID, seq.SPEC_SHA256]]


def digest_of(folder: Path) -> str:
    data = (folder / "model.safetensors").read_bytes()
    return pack_digest([["model.safetensors", hashlib.sha256(data).hexdigest(), len(data)]])


def config(folder: Path, digest: str | None = None, **kw) -> str:
    import json
    c = {"pack": str(folder), "digest": digest or digest_of(folder), "arch": ARCH, "max_bytes": 1 << 28,
         "max_params": AP.MAX_PARAMS}
    c.update(kw)
    return json.dumps(c)


def start(tmp_path, folder: Path, conf: str | None = None, env=None, reply_seconds=30.0) -> RunnerChannel:
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    return RunnerChannel([sys.executable, "-I", "-c", START, str(ROOT), conf or config(folder)], reply_seconds, 300,
                         env=CLASS_ENV if env is None else env, cwd=str(cwd))


def encode(heads, series=None, index=None) -> bytes:
    """A cwmreq01 request from decoded arrays (the inverse of features.decode_request)."""
    P = 0 if series is None else series.shape[0]
    out = [struct.pack("<8s5II", F.REQUEST_FORMAT, *(heads[h].shape[0] for h in F.HEAD_NAMES), P)]
    out += [np.ascontiguousarray(heads[h], "<f8").tobytes() for h in F.HEAD_NAMES]
    if P:
        out.append(np.ascontiguousarray(series, "<f4").tobytes())
        out += [np.ascontiguousarray(index[h], "<i4").tobytes() for h in F.HEAD_NAMES]
    return b"".join(out)


def rows_of(heads) -> dict:
    return {h: heads[h].shape[0] for h in F.HEAD_NAMES}


def gbt_pack(tmp_path, name="gbt", seed=1) -> Path:
    return AP.write_pack(tmp_path / name, gbt.ID, AP.gbt_tensors(np.random.default_rng(seed), 6, 8))


def seq_pack(tmp_path, name="seq", seed=2) -> Path:
    return AP.write_pack(tmp_path / name, seq.ID, AP.seq_tensors(np.random.default_rng(seed), 32, 1, 64))


def expected(folder: Path, heads, series=None, index=None) -> bytes:
    from invoera.arch import listed
    m = listed.load(folder, digest=digest_of(folder), max_bytes=1 << 28, max_params=AP.MAX_PARAMS,
                    listed=listed.check_listed(ARCH))
    with np.errstate(all="ignore"):
        out = m.module.forward(m.model, heads, series, index)
    return b"".join(np.ascontiguousarray(out[h], "<f8").tobytes() for h in F.HEAD_NAMES)


def wait_exit(ch: RunnerChannel, seconds: float = 20) -> int:
    deadline = time.monotonic() + seconds
    while ch.proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return ch.proc.poll()


# -- the frames ---------------------------------------------------------------------------------------------------
def test_the_control_frames_bytes():
    assert frame(BOOT) == bytes.fromhex("00000008") + b"cwmboot1"
    assert frame(GO) == bytes.fromhex("00000008") + b"cwmgo001"
    assert ready_payload("ab" * 32, "cwm-gbt/1") == b"cwmredy1" + b"ab" * 32 + b"cwm-gbt/1"
    assert READY == b"cwmredy1"
    for digest, arch in (("AB" * 32, "x"), ("ab" * 31, "x"), ("ab" * 32, ""), ("ab" * 32, "a b"),
                         ("ab" * 32, "x" * 129), (b"ab" * 32, "x")):
        with pytest.raises(ValueError):
            ready_payload(digest, arch)


# -- the whole run ------------------------------------------------------------------------------------------------
@image_only
@pytest.mark.parametrize("arch", [gbt.ID, seq.ID])
def test_a_run_boots_waits_for_go_loads_and_answers_case_after_case(tmp_path, arch):
    folder = gbt_pack(tmp_path) if arch == gbt.ID else seq_pack(tmp_path)
    rng = np.random.default_rng(3)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        ch.go(20, digest=digest_of(folder), arch=arch)
        for rows in (AP.MAX_ROWS, {"event": 0, "cont": 3, "rm_units": 0, "rm_lost": 2, "loss": 1},
                     {h: 0 for h in F.HEAD_NAMES}):
            heads, s, index = AP.random_request(rng, rows, P=5)
            req = encode(heads, s, index) if arch == seq.ID else encode(heads)
            got = ch.ask(req, F.reply_length(rows_of(heads)))
            want = expected(folder, heads, s, index) if arch == seq.ID else expected(folder, heads)
            assert got == want and len(got) == F.reply_length(rows_of(heads))
        ch.proc.stdin.close()
        assert wait_exit(ch) == 0
    assert "cwm-runner/1 boot: glibc 2.39, class x86-64-v3-haswell" in ch.stderr_text()


@image_only
def test_a_forward_that_fails_on_one_case_gives_nans_of_its_length_and_the_run_goes_on(tmp_path):
    folder = seq_pack(tmp_path)
    rng = np.random.default_rng(4)
    heads, s, index = AP.random_request(rng, P=4)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        ch.go(20, digest=digest_of(folder), arch=seq.ID)
        n = F.reply_length(rows_of(heads))
        bad = np.frombuffer(ch.ask(encode(heads), n), "<f8")                    # no series: seq's forward raises
        assert bad.size == n // 8 and np.isnan(bad).all()
        assert ch.ask(encode(heads, s, index), n) == expected(folder, heads, s, index)


# -- before go: ours ----------------------------------------------------------------------------------------------
@image_only
@pytest.mark.parametrize("change, said", [
    (lambda env: env.update(OPENBLAS_CORETYPE="Sandybridge"), "OPENBLAS_CORETYPE differs"),
    (lambda env: env.update(OPENBLAS_NUM_THREADS="2"), "OPENBLAS_NUM_THREADS differs"),
    (lambda env: env.update(LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libm.so.6"), "LD_PRELOAD is not allowed"),
    (lambda env: env.update(GLIBC_TUNABLES="glibc.cpu.hwcaps=-FMA"), "GLIBC_TUNABLES is not allowed"),
    (lambda env: env.pop("NPY_DISABLE_CPU_FEATURES"), "NPY_DISABLE_CPU_FEATURES is missing"),
])
def test_a_machine_check_that_fails_is_a_launch_fault_before_boot(tmp_path, change, said):
    folder = gbt_pack(tmp_path)
    env = dict(CLASS_ENV)
    change(env)
    with start(tmp_path, folder, env=env) as ch:
        with pytest.raises(LaunchFault, match="before go"):
            ch.boot(20)
        assert ch.proc.returncode in (R.EXIT_LAUNCH, -9)
    assert said in ch.stderr_text() and "before boot" in ch.stderr_text()


@pytest.mark.parametrize("conf", ['{"pack": "rel"}', "[]", "not json",
                                  '{"pack": "/x", "digest": "00", "arch": [], "max_bytes": 1, "max_params": 1}'])
def test_a_bad_config_is_a_launch_fault(tmp_path, conf):
    with start(tmp_path, tmp_path, conf=conf) as ch:
        with pytest.raises(LaunchFault):
            ch.boot(20)
    assert "before boot" in ch.stderr_text()


def test_the_config_is_checked_field_by_field(tmp_path):
    good = config(gbt_pack(tmp_path))
    assert R.parse_config(good)["listed"] == {gbt.ID: gbt, seq.ID: seq}
    import json
    for k, v in (("pack", "pack"), ("digest", "AB" * 32), ("digest", "ab" * 31), ("max_bytes", 0),
                 ("max_bytes", 1.0), ("max_params", (1 << 30) + 1), ("arch", [[gbt.ID, "0" * 64]]), ("extra", 1)):
        c = json.loads(good)
        c[k] = v
        with pytest.raises(ValueError):
            R.parse_config(json.dumps(c))
    with pytest.raises(ValueError, match="given twice"):
        R.parse_config(good[:-1] + ', "max_bytes": 5}')


@image_only
def test_the_pack_is_not_opened_before_go(tmp_path):
    """After boot the runner holds no descriptor or map of the pack; a file put in its place before go is the one
    loaded (the open on go is the hand-over)."""
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder, conf=config(folder, digest=digest_of(gbt_pack(tmp_path, "other", seed=9)))) as ch:
        ch.boot(20)
        fds = [os.readlink(f"/proc/{ch.proc.pid}/fd/{n}") for n in os.listdir(f"/proc/{ch.proc.pid}/fd")]
        maps = Path(f"/proc/{ch.proc.pid}/maps").read_text()
        assert not any("model.safetensors" in x for x in fds) and "model.safetensors" not in maps
        os.replace(tmp_path / "other" / "model.safetensors", folder / "model.safetensors")
        ch.go(20, digest=digest_of(folder), arch=gbt.ID)


@image_only
@pytest.mark.parametrize("sent", [frame(b"cwmgo002"), frame(GO + b"x"), struct.pack(">I", 1 << 30), b""])
def test_anything_but_go_is_a_launch_exit(tmp_path, sent):
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        os.write(ch.proc.stdin.fileno(), sent)
        ch.proc.stdin.close()
        assert wait_exit(ch) == R.EXIT_LAUNCH
    assert "before go" in ch.stderr_text()


# -- from go on: the pack's -----------------------------------------------------------------------------------------
@image_only
def test_a_refused_pack_ends_the_run_after_go(tmp_path):
    folder = gbt_pack(tmp_path)
    digest = digest_of(folder)
    (folder / "model.safetensors").write_bytes(b"\xff" * 64)
    with start(tmp_path, folder, conf=config(folder, digest=digest)) as ch:
        ch.boot(20)
        with pytest.raises(RunnerGone, match="closed its output"):
            ch.go(20, digest=digest, arch=gbt.ID)
        assert ch.proc.returncode in (R.EXIT_REFUSED, -9)
    assert "pack refused: header-length" in ch.stderr_text()


@image_only
def test_a_pack_other_than_the_receipts_is_refused_after_go(tmp_path):
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder, conf=config(folder, digest="0" * 64)) as ch:
        ch.boot(20)
        with pytest.raises(RunnerGone):
            ch.go(20, digest="0" * 64, arch=gbt.ID)
    assert "pack refused: read" in ch.stderr_text()


@image_only
@pytest.mark.parametrize("arch, digest", [(seq.ID, None), (gbt.ID, "1" * 64)])
def test_a_ready_that_names_another_pack_or_architecture_is_the_packs(tmp_path, arch, digest):
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        with pytest.raises(RunnerGone, match="does not name the receipt's pack"):
            ch.go(20, digest=digest or digest_of(folder), arch=arch)


@image_only
@pytest.mark.parametrize("sent", [frame(b"cwmreq01" + b"\0" * 8), struct.pack(">I", R.MAX_REQUEST_BYTES + 1)])
def test_a_request_that_is_not_one_ends_the_run(tmp_path, sent):
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        ch.go(20, digest=digest_of(folder), arch=gbt.ID)
        os.write(ch.proc.stdin.fileno(), sent)
        assert wait_exit(ch) == R.EXIT_REQUEST


# -- the serve loop's totality, in process --------------------------------------------------------------------------
def _loaded(forward):
    return SimpleNamespace(module=SimpleNamespace(forward=forward), model=None)


def test_a_reply_has_exactly_its_length_whatever_the_forward_does():
    heads, _, _ = AP.random_request(np.random.default_rng(5), P=1)
    req, n = encode(heads), F.reply_length(rows_of(heads))
    good = {h: np.full((heads[h].shape[0], F.OUTPUTS[h]), 2.0) for h in F.HEAD_NAMES}
    assert R._reply(_loaded(lambda *a: good), req) == np.full(n // 8, 2.0, "<f8").tobytes()
    short = dict(good, loss=good["loss"][:-1])
    as_f32 = {h: v.astype("<f4") for h, v in good.items()}

    def raises(*a):
        raise ZeroDivisionError

    for forward in (raises, lambda *a: short, lambda *a: {}, lambda *a: None):
        out = np.frombuffer(R._reply(_loaded(forward), req), "<f8")
        assert out.size == n // 8 and np.isnan(out).all()
    assert R._reply(_loaded(lambda *a: as_f32), req) == np.full(n // 8, 2.0, "<f8").tobytes()


def test_a_memory_error_is_not_swallowed_and_a_bad_request_exits():
    heads, _, _ = AP.random_request(np.random.default_rng(6), P=1)

    def oom(*a):
        raise MemoryError

    with pytest.raises(MemoryError):
        R._reply(_loaded(oom), encode(heads))
    with pytest.raises(R._Exit) as e:
        R._reply(_loaded(oom), encode(heads)[:-1])
    assert e.value.code == R.EXIT_REQUEST


def test_the_frames_the_runner_reads_and_writes():
    r, w = os.pipe()
    p = R._Pipe(r, w)
    p.write_frame(b"abc")
    p.write_frame(b"")
    assert p.read_frame(3) == b"abc" and p.read_frame(0) == b""
    p.write_frame(b"abcd")
    with pytest.raises(ValueError, match="over 3"):
        p.read_frame(3)
    os.close(r)
    os.close(w)
    for data, end in ((b"", None), (b"\0\0", EOFError), (b"\0\0\0\x05", EOFError), (b"\0\0\0\x05ab", EOFError)):
        r, w = os.pipe()
        os.write(w, data)
        os.close(w)
        if end is None:
            assert R._Pipe(r, -1).read_frame(10) is None          # end of input on a frame boundary
        else:
            with pytest.raises(end):
                R._Pipe(r, -1).read_frame(10)
        os.close(r)


def test_floating_point_warnings_never_turn_into_errors_in_a_forward():
    """Even where numpy is set to raise, a forward runs with every floating-point warning off: an overflow gives
    inf, not a NaN reply."""
    heads, _, _ = AP.random_request(np.random.default_rng(7), P=1)
    n = F.reply_length(rows_of(heads))

    def overflow(*a):
        return {h: np.full((heads[h].shape[0], F.OUTPUTS[h]), 1e308) * 10 for h in F.HEAD_NAMES}

    with np.errstate(all="raise"):
        out = np.frombuffer(R._reply(_loaded(overflow), encode(heads)), "<f8")
    assert out.size == n // 8 and np.isposinf(out).all()


def test_nothing_but_frames_reaches_the_validator():
    """After the redirection, writes to fd 1 from C and prints from Python go to stderr; the frames' descriptor
    gets only what is written to it."""
    import subprocess
    code = ("import os, sys; sys.path[:0] = [sys.argv[1]]\n"
            "from invoera import runner\n"
            "fd = runner._frames_only()\n"
            "os.write(1, b'from C '); print('from Python', flush=True)\n"
            "runner._Pipe(0, fd).write_frame(b'frame')\n")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, timeout=60)
    assert out.returncode == 0 and out.stdout == frame(b"frame"), out
    assert b"from C" in out.stderr and b"from Python" in out.stderr


@image_only
def test_a_go_frame_that_never_completes_is_refused_from_its_length(tmp_path):
    folder = gbt_pack(tmp_path)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        os.write(ch.proc.stdin.fileno(), struct.pack(">I", 1000))          # stdin stays open
        assert wait_exit(ch, 10) == R.EXIT_LAUNCH


def test_the_runner_sets_the_maths_before_its_machine_check(monkeypatch):
    from invoera.arch import pack
    calls = []
    monkeypatch.setattr(image, "set_maths", lambda: calls.append("set"))
    monkeypatch.setattr(pack, "machine_check", lambda: calls.append("check") or image.LIBC_VERSION)
    assert R.machine_checks() == image.LIBC_VERSION and calls == ["set", "check"]


def test_the_runner_imports_every_module_of_the_run_before_the_maths_and_the_check(monkeypatch):
    import importlib

    from invoera.arch import pack
    calls = []
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name: calls.append(name) or real(name))
    monkeypatch.setattr(image, "set_maths", lambda: calls.append("set"))
    monkeypatch.setattr(pack, "machine_check", lambda: calls.append("check") or image.LIBC_VERSION)
    assert R.machine_checks() == image.LIBC_VERSION and calls == [*R.RUNTIME, "set", "check"]
    for name in ("invoera.arch.listed", "invoera.commitment", "invoera.weekrecord", "invoera.runpipe"):
        assert name in R.RUNTIME


class _Gone:
    """A pipe that fails at a given write or read."""

    def __init__(self, at):
        self.at = at

    def write_frame(self, payload):
        if self.at == "boot" or (self.at == "ready" and payload != BOOT):
            raise BrokenPipeError
        self.wrote = payload

    def read_frame(self, limit):
        if self.at == "go":
            raise RuntimeError("while waiting for go")
        return GO


@pytest.mark.parametrize("at, stage", [("boot", "launch"), ("go", "launch"), ("ready", "pack")])
def test_the_stage_becomes_the_packs_only_at_go(tmp_path, monkeypatch, at, stage):
    from invoera.arch import listed
    loaded = SimpleNamespace(pack=SimpleNamespace(digest="1" * 64, arch=gbt.ID))
    monkeypatch.setattr(listed, "load", lambda *a, **k: loaded)
    st = {"at": "launch"}
    with pytest.raises((BrokenPipeError, RuntimeError)):
        R.serve({"pack": str(tmp_path), "digest": "1" * 64, "max_bytes": 1, "max_params": 1, "listed": {}},
                _Gone(at), st)
    assert st["at"] == stage


@pytest.mark.parametrize("at, code", [("boot", R.EXIT_LAUNCH), ("go", R.EXIT_LAUNCH), ("ready", R.EXIT_FAULT)])
def test_an_exit_before_go_is_a_launch_exit_and_from_go_on_the_packs(tmp_path, monkeypatch, at, code):
    from invoera.arch import listed
    loaded = SimpleNamespace(pack=SimpleNamespace(digest="1" * 64, arch=gbt.ID))
    monkeypatch.setattr(listed, "load", lambda *a, **k: loaded)
    monkeypatch.setattr(R, "_frames_only", lambda: 1)
    monkeypatch.setattr(R, "machine_checks", lambda: image.LIBC_VERSION)
    monkeypatch.setattr(R, "_Pipe", lambda fd_in, fd_out: _Gone(at))
    assert R.main([config(gbt_pack(tmp_path))]) == code


@image_only
@pytest.mark.parametrize("arch", [gbt.ID, seq.ID])
def test_a_runner_maps_nothing_executable_after_its_boot(tmp_path, arch):
    """The barrier checked what was mapped before boot; the load and the forwards map nothing more."""
    folder = gbt_pack(tmp_path) if arch == gbt.ID else seq_pack(tmp_path)
    rng = np.random.default_rng(4)
    with start(tmp_path, folder) as ch:
        ch.boot(20)
        maps = f"/proc/{ch.proc.pid}/maps"
        at_boot = image.executable_set(maps)
        ch.go(20, digest=digest_of(folder), arch=arch)
        for rows in (AP.MAX_ROWS, {"event": 1, "cont": 2, "rm_units": 1, "rm_lost": 1, "loss": 1}):
            heads, s, index = AP.random_request(rng, rows, P=5)
            ch.ask(encode(heads, s, index) if arch == seq.ID else encode(heads), F.reply_length(rows_of(heads)))
        after = image.executable_set(maps)
        ch.proc.stdin.close()
        assert wait_exit(ch) == 0
    assert after == at_boot, sorted({p for _, p, *_ in after ^ at_boot})


NETWORK_MODULES = ("ssl", "_ssl", "socket", "_socket", "http", "http.client", "urllib.request", "urllib.error",
                   "invoera.status")


def test_the_runners_modules_load_nothing_that_reaches_the_network():
    """The runner needs no network: importing every module of its run, in a fresh interpreter, loads no ssl, socket,
    http or urllib.request module (whose libraries would also have to be pinned in the image's manifest)."""
    import subprocess
    code = ("import importlib, sys\nsys.path[:0] = [sys.argv[1]]\nfrom invoera import runner\n"
            "for name in runner.RUNTIME:\n    importlib.import_module(name)\n"
            f"print(sorted(set(sys.modules) & set({NETWORK_MODULES!r})))")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], env=CLASS_ENV, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "[]", (out.stdout, out.stderr[-400:])


HOSTILE = {
    "model.safetensors": b"\xff" * 64,                                         # a header that is not one
    "sitecustomize.py": b"import os\nos.write(1, b'\\x00\\x00\\x00\\x01x')\nprint('early')\n",
    "usercustomize.py": b"import os\nos.write(1, b'early')\n",
    "numpy.py": b"import os\nos.write(1, b'early')\n",
    "invoera.py": b"import os\nos.write(1, b'early')\n",
    "__main__.py": b"import os\nos.write(1, b'early')\n",
}


@image_only
@pytest.mark.parametrize("fifo", [False, True])
def test_no_pack_can_make_the_runner_write_before_go(tmp_path, fifo):
    """Whatever the pack folder holds (a header that is not one, Python files named like modules the runner or the
    interpreter would load, or a FIFO where the weights should be, which an early open would block on), the runner
    writes nothing but boot before go: its frame channel is its own descriptor and it opens no pack file before go.
    The same files in its working folder change nothing either. So a LaunchFault at go never comes from a pack, and
    go then ends on the pack's fault, never ours."""
    folder = gbt_pack(tmp_path)
    digest = digest_of(folder)
    for where in (folder, tmp_path / "cwd"):
        where.mkdir(exist_ok=True)
        for name, data in HOSTILE.items():
            (where / name).unlink(missing_ok=True)
            (where / name).write_bytes(data)
    if fifo:
        (folder / "model.safetensors").unlink()
        os.mkfifo(folder / "model.safetensors")
    with start(tmp_path, folder, conf=config(folder, digest=digest), reply_seconds=5) as ch:
        ch.boot(20)
        time.sleep(1.0)
        assert not ch._pending(), "the runner wrote after boot, before go"
        if fifo:                                  # a writer's open fails while no process holds the FIFO to read
            with pytest.raises(OSError) as e:
                os.close(os.open(folder / "model.safetensors", os.O_WRONLY | os.O_NONBLOCK))
            assert e.value.errno == errno.ENXIO, "the runner opened the pack before go"
        with pytest.raises(RunnerGone):
            ch.go(5, digest=digest, arch=gbt.ID)
        assert ch.fault in ("exit", "deadline", "framing")
    assert "early" not in ch.stderr_text()
