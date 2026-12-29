"""invoera.arch.image: the barrier before any pack. Everything executable in the process, and everything that steers
it, is pinned.

The checks run two ways: on a made-up process (its maps, files, manifest and maths are given), anywhere; and in a
real child in the machine class's environment, on the validator image only (image_env.image_only)."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_env import ROOT, START, child, image_mark, image_only  # noqa: E402

from invoera.arch import image as I  # noqa: E402
from invoera.arch import pack as P  # noqa: E402
from invoera.arch import sample as S  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class World:
    """A made-up process: its executable mappings (real files here, named in its maps with their real device and
    inode), its start environment, and the image's manifest for them."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.fs = tmp_path / "fs"
        self.site = self.fs / "site"
        self.lines, self.manifest, self.n = [], {}, 0
        self.start = dict(I.ENVIRONMENT)
        self.python = self.add("/usr/bin/python3.12", b"python")
        self.add(str(self.site / "numpy/core.so"), b"numpy", key="numpy/core.so", real=True)
        self.add_line("7fff0000-7fff1000 r-xp 00000000 00:00 0 [vdso]")
        self.add_line("ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]")
        self.add_line("00a00000-00a01000 rw-p 00000000 00:00 0 [heap]")
        self.add_line(f"00b00000-00b01000 r--p 00000000 08:01 9 {tmp_path}/not-executable.so")
        monkeypatch.setattr(I, "libc_version", lambda: I.LIBC_VERSION)
        monkeypatch.setattr(I, "PRELOAD_FILE", str(tmp_path / "no-preload"))
        monkeypatch.setattr(I, "_site", lambda: self.site)
        monkeypatch.setattr(I, "isolated", lambda: True)
        monkeypatch.setattr(I, "dispatch", lambda: I.MATHS["dispatch"])
        monkeypatch.setattr(I, "blas", lambda: (I.MATHS["blas_core"], I.MATHS["blas_threads"]))
        monkeypatch.setattr(I, "MANIFEST", self.manifest)
        monkeypatch.setattr(I, "REQUIRED", (self.python, "numpy/core.so"))

    def add_line(self, line: str):
        self.lines.append(line)

    def path(self, path: str) -> str:
        """Where a file named path lives in this made-up process (under the test's folder)."""
        return str(self.fs / path.lstrip("/"))

    def add(self, path: str, mapped: bytes, key: str | None = None, pinned: bytes | None = None, perms="r-xp",
            real: bool = False) -> str:
        """Map a file holding mapped at path (moved under the test's folder unless real); pin it under key (default
        its path) when a key or a pin is given or the path is under /usr. The path as mapped."""
        self.n += 1
        lo = 0x400000 + self.n * 0x10000
        where = Path(path if real else self.path(path))
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_bytes(mapped)
        st = where.stat()
        self.lines.append(f"{lo:012x}-{lo + 0x1000:012x} {perms} 00000000 {os.major(st.st_dev):02x}:"
                          f"{os.minor(st.st_dev):02x} {st.st_ino} {where}")
        if key is not None or pinned is not None or path.startswith("/usr"):
            self.manifest[key or str(where)] = sha(mapped if pinned is None else pinned)
        return str(where)

    def files(self) -> tuple[str, str]:
        maps, start = self.tmp / "maps", self.tmp / "environ"
        maps.write_text("\n".join(self.lines) + "\n")
        start.write_bytes(b"".join(f"{k}={v}".encode() + b"\0" for k, v in self.start.items()))
        return str(maps), str(start)

    def check(self, environ=None):
        maps, start = self.files()
        try:
            return I.check(environ=dict(I.ENVIRONMENT) if environ is None else environ, maps=maps, start=start)
        except RuntimeError as e:
            assert type(e) is I.Refusal, f"not the barrier's refusal: {e!r}"     # what the image tests skip on
            raise


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# -- the pins ---------------------------------------------------------------------------------------------------------
def test_the_manifest_names_every_core_file_and_the_class():
    assert set(I.REQUIRED) <= set(I.MANIFEST)
    for part in ("python3.12", "ld-linux", "libc.so", "libm.so", "_multiarray_umath", "_umath_linalg",
                 "random/_generator", "random/_philox", "openblas"):
        assert any(part in k for k in I.REQUIRED), part
    for part in ("libstdc++", "libgcc_s", "libcrypto", "_ctypes", "_hashlib"):
        assert any(part in k for k in I.MANIFEST), part
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in I.MANIFEST.values())
    assert I.ENVIRONMENT["OPENBLAS_CORETYPE"] == I.MATHS["blas_core"] == "Haswell"
    assert I.ENVIRONMENT["OPENBLAS_NUM_THREADS"] == str(I.MATHS["blas_threads"]) == "1"
    assert I.MATHS["dispatch"] == S.DISPATCH == ("X86_V3",)
    assert not any(k.startswith(("LD_", "GLIBC_", "PYTHON")) for k in I.ENVIRONMENT)


def test_the_environment_is_the_classs():
    # cwm-image/1: the launcher's environment, every variable and value (AVX-512 stays off on any machine)
    assert I.ENVIRONMENT == {
        "PATH": "/usr/bin:/bin", "LC_ALL": "C", "OPENBLAS_CORETYPE": "Haswell", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}


@pytest.mark.parametrize("state, inside, outcome", [
    (("passed", None), False, "ran"), (("passed", None), True, "ran"),
    (("refused", "glibc 2.36, not the pinned 2.39"), False, "skipped"),
    (("refused", "glibc 2.36, not the pinned 2.39"), True, "failed"),
    (("broken", "exit 1: AttributeError: x"), False, "broken"),
    (("broken", "exit 1: AttributeError: x"), True, "broken"),
])
def test_only_the_barriers_refusal_skips_and_only_where_the_run_does_not_say_it_is_the_image(state, inside, outcome):
    def probe():
        return "ran"
    f = image_mark(probe, state, inside)
    marks = [m for m in getattr(f, "pytestmark", []) if m.name == "skipif"]
    if outcome == "skipped":
        assert f is probe and marks and marks[-1].args == (True,)
        assert marks[-1].kwargs["reason"] == "NOT THE VALIDATOR IMAGE, so its tests skip: " + state[1]
    elif outcome == "failed":
        assert not marks
        with pytest.raises(pytest.fail.Exception, match="INVOERA_IMAGE=1 says this is the validator image, and the "
                                                         "barrier refuses: glibc 2.36"):
            f()
    elif outcome == "broken":
        assert not marks
        with pytest.raises(pytest.fail.Exception, match="the machine check failed, not with the barrier's refusal: "
                                                         "exit 1: AttributeError: x"):
            f()
    else:
        assert f is probe and not marks and f() == "ran"


@pytest.mark.parametrize("code, stdout, stderr, state", [
    (0, "PASSED\n", "", ("passed", None)),
    (0, "REFUSED this machine's x is not the pinned file: it must not score\n", "",
     ("refused", "this machine's x is not the pinned file: it must not score")),
    (1, "", "Traceback\nAttributeError: no_such_symbol\n", ("broken", "exit 1: AttributeError: no_such_symbol")),
    (0, "", "", ("broken", "exit 0: no output")),
    (0, "PASSED\nREFUSED x\n", "", ("broken", "exit 0: REFUSED x")),
    (0, "REFUSED a\nb\n", "", ("broken", "exit 0: b")),
    (1, "REFUSED x\n", "Traceback\nValueError: y\n", ("broken", "exit 1: ValueError: y")),
    (-9, "PASSED\n", "", ("broken", "exit -9: PASSED")),
])
def test_the_machine_check_childs_outcome(code, stdout, stderr, state):
    import subprocess

    from image_env import outcome
    assert outcome(subprocess.CompletedProcess([], code, stdout, stderr)) == state


@pytest.mark.parametrize("fails, state", [
    ("lambda: (_ for _ in ()).throw(image.Refusal('this machine is not it: it must not score'))",
     ("refused", "this machine is not it: it must not score")),
    ("lambda: (_ for _ in ()).throw(RuntimeError('a bug'))", ("broken", "exit 1: RuntimeError: a bug")),
    ("lambda: (_ for _ in ()).throw(AttributeError('no_such_symbol'))",
     ("broken", "exit 1: AttributeError: no_such_symbol")),
    ("lambda: '2.39'", ("passed", None)),
])
def test_the_machine_check_child_reports_only_the_barriers_refusal_as_one(fails, state):
    """The child itself, with the machine check stood in for: anything but image.Refusal is a failure."""
    import image_env
    out = child("from invoera.arch import image, pack\npack.machine_check = " + fails + "\n" + image_env._PROBE,
                env=dict(I.ENVIRONMENT))
    assert image_env.outcome(out) == state, out.stderr[-400:]


@pytest.mark.parametrize("value, inside", [("1", True), ("0", False), ("", False), (None, False)])
def test_the_run_says_it_is_the_image_only_with_invoera_image_1(monkeypatch, value, inside):
    import image_env
    if value is None:
        monkeypatch.delenv("INVOERA_IMAGE", raising=False)
    else:
        monkeypatch.setenv("INVOERA_IMAGE", value)
    assert image_env.declared() is inside


def test_the_map_reader(tmp_path):
    maps = "\n".join(["00400000-00401000 r-xp 00000000 08:01 1 /usr/bin/python3.12",
                      "7f00a0000000-7f00a0001000 r--p 00000000 08:01 2 /usr/lib/libm.so.6",
                      "7f00b0000000-7f00b0001000 rwxp 00000000 00:00 0 ",
                      "7f00c0000000-7f00c0001000 r-xp 00000000 08:01 3 /opt/odd name.so (deleted)",
                      "7fff0000-7fff1000 r-xp 00000000 00:00 0 [vdso]"])
    path = tmp_path / "maps"
    path.write_text(maps + "\n")
    assert I.executable(str(path)) == [("400000-401000", "/usr/bin/python3.12", 8, 1, 1),
                                       ("7f00b0000000-7f00b0001000", "", 0, 0, 0),
                                       ("7f00c0000000-7f00c0001000", "/opt/odd name.so (deleted)", 8, 1, 3),
                                       ("7fff0000-7fff1000", "[vdso]", 0, 0, 0)]
    assert I.executable_set(str(path)) == frozenset(I.executable(str(path)))
    path.write_text("7f00d0000000-7f00d0001000 r-xp 00001000 103:1a 1234567 /opt/x.so\n")
    assert I.executable(str(path)) == [("7f00d0000000-7f00d0001000", "/opt/x.so", 0x103, 0x1a, 1234567)]


def test_the_start_environment_reader(tmp_path):
    path = tmp_path / "environ"
    path.write_bytes(b"PATH=/usr/bin:/bin\0EMPTY=\0A=b=c\0\xff=\xfe\0")
    assert I.start_environment(str(path)) == {"PATH": "/usr/bin:/bin", "EMPTY": "", "A": "b=c",
                                              os.fsdecode(b"\xff"): os.fsdecode(b"\xfe")}
    path.write_bytes(b"")
    assert I.start_environment(str(path)) == {}


def test_isolated_mode_is_read_from_the_interpreter(monkeypatch):
    monkeypatch.setattr(sys, "flags", type("F", (), {"isolated": 1})())
    monkeypatch.setattr(sys, "path", ["/usr/lib/python312.zip"])
    assert I.isolated() is True
    monkeypatch.setattr(sys, "path", ["", "/usr/lib/python312.zip"])
    assert I.isolated() is False
    monkeypatch.setattr(sys, "path", ["/usr/lib/python312.zip"])
    monkeypatch.setattr(sys, "flags", type("F", (), {"isolated": 0})())
    assert I.isolated() is False


# -- the barrier on a made-up process ---------------------------------------------------------------------------------
def test_a_process_of_the_image_passes(world):
    assert world.check() == I.LIBC_VERSION


def test_another_c_library_is_refused_first(world, monkeypatch):
    monkeypatch.setattr(I, "libc_version", lambda: "2.36")
    with pytest.raises(RuntimeError, match="glibc 2.36, not the pinned 2.39"):
        world.check(environ={"LD_AUDIT": "/x.so"})


@pytest.mark.parametrize("change, said", [
    (lambda e: e.update(GLIBC_TUNABLES="glibc.cpu.hwcaps=-FMA"), "GLIBC_TUNABLES is not allowed"),
    (lambda e: e.update(LD_AUDIT="/opt/a.so"), "LD_AUDIT is not allowed"),
    (lambda e: e.update(LD_PRELOAD=""), "LD_PRELOAD is not allowed"),
    (lambda e: e.update(LD_BIND_NOW="1"), "LD_BIND_NOW is not allowed"),
    (lambda e: e.update(HOME="/root"), "HOME is not allowed"),
    (lambda e: e.update(OPENBLAS_CORETYPE="Sandybridge"), "OPENBLAS_CORETYPE differs"),
    (lambda e: e.update(OPENBLAS_NUM_THREADS="8"), "OPENBLAS_NUM_THREADS differs"),
    (lambda e: e.update(NPY_DISABLE_CPU_FEATURES=""), "NPY_DISABLE_CPU_FEATURES differs"),
    (lambda e: e.pop("OMP_NUM_THREADS"), "OMP_NUM_THREADS is missing"),
    (lambda e: e.pop("LC_ALL"), "LC_ALL is missing"),
])
def test_the_environment_is_exactly_the_launchers(world, change, said):
    env = dict(I.ENVIRONMENT)
    change(env)
    with pytest.raises(RuntimeError, match=said):
        world.check(environ=env)


def test_the_process_environment_is_read_when_none_is_given(world, monkeypatch):
    for k in list(__import__("os").environ):
        monkeypatch.delenv(k)
    for k, v in I.ENVIRONMENT.items():
        monkeypatch.setenv(k, v)
    maps, start = world.files()
    assert I.check(maps=maps, start=start) == I.LIBC_VERSION
    monkeypatch.setenv("GLIBC_TUNABLES", "x")
    with pytest.raises(I.Refusal, match="GLIBC_TUNABLES is not allowed: "):
        I.check(maps=maps, start=start)


@pytest.mark.parametrize("change, said", [
    (lambda e: e.update(GLIBC_TUNABLES="glibc.cpu.hwcaps=-FMA"),
     "GLIBC_TUNABLES is not allowed at the process's start"),
    (lambda e: e.update(LD_PRELOAD="/opt/x.so"), "LD_PRELOAD is not allowed at the process's start"),
    (lambda e: e.pop("LC_ALL"), "LC_ALL is missing at the process's start"),
    (lambda e: e.update(OPENBLAS_CORETYPE="Zen"), "OPENBLAS_CORETYPE differs at the process's start"),
])
def test_the_environment_the_process_started_with_is_held_too(world, change, said):
    """A variable the loader read and the process removed from os.environ since is still refused."""
    change(world.start)
    with pytest.raises(I.Refusal, match=said):
        world.check()


def test_the_start_environment_comes_before_os_environ_and_must_be_readable(world):
    world.start["HOME"] = "/root"
    with pytest.raises(I.Refusal, match="HOME is not allowed at the process's start"):
        world.check(environ=dict(I.ENVIRONMENT, LD_AUDIT="/x.so"))
    maps, start = world.files()
    with pytest.raises(I.Refusal, match="cannot read the environment it started with"):
        I.check(environ=dict(I.ENVIRONMENT), maps=maps, start=str(world.tmp / "no-environ"))


def test_python_outside_isolated_mode_is_refused(world, monkeypatch):
    monkeypatch.setattr(I, "isolated", lambda: False)
    with pytest.raises(I.Refusal, match="isolated mode \\(python3 -I\\)"):
        world.check()


@pytest.mark.parametrize("content, refused", [(None, False), (b"", False), (b" \n\t", False), (b"/opt/x.so\n", True)])
def test_the_preload_file(world, content, refused):
    if content is not None:
        Path(I.PRELOAD_FILE).write_bytes(content)
    if refused:
        with pytest.raises(RuntimeError, match="preloaded"):
            world.check()
    else:
        assert world.check() == I.LIBC_VERSION


def test_an_unreadable_preload_file_is_ours(world, monkeypatch):
    monkeypatch.setattr(I, "PRELOAD_FILE", str(world.tmp))                # a folder
    with pytest.raises(RuntimeError, match="cannot read"):
        world.check()


def test_a_deleted_mapping_is_refused(world):
    world.add_line("7f2000000000-7f2000001000 r-xp 00000000 08:01 11 /usr/lib/x86_64-linux-gnu/libm.so.6 (deleted)")
    world.manifest["/usr/lib/x86_64-linux-gnu/libm.so.6"] = sha(b"m")
    with pytest.raises(I.Refusal, match="deleted file is mapped executable "
                                        "\\(/usr/lib/x86_64-linux-gnu/libm.so.6\\)"):
        world.check()


def test_an_anonymous_executable_mapping_is_refused(world):
    world.add_line("7f0000000000-7f0000001000 rwxp 00000000 00:00 0 ")
    with pytest.raises(RuntimeError, match="anonymous executable"):
        world.check()


@pytest.mark.parametrize("path", ["/usr/lib/x86_64-linux-gnu/audit.so", "/opt/libz-copy.so", "[stack]"])
def test_an_executable_mapping_the_manifest_does_not_name_is_refused(world, path):
    world.add_line(f"7f1000000000-7f1000001000 r-xp 00000000 08:01 7 {path}")
    with pytest.raises(RuntimeError, match="manifest does not name|is not a file \\(\\[stack\\]\\)"):
        world.check()


def test_a_mapping_whose_bytes_differ_from_the_pin_is_refused(world):
    world.add("/usr/lib/x86_64-linux-gnu/libm.so.6", b"another build", pinned=b"the pinned build")
    with pytest.raises(RuntimeError, match="libm.so.6 is not the pinned file"):
        world.check()


def test_a_file_replaced_at_its_path_since_it_was_mapped_is_refused(world):
    """The file now at the path holds the pinned bytes, but it is another inode than the one mapped: refused."""
    lib = world.add("/opt/libx.so", b"what is mapped", key="/opt/libx.so", pinned=b"pinned")
    world.manifest[lib] = world.manifest.pop("/opt/libx.so")
    new = Path(lib + ".new")
    new.write_bytes(b"pinned")
    new.replace(lib)
    with pytest.raises(I.Refusal, match="libx.so's path is not the one mapped \\(another device or inode\\)"):
        world.check()


@pytest.mark.parametrize("field", ["major", "minor", "inode"])
def test_a_file_whose_device_or_inode_differ_from_the_mappings_is_refused(world, field):
    lib = world.add("/usr/lib/libq.so", b"q")
    line = world.lines.pop()
    rng, perms, off, dev, ino, path = line.split(maxsplit=5)
    major, minor = dev.split(":")
    if field == "major":
        major = f"{int(major, 16) + 1:02x}"
    elif field == "minor":
        minor = f"{int(minor, 16) + 1:02x}"
    else:
        ino = str(int(ino) + 1)
    world.add_line(f"{rng} {perms} {off} {major}:{minor} {ino} {path}")
    assert path == lib
    with pytest.raises(I.Refusal, match="libq.so's path is not the one mapped"):
        world.check()


def test_a_mapped_path_that_is_not_a_regular_file_is_refused(world):
    folder = world.fs / "opt" / "a-folder"
    folder.mkdir(parents=True)
    st = folder.stat()
    world.manifest[str(folder)] = sha(b"")
    world.add_line(f"7f3000000000-7f3000001000 r-xp 00000000 {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x} "
                   f"{st.st_ino} {folder}")
    with pytest.raises(I.Refusal, match="a-folder's path is not the one mapped"):
        world.check()


def test_a_pinned_file_renamed_over_the_path_after_the_identity_check_is_not_what_is_hashed(world, monkeypatch):
    """The race: the mapped file holds other bytes; between the fstat and the read, a file with the pinned bytes is
    renamed over its path. The bytes hashed are the descriptor's (the mapped file's): refused. Hashing by opening
    the path again would read the pinned file and pass."""
    lib = world.add("/opt/librace.so", b"what is mapped", pinned=b"the pinned bytes")
    real = os.fstat
    swapped = []

    def fstat_then_swap(fd):
        st = real(fd)
        if not swapped and os.readlink(f"/proc/self/fd/{fd}") == lib:
            new = Path(lib + ".new")
            new.write_bytes(b"the pinned bytes")
            new.replace(lib)
            swapped.append(lib)
        return st

    monkeypatch.setattr(os, "fstat", fstat_then_swap)
    with pytest.raises(I.Refusal, match="librace.so is not the pinned file"):
        world.check()
    assert swapped == [lib] and Path(lib).read_bytes() == b"the pinned bytes"


def test_the_same_descriptor_that_was_matched_is_hashed(world, monkeypatch):
    """Between the identity check and the hash the path is not opened again."""
    world.add("/usr/lib/libr.so", b"r")
    opened = []
    real = os.open
    monkeypatch.setattr(os, "open", lambda p, *a, **k: opened.append(p) or real(p, *a, **k))
    assert world.check() == I.LIBC_VERSION
    paths = [p for p in opened if str(p).startswith(str(world.fs))]
    assert sorted(paths) == sorted(set(paths)) and len(paths) == 3


def test_a_mapping_that_cannot_be_read_is_ours(world):
    lib = world.add("/usr/lib/x86_64-linux-gnu/libz.so.1.3", b"z")
    os.unlink(lib)
    with pytest.raises(I.Refusal, match="cannot read its mapping of .*/usr/lib/x86_64-linux-gnu/libz.so.1.3"):
        world.check()


def test_a_required_file_that_is_not_mapped_is_refused(world, monkeypatch):
    monkeypatch.setattr(I, "REQUIRED", I.REQUIRED + ("/usr/lib/x86_64-linux-gnu/libm.so.6",))
    with pytest.raises(RuntimeError, match="has not mapped /usr/lib/x86_64-linux-gnu/libm.so.6"):
        world.check()


@pytest.mark.parametrize("what, value, said", [
    ("dispatch", ("X86_V3", "X86_V4"), "numpy dispatches \\['X86_V3', 'X86_V4'\\]"),
    ("dispatch", (), "numpy dispatches \\[\\]"),
    ("blas", ("Sandybridge", 1), "core Sandybridge with 1 threads"),
    ("blas", ("Zen", 1), "core Zen"),
    ("blas", ("Haswell", 8), "with 8 threads"),
])
def test_the_maths_settings(world, monkeypatch, what, value, said):
    monkeypatch.setattr(I, what, lambda: value)
    with pytest.raises(RuntimeError, match=said):
        world.check()


def test_the_order_is_library_environment_preload_mappings_maths(world, monkeypatch):
    monkeypatch.setattr(I, "blas", lambda: ("Zen", 8))
    world.add_line("7f0000000000-7f0000001000 rwxp 00000000 00:00 0 ")
    with pytest.raises(RuntimeError, match="anonymous"):
        world.check()
    Path(I.PRELOAD_FILE).write_bytes(b"/x.so")
    with pytest.raises(RuntimeError, match="preloaded"):
        world.check()
    with pytest.raises(RuntimeError, match="HOME"):
        world.check(environ=dict(I.ENVIRONMENT, HOME="/"))


def test_no_glibc_is_ours(monkeypatch):
    import ctypes

    class NoGlibc:
        def __getattr__(self, name):
            raise AttributeError(name)

    monkeypatch.setattr(ctypes, "CDLL", lambda *_: NoGlibc())
    with pytest.raises(RuntimeError, match="not glibc"):
        I.libc_version()


# -- the hooks run the barrier first ----------------------------------------------------------------------------------
def test_the_hooks_run_the_barrier_before_anything_else(monkeypatch):
    """worker_start() and machine_check(): a barrier refusal is what they raise, even when the known answer and the
    memory file would fail too."""
    def refuse(**_):
        raise RuntimeError("barrier")

    def memfd(*_):
        raise AssertionError("the memory file came before the barrier")

    monkeypatch.setattr(I, "check", refuse)
    monkeypatch.setattr(I, "set_maths", lambda: None)
    monkeypatch.setattr(S, "KNOWN_ANSWER", "0" * 64)
    monkeypatch.setattr(P, "_memfd", memfd)
    monkeypatch.setattr(S, "_started", None)
    for hook in (S.worker_start, P.machine_check):
        with pytest.raises(RuntimeError, match="^barrier$"):
            hook()
    assert S._started is None


def test_the_worker_start_sets_the_maths_before_the_barrier(monkeypatch):
    calls = []
    monkeypatch.setattr(I, "set_maths", lambda: calls.append("set"))
    monkeypatch.setattr(I, "check", lambda **_: calls.append("check") or I.LIBC_VERSION)
    monkeypatch.setattr(S, "known_answer", lambda: calls.append("known") or I.LIBC_VERSION)
    monkeypatch.setattr(S, "_started", None)
    assert S.worker_start() == I.LIBC_VERSION and calls == ["set", "check", "known"]


# -- on the validator image, in a real child --------------------------------------------------------------------------
@image_only
def test_on_the_image_a_clean_child_passes_every_hook():
    out = child("from invoera.arch import image, pack, sample\n"
                "print(image.check(), pack.machine_check(), sample.worker_start())")
    assert out.returncode == 0 and out.stdout.split() == [I.LIBC_VERSION] * 3, out.stderr[-400:]


@image_only
@pytest.mark.parametrize("extra, said", [
    ({"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-FMA"}, "GLIBC_TUNABLES is not allowed"),
    ({"LD_AUDIT": "/nonexistent-audit.so"}, "LD_AUDIT is not allowed"),
    ({"LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libm.so.6"}, "LD_PRELOAD is not allowed"),
    ({"OPENBLAS_CORETYPE": "Sandybridge"}, "OPENBLAS_CORETYPE differs"),
    ({"OPENBLAS_NUM_THREADS": "8"}, "OPENBLAS_NUM_THREADS differs"),
])
def test_on_the_image_a_child_in_another_environment_is_refused(extra, said):
    out = child("from invoera.arch import pack; pack.machine_check()", env=dict(I.ENVIRONMENT, **extra))
    assert out.returncode != 0 and said in out.stderr, out.stderr[-400:]


@image_only
def test_on_the_image_openblas_core_and_threads_are_checked_themselves():
    """The environment allowed as it is, the maths checks still bite: another core, or threads set after the start."""
    core = child("from invoera.arch import image\nimage.ENVIRONMENT['OPENBLAS_CORETYPE'] = 'Sandybridge'\n"
                 "image.check()", env=dict(I.ENVIRONMENT, OPENBLAS_CORETYPE="Sandybridge"))
    assert core.returncode != 0 and "OpenBLAS runs core Sandybridge with 1 threads" in core.stderr, core.stderr[-400:]
    threads = child("from invoera.arch import image\nimage._openblas().scipy_openblas_set_num_threads64_(8)\n"
                    "image.check()")
    assert threads.returncode != 0 and "with 8 threads" in threads.stderr, threads.stderr[-400:]
    fixed = child("from invoera.arch import image\nimage._openblas().scipy_openblas_set_num_threads64_(8)\n"
                  "image.set_maths()\nprint(image.check())")
    assert fixed.returncode == 0 and fixed.stdout.strip() == I.LIBC_VERSION, fixed.stderr[-400:]


@image_only
@pytest.mark.parametrize("delete, said", [(False, "which the manifest does not name"),
                                          (True, "deleted file is mapped executable")])
def test_on_the_image_another_library_or_a_deleted_one_is_refused(tmp_path, delete, said):
    copy = tmp_path / "libz-copy.so"
    shutil.copyfile("/usr/lib/x86_64-linux-gnu/libz.so.1.3", copy)
    out = child("import ctypes, os, sys\nctypes.CDLL(sys.argv[1])\n"
                "if sys.argv[2] == '1': os.unlink(sys.argv[1])\n"
                "from invoera.arch import image; image.check()", str(copy), "1" if delete else "0")
    assert out.returncode != 0 and said in out.stderr, out.stderr[-400:]


SETPRIV = "/usr/bin/setpriv"


@image_only
def test_on_the_image_a_child_without_any_capability_passes_every_hook():
    """The runner's user holds no capability (no CAP_SYS_ADMIN, so /proc/self/map_files cannot be opened): the
    barrier opens each mapped file by its path, so the hooks pass there too."""
    if not Path(SETPRIV).exists():
        pytest.fail(f"the image needs {SETPRIV} for this test")
    out = subprocess.run([SETPRIV, "--bounding-set=-all", "--inh-caps=-all", "--", sys.executable, "-I", "-c",
                          START + "import os\nfrom invoera.arch import image, pack, sample\n"
                          "assert open('/proc/self/status').read().count('CapEff:\\t0000000000000000') == 1\n"
                          "try:\n    os.open('/proc/self/map_files/' + image.executable()[0][0], os.O_RDONLY)\n"
                          "except PermissionError:\n    print('map_files closed')\n"
                          "print(image.check(), pack.machine_check(), sample.worker_start())", str(ROOT)],
                         cwd=ROOT, env=dict(I.ENVIRONMENT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.split() == ["map_files", "closed"] + [I.LIBC_VERSION] * 3, \
        out.stderr[-600:]


@image_only
def test_on_the_image_a_variable_removed_from_os_environ_after_the_start_is_refused():
    out = child("import os\nos.environ.pop('GLIBC_TUNABLES')\nfrom invoera.arch import sample\nsample.worker_start()",
                env=dict(I.ENVIRONMENT, GLIBC_TUNABLES="glibc.cpu.hwcaps=-FMA"))
    assert out.returncode != 0 and "GLIBC_TUNABLES is not allowed at the process's start" in out.stderr, \
        out.stderr[-400:]


@image_only
def test_on_the_image_a_child_outside_isolated_mode_is_refused():
    out = subprocess.run([sys.executable, "-c", START + "from invoera.arch import image; image.check()", str(ROOT)],
                         cwd=ROOT, env=dict(I.ENVIRONMENT), capture_output=True, text=True, timeout=120)
    assert out.returncode != 0 and "isolated mode" in out.stderr, out.stderr[-400:]


@image_only
def test_on_the_image_a_worker_that_maps_a_library_after_its_start_samples_nothing(tmp_path):
    copy = tmp_path / "libz-copy.so"
    shutil.copyfile("/usr/lib/x86_64-linux-gnu/libz.so.1.3", copy)
    out = child("import ctypes, sys\nfrom invoera.arch import image, sample\nsample.worker_start()\n"
                "ctypes.CDLL(sys.argv[1])\nsample.answer(None, None, None, None)", str(copy))
    assert out.returncode != 0 and "mapped executable code since worker_start()" in out.stderr, out.stderr[-400:]
