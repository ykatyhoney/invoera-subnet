"""The validator image's barrier (cwm-image/1): everything executable in the process, and everything that steers it,
is pinned.

The sampler's bytes (invoera.arch.sample) and the listed architectures' outputs depend on the code that runs them
(numpy, OpenBLAS, libm, the C library, the dynamic loader, the Python binary) and on what steers that code (the
loader's environment, numpy's CPU dispatch, OpenBLAS's kernel and thread count). The validator image pins all of it,
and every process that loads a pack or samples runs check() first, before any pack:

  1. the C library is glibc at LIBC_VERSION;
  2. the environment is exactly ENVIRONMENT, the launcher's allow-list for the machine class: no other variable
     (GLIBC_TUNABLES, LD_AUDIT, LD_PRELOAD, any LD_* included) and no other value. Both the environment the process
     was started with (/proc/self/environ, what the loader read) and os.environ are held to it, so a variable
     removed from os.environ after the start is still refused;
  3. the process is Python's isolated mode (python3 -I: no PYTHON* variable, no user site, the current folder not
     on sys.path);
  4. /etc/ld.so.preload is absent or blank;
  5. every executable mapping of the process (read from /proc/self/maps after numpy's core, linear algebra and
     random modules are loaded) is a file in MANIFEST, with its pinned sha-256. Each file is opened by its path and
     must be the very file mapped: its device and inode (fstat of the open descriptor) equal those the mapping's
     line in /proc/self/maps gives, and the bytes hashed are read from that descriptor. So a file replaced at its
     path since it was mapped is refused, and no capability is needed (/proc/self/map_files cannot be opened
     without CAP_SYS_ADMIN, which the runner's user does not hold). A mapping marked "(deleted)", an anonymous
     executable mapping, or a file the manifest does not name is refused. The kernel's [vdso] and [vsyscall] are
     the only others allowed. The core files (REQUIRED) must be mapped;
  6. the maths settings: numpy's active dispatch set is exactly MATHS["dispatch"], and the bundled OpenBLAS runs
     core MATHS["blas_core"] with MATHS["blas_threads"] threads (set_maths() sets the thread count; the core comes
     from the environment).

Any mismatch raises Refusal (a RuntimeError): ours, the validator refuses to score; a miner's pack is never blamed
for it. The sampler's known answer (invoera.arch.sample.known_answer) follows as a second layer.

The barrier holds when it runs. Code mapped later would not be checked, so every process imports what it will use
before it (the runner: invoera.runner.machine_checks), and executable_set() lets a process compare its mappings
later with those it had at the check (the sampler does so before each case). Python source files (the standard
library's, numpy's) are not executable mappings: they are pinned by the image and the locked wheels, not here.

On overlayfs the device and inode in /proc/self/maps can differ from those fstat gives, depending on the kernel;
the image's tests run on its real file system (docs/development.md).

MANIFEST is generated from the build machine (Ubuntu 24.04: libc6 2.39-0ubuntu8.14, python3.12 3.12.3-1ubuntu0.19,
libbz2-1.0 1.0.8-5.1ubuntu0.1, liblzma5 5.6.1+really5.4.5-1ubuntu0.4; the locked numpy 2.5.5 wheel) until the image
build produces it. A path below site-packages is keyed by its path there; any other by its absolute path. A new image
changes it here, in a release of its own.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import stat
import sys
from pathlib import Path

__all__ = ["CLASS", "ENVIRONMENT", "LIBC_VERSION", "MANIFEST", "MATHS", "PRELOAD_FILE", "REQUIRED", "Refusal", "blas",
           "check", "dispatch", "executable", "executable_set", "isolated", "libc_version", "set_maths",
           "start_environment"]


class Refusal(RuntimeError):
    """The barrier's refusal: this process is not one the validator image allows (ours: it must not score)."""

LIBC_VERSION = "2.39"
CLASS = "x86-64-v3-haswell"
ENVIRONMENT = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OPENBLAS_CORETYPE": "Haswell", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
               "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}
MATHS = {"dispatch": ("X86_V3",), "blas_core": "Haswell", "blas_threads": 1}
PRELOAD_FILE = "/etc/ld.so.preload"
KERNEL = frozenset(("[vdso]", "[vsyscall]"))
OPENBLAS = "numpy.libs/libscipy_openblas64_-4b78795a.so"
MANIFEST = {
    "/usr/bin/python3.12":
        "665275d9e92ca17f6d04903b20c235ff1071d121c0a920ce1e08b6f234c7091a",
    "/usr/lib/python3.12/lib-dynload/_bz2.cpython-312-x86_64-linux-gnu.so":
        "225e2bc6f63407a99de5a5c7b287267cfbf31ee648c93b8ed3dd4407b1dbf93e",
    "/usr/lib/python3.12/lib-dynload/_contextvars.cpython-312-x86_64-linux-gnu.so":
        "5eb0afc1c2176fde467ae99299496350ab810519a9691c1290878801bfe8ce86",
    "/usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so":
        "54f3e2b3b871c8fdee6376371779133f03d2d70cb803642dff1fa2ecc536eaec",
    "/usr/lib/python3.12/lib-dynload/_decimal.cpython-312-x86_64-linux-gnu.so":
        "f10da889b1a290fe5008615d5cd43b0b2f51d21a596cd6107f3bf8b2537ea37a",
    "/usr/lib/python3.12/lib-dynload/_hashlib.cpython-312-x86_64-linux-gnu.so":
        "162ddd48185bf1b41b802291370e0beaaa88ea5c495f02d052b0c9a3a06a02b8",
    "/usr/lib/python3.12/lib-dynload/_json.cpython-312-x86_64-linux-gnu.so":
        "f1ed63104b81c517bb1a2b28ce40a1dec69b55027b6570003fe43351b79c20a9",
    "/usr/lib/python3.12/lib-dynload/_lzma.cpython-312-x86_64-linux-gnu.so":
        "3c90bd99919d5f9a678161c2dc43adbd1478e17a17773b7fc61e47d30be87e6c",
    "/usr/lib/python3.12/lib-dynload/mmap.cpython-312-x86_64-linux-gnu.so":
        "6ea70747d77a73d77f288088fdf23d0a298cd935dd2058fa11bd3fc598146e4a",
    "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2":
        "f71b2e91eeb83b69f3ab1b68cb85e1092fcf7c722782f26c4621e6b4d1e0c978",
    "/usr/lib/x86_64-linux-gnu/libbz2.so.1.0.4":
        "cc08c9f50a8009ffd6391e0116a100369b11ca9238fa52392c019e6645b122a1",
    "/usr/lib/x86_64-linux-gnu/libc.so.6":
        "18840a43bdeaf17ca5ff5d8f05c1faf72eba59697d0f272594fd35aa6d3a8e8a",
    "/usr/lib/x86_64-linux-gnu/libcrypto.so.3":
        "2785b623b3867b92d9c996b65b475a2e7ea048fd62155b80db5fbc1ead88b05e",
    "/usr/lib/x86_64-linux-gnu/libexpat.so.1.9.1":
        "dd8d939e5f1f5382f906875dd8973c9783ad04908e9ce903c850f56cea370ff6",
    "/usr/lib/x86_64-linux-gnu/libffi.so.8.1.4":
        "00f593fe192f2851b8ce23b25cec2488d769beb5a8f63e8c9e563071e1075153",
    "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1":
        "96c052980c61f341ed58c5286b8c4f14d798ddfd83bd72a2e80a4a8262b0a76f",
    "/usr/lib/x86_64-linux-gnu/liblzma.so.5.4.5":
        "26b37d25f7ca2a2d348de8ecabacda12e921cd933b21fa069a179760db77219d",
    "/usr/lib/x86_64-linux-gnu/libm.so.6":
        "9741a2484ff6349e54c4ad74eae707c59f8e3e8b1cc690154b0100bb04dc0bf4",
    "/usr/lib/x86_64-linux-gnu/libpthread.so.0":
        "675c84b191b4ea58c04d7b2d46a773bc34f14ee21f26a7e13c1c102e7f57c0db",
    "/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.33":
        "a0a19f42e7000e42d63823b037626f771c2ee79be75869aed9bb16b011cc70e1",
    "/usr/lib/x86_64-linux-gnu/libz.so.1.3":
        "f61677c7bdb7c2aa2a243ea781bfd16afcb361cede7b4ef76127a9d8eb9a5242",
    "numpy.libs/libscipy_openblas64_-4b78795a.so":
        "ad494a874a8241624183202c0313c67605d648c3b3d6807d899bd6b350347472",
    "numpy/_core/_multiarray_tests.cpython-312-x86_64-linux-gnu.so":
        "7040f354abb05ba34ad994169f12dd693ac68ada9ca2c4e1aedec5fe9257f149",
    "numpy/_core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so":
        "1650f5b6a42b0022f9821b475725469237dbc77595f1d5c7ae7bbc0288002095",
    "numpy/_core/_operand_flag_tests.cpython-312-x86_64-linux-gnu.so":
        "d985fc6e648abe43a0d11d9e9c1c49c15a3020936c6105c159cc9ab2ff2e41f0",
    "numpy/_core/_rational_tests.cpython-312-x86_64-linux-gnu.so":
        "78af03cdcfceda20ddb0063c7eb1b6fa149c79710173644c7e0a5b8b75142b91",
    "numpy/_core/_simd.cpython-312-x86_64-linux-gnu.so":
        "a9c824abd21fdfd4cd782116defce75bda96dde5bdf453107a7632dc766afd9d",
    "numpy/_core/_struct_ufunc_tests.cpython-312-x86_64-linux-gnu.so":
        "895b0c3376a227d8f2f9f35465876cd6b381daa177effa7a3070c7d31bba8688",
    "numpy/_core/_umath_tests.cpython-312-x86_64-linux-gnu.so":
        "56dcb67e8abfe3d9e5d8c1c8775d9e1c02b86042a5328556bc3d3ccaff1aa328",
    "numpy/fft/_pocketfft_umath.cpython-312-x86_64-linux-gnu.so":
        "29a1547b480b7ddc1e45cdc772b3f4b614cccced70204181bf5d3ad138a04ebb",
    "numpy/linalg/_umath_linalg.cpython-312-x86_64-linux-gnu.so":
        "bbb371a2756b95b972eab4127f90f470a0e801bd88879e0555fde7537fb27b1e",
    "numpy/linalg/lapack_lite.cpython-312-x86_64-linux-gnu.so":
        "2190f8688e6978772f82a9b0b98c9a0cf0564eac9e78c4970b2c760da8b84386",
    "numpy/random/_bounded_integers.cpython-312-x86_64-linux-gnu.so":
        "4d17a888065bf4675783f42e6f7beacdff995709592af062c5dd776849af1e0e",
    "numpy/random/_common.cpython-312-x86_64-linux-gnu.so":
        "7969a217e480337bc762708cfbfb566705a108d3eb7761a2508affc6728797cb",
    "numpy/random/_generator.cpython-312-x86_64-linux-gnu.so":
        "7af52e74794208e080538ecec6594d12b1974e2aa9dbbb15e01ad31f565a7415",
    "numpy/random/_mt19937.cpython-312-x86_64-linux-gnu.so":
        "ea055eff7d6c606aa51f86b32a7320664a582cd06f313e2861c800fd22a5c107",
    "numpy/random/_pcg64.cpython-312-x86_64-linux-gnu.so":
        "7927e2b3321c24684ffe16e27071b55a305011fd7d88d9621ae8a53228556036",
    "numpy/random/_philox.cpython-312-x86_64-linux-gnu.so":
        "a68a2b2dbee86c182c16bf304466e9ea5ca9b9cca4cca4d49ad1dcccb2faef6f",
    "numpy/random/_sfc64.cpython-312-x86_64-linux-gnu.so":
        "95328b8d0ec76348378d4f7b31f18095ef2904092648637a5e8f5f4e3b2d2e07",
    "numpy/random/bit_generator.cpython-312-x86_64-linux-gnu.so":
        "af377c32375873d478cd707ff79c88cfaa316d06f0a4e35c5eed703389520389",
    "numpy/random/mtrand.cpython-312-x86_64-linux-gnu.so":
        "f65dc6d998db253c83c4acbc646bee7b4bf0feae73f5f685eb64d72cd37c0b38",
}
REQUIRED = ("/usr/bin/python3.12", "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
            "/usr/lib/x86_64-linux-gnu/libc.so.6", "/usr/lib/x86_64-linux-gnu/libm.so.6", OPENBLAS,
            *(f"numpy/{k}.cpython-312-x86_64-linux-gnu.so" for k in
              ("_core/_multiarray_umath", "linalg/_umath_linalg", "random/bit_generator", "random/_common",
               "random/_bounded_integers", "random/_generator", "random/_philox")))


def libc_version() -> str:
    """The C library's version string (glibc's gnu_get_libc_version), or RuntimeError (ours) if there is none."""
    try:
        f = ctypes.CDLL(None).gnu_get_libc_version
    except (OSError, AttributeError) as e:
        raise Refusal(f"this machine's C library is not glibc ({e}): it must not score") from None
    f.restype = ctypes.c_char_p
    return f().decode()


def _site() -> Path:
    import numpy

    return Path(numpy.__file__).resolve().parent.parent


def executable(maps: str = "/proc/self/maps") -> list[tuple[str, str, int, int, int]]:
    """(range, path or pseudo-name or "" when anonymous, device major, device minor, inode) of each executable
    mapping, in order."""
    out = []
    for line in Path(maps).read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 5 or "x" not in parts[1]:
            continue
        lo, hi = parts[0].split("-")
        major, minor = parts[3].split(":")
        out.append((f"{int(lo, 16):x}-{int(hi, 16):x}", parts[5].strip() if len(parts) == 6 else "",
                    int(major, 16), int(minor, 16), int(parts[4])))
    return out


def executable_set(maps: str = "/proc/self/maps") -> frozenset:
    """The process's executable mappings as a set, to compare with the set it had at the check."""
    return frozenset(executable(maps))


def start_environment(path: str = "/proc/self/environ") -> dict:
    """The environment the process was started with (what the loader read), from its own /proc entry."""
    out = {}
    for item in Path(path).read_bytes().split(b"\0"):
        if item:
            name, _, value = item.partition(b"=")
            out[os.fsdecode(name)] = os.fsdecode(value)
    return out


def isolated() -> bool:
    """Whether Python runs in isolated mode (-I) with the current folder off sys.path."""
    return bool(sys.flags.isolated) and "" not in sys.path


def _key(path: str, site: Path) -> str:
    try:
        return Path(path).relative_to(site).as_posix()
    except ValueError:
        return path


def _sha256_mapped(path: str, major: int, minor: int, inode: int) -> str | None:
    """The sha-256 of the file at path read through one descriptor, or None when that file is not the one mapped (its
    device or inode differ from the mapping's, or it is not a regular file). OSError when it cannot be opened."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_ino != inode or os.major(st.st_dev) != major
                or os.minor(st.st_dev) != minor):
            return None
        h = hashlib.sha256()
        while block := os.read(fd, 1 << 20):
            h.update(block)
        return h.hexdigest()
    finally:
        os.close(fd)


def _environment(env: dict, when: str) -> None:
    for name in sorted(set(env) | set(ENVIRONMENT)):
        if env.get(name) != ENVIRONMENT.get(name):
            what = "is not allowed" if name not in ENVIRONMENT else "is missing" if name not in env else "differs"
            raise Refusal(f"the environment variable {name} {what}{when}: this machine must not score")


def _openblas():
    import numpy  # (maps the bundled OpenBLAS)

    lib = ctypes.CDLL(str(Path(numpy.__file__).resolve().parent.parent / OPENBLAS))
    lib.scipy_openblas_get_corename64_.restype = ctypes.c_char_p
    lib.scipy_openblas_get_num_threads64_.restype = ctypes.c_int
    lib.scipy_openblas_set_num_threads64_.argtypes = [ctypes.c_int]
    return lib


def blas() -> tuple[str, int]:
    """The bundled OpenBLAS's core name and thread count."""
    lib = _openblas()
    return lib.scipy_openblas_get_corename64_().decode("ascii", "replace"), lib.scipy_openblas_get_num_threads64_()


def set_maths() -> None:
    """Set what can be set at run time: OpenBLAS's thread count (its core is chosen from the environment at load)."""
    _openblas().scipy_openblas_set_num_threads64_(MATHS["blas_threads"])


def dispatch() -> tuple:
    """numpy's active run-time dispatch set."""
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    return tuple(f for f in __cpu_dispatch__ if __cpu_features__.get(f))


def check(*, environ=None, maps: str = "/proc/self/maps", start: str = "/proc/self/environ") -> str:
    """The barrier, in its order; the C library's version, or Refusal (ours: the validator must not score)."""
    version = libc_version()
    if version != LIBC_VERSION:
        raise Refusal(f"this machine's C library is glibc {version}, not the pinned {LIBC_VERSION}: "
                      "it must not score")
    try:
        at_start = start_environment(start)
    except OSError as e:
        raise Refusal(f"this process cannot read the environment it started with ({e}): it must not score") from None
    _environment(at_start, " at the process's start")
    _environment(dict(os.environ if environ is None else environ), "")
    if not isolated():
        raise Refusal("Python does not run in isolated mode (python3 -I): this process must not score")
    try:
        preload = Path(PRELOAD_FILE).read_bytes()
    except FileNotFoundError:
        preload = b""
    except OSError as e:
        raise Refusal(f"this machine cannot read {PRELOAD_FILE} ({e}): it must not score") from None
    if preload.strip():
        raise Refusal(f"a library is preloaded ({PRELOAD_FILE}): this machine must not score")
    import numpy.linalg  # noqa: F401  (map every compiled library the runner and the sampler use)
    import numpy.random

    numpy.random.Generator(numpy.random.Philox(0)).poisson(1.0)
    _openblas()
    site, seen = _site(), set()
    for _, path, major, minor, inode in executable(maps):
        if path in KERNEL:
            continue
        if not path:
            raise Refusal("an anonymous executable mapping: this machine must not score")
        if not path.startswith("/"):
            raise Refusal(f"an executable mapping that is not a file ({path}): this machine must not score")
        if path.endswith(" (deleted)"):
            raise Refusal(f"a deleted file is mapped executable ({_key(path[:-10], site)}): "
                          "this machine must not score")
        key = _key(path, site)
        want = MANIFEST.get(key)
        if want is None:
            raise Refusal(f"this machine runs {key}, which the manifest does not name: it must not score")
        try:
            digest = _sha256_mapped(path, major, minor, inode)
        except OSError as e:
            raise Refusal(f"this machine cannot read its mapping of {key} ({e}): it must not score") from None
        if digest is None:
            raise Refusal(f"the file at {key}'s path is not the one mapped (another device or inode): "
                          "this machine must not score")
        if digest != want:
            raise Refusal(f"this machine's {key} is not the pinned file: it must not score")
        seen.add(key)
    missing = [k for k in REQUIRED if k not in seen]
    if missing:
        raise Refusal(f"this machine has not mapped {missing[0]}: it must not score")
    active = dispatch()
    if active != MATHS["dispatch"]:
        raise Refusal(f"numpy dispatches {list(active)}, not {list(MATHS['dispatch'])}: "
                      "this machine must not score")
    core, threads = blas()
    if core != MATHS["blas_core"] or threads != MATHS["blas_threads"]:
        raise Refusal(f"OpenBLAS runs core {core} with {threads} threads, not {MATHS['blas_core']} with "
                      f"{MATHS['blas_threads']}: this machine must not score")
    return version
