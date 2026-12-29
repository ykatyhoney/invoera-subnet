"""The runner: the process that loads one pack and answers its requests (cwm-runner/1).

It is our code. The launcher starts it as `python3 -I -m invoera.runner CONFIG` in the pack's box, with the machine
class's environment and nothing else. CONFIG is one JSON object:
    {"pack": the pack folder (absolute), "digest": the receipt's pack digest, "arch": the contract's [id, spec
     sha-256] pairs, "max_bytes": pack_max_bytes, "max_params": pack_max_params}
stdin and stdout carry invoera.runpipe frames only; anything else the process prints goes to stderr.

In order:
1. Before boot, the machine checks: the config; every module the run will use is imported (RUNTIME), so that all the
   code it will run is mapped when the barrier looks; the maths settings are set (invoera.arch.image.set_maths); then
   pack.machine_check(): the image's barrier (the pinned C library, the exact environment, every executable mapping
   against the manifest, numpy's dispatch and OpenBLAS's core and threads), a sealed read-only map, the sampler's
   known answer. No file of the pack has been opened. A failure exits with EXIT_LAUNCH before boot: a launch fault,
   ours.
2. It writes boot, then waits for go. Anything but go (another frame, end of input) exits with EXIT_LAUNCH.
3. On go it loads the pack (invoera.arch.listed.load: the reader's checks, the receipt's digest, the build). This is
   the hand-over: from here every exit is the pack's. A refused pack exits with EXIT_REFUSED and its refusal code on
   stderr; any other error with EXIT_FAULT.
4. It writes ready (runpipe.ready_payload: the digest it computed and the pack's architecture).
5. The serve loop, total per case: one request frame (cwmreq01, invoera.arch.features), one reply of exactly
   reply_length(rows) bytes, float64 little-endian, head after head. The forward runs under
   np.errstate(all="ignore"); an exception in one case's forward, or outputs of another shape, give a reply of NaNs
   of that case's length, which the sampler voids. Only a MemoryError, a request that is not one (EXIT_REQUEST), an
   exit, a signal or the validator's deadlines end the run. End of input at a frame boundary ends it with 0.
The runner never samples: the sampled futures are drawn by our worker (invoera.arch.sample), whose worker_start()
runs before its first case.
"""
from __future__ import annotations

import importlib
import json
import os
import struct
import sys

EXIT_LAUNCH = 3            # before go: ours
EXIT_REFUSED = 10          # the pack was refused after go
EXIT_FAULT = 11            # any other error after go (memory included)
EXIT_REQUEST = 12          # a request frame that is not one
MAX_REQUEST_BYTES = 64 << 20
MAX_ROWS = 100_000
MAX_PRODUCTS = 4096
CONFIG_KEYS = frozenset(("pack", "digest", "arch", "max_bytes", "max_params"))
_HEADER = struct.Struct(">I")

__all__ = ["EXIT_FAULT", "EXIT_LAUNCH", "EXIT_REFUSED", "EXIT_REQUEST", "RUNTIME", "machine_checks", "main",
           "parse_config", "serve"]


class _Exit(Exception):
    def __init__(self, code: int, text: str):
        super().__init__(text)
        self.code = code


def parse_config(text: str) -> dict:
    """The config, or ValueError."""
    def unique(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError("a key given twice in the config")
        return dict(pairs)

    c = json.loads(text, object_pairs_hook=unique)
    if type(c) is not dict or set(c) != CONFIG_KEYS:
        raise ValueError(f"the config must hold exactly {sorted(CONFIG_KEYS)}")
    if type(c["pack"]) is not str or not os.path.isabs(c["pack"]):
        raise ValueError("pack must be an absolute folder path")
    for k in ("max_bytes", "max_params"):
        if type(c[k]) is not int or not 1 <= c[k] <= 1 << 30:
            raise ValueError(f"{k} must be an integer from 1 to 2^30")
    from invoera.arch import listed

    c["listed"] = listed.check_listed(c["arch"])
    if type(c["digest"]) is not str or len(c["digest"]) != 64 or not all(ch in "0123456789abcdef"
                                                                           for ch in c["digest"]):
        raise ValueError("digest must be 64 lower-case hex digits")
    return c


# Every module the run imports after boot (the load, the pack digest, the forwards, the frames), imported before the
# barrier: what they map is then checked with the rest, and nothing executable is mapped after it.
RUNTIME = ("invoera.arch.listed", "invoera.arch.gbt", "invoera.arch.seq", "invoera.arch.features",
           "invoera.arch.pack", "invoera.commitment", "invoera.weekrecord", "invoera.runpipe")


def machine_checks() -> str:
    """Every check before boot: the run's modules imported, the maths settings set, then the machine check; the C
    library's version, or RuntimeError (ours)."""
    for name in RUNTIME:
        importlib.import_module(name)
    from invoera.arch import image, pack

    image.set_maths()
    return pack.machine_check()


class _Pipe:
    """Frames on two descriptors: reads from fd_in, writes to fd_out."""

    def __init__(self, fd_in: int, fd_out: int):
        self.fd_in, self.fd_out = fd_in, fd_out

    def _read(self, n: int, *, at_boundary: bool = False) -> bytes | None:
        out = bytearray()
        while len(out) < n:
            chunk = os.read(self.fd_in, n - len(out))
            if not chunk:
                if at_boundary and not out:
                    return None
                raise EOFError
            out += chunk
        return bytes(out)

    def read_frame(self, limit: int) -> bytes | None:
        """A frame's payload, None at end of input on a frame boundary; ValueError over limit, EOFError cut short."""
        head = self._read(_HEADER.size, at_boundary=True)
        if head is None:
            return None
        (size,) = _HEADER.unpack(head)
        if size > limit:
            raise ValueError(f"a frame of {size} bytes, over {limit}")
        return self._read(size)

    def write_frame(self, payload: bytes) -> None:
        view = memoryview(_HEADER.pack(len(payload)) + payload)
        while view:
            view = view[os.write(self.fd_out, view):]


def _reply(loaded, request: bytes) -> bytes:
    import numpy as np

    from invoera.arch.features import HEAD_NAMES, OUTPUTS, decode_request, reply_length

    try:
        heads, series, index = decode_request(request, max_rows=MAX_ROWS, max_products=MAX_PRODUCTS)
    except ValueError as e:
        raise _Exit(EXIT_REQUEST, f"a request that is not one: {e}") from None
    rows = {h: heads[h].shape[0] for h in HEAD_NAMES}
    try:
        with np.errstate(all="ignore"):
            out = loaded.module.forward(loaded.model, heads, series, index)
            parts = []
            for h in HEAD_NAMES:
                a = np.ascontiguousarray(out[h], dtype="<f8")
                if a.shape != (rows[h], OUTPUTS[h]):
                    raise ValueError("outputs of another shape")
                parts.append(a.tobytes())
        return b"".join(parts)
    except MemoryError:
        raise
    except Exception:                                   # noqa: BLE001 - total per case: NaNs, which the sampler voids
        return np.full(reply_length(rows) // 8, np.nan, dtype="<f8").tobytes()


def serve(config: dict, pipe: _Pipe, stage: dict | None = None) -> int:
    """Boot, go, load, ready and the serve loop on pipe; the exit code. stage["at"] becomes "pack" at go."""
    from invoera.runpipe import BOOT, GO, ready_payload

    pipe.write_frame(BOOT)
    try:
        go = pipe.read_frame(len(GO))
    except (ValueError, EOFError) as e:
        raise _Exit(EXIT_LAUNCH, f"before go: {e or 'input cut short'}") from None
    if go != GO:
        raise _Exit(EXIT_LAUNCH, "before go: the first frame from the validator is not go")
    # -- the hand-over: from here every exit is the pack's ----------------------------------------------------------
    if stage is not None:
        stage["at"] = "pack"
    from invoera.arch import listed
    from invoera.arch.pack import PackError

    try:
        loaded = listed.load(config["pack"], digest=config["digest"], max_bytes=config["max_bytes"],
                             max_params=config["max_params"], listed=config["listed"])
    except PackError as e:
        raise _Exit(EXIT_REFUSED, f"pack refused: {e.code}") from None
    pipe.write_frame(ready_payload(loaded.pack.digest, loaded.pack.arch))
    while True:
        try:
            request = pipe.read_frame(MAX_REQUEST_BYTES)
        except (ValueError, EOFError) as e:
            raise _Exit(EXIT_REQUEST, f"a request frame that is not one: {e or 'input cut short'}") from None
        if request is None:
            return 0
        pipe.write_frame(_reply(loaded, request))


def _frames_only() -> int:
    """A private descriptor for the frames; fd 1 and sys.stdout then lead to stderr, so that nothing else this
    process writes, from Python or from C, can reach the validator as a frame."""
    fd_out = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return fd_out


def main(argv: list[str]) -> int:
    fd_in, fd_out = 0, _frames_only()
    stage = {"at": "launch"}
    try:
        if len(argv) != 1:
            raise _Exit(EXIT_LAUNCH, "usage: python3 -I -m invoera.runner CONFIG")
        try:
            config = parse_config(argv[0])
            version = machine_checks()
        except (ValueError, RuntimeError) as e:
            raise _Exit(EXIT_LAUNCH, f"before boot: {e}") from None
        from invoera.arch.image import CLASS
        print(f"cwm-runner/1 boot: glibc {version}, class {CLASS}", file=sys.stderr, flush=True)
        return serve(config, _Pipe(fd_in, fd_out), stage)
    except _Exit as e:
        print(f"cwm-runner/1 exit {e.code}: {e}", file=sys.stderr, flush=True)
        return e.code
    except BrokenPipeError:
        return EXIT_LAUNCH if stage["at"] == "launch" else EXIT_FAULT
    except BaseException as e:                         # noqa: BLE001 - every other end is reported by its exit code
        print(f"cwm-runner/1 exit: {type(e).__name__}", file=sys.stderr, flush=True)
        return EXIT_LAUNCH if stage["at"] == "launch" else EXIT_FAULT


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
