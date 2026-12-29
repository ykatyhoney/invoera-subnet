"""The pipe between the validator and a runner: the process that loads one miner's model and answers cases.

The runner is treated as the miner's: whatever it writes, at whatever pace, is untrusted. So:
- One runner per pack. The validator starts it, sends it one case at a time and reads one answer per case.
- Frames. Each message is a 4-byte big-endian length, then that many bytes. A request carries a case's bytes; a
  reply carries the answer file's bytes. A reply longer than the case's limit is refused from its length alone: its
  bytes are never read, the runner is killed, and the pack's remaining cases get no answer.
- Attribution. The validator files a reply under the case it asked about, because it asked; nothing in the reply
  routes it. Bytes waiting on the pipe before a request is sent, a reply cut short, a late reply or a broken pipe
  end the runner the same way. (The answer's own "case" field must still name the case: parse_answer_file checks it.)
  This keeps one runner's bytes out of another case only if nothing but that runner can write to its pipe: a
  process a runner started may leave its process group and outlive it, and one that runs under the same user as a
  later runner can write into that runner's pipe. So each pack's runner must run in its own cgroup, killed whole and
  found empty before the next pack starts, under a user that nothing outliving the pack shares. Starting runners
  that way is the launcher's job, not this module's.
- The three control frames (cwm-runner/1). They are ordinary frames (the 4-byte length, then the payload) with
  fixed payloads, and they mark the hand-over from our code to the pack:
    boot   runner -> validator   b"cwmboot1"                                  00 00 00 08 63 77 6d 62 6f 6f 74 31
    go     validator -> runner   b"cwmgo001"                                  00 00 00 08 63 77 6d 67 6f 30 30 31
    ready  runner -> validator   b"cwmredy1" + the pack digest (64 lower-case hex digits) + the architecture id
                                 (1 to 128 ASCII characters), in that order with nothing between them
  The runner writes boot after its machine checks, having opened no file of the pack; the validator sends go only
  after it has synced the run's start line in its journal; on go the runner opens the pack (that open is the
  hand-over), loads and checks it, and writes ready with the digest it computed and the pack's architecture.
  boot(seconds) reads boot; go(seconds, digest=, arch=) sends go and reads ready; ask() serves cases only after a
  ready that names exactly the receipt's digest and the expected architecture.
  A fault before go (no boot in time, another frame, bytes after boot, an exit) is a LaunchFault: ours, no byte of
  the pack had been read, so the launch is retried and no pack is charged. From go on everything is the pack's
  (RunnerGone): no ready in time, an exit, a ready longer than the expected one (refused from its length alone) or
  one with any other byte, a wrong digest or architecture included.
- The pack's fault code. After a RunnerGone, fault holds one of the journal's codes (weekrecord.OUTCOMES):
  "deadline" (no reply, ready or read of a request in time, or past the pack's deadline), "oversize" (a reply over
  its case's limit), "exit" or "signal" (the runner ended: its return code, read before anything is killed; a
  negative one or 128 + a signal's number is "signal"), and "framing" (any other frame, bytes written before a
  request, a ready over its length, or pipes closed by a runner that goes on). "memory" is the launcher's to say
  (its cgroup counted an out-of-memory kill): ChannelRunner, the adapter to invoera.champions' Runner, takes that
  from the launcher.
- Time. Each reply has a deadline, and the pack as a whole has one; a request that the runner does not read in
  time counts against them too.
- Its stderr is read by a thread into a capped buffer (the rest is counted and dropped, so the runner never blocks
  on it) and leaves only through safe_text. Its stdout carries frames only. Neither is ever a terminal.
- The caller gives the runner's whole environment and its working folder, an absolute path; neither is inherited.
  It should give a minimal environment (PATH and what the runner needs to load the model, never a token, a key or a
  path of the validator's) and a folder of the pack's own, never the validator's state folder. The umask, the
  resource limits, the user and groups and the cgroup are inherited as by any child process: the launcher sets them.
The runner is given no path of the store, the index, the state or the truths; which user it runs as, and what it can
read, is the launcher's set-up.
"""
from __future__ import annotations

import logging
import os
import selectors
import signal
import struct
import subprocess
import threading
import time

from invoera.safetext import safe_text

HEADER = struct.Struct(">I")
BOOT = b"cwmboot1"
GO = b"cwmgo001"
READY = b"cwmredy1"
STDERR_KEEP = 64 * 1024          # bytes of a runner's stderr kept for the log; the rest is counted and dropped
log = logging.getLogger("invoera.runpipe")

ENDED_SECONDS = 2.0       # how long a runner that closed its pipes is given to end, so its return code is its own
SIGNAL_EXITS = (129, 192)  # 128 + a signal's number, as a shell reports a child the signal killed (as weekscore)

__all__ = ["BOOT", "GO", "HEADER", "READY", "ChannelRunner", "LaunchFault", "RunnerChannel", "RunnerGone", "frame",
           "ready_payload"]


class RunnerGone(RuntimeError):
    """The runner broke the protocol or its time and was killed: this case and the pack's remaining ones have no
    answer. From go on, the pack's fault."""


class LaunchFault(RuntimeError):
    """The runner failed before go (boot not seen, another frame, an exit): ours, no byte of the pack had been read.
    The runner was killed; the launch is retried and no pack is charged. The one class: invoera.champions raises and
    catches this one."""


class _Oversize(ValueError):
    """A frame longer than its limit, refused from its length alone."""


def ready_payload(digest: str, arch: str) -> bytes:
    """The ready frame's payload for this pack digest and architecture id."""
    if type(digest) is not str or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("a pack digest is 64 lower-case hex digits")
    if type(arch) is not str or not 1 <= len(arch) <= 128 or not all(" " < c <= "~" for c in arch):
        raise ValueError("an architecture id is 1 to 128 printable ASCII characters")
    return READY + digest.encode() + arch.encode()


def frame(payload: bytes) -> bytes:
    """payload with its length in front."""
    return HEADER.pack(len(payload)) + payload


class RunnerChannel:
    """One runner process for one pack.

    boot(seconds), then go(seconds, digest=, arch=), then ask(case_bytes, limit) per case: ask returns the reply's
    bytes (at most limit) or raises RunnerGone; after RunnerGone every ask raises it at once. Calling them out of
    order is a RuntimeError (the caller's bug). close() ends the runner. stderr_text() is what it wrote to stderr,
    escaped and capped.
    """

    def __init__(self, argv: list[str], reply_seconds: float, pack_seconds: float, *, env: dict, cwd):
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise ValueError("env must be the runner's whole environment, a dict of str (it is not inherited)")
        if not isinstance(cwd, (str, os.PathLike)) or not os.path.isabs(cwd) or not os.path.isdir(cwd):
            raise ValueError("cwd must be the absolute path of a folder of the pack's own (it is not inherited)")
        self.reply_seconds = reply_seconds
        self.pack_deadline = time.monotonic() + pack_seconds
        self.gone: str | None = None
        self.fault: str | None = None                      # the pack's fault code, after a RunnerGone
        self.stage = "started"                             # then "booted", then "ready"
        self._err = bytearray()
        self._err_dropped = 0
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     close_fds=True, start_new_session=True, env=env, cwd=cwd, bufsize=0)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            os.set_blocking(stream.fileno(), False)
        self._stop_r, self._stop_w = os.pipe()
        self._drain = threading.Thread(target=self._read_stderr, daemon=True)
        self._drain.start()

    def _read_stderr(self) -> None:
        """Until stderr ends or close() signals the stop pipe. The descriptor is closed only after this returns, so it
        never reads a descriptor that was closed and reused, and a write by a survivor of the runner after close()
        reaches no one."""
        fd = self.proc.stderr.fileno()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            sel.register(self._stop_r, selectors.EVENT_READ)
            while True:
                ready = {key.fd for key, _ in sel.select()}
                if self._stop_r in ready:
                    return
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                room = max(0, STDERR_KEEP - len(self._err))
                self._err += chunk[:room]
                self._err_dropped += len(chunk) - min(room, len(chunk))

    def stderr_text(self, limit: int = 4000) -> str:
        """The runner's stderr as printable ASCII (safe_text), at most limit characters, and how much was dropped."""
        text = safe_text(bytes(self._err), limit)
        return text + (f" [{self._err_dropped} more bytes dropped]" if self._err_dropped else "")

    def _kill(self, why: str) -> None:
        self.gone = why
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)       # the runner and every child left in its group
        except (ProcessLookupError, PermissionError):
            pass
        self.proc.kill()                                   # the runner itself, whatever became of its group
        self.proc.wait()
        log.warning("runner %d ended: %s", self.proc.pid, why)

    def _deadline(self) -> float:
        return min(time.monotonic() + self.reply_seconds, self.pack_deadline)

    def _wait(self, fd: int, event: int, deadline: float) -> None:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        with selectors.DefaultSelector() as sel:
            sel.register(fd, event)
            if not sel.select(left):
                raise TimeoutError

    def _write(self, data: bytes, deadline: float) -> None:
        fd, view = self.proc.stdin.fileno(), memoryview(data)
        while view:
            self._wait(fd, selectors.EVENT_WRITE, deadline)
            try:
                view = view[os.write(fd, view):]
            except BlockingIOError:
                continue

    def _read(self, size: int, deadline: float) -> bytes:
        fd, out = self.proc.stdout.fileno(), bytearray()
        while len(out) < size:
            self._wait(fd, selectors.EVENT_READ, deadline)
            try:
                chunk = os.read(fd, min(size - len(out), 1 << 20))
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError
            out += chunk
        return bytes(out)

    def _pending(self) -> bool:
        with selectors.DefaultSelector() as sel:
            sel.register(self.proc.stdout.fileno(), selectors.EVENT_READ)
            return bool(sel.select(0))

    def _frame(self, limit: int, deadline: float) -> bytes:
        (size,) = HEADER.unpack(self._read(HEADER.size, deadline))
        if size > limit:
            raise _Oversize(f"a reply of {size} bytes, over the case's limit of {limit}")
        return self._read(size, deadline)

    def _fail(self, e: BaseException) -> str:
        if isinstance(e, TimeoutError):
            return "no reply in time"
        if isinstance(e, EOFError):
            return "the runner closed its output"
        if isinstance(e, (BrokenPipeError, ConnectionResetError)):
            return "the runner closed its input"
        return str(e)

    _FAULTS = (TimeoutError, EOFError, BrokenPipeError, ConnectionResetError, ValueError)

    def _code(self, e: BaseException, oversize: str) -> str:
        """The pack's fault code for a fault from go on, read before the runner is killed."""
        if isinstance(e, TimeoutError):
            return "deadline"
        if isinstance(e, _Oversize):
            return oversize
        if isinstance(e, (EOFError, BrokenPipeError, ConnectionResetError)):
            try:
                code = self.proc.wait(timeout=ENDED_SECONDS)
            except subprocess.TimeoutExpired:
                return "framing"                           # it closed its pipes and went on: not the protocol
            return "signal" if code < 0 or SIGNAL_EXITS[0] <= code <= SIGNAL_EXITS[1] else "exit"
        return "framing"

    def boot(self, seconds: float) -> None:
        """Wait for the boot frame; LaunchFault (ours) on anything else."""
        if self.stage != "started" or self.gone is not None:
            raise RuntimeError("boot() is the first call on a runner")
        deadline = min(time.monotonic() + seconds, self.pack_deadline)
        try:
            payload = self._frame(len(BOOT), deadline)
            if payload != BOOT:
                raise ValueError("the runner's first frame is not boot")
        except self._FAULTS as e:
            why = "before go: " + self._fail(e).replace("a reply of", "a first frame of")
            self._kill(why)
            raise LaunchFault(why) from None
        self.stage = "booted"

    def go(self, seconds: float, *, digest: str, arch: str) -> None:
        """Send go and read ready, which must be exactly ready_payload(digest, arch). Bytes waiting before go are a
        LaunchFault (ours); from go on any fault is the pack's (RunnerGone)."""
        if self.stage != "booted" or self.gone is not None:
            raise RuntimeError("go() comes once, after boot()")
        want = ready_payload(digest, arch)
        deadline = min(time.monotonic() + seconds, self.pack_deadline)
        try:
            if self._pending():
                raise ValueError("the runner wrote after boot, before go")
        except ValueError as e:
            self._kill("before go: " + str(e))
            raise LaunchFault("before go: " + str(e)) from None
        try:
            self._write(frame(GO), deadline)
            payload = self._frame(len(want), deadline)
            if payload != want:
                raise ValueError("the ready frame does not name the receipt's pack and architecture")
        except self._FAULTS as e:
            why = self._fail(e).replace("a reply of", "a ready frame of").replace("case's limit", "expected length")
            self.fault = self._code(e, "framing")          # a ready over its length is a wrong frame
            self._kill(why)
            raise RunnerGone(why) from None
        self.stage = "ready"

    def ask(self, case_bytes: bytes, limit: int) -> bytes:
        if self.gone is not None:
            raise RunnerGone(f"the runner had already ended: {self.gone}")
        if self.stage != "ready":
            raise RuntimeError("ask() comes after go() has read ready")
        deadline = self._deadline()
        try:
            if self._pending():
                raise ValueError("the runner wrote before it was asked")
            self._write(frame(case_bytes), deadline)
            return self._frame(limit, deadline)
        except self._FAULTS as e:
            why = self._fail(e)
            self.fault = self._code(e, "oversize")
        self._kill(why)
        raise RunnerGone(why)

    def close(self) -> None:
        if self._stop_w is None:
            return
        if self.gone is None:
            self._kill("the pack is done")
        os.write(self._stop_w, b"x")
        self._drain.join()                                 # returns at once: the stop pipe is readable
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (self._stop_r, self._stop_w):
            os.close(fd)
        self._stop_r = self._stop_w = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ChannelRunner:
    """invoera.champions' Runner over a RunnerChannel: the launcher's adapter. boot() and go() take the channel's
    times and the receipt's digest and architecture from here; ask() and close() are the channel's. fault is the
    channel's code, or "memory" when the launcher's memory() says its cgroup killed the runner for memory (a runner
    that ended by itself or by a signal is then read as that)."""

    def __init__(self, channel: RunnerChannel, *, digest: str, arch: str, boot_seconds: float, ready_seconds: float,
                 memory=None):
        self.channel, self.digest, self.arch = channel, digest, arch
        self.boot_seconds, self.ready_seconds, self._memory = boot_seconds, ready_seconds, memory

    @property
    def fault(self) -> str | None:
        code = self.channel.fault
        if code in ("exit", "signal") and self._memory is not None and self._memory():
            return "memory"
        return code

    def boot(self) -> None:
        self.channel.boot(self.boot_seconds)

    def go(self) -> None:
        self.channel.go(self.ready_seconds, digest=self.digest, arch=self.arch)

    def ask(self, case_bytes: bytes, limit: int) -> bytes:
        return self.channel.ask(case_bytes, limit)

    def close(self) -> None:
        self.channel.close()
