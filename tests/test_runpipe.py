"""The pipe to a runner (invoera.runpipe): frames, attribution, time, and the runner's stderr."""
from __future__ import annotations

import json
import logging
import os
import sys
import textwrap
import threading
import time

import pytest

from invoera.runpipe import (BOOT, GO, STDERR_KEEP, ChannelRunner, LaunchFault, RunnerChannel, RunnerGone, frame,
                             ready_payload)

PRELUDE = textwrap.dedent("""
    import os, struct, sys, time
    def read_frame():
        head = sys.stdin.buffer.read(4)
        if len(head) < 4:
            sys.exit(0)
        (n,) = struct.unpack(">I", head)
        return sys.stdin.buffer.read(n)
    def write(data):
        sys.stdout.buffer.write(data); sys.stdout.buffer.flush()
    def reply(data):
        write(struct.pack(">I", len(data)) + data)
""")
DIGEST, ARCH = "ab" * 32, "toy/1"
HANDSHAKE = textwrap.dedent(f"""
    reply(b"cwmboot1")
    assert read_frame() == b"cwmgo001"
    reply(b"cwmredy1" + b"{DIGEST}" + b"{ARCH}")
""")


def raw(tmp_path, body: str, reply_seconds: float = 5, pack_seconds: float = 30) -> RunnerChannel:
    """A runner running body, before its boot."""
    script = tmp_path / "runner.py"
    script.write_text(PRELUDE + textwrap.dedent(body))
    work = tmp_path / "pack"
    work.mkdir(exist_ok=True)
    return RunnerChannel([sys.executable, "-I", str(script)], reply_seconds, pack_seconds,
                         env={"PATH": "/usr/bin:/bin"}, cwd=str(work))


def runner(tmp_path, body: str, reply_seconds: float = 5, pack_seconds: float = 30) -> RunnerChannel:
    """A runner past boot, go and ready, then running body."""
    ch = raw(tmp_path, HANDSHAKE + textwrap.dedent(body), reply_seconds, pack_seconds)
    ch.boot(5)
    ch.go(5, digest=DIGEST, arch=ARCH)
    return ch


def printable(text: str) -> bool:
    return all(" " <= c <= "~" for c in text)


def test_one_reply_per_case_filed_under_the_case_asked(tmp_path):
    with runner(tmp_path, """
        while True:
            case = read_frame()
            reply(b"answer to " + case)
    """) as ch:
        assert ch.ask(b"case-1", 100) == b"answer to case-1"
        assert ch.ask(b"case-2", 100) == b"answer to case-2"
        assert ch.ask(b"x" * 300_000, 400_000) == b"answer to " + b"x" * 300_000
        assert ch.gone is None


def test_a_reply_over_the_limit_is_refused_from_its_length_unread(tmp_path):
    with runner(tmp_path, """
        read_frame()
        write(struct.pack(">I", 2 ** 31))
        time.sleep(30)
    """) as ch:
        t0 = time.monotonic()
        with pytest.raises(RunnerGone, match="over the case's limit"):
            ch.ask(b"case", 1000)
        assert time.monotonic() - t0 < 5
        assert ch.proc.poll() is not None                     # killed
        with pytest.raises(RunnerGone, match="already ended"):
            ch.ask(b"next", 1000)


def test_a_reply_at_the_limit_is_read(tmp_path):
    with runner(tmp_path, """
        read_frame()
        reply(b"a" * 1000)
        time.sleep(30)
    """) as ch:
        assert ch.ask(b"case", 1000) == b"a" * 1000


@pytest.mark.parametrize("body, why", [
    ("read_frame()\nwrite(struct.pack('>I', 10) + b'abc')\nsys.exit(0)", "closed its output"),
    ("read_frame()\nwrite(b'\\x00\\x00')\nsys.exit(0)", "closed its output"),
    ("read_frame()\ntime.sleep(30)", "no reply in time"),
    ("read_frame()\nwrite(struct.pack('>I', 10) + b'abc')\ntime.sleep(30)", "no reply in time"),
    ("time.sleep(30)", "no reply in time"),                     # never reads the case: the write times out
    ("sys.exit(0)", "closed"),
])
def test_a_broken_reply_ends_the_runner(tmp_path, body, why):
    with runner(tmp_path, body, reply_seconds=1) as ch:
        with pytest.raises(RunnerGone, match=why):
            ch.ask(b"c" * 200_000, 1000)
        assert ch.proc.poll() is not None


def test_bytes_written_before_a_request_end_the_runner(tmp_path):
    """Two replies to one case: the second is never filed under the next case."""
    with runner(tmp_path, """
        while True:
            case = read_frame()
            reply(b"first for " + case)
            reply(b"smuggled")
    """) as ch:
        assert ch.ask(b"case-1", 100) == b"first for case-1"
        time.sleep(0.5)
        with pytest.raises(RunnerGone, match="wrote before it was asked"):
            ch.ask(b"case-2", 100)


def test_the_pack_has_one_deadline(tmp_path):
    with runner(tmp_path, """
        while True:
            read_frame()
            time.sleep(0.4)
            reply(b"ok")
    """, reply_seconds=5, pack_seconds=1) as ch:
        with pytest.raises(RunnerGone, match="no reply in time"):
            for i in range(10):
                ch.ask(b"c", 10)
        assert i >= 1


def test_stream_runner_stderr_is_capped_escaped_and_never_blocks_the_runner(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    with runner(tmp_path, """
        sys.stderr.buffer.write(b"\\x1b[2J\\x1b[31mINJECT\\n2026-01-01 INFO forged\\r\\x00\\xe2\\x80\\xae" * 10)
        sys.stderr.buffer.write(b"\\x1b" * (10 * 1024 * 1024)); sys.stderr.buffer.flush()
        case = read_frame()
        reply(b"done")
        time.sleep(30)
    """, reply_seconds=20) as ch:
        assert ch.ask(b"case", 10) == b"done"
    text = ch.stderr_text()
    assert printable(text) and len(text) < 4100
    assert "\\x1b" in text and "INJECT" in text and "more bytes dropped" in text
    assert len(ch._err) == STDERR_KEEP
    assert all(printable(r.getMessage()) for r in caplog.records)


def test_stream_log_lines_of_the_pipe_are_printable(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    with runner(tmp_path, "read_frame()\nwrite(struct.pack('>I', 2 ** 31))\ntime.sleep(30)") as ch:
        with pytest.raises(RunnerGone) as e:
            ch.ask(b"case", 10)
    assert printable(str(e.value))
    assert caplog.records and all(printable(r.getMessage()) for r in caplog.records)


def test_the_runner_gets_a_session_of_its_own_and_is_killed_with_its_children(tmp_path):
    with runner(tmp_path, """
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        read_frame()
        reply(str(child.pid).encode())
        time.sleep(60)
    """) as ch:
        child = int(ch.ask(b"case", 20))
        assert os.getsid(ch.proc.pid) == ch.proc.pid
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the runner's child outlived the pack")


def test_the_runner_is_killed_even_when_its_group_cannot_be(tmp_path, monkeypatch):
    # killpg failing (a group already gone, or refused) must not leave the validator waiting on a live runner
    import invoera.runpipe as rp

    def refuse(pgid, sig):
        raise PermissionError
    monkeypatch.setattr(rp.os, "killpg", refuse)
    ch = runner(tmp_path, "read_frame()\ntime.sleep(60)\n", reply_seconds=0.5)
    start = time.monotonic()
    with pytest.raises(RunnerGone, match="no reply in time"):
        ch.ask(b"case", 20)
    assert ch.proc.returncode is not None and time.monotonic() - start < 10
    ch.close()


def test_the_runner_inherits_neither_environment_nor_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("INVOERA_TEST_SECRET", "do-not-pass")
    with runner(tmp_path, """
        import json
        read_frame()
        reply(json.dumps([sorted(os.environ), os.getcwd()]).encode())
        time.sleep(30)
    """) as ch:
        names, cwd = json.loads(ch.ask(b"case", 10_000))
    assert "INVOERA_TEST_SECRET" not in names and set(names) <= {"PATH", "LC_CTYPE"}
    assert cwd == str(tmp_path / "pack")


@pytest.mark.parametrize("env, cwd", [(None, "/"), ({}, None), ({"A": 1}, "/"), ({}, "/nonexistent-folder"),
                                      ({}, "."), ({}, "tests"), ({}, ""), ({}, b"/")])
def test_the_caller_must_give_the_environment_and_the_folder(env, cwd):
    with pytest.raises(ValueError):
        RunnerChannel([sys.executable, "-c", "pass"], 1, 1, env=env, cwd=cwd)
    with pytest.raises(TypeError):
        RunnerChannel([sys.executable, "-c", "pass"], 1, 1)


def test_a_reply_one_byte_over_the_limit_is_refused_and_one_at_it_is_read(tmp_path):
    for size, read in ((101, False), (100, True)):
        with runner(tmp_path, f"""
            read_frame()
            reply(b"x" * {size})
            time.sleep(30)
        """) as ch:
            if read:
                assert ch.ask(b"case", 100) == b"x" * 100
            else:
                with pytest.raises(RunnerGone, match="101 bytes, over the case's limit of 100"):
                    ch.ask(b"case", 100)


def test_close_is_quick_and_quiet_when_a_survivor_holds_stderr(tmp_path):
    """A grandchild that left the runner's group keeps stderr open and writes after close(): close() does not wait
    for it, and nothing is printed or raised in the validator."""
    errors = []
    old_hook = threading.excepthook
    threading.excepthook = lambda args: errors.append(args)
    try:
        ch = runner(tmp_path, """
            import subprocess
            survivor = subprocess.Popen([sys.executable, "-c",
                "import os, sys, time; time.sleep(1.5); "
                "[(os.write(2, b'late '), time.sleep(0.1)) for _ in range(10)]"], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, start_new_session=True)       # out of the runner's group from its start
            read_frame()
            reply(str(survivor.pid).encode())
            time.sleep(30)
        """)
        survivor = int(ch.ask(b"case", 20))
        assert os.getsid(survivor) == survivor != os.getsid(ch.proc.pid)
        start = time.monotonic()
        ch.close()
        ch.close()                                       # a second close does nothing
        assert time.monotonic() - start < 1.0
        with open(f"/proc/{survivor}/stat") as f:        # the survivor outlived the runner (alive, not a zombie)
            assert f.read().rsplit(")", 1)[1].split()[0] in "RS"
        time.sleep(3)
    finally:
        threading.excepthook = old_hook
        try:
            os.kill(survivor, 9)
        except (ProcessLookupError, NameError):
            pass
    assert errors == [] and not ch._drain.is_alive()


# -- the control frames ---------------------------------------------------------------------------------------------
def test_boot_go_and_ready_are_the_fixed_frames_and_the_runner_reads_go_only_after_boot(tmp_path):
    with raw(tmp_path, """
        import select
        early = select.select([sys.stdin], [], [], 0.3)[0]          # nothing comes before boot
        reply(b"cwmboot1")
        go = read_frame()
        reply(b"cwmredy1" + b"%s" + b"%s")
        case = read_frame()
        reply(repr([bool(early), go, case]).encode())
        time.sleep(30)
    """ % (DIGEST, ARCH)) as ch:
        ch.boot(5)
        assert ch.stage == "booted"
        ch.go(5, digest=DIGEST, arch=ARCH)
        assert ch.stage == "ready"
        assert ch.ask(b"case", 100) == repr([False, GO, b"case"]).encode()
    assert frame(BOOT) == b"\0\0\0\x08cwmboot1" and frame(GO) == b"\0\0\0\x08cwmgo001"


@pytest.mark.parametrize("body, why", [
    ("sys.exit(3)", "closed its output"),
    ("time.sleep(30)", "no reply in time"),
    ("reply(b'cwmboot2')\ntime.sleep(30)", "not boot"),
    ("reply(b'cwmboot1x')\ntime.sleep(30)", "a first frame of 9 bytes"),
    ("write(struct.pack('>I', 2 ** 31))\ntime.sleep(30)", "a first frame of 2147483648 bytes"),
    ("reply(b'')\ntime.sleep(30)", "not boot"),
])
def test_a_runner_that_does_not_boot_is_a_launch_fault(tmp_path, body, why):
    with raw(tmp_path, body, reply_seconds=1) as ch:
        t0 = time.monotonic()
        with pytest.raises(LaunchFault, match=why):
            ch.boot(1)
        assert time.monotonic() - t0 < 5 and ch.proc.poll() is not None
        with pytest.raises(RunnerGone, match="already ended"):
            ch.ask(b"x", 1)


def test_bytes_after_boot_before_go_are_a_launch_fault(tmp_path):
    with raw(tmp_path, "reply(b'cwmboot1')\nreply(b'cwmredy1')\ntime.sleep(30)") as ch:
        ch.boot(5)
        time.sleep(0.3)
        with pytest.raises(LaunchFault, match="wrote after boot, before go"):
            ch.go(5, digest=DIGEST, arch=ARCH)


@pytest.mark.parametrize("ready, why", [
    (b"cwmredy1" + b"cd" * 32 + b"toy/1", "does not name"),
    (b"cwmredy1" + b"ab" * 32 + b"toy/2", "does not name"),
    (b"cwmredy2" + b"ab" * 32 + b"toy/1", "does not name"),
    (b"cwmredy1" + b"ab" * 32 + b"toy/", "does not name"),
    (b"cwmredy1" + b"ab" * 32 + b"toy/1x", "a ready frame of 78 bytes, over the expected length of 77"),
    (None, "no reply in time"),
])
def test_a_wrong_or_missing_ready_is_the_packs(tmp_path, ready, why):
    body = "reply(b'cwmboot1')\nread_frame()\n" + ("" if ready is None else f"reply({ready!r})\n") + \
        "time.sleep(30)"
    with raw(tmp_path, body, reply_seconds=1) as ch:
        ch.boot(5)
        t0 = time.monotonic()
        with pytest.raises(RunnerGone, match=why):
            ch.go(1, digest=DIGEST, arch=ARCH)
        assert ch.proc.poll() is not None and time.monotonic() - t0 < 5          # go's own deadline, not the pack's


def test_a_runner_that_exits_after_go_is_the_packs(tmp_path):
    with raw(tmp_path, "reply(b'cwmboot1')\nread_frame()\nsys.exit(10)") as ch:
        ch.boot(5)
        with pytest.raises(RunnerGone, match="closed its output"):
            ch.go(5, digest=DIGEST, arch=ARCH)


def test_the_frames_come_in_their_order(tmp_path):
    with raw(tmp_path, HANDSHAKE + "time.sleep(30)") as ch:
        with pytest.raises(RuntimeError, match="after go"):
            ch.ask(b"x", 1)
        with pytest.raises(RuntimeError, match="after boot"):
            ch.go(5, digest=DIGEST, arch=ARCH)
        ch.boot(5)
        with pytest.raises(RuntimeError, match="first call"):
            ch.boot(5)
        with pytest.raises(ValueError, match="64 lower-case hex"):
            ch.go(5, digest="AB" * 32, arch=ARCH)
        ch.go(5, digest=DIGEST, arch=ARCH)
        with pytest.raises(RuntimeError, match="once"):
            ch.go(5, digest=DIGEST, arch=ARCH)
        assert ch.gone is None


@pytest.mark.parametrize("body, code", [
    ("read_frame()\ntime.sleep(30)", "deadline"),
    ("time.sleep(30)", "deadline"),                                      # never reads the case
    ("read_frame()\nwrite(struct.pack('>I', 11))\ntime.sleep(30)", "oversize"),
    ("read_frame()\nsys.exit(3)", "exit"),
    ("read_frame()\nsys.exit(0)", "exit"),
    ("read_frame()\nos.kill(os.getpid(), 9)", "signal"),
    ("read_frame()\nsys.exit(137)", "signal"),                           # 128 + 9, as a shell reports it
    ("read_frame()\nos.close(1)\ntime.sleep(30)", "framing"),            # closed its output and went on
    ("read_frame()\nos.close(1)\ntime.sleep(0.5)\nsys.exit(3)", "exit"),  # closed its output, then ended: waited for
    ("reply(b'early')\nread_frame()\ntime.sleep(30)", "framing"),        # wrote before it was asked
])
def test_a_runner_gone_after_go_names_the_packs_fault(tmp_path, body, code):
    with runner(tmp_path, body, reply_seconds=1) as ch:
        assert ch.fault is None
        time.sleep(0.3)
        with pytest.raises(RunnerGone):
            ch.ask(b"c" * 200_000 if code == "deadline" and "read_frame" not in body else b"c", 10)
        assert ch.fault == code
        with pytest.raises(RunnerGone):
            ch.ask(b"c", 10)
        assert ch.fault == code


@pytest.mark.parametrize("ready, code", [
    (b"cwmredy1" + b"cd" * 32 + b"toy/1", "framing"),
    (b"cwmredy1" + b"ab" * 32 + b"toy/1x", "framing"),                   # over its length: a wrong frame, not oversize
    (None, "deadline"),
])
def test_a_wrong_or_missing_ready_names_the_packs_fault(tmp_path, ready, code):
    body = "reply(b'cwmboot1')\nread_frame()\n" + ("" if ready is None else f"reply({ready!r})\n") + "time.sleep(30)"
    with raw(tmp_path, body) as ch:
        ch.boot(5)
        with pytest.raises(RunnerGone):
            ch.go(1, digest=DIGEST, arch=ARCH)
        assert ch.fault == code


def test_a_launch_fault_names_no_packs_fault_and_is_the_one_class(tmp_path):
    from invoera import champions
    assert champions.LaunchFault is LaunchFault
    with raw(tmp_path, "sys.exit(0)") as ch:
        with pytest.raises(LaunchFault):
            ch.boot(5)
        assert ch.fault is None


def test_the_channel_runner_is_a_champions_runner(tmp_path):
    """The adapter hands the receipt's digest and architecture to go, and reads "memory" only from the launcher."""
    memory = {"oom": False}
    ch = raw(tmp_path, HANDSHAKE + "read_frame()\nreply(b'ok')\nread_frame()\nos.kill(os.getpid(), 9)")
    r = ChannelRunner(ch, digest=DIGEST, arch=ARCH, boot_seconds=5, ready_seconds=5, memory=lambda: memory["oom"])
    try:
        r.boot()
        r.go()
        assert ch.stage == "ready" and r.fault is None
        assert r.ask(b"x", 10) == b"ok"
        with pytest.raises(RunnerGone):
            r.ask(b"y", 10)
        assert r.fault == "signal"
        memory["oom"] = True
        assert r.fault == "memory"
    finally:
        r.close()
    wrong = ChannelRunner(raw(tmp_path, HANDSHAKE + "time.sleep(30)"), digest="cd" * 32, arch=ARCH, boot_seconds=5,
                          ready_seconds=5, memory=lambda: True)
    try:
        wrong.boot()
        with pytest.raises(RunnerGone, match="does not name"):
            wrong.go()
        assert wrong.fault == "framing"                                  # memory() only reads an ended runner
    finally:
        wrong.close()
