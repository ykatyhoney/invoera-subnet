"""What a validator keeps of a week: the store of answer files, the answer index, the scores file and week-W.json.

Who writes what
- The runner (the miner's model) writes nothing here: its replies reach the validator through invoera.runpipe, and
  the validator writes the bytes it read.
- The validator writes, in its state folder (0o700): answers/<sha256>.json (each answer file, named by the sha-256
  of its bytes), answers-W.jsonl (the week's journal: each run's start line at the hand-over and each attempt once its outcome is final, appended and synced; see AnswerStore),
  answers-W.json (the sorted index of the attempts each pack's roles keep, with their attempt numbers, and the
  network and netuid it was run on, written once), scores-W.json (private, 0o600: per hotkey, per set, per track,
  skills in millionths; written once) and week-W.json (the record, written once and published after the settle). The scores file holds each part's
  two losses as float.hex, never as JSON float text, so a port in another language hashes the same bytes.
- No miner string is a path or a record field: paths are built from hashes, rows hold only checked shapes (an SS58
  hotkey, 64-hex hashes, a set label, a case id).

Written once, crash-safe (write_once): a temporary file in the same folder, synced, then os.link to the final name,
which fails if the name exists, then the folder synced and the temporary file removed (also when the write fails). A
crash at any step leaves no final file or a whole one; a rerun that finds the final file with the same bytes carries on, and one that finds
other bytes stops (RecordConflict): a record is never rewritten.

week-W.json (format invoera-week-record/1, canonical JSON: sorted keys, no spaces, ASCII, one newline):
  week, settled (true), contract_version, subnet_tree (the 40-hex git tree the validator ran), validator_image (a
  string the operator sets), platform (invoera.detscore.platform_record(): Python, libmpdec, decimal
  implementation, machine, bits, float repr style), closing_block {number, hash}
  (closing_block(): read only from blocks two nodes hold final), metagraph_block (the block whose metagraph mapped
  hotkeys to uids), sets [{label, manifest_sha256, panel_answers_sha256}] (both the expected hashes the caller was
  given from the pool's record of the set, never ones read back from it: the set's manifest, and the file of the
  baseline panel's answers to it, stored with the set and scored like a miner's, so a re-score finds the same bar),
  answers_sha256 (of answers-W.json) and scores_sha256 (of scores-W.json). The closing block is the submission cutoff: commitments at or below it count. A later format
  version adds fields (the providers' business-weeks among them); this one refuses any other key.

Read back only through read_record, read_index and read_scores (read_week reads all three for settle and an audit):
each parses strictly, rebuilds the bytes with the writer, requires the bytes read, and refuses a file of another
week (the record also of another contract version or subnet tree).

One validator process (WeekLock) holds the state folder, and the week's disk need, bytes and inodes, is checked
before it starts (require_week_room).
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import weakref
from dataclasses import dataclass
from pathlib import Path

from invoera.answers import LIMITS, answer_cap
from invoera.safetext import safe_text
from invoera.network import NETWORK_RULE, is_network

RECORD_FORMAT = "invoera-week-record/1"
INDEX_FORMAT = "invoera-answer-index/3"
SCORES_FORMAT = "invoera-week-scores/1"
FILE_MODE = 0o640
MIN_FREE_BYTES = 2 * 1024 ** 3       # left free after the week's answers, as the validator's other downloads do
MIN_FREE_INODES = 10_000             # left free after one file per answer
STATE_BLOCKS = 256                   # blocks behind finality a pruned node still holds state for

# How a run of a pack ended, on its attempt's end line: "done", or the runner's pack-fault code. The one closed list:
# the week files that carry an outcome import it from here.
OUTCOMES = frozenset({"done", "exit", "signal", "memory", "deadline", "framing", "oversize"})
CRASH_CAP = 2            # starts with no end line (validator crashes) before a run is closed as validator-crash
ATTEMPT_CAP = {False: 1, True: 2}    # complete attempts: a tested pack's role, a champion's (its retry alone)
MAX_STARTS = CRASH_CAP + ATTEMPT_CAP[True]   # the bound a start line's number is read under (n <= 4)
# The first-attempt outcomes after which a tested pack is run once more, alone, before the fault is charged to it: a
# deadline or memory fault can come from a busy machine. The retry's attempt is then the one the tested role keeps.
TESTED_RETRY_OUTCOMES: frozenset = frozenset({"deadline", "memory"})
VERDICTS = ("run", "solo", "done", "incomplete", "validator-crash")
ROLES = {False: "tested", True: "champion"}   # the role a start line names: the caps it was started under

_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_BLOCK_HASH = re.compile(r"0x[0-9a-f]{64}")
_SS58 = re.compile(r"[1-9A-HJ-NP-Za-km-z]{46,48}")
_LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_CASE = re.compile(r"c_[0-9a-f]{16}")
_KEY = re.compile(r"[A-Za-z0-9_-]{1,32}")
_VERSION = re.compile(r"[0-9]{1,6}(\.[0-9]{1,6}){0,3}")
_IMAGE = re.compile(r"[A-Za-z0-9._:/@+-]{1,200}")
_PY_VERSION = re.compile(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}[a-z0-9]{0,8}")

__all__ = ["write_once", "canonical", "AnswerStore", "WeekLock", "require_week_room", "record_bytes",
           "index_bytes", "scores_bytes", "write_record", "write_scores", "read_record", "read_index", "read_scores",
           "read_week", "closing_block", "require_state_at", "RecordConflict", "RecordError", "NotFinal", "StoreError",
           "AlreadyRunning", "NoRoom", "PackComplete", "RunClosed", "RunState", "OUTCOMES", "CRASH_CAP", "ATTEMPT_CAP",
           "MAX_STARTS", "TESTED_RETRY_OUTCOMES", "VERDICTS", "ROLES"]


class RecordError(ValueError):
    """A field of a record, an index or a scores file has the wrong shape."""


class RecordConflict(RuntimeError):
    """The final file exists with other bytes: it is never rewritten. Stop and look."""


class StoreError(RuntimeError):
    """An answer file in the store is missing, not a plain file, too large or not the bytes its name says."""


class AlreadyRunning(RuntimeError):
    """Another validator process holds the state folder."""


class NoRoom(RuntimeError):
    """The disk cannot hold the week."""


class NotFinal(RuntimeError):
    """The closing block cannot be shown final on two nodes yet: the week is not settled."""


def canonical(obj) -> bytes:
    """Sorted keys, no spaces, ASCII, one final newline."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()


def _need(cond: bool, message: str) -> None:
    if not cond:
        raise RecordError(message)


def _fsync_dir(dir_fd: int) -> None:
    os.fsync(dir_fd)


def _open_dir(folder: Path) -> int:
    return os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _read_file(dir_fd: int, name: str, limit: int) -> bytes:
    """A plain file's bytes, opened without following a link, at most limit bytes (StoreError beyond)."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        raise StoreError(f"{name} is missing") from None
    except OSError as e:
        raise StoreError(f"{name} cannot be opened: {e.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StoreError(f"{name} is not a plain file")
        out = bytearray()
        while len(out) <= limit:
            chunk = os.read(fd, limit + 1 - len(out))
            if not chunk:
                break
            out += chunk
        if len(out) > limit:
            raise StoreError(f"{name} holds more than {limit} bytes")
        return bytes(out)
    finally:
        os.close(fd)


def write_once(folder: Path, name: str, data: bytes, sweep: bool = True, mode: int = FILE_MODE) -> None:
    """Make folder/name hold data, crash-safe and never rewritten (see the module docstring). sweep removes the
    temporary files an earlier crash left for this name (the answer store skips it: one listing per file would
    cost the week's square; its leftovers are harmless and go with the store)."""
    folder = Path(folder)
    _need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name) is not None, "a bad file name")
    dir_fd = _open_dir(folder)
    try:
        prefix = f".{name}.tmp-"
        for stale in os.listdir(dir_fd) if sweep else ():
            if stale.startswith(prefix):
                os.unlink(stale, dir_fd=dir_fd)
        tmp = f"{prefix}{os.getpid()}-{secrets.token_hex(4)}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
        try:
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view):]
                os.fsync(fd)
            finally:
                os.close(fd)
            try:
                os.link(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
            except FileExistsError:
                try:
                    same = _read_file(dir_fd, name, len(data)) == data
                except StoreError:
                    same = False
                if not same:
                    raise RecordConflict(f"{safe_text(str(folder / name))} exists with other bytes; it is never "
                                         "rewritten") from None
            _fsync_dir(dir_fd)
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=dir_fd)              # a failed write (a full disk, a conflict) leaves nothing
            except OSError:
                pass
            raise
        os.unlink(tmp, dir_fd=dir_fd)
        _fsync_dir(dir_fd)
    finally:
        os.close(dir_fd)


_STORES: "weakref.WeakValueDictionary[str, AnswerStore]" = weakref.WeakValueDictionary()


class AnswerStore:
    """The validator's answer files, named by the sha-256 of their bytes, and the week's journal and index of them.

    The journal (answers-W.jsonl) holds, per pack and set (a key: hotkey, pack, label), its starts and its attempts,
    each appended in one write and synced:
    - add_start writes ["start", hotkey, pack, label, n, role] at the hand-over, before the runner is told to go: n
      is the key's previous n + 1, from 1, at most MAX_STARTS; role is "champion" when the pack runs as anyone's
      champion (its caps), else "tested", the same on every start of the key. A start line also ends any attempt
      left open before it, and is read only if its role's verdict allowed a run: each cap is checked on its own.
    - add_pack writes one attempt once the run's outcome is final: ["begin", hotkey, pack, label], one line [hotkey,
      pack, label, case, answer sha-256] per answer, and ["end", hotkey, pack, label, number of answers, outcome], the
      outcome "done" or the runner's pack-fault code (OUTCOMES). An attempt needs its key's start line before it.
    An attempt counts only with its end line; one cut short by a crash (its tail trimmed by the next append, or its end
    line never written) is dropped by that rule, never repaired. A start with no attempt after it is a validator crash,
    never a fault of the pack. A whole end line with the wrong count, or a start with the wrong number, is no crash's
    work: it raises, as any other change to the journal does.

    Two counts per key, kept apart: crashes (starts with no end line) and attempts (complete attempts, with their
    outcomes). run_state turns them into a verdict for a role (a tested pack, or a champion):
    - "run": never started; "solo": run again, alone (after a crash, after a champion's faulted attempt, or after a
      tested pack's first attempt ended on an outcome in TESTED_RETRY_OUTCOMES);
    - "done": the role's attempt is in (kept returns its rows). A tested pack keeps its first attempt, faulted or not,
      or its retry when one was due; a champion keeps its first attempt that ended "done";
    - "incomplete": a champion whose ATTEMPT_CAP attempts all faulted;
    - "validator-crash": CRASH_CAP crashes and nothing the role keeps. A tested pack whose deadline or memory retry
      our crashes cut is never closed so: its first attempt stands and is scored, as if no retry had been run, and
      the crashes stay counted as ours (run_state's crashes), for the week's alert. Crashing the retry gains nothing.
    So no key starts more than MAX_STARTS times. seal writes the index of the attempts the roles keep, by the same
    rule as kept (a key run as a champion: both roles' attempts, each with its number).

    One store per state folder per process: a second AnswerStore on a folder another open one holds in this process is
    refused (StoreError), since what the store knows of the journal is the object's; WeekLock keeps other processes
    out. close() lets the folder go, and so does leaving a with block (with AnswerStore(folder) as store: ...), also
    when an exception leaves it and is kept; a closed store refuses every call.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = os.path.realpath(self.root)
        if _STORES.get(key) is not None:
            raise StoreError(f"another answer store holds {safe_text(key)} in this process: close the other store, "
                             "or open it with `with`")
        _STORES[key] = self
        self._key = key
        self._closed = False
        os.chmod(self.root, 0o700)
        self.blobs = self.root / "answers"
        self.blobs.mkdir(mode=0o700, exist_ok=True)
        self._logs: dict[int, dict] = {}      # week -> {key: _Log}, read from the journal once, then kept current
        self._rows: dict[int, dict] = {}      # week -> {key: _Log} with rows, for kept and seal; dropped on append

    def close(self) -> None:
        """Let the folder go: another AnswerStore may open it; this one refuses every call from now on."""
        self._closed = True
        if _STORES.get(self._key) is self:
            del _STORES[self._key]

    def __enter__(self) -> "AnswerStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _open(self) -> None:
        if self._closed:
            raise StoreError("this answer store is closed")

    def put(self, data: bytes) -> str:
        """Store an answer file's bytes (at most answer_max_bytes); its sha-256."""
        self._open()
        if len(data) > LIMITS["answer_max_bytes"]:
            raise StoreError(f"an answer of {len(data)} bytes is over answer_max_bytes")
        sha = hashlib.sha256(data).hexdigest()
        write_once(self.blobs, f"{sha}.json", data, sweep=False)
        return sha

    def get(self, sha: str) -> bytes:
        """The bytes stored under sha, read once and checked against it."""
        self._open()
        if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
            raise StoreError("not a sha-256")
        dir_fd = _open_dir(self.blobs)
        try:
            data = _read_file(dir_fd, f"{sha}.json", LIMITS["answer_max_bytes"])
        finally:
            os.close(dir_fd)
        if hashlib.sha256(data).hexdigest() != sha:
            raise StoreError(f"{sha}.json is not the bytes its name says")
        return data

    def _journal(self, week: int) -> bytes:
        dir_fd = _open_dir(self.root)
        try:
            return _read_file(dir_fd, f"answers-{_week(week)}.jsonl", 1 << 34)
        except StoreError as e:
            if "is missing" not in str(e):
                raise
            return b""
        finally:
            os.close(dir_fd)

    def _log(self, week: int, key: tuple) -> "_Log":
        self._open()
        if week not in self._logs:
            self._logs[week] = _read_journal(self._journal(week))
        return self._logs[week].get(key) or _Log()

    def _append(self, week: int, data: bytes) -> None:
        self._rows.pop(week, None)
        path = self.root / f"answers-{_week(week)}.jsonl"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        try:
            _trim_partial(fd)
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)

    def is_complete(self, week: int, hotkey: str, pack: str, label: str) -> bool:
        """Whether the journal holds a complete attempt of this pack (any outcome)."""
        return bool(self._log(week, _pack_key(hotkey, pack, label)).outcomes)

    def run_state(self, week: int, hotkey: str, pack: str, label: str, champion: bool = False) -> "RunState":
        """The key's starts, crashes, attempts' outcomes and the verdict for its role (the class docstring). A start
        whose run is still going counts as a crash: ask before add_start, never while the key runs."""
        _need(type(champion) is bool, "champion must be True or False")
        log = self._log(week, _pack_key(hotkey, pack, label))
        return RunState(log.starts, log.crashes + log.pending, tuple(log.outcomes), _verdict(log, champion))

    def starts(self, week: int) -> dict:
        """{(hotkey, pack, label): number of start lines} of the week."""
        self._log(week, ("", "", ""))
        return {key: log.starts for key, log in sorted(self._logs[week].items()) if log.starts}

    def add_start(self, week: int, hotkey: str, pack: str, label: str, champion: bool = False) -> int:
        """Append and sync the key's next start line, at the hand-over and before the runner is told to go; its n.
        Refuses a key whose role is done (PackComplete) or closed (RunClosed)."""
        key = _pack_key(hotkey, pack, label)
        state = self.run_state(week, *key, champion=champion)
        if state.verdict == "done":
            raise PackComplete(f"pack {pack} of {hotkey} in {label} is already complete")
        if state.verdict not in ("run", "solo"):
            raise RunClosed(state.verdict)
        log = self._logs[week].setdefault(key, _Log())
        n = log.starts + 1
        _need(n <= MAX_STARTS, "a pack started more often than the caps allow")     # unreachable under the verdicts
        _need(log.role in (None, ROLES[champion]), "a start line's role is not the key's one role")
        self._append(week, canonical(["start", *key, n, ROLES[champion]]))
        log.start(n, ROLES[champion])
        return n

    def add_pack(self, week: int, hotkey: str, pack: str, label: str, answers: list[tuple],
                 outcome: str = "done") -> None:
        """Append one attempt of a pack once its outcome is final: its answers [(case id, answer sha-256)], each case
        once (none is allowed: a runner that answered nothing), and how the run ended (OUTCOMES). The key's start line
        must be the last thing of the key in the journal (add_start); else PackComplete if an attempt is in, StoreError
        if not."""
        key = _pack_key(hotkey, pack, label)
        _need(isinstance(answers, list) and all(isinstance(a, tuple) and len(a) == 2 for a in answers),
              "a pack's answers are [(case id, answer sha-256)]")
        _need(type(outcome) is str and outcome in OUTCOMES, f"an outcome is one of {sorted(OUTCOMES)}")
        rows = [_row((*key, *a)) for a in answers]
        _need(len({r[3] for r in rows}) == len(rows), "a case appears twice in one pack")
        log = self._log(week, key)
        if not log.pending:
            if log.outcomes:
                raise PackComplete(f"pack {pack} of {hotkey} in {label} has no open start: its attempt is in")
            raise StoreError(f"pack {pack} of {hotkey} in {label} has no start line: add_start comes first")
        lines = canonical(["begin", *key]) + b"".join(canonical(list(r)) for r in rows) \
            + canonical(["end", *key, len(rows), outcome])
        self._append(week, lines)
        log.attempt(outcome)

    def _with_rows(self, week: int) -> dict:
        """The week's journal read with every attempt's rows, once: kept until the next append to it."""
        self._open()
        if week not in self._rows:
            self._rows[week] = _read_journal(self._journal(week), rows=True)
        return self._rows[week]

    def kept(self, week: int, hotkey: str, pack: str, label: str, champion: bool = False) -> list | None:
        """The rows of the attempt the role keeps (the class docstring), or None when its verdict is not "done"."""
        log, at = self._kept(week, hotkey, pack, label, champion)
        return None if at is None else [tuple(r) for r in log.rows[at]]

    def kept_attempt(self, week: int, hotkey: str, pack: str, label: str, champion: bool = False) -> int | None:
        """The number of the attempt the role keeps, from 1 as in the index (seal), or None when its verdict is not
        "done": the attempt whose rows kept() returns, so a scorer reading the index never copies the rule."""
        _, at = self._kept(week, hotkey, pack, label, champion)
        return None if at is None else at + 1

    def _kept(self, week, hotkey, pack, label, champion) -> tuple:
        _need(type(champion) is bool, "champion must be True or False")
        log = self._with_rows(week).get(_pack_key(hotkey, pack, label)) or _Log()
        return log, _kept_at(log, champion)

    def seal(self, week: int, *, network: str, netuid: int) -> str:
        """Write answers-W.json once from the attempts the roles keep (_sealed: the same rule kept() reads, so the
        index covers every answer that is scored), for the network and netuid the week ran on, and return its
        sha-256: the record's answers_sha256."""
        rows = [(*r[:3], at + 1, *r[3:]) for log in self._with_rows(week).values() for at in _sealed(log)
                for r in log.rows[at]]
        data = index_bytes(week, rows, network=network, netuid=netuid)
        write_once(self.root, f"answers-{_week(week)}.json", data)
        return hashlib.sha256(data).hexdigest()


class PackComplete(RuntimeError):
    """The journal already holds a complete attempt of this pack: it is not run or added again."""


def _pack_key(hotkey, pack, label) -> tuple:
    return _row((hotkey, pack, label, "c_0000000000000000", "0" * 64))[:3]


class RunClosed(RuntimeError):
    """The key's role is closed ("incomplete" or "validator-crash"): it is not run again this week."""

    def __init__(self, verdict: str):
        super().__init__(f"this run is closed: {verdict}")
        self.verdict = verdict


@dataclass(frozen=True)
class RunState:
    starts: int            # start lines
    crashes: int           # start lines with no attempt after them
    attempts: tuple        # the outcomes of the complete attempts, in order
    verdict: str           # one of VERDICTS, for the role asked


class _Log:
    """One key's journal: its starts, the crashes before its last start, its attempts' outcomes (and rows)."""
    __slots__ = ("starts", "crashes", "pending", "outcomes", "rows", "role")

    def __init__(self):
        self.starts, self.crashes, self.pending, self.outcomes, self.rows, self.role = 0, 0, False, [], [], None

    def start(self, n: int, role: str) -> None:
        _need(type(n) is int and n == self.starts + 1 and n <= MAX_STARTS, "a start line with the wrong number")
        _need(type(role) is str and role in ROLES.values() and self.role in (None, role),
              "a start line's role is not the key's one role")
        # The writer's own rule: a start only where the role's verdict allows a run. So each cap holds on its own:
        # crashes (validator-crash), attempts (incomplete, or a tested pack's attempt kept: done).
        verdict = _verdict(self, role == ROLES[True])
        _need(verdict in ("run", "solo"), f"a start line after its role's caps closed the run ({verdict})")
        self.role = role
        self.crashes += self.pending          # the start before it had no attempt: a crash of the validator
        self.starts, self.pending = n, True

    def attempt(self, outcome: str, rows=None) -> None:
        _need(self.pending, "an attempt without its start line")
        self.outcomes.append(outcome)
        self.pending = False
        if rows is not None:
            self.rows.append(rows)


def _kept_at(log: _Log, champion: bool) -> int | None:
    """Which attempt the role keeps (an index into its outcomes), or None."""
    out = log.outcomes
    if champion:
        return next((i for i, o in enumerate(out) if o == "done"), None)
    if not out:
        return None
    if out[0] not in TESTED_RETRY_OUTCOMES:
        return 0
    if len(out) >= 2:
        return 1                              # the retry it was due
    return 0 if log.crashes + log.pending >= CRASH_CAP else None   # its retry cut by our crashes: the first stands


def _sealed(log: _Log) -> list:
    """The attempts the index holds for a key: the one a tested pack keeps, and for a key run as a champion also the
    one the champion keeps (the pack may be someone's tested pack too). A superset of what is scored, never less."""
    roles = (False,) if log.role == ROLES[False] else (False, True)
    return sorted({at for at in (_kept_at(log, r) for r in roles) if at is not None})


def _verdict(log: _Log, champion: bool) -> str:
    if _kept_at(log, champion) is not None:
        return "done"
    if champion and len(log.outcomes) >= ATTEMPT_CAP[True]:
        return "incomplete"
    crashes = log.crashes + log.pending
    if crashes >= CRASH_CAP:
        return "validator-crash"
    return "solo" if crashes or log.outcomes else "run"


def _read_journal(journal: bytes, rows: bool = False) -> dict:
    """{(hotkey, pack, label): _Log} in journal order, with each attempt's rows when `rows`. A whole line that is not
    canonical, a row outside an attempt or of another pack, an end line of another pack, an attempt without its start
    line, or a start line with the wrong number, raises RecordError: only this module writes the journal, so any of
    them means it was changed."""
    logs: dict = {}
    open_key, open_rows = None, []
    for line in journal.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break                                          # a tail cut by a crash: dropped
        item = _strict_json(line)
        _need(isinstance(item, list) and canonical(item) == line, "a journal line is not canonical")
        if item[:1] == ["start"] and len(item) == 6:
            key = _pack_key(*item[1:4])
            logs.setdefault(key, _Log()).start(item[4], item[5])
            open_key, open_rows = None, []                 # a start ends any attempt left open
        elif item[:1] == ["begin"] and len(item) == 4:
            open_key, open_rows = _pack_key(*item[1:]), []   # an earlier attempt left open is dropped
        elif item[:1] == ["end"] and len(item) == 6:
            _need(open_key is not None and _pack_key(*item[1:4]) == open_key, "an end line without its begin")
            _need(type(item[4]) is int and item[4] == len(open_rows), "an end line with the wrong count")
            _need(type(item[5]) is str and item[5] in OUTCOMES, "an end line with an unknown outcome")
            logs.setdefault(open_key, _Log()).attempt(item[5], open_rows if rows else None)
            open_key, open_rows = None, []
        else:
            row = _row(tuple(item))
            _need(open_key is not None and row[:3] == open_key, "a journal row outside its pack's attempt")
            open_rows.append(row)
    return logs


def _trim_partial(fd: int) -> None:
    """Cut a last line left without its newline by a crash mid-append (the pack is added again by the rerun)."""
    size = end = os.fstat(fd).st_size
    while end > 0:
        start = max(0, end - 65536)
        chunk = os.pread(fd, end - start, start)
        cut = chunk.rfind(b"\n")
        if cut >= 0:
            end = start + cut + 1
            break
        end = start
    if end != size:
        os.ftruncate(fd, end)
        os.fsync(fd)


def _week(week) -> int:
    _need(type(week) is int and 0 <= week < 10 ** 6, "week must be an integer from 0")
    return week


def _row(row) -> tuple:
    _need(isinstance(row, tuple) and len(row) == 5, "a row is (hotkey, pack, label, case, answer)")
    hotkey, pack, label, case, sha = row
    _need(isinstance(hotkey, str) and _SS58.fullmatch(hotkey) is not None, "a row's hotkey is not an SS58 address")
    _need(isinstance(pack, str) and _HEX64.fullmatch(pack) is not None, "a row's pack is not a sha-256")
    _need(isinstance(label, str) and _LABEL.fullmatch(label) is not None, "a row's set label has the wrong shape")
    _need(isinstance(case, str) and _CASE.fullmatch(case) is not None, "a row's case id has the wrong shape")
    _need(isinstance(sha, str) and _HEX64.fullmatch(sha) is not None, "a row's answer is not a sha-256")
    return row


def _index_row(row) -> list:
    _need(isinstance(row, tuple) and len(row) == 6, "an index row is (hotkey, pack, label, attempt, case, answer)")
    _need(type(row[3]) is int and 1 <= row[3] <= MAX_STARTS, "an index row's attempt is not 1 to MAX_STARTS")
    _row((*row[:3], *row[4:]))
    return list(row)


def index_bytes(week: int, rows: list[tuple], *, network: str, netuid: int) -> bytes:
    """answers-W.json: {format, week, network, netuid, rows}, rows [hotkey, pack, label, attempt, case, answer
    sha-256] sorted, each case of an attempt once; the attempt counts a key's attempts from 1, in journal order.
    network and netuid are those the week ran on (contract.subnet()), as in every week file."""
    _need(is_network(network), f"an index's network must be {NETWORK_RULE}")
    _need(type(netuid) is int and 0 <= netuid <= 65535, "an index's netuid must be a subnet id, 0 to 65535")
    out = sorted(_index_row(tuple(r)) for r in rows)
    _need(all(a[:5] != b[:5] for a, b in zip(out, out[1:])), "two answers for one case of one attempt")
    return canonical({"format": INDEX_FORMAT, "week": _week(week), "network": network, "netuid": netuid,
                      "rows": out})


def _hex(x) -> str:
    """A part's loss as float.hex: the exact bits, the same text in any language (JSON's float text is not)."""
    _need(type(x) is float and math.isfinite(x) and x >= 0, "a part's loss must be a finite float at least 0")
    return (x if x != 0 else 0.0).hex()                    # one spelling of zero: -0.0 is written as 0x0.0p+0


def scores_bytes(week: int, scores: dict, parts: dict | None = None) -> bytes:
    """scores-W.json (private): {format, week, scores, parts}.

    scores: {hotkey: {set label: {track: skill in millionths}}}, integers, what pay is recomputed from. parts:
    {hotkey: {set label: [(case id, query id, part, model loss, R0 loss)]}}, the losses as floats, written as
    float.hex and sorted, so the skills can be recomputed exactly from this file alone."""
    _need(isinstance(scores, dict), "scores must be a mapping")
    for hotkey, by_set in scores.items():
        _need(isinstance(hotkey, str) and _SS58.fullmatch(hotkey) is not None, "a scores hotkey is not SS58")
        _need(isinstance(by_set, dict), "scores by set must be a mapping")
        for label, by_track in by_set.items():
            _need(isinstance(label, str) and _LABEL.fullmatch(label) is not None, "a scores set label is malformed")
            _need(isinstance(by_track, dict) and all(
                isinstance(k, str) and _KEY.fullmatch(k) and type(v) is int and abs(v) < 10 ** 15
                for k, v in by_track.items()), "scores must be integers (millionths) by track")
    rows: dict = {}
    for hotkey, by_set in (parts or {}).items():
        _need(isinstance(hotkey, str) and _SS58.fullmatch(hotkey) is not None and isinstance(by_set, dict),
              "parts must be {hotkey: {set label: rows}}")
        for label, items in by_set.items():
            _need(isinstance(label, str) and _LABEL.fullmatch(label) is not None and isinstance(items, list),
                  "parts must be {hotkey: {set label: rows}}")
            out = []
            for item in items:
                _need(isinstance(item, (tuple, list)) and len(item) == 5, "a part row is (case, query, part, model, R0)")
                case, qid, part, model, ref = item
                _need(isinstance(case, str) and _CASE.fullmatch(case) is not None, "a part row's case id is malformed")
                _need(isinstance(qid, str) and _KEY.fullmatch(qid) is not None, "a part row's query id is malformed")
                _need(isinstance(part, str) and _KEY.fullmatch(part) is not None, "a part row's part is malformed")
                out.append([case, qid, part, _hex(model), _hex(ref)])
            out.sort()
            _need(all(a[:3] != b[:3] for a, b in zip(out, out[1:])), "a part appears twice")
            rows.setdefault(hotkey, {})[label] = out
    return canonical({"format": SCORES_FORMAT, "week": _week(week), "scores": scores, "parts": rows})


_SET_KEYS = {"label", "manifest_sha256", "panel_answers_sha256"}
_RECORD_KEYS = {"format", "week", "settled", "contract_version", "subnet_tree", "validator_image", "platform",
                "closing_block", "metagraph_block", "sets", "answers_sha256", "scores_sha256"}


def record_bytes(record: dict) -> bytes:
    """week-W.json's bytes, every field checked (the module docstring lists them)."""
    _need(isinstance(record, dict) and set(record) == _RECORD_KEYS,
          f"a week record has exactly the keys {sorted(_RECORD_KEYS)}")
    _need(record["format"] == RECORD_FORMAT, f"format must be {RECORD_FORMAT}")
    _week(record["week"])
    _need(record["settled"] is True, "settled must be true")
    _need(isinstance(record["contract_version"], str) and _VERSION.fullmatch(record["contract_version"]) is not None,
          "contract_version has the wrong shape")
    _need(isinstance(record["subnet_tree"], str) and _HEX40.fullmatch(record["subnet_tree"]) is not None,
          "subnet_tree must be 40 lowercase hex digits")
    _need(isinstance(record["validator_image"], str) and _IMAGE.fullmatch(record["validator_image"]) is not None,
          "validator_image must be 1 to 200 of A-Z a-z 0-9 . _ : / @ + -")
    p = record["platform"]
    _need(isinstance(p, dict) and set(p) == {"python", "libmpdec", "decimal", "machine", "bits", "float_repr"}
          and p["decimal"] == "C" and p["bits"] == 64 and p["float_repr"] == "short"
          and all(isinstance(p[k], str) and _PY_VERSION.fullmatch(p[k]) for k in ("python", "libmpdec"))
          and isinstance(p["machine"], str) and _KEY.fullmatch(p["machine"]) is not None,
          "platform must be detscore.platform_record() of a 64-bit build with C decimal")
    b = record["closing_block"]
    _need(isinstance(b, dict) and set(b) == {"number", "hash"} and type(b["number"]) is int and b["number"] >= 0
          and isinstance(b["hash"], str) and _BLOCK_HASH.fullmatch(b["hash"]) is not None,
          "closing_block must be {number, hash} (0x and 64 hex digits)")
    m = record["metagraph_block"]
    _need(type(m) is int and 0 <= m, "metagraph_block must be a block number")
    sets = record["sets"]
    _need(isinstance(sets, list) and sets and all(
        isinstance(s, dict) and set(s) == _SET_KEYS and isinstance(s["label"], str) and _LABEL.fullmatch(s["label"])
        and all(isinstance(s[k], str) and _HEX64.fullmatch(s[k]) for k in ("manifest_sha256", "panel_answers_sha256"))
        for s in sets), "sets must be [{label, manifest_sha256, panel_answers_sha256}]")
    labels = [s["label"] for s in sets]
    _need(labels == sorted(set(labels)), "sets must be sorted by label, each once")
    for key in ("answers_sha256", "scores_sha256"):
        _need(isinstance(record[key], str) and _HEX64.fullmatch(record[key]) is not None, f"{key} must be a sha-256")
    return canonical(record)


def write_record(folder: Path, record: dict) -> str:
    """Write week-W.json once; its sha-256."""
    data = record_bytes(record)
    write_once(Path(folder), f"week-{record['week']}.json", data)
    return hashlib.sha256(data).hexdigest()


def write_scores(folder: Path, week: int, scores: dict, parts: dict | None = None) -> str:
    """Write scores-W.json once, readable by the validator's user only (0o600); its sha-256: the record's
    scores_sha256."""
    data = scores_bytes(week, scores, parts)
    write_once(Path(folder), f"scores-{_week(week)}.json", data, mode=0o600)
    return hashlib.sha256(data).hexdigest()


# The one way to read the record, the index and the scores file back (settle, audit): parse strictly, rebuild the
# bytes with the writer that made them, and require the very bytes read (bytes: a str is never equal). A duplicate
# key is refused as it is parsed (json.loads alone would keep the last); an unknown key, a float, a NaN, another
# layout or another order fails the rebuild or the comparison (RecordError), so nothing is read one way here and
# another elsewhere.

def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    _need(len(set(keys)) == len(keys), "a key appears twice")
    return dict(pairs)


def _strict_json(data: bytes):
    try:
        return json.loads(data, object_pairs_hook=_no_duplicates)
    except RecordError:
        raise
    except (ValueError, RecursionError) as e:
        raise RecordError(f"not the JSON this module writes: {safe_text(str(e), 80)}") from None


def _verified(data: bytes, rebuild) -> dict:
    obj = _strict_json(data)
    _need(isinstance(obj, dict), "a file this module writes is one object")
    try:
        again = rebuild(obj)
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as e:
        if isinstance(e, RecordError):
            raise
        raise RecordError(f"a field has the wrong shape: {type(e).__name__}") from None
    _need(again == data, "the bytes are not the ones this module writes for their content")
    return obj


def _bound(obj: dict, what: str, **expected) -> dict:
    for key, value in expected.items():
        if obj.get(key) != value:
            raise RecordError(f"the {what} is for {key} {safe_text(obj.get(key), 60)}, not {safe_text(value, 60)}")
    return obj


def read_record(data: bytes, *, week: int, contract_version: str, subnet_tree: str) -> dict:
    """week-W.json's content, verified (see above), and refused unless it is the record of this week, this contract
    version and this subnet tree (a backup, a copy or a record of another release is not this week's)."""
    return _bound(_verified(data, record_bytes), "record", week=_week(week), contract_version=contract_version,
                  subnet_tree=subnet_tree)


def read_index(data: bytes, *, week: int, network: str, netuid: int) -> dict:
    """answers-W.json's content, verified, and refused unless it is this week's on this network and subnet (a
    rehearsal's index of the same week on another network is not this week's)."""
    def rebuild(obj):
        _need(set(obj) == {"format", "week", "network", "netuid", "rows"} and obj["format"] == INDEX_FORMAT
              and isinstance(obj["rows"], list), f"an index is {{format: {INDEX_FORMAT}, week, network, netuid, rows}}")
        return index_bytes(obj["week"], [tuple(r) if isinstance(r, list) else r for r in obj["rows"]],
                           network=obj["network"], netuid=obj["netuid"])
    _need(type(network) is str and type(netuid) is int, "an index is read for a network and a netuid")
    return _bound(_verified(data, rebuild), "index", week=_week(week), network=network, netuid=netuid)


def read_scores(data: bytes, *, week: int) -> dict:
    """scores-W.json's content, verified, and refused unless it is this week's; each part's losses stay float.hex
    text."""
    def rebuild(obj):
        _need(set(obj) == {"format", "week", "scores", "parts"} and obj["format"] == SCORES_FORMAT
              and isinstance(obj["parts"], dict), f"a scores file is {{format: {SCORES_FORMAT}, week, scores, parts}}")
        parts = {}
        for hotkey, by_set in obj["parts"].items():
            _need(isinstance(by_set, dict), "parts must be {hotkey: {set label: rows}}")
            parts[hotkey] = {}
            for label, items in by_set.items():
                _need(isinstance(items, list) and all(isinstance(i, list) and len(i) == 5
                                                      and all(isinstance(x, str) for x in i) for i in items),
                      "a part row is five strings")
                parts[hotkey][label] = [(c, q, part, float.fromhex(m), float.fromhex(r)) for c, q, part, m, r in items]
        return scores_bytes(obj["week"], obj["scores"], parts)
    return _bound(_verified(data, rebuild), "scores file", week=_week(week))


def read_week(folder: Path, *, week: int, contract_version: str, subnet_tree: str, network: str,
              netuid: int) -> tuple[dict, dict, dict]:
    """(record, index, scores) of a settled week, as settle and an audit read them: each file verified and bound to
    the week, and the index and the scores file required to be the files the record's answers_sha256 and
    scores_sha256 name."""
    dir_fd = _open_dir(Path(folder))
    try:
        files = {name: _read_file(dir_fd, f"{name}-{_week(week)}.json", 1 << 34) for name in ("week", "answers",
                                                                                              "scores")}
    finally:
        os.close(dir_fd)
    record = read_record(files["week"], week=week, contract_version=contract_version, subnet_tree=subnet_tree)
    for name, field in (("answers", "answers_sha256"), ("scores", "scores_sha256")):
        if hashlib.sha256(files[name]).hexdigest() != record[field]:
            raise RecordError(f"{name}-{week}.json is not the file the record's {field} names")
    return (record, read_index(files["answers"], week=week, network=network, netuid=netuid),
            read_scores(files["scores"], week=week))


class WeekLock:
    """An exclusive lock on the state folder for one validator process (flock, released when the process ends)."""

    def __init__(self, folder: Path):
        self.path = Path(folder) / "validator.lock"
        self.fd: int | None = None

    def __enter__(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                raise AlreadyRunning(f"another validator process holds {self.path}") from None
            raise
        self.fd = fd
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def week_need(records, packs: int) -> int:
    """Bytes the week's answers can take: packs (the panel's members included) times the sum of answer_cap over
    the week's cases."""
    return packs * sum(answer_cap(r) for r in records)


def require_week_room(folder: Path, records, packs: int, spare: int = MIN_FREE_BYTES) -> int:
    """Refuse (NoRoom) to start a week whose answers, at their limits, would leave less than spare free on the disk
    holding folder, or whose files (one per answer, plus MIN_FREE_INODES) would not find a free inode; the bytes
    needed otherwise. A file system that reports no inode table (f_files 0, as btrfs does) has no inode limit."""
    need = week_need(records, packs)
    free = shutil.disk_usage(folder).free
    if free < need + spare:
        raise NoRoom(f"the week needs {need >> 20} MB for answers plus {spare >> 20} MB spare; "
                     f"{free >> 20} MB are free")
    st = os.statvfs(folder)
    files = packs * len(records) + MIN_FREE_INODES
    if st.f_files and st.f_favail < files:
        raise NoRoom(f"the week needs {files} free inodes; {st.f_favail} are free")
    return need


def _two(nodes) -> None:
    if len(nodes) != 2 or nodes[0] is nodes[1]:
        raise NotFinal("finality needs two nodes run by different operators")


def closing_block(nodes, week_end: int) -> dict:
    """{number, hash} of the week's closing block B, the last block whose timestamp is at or before week_end.

    nodes are two chain readers run by different operators (invoera.chain's Chain: block_at, finalized, timestamp,
    block_hash), each finalized() being the node's finalized head read with chain_getFinalizedHead then
    chain_getHeader, never its best head. B + 1 must be at or below the lower of the two finalized heads; only then
    are B's hash and the timestamps of B and B + 1 read on both nodes and required equal. Raises NotFinal when there
    are not two nodes, when they disagree, or when B + 1 is not final on both yet: the week is not settled.
    """
    _two(nodes)
    first, second = (n.block_at(week_end) for n in nodes)
    if first != second:
        raise NotFinal(f"the two nodes disagree about the last block before {week_end}")
    block = first
    final = min(n.finalized() for n in nodes)
    if block + 1 > final:
        raise NotFinal(f"block {block + 1} is not final on both nodes yet (final: {final})")
    hashes = {n.block_hash(block) for n in nodes}
    times = {(n.timestamp(block), n.timestamp(block + 1)) for n in nodes}
    if len(hashes) != 1 or len(times) != 1:
        raise NotFinal(f"the two nodes disagree about block {block}")
    (h,), ((t0, t1),) = hashes, times
    if not (isinstance(h, str) and _BLOCK_HASH.fullmatch(h)):
        raise NotFinal(f"block {block}'s hash has the wrong shape: {safe_text(h, 80)}")
    if not t0 <= week_end < t1:
        raise NotFinal(f"block {block} is not the last block at or before {week_end}")
    return {"number": block, "hash": h}


def require_state_at(nodes, block: int, archive: bool = False) -> None:
    """Refuse (NotFinal) a state read at block unless it is final on both nodes and, without an archive node (an
    operator setting), within STATE_BLOCKS of the lower finalized head, where a pruned node still holds state."""
    _two(nodes)
    final = min(n.finalized() for n in nodes)
    if block > final:
        raise NotFinal(f"block {block} is not final on both nodes yet")
    if not archive and final - block > STATE_BLOCKS:
        raise NotFinal(f"block {block} is {final - block} blocks behind finality: a pruned node keeps state for "
                       f"{STATE_BLOCKS}; read it from an archive node")
