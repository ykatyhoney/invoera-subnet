"""The week's scores, settled from the stored bytes: every case of every confirmation set, scored in score workers.

score_week turns a sealed week into the content of scores-W.json, format 2 (invoera.weekfiles.scores_bytes): the
cases, every owner's rows, the runs, the attempts and the bars. It reads:
- the answer index answers-W.json, as bytes, through weekrecord.read_index bound to the week, network and netuid;
- the roles (roles_from_store): for each pack and champion owner, the journal's verdict, outcomes, kept attempt and
  kept answers on each set;
- each confirmation set, through cases.open_set with the manifest_sha256 the pool recorded, and its panel through
  panelfmt.read_panel against each manifest line's case_sha256 and panel_sha256, with the set's pinned tree;
- the answer store's files, by sha-256.

The index is the source: an owner's answer to a case is the index row of its kept attempt (hotkey, pack, label,
attempt, case), and the journal's kept rows must be exactly those rows (a difference is ours: `index`). A case with no
row has no answer: it scores as a void answer, MALFORMED_FACTOR x R0 on every part. Every case in the manifest is
scored for every complete owner.

The workers. Each is a fresh Python process (subprocess, never multiprocessing: its pipes unpickle), started isolated
(-I) on this very checkout, with an empty environment, the root folder as working folder and no inherited descriptor
but its two pipes and stderr. The operator may put a sandbox in front of it (command_prefix: its own uid, no network,
read-only sets and store); that set-up is the deployment's. A worker is handed paths and hashes, never an answer or a
case: one task is (set label, case id, the case's panel entries [member, sha-256, size], [owner, answer sha-256 or
null]). It loads the case and its truth from the set (checked against the manifest), computes R0's side, reads each
panel member's file and checks it against the index entry, reads each answer from the store by its sha-256, parses
every answer with answers.parse_answer_file, checks the parsed object's sha-256 (None exactly when there is no row)
and case_sha256, scores it and drops it, one answer at a time.

What crosses the pipes, both ways: frames of a 4-byte big-endian length and canonical JSON (weekrecord.canonical),
read strictly (a repeated key, a float, any other layout or a frame over its cap is refused). A reply holds rows
[case, track, h, part, loss], each loss as float.hex writes it, and fixed codes; it is checked row by row with the
scores writer's own rule (owners, tracks, horizons, part names, losses). Nothing is ever unpickled: a pickled
object sent down either pipe is refused as bytes that are not the JSON this module writes.

Faults, by whose they are:
- A miner's bytes reach only that owner's cases. A void answer scores MALFORMED_FACTOR x R0 by the scorer. An
  exception while scoring one owner's answer is reported by the worker (`errors`): the case is scored again for that
  owner alone, and a second exception makes that case void (code `error`). A worker that dies, sends no step in
  ANSWER_SECONDS or writes a frame we refuse has its task split: every owner in it becomes a suspect on that case and
  is scored alone (first in the queue), and R0's and the panel's task runs on its own. A suspect is cleared when each
  case it was a suspect on has been scored alone. A task alone that fails before the worker sent its first step
  (R0's side of our own case: no answer read yet) is ours: it runs once more, never counted against the owner, and a
  second such failure raises SettleFault "worker". Scored alone, an owner's answer that the worker
  - runs past its time on, exits on (an exit status, not a signal) or answers with a frame we refuse: the owner
    has failed in that set.
    Every case of that set is void for it, MALFORMED_FACTOR x R0 on every part (code `failed` on the case,
    `owner-failed` on the others), and none of its answers in that set is run again. The whole set, not only the cases
    still to run, so that the scores never depend on the order the workers ran in: a re-run gives the same bytes.
  - is killed by a signal on (the box, out of memory; a negative return code, or 129 to 192 from a shell in front
    of the worker): that case runs alone once more; killed again, that one case is void for the owner (code
    `worker-died`, logged CRITICAL) and its other cases go on.
  That is the owner's own outcome, never another owner's. Void codes go to the log and to score_week's `voids`,
  never into the scores; R0's or the panel's task failing alone is ours (SettleFault "worker").
- command_prefix must exec the worker (or pass a signal on and report it as above): the pool stops a worker by
  killing the process it started, and judges it by that process's return code. A prefix that forks the worker and
  outlives it would leave the worker running when its time is up.
- Time. A worker sends a step frame after R0's side, after each panel member and after each answer; each step must
  come within ANSWER_SECONDS of the one before, so a task holds a worker at most (2 + its panel members + its
  answers) x ANSWER_SECONDS (32 s; the slowest honest step measured is a tenth of it). A task alone carries no panel
  and one answer, so it holds a worker at most 3 x 32 s = 96 s; a case's first, shared task carries the 12 panel
  members and every owner that answered it, so at 128 owners it holds one at most (14 + 128) x 32 s = 4,544 s,
  about 76 minutes. With W workers, per owner and set:
  - answers that run past their time, exit the worker or break the protocol cost at most W tasks shared with others
    (those already running when the first fails; after it the owner is scored alone on that case and every case
    after, until cleared) and W tasks alone (those already running when its first one alone fails): at most 2 x W
    worker starts in the set, whatever the number of cases;
  - answers on which a worker is killed by a signal cost up to 3 worker starts per case (one shared task, the task
    alone and its one re-run), so up to 3 x N starts for N cases: this path is per case, not 2 x W;
  - whatever happens, an owner is in at most one shared task and three tasks alone per case (the third only after a
    failure of ours before its answer).
- A pack's or champion's NaN, infinite or negative loss is written as its float.hex: the pay rule judges it for that
  entry alone.
- Everything else is ours and raises SettleFault with one code of FAULT_CODES: an index or roles that disagree, a
  case or truth that fails its manifest, a panel byte, size, hash or void answer, R0's or the panel's side that the
  scorer refuses (or a loss of theirs that is not finite and at least 0), an answer file that is not the bytes its
  name says, a worker that fails on a task holding no miner answer or cannot be started. SettleFault is not a
  ValueError: no per-miner handler catches it. The caller makes it a late settle with a critical alert, never a
  failed week before the bound.

Void reasons and worker tracebacks go to stderr (the operator's log) only: never into a reply, a row or the scores.

The bars: per track, the panel member with the best skill on that track over every case of the week's confirmation
sets, judged on its own track only, from the rows written (exact arithmetic on the losses' floats, as the pay rule
reads them); ties go to the earlier member in panel order. bar_skills gives each bar's skill in millionths for the
record.

What this does not close: a worker that a miner's bytes take over (a parser bug that runs code) can write rows for
every owner of the tasks it holds. Its own uid, no network and read-only mounts (command_prefix) bound what else it
reaches; the parser is the barrier.
"""
from __future__ import annotations

import collections
import hashlib
import math
import os
import selectors
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

from invoera import cases as caseset
from invoera import detscore, panelfmt, scores
from invoera.answers import LIMITS, parse_answer_file
from invoera.panelfmt import MEMBER_TRACK, MEMBERS, PanelError
from invoera.safetext import safe_text
from invoera.schema import _CASE_ID, _HEX64
from invoera.weekfiles import SCORES_FORMAT, _row as _scores_row
from invoera.weekrecord import (OUTCOMES, RecordError, StoreError, _open_dir, _read_file, _strict_json, canonical,
                                read_index)

__all__ = ["SettleFault", "FAULT_CODES", "score_week", "roles_from_store", "bar_skills", "worker_argv",
           "ANSWER_SECONDS", "SIGNAL_EXITS", "VOID_CODES", "FRAME_MAX"]

FAULT_CODES = ("index", "roles", "set", "panel", "scorer", "store", "worker", "files")
WORKER_FAULTS = ("set", "panel", "scorer", "store", "index")   # the codes a worker's reply may carry
FRAME = struct.Struct(">I")
FRAME_MAX = 1 << 26          # the most one frame may hold, either way; a longer one is refused from its length
# The most one step of a task may take: a worker that sends no step in this time has failed. A step is the case
# with R0's side, or one panel member's or owner's answer. A case that loads holds at most ANSWER_VALUES_MAX numbers,
# its answer files at most case_answer_bytes (at most answer_max_bytes) and its truth at most TRUTH_DRAWS_MAX draws
# (invoera.schema), so that bounds every step. Measured on an AMD Ryzen 9 5950X (32 threads) with this lock, on a
# case at those limits (44 products, a remove query over 16 open hours, a 28-day continue query, state_loss and 2
# events, no baskets: 199,202 numbers; 16 draws), with other work on the box: the case loads, checks its truth and
# builds R0's side in at most 2.12 s, and one answer to it (421,991 bytes of small numbers, 1,656,831 as the sampler
# writes it, 2,049,631 with every count at its longest, or 2,052,433 with every number at its longest, the longest
# file the reader accepts for that case) parses and scores in at most 3.14 s, over 10 to 15 runs of each at load
# averages of 15 to 40 (holding an answer to its layout adds about 5% to a step). Ten times the worst, rounded up.
# To be measured again on the scoring machine.
ANSWER_SECONDS = 32
SIGNAL_EXITS = (129, 192)    # 128 + a signal's number, as a shell reports a child the signal killed
VOID_CODES = ("error", "failed", "owner-failed", "worker-died")   # a case void by a failure: the owner's outcome
T1_SCENARIOS = frozenset({"no_stockout"})
_SCENARIO = {"T1": "no_stockout", "T2": "remove", "T3": "continue", "T4": "event"}   # a track's rows, read back
_R0, _PANEL, _PACK, _CHAMPION = "r0", "panel:", "pack:", "champion:"
_TASK_KEYS = frozenset({"label", "case", "panel", "answers"})
_INIT_KEYS = frozenset({"blobs", "sets", "panel_owner"})
_REPLY_KEYS = frozenset({"case", "rows", "errors"})
_FAULT_KEYS = frozenset({"case", "fault"})
_STEP_KEYS = frozenset({"case", "step"})
_CHECKOUT = Path(__file__).resolve().parent.parent


class SettleFault(RuntimeError):
    """A fault of ours while the week is scored: `code` is one of FAULT_CODES. Not a ValueError, so no handler of a
    miner's fault catches it; the caller makes the week a late settle with a critical alert."""

    def __init__(self, code: str, message: str):
        if code not in FAULT_CODES:
            raise ValueError(f"unknown settle code {code!r}")
        self.code = code
        super().__init__(safe_text(f"{code}: {message}", 400))


def _log(text: str) -> None:
    print(safe_text(text, 400), file=sys.stderr, flush=True)


# --- frames and strict canonical JSON -----------------------------------------------------------------------------

def _decode(data: bytes, keys) -> dict:
    """A frame's object: canonical JSON with exactly one of the key sets given; RecordError otherwise (a pickle, any
    other bytes)."""
    obj = _strict_json(data)
    if type(obj) is not dict or canonical(obj) != data or frozenset(obj) not in keys:
        raise RecordError("not a frame this module writes")
    return obj


def _write_frame(f, data: bytes) -> None:
    if len(data) > FRAME_MAX:
        raise RecordError("a frame over FRAME_MAX")
    f.write(FRAME.pack(len(data)) + data)
    f.flush()


def _read_frame(f) -> bytes | None:
    """One frame from a blocking stream (the worker's stdin); None at a clean end of input."""
    head = f.read(FRAME.size)
    if not head:
        return None
    if len(head) != FRAME.size:
        raise RecordError("a frame cut short")
    (n,) = FRAME.unpack(head)
    if n > FRAME_MAX:
        raise RecordError("a frame over FRAME_MAX")
    data = f.read(n)
    if len(data) != n:
        raise RecordError("a frame cut short")
    return data


# --- the worker ---------------------------------------------------------------------------------------------------

def _total(values) -> float:
    """A row's loss: the case's parts of one (track, h, part) added, correctly rounded (math.fsum, the same bits on
    every platform). A model's non-finite parts give its non-finite total, never an exception."""
    try:
        return math.fsum(values)
    except OverflowError:
        return math.inf if sum(1 if v > 0 else -1 for v in values) > 0 else -math.inf
    except ValueError:                 # inf and -inf together
        return math.nan


def _rows(case: str, parts, attr: str) -> list:
    """[case, track, h, part, loss hex] of one owner on one case: its parts added per (track, h, part), sorted as
    the scores writer requires."""
    cells: dict = {}
    for x in parts:
        cells.setdefault((scores.TRACK[x.scenario], x.h, x.part), []).append(getattr(x, attr))
    out = [[case, t, h, p, _total(v).hex()] for (t, h, p), v in cells.items()]
    return sorted(out, key=lambda r: (r[1], -1 if r[2] is None else r[2], r[3]))


class _Worker:
    """One worker's state: the sets it opened (once each) and the store's folder. run() never raises for a task's
    content: it returns a reply's bytes."""

    def __init__(self, init: dict):
        self.blobs = init["blobs"]
        self.sets = init["sets"]
        self.panel_owner = init["panel_owner"]
        self.opened: dict = {}

    def _set(self, label: str):
        if label not in self.opened:
            spec = self.sets[label]
            self.opened[label] = caseset.open_set(spec["folder"], manifest_sha256=spec["manifest_sha256"])
        return self.opened[label]

    def _blob(self, sha: str) -> bytes:
        dir_fd = _open_dir(Path(self.blobs))
        try:
            data = _read_file(dir_fd, f"{sha}.json", LIMITS["answer_max_bytes"])
        finally:
            os.close(dir_fd)
        if hashlib.sha256(data).hexdigest() != sha:
            raise StoreError(f"{sha}.json is not the bytes its name says")
        return data

    def run(self, data: bytes, tick=None) -> bytes:
        """The reply to one task. tick, when given, is called with a step frame's bytes after each step (R0's side,
        then each panel member, then each answer), so that the pool can hold each step to ANSWER_SECONDS."""
        task = _decode(data, (_TASK_KEYS,))
        label, case = task["label"], task["case"]
        if label not in self.sets or type(case) is not str or _CASE_ID.fullmatch(case) is None:
            raise RecordError("a task names no set of this worker or no case id")
        done = [0]

        def step() -> None:
            done[0] += 1
            if tick is not None:
                tick(canonical({"case": case, "step": done[0]}))

        def fault(code: str, why) -> bytes:
            _log(f"score worker: {label}/{case}: {code}: {why}")
            return canonical({"case": case, "fault": code})
        try:
            pc = self._set(label).load(case)
        except (caseset.SetError, OSError) as e:
            return fault("set", e)
        record, truths = pc.record, pc.truths
        t1 = any(q["scenario"] in T1_SCENARIOS for q in record.queries)
        try:
            scorer = detscore.CaseScorer(record, truths)
        except Exception as e:                      # R0's side of our own case: ours
            return fault("scorer", e)

        def parts(answer):
            out = scores.score_parts(record, answer, truths, scenarios=T1_SCENARIOS) if t1 else []
            return out + scorer.parts(answer)
        rows: dict = {}
        try:
            none = parse_answer_file(None, record)
            rows[_R0] = _rows(case, parts(none), "reference")
            del none
        except Exception as e:
            return fault("scorer", e)
        step()
        for name, sha, size in task["panel"]:
            track = MEMBER_TRACK.get(name)
            try:
                if track is None:
                    raise PanelError("index-members", f"{name} is not a panel member")
                body = panelfmt.read_member(Path(self.sets[label]["folder"]) / caseset.SCORE / caseset.PANEL, case,
                                            name, sha, size, self.panel_owner)
                answer = parse_answer_file(body, record)
                del body
                if answer.sha256 != sha or answer.case_sha256 != pc.case_sha256:
                    raise PanelError("answer-hash", f"{case}/{name}.json: the parsed answer is not bound to the index")
                if answer.void is not None:
                    raise PanelError("answer-void", f"{case}/{name}.json: the panel's answer is void")
            except (PanelError, ValueError, OSError) as e:
                return fault("panel", e)
            try:
                rows[_PANEL + name] = _rows(case, [x for x in parts(answer) if scores.TRACK[x.scenario] == track],
                                            "model")
            except Exception as e:
                return fault("scorer", e)
            del answer
            step()
        errors = []
        for owner, sha in task["answers"]:
            try:
                body = None if sha is None else self._blob(sha)
            except (StoreError, OSError) as e:
                return fault("store", e)
            answer = parse_answer_file(body, record)
            del body
            if answer.sha256 != sha or answer.case_sha256 != pc.case_sha256:
                return fault("index", f"{owner}: the parsed answer is not the index row's")
            if answer.void is not None:
                _log(f"score worker: {label}/{case}: {owner[:20]}: void: {answer.void}")
            try:
                rows[owner] = _rows(case, parts(answer), "model")
            except Exception as e:                  # one owner's bytes: retried alone, then void
                _log(f"score worker: {label}/{case}: {owner[:20]}: scoring failed: {type(e).__name__}: {e}")
                errors.append(owner)
            del answer
            step()
        return canonical({"case": case, "rows": rows, "errors": errors})


def _worker_main() -> int:
    """The worker's loop: an init frame, then tasks until the end of input. Exits 2 on a frame it refuses."""
    fin, fout = sys.stdin.buffer, sys.stdout.buffer
    try:
        first = _read_frame(fin)
        if first is None:
            return 0
        init = _decode(first, (_INIT_KEYS,))
        worker = _Worker(init)
        while True:
            data = _read_frame(fin)
            if data is None:
                return 0
            _write_frame(fout, worker.run(data, lambda frame: _write_frame(fout, frame)))
    except (RecordError, KeyError, TypeError) as e:
        _log(f"score worker: refused a frame: {e}")
        return 2


def worker_argv(command_prefix=()) -> list:
    """The command that starts a worker on this checkout: Python isolated (-I, so no environment variable, user site
    or current folder is read) and writing no bytecode, with only this checkout put on its path."""
    code = (f"import sys; sys.path.insert(0, {str(_CHECKOUT)!r}); "
            "from invoera.weekscore import _worker_main; sys.exit(_worker_main())")
    return [*command_prefix, sys.executable, "-I", "-B", "-c", code]


# --- the pool -----------------------------------------------------------------------------------------------------

class _Proc:
    def __init__(self, argv: list, init: bytes):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True, env={},
                                  cwd="/")
        self.fd = self.p.stdout.fileno()
        os.set_blocking(self.fd, False)
        self.buf = bytearray()
        self.task = None
        self.step = 0
        self.deadline = None
        self.dead = False
        self.why = None              # "timeout" or "reply" when we ended it; else read from its exit (ended())
        try:
            _write_frame(self.p.stdin, init)
        except OSError:
            self.dead = True

    def send(self, task: tuple, data: bytes, seconds: float) -> bool:
        self.task, self.step, self.deadline, self.buf = task, 0, time.monotonic() + seconds, bytearray()
        try:
            _write_frame(self.p.stdin, data)
            return True
        except OSError:
            return False

    def read(self):
        """The whole frames read so far, in order (a list, maybe empty), or None when the worker ended or broke the
        framing (a frame over the cap is refused from its length, never read)."""
        try:
            chunk = os.read(self.fd, 1 << 20)
        except BlockingIOError:
            return []
        except OSError:
            return None
        if not chunk:
            return None
        self.buf += chunk
        frames = []
        while len(self.buf) >= FRAME.size:
            (n,) = FRAME.unpack(self.buf[:FRAME.size])
            if n > FRAME_MAX:
                self.why = "reply"
                return None
            if len(self.buf) < FRAME.size + n:
                break
            frames.append(bytes(self.buf[FRAME.size:FRAME.size + n]))
            del self.buf[:FRAME.size + n]
        return frames

    def ended(self) -> str:
        """Why a dead worker failed its task: "timeout" (no step in time) or "reply" (a frame we refused), as we
        marked it; else "signal" when it was killed by a signal (the box, OOM): a negative return code, or 128 + the
        signal's number from a shell in front of it; "exit" when it ended by itself."""
        if self.why is not None:
            return self.why
        try:
            code = self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            return "reply"               # it closed its output and went on: not the protocol
        return "signal" if code < 0 or SIGNAL_EXITS[0] <= code <= SIGNAL_EXITS[1] else "exit"

    def stop(self) -> None:
        if self.p.poll() is None:
            self.p.kill()
        try:
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait()
        self.p.stdout.close()


def _parse_reply(data: bytes, task: tuple, case_info: dict, step: int | None = None):
    """A worker's reply to task, checked whole: ("fault", code) or ("rows", {owner: rows}, errors); with step (the
    steps the task has sent), also ("step", step + 1) for the next step frame. RecordError when it is not a reply this
    module writes, or does not answer exactly this task."""
    label, case, panel, answers = task
    keys = (_REPLY_KEYS, _FAULT_KEYS) if step is None else (_REPLY_KEYS, _FAULT_KEYS, _STEP_KEYS)
    obj = _decode(data, keys)
    if obj["case"] != case:
        raise RecordError("a reply to another case")
    if "step" in obj:
        if type(obj["step"]) is not int or obj["step"] != step + 1 or obj["step"] > 1 + len(panel) + len(answers):
            raise RecordError("a step out of order")
        return ("step", obj["step"])
    if "fault" in obj:
        if obj["fault"] not in WORKER_FAULTS:
            raise RecordError("a reply with an unknown fault code")
        return ("fault", obj["fault"])
    owners = [o for o, _ in answers]
    rows, errors = obj["rows"], obj["errors"]
    if type(errors) is not list or not all(type(e) is str and e in owners for e in errors) \
            or len(set(errors)) != len(errors):
        raise RecordError("a reply's errors are not owners of its task")
    expected = {_R0, *(_PANEL + m for m, _, _ in panel), *(o for o in owners if o not in errors)}
    if type(rows) is not dict or set(rows) != expected:
        raise RecordError("a reply's rows are not exactly its task's owners")
    cases = {case: case_info}
    for owner, items in rows.items():
        miner = owner.startswith((_PACK, _CHAMPION))
        if type(items) is not list or not items:
            raise RecordError("an owner's rows are a non-empty list")
        if not miner and any(type(r) is list and len(r) == 5 and type(r[4]) is str
                             and (r[4] in ("nan", "inf", "-inf") or r[4].startswith("-")) for r in items):
            raise SettleFault("scorer", f"{label}/{case}: {owner}: a loss that is not finite and at least 0")
        keys = [_scores_row(r, cases, miner) for r in items]
        if not all(a < b for a, b in zip(keys, keys[1:])):
            raise RecordError("an owner's rows are not sorted, each once")
        if owner.startswith(_PANEL) and any(r[1] != MEMBER_TRACK[owner[len(_PANEL):]] for r in items):
            raise RecordError("a panel member's row off its track")
    return ("rows", rows, errors)


def _void_rows(r0_rows: list) -> list:
    """An owner's rows on a case it cannot be scored on: MALFORMED_FACTOR x R0 on every part, as the scorer gives a
    void answer."""
    return [[c, t, h, p, (scores.MALFORMED_FACTOR * float.fromhex(x)).hex()] for c, t, h, p, x in r0_rows]


def _solo(task) -> bool:
    """A task of one owner's answer alone: no panel member, one answer."""
    return not task[2] and len(task[3]) == 1


def _split_off(task: tuple, failed: dict, suspects: dict) -> tuple:
    """(the task as it is sent, [tasks alone]): without the owners already failed in its set (void for the whole set
    at the end), and with each suspect taken out of a shared task to be scored alone. The task is None when nothing
    is left to run in it."""
    label, case, panel, answers = task
    keep, alone = [], []
    for a in answers:
        key = (label, a[0])
        if key in failed:
            continue
        if key in suspects and not _solo(task):
            alone.append((label, case, [], [a]))
            continue
        keep.append(a)
    return (None if answers and not keep and not panel else (label, case, panel, keep)), alone


def _run_tasks(tasks: list, init: bytes, case_info: dict, *, workers: int, answer_seconds: float,
               command_prefix, voids: dict) -> dict:
    """{(label, case): {owner: rows}} for every task, through the pool (module docstring: retries and voids). voids
    is filled with {owner: {label: {case: code}}} for every case scored void by a failure (VOID_CODES)."""
    argv = worker_argv(command_prefix)
    queue = collections.deque(tasks)
    got: dict = {}                    # (label, case) -> {owner: rows}
    voided: dict = {}                 # (label, case, owner) -> code, for one case
    suspects: dict = {}               # (label, owner) -> cases of shared tasks that failed, not yet scored alone
    failed_owners: dict = {}          # (label, owner) -> the case of its first solo failure
    died: set = set()                 # (label, case, owner): a worker killed by a signal on it alone, once
    ours: set = set()                 # (label, case, owner): a task alone that failed before its answer, once
    procs: list = []
    sel = selectors.DefaultSelector()

    def start():
        try:
            proc = _Proc(argv, init)
        except OSError as e:
            raise SettleFault("worker", f"a worker could not start: {type(e).__name__}") from None
        procs.append(proc)
        sel.register(proc.fd, selectors.EVENT_READ, proc)
        return proc

    def retire(proc):
        sel.unregister(proc.fd)
        procs.remove(proc)
        proc.stop()

    def clear(label, case, owner):
        """owner's answer to case was settled alone: a shared failure on case was not that answer's."""
        pending = suspects.get((label, owner))
        if pending is not None:
            pending.discard(case)
            if not pending:
                del suspects[(label, owner)]
                _log(f"score: {label}: {owner[:20]}: cleared (its answers alone did not fail a worker)")

    def failed(task, why: str, step: int):
        label, case, panel, answers = task
        _log(f"score: {label}/{case}: a worker failed ({why}) after {step} steps")
        if not answers:
            raise SettleFault("worker", f"{label}/{case}: the worker failed on R0 and the panel: {why}")
        if _solo(task):
            owner = answers[0][0]
            if step < 1 + len(panel):      # before the owner's answer was read: R0's side, ours
                if (label, case, owner) in ours:
                    raise SettleFault("worker", f"{label}/{case}: a worker failed twice before the answer: {why}")
                ours.add((label, case, owner))
                queue.appendleft(task)                     # once more, never counted against the owner
                return
            if why == "signal":            # the box may have killed it (OOM): never the whole set for this
                if (label, case, owner) not in died:
                    died.add((label, case, owner))
                    queue.appendleft(task)                 # once more, alone
                    return
                _log(f"score: CRITICAL: {label}/{case}: {owner[:20]}: a worker was killed twice on this answer "
                     "alone: the case is void for it (worker-died)")
                voided[(label, case, owner)] = "worker-died"
                clear(label, case, owner)
                return
            failed_owners[(label, owner)] = min(case, failed_owners.get((label, owner), case))
            suspects.pop((label, owner), None)
            voided[(label, case, owner)] = "failed"
            return
        for owner, _ in answers:
            suspects.setdefault((label, owner), set()).add(case)
        queue.extendleft((label, case, [], [a]) for a in reversed(answers))   # each owner alone, first
        queue.append((label, case, panel, []))

    def prepare(task):
        sent, alone = _split_off(task, failed_owners, suspects)
        queue.extendleft(reversed(alone))
        return sent

    def merge(task, rows):
        label, case, _, _ = task
        have = got.setdefault((label, case), {})
        for owner, items in rows.items():
            if owner in have and have[owner] != items:
                raise SettleFault("scorer", f"{label}/{case}: {owner}: two tasks gave different rows")
            have[owner] = items
    try:
        for _ in range(max(1, min(workers, len(tasks)))):
            start()
        while queue or any(p.task is not None for p in procs):
            for proc in list(procs):
                if proc.dead:
                    task = proc.task
                    why, step = (proc.ended() if task is not None else None), proc.step
                    retire(proc)
                    start()
                    if task is not None:
                        failed(task, why, step)
            for proc in procs:
                while proc.task is None and queue:
                    task = prepare(queue.popleft())
                    if task is None:
                        continue
                    label, case, panel, answers = task
                    data = canonical({"label": label, "case": case, "panel": [list(m) for m in panel],
                                      "answers": [list(a) for a in answers]})
                    if not proc.send(task, data, answer_seconds):
                        proc.dead = True
            if any(p.dead for p in procs):
                continue
            busy = [p for p in procs if p.task is not None]
            if not busy:
                continue
            wait = max(0.0, min(p.deadline for p in busy) - time.monotonic())
            for key, _ in sel.select(timeout=wait):
                proc = key.data
                if proc.task is None:
                    proc.dead = True
                    _log("score: a worker wrote when nothing was asked: it is restarted")
                    continue
                frames = proc.read()
                if frames is None:
                    proc.dead = True
                    continue
                for frame in frames:
                    task = proc.task
                    if task is None:
                        proc.dead = True
                        _log("score: a worker wrote past its reply: it is restarted")
                        break
                    try:
                        reply = _parse_reply(frame, task, case_info[task[1]], proc.step)
                    except RecordError as e:
                        _log(f"score: refused a reply: {e}")
                        proc.dead, proc.why = True, "reply"
                        break
                    if reply[0] == "step":
                        proc.step, proc.deadline = reply[1], time.monotonic() + answer_seconds
                        continue
                    proc.task = None
                    if reply[0] == "fault":
                        raise SettleFault(reply[1], f"{task[0]}/{task[1]}: the worker found our data at fault")
                    _, rows, errors = reply
                    merge(task, rows)
                    label, case, panel, answers = task
                    if _solo(task):         # the worker did not fail on this owner's answer to this case
                        clear(label, case, answers[0][0])
                    for owner in errors:
                        if _solo(task):
                            voided[(label, case, owner)] = "error"
                        else:
                            queue.appendleft((label, case, [], [a for a in answers if a[0] == owner]))
                if proc.task is None and proc.buf:
                    proc.dead = True
                    _log("score: a worker wrote past its reply: it is restarted")
            now = time.monotonic()
            for proc in procs:
                if proc.task is not None and now > proc.deadline:
                    proc.dead, proc.why = True, "timeout"
    finally:
        for proc in list(procs):
            retire(proc)
        sel.close()
    cases_of: dict = {}
    for label, case, _, _ in tasks:
        cases_of.setdefault(label, []).append(case)
    for (label, owner), first in sorted(failed_owners.items()):
        _log(f"score: {label}: {owner[:20]}: its answers failed a worker alone (first on {first}): every case of "
             "the set is void for it")
        for case in cases_of[label]:
            voided[(label, case, owner)] = "failed" if case == first else "owner-failed"
    for (label, case, owner), code in sorted(voided.items()):
        have = got[(label, case)]
        have[owner] = _void_rows(have[_R0])
        voids.setdefault(owner, {}).setdefault(label, {})[case] = code
    return got


# --- the roles ----------------------------------------------------------------------------------------------------

def _owner_pack(owner) -> tuple[str, bool]:
    for prefix, champion in ((_PACK, False), (_CHAMPION, True)):
        if type(owner) is str and owner.startswith(prefix) and _HEX64.fullmatch(owner[len(prefix):]):
            return owner[len(prefix):], champion
    raise SettleFault("roles", f"{safe_text(str(owner), 80)} is not a pack: or champion: owner")


def roles_from_store(store, week: int, owners: dict, labels) -> dict:
    """What the journal says of each owner on each set. owners: {owner name (pack:<sha> or champion:<sha>): the
    journal's hotkey for it (a tested pack's hotkey; a champion's first submitter)}; labels: the confirmation sets'.

    {owner: {hotkey, status, attempts {label: [outcome...]}, kept {label: attempt or None}, answers {label: {case:
    sha}}}}. status: a run is complete only when it is done on every set. A champion goes to incomplete before
    validator-crash; a tested pack with no kept attempt on some set goes to validator-crash. (A tested pack whose
    retry our crashes cut keeps its first attempt: done.) attempts holds the role's complete attempts
    up to the one it keeps (all of them when it keeps none). A role still to run on some set is a SettleFault: the
    week is scored only after it is sealed."""
    out = {}
    for owner, hotkey in sorted(owners.items()):
        pack, champion = _owner_pack(owner)
        verdicts, attempts, kept, answers = {}, {}, {}, {}
        for label in sorted(labels):
            state = store.run_state(week, hotkey, pack, label, champion=champion)
            if state.verdict not in ("done", "incomplete", "validator-crash"):
                raise SettleFault("roles", f"{owner[:80]} on {label}: {state.verdict}, not settled")
            n = store.kept_attempt(week, hotkey, pack, label, champion=champion)
            verdicts[label] = state.verdict
            kept[label] = n
            attempts[label] = list(state.attempts[:n] if n else state.attempts)
            rows = store.kept(week, hotkey, pack, label, champion=champion)
            answers[label] = {} if rows is None else {r[3]: r[4] for r in rows}
        found = set(verdicts.values())
        if found == {"done"}:
            status = "complete"
        elif champion and "incomplete" in found:
            status = "incomplete"
        else:
            status = "validator-crash"
        out[owner] = {"hotkey": hotkey, "status": status, "attempts": attempts, "kept": kept, "answers": answers}
    return out


# --- the week -----------------------------------------------------------------------------------------------------

def _skill_parts(rows: list, r0: dict, groups: dict) -> list:
    """(group, [Part]) per case of one owner's rows, losses exact (Fraction of each float), for scores.track_skills."""
    by_case: dict = {}
    for case, track, h, part, loss in rows:
        x = scores.Part("", _SCENARIO[track], part, h, True, Fraction(float.fromhex(loss)),
                        Fraction(float.fromhex(r0[case, track, h, part])))
        by_case.setdefault(case, []).append(x)
    return [(groups[case], parts) for case, parts in sorted(by_case.items())]


def _member_skills(obj: dict) -> dict:
    """{track: [(member, skill as a Fraction)]} in panel order, from the scores object's rows."""
    groups = {c: v["group"] for c, v in obj["cases"].items()}
    r0 = {(c, t, h, p): x for c, t, h, p, x in obj["rows"][_R0]}
    out: dict = {}
    for track, names in MEMBERS:
        for name in names:
            rows = obj["rows"].get(_PANEL + name)
            if not rows:
                continue
            skill = scores.track_skills(_skill_parts(rows, r0, groups)).get(track)
            if skill is not None:
                out.setdefault(track, []).append((name, skill))
    return out


def _bars(obj: dict) -> dict:
    out = {}
    for track, found in _member_skills(obj).items():
        best = None
        for name, skill in found:
            if best is None or skill > best[1]:          # strictly better: a tie keeps the earlier member
                best = (name, skill)
        out[track] = best[0]
    return out


def bar_skills(obj: dict) -> dict:
    """{track: {member, skill_micro}} of the bars a scores object names, for the record: each bar member's skill on
    its track over every case, computed exactly from the rows and rounded once (detscore.micro)."""
    skills = {t: dict(found) for t, found in _member_skills(obj).items()}
    return {t: {"member": m, "skill_micro": detscore.micro(skills[t][m])} for t, m in sorted(obj["bars"].items())}


def score_week(*, week: int, contract_version: str, subnet_tree: str, network: str, netuid: int, sets: list, index: bytes, roles: dict,
               store, workers: int | None = None, panel_owner: int | None = None,
               answer_seconds: float = ANSWER_SECONDS, command_prefix=(), voids: dict | None = None) -> dict:
    """The scores-W.json object (format 2) of a sealed week (module docstring).

    sets: [{label, folder, manifest_sha256, panel_tree}], the week's confirmation sets: the manifest's sha-256 from
    the pool's record (never the folder), and the subnet tree that record pins for the set's panel. index:
    answers-W.json's bytes. roles: roles_from_store's. store: the answer store's folder (its files under answers/).
    voids, when given, is filled with {owner: {label: {case: code}}} for the cases void by a failure (VOID_CODES),
    for the operator's alert. Raises SettleFault for any fault of ours; returns an object weekfiles.scores_bytes
    accepts."""
    try:
        idx = read_index(index, week=week, network=network, netuid=netuid)
    except RecordError as e:
        raise SettleFault("index", f"answers-{week}.json: {e}") from None
    labels = [s["label"] for s in sets]
    if len(set(labels)) != len(labels) or not labels:
        raise SettleFault("roles", "the sets must be given once each, at least one")
    by_key: dict = {}
    for hotkey, pack, label, attempt, case, sha in idx["rows"]:
        by_key.setdefault((hotkey, pack, label, attempt), {})[case] = sha
    complete = []
    for owner, role in sorted(roles.items()):
        pack, _ = _owner_pack(owner)
        if set(role["attempts"]) != set(labels) or set(role["kept"]) != set(labels):
            raise SettleFault("roles", f"{owner[:80]}: its roles are not on exactly the week's sets")
        if role["status"] == "complete":
            for label in labels:
                found = by_key.get((role["hotkey"], pack, label, role["kept"][label]), {})
                if found != role["answers"][label]:
                    raise SettleFault("index", f"{owner[:80]} on {label}: the index is not the journal's kept rows")
            complete.append(owner)
    case_info: dict = {}
    tasks = []
    specs = {}
    for spec in sorted(sets, key=lambda s: s["label"]):
        label = spec["label"]
        try:
            opened = caseset.open_set(spec["folder"], manifest_sha256=spec["manifest_sha256"])
            if not opened.lines or opened.lines[0].panel_sha256 is None:
                raise SettleFault("panel", f"{label}: its manifest pins no panel")
            found = []
            for pc, line in zip(opened, opened.lines):
                if pc.case in case_info:
                    raise SettleFault("set", f"{pc.case} is in two sets")
                case_info[pc.case] = {"label": label, "group": pc.group}
                found.append(panelfmt.panel_case(pc.record, line.case_sha256, line.panel_sha256))
        except caseset.SetError as e:
            raise SettleFault("set", str(e)) from None
        try:
            panel = panelfmt.read_panel(Path(spec["folder"]) / caseset.SCORE / caseset.PANEL, found, week=week,
                                        tree=spec["panel_tree"], owner=panel_owner)
        except PanelError as e:
            raise SettleFault("panel", f"{label}: {e}") from None
        for owner in complete:
            pack, _ = _owner_pack(owner)
            extra = set(roles[owner]["answers"][label]) - {line.case for line in opened.lines}
            if extra:
                raise SettleFault("index", f"{owner[:80]} on {label}: answers to cases not in the set")
        for line in opened.lines:
            members = [list(m) for m in panel.cases[line.case].members]
            answers = [(o, roles[o]["answers"][label].get(line.case)) for o in complete]
            tasks.append((label, line.case, [tuple(m) for m in members], answers))
        specs[label] = {"folder": os.fspath(Path(spec["folder"]).resolve()), "manifest_sha256": spec["manifest_sha256"]}
        del panel, found, opened
    init = canonical({"blobs": os.fspath((Path(store) / "answers").resolve()), "sets": specs,
                      "panel_owner": panel_owner})
    got = _run_tasks(tasks, init, case_info, workers=workers or max(1, min(8, os.cpu_count() or 1)),
                     answer_seconds=answer_seconds, command_prefix=tuple(command_prefix),
                     voids={} if voids is None else voids)
    rows: dict = {}
    for (label, case), owners in sorted(got.items()):
        for owner, items in owners.items():
            rows.setdefault(owner, []).extend(items)
    obj = {"format": SCORES_FORMAT, "week": week, "contract_version": contract_version, "subnet_tree": subnet_tree,
           "network": network, "netuid": netuid,
           "cases": case_info, "rows": {o: sorted(r, key=lambda x: (x[0], x[1], -1 if x[2] is None else x[2], x[3]))
                                        for o, r in rows.items()},
           "runs": {o: r["status"] for o, r in roles.items()},
           "attempts": {o: r["attempts"] for o, r in roles.items()}, "bars": {}}
    obj["bars"] = _bars(obj)
    from invoera.weekfiles import scores_bytes
    try:
        scores_bytes(obj)
    except RecordError as e:
        raise SettleFault("files", f"the scores object does not pass its writer: {e}") from None
    return obj


if __name__ == "__main__":
    sys.exit(_worker_main())
