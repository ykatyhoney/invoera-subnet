"""The answer journal's start lines, its two caps and the restart (invoera.weekrecord.AnswerStore)."""
from __future__ import annotations

import itertools
import json
import os
from unittest import mock

import pytest

from invoera import weekrecord as wr

HK = "5" + "F" * 47
PACK = "a" * 64
C1, C2 = "c_0000000000000001", "c_0000000000000002"
KEY = (HK, PACK, "conf")
W = 3


def reopen(store, root):
    store.close()
    return wr.AnswerStore(root)


def state(store, champion=False):
    return store.run_state(W, *KEY, champion=champion)


def lines(root):
    return [wr._strict_json(x) for x in (root / f"answers-{W}.jsonl").read_bytes().splitlines()]


def attempt(outcome):
    return [["begin", *KEY], ["end", *KEY, 0, outcome]]


def start(n, role="tested"):
    return [["start", *KEY, n, role]]


def test_the_one_outcome_list_and_the_caps():
    assert wr.OUTCOMES == {"done", "exit", "signal", "memory", "deadline", "framing", "oversize"}
    assert wr.CRASH_CAP == 2 and wr.ATTEMPT_CAP == {False: 1, True: 2} and wr.MAX_STARTS == 4
    assert wr.TESTED_RETRY_OUTCOMES == {"deadline", "memory"} and wr.TESTED_RETRY_OUTCOMES < wr.OUTCOMES


def test_a_start_line_is_written_and_synced_before_the_attempt(tmp_path):
    store = wr.AnswerStore(tmp_path)
    assert state(store) == wr.RunState(0, 0, (), "run")
    assert store.add_start(W, *KEY) == 1
    assert lines(tmp_path) == [["start", HK, PACK, "conf", 1, "tested"]]
    store.add_pack(W, *KEY, [(C1, "1" * 64)], "exit")
    assert lines(tmp_path)[1:] == [["begin", *KEY], [*KEY, C1, "1" * 64], ["end", *KEY, 1, "exit"]]
    assert state(store) == wr.RunState(1, 0, ("exit",), "done")
    assert store.starts(W) == {KEY: 1}


# --- the verdicts, role by role ------------------------------------------------------------------------------------

def test_a_tested_pack_crash_then_solo_then_closed(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store = reopen(store, tmp_path)                          # the validator died after go
    assert state(store) == wr.RunState(1, 1, (), "solo")
    assert store.add_start(W, *KEY) == 2
    store = reopen(store, tmp_path)                          # and died again in the solo run
    assert state(store) == wr.RunState(2, 2, (), "validator-crash")
    with pytest.raises(wr.RunClosed) as e:
        store.add_start(W, *KEY)
    assert e.value.verdict == "validator-crash"
    assert store.kept(W, *KEY) is None


@pytest.mark.parametrize("fault", ["exit", "signal", "framing", "oversize"])
def test_a_tested_pack_fault_is_its_attempt_and_never_rerun(tmp_path, fault):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [(C1, "1" * 64)], fault)
    assert state(store).verdict == "done" and store.kept(W, *KEY) == [(*KEY, C1, "1" * 64)]
    with pytest.raises(wr.PackComplete):
        store.add_start(W, *KEY)


def test_a_crash_then_an_attempt_is_done_and_the_crash_is_never_the_packs(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store = reopen(store, tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [(C1, "1" * 64)])
    assert state(store) == wr.RunState(2, 1, ("done",), "done")


def test_a_champion_fault_is_retried_alone_and_the_retry_is_kept(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY, champion=True)
    store.add_pack(W, *KEY, [(C1, "1" * 64)], "exit")
    assert state(store, True) == wr.RunState(1, 0, ("exit",), "solo")
    assert store.add_start(W, *KEY, champion=True) == 2
    store.add_pack(W, *KEY, [(C1, "2" * 64), (C2, "3" * 64)])
    assert state(store, True).verdict == "done"
    assert store.kept(W, *KEY, champion=True) == [(*KEY, C1, "2" * 64), (*KEY, C2, "3" * 64)]


def test_two_faulted_champion_attempts_are_incomplete(tmp_path):
    store = wr.AnswerStore(tmp_path)
    for _ in range(2):
        store.add_start(W, *KEY, champion=True)
        store.add_pack(W, *KEY, [], "memory")
    assert state(store, True) == wr.RunState(2, 0, ("memory", "memory"), "incomplete")
    with pytest.raises(wr.RunClosed) as e:
        store.add_start(W, *KEY, champion=True)
    assert e.value.verdict == "incomplete" and store.kept(W, *KEY, champion=True) is None


def test_one_crash_and_one_fault_on_a_champion_still_leave_its_solo_retry(tmp_path):
    """The caps are counted apart: a crash does not use up the champion's retry, nor a fault a crash."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY, champion=True)
    store = reopen(store, tmp_path)                                         # crash 1
    store.add_start(W, *KEY, champion=True)
    store.add_pack(W, *KEY, [], "signal")                                   # attempt 1, faulted
    assert state(store, True) == wr.RunState(2, 1, ("signal",), "solo")
    assert store.add_start(W, *KEY, champion=True) == 3
    store.add_pack(W, *KEY, [(C1, "1" * 64)])
    assert state(store, True) == wr.RunState(3, 1, ("signal", "done"), "done")


def test_a_champion_fault_then_two_crashes_is_closed_by_our_crash_never_refused(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY, champion=True)
    store.add_pack(W, *KEY, [], "exit")
    for _ in range(2):
        store.add_start(W, *KEY, champion=True)
        store = reopen(store, tmp_path)
    assert state(store, True) == wr.RunState(3, 2, ("exit",), "validator-crash")


def test_a_pack_in_both_roles_takes_its_tested_answers_from_its_first_attempt(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY, champion=True)
    store.add_pack(W, *KEY, [(C1, "1" * 64)], "exit")
    store.add_start(W, *KEY, champion=True)
    store.add_pack(W, *KEY, [(C1, "2" * 64)])
    assert store.kept(W, *KEY) == [(*KEY, C1, "1" * 64)]
    assert store.kept(W, *KEY, champion=True) == [(*KEY, C1, "2" * 64)]
    assert state(store).verdict == "done" and state(store, True).verdict == "done"


# --- the tested retry on deadline or memory (TESTED_RETRY_OUTCOMES), and the rule without it -----------------------

@pytest.fixture
def retry_on():
    with mock.patch.object(wr, "TESTED_RETRY_OUTCOMES", frozenset({"deadline", "memory"})):
        yield


@pytest.mark.parametrize("first", ["deadline", "memory"])
def test_with_the_retry_a_tested_deadline_or_memory_fault_runs_once_more_alone(tmp_path, retry_on, first):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [(C1, "1" * 64)], first)
    assert state(store) == wr.RunState(1, 0, (first,), "solo") and store.kept(W, *KEY) is None
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [(C1, "2" * 64)], "exit")
    assert state(store).verdict == "done" and store.kept(W, *KEY) == [(*KEY, C1, "2" * 64)]
    with pytest.raises(wr.PackComplete):
        store.add_start(W, *KEY)


def test_with_the_retry_other_faults_are_still_one_attempt(tmp_path, retry_on):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [], "exit")
    assert state(store).verdict == "done"


@pytest.mark.parametrize("first", sorted(wr.TESTED_RETRY_OUTCOMES))
def test_with_the_retry_our_crashes_in_it_leave_the_first_attempt_standing(tmp_path, retry_on, first):
    """A fault that may be our machine's, then two crashes of ours in its retry: the first attempt stands and is
    scored, as if no retry had been run; the two crashes stay counted as ours."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [(C1, "1" * 64)], first)
    for _ in range(2):
        store.add_start(W, *KEY)
        store = reopen(store, tmp_path)
    assert state(store) == wr.RunState(3, 2, (first,), "done")
    assert store.kept(W, *KEY) == [(*KEY, C1, "1" * 64)] and store.kept_attempt(W, *KEY) == 1
    with pytest.raises(wr.PackComplete):
        store.add_start(W, *KEY)
    store.seal(W, network="finney", netuid=123)
    assert json.loads((tmp_path / f"answers-{W}.json").read_bytes())["rows"] == [[*KEY, 1, C1, "1" * 64]]


def test_a_tested_pack_with_no_attempt_to_keep_still_closes_as_a_validator_crash(tmp_path, retry_on):
    store = wr.AnswerStore(tmp_path)
    for _ in range(2):
        store.add_start(W, *KEY)
        store = reopen(store, tmp_path)
    assert state(store) == wr.RunState(2, 2, (), "validator-crash") and store.kept_attempt(W, *KEY) is None


@pytest.mark.parametrize("first", sorted(wr.TESTED_RETRY_OUTCOMES))
def test_the_hotkey_whose_retry_our_crashes_cut_earns_from_its_first_attempt(tmp_path, first):
    """The vector week's hotkey J (zero `validator-crash` when its run had no attempt to keep): here its first attempt
    ended on a deadline or memory fault and our crashes cut the retry. The journal keeps the first attempt, so its run
    is complete, its rows are those of the first attempt, and pay needs no change: J earns as A does."""
    from tests.test_weekpay import HK, MODEL, rows, settle, sha, week_files, world, T2_ONLY
    store = wr.AnswerStore(tmp_path / "state")
    key = (HK["J"], sha("pack-J"), "confirm-a")
    store.add_start(W, *key)
    store.add_pack(W, *key, [(C1, "1" * 64)], first)
    for _ in range(2):
        store.add_start(W, *key)
        store = reopen(store, tmp_path / "state")
    verdict = store.run_state(W, *key).verdict
    status = {"done": "complete", "validator-crash": "validator-crash"}[verdict]
    close, tested, scores = week_files()
    scores["runs"]["pack:" + sha("pack-J")] = status
    scores["rows"]["pack:" + sha("pack-J")] = rows(MODEL)
    r = settle(world(tmp_path, **T2_ONLY), (close, tested, scores))
    assert status == "complete" and r.hotkeys[HK["J"]]["zero"] is None
    assert r.hotkeys[HK["J"]]["earned"] == r.hotkeys[HK["A"]]["earned"] == {"T2": "751/1875"}


def test_without_the_retry_a_tested_deadline_fault_is_its_attempt(tmp_path):
    with mock.patch.object(wr, "TESTED_RETRY_OUTCOMES", frozenset()):
        _deadline_is_done(tmp_path)


def test_the_shipped_retry_is_on(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [], "memory")
    assert state(store).verdict == "solo"


def _deadline_is_done(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [], "deadline")
    assert state(store).verdict == "done" and store.kept(W, *KEY) == []


# --- every sequence: the bound, the caps apart, and a restart that changes nothing ---------------------------------

EVENTS = ("crash", "done", "exit", "deadline")


@pytest.mark.parametrize("champion", [False, True])
@pytest.mark.parametrize("retry", [frozenset(), frozenset({"deadline", "memory"})])
def test_every_sequence_closes_within_the_caps_and_a_restart_after_each_write_reads_the_same(tmp_path, champion,
                                                                                              retry):
    """Every sequence of runs closes within 3 starts (the caps' sum, 4, is the reader's bound), the two counts stay
    within their caps, and the store read back from disk after each write gives the same state as the live one."""
    with mock.patch.object(wr, "TESTED_RETRY_OUTCOMES", retry), mock.patch.object(wr.os, "fsync", lambda fd: None):
        for n, seq in enumerate(itertools.product(EVENTS, repeat=4)):
            root = tmp_path / str(n)
            store = wr.AnswerStore(root)
            for event in seq:
                before = state(store, champion)
                if before.verdict not in ("run", "solo"):
                    break
                store.add_start(W, *KEY, champion=champion)
                live = state(store, champion)
                store = reopen(store, root)
                assert state(store, champion) == live                       # the start, read back after a restart
                if event != "crash":
                    store.add_pack(W, *KEY, [(C1, str(len(live.attempts) + 1) * 64)], event)
                    live = state(store, champion)
                    store = reopen(store, root)
                    assert state(store, champion) == live                   # the attempt, read back
            final = state(store, champion)
            assert final.verdict in ("done", "incomplete", "validator-crash")
            assert final.starts <= 3 < wr.MAX_STARTS and final.crashes <= wr.CRASH_CAP
            assert len(final.attempts) <= wr.ATTEMPT_CAP[champion] + (not champion and bool(retry))
            at = store.kept_attempt(W, *KEY, champion=champion)
            assert (at is None) == (final.verdict != "done")
            assert (at is None) == (store.kept(W, *KEY, champion=champion) is None)
            store.seal(W, network="finney", netuid=123)
            sealed = {r[3] for r in json.loads((root / f"answers-{W}.json").read_bytes())["rows"]}
            assert at is None or at in sealed                               # the index holds the kept attempt
            if not champion:                                                # and, for a tested key, only it
                assert sealed <= {at}
            store.close()


# --- a crash at every write ----------------------------------------------------------------------------------------

class Crash(BaseException):
    pass


def crash_after(k: int):
    """os.write that writes only the first k bytes it is given in all, then dies; os.fsync dies too."""
    real, budget = os.write, [k]

    def write(fd, data):
        if budget[0] <= 0:
            raise Crash
        n = real(fd, bytes(data[:budget[0]]))
        budget[0] -= n
        return n

    def fsync(fd):
        raise Crash
    return write, fsync


def run_with_crash(call, k):
    write, fsync = crash_after(k)
    with mock.patch.object(wr.os, "write", write), mock.patch.object(wr.os, "fsync", fsync):
        try:
            call()
        except Crash:
            return True
    return False


@pytest.mark.parametrize("champion", [False, True])
def test_a_crash_at_any_byte_of_a_start_line_leaves_a_journal_the_next_run_reads(tmp_path, champion):
    size = len(wr.canonical(["start", *KEY, 1, wr.ROLES[champion]]))
    for k in range(size + 1):
        root = tmp_path / f"s{k}"
        store = wr.AnswerStore(root)
        assert run_with_crash(lambda: store.add_start(W, *KEY, champion=champion), k)
        store = reopen(store, root)
        got = state(store, champion)
        if k < size:
            assert got == wr.RunState(0, 0, (), "run")                      # no whole start: never handed over
        else:
            assert got == wr.RunState(1, 1, (), "solo")                     # a whole start, unsynced: a crash
        n = store.add_start(W, *KEY, champion=champion)
        store.add_pack(W, *KEY, [(C1, "1" * 64)])
        assert n == got.starts + 1 and state(store, champion).verdict == "done"
        assert reopen(store, root).kept(W, *KEY, champion=champion) == [(*KEY, C1, "1" * 64)]


@pytest.mark.parametrize("champion", [False, True])
def test_a_crash_at_any_byte_of_an_attempt_leaves_a_journal_the_next_run_reads(tmp_path, champion):
    answers = [(C1, "1" * 64), (C2, "2" * 64)]
    size = len(wr.canonical(["begin", *KEY]) + wr.canonical([*KEY, C1, "1" * 64])
               + wr.canonical([*KEY, C2, "2" * 64]) + wr.canonical(["end", *KEY, 2, "done"]))
    for k in range(size + 1):
        root = tmp_path / f"a{k}"
        store = wr.AnswerStore(root)
        store.add_start(W, *KEY, champion=champion)
        assert run_with_crash(lambda: store.add_pack(W, *KEY, answers), k)
        store = reopen(store, root)
        got = state(store, champion)
        if k < size:
            assert got == wr.RunState(1, 1, (), "solo")                     # the attempt is lost: our crash
            assert store.add_start(W, *KEY, champion=champion) == 2         # the torn tail is trimmed first
            store.add_pack(W, *KEY, answers)
            assert state(store, champion) == wr.RunState(2, 1, ("done",), "done")
        else:
            assert got == wr.RunState(1, 0, ("done",), "done")
        assert reopen(store, root).kept(W, *KEY, champion=champion) == [(*KEY, C1, "1" * 64), (*KEY, C2, "2" * 64)]


def test_a_crash_while_trimming_a_torn_tail_leaves_the_journal_readable(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    with open(tmp_path / f"answers-{W}.jsonl", "ab") as f:
        f.write(b'["begin","' + HK.encode())                                # a torn line
    store = reopen(store, tmp_path)

    def die(fd):
        raise Crash
    with mock.patch.object(wr.os, "fsync", die):
        with pytest.raises(Crash):
            store.add_pack(W, *KEY, [(C1, "1" * 64)])
    store = reopen(store, tmp_path)                                         # the tail is cut, nothing was appended
    assert (tmp_path / f"answers-{W}.jsonl").read_bytes() == wr.canonical(["start", *KEY, 1, "tested"])
    assert state(store) == wr.RunState(1, 1, (), "solo")
    assert store.add_start(W, *KEY) == 2


# --- the reader ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("items,message", [
    ([["start", *KEY, 1, "tested"], ["start", *KEY, 3, "tested"]], "wrong number"),
    ([["start", *KEY, 2, "tested"]], "wrong number"),
    ([["start", *KEY, 1, "tested"], ["start", *KEY, 5, "tested"]], "wrong number"),
    ([["start", *KEY, True, "tested"]], "wrong number"),
    ([["begin", *KEY], ["end", *KEY, 0, "done"]], "without its start"),
    (start(1) + attempt("done") + attempt("done"), "without its start"),
    ([["start", *KEY, 1, "tested"], ["begin", *KEY], ["end", *KEY, 0, "crash"]], "unknown outcome"),
    (start(1) + [["begin", *KEY], [*KEY, C1, "1" * 64]] + start(2) + [["end", *KEY, 1, "done"]],
     "without its begin"),                                                  # a start closed the open attempt
    (start(1) + [["begin", *KEY], ["end", *KEY, 0]], "SS58"),                  # the old end line: not a line
    ([["start", *KEY, 1]], "SS58"),                                            # the old start line: not a line
])
def test_a_changed_journal_is_refused(tmp_path, items, message):
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in items))
    with pytest.raises(wr.RecordError, match=message):
        wr.AnswerStore(tmp_path).run_state(W, *KEY)


CAP_BREAKS = {
    "three-crashes": (start(1) + start(2) + start(3), "validator-crash"),
    "three-crashes-champion": (start(1, "champion") + start(2, "champion") + start(3, "champion"),
                               "validator-crash"),
    "tested-exit-then-a-second-attempt": (start(1) + attempt("exit") + start(2), "done"),
    "tested-retry-then-a-third": (start(1) + attempt("deadline") + start(2) + attempt("memory") + start(3), "done"),
    "tested-retry-cut-by-two-crashes": (start(1) + attempt("deadline") + start(2) + start(3) + start(4), "done"),
    "champion-two-faults-then-a-third": (start(1, "champion") + attempt("exit") + start(2, "champion")
                                         + attempt("signal") + start(3, "champion"), "incomplete"),
    "champion-done-then-again": (start(1, "champion") + attempt("done") + start(2, "champion"), "done"),
    "champion-crash-fault-crash-then-again": (start(1, "champion") + start(2, "champion") + attempt("exit")
                                              + start(3, "champion") + start(4, "champion"), "validator-crash"),
}


@pytest.mark.parametrize("name", sorted(CAP_BREAKS))
def test_a_journal_inside_n_4_that_breaks_one_cap_is_refused(tmp_path, name):
    """n <= 4 alone does not bound a run: each start line is read only where its role's verdict allowed a run, so
    the crash cap and the role's attempt cap each hold on their own."""
    items, verdict = CAP_BREAKS[name]
    assert max(x[4] for x in items if x[0] == "start") <= wr.MAX_STARTS
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in items))
    with pytest.raises(wr.RecordError, match=rf"caps closed the run \({verdict}\)"):
        wr.AnswerStore(tmp_path).run_state(W, *KEY)
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in items[:-1]))
    role = items[-1][5] == "champion"
    assert wr.AnswerStore(tmp_path).run_state(W, *KEY, champion=role).verdict == verdict   # the writer agrees


def test_every_start_of_a_key_names_its_one_role(tmp_path):
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in start(1) + attempt("exit")
                                                            + start(2, "champion")))
    with pytest.raises(wr.RecordError, match="one role"):
        wr.AnswerStore(tmp_path).run_state(W, *KEY)
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in start(1, "both")))
    with pytest.raises(wr.RecordError, match="one role"):
        wr.AnswerStore(tmp_path).run_state(W, *KEY)
    other = tmp_path / "other"
    store = wr.AnswerStore(other)
    store.add_start(W, *KEY)
    store.add_pack(W, *KEY, [], "deadline")
    before = (other / f"answers-{W}.jsonl").read_bytes()
    with pytest.raises(wr.RecordError, match="one role"):
        store.add_start(W, *KEY, champion=True)
    assert (other / f"answers-{W}.jsonl").read_bytes() == before                # refused before anything is written


def test_a_start_line_ends_an_attempt_left_open(tmp_path):
    (tmp_path / f"answers-{W}.jsonl").write_bytes(b"".join(wr.canonical(x) for x in [
        *start(1), ["begin", *KEY], [*KEY, C1, "1" * 64], *start(2), ["begin", *KEY],
        ["end", *KEY, 0, "done"]]))
    store = wr.AnswerStore(tmp_path)
    assert state(store) == wr.RunState(2, 1, ("done",), "done") and store.kept(W, *KEY) == []


def test_an_outcome_must_be_of_the_list_and_the_role_a_bool(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(W, *KEY)
    with pytest.raises(wr.RecordError, match="outcome"):
        store.add_pack(W, *KEY, [], "crash")
    with pytest.raises(wr.RecordError, match="champion"):
        store.run_state(W, *KEY, champion=1)
    with pytest.raises(wr.RecordError, match="champion"):
        store.kept(W, *KEY, champion="yes")
