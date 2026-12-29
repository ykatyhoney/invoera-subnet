"""The week's record, the answer store and index, the scores file, the lock, the disk check and the closing block
(invoera.weekrecord)."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from unittest import mock

from invoera import detscore, weekrecord as wr
from invoera.answers import LIMITS, answer_cap
from invoera.schema import load_case

ROOT = Path(__file__).resolve().parents[1]
HOTKEY = "5" + "F" * 47
HOTKEY2 = "5" + "G" * 47
PACK = "a" * 64
TREE = "0123456789abcdef0123456789abcdef01234567"
NET = {"network": "finney", "netuid": 123}   # the network and subnet the week ran on (contract.subnet())
SET_CONF = {"label": "conf", "manifest_sha256": "c" * 64, "panel_answers_sha256": "e" * 64}
SET_EXAM = {"label": "exam", "manifest_sha256": "d" * 64, "panel_answers_sha256": "f" * 64}


def record(**change) -> dict:
    base = {"format": wr.RECORD_FORMAT, "week": 12, "settled": True, "contract_version": "2.0",
            "subnet_tree": "0123456789abcdef0123456789abcdef01234567", "validator_image": "invoera-validator:0.2.4",
            "platform": detscore.platform_record(), "closing_block": {"number": 5000, "hash": "0x" + "b" * 64},
            "metagraph_block": 4990, "sets": [SET_CONF, SET_EXAM],
            "answers_sha256": "e" * 64, "scores_sha256": "f" * 64}
    base.update(change)
    return base


# write_once

def test_write_once_writes_then_accepts_the_same_bytes_and_refuses_others(tmp_path):
    wr.write_once(tmp_path, "week-1.json", b"one\n")
    wr.write_once(tmp_path, "week-1.json", b"one\n")
    with pytest.raises(wr.RecordConflict):
        wr.write_once(tmp_path, "week-1.json", b"two\n")
    with pytest.raises(wr.RecordConflict):
        wr.write_once(tmp_path, "week-1.json", b"one\nmore")
    assert (tmp_path / "week-1.json").read_bytes() == b"one\n"
    assert sorted(os.listdir(tmp_path)) == ["week-1.json"]


def test_write_once_never_follows_a_link_at_the_final_name(tmp_path):
    target = tmp_path / "elsewhere"
    target.write_bytes(b"one\n")
    (tmp_path / "week-1.json").symlink_to(target)
    with pytest.raises(wr.RecordConflict):
        wr.write_once(tmp_path, "week-1.json", b"one\n")
    assert target.read_bytes() == b"one\n"


def test_write_once_refuses_a_name_that_is_a_path(tmp_path):
    for name in ("../x", "a/b", ".hidden", ""):
        with pytest.raises(wr.RecordError):
            wr.write_once(tmp_path, name, b"x")


def test_write_once_syncs_the_file_before_linking_and_the_folder_after(tmp_path, monkeypatch):
    import stat as st
    events = []
    real_fsync, real_link, real_unlink = os.fsync, os.link, os.unlink

    def fsync(fd):
        events.append("fsync folder" if st.S_ISDIR(os.fstat(fd).st_mode) else "fsync file")
        real_fsync(fd)

    def link(*a, **k):
        events.append("link")
        real_link(*a, **k)

    def unlink(*a, **k):
        events.append("unlink")
        real_unlink(*a, **k)
    monkeypatch.setattr(wr.os, "fsync", fsync)
    monkeypatch.setattr(wr.os, "link", link)
    monkeypatch.setattr(wr.os, "unlink", unlink)
    wr.write_once(tmp_path, "week-3.json", b"x\n")
    assert events == ["fsync file", "link", "fsync folder", "unlink", "fsync folder"]


CRASH = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {root!r})
    from invoera import weekrecord
    STEP = {step}
    count = [0]
    def killer(real):
        def call(*a, **k):
            count[0] += 1
            if count[0] == STEP:
                os._exit(9)                 # killed here, nothing flushed or cleaned
            return real(*a, **k)
        return call
    for name in ("open", "write", "fsync", "link", "unlink", "close", "listdir"):
        setattr(os, name, killer(getattr(os, name)))
    weekrecord.write_once({folder!r}, "week-7.json", {data!r})
    print("finished", count[0])
""")


def test_a_kill_at_any_step_leaves_no_record_or_a_whole_one(tmp_path):
    data = json.dumps({"week": 7, "pad": "x" * 100_000}).encode() + b"\n"
    steps = 0
    for step in range(1, 40):
        folder = tmp_path / f"s{step}"
        folder.mkdir()
        out = subprocess.run([sys.executable, "-c", CRASH.format(root=str(ROOT), step=step, folder=str(folder),
                                                                 data=data)], capture_output=True, text=True)
        final = folder / "week-7.json"
        if out.returncode == 0:
            steps = step - 1
            assert final.read_bytes() == data
            break
        assert out.returncode == 9, out.stderr
        assert not final.exists() or final.read_bytes() == data
        wr.write_once(folder, "week-7.json", data)          # the rerun completes it
        assert final.read_bytes() == data
        assert os.listdir(folder) == ["week-7.json"]       # no temporary file left
    assert steps >= 8                                    # open, write, fsync, close, link, fsync, unlink, fsync


# The answer store and the index

def test_store_puts_by_hash_and_reads_back_checked(tmp_path):
    store = wr.AnswerStore(tmp_path)
    sha = store.put(b'{"format":"cwm-answer/1"}')
    assert sha == hashlib.sha256(b'{"format":"cwm-answer/1"}').hexdigest()
    assert store.put(b'{"format":"cwm-answer/1"}') == sha
    assert store.get(sha) == b'{"format":"cwm-answer/1"}'
    assert os.listdir(tmp_path / "answers") == [f"{sha}.json"]


def test_store_refuses_a_changed_linked_missing_or_oversized_file(tmp_path):
    store = wr.AnswerStore(tmp_path)
    sha = store.put(b"original")
    blob = tmp_path / "answers" / f"{sha}.json"
    os.chmod(blob, 0o600)
    blob.write_bytes(b"changed!")
    with pytest.raises(wr.StoreError, match="not the bytes"):
        store.get(sha)
    blob.unlink()
    with pytest.raises(wr.StoreError, match="missing"):
        store.get(sha)
    other = tmp_path / "other"
    other.write_bytes(b"original")
    blob.symlink_to(other)
    with pytest.raises(wr.StoreError, match="cannot be opened"):
        store.get(sha)
    for bad in ("../x", "A" * 64, sha[:63], 5):
        with pytest.raises(wr.StoreError):
            store.get(bad)
    with pytest.raises(wr.StoreError):
        store.put(b"x" * (LIMITS["answer_max_bytes"] + 1))
    blob.unlink()
    os.mkfifo(blob)
    with pytest.raises(wr.StoreError, match="not a plain file"):
        store.get(sha)
    blob.unlink()
    blob.mkdir()
    with pytest.raises(wr.StoreError, match="not a plain file"):
        store.get(sha)
    blob.rmdir()
    big = b"x" * (LIMITS["answer_max_bytes"] + 1)
    name = tmp_path / "answers" / f"{hashlib.sha256(big).hexdigest()}.json"
    name.write_bytes(big)
    with pytest.raises(wr.StoreError, match="more than"):
        store.get(hashlib.sha256(big).hexdigest())


C1, C2, C3 = "c_0000000000000001", "c_0000000000000002", "c_00000000000000ff"


def journal(tmp_path, week):
    return (tmp_path / f"answers-{week}.jsonl").read_bytes()


def index_rows(tmp_path, week):
    return wr.read_index((tmp_path / f"answers-{week}.json").read_bytes(), week=week, **NET)["rows"]


def test_the_index_is_sorted_and_sealed_once(tmp_path):
    store = wr.AnswerStore(tmp_path)
    a, b = store.put(b"answer a"), store.put(b"answer b")
    store.add_start(3, HOTKEY2, PACK, "conf")
    store.add_pack(3, HOTKEY2, PACK, "conf", [(C3, a)])
    store.add_start(3, HOTKEY, PACK, "conf")
    store.add_pack(3, HOTKEY, PACK, "conf", [(C1, b), (C2, a)])
    store.add_start(3, HOTKEY, PACK, "exam")
    store.add_pack(3, HOTKEY, PACK, "exam", [])                  # a runner that answered nothing is a complete pack
    sha = store.seal(3, **NET)
    data = (tmp_path / "answers-3.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    assert index_rows(tmp_path, 3) == [[HOTKEY, PACK, "conf", 1, C1, b], [HOTKEY, PACK, "conf", 1, C2, a],
                                       [HOTKEY2, PACK, "conf", 1, C3, a]]
    assert store.seal(3, **NET) == sha



def test_seal_writes_the_network_and_netuid_it_is_given(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(3, HOTKEY, PACK, "conf")
    store.add_pack(3, HOTKEY, PACK, "conf", [(C1, store.put(b"answer"))])
    store.seal(3, network="test", netuid=7)
    data = (tmp_path / "answers-3.json").read_bytes()
    index = wr.read_index(data, week=3, network="test", netuid=7)
    assert (index["network"], index["netuid"]) == ("test", 7)
    with pytest.raises(wr.RecordError, match="the index is for network test, not finney"):
        wr.read_index(data, week=3, **NET)

def test_a_complete_pack_is_refused_and_a_new_store_knows_it(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(5, HOTKEY, PACK, "conf")
    store.add_pack(5, HOTKEY, PACK, "conf", [(C1, "1" * 64)])
    with pytest.raises(wr.PackComplete):
        store.add_start(5, HOTKEY, PACK, "conf")
    with pytest.raises(wr.PackComplete):
        store.add_pack(5, HOTKEY, PACK, "conf", [(C1, "2" * 64)])
    del store
    again = wr.AnswerStore(tmp_path)                            # after a restart
    assert again.is_complete(5, HOTKEY, PACK, "conf") and not again.is_complete(5, HOTKEY, PACK, "exam")
    with pytest.raises(wr.PackComplete):
        again.add_start(5, HOTKEY, PACK, "conf")
    with pytest.raises(wr.PackComplete):
        again.add_pack(5, HOTKEY, PACK, "conf", [(C1, "2" * 64)])
    with pytest.raises(wr.StoreError, match="add_start comes first"):
        again.add_pack(5, HOTKEY2, PACK, "conf", [(C1, "2" * 64)])
    again.add_start(5, HOTKEY, PACK, "exam")
    again.add_pack(5, HOTKEY, PACK, "exam", [(C1, "2" * 64)])   # another set of the same pack is another attempt


def test_a_pack_cut_by_a_crash_is_dropped_by_rule_and_its_rerun_counts(tmp_path):
    """One whole row and one torn row of a pack, then the pack again with other answers: the rerun is sealed."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(4, HOTKEY2, PACK, "conf")
    store.add_pack(4, HOTKEY2, PACK, "conf", [(C3, "9" * 64)])
    with open(tmp_path / "answers-4.jsonl", "ab") as f:          # the crash: begin, one row, half a row, no end
        f.write(wr.canonical(["begin", HOTKEY, PACK, "conf"]) + wr.canonical([HOTKEY, PACK, "conf", C1, "1" * 64])
                + b'["' + HOTKEY.encode() + b'","' + PACK[:10].encode())
    del store
    store = wr.AnswerStore(tmp_path)
    assert not store.is_complete(4, HOTKEY, PACK, "conf")
    store.add_start(4, HOTKEY, PACK, "conf")
    store.add_pack(4, HOTKEY, PACK, "conf", [(C1, "2" * 64), (C2, "3" * 64)])
    assert journal(tmp_path, 4).count(b"\n") == 4 + 2 + 5         # the torn half line was trimmed
    store.seal(4, **NET)
    assert index_rows(tmp_path, 4) == [[HOTKEY, PACK, "conf", 1, C1, "2" * 64],
                                       [HOTKEY, PACK, "conf", 1, C2, "3" * 64],
                                       [HOTKEY2, PACK, "conf", 1, C3, "9" * 64]]


def test_an_attempt_without_its_end_line_is_dropped(tmp_path):
    store = wr.AnswerStore(tmp_path)
    with open(tmp_path / "answers-6.jsonl", "ab") as f:
        f.write(wr.canonical(["begin", HOTKEY, PACK, "exam"]) + wr.canonical([HOTKEY, PACK, "exam", C1, "1" * 64]))
    store.add_start(6, HOTKEY2, PACK, "conf")
    store.add_pack(6, HOTKEY2, PACK, "conf", [(C2, "2" * 64)])
    store.seal(6, **NET)
    assert index_rows(tmp_path, 6) == [[HOTKEY2, PACK, "conf", 1, C2, "2" * 64]]


@pytest.mark.parametrize("count", [0, 2, "1", True])
def test_a_whole_end_line_with_the_wrong_count_is_a_changed_journal(tmp_path, count):
    with open(tmp_path / "answers-6.jsonl", "ab") as f:
        f.write(wr.canonical(["begin", HOTKEY, PACK, "conf"]) + wr.canonical([HOTKEY, PACK, "conf", C1, "1" * 64])
                + wr.canonical(["end", HOTKEY, PACK, "conf", count, "done"]))
    with pytest.raises(wr.RecordError, match="wrong count"):
        wr.AnswerStore(tmp_path).seal(6, **NET)


def test_seal_indexes_the_attempts_the_roles_keep(tmp_path):
    """A champion's faulted attempt and its retry: the champion keeps the retry and the pack, if also tested, its
    first attempt, so the index holds both, each with its number. A second attempt after one that ended done is never
    written, and a journal that holds one is refused."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(7, HOTKEY, PACK, "conf", champion=True)
    store.add_pack(7, HOTKEY, PACK, "conf", [(C1, "1" * 64)], "exit")
    store.add_start(7, HOTKEY, PACK, "conf", champion=True)
    store.add_pack(7, HOTKEY, PACK, "conf", [(C1, "2" * 64)])
    store.seal(7, **NET)
    assert index_rows(tmp_path, 7) == [[HOTKEY, PACK, "conf", 1, C1, "1" * 64],
                                       [HOTKEY, PACK, "conf", 2, C1, "2" * 64]]
    with open(tmp_path / "answers-7.jsonl", "ab") as f:
        f.write(wr.canonical(["start", HOTKEY, PACK, "conf", 3, "champion"])
                + wr.canonical(["begin", HOTKEY, PACK, "conf"])
                + wr.canonical(["end", HOTKEY, PACK, "conf", 0, "done"]))
    store.close()
    with pytest.raises(wr.RecordError, match="caps closed the run"):
        wr.AnswerStore(tmp_path).seal(7, **NET)                                # read again from disk


def test_seal_indexes_a_tested_packs_retry_and_never_the_attempt_it_replaced(tmp_path):
    """The tested retry after a deadline fault is the attempt that is scored, so it is the one the index commits to;
    a retry cut by our crashes leaves the first attempt, which is then the one scored and indexed."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(8, HOTKEY, PACK, "conf")
    store.add_pack(8, HOTKEY, PACK, "conf", [(C1, "1" * 64)], "deadline")
    store.add_start(8, HOTKEY, PACK, "conf")
    store.add_pack(8, HOTKEY, PACK, "conf", [(C1, "2" * 64), (C2, "3" * 64)], "exit")
    store.add_start(8, HOTKEY2, PACK, "conf")
    store.add_pack(8, HOTKEY2, PACK, "conf", [(C1, "4" * 64)], "memory")
    for _ in range(2):
        store.add_start(8, HOTKEY2, PACK, "conf")
        store.close()
        store = wr.AnswerStore(tmp_path)
    assert store.kept(8, HOTKEY, PACK, "conf") == [(HOTKEY, PACK, "conf", C1, "2" * 64),
                                                    (HOTKEY, PACK, "conf", C2, "3" * 64)]
    store.seal(8, **NET)
    assert index_rows(tmp_path, 8) == [[HOTKEY, PACK, "conf", 2, C1, "2" * 64],
                                       [HOTKEY, PACK, "conf", 2, C2, "3" * 64],
                                       [HOTKEY2, PACK, "conf", 1, C1, "4" * 64]]
    assert store.kept(8, HOTKEY2, PACK, "conf") == [(HOTKEY2, PACK, "conf", C1, "4" * 64)]


def test_kept_reads_the_journal_once_until_the_next_append(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(9, HOTKEY, PACK, "conf")
    store.add_pack(9, HOTKEY, PACK, "conf", [(C1, "1" * 64)])
    with mock.patch.object(wr, "_read_journal", wraps=wr._read_journal) as spy:
        for _ in range(5):
            store.kept(9, HOTKEY, PACK, "conf")
        store.seal(9, **NET)
        assert spy.call_count == 1
        store.add_start(9, HOTKEY, PACK, "exam")
        store.add_pack(9, HOTKEY, PACK, "exam", [(C2, "2" * 64)])
        assert store.kept(9, HOTKEY, PACK, "exam") == [(HOTKEY, PACK, "exam", C2, "2" * 64)]   # read again
        assert spy.call_count == 2


@pytest.mark.parametrize("lines", [
    [[HOTKEY, PACK, "conf", C1, "1" * 64]],                                              # a row outside an attempt
    [["begin", HOTKEY, PACK, "conf"], [HOTKEY2, PACK, "conf", C1, "1" * 64]],           # a row of another pack
    [["start", HOTKEY, PACK, "conf", 1, "tested"], ["begin", HOTKEY, PACK, "conf"],
     ["end", HOTKEY2, PACK, "conf", 0, "done"]],                                         # an end of another pack
    [["end", HOTKEY, PACK, "conf", 0, "done"]],                                          # an end without a begin
    [["begin", HOTKEY, PACK, "../x"]],                                                   # a bad shape
    b'["begin", "' + HOTKEY.encode() + b'","' + PACK.encode() + b'","conf"]\n',          # not canonical
    b'["begin","' + HOTKEY.encode() + b'","' + PACK.encode() + b'","conf",1.5]\n',       # a float
])
def test_a_changed_journal_is_refused(tmp_path, lines):
    data = lines if isinstance(lines, bytes) else b"".join(wr.canonical(x) for x in lines)
    (tmp_path / "answers-8.jsonl").write_bytes(data)
    with pytest.raises(wr.RecordError):
        wr.AnswerStore(tmp_path).seal(8, **NET)


def test_a_pack_holds_each_case_once_and_only_pairs(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(9, HOTKEY, PACK, "conf")
    for answers in ([(C1, "1" * 64), (C1, "2" * 64)], [(HOTKEY, PACK, "conf", C1, "1" * 64)], [[C1, "1" * 64]]):
        with pytest.raises(wr.RecordError):
            store.add_pack(9, HOTKEY, PACK, "conf", answers)
    with pytest.raises(wr.RecordError, match="two answers"):
        wr.index_bytes(9, [(HOTKEY, PACK, "conf", 1, C1, "1" * 64), (HOTKEY, PACK, "conf", 1, C1, "2" * 64)], **NET)
    two = wr.index_bytes(9, [(HOTKEY, PACK, "conf", 1, C1, "1" * 64), (HOTKEY, PACK, "conf", 2, C1, "2" * 64)],
                         **NET)
    assert len(json.loads(two)["rows"]) == 2                            # one case in two attempts: both kept
    for attempt in (0, wr.MAX_STARTS + 1, True, "1"):
        with pytest.raises(wr.RecordError, match="attempt"):
            wr.index_bytes(9, [(HOTKEY, PACK, "conf", attempt, C1, "1" * 64)], **NET)


@pytest.mark.parametrize("row", [
    ("not a key", PACK, "exam", "c_0000000000000001", "1" * 64),
    (HOTKEY, "../../etc", "exam", "c_0000000000000001", "1" * 64),
    (HOTKEY, PACK, "../x", "c_0000000000000001", "1" * 64),
    (HOTKEY, PACK, "exam", "c_../../x", "1" * 64),
    (HOTKEY, PACK, "exam", "c_0000000000000001", "1" * 63),
])
def test_rows_hold_only_checked_shapes(tmp_path, row):
    with pytest.raises(wr.RecordError):
        wr.AnswerStore(tmp_path).add_pack(1, row[0], row[1], row[2], [(row[3], row[4])])


def test_the_state_folder_is_the_validators_alone(tmp_path):
    state = tmp_path / "state" / "inner"
    store = wr.AnswerStore(state)
    assert state.stat().st_mode & 0o777 == 0o700 and (state / "answers").stat().st_mode & 0o777 == 0o700
    sha = store.put(b"x")
    os.chmod(state, 0o755)
    del store
    wr.AnswerStore(state)
    assert state.stat().st_mode & 0o777 == 0o700
    assert wr.write_scores(state, 2, {HOTKEY: {"conf": {"T2": 1}}}) == hashlib.sha256(
        (state / "scores-2.json").read_bytes()).hexdigest()
    assert (state / "scores-2.json").stat().st_mode & 0o777 == 0o600
    assert (state / "answers" / f"{sha}.json").stat().st_mode & 0o137 == 0       # at most 0o640, under umask


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    import errno

    def full(fd, data):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(wr.os, "write", full)
    with pytest.raises(OSError):
        wr.write_once(tmp_path, "week-1.json", b"x\n")
    monkeypatch.undo()
    assert os.listdir(tmp_path) == []
    wr.write_once(tmp_path, "week-1.json", b"x\n")
    with pytest.raises(wr.RecordConflict):
        wr.write_once(tmp_path, "week-1.json", b"y\n")
    assert os.listdir(tmp_path) == ["week-1.json"]


# The scores file and the record

def test_scores_file_holds_integers_by_hotkey_set_and_track_and_parts_as_float_hex():
    from invoera.schema import check_truth
    record = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    from invoera.answers import parse_answer_file
    answer = parse_answer_file((ROOT / "invoera" / "schema" / "toy_answer_1.json").read_bytes(), record)
    truths = check_truth(record, json.loads((ROOT / "invoera" / "schema" / "toy_truth_1.json").read_text()))
    case = record.case["case"]
    got = detscore.score_parts(record, answer, truths)
    rows = [(case, p.qid, p.part, p.model, p.reference) for p in got]
    skills = detscore.track_skills([("g", got)])
    data = wr.scores_bytes(2, {HOTKEY: {"conf": skills}}, {HOTKEY: {"conf": rows[::-1]}})
    back = json.loads(data)
    assert back["scores"][HOTKEY]["conf"] == skills
    assert back["parts"][HOTKEY]["conf"] == sorted([c, q, p, m.hex(), r.hex()] for c, q, p, m, r in rows)
    assert b"e-" not in data.split(b'"parts"')[1] and data == wr.scores_bytes(2, {HOTKEY: {"conf": skills}},
                                                                              {HOTKEY: {"conf": rows}})
    # the skills come back exactly from the file alone
    from invoera.scores import Part
    again = [Part(q, next(x.scenario for x in got if x.qid == q), p, next(x.h for x in got if x.qid == q),
                  next(x.identifiable for x in got if x.qid == q and x.part == p), float.fromhex(m), float.fromhex(r))
             for c, q, p, m, r in back["parts"][HOTKEY]["conf"]]
    assert detscore.track_skills([("g", again)]) == skills
    for bad in ([(case, "q_1", "units", float("nan"), 1.0)], [(case, "q_1", "units", 1, 1.0)],
                [("../x", "q_1", "units", 1.0, 1.0)], [(case, "q 1", "units", 1.0, 1.0)],
                [(case, "q_1", "units", 1.0, 1.0)] * 2, [(case, "q_1", "units", -1.0, 1.0)],
                [(case, "q_1", "units", 1.0, float("inf"))]):
        with pytest.raises(wr.RecordError):
            wr.scores_bytes(2, {}, {HOTKEY: {"conf": bad}})
    for bad in ({HOTKEY: {"conf": {"T2": 0.5}}}, {"x": {"conf": {"T2": 1}}}, {HOTKEY: {"../": {"T2": 1}}},
                {HOTKEY: {"conf": {"T 2": 1}}}, {HOTKEY: {"conf": {"T2": True}}}):
        with pytest.raises(wr.RecordError):
            wr.scores_bytes(2, bad)


def test_record_is_canonical_and_written_once(tmp_path):
    data = wr.record_bytes(record())
    assert data == (json.dumps(record(), sort_keys=True, separators=(",", ":")) + "\n").encode()
    sha = wr.write_record(tmp_path, record())
    assert hashlib.sha256((tmp_path / "week-12.json").read_bytes()).hexdigest() == sha
    assert wr.write_record(tmp_path, record()) == sha
    with pytest.raises(wr.RecordConflict):
        wr.write_record(tmp_path, record(scores_sha256="0" * 64))


@pytest.mark.parametrize("change", [
    {"format": "invoera-week-record/2"}, {"week": -1}, {"week": "12"}, {"settled": False},
    {"contract_version": "2.0\n"}, {"subnet_tree": "0" * 39}, {"validator_image": "img\x1b[31m"},
    {"validator_image": ""}, {"platform": {"python": "3.12.3", "libmpdec": "2.5.1", "decimal": "Python"}},
    {"platform": {**detscore.platform_record(), "bits": 32}},
    {"platform": {**detscore.platform_record(), "float_repr": "legacy"}},
    {"platform": {**detscore.platform_record(), "decimal": "Python"}},
    {"platform": {**detscore.platform_record(), "machine": "x86 64\n"}},
    {"platform": {k: v for k, v in detscore.platform_record().items() if k != "machine"}},
    {"closing_block": {"number": 5000}}, {"closing_block": {"number": 5000, "hash": "b" * 64}},
    {"closing_block": {"number": True, "hash": "0x" + "b" * 64}}, {"metagraph_block": None},
    {"sets": []}, {"sets": [SET_EXAM, SET_CONF]}, {"sets": [SET_CONF] * 2},
    {"sets": [{"label": "conf", "manifest_sha256": "c" * 64}]}, {"sets": [{**SET_CONF, "panel_answers_sha256": "1"}]},
    {"sets": [{**SET_CONF, "manifest_sha256": None}]}, {"sets": [{**SET_CONF, "bar": 1}]}, {"answers_sha256": "E" * 64},
    {"scores": {}}, {"business_weeks": {}},
])
def test_every_record_field_is_checked(change):
    with pytest.raises(wr.RecordError):
        wr.record_bytes(record(**change))


def test_the_three_files_are_read_back_only_as_written(tmp_path):
    rec_bytes = wr.record_bytes(record(week=3))
    read_record = functools.partial(wr.read_record, week=3, contract_version="2.0", subnet_tree=TREE)
    read_index, read_scores = functools.partial(wr.read_index, week=3, **NET), functools.partial(wr.read_scores, week=3)
    assert read_record(rec_bytes) == record(week=3)
    idx = wr.index_bytes(3, [(HOTKEY, PACK, "conf", 1, C1, "1" * 64)], **NET)
    assert read_index(idx)["rows"] == [[HOTKEY, PACK, "conf", 1, C1, "1" * 64]]
    sc = wr.scores_bytes(3, {HOTKEY: {"conf": {"T2": -12}}}, {HOTKEY: {"conf": [(C1, "q_1", "units", 0.5, 1.25)]}})
    assert read_scores(sc)["parts"][HOTKEY]["conf"] == [[C1, "q_1", "units", (0.5).hex(), (1.25).hex()]]
    for reader, data in ((read_record, rec_bytes), (read_index, idx), (read_scores, sc)):
        text = data.decode()
        first_key = text[2:text.index('"', 2)]
        for bad in (text.replace("{", '{"' + first_key + '":0,', 1),       # a key twice (the parser keeps the last)
                    text[:-2] + ',"extra":1}\n',                         # an unknown key
                    json.dumps(json.loads(text), sort_keys=True) + "\n",  # another layout
                    text[:-1],                                           # no final newline
                    text.replace(":", ": ", 1),                          # a space
                    text[:-2] + ',"zz":1.5}\n', text[:-2] + ',"zz":NaN}\n',
                    "[]\n", "{" * 100_000, ""):
            with pytest.raises(wr.RecordError):
                reader(bad.encode())
        with pytest.raises(wr.RecordError):
            reader(text)                                                 # str, not bytes
    swapped = wr.index_bytes(3, [(HOTKEY, PACK, "conf", 1, C1, "1" * 64),
                                  (HOTKEY, PACK, "conf", 1, C2, "1" * 64)], **NET)
    rows = json.loads(swapped)["rows"]
    with pytest.raises(wr.RecordError):                                  # rows out of order
        read_index(wr.canonical({"format": wr.INDEX_FORMAT, "week": 3, **NET, "rows": rows[::-1]}))
    with pytest.raises(wr.RecordError):                                  # a loss spelled another way
        read_scores(sc.replace((0.5).hex().encode(), b"0x1.0p-1"))
    with pytest.raises(wr.RecordError, match="wrong shape"):             # a loss too large for a float
        read_scores(sc.replace((0.5).hex().encode(), b"0x1p+99999"))


def test_the_readers_refuse_a_valid_file_of_another_week_contract_or_tree():
    rec = wr.record_bytes(record(week=3))
    for kwargs, message in (({"week": 4}, "week 3, not 4"), ({"contract_version": "2.1"}, "contract_version"),
                            ({"subnet_tree": "f" * 40}, "subnet_tree")):
        expected = {"week": 3, "contract_version": "2.0", "subnet_tree": TREE, **kwargs}
        with pytest.raises(wr.RecordError, match=message):
            wr.read_record(rec, **expected)
    idx = wr.index_bytes(3, [], **NET)
    sc = wr.scores_bytes(3, {})
    for reader, data in ((functools.partial(wr.read_index, **NET), idx), (wr.read_scores, sc)):
        assert reader(data, week=3)["week"] == 3
        with pytest.raises(wr.RecordError, match="week 3, not 4"):
            reader(data, week=4)
        with pytest.raises(TypeError):
            reader(data)                                                 # the week is required
    assert wr.read_index(idx, week=3, **NET)["network"] == "finney"
    for kwargs, message in (({"network": "test"}, "network finney, not test"), ({"netuid": 124}, "netuid 123, not 124")):
        with pytest.raises(wr.RecordError, match=message):              # a rehearsal's index of the same week
            wr.read_index(idx, week=3, **{**NET, **kwargs})
    for kwargs in ({"network": "finney"}, {"netuid": 123}, {"network": None, "netuid": 123}):
        with pytest.raises((TypeError, wr.RecordError)):                 # both are required
            wr.read_index(idx, week=3, **kwargs)


@pytest.mark.parametrize("network, netuid", [("wss://entrypoint-finney.opentensor.ai:443", 123), ("Finney", 123),
                                             ("", 123), ("f" * 33, 123), ("finney", 65536), ("finney", -1),
                                             ("finney", True), ("finney", "123")])
def test_an_index_names_a_network_and_a_subnet_as_every_week_file_does(network, netuid):
    with pytest.raises(wr.RecordError, match="an index's net"):
        wr.index_bytes(3, [], network=network, netuid=netuid)


def test_read_week_binds_the_index_and_the_scores_file_to_the_record(tmp_path):
    store = wr.AnswerStore(tmp_path)
    store.add_start(3, HOTKEY, PACK, "conf")
    store.add_pack(3, HOTKEY, PACK, "conf", [(C1, "1" * 64)])
    answers_sha = store.seal(3, **NET)
    scores_sha = wr.write_scores(tmp_path, 3, {HOTKEY: {"conf": {"T2": 5}}})
    wr.write_record(tmp_path, record(week=3, answers_sha256=answers_sha, scores_sha256=scores_sha))
    rec, idx, sc = wr.read_week(tmp_path, week=3, contract_version="2.0", subnet_tree=TREE, **NET)
    assert rec["week"] == idx["week"] == sc["week"] == 3 and sc["scores"] == {HOTKEY: {"conf": {"T2": 5}}}
    with pytest.raises(wr.RecordError, match="contract_version"):
        wr.read_week(tmp_path, week=3, contract_version="9.9.9", subnet_tree=TREE, **NET)
    os.chmod(tmp_path / "scores-3.json", 0o600)
    (tmp_path / "scores-3.json").write_bytes(wr.scores_bytes(3, {HOTKEY: {"conf": {"T2": 6}}}))
    with pytest.raises(wr.RecordError, match="scores_sha256"):           # a valid scores file, but not the record's
        wr.read_week(tmp_path, week=3, contract_version="2.0", subnet_tree=TREE, **NET)


def test_read_week_refuses_a_whole_week_folder_from_another_network(tmp_path):
    """A rehearsal's whole folder (record, index and scores, consistent with each other) of the same week on another
    network or subnet is not this week's: read_week holds the index to the network and netuid the caller runs on, and
    the record names that index by its sha-256, so the record is held with it."""
    store = wr.AnswerStore(tmp_path)
    store.add_start(3, HOTKEY, PACK, "conf")
    store.add_pack(3, HOTKEY, PACK, "conf", [(C1, "1" * 64)])
    answers_sha = store.seal(3, network="test", netuid=124)
    scores_sha = wr.write_scores(tmp_path, 3, {HOTKEY: {"conf": {"T2": 5}}})
    wr.write_record(tmp_path, record(week=3, answers_sha256=answers_sha, scores_sha256=scores_sha))
    _, idx, _ = wr.read_week(tmp_path, week=3, contract_version="2.0", subnet_tree=TREE, network="test", netuid=124)
    assert (idx["network"], idx["netuid"]) == ("test", 124)
    for network, netuid, message in (("finney", 123, "network test, not finney"), ("finney", 124, "network test"),
                                     ("test", 123, "netuid 124, not 123")):
        with pytest.raises(wr.RecordError, match=message):
            wr.read_week(tmp_path, week=3, contract_version="2.0", subnet_tree=TREE, network=network, netuid=netuid)


def test_one_store_per_state_folder_in_a_process(tmp_path):
    store = wr.AnswerStore(tmp_path)
    with pytest.raises(wr.StoreError, match="another answer store"):
        wr.AnswerStore(tmp_path / "." )
    os.symlink(tmp_path, tmp_path.parent / (tmp_path.name + "-link"))
    with pytest.raises(wr.StoreError, match="another answer store"):
        wr.AnswerStore(tmp_path.parent / (tmp_path.name + "-link"))
    del store
    wr.AnswerStore(tmp_path)


def test_zero_has_one_spelling_in_the_scores_file():
    data = wr.scores_bytes(1, {}, {HOTKEY: {"conf": [(C1, "q_1", "a", -0.0, 0.0), (C1, "q_1", "b", 0.0, -0.0)]}})
    assert b"-0x" not in data and data.count(b'"0x0.0p+0"') == 4


def test_the_record_holds_no_score():
    assert not {"scores", "bar", "bars"} & set(json.loads(wr.record_bytes(record())))


# The lock and the disk

def test_a_second_validator_process_is_refused(tmp_path):
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from invoera.weekrecord import WeekLock
        with WeekLock({str(tmp_path)!r}):
            print("held", flush=True)
            time.sleep(30)
    """)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(wr.AlreadyRunning):
            with wr.WeekLock(tmp_path):
                pass
    finally:
        holder.kill()
        holder.wait()
    with wr.WeekLock(tmp_path):                       # free once the holder is gone
        pass


def test_the_week_is_refused_without_room_for_every_answer_at_its_limit(tmp_path, monkeypatch):
    rec = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    need = wr.week_need([rec] * 1200, 40)
    assert need == 40 * 1200 * answer_cap(rec)
    usage = type("U", (), {"free": need + wr.MIN_FREE_BYTES - 1})
    monkeypatch.setattr(wr.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(wr.NoRoom):
        wr.require_week_room(tmp_path, [rec] * 1200, 40)
    usage.free += 1
    assert wr.require_week_room(tmp_path, [rec] * 1200, 40) == need


def test_the_week_is_refused_without_a_free_inode_for_every_answer(tmp_path, monkeypatch):
    rec = load_case(ROOT / "invoera" / "schema" / "toy_case_1.json")
    real = os.statvfs(tmp_path)
    files = 40 * 1200 + wr.MIN_FREE_INODES

    def vfs(favail, total=1 << 30):
        return lambda path: os.statvfs_result((*real[:5], total, real[6], favail, *real[8:]))
    monkeypatch.setattr(wr.shutil, "disk_usage", lambda path: type("U", (), {"free": 1 << 50}))
    monkeypatch.setattr(wr.os, "statvfs", vfs(files - 1))
    with pytest.raises(wr.NoRoom, match="inodes"):
        wr.require_week_room(tmp_path, [rec] * 1200, 40)
    monkeypatch.setattr(wr.os, "statvfs", vfs(files))
    wr.require_week_room(tmp_path, [rec] * 1200, 40)
    monkeypatch.setattr(wr.os, "statvfs", vfs(0, total=0))       # no inode table (btrfs): no inode limit
    wr.require_week_room(tmp_path, [rec] * 1200, 40)


# The closing block

class Node:
    def __init__(self, times, final, hashes=None):
        self.times, self.final = times, final
        self.hashes = hashes or {n: "0x" + f"{n:064x}" for n in times}
        self.calls = []

    def block_at(self, t):
        return max(n for n, ts in self.times.items() if ts <= t)

    def finalized(self):
        return self.final

    def timestamp(self, n):
        self.calls.append(("timestamp", n))
        return self.times[n]

    def block_hash(self, n):
        self.calls.append(("hash", n))
        return self.hashes[n]


TIMES = {n: 1000 + 12 * n for n in range(100)}
END = 1000 + 12 * 50 + 5                              # block 50 is the last at or before the end


def test_closing_block_from_two_nodes_once_the_next_block_is_final():
    a, b = Node(TIMES, 60), Node(TIMES, 51)
    assert wr.closing_block([a, b], END) == {"number": 50, "hash": "0x" + f"{50:064x}"}


def test_closing_block_refused_until_the_next_block_is_final_on_both_without_reading_hashes():
    a, b = Node(TIMES, 60), Node(TIMES, 50)
    with pytest.raises(wr.NotFinal, match="not final"):
        wr.closing_block([a, b], END)
    assert not a.calls and not b.calls


@pytest.mark.parametrize("nodes", ["one", "same", "block", "hash", "time"])
def test_closing_block_refused_with_one_node_or_when_they_disagree(nodes):
    a = Node(TIMES, 99)
    other = {"one": None, "same": a, "block": Node({**TIMES, 51: END - 1}, 99),
             "hash": Node(TIMES, 99, {**a.hashes, 50: "0x" + "9" * 64}),
             "time": Node({**TIMES, 50: TIMES[50] - 1}, 99)}[nodes]
    with pytest.raises(wr.NotFinal):
        wr.closing_block([a] if other is None else [a, other], END)


def test_state_reads_only_near_finality_unless_archive():
    nodes = [Node(TIMES, 400), Node(TIMES, 380)]
    wr.require_state_at(nodes, 380 - 256)
    with pytest.raises(wr.NotFinal, match="archive"):
        wr.require_state_at(nodes, 380 - 257)
    wr.require_state_at(nodes, 380 - 257, archive=True)
    with pytest.raises(wr.NotFinal):
        wr.require_state_at(nodes, 381, archive=True)
    with pytest.raises(wr.NotFinal, match="two nodes"):
        wr.require_state_at(nodes[:1], 380)
    with pytest.raises(wr.NotFinal, match="two nodes"):
        wr.require_state_at([nodes[0], nodes[0]], 380)


def test_closing_block_refuses_a_hash_of_the_wrong_shape_even_when_both_nodes_agree():
    bad = {**{n: "0x" + f"{n:064x}" for n in TIMES}, 50: "0x" + "A" * 64}
    with pytest.raises(wr.NotFinal, match="wrong shape"):
        wr.closing_block([Node(TIMES, 99, bad), Node(TIMES, 99, bad)], END)


@pytest.mark.parametrize("shift", [-1, +1])
def test_closing_block_refuses_a_block_that_is_not_the_last_at_or_before_the_end(shift):
    class Off(Node):
        def block_at(self, t):
            return super().block_at(t) + shift
    with pytest.raises(wr.NotFinal, match="not the last block"):
        wr.closing_block([Off(TIMES, 99), Off(TIMES, 99)], END)


def test_closing_block_at_the_boundary_second():
    # a block stamped exactly at the end counts; the end one second before it does not reach it
    at = TIMES[50]
    assert wr.closing_block([Node(TIMES, 99), Node(TIMES, 99)], at)["number"] == 50
    assert wr.closing_block([Node(TIMES, 99), Node(TIMES, 99)], at - 1)["number"] == 49


def test_closing_block_refuses_b_when_the_next_block_is_stamped_exactly_at_the_end():
    class Stale(Node):
        def block_at(self, t):
            return 50                                    # but block 51 is stamped at t: 51 is the closing block
    with pytest.raises(wr.NotFinal, match="not the last block"):
        wr.closing_block([Stale(TIMES, 99), Stale(TIMES, 99)], TIMES[51])
    assert wr.closing_block([Node(TIMES, 99), Node(TIMES, 99)], TIMES[51])["number"] == 51
