"""The week's scores from the stored bytes (invoera.weekscore): every case scored in workers from the index, the store
and the set's stored files; a miner's bytes reach only that miner's case; our own faults raise SettleFault; nothing
is unpickled from a worker."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from invoera import answers as answers_mod
from invoera import cases, scores, weekfiles, weekscore
from invoera.weekrecord import AnswerStore, RecordError, canonical
from invoera.weekscore import SIGNAL_EXITS, SettleFault
from tests.test_panelfmt import META, TREE, _set_with_panel

W = META["week"]
CHECKOUT = Path(weekscore.__file__).resolve().parent.parent
HK_A, HK_B, HK_C = "5" + "F" * 47, "5" + "G" * 47, "5" + "H" * 47
PACK_A, PACK_B, CHAMP = "a" * 64, "b" * 64, "c" * 64
LABEL = "confirm-a"
HEAD = {"week": W, "contract_version": "contract-v2.0", "subnet_tree": "1" * 40, "network": "finney", "netuid": 123}
C1, C2 = sorted(c["case"] for c in META["cases"])


class Week:
    """A sealed week on the panel vectors' set: the store, the index bytes, the roles and the set spec."""

    def __init__(self, tmp_path, plan):
        """plan: [(owner, hotkey, champion, [(outcome, {case: answer bytes})...])], attempts in journal order."""
        self.folder, self.manifest = _set_with_panel(tmp_path)
        self.root = tmp_path / "state"
        owners = {}
        with AnswerStore(self.root) as store:
            for owner, hotkey, champion, attempts in plan:
                pack = owner.split(":", 1)[1]
                owners[owner] = hotkey
                for outcome, given in attempts:
                    store.add_start(W, hotkey, pack, LABEL, champion=champion)
                    if outcome is None:
                        continue                                   # a crash: a start with no attempt
                    rows = [(case, store.put(data)) for case, data in sorted(given.items())]
                    store.add_pack(W, hotkey, pack, LABEL, rows, outcome)
            self.roles = weekscore.roles_from_store(store, W, owners, [LABEL])
            store.seal(W, network="finney", netuid=123)
        self.index = (self.root / f"answers-{W}.json").read_bytes()

    def sets(self):
        return [{"label": LABEL, "folder": str(self.folder), "manifest_sha256": self.manifest, "panel_tree": TREE}]

    def score(self, **kw):
        args = dict(week=W, **{k: v for k, v in HEAD.items() if k != "week"}, sets=self.sets(), index=self.index,
                    roles=self.roles, store=self.root, workers=2)
        args.update(kw)
        return weekscore.score_week(**args)


def member_bytes(folder: Path, case: str, name: str = "C") -> bytes:
    return (folder / "score" / "panel" / case / f"{name}.json").read_bytes()


@pytest.fixture()
def answers_of(tmp_path):
    folder, _ = _set_with_panel(tmp_path / "probe")
    return {case: member_bytes(folder, case) for case in (C1, C2)}


def rows_of(obj, owner, case):
    return [r for r in obj["rows"][owner] if r[0] == case]


def doubled(rows):
    return [[c, t, h, p, (2 * float.fromhex(x)).hex()] for c, t, h, p, x in rows]


# --- every case, from the index ------------------------------------------------------------------------------------

def test_manifest_of_n_cases_pack_answering_n_minus_2_scores_n_with_two_at_twice_r0(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {})])])
    obj = week.score()
    assert set(obj["cases"]) == {C1, C2} and all(v["label"] == LABEL for v in obj["cases"].values())
    for case in (C1, C2):
        assert rows_of(obj, "pack:" + PACK_B, case) == doubled(rows_of(obj, "r0", case))
        assert rows_of(obj, "pack:" + PACK_A, case) != doubled(rows_of(obj, "r0", case))
    data = weekfiles.scores_bytes(obj)
    assert weekfiles.read_scores(data, week=W, subnet_tree="1" * 40, network="finney", netuid=123) == obj
    assert obj["runs"] == {"pack:" + PACK_A: "complete", "pack:" + PACK_B: "complete"}
    assert obj["attempts"]["pack:" + PACK_A] == {LABEL: ["done"]}


def test_a_pack_answering_one_case_is_scored_on_both(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", {C1: answers_of[C1]})])])
    obj = week.score()
    assert rows_of(obj, "pack:" + PACK_A, C2) == doubled(rows_of(obj, "r0", C2))
    assert rows_of(obj, "pack:" + PACK_A, C1) != doubled(rows_of(obj, "r0", C1))


def test_the_rows_are_the_panels_own_rows_for_the_same_bytes_and_the_bars_tie_to_panel_order(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    obj = week.score()
    # every panel member holds the same file as the pack here, so each member's rows are the pack's on its track
    for member, track in (("C", "T1"), ("T2-share", "T2"), ("T3-ets", "T3"), ("T4-sim", "T4")):
        assert obj["rows"]["panel:" + member] == [r for r in obj["rows"]["pack:" + PACK_A] if r[1] == track]
    assert obj["bars"] == {"T1": "C", "T2": "T2-share", "T3": "T3-snaive", "T4": "T4-clim"}
    skills = weekscore.bar_skills(obj)
    assert set(skills) == set(obj["bars"]) and all(type(s["skill_micro"]) is int for s in skills.values())


def test_two_runs_and_any_worker_count_give_the_same_bytes(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C2: answers_of[C2] + b"\n"})])])
    one = weekfiles.scores_bytes(week.score(workers=1))
    assert weekfiles.scores_bytes(week.score(workers=5)) == one       # more workers than tasks
    assert weekfiles.scores_bytes(week.score(workers=2)) == one


# --- the roles: the kept attempt is the one scored -----------------------------------------------------------------

def test_a_tested_retry_after_a_deadline_is_scored_from_its_second_attempt(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("deadline", {}), ("done", answers_of)])])
    role = week.roles["pack:" + PACK_A]
    assert role["kept"] == {LABEL: 2} and role["attempts"] == {LABEL: ["deadline", "done"]}
    obj = week.score()
    assert rows_of(obj, "pack:" + PACK_A, C1) != doubled(rows_of(obj, "r0", C1))


def test_a_pack_in_both_roles_has_each_roles_attempts(tmp_path, answers_of):
    # the champion key: its first attempt ended on exit (the tested role keeps it), its retry done (the champion's)
    week = Week(tmp_path, [("pack:" + CHAMP, HK_C, True, [("exit", {}), ("done", answers_of)])])
    assert week.roles["pack:" + CHAMP]["attempts"] == {LABEL: ["exit"]}
    roles = weekscore.roles_from_store
    with AnswerStore(week.root) as store:
        both = roles(store, W, {"pack:" + CHAMP: HK_C, "champion:" + CHAMP: HK_C}, [LABEL])
    assert both["champion:" + CHAMP]["attempts"] == {LABEL: ["exit", "done"]}
    assert both["champion:" + CHAMP]["kept"] == {LABEL: 2} and both["pack:" + CHAMP]["kept"] == {LABEL: 1}
    week.roles = both
    obj = week.score()
    assert rows_of(obj, "pack:" + CHAMP, C1) == doubled(rows_of(obj, "r0", C1))       # attempt 1 answered nothing
    assert rows_of(obj, "champion:" + CHAMP, C1) != doubled(rows_of(obj, "r0", C1))
    weekfiles.scores_bytes(obj)


def test_statuses_over_the_sets(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [(None, {}), (None, {})]),
                           ("champion:" + CHAMP, HK_C, True, [("exit", {}), ("signal", {})])])
    assert week.roles["pack:" + PACK_A]["status"] == "validator-crash"
    assert week.roles["champion:" + CHAMP]["status"] == "incomplete"
    obj = week.score()
    assert obj["runs"] == {"pack:" + PACK_A: "validator-crash", "champion:" + CHAMP: "incomplete"}
    members = [m[0] for m in json.loads((week.folder / "score" / "panel" / C2 / "index.json").read_text())["members"]]
    assert set(obj["rows"]) == {"r0"} | {"panel:" + m for m in members}        # no rows for a run not complete
    weekfiles.scores_bytes(obj)


def test_a_role_still_to_run_is_ours(tmp_path):
    with AnswerStore(tmp_path / "s") as store:
        with pytest.raises(SettleFault) as e:
            weekscore.roles_from_store(store, W, {"pack:" + PACK_A: HK_A}, [LABEL])
    assert e.value.code == "roles"
    with AnswerStore(tmp_path / "s2") as store, pytest.raises(SettleFault) as e:
        weekscore.roles_from_store(store, W, {"panel:C": HK_A}, [LABEL])
    assert e.value.code == "roles"


def test_settle_reads_index_and_scores_with_week_w(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    other = json.loads(week.index)
    other["week"] = W - 1
    with pytest.raises(SettleFault) as e:
        week.score(index=canonical(other))
    assert e.value.code == "index"
    with pytest.raises(SettleFault) as e:
        week.score(index=week.index + b" ")
    assert e.value.code == "index"
    for key, value in (("network", "test"), ("netuid", 124)):      # a rehearsal's index of the same week
        other = json.loads(week.index)
        other[key] = value
        with pytest.raises(SettleFault, match=f"is for {key}") as e:
            week.score(index=canonical(other))
        assert e.value.code == "index"
        assert week.score(index=canonical(other), **{key: value})[key] == value   # that week's own index is read


def test_an_index_that_is_not_the_journals_kept_rows_is_ours(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    other = Week(tmp_path / "o", [("pack:" + PACK_A, HK_A, False, [("done", {C1: answers_of[C1]})])])
    with pytest.raises(SettleFault) as e:
        week.score(index=other.index)
    assert e.value.code == "index"


# --- our own data: SettleFault, never a miner's ---------------------------------------------------------------------

def test_record_with_other_case_hash_than_manifest_fails_week(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    path = week.folder / "cases" / f"{C1}.json"
    case = json.loads(path.read_text())
    case["note_changed"] = True
    path.write_text(json.dumps(case))
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "set"


def test_changed_panel_byte_fails_the_week(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    path = week.folder / "score" / "panel" / C2 / "T3-ets.json"
    data = bytearray(path.read_bytes())
    data[-2] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "panel"


def test_panel_member_sha_mismatch_fails_week(tmp_path):
    """A member file changed after the parent read the panel: the worker checks it against the index entry."""
    folder, sha = _set_with_panel(tmp_path)
    worker = weekscore._Worker({"blobs": str(tmp_path), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(folder), "manifest_sha256": sha}}})
    data = member_bytes(folder, C1)
    task = {"label": LABEL, "case": C1, "panel": [["C", hashlib.sha256(data + b" ").hexdigest(), len(data)]],
            "answers": []}
    assert json.loads(worker.run(canonical(task))) == {"case": C1, "fault": "panel"}
    task["panel"] = [["C", hashlib.sha256(data).hexdigest(), len(data)]]
    assert "rows" in json.loads(worker.run(canonical(task)))


def test_blob_not_matching_its_name_stops_loudly(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    sha = hashlib.sha256(answers_of[C1]).hexdigest()
    blob = week.root / "answers" / f"{sha}.json"
    blob.write_bytes(answers_of[C1] + b" ")
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "store"


def test_settle_completes_with_panel_code_made_to_raise(tmp_path, answers_of, monkeypatch):
    """The panel is never computed: no panel member's code is loaded by a worker or called in the validator."""
    from invoera import scorecheck

    def never(*a, **k):
        raise AssertionError("the panel was computed")
    monkeypatch.setattr(scorecheck, "panel_answer", never)
    monkeypatch.setattr(scorecheck, "panel_parsed", never)
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    assert week.score()["bars"]
    probe = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(CHECKOUT)!r}); "
                            "import invoera.weekscore; print(sorted(m for m in sys.modules if m.startswith("
                            "('invoera.baselines', 'invoera.scorecheck', 'invoera.panelset'))))"],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "[]"


def test_two_sets_holding_one_case_are_ours(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", {})])])     # no rows: the index agrees
    sets = week.sets() + [{**week.sets()[0], "label": "confirm-b"}]
    for role in week.roles.values():
        for key in ("attempts", "kept", "answers"):
            role[key]["confirm-b"] = role[key][LABEL]
    with pytest.raises(SettleFault) as e:
        week.score(sets=sets)
    assert e.value.code == "set"


# --- the worker's API and what crosses the pipes --------------------------------------------------------------------

class Evil:
    """Unpickling it creates a file: if the file exists, something was unpickled."""

    def __init__(self, flag):
        self.flag = flag

    def __reduce__(self):
        return (open, (self.flag, "w"))


def test_a_pickled_reply_is_refused_and_never_unpickled(tmp_path):
    flag = str(tmp_path / "unpickled")
    task = (LABEL, C1, [], [])
    with pytest.raises(RecordError):
        weekscore._parse_reply(pickle.dumps(Evil(flag)), task, {"label": LABEL, "group": "1"})
    assert not os.path.exists(flag)


def test_a_pickle_down_the_pipe_is_refused(tmp_path, answers_of):
    """A worker that replies with a pickled object: the validator refuses every reply, never unpickles one, and the
    week is ours to settle late (the R0 and panel task fails)."""
    flag = tmp_path / "unpickled"
    script = tmp_path / "pickler.py"
    script.write_text(f"""import pickle, sys
sys.path.insert(0, {str(CHECKOUT)!r})
from invoera import weekscore
class Evil:
    def __reduce__(self):
        return (open, ({str(flag)!r}, "w"))
weekscore._Worker.run = lambda self, data, tick=None: pickle.dumps(Evil())
sys.exit(weekscore._worker_main())
""")
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    with pytest.raises(SettleFault) as e:
        score_within(week, command_prefix=[sys.executable, "-I", str(script)])
    assert e.value.code == "worker" and not flag.exists()


def test_a_pickled_task_is_refused_by_a_real_worker(tmp_path):
    flag = tmp_path / "unpickled"
    init = canonical({"blobs": str(tmp_path), "sets": {}, "panel_owner": None})
    frames = b"".join(weekscore.FRAME.pack(len(x)) + x for x in (init, pickle.dumps(Evil(str(flag)))))
    done = subprocess.run(weekscore.worker_argv(), input=frames, capture_output=True, env={}, cwd="/", timeout=60)
    assert done.returncode == 2 and done.stdout == b"" and not flag.exists()


def test_worker_api_takes_bytes_or_sha_only(tmp_path, answers_of):
    folder, sha = _set_with_panel(tmp_path / "w")
    worker = weekscore._Worker({"blobs": str(tmp_path), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(folder), "manifest_sha256": sha}}})
    good = {"label": LABEL, "case": C1, "panel": [], "answers": []}
    assert json.loads(worker.run(canonical(good)))["rows"]["r0"]
    for bad in (json.dumps(good).encode(), canonical({**good, "extra": 1}), pickle.dumps(good),
                canonical({**good, "case": "../x"})):
        with pytest.raises(RecordError):
            worker.run(bad)


def test_no_parsed_answer_outlives_its_case(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    worker = weekscore._Worker({"blobs": str(week.root / "answers"), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(week.folder), "manifest_sha256": week.manifest}}})
    before = len(answers_mod._FACTS)
    index = json.loads((week.folder / "score" / "panel" / C2 / "index.json").read_text())
    task = {"label": LABEL, "case": C2, "panel": index["members"],
            "answers": [["pack:" + PACK_A, hashlib.sha256(answers_of[C2]).hexdigest()]]}
    assert "rows" in json.loads(worker.run(canonical(task)))
    assert len(answers_mod._FACTS) == before


def test_void_reason_marker_never_in_record_scores_or_heartbeat_bytes(tmp_path, answers_of, capfd):
    marker = "zzmarkerzz"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False,
                            [("done", {C1: f'{{"format":"{marker}"}}'.encode()})])])
    data = weekfiles.scores_bytes(week.score())
    assert marker.encode() not in data
    err = capfd.readouterr().err
    assert "void" in err


def test_a_reply_off_its_task_is_refused():
    info = {"label": LABEL, "group": "1"}
    row = [C1, "T1", None, "crps", (1.0).hex()]
    task = (LABEL, C1, [("C", "a" * 64, 9)], [("pack:" + PACK_A, None)])
    good = {"case": C1, "rows": {"r0": [row], "panel:C": [row], "pack:" + PACK_A: [row]}, "errors": []}
    assert weekscore._parse_reply(canonical(good), task, info)[0] == "rows"
    for bad in ({**good, "case": C2}, {**good, "rows": {**good["rows"], "pack:" + PACK_B: [row]}},
                {**good, "rows": {"r0": [row], "panel:C": [row]}},
                {**good, "rows": {**good["rows"], "panel:C": [[C1, "T2", None, "units", (1.0).hex()]]}},
                {**good, "errors": ["pack:" + PACK_B]}, {"case": C1, "fault": "anything"}):
        with pytest.raises(RecordError):
            weekscore._parse_reply(canonical(bad), task, info)
    for loss in ((-1.0).hex(), "nan", "inf"):
        with pytest.raises(SettleFault) as e:
            weekscore._parse_reply(canonical({**good, "rows": {**good["rows"], "r0": [[*row[:4], loss]]}}),
                                   task, info)
        assert e.value.code == "scorer"
    assert weekscore._parse_reply(canonical({"case": C1, "fault": "panel"}), task, info) == ("fault", "panel")
    nan = {**good, "rows": {**good["rows"], "pack:" + PACK_A: [[*row[:4], "nan"]]}}
    assert weekscore._parse_reply(canonical(nan), task, info)[1]["pack:" + PACK_A][0][4] == "nan"


# --- a miner's bytes reach only its own case: workers that fail, hang or raise on one pack's answer ---------------

FAULTY = """import dataclasses, math, os, signal, sys, time
sys.path.insert(0, {checkout!r})
from invoera import detscore, weekscore
MODE, SPEC = sys.argv[1], sys.argv[2].split("@")          # "<sha>,<sha>[@<counter file>@<times>]"
SHAS = SPEC[0].split(",")
COUNTER, TIMES = (SPEC[1], int(SPEC[2])) if len(SPEC) == 3 else (None, None)
orig = detscore.CaseScorer.parts
def parts(self, answer):
    if answer.sha256 in SHAS or ("none" in SHAS and answer.sha256 is None):
        if COUNTER is not None:                  # only the first TIMES calls, over every worker
            with open(COUNTER, "a+") as f:
                f.seek(0)
                n = len(f.read())
                f.write("x")
            if n >= TIMES:
                return orig(self, answer)
        if MODE.startswith("exit"):              # "exit" ends with 3, "exit<n>" with n
            os._exit(int(MODE[4:] or 3))
        if MODE == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        if MODE == "raise":
            raise RuntimeError("boom")
        if MODE == "hang":
            time.sleep(120)
        if MODE == "slow":
            time.sleep(1.5)
        if MODE == "nan":
            return [dataclasses.replace(x, model=math.nan) for x in orig(self, answer)]
    return orig(self, answer)
detscore.CaseScorer.parts = parts
sys.exit(weekscore._worker_main())
"""


@pytest.fixture()
def faulty(tmp_path):
    script = tmp_path / "faulty.py"
    script.write_text(FAULTY.format(checkout=str(CHECKOUT)))
    return lambda mode, sha, *more: [sys.executable, "-I", str(script), mode, "@".join([sha, *map(str, more)])]


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def failures(err: str) -> int:
    return err.count("a worker failed (")


@pytest.mark.parametrize("mode", ["exit", "hang"])
def test_an_owner_whose_answer_alone_fails_a_worker_is_void_on_the_whole_set_and_no_one_else(
        tmp_path, answers_of, faulty, mode, capfd):
    bad = answers_of[C2] + b"\n"                   # the same answer, other bytes: B's own sha-256
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    voids: dict = {}
    got = week.score(command_prefix=faulty(mode, sha_of(bad)), answer_seconds=3, voids=voids)
    for case in (C1, C2):                           # its whole set, C1 too: the same bytes in any worker order
        assert rows_of(got, "pack:" + PACK_B, case) == doubled(rows_of(got, "r0", case))
        assert rows_of(got, "pack:" + PACK_A, case) == rows_of(clean, "pack:" + PACK_A, case)
        assert rows_of(got, "r0", case) == rows_of(clean, "r0", case)
    assert got["bars"] == clean["bars"]
    assert voids == {"pack:" + PACK_B: {LABEL: {C1: "owner-failed", C2: "failed"}}}
    assert "owner-failed" not in json.dumps(got) and failures(capfd.readouterr().err) <= 2 * 2
    weekfiles.scores_bytes(got)


def test_an_answer_that_raises_while_scored_voids_only_its_own_case(tmp_path, answers_of, faulty):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    voids: dict = {}
    got = week.score(command_prefix=faulty("raise", sha_of(bad)), voids=voids)
    assert rows_of(got, "pack:" + PACK_B, C2) == doubled(rows_of(got, "r0", C2))
    assert rows_of(clean, "pack:" + PACK_B, C2) != rows_of(got, "pack:" + PACK_B, C2)
    for owner in got["rows"]:
        for case in (C1, C2):
            if (owner, case) != ("pack:" + PACK_B, C2):
                assert rows_of(got, owner, case) == rows_of(clean, owner, case)
    assert voids == {"pack:" + PACK_B: {LABEL: {C2: "error"}}}


def test_an_answer_a_worker_is_killed_on_twice_alone_voids_that_case_only_with_a_critical_line(
        tmp_path, answers_of, faulty, capfd):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    capfd.readouterr()
    voids: dict = {}
    got = week.score(command_prefix=faulty("kill", sha_of(bad)), workers=1, voids=voids)
    assert rows_of(got, "pack:" + PACK_B, C2) == doubled(rows_of(got, "r0", C2))
    for owner in got["rows"]:
        for case in (C1, C2):
            if (owner, case) != ("pack:" + PACK_B, C2):
                assert rows_of(got, owner, case) == rows_of(clean, owner, case)
    assert voids == {"pack:" + PACK_B: {LABEL: {C2: "worker-died"}}}
    err = capfd.readouterr().err
    assert failures(err) == 3 and err.count("(signal)") == 3      # shared, alone, alone once more: the bound
    assert "CRITICAL" in err and "worker-died" in err


def test_an_answer_a_worker_is_killed_on_once_alone_is_run_again_and_scored(tmp_path, answers_of, faulty, capfd):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    capfd.readouterr()
    voids: dict = {}
    got = week.score(command_prefix=faulty("kill", sha_of(bad), tmp_path / "count", 2), workers=1, voids=voids)
    assert got["rows"] == clean["rows"] and voids == {}
    assert failures(capfd.readouterr().err) == 2


def test_the_time_one_owner_can_cost_is_bounded_on_both_paths(tmp_path, answers_of, faulty, capfd):
    """Every answer of B fails a worker. Past their time: with one worker, one shared task and one task alone fail,
    then none of B's answers in the set runs again (2 x W). Killed by a signal: three tasks per case."""
    bad = {case: data + b"\n" for case, data in answers_of.items()}
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", bad)])])
    shas = ",".join(sha_of(x) for x in bad.values())
    capfd.readouterr()
    voids: dict = {}
    week.score(command_prefix=faulty("hang", shas), workers=1, answer_seconds=3, voids=voids)
    err = capfd.readouterr().err
    assert failures(err) == 2 and err.count("(timeout)") == 2
    assert voids == {"pack:" + PACK_B: {LABEL: {C1: "failed", C2: "owner-failed"}}}
    voids = {}
    week.score(command_prefix=faulty("hang", shas), workers=2, answer_seconds=3, voids=voids)
    assert failures(capfd.readouterr().err) <= 2 * 2 and set(voids["pack:" + PACK_B][LABEL]) == {C1, C2}
    voids = {}
    week.score(command_prefix=faulty("kill", shas), workers=1, voids=voids)
    assert failures(capfd.readouterr().err) == 3 * 2
    assert voids == {"pack:" + PACK_B: {LABEL: {C1: "worker-died", C2: "worker-died"}}}


def test_each_step_has_its_own_time_so_a_long_honest_task_is_never_cut(tmp_path, answers_of, faulty, capfd):
    mine = {case: data + b"\n" for case, data in answers_of.items()}
    other = {case: data + b"\n\n" for case, data in answers_of.items()}
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", mine)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", other)])])
    clean = week.score()
    capfd.readouterr()
    shas = ",".join(sha_of(x) for x in (mine[C2], other[C2]))
    got = week.score(command_prefix=faulty("slow", shas), workers=1, answer_seconds=2.5)   # 2 x 1.5 s in one task
    assert got == clean and failures(capfd.readouterr().err) == 0


def test_a_suspect_is_taken_out_of_a_shared_task_and_a_failed_owner_is_never_run_again():
    a, b, c = (("pack:" + x, x) for x in (PACK_A, PACK_B, CHAMP))
    panel = [("C", "d" * 64, 9)]
    failed, suspects = {(LABEL, b[0]): C1}, {(LABEL, c[0]): {C1}}
    sent, alone = weekscore._split_off((LABEL, C2, panel, [a, b, c]), failed, suspects)
    assert sent == (LABEL, C2, panel, [a]) and alone == [(LABEL, C2, [], [c])]
    assert weekscore._split_off((LABEL, C2, [], [c]), failed, suspects) == ((LABEL, C2, [], [c]), [])
    assert weekscore._split_off((LABEL, C2, [], [b]), failed, suspects) == (None, [])
    assert weekscore._split_off((LABEL, C2, panel, []), failed, suspects) == ((LABEL, C2, panel, []), [])
    assert weekscore._split_off((LABEL, C2, panel, [b, c]), failed, {}) == ((LABEL, C2, panel, [c]), [])
    assert weekscore._split_off(("confirm-b", C2, panel, [b, c]), failed, suspects) == \
        (("confirm-b", C2, panel, [b, c]), [])                                   # another set: its own record


def test_an_owner_scored_alone_without_failure_is_cleared(tmp_path, answers_of, faulty, capfd):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    capfd.readouterr()
    week.score(command_prefix=faulty("exit", sha_of(bad)), workers=1)
    err = capfd.readouterr().err
    assert err.count("cleared") == 1 and PACK_A[:10] in err.split("cleared")[0].splitlines()[-1]


def test_a_worker_writing_past_its_reply_is_restarted_and_its_reply_kept(tmp_path, answers_of, capfd):
    script = tmp_path / "chatty.py"
    script.write_text(f"""import sys
sys.path.insert(0, {str(CHECKOUT)!r})
from invoera import weekscore
write = weekscore._write_frame
def chatty(f, data):
    if b'"rows"' not in data:
        return write(f, data)
    f.write(weekscore.FRAME.pack(len(data)) + data + b"\\x00\\x00")   # the reply, then part of a frame: one write
    f.flush()
weekscore._write_frame = chatty
sys.exit(weekscore._worker_main())
""")
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    clean = week.score()
    capfd.readouterr()
    assert week.score(command_prefix=[sys.executable, "-I", str(script)], workers=1) == clean
    assert "wrote past its reply" in capfd.readouterr().err


STARTS = """import os, sys, time
sys.path.insert(0, {checkout!r})
from invoera import detscore, weekscore
COUNTER, FAIL, SLOW, MODE, SHAS = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4], \\
    sys.argv[5].split(",")
with open(COUNTER, "a+") as f:                  # this start's number, over every worker of the run
    f.seek(0)
    n = str(len(f.read()))
    f.write("x")
if n in FAIL:                                    # the box or a sandbox failing to bring a worker up: nothing read
    time.sleep(0.3)
    os._exit(1)
orig = detscore.CaseScorer.parts
def parts(self, answer):
    if MODE == "exit" and answer.sha256 in SHAS:
        os._exit(3)
    return orig(self, answer)
detscore.CaseScorer.parts = parts
if n in SLOW:                                    # R0's side of our own case, slow on this start
    init = detscore.CaseScorer.__init__
    def slow(self, *a, **k):
        time.sleep(30)
        return init(self, *a, **k)
    detscore.CaseScorer.__init__ = slow
sys.exit(weekscore._worker_main())
"""


@pytest.fixture()
def starts(tmp_path):
    """A prefix that numbers worker starts: those in fail exit at once, those in slow have a slow R0 side; mode exit
    makes the worker exit on the answers listed."""
    script = tmp_path / "starts.py"
    script.write_text(STARTS.format(checkout=str(CHECKOUT)))
    counter = tmp_path / "starts"
    return lambda fail="", slow="", mode="none", shas="none": [
        sys.executable, "-I", str(script), str(counter), fail or "-", slow or "-", mode, shas]


def test_two_workers_that_exit_at_start_cost_no_honest_owner_anything(tmp_path, answers_of, starts):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {c: d + b"\n" for c, d in answers_of.items()})])])
    clean = week.score()
    voids: dict = {}
    assert week.score(command_prefix=starts(fail="0,1"), workers=1, voids=voids) == clean and voids == {}


def test_a_hostile_exit_then_a_start_that_fails_leaves_the_honest_owner_scored(tmp_path, answers_of, starts):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    voids: dict = {}
    got = week.score(command_prefix=starts(fail="1", mode="exit", shas=sha_of(bad)), workers=1, voids=voids)
    assert voids == {"pack:" + PACK_B: {LABEL: {C1: "owner-failed", C2: "failed"}}}
    for case in (C1, C2):
        assert rows_of(got, "pack:" + PACK_A, case) == rows_of(clean, "pack:" + PACK_A, case)


def test_a_slow_r0_side_on_a_fresh_worker_is_ours_and_run_again(tmp_path, answers_of, starts, capfd):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    clean = week.score()
    capfd.readouterr()
    voids: dict = {}
    got = week.score(command_prefix=starts(slow="1", mode="exit", shas=sha_of(bad)), workers=1, answer_seconds=3,
                     voids=voids)
    assert voids == {"pack:" + PACK_B: {LABEL: {C1: "owner-failed", C2: "failed"}}}
    for case in (C1, C2):
        assert rows_of(got, "pack:" + PACK_A, case) == rows_of(clean, "pack:" + PACK_A, case)
    assert "(timeout) after 0 steps" in capfd.readouterr().err


def score_within(week, seconds: float = 60, **kw):
    """week.score(**kw), its return or its raise, failing the test at once when it has done neither within seconds:
    a settle that retries our own failure without end is a failed test, never a suite that hangs. (The thread is
    left behind on such a failure; the run ends with the test process.)"""
    out: dict = {}

    def run():
        try:
            out["value"] = week.score(**kw)
        except BaseException as e:            # handed back to the test below
            out["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        pytest.fail(f"week.score neither returned nor raised within {seconds} s")
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_a_task_alone_that_fails_twice_before_its_answer_is_ours(tmp_path, answers_of, starts):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    with pytest.raises(SettleFault) as e:
        score_within(week, command_prefix=starts(fail="0,1,2"), workers=1)
    assert e.value.code == "worker"


@pytest.mark.parametrize("shell", ['"$@"; exit $?', 'exec "$@"'])
def test_a_signal_reported_by_a_shell_in_front_is_still_a_signal(tmp_path, answers_of, faulty, shell, capfd):
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    capfd.readouterr()
    voids: dict = {}
    week.score(command_prefix=["/bin/sh", "-c", shell, "sh", *faulty("kill", sha_of(bad))], workers=1, voids=voids)
    assert voids == {"pack:" + PACK_B: {LABEL: {C2: "worker-died"}}}
    assert capfd.readouterr().err.count("(signal)") == 3


@pytest.mark.parametrize("code, path", [(128, "exit"), (129, "signal"), (192, "signal"), (193, "exit")])
def test_a_return_code_at_each_edge_of_signal_exits_takes_its_own_path(tmp_path, answers_of, faulty, code, path,
                                                                      capfd):
    """SIGNAL_EXITS's edges: 129 and 192 are a signal (that case alone, run once more, then worker-died), 128 and 193
    an exit (the owner failed on its whole set)."""
    assert SIGNAL_EXITS == (129, 192)
    bad = answers_of[C2] + b"\n"
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)]),
                           ("pack:" + PACK_B, HK_B, False, [("done", {C1: answers_of[C1], C2: bad})])])
    capfd.readouterr()
    voids: dict = {}
    week.score(command_prefix=faulty(f"exit{code}", sha_of(bad)), workers=1, voids=voids)
    want = {C2: "worker-died"} if path == "signal" else {C1: "owner-failed", C2: "failed"}
    assert voids == {"pack:" + PACK_B: {LABEL: want}}
    err = capfd.readouterr().err
    assert f"a worker failed ({path})" in err and f"a worker failed ({'exit' if path == 'signal' else 'signal'})" \
        not in err


def test_a_prefix_that_execs_leaves_no_worker_running_past_its_time(tmp_path, answers_of):
    pids = tmp_path / "pids"
    script = tmp_path / "hang.py"
    script.write_text(f"""import os, sys, time
sys.path.insert(0, {str(CHECKOUT)!r})
from invoera import detscore, weekscore
with open({str(pids)!r}, "a") as f:
    f.write(f"{{os.getpid()}}\\n")
def parts(self, answer):
    if answer.sha256 is not None:
        time.sleep(120)
detscore.CaseScorer.parts = parts
sys.exit(weekscore._worker_main())
""")
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    with pytest.raises(SettleFault):            # the panel's own answers hang too: ours, in the end
        week.score(command_prefix=["/bin/sh", "-c", 'exec "$@"', "sh", sys.executable, "-I", str(script)],
                   workers=1, answer_seconds=2)
    for pid in map(int, pids.read_text().split()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_a_worker_that_cannot_start_is_ours(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    with pytest.raises(SettleFault) as e:
        score_within(week, command_prefix=[str(tmp_path / "no-such-binary")])
    assert e.value.code == "worker"


def test_steps_are_counted_in_order_and_only_where_asked():
    info = {"label": LABEL, "group": "1"}
    task = (LABEL, C1, [("C", "a" * 64, 9)], [("pack:" + PACK_A, None)])     # three steps
    step = lambda n: canonical({"case": C1, "step": n})                           # noqa: E731
    assert weekscore._parse_reply(step(1), task, info, 0) == ("step", 1)
    assert weekscore._parse_reply(step(3), task, info, 2) == ("step", 3)
    for data, done in ((step(1), None), (step(2), 0), (step(1), 1), (step(4), 3), (step(True), 0),
                       (canonical({"case": C2, "step": 1}), 0)):
        with pytest.raises(RecordError):
            weekscore._parse_reply(data, task, info, done)


def test_a_worker_sends_one_step_per_part_of_its_task(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    worker = weekscore._Worker({"blobs": str(week.root / "answers"), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(week.folder), "manifest_sha256": week.manifest}}})
    members = json.loads((week.folder / "score" / "panel" / C2 / "index.json").read_text())["members"]
    task = {"label": LABEL, "case": C2, "panel": members,
            "answers": [["pack:" + PACK_A, sha_of(answers_of[C2])], ["pack:" + PACK_B, None]]}
    sent: list = []
    assert "rows" in json.loads(worker.run(canonical(task), sent.append))
    assert sent == [canonical({"case": C2, "step": n}) for n in range(1, len(members) + 4)]   # R0, panel, 2 owners


def test_a_panel_members_nan_loss_is_ours(tmp_path, answers_of, faulty):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", {})])])
    with pytest.raises(SettleFault) as e:            # the panel's files are the bytes made to give NaN here
        week.score(command_prefix=faulty("nan", hashlib.sha256(answers_of[C2]).hexdigest()))
    assert e.value.code == "scorer"


def test_a_worker_that_fails_on_the_panels_own_answer_is_ours(tmp_path, answers_of, faulty):
    mine = {case: data + b"\n" for case, data in answers_of.items()}        # not the panel's bytes: scored alone fine
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", mine)])])
    with pytest.raises(SettleFault) as e:            # the panel's file for C2 is the bytes made to exit here
        score_within(week, command_prefix=faulty("exit", sha_of(answers_of[C2])), workers=1)
    assert e.value.code == "worker"


def test_a_worker_that_fails_on_r0_alone_is_ours(tmp_path, answers_of, faulty):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    with pytest.raises(SettleFault) as e:
        score_within(week, command_prefix=faulty("exit", "none"))
    assert e.value.code == "worker"


def test_a_packs_nan_loss_is_written_as_float_hex_and_never_raised(tmp_path, answers_of, faulty):
    mine = {case: data + b"\n" for case, data in answers_of.items()}        # not the panel's bytes
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", mine)])])
    got = week.score(command_prefix=faulty("nan", hashlib.sha256(mine[C2]).hexdigest()))
    t2 = [r for r in rows_of(got, "pack:" + PACK_A, C2) if r[1] != "T1"]
    assert t2 and all(r[4] == "nan" for r in t2)
    weekfiles.read_scores(weekfiles.scores_bytes(got), week=W, subnet_tree="1" * 40, network="finney", netuid=123)


def test_the_row_total_of_non_finite_parts():
    assert math_eq(weekscore._total([1.0, float("inf")]), float("inf"))
    assert weekscore._total([float("inf"), float("-inf")]) != weekscore._total([float("inf"), float("-inf")])
    assert weekscore._total([1e308, 1e308]) == float("inf")
    assert weekscore._total([-1e308, -1e308]) == float("-inf")
    assert weekscore._total([0.1, 0.2, 0.3]) == 0.6


def math_eq(a, b):
    return a == b


def test_only_the_no_stockout_queries_are_scored_by_the_float_scorer_when_asked(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    pc = cases.open_set(folder, manifest_sha256=sha).load(C2)
    parsed = answers_mod.parse_answer_file(member_bytes(folder, C2), pc.record)
    only = scores.score_parts(pc.record, parsed, pc.truths, scenarios=weekscore.T1_SCENARIOS)
    every = scores.score_parts(pc.record, parsed, pc.truths)
    assert only and {x.scenario for x in only} == {"no_stockout"}
    assert only == [x for x in every if x.scenario == "no_stockout"]


def test_a_void_panel_answer_is_found_in_the_worker_and_is_ours(tmp_path):
    """The validator checks the panel's bytes against the manifest and the index, and parses each member once, in
    the worker that scores it: a void member there is ours."""
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", {})])])
    vector = Path(__file__).resolve().parent / "vectors" / "cwm-panel" / "bad" / "30-answer-void"
    expected = json.loads((vector / "expected.json").read_text())
    for path, stored in expected["write"].items():
        (week.folder / "score" / "panel" / path).write_bytes((vector / stored).read_bytes())
    manifest = week.folder / "score" / "manifest.jsonl"
    lines = [json.loads(x) for x in manifest.read_text().splitlines()]
    for line in lines:
        line["panel_sha256"] = expected["panel_sha256"].get(line["case"], line["panel_sha256"])
    from tests.test_cases import manifest_bytes
    manifest.write_bytes(manifest_bytes(lines))
    week.manifest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "panel"


def test_an_answer_to_a_case_outside_the_set_is_ours(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False,
                            [("done", {**answers_of, "c_0000000000000001": answers_of[C1]})])])
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "index"


def test_a_champion_closed_by_our_crashes_is_validator_crash_never_incomplete(tmp_path):
    week = Week(tmp_path, [("champion:" + "d" * 64, HK_C, True, [(None, {}), (None, {})]),
                           ("champion:" + CHAMP, HK_A, True, [("exit", {}), (None, {}), (None, {})])])
    assert week.roles["champion:" + "d" * 64]["status"] == "validator-crash"
    assert week.roles["champion:" + CHAMP]["status"] == "validator-crash"
    assert week.roles["champion:" + CHAMP]["attempts"] == {LABEL: ["exit"]}


def _row(case, track, h, part, x):
    return [case, track, h, part, float(x).hex()]


def test_bar_skill_is_exact_from_the_rows_in_closed_form():
    """T2 (parts units and lost, weights 1/2 each), one warm case: R0 2 and 2; T2-share 3 and 3 (skill -1/2),
    T2-choice 1 and 1 (skill 1/2): the bar is T2-choice at 500000 micro, whatever the panel order. T3, two horizons
    are two strata: h=1 skill 1/2 on every part, h=7 skill 0, so the mean is 1/4 (one stratum would give 1/6)."""
    a, b = "c_000000000000000a", "c_000000000000000b"
    r0 = [_row(a, "T2", None, "lost", 2), _row(a, "T2", None, "units", 2)]
    r0 += [_row(b, "T3", h, p, 2 if h == 1 else 4) for h in (1, 7) for p in ("cost", "revenue", "units")]
    obj = {"cases": {a: {"label": LABEL, "group": "1"}, b: {"label": LABEL, "group": "1"}},
           "rows": {"r0": r0,
                    "panel:T2-share": [_row(a, "T2", None, "lost", 3), _row(a, "T2", None, "units", 3)],
                    "panel:T2-choice": [_row(a, "T2", None, "lost", 1), _row(a, "T2", None, "units", 1)],
                    "panel:T3-snaive": [_row(b, "T3", h, p, 1 if h == 1 else 4) for h in (1, 7)
                                        for p in ("cost", "revenue", "units")]}}
    obj["bars"] = weekscore._bars(obj)
    assert obj["bars"] == {"T2": "T2-choice", "T3": "T3-snaive"}
    assert weekscore.bar_skills(obj) == {"T2": {"member": "T2-choice", "skill_micro": 500000},
                                         "T3": {"member": "T3-snaive", "skill_micro": 250000}}


def test_the_row_total_is_correctly_rounded_where_a_compensated_sum_is_not():
    # exact 1 + 2**-53 + 2**-106 lies above the half-way point: correctly rounded it is 1 + 2**-52; a plain or
    # compensated sum rounds 1 + 2**-53 to 1 first and gives 1.0
    assert weekscore._total([1.0, 2.0 ** -53, 2.0 ** -106]) == 1.0 + 2.0 ** -52


def test_a_worker_reports_one_answers_scoring_error_and_scores_the_rest(tmp_path, answers_of, monkeypatch):
    from invoera import detscore
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    bad = answers_of[C1] + b"\n"
    with AnswerStore(tmp_path / "other") as store:
        store.put(bad)
    (week.root / "answers" / f"{hashlib.sha256(bad).hexdigest()}.json").write_bytes(bad)
    orig = detscore.CaseScorer.parts

    def parts(self, answer):
        if answer.sha256 == hashlib.sha256(bad).hexdigest():
            raise RuntimeError("boom")
        return orig(self, answer)
    monkeypatch.setattr(detscore.CaseScorer, "parts", parts)
    worker = weekscore._Worker({"blobs": str(week.root / "answers"), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(week.folder), "manifest_sha256": week.manifest}}})
    task = {"label": LABEL, "case": C1, "panel": [],
            "answers": [["pack:" + PACK_A, hashlib.sha256(answers_of[C1]).hexdigest()],
                        ["pack:" + PACK_B, hashlib.sha256(bad).hexdigest()]]}
    reply = json.loads(worker.run(canonical(task)))
    assert reply["errors"] == ["pack:" + PACK_B] and set(reply["rows"]) == {"r0", "pack:" + PACK_A}


def test_a_tested_retry_our_crashes_cut_keeps_its_first_attempt(tmp_path, answers_of):
    """A deadline, then two crashes of ours on the retry: the pack keeps attempt 1 (complete, [deadline]), and it is
    scored from attempt 1's answers."""
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False,
                            [("deadline", {C1: answers_of[C1]}), (None, {}), (None, {})])])
    role = week.roles["pack:" + PACK_A]
    assert role["status"] == "complete" and role["kept"] == {LABEL: 1} and role["attempts"] == {LABEL: ["deadline"]}
    obj = week.score()
    assert rows_of(obj, "pack:" + PACK_A, C1) != doubled(rows_of(obj, "r0", C1))
    assert rows_of(obj, "pack:" + PACK_A, C2) == doubled(rows_of(obj, "r0", C2))
    weekfiles.scores_bytes(obj)


def test_row_sha_equals_parsed_sha(tmp_path, answers_of, monkeypatch):
    """The parsed answer's sha-256 is the index row's, checked in the worker behind the store's own name check: a
    store reader that returned other bytes is ours (index), never scored."""
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    worker = weekscore._Worker({"blobs": str(week.root / "answers"), "panel_owner": None,
                                "sets": {LABEL: {"folder": str(week.folder), "manifest_sha256": week.manifest}}})
    monkeypatch.setattr(weekscore._Worker, "_blob", lambda self, sha: answers_of[C1] + b" ")
    task = {"label": LABEL, "case": C1, "panel": [],
            "answers": [["pack:" + PACK_A, hashlib.sha256(answers_of[C1]).hexdigest()]]}
    assert json.loads(worker.run(canonical(task))) == {"case": C1, "fault": "index"}


def test_roles_not_on_exactly_the_weeks_sets_are_ours(tmp_path, answers_of):
    week = Week(tmp_path, [("pack:" + PACK_A, HK_A, False, [("done", answers_of)])])
    for role in week.roles.values():
        role["attempts"]["confirm-z"] = ["done"]
    with pytest.raises(SettleFault) as e:
        week.score()
    assert e.value.code == "roles"


def test_read_member_checks_the_index_entry_itself(tmp_path):
    from invoera import panelfmt
    from invoera.panelfmt import PanelError
    folder, _ = _set_with_panel(tmp_path)
    panel = folder / "score" / "panel"
    data = member_bytes(folder, C1)
    sha = hashlib.sha256(data).hexdigest()
    assert panelfmt.read_member(panel, C1, "C", sha, len(data)) == data
    with pytest.raises(PanelError) as e:
        panelfmt.read_member(panel, C1, "C", "0" * 64, len(data))
    assert e.value.code == "answer-hash"
    with pytest.raises(PanelError) as e:
        panelfmt.read_member(panel, C1, "C", sha, len(data) - 1)
    assert e.value.code == "answer-size"
    with pytest.raises(ValueError):
        panelfmt.read_member(panel, "../x", "C", sha, len(data))
