"""Tests for invoera.panelfmt (the cwm-panel/1 format and its reader), invoera.panelset (the panel command), the
panel part of invoera.cases and invoera.scorecheck.bars_from_panel."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from invoera import cases, panelfmt, panelset, scorecheck
from invoera.answers import LIMITS, answer_cap
from invoera.panelfmt import PanelCase, PanelError
from invoera.schema import case_hash, load_case
from invoera.weekrecord import canonical

ROOT = Path(__file__).resolve().parent.parent
VECTORS = ROOT / "tests" / "vectors" / "cwm-panel"
SCHEMA = ROOT / "invoera" / "schema"
META = json.loads((VECTORS / "vectors.json").read_text())
WEEK, TREE, ENV = META["week"], META["tree"], META["env"]
PY = sys.executable


def records():
    out = {}
    for name in ("toy_case.json", "toy_case_1.json"):
        record = load_case(SCHEMA / name)
        out[record.case["case"]] = record
    return out


def vector_cases(mode: str, override: dict | None = None):
    override = override or {}
    return [PanelCase(c["case"], c["case_sha256"],
                      override.get(c["case"], c["panel_sha256"]) if mode == "set" else None,
                      tuple(c["members"]), c["answer_cap"]) for c in META["cases"]]


def apply(vector: Path, tmp: Path) -> tuple[Path, dict]:
    """The vector's folder built from good/ (the harness a second implementation runs too)."""
    expected = json.loads((vector / "expected.json").read_text())
    folder = tmp / "panel"
    shutil.copytree(VECTORS / "good", folder)
    if expected["mode"] == "set":
        (folder / panelfmt.DONE_NAME).unlink()
    for path in expected.get("remove", []):
        (folder / path).unlink()
    for path, stored in expected.get("write", {}).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes((vector / stored).read_bytes())
    for item in expected.get("make", []):
        target = folder / item["path"]
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
        if item["kind"] == "link":
            target.symlink_to(item["to"])
        elif item["kind"] == "fifo":
            os.mkfifo(target)
        elif item["kind"] == "folder":
            target.mkdir()
        elif item["kind"] == "size":
            with open(target, "wb") as f:
                f.truncate(item["size"])
    return folder, expected


def run_vector(folder: Path, expected: dict):
    mode = expected["mode"]
    me = os.getuid()
    owner = me + 1 if expected.get("owner") == "other" else (me if mode == "results" else None)
    panel = panelfmt.read_panel(folder, vector_cases(mode, expected.get("panel_sha256")), week=WEEK, tree=TREE,
                                done="here" if mode == "results" else None, owner=owner)
    if expected.get("check_answers"):
        recs = records()
        panel.check_answers(recs[c] for c in sorted(recs))
    return panel


ALL_VECTORS = sorted([*(VECTORS / "bad").iterdir(), *(VECTORS / "ok").iterdir()])


@pytest.mark.parametrize("vector", ALL_VECTORS, ids=lambda p: p.name)
def test_every_vector_gives_its_expected_verdict_and_code(vector, tmp_path):
    folder, expected = apply(vector, tmp_path)
    if expected["verdict"] == "ok":
        panel = run_vector(folder, expected)
        assert sorted(panel.cases) == sorted(c["case"] for c in META["cases"])
    else:
        with pytest.raises(PanelError) as e:
            run_vector(folder, expected)
        assert e.value.code == expected["code"], str(e.value)


def test_vectors_cover_every_code_and_are_what_the_writer_makes():
    codes = {json.loads((v / "expected.json").read_text())["code"] for v in (VECTORS / "bad").iterdir()}
    assert codes == set(panelfmt.PANEL_CODES)
    got = subprocess.run([PY, str(ROOT / "tools" / "make_panel_vectors.py"), "--check"], cwd=ROOT)
    assert got.returncode == 0, "tests/vectors/cwm-panel differs from what tools/make_panel_vectors.py writes"


def test_vector_metadata_is_what_the_code_computes():
    recs = records()
    for c in META["cases"]:
        record = recs[c["case"]]
        assert c["case_sha256"] == case_hash(record.case)
        assert tuple(c["members"]) == panelfmt.panel_members(record)
        assert c["answer_cap"] == answer_cap(record)
    pcs = vector_cases("results")
    assert META["total_cap"] == panelfmt.total_cap(pcs, True) and META["done_cap"] == panelfmt.done_cap(pcs)


# The members, frozen with the format.

def test_the_member_list_is_the_panels_and_frozen_with_the_format():
    from invoera.baselines import entries, panel
    assert dict(panelfmt.MEMBERS) == {"T1": tuple(panel.METHODS), **{t: tuple(v) for t, v in
                                                                     entries.TRACK_ENTRIES.items()}}
    names = [m for _, ms in panelfmt.MEMBERS for m in ms]
    assert len(names) == 12 and len({n.lower() for n in names}) == 12
    assert all(panelfmt._MEMBER_FILE.fullmatch(f"{n}.json") for n in names)
    assert "index" not in {n.lower() for n in names}


def test_panel_members_by_the_tracks_a_case_asks():
    recs = records()
    assert panelfmt.panel_members(recs["c_5d0c47e21a9b3f86"]) == ("C", "B1", "B2", "B3")
    assert len(panelfmt.panel_members(recs["c_8e3b19d04f6a2c75"])) == 12


def test_panel_case_refuses_a_case_sha_that_is_not_the_records():
    record = records()["c_5d0c47e21a9b3f86"]
    with pytest.raises(ValueError):
        panelfmt.panel_case(record, "0" * 64)
    with pytest.raises(ValueError):
        panelfmt.panel_case(record, case_hash(record.case), "A" * 64)


# The index and done.json bytes.

def _pc():
    record = records()["c_5d0c47e21a9b3f86"]
    return panelfmt.panel_case(record, case_hash(record.case))


def _members(pc, data=b'{"x":1}'):
    sha = hashlib.sha256(data).hexdigest()
    return [(n, sha, len(data)) for n in pc.members]


def test_index_bytes_are_weekrecord_canonical_with_the_final_newline():
    pc = _pc()
    data = panelfmt.index_bytes(pc, week=WEEK, tree=TREE, env=ENV, members=_members(pc))
    assert data.endswith(b"}\n") and not data.endswith(b"\n\n")
    assert data == canonical(json.loads(data))
    members, env = panelfmt.parse_index(data, pc, week=WEEK, tree=TREE)
    assert env == ENV and members == tuple(_members(pc))


def test_the_writer_refuses_what_the_reader_would_refuse():
    pc = _pc()
    with pytest.raises(ValueError):
        panelfmt.index_bytes(pc, week=WEEK, tree=TREE, env={**ENV, "threads": 0}, members=_members(pc))
    with pytest.raises(ValueError):
        panelfmt.index_bytes(pc, week=WEEK, tree=TREE, env=ENV, members=_members(pc)[:-1])
    with pytest.raises(ValueError):
        panelfmt.done_bytes(week=WEEK, tree=TREE, env={**ENV, "cpu": "x"}, files=[])


@pytest.mark.parametrize("week, ok", [(0, True), (2 ** 31 - 1, True), (2 ** 31, False), (-1, False),
                                      (True, False), (1.0, False)])
def test_the_week_bound(week, ok):
    pc = _pc()
    if ok:
        data = panelfmt.index_bytes(pc, week=week, tree=TREE, env=ENV, members=_members(pc))
        panelfmt.parse_index(data, pc, week=week, tree=TREE)
    else:
        with pytest.raises(ValueError):
            panelfmt.index_bytes(pc, week=week, tree=TREE, env=ENV, members=_members(pc))


def test_a_week_given_as_true_never_matches_week_1():
    pc = _pc()
    obj = json.loads(panelfmt.index_bytes(pc, week=1, tree=TREE, env=ENV, members=_members(pc)))
    obj["week"] = True
    with pytest.raises(PanelError) as e:
        panelfmt.parse_index(canonical(obj), pc, week=1, tree=TREE)
    assert e.value.code == "index-week"


@pytest.mark.parametrize("change, why", [
    ({"lock": "A" * 64}, "lock"), ({"packages": [["b", "1"], ["a", "1"]]}, "sorted"),
    ({"packages": [["a", "1"], ["a", "2"]]}, "once"), ({"packages": [["a", "1+cpu"]]}, "grammar"),
    ({"packages": [[f"p{i:02d}", "1"] for i in range(25)]}, "at most"), ({"packages": [["a" * 33, "1"]]}, "grammar"),
    ({"packages": [["a", "1" * 25]]}, "grammar"), ({"python": "3.10.1"}, "python"),
    ({"machine": "arm64"}, "machine"), ({"cpu": "0123"}, "cpu"), ({"libc": "glibc"}, "libc"),
    ({"threads": 0}, "threads"), ({"threads": 257}, "threads"), ({"threads": True}, "threads"),
])
def test_env_rules(change, why):
    assert panelfmt.check_env(ENV) is None
    assert why in panelfmt.check_env({**ENV, **change})
    assert "keys" in panelfmt.check_env({k: v for k, v in ENV.items() if k != "libc"})


LARGEST_ENV = {**ENV, "packages": [[("p%02d" % i) + "x" * 29, "9" * 24] for i in range(24)],
               "libc": "glibc-999.999.999", "python": "3.13.99"}


def test_the_largest_valid_index_fits_its_cap():
    assert panelfmt.check_env(LARGEST_ENV) is None
    names = tuple(m for _, ms in panelfmt.MEMBERS for m in ms)
    pc = PanelCase("c_" + "f" * 16, "f" * 64, None, names, LIMITS["answer_max_bytes"])
    data = panelfmt.index_bytes(pc, week=panelfmt.WEEK_MAX, tree=TREE, env=LARGEST_ENV,
                                members=[(n, "f" * 64, LIMITS["answer_max_bytes"]) for n in names])
    assert len(data) <= panelfmt.INDEX_MAX


def test_the_done_cap_holds_the_largest_done_json_for_a_made_up_count():
    n_cases = 37                                           # made up: not any real set's size
    pcs = [PanelCase(f"c_{i:016x}", "a" * 64, None, tuple(m for _, ms in panelfmt.MEMBERS for m in ms), 1)
           for i in range(n_cases)]
    longest = max((m for _, ms in panelfmt.MEMBERS for m in ms), key=len)
    files = [(f"{pc.case}/{name}.json", "f" * 64, LIMITS["answer_max_bytes"])
             for pc in pcs for name in (*pc.members, longest)][:sum(1 + len(pc.members) for pc in pcs)]
    env = LARGEST_ENV
    biggest = panelfmt.done_bytes(week=panelfmt.WEEK_MAX, tree=TREE, env=env, files=files)
    assert len(biggest) <= panelfmt.done_cap(pcs)
    assert len(canonical({"env": env, "files": [], "format": panelfmt.DONE_FORMAT, "subnet_tree": TREE,
                          "week": panelfmt.WEEK_MAX})) <= panelfmt.DONE_HEAD_MAX
    one = canonical([f"c_{0:016x}/{longest}.json", "f" * 64, LIMITS["answer_max_bytes"]]) .rstrip(b"\n") + b","
    assert len(one) == 113 <= panelfmt.DONE_ENTRY_MAX


def test_a_done_json_one_byte_over_its_cap_is_refused_before_it_is_parsed(tmp_path):
    pcs = vector_cases("results")
    folder = tmp_path / "p"
    shutil.copytree(VECTORS / "good", folder)
    size = (folder / panelfmt.DONE_NAME).stat().st_size
    with open(folder / panelfmt.DONE_NAME, "ab") as f:
        f.write(b" " * (panelfmt.done_cap(pcs) + 1 - size))
    with pytest.raises(PanelError) as e:
        panelfmt.read_panel(folder, pcs, week=WEEK, tree=TREE, done="here", owner=os.getuid())
    assert e.value.code == "done" and "over" in str(e.value)


def test_the_total_cap_at_its_bound_and_one_past_it(tmp_path):
    pcs = [PanelCase("c_00000000000000aa", "a" * 64, None, ("C", "B1", "B2", "B3"), 10)]
    for extra, code in ((0, "index-bytes"), (1, "panel-total")):
        folder = tmp_path / f"p{extra}"
        (folder / pcs[0].case).mkdir(parents=True)
        for name in pcs[0].members:
            (folder / pcs[0].case / f"{name}.json").write_bytes(b"x" * 10)
        with open(folder / pcs[0].case / "index.json", "wb") as f:
            f.truncate(panelfmt.INDEX_MAX + extra)
        with pytest.raises(PanelError) as e:
            panelfmt.read_panel(folder, pcs, week=WEEK, tree=TREE)
        assert e.value.code == code


def test_the_total_is_checked_from_fstat_before_any_byte_is_read(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "bad" / "10-total", tmp_path)
    reads = []
    real = os.read
    monkeypatch.setattr(os, "read", lambda fd, n: reads.append(n) or real(fd, n))
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == "panel-total" and reads == []


# The reader's behaviour beyond the vectors.

def test_a_file_that_grows_after_fstat_is_refused(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "ok" / "35-good-set", tmp_path)
    real = os.read
    target = folder / META["cases"][1]["case"] / "T3-ets.json"
    ino = target.stat().st_ino

    def growing(fd, n):
        data = real(fd, n)
        if os.fstat(fd).st_ino == ino and data:
            return data + b" "
        return data
    monkeypatch.setattr(os, "read", growing)
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == "answer-size"


def test_a_folder_inside_owned_by_another_user_is_refused(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "ok" / "34-good-results", tmp_path)
    case = META["cases"][0]["case"]
    real = os.stat

    def stat_as_other(path, *a, **k):            # a case folder of another uid; no file in it is read as such
        info = real(path, *a, **k)
        if path == case and k.get("dir_fd") is not None:
            fields = list(info)
            fields[4] = os.getuid() + 1
            return os.stat_result(fields)
        return info
    monkeypatch.setattr(os, "stat", stat_as_other)
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == "panel-owner" and case in str(e.value)


def test_an_over_count_folder_is_refused_before_any_entry_is_looked_at(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "bad" / "06c-extra-count-before-entry", tmp_path)
    looked = []
    real = os.stat
    monkeypatch.setattr(os, "stat", lambda path, *a, **k: (looked.append(path) if k.get("dir_fd") is not None
                                                          else None) or real(path, *a, **k))
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == "panel-extra" and looked == []


def test_a_file_over_its_limit_is_refused_before_any_byte_is_read(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "bad" / "15-index-size", tmp_path)
    reads = []
    real = os.read
    monkeypatch.setattr(os, "read", lambda fd, n: reads.append(n) or real(fd, n))
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == "index-size" and reads == []


def test_bars_refuse_a_panel_whose_members_are_not_the_cases(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    got = cases.open_set(folder, manifest_sha256=sha)
    panel = got.read_panel(week=WEEK, tree=TREE)

    class Fewer:                                  # a panel object that drops a member (our wiring gone wrong)
        def members(self, case):
            return panel.members(case)[:-1]

        def parsed(self, *a):
            raise AssertionError("an answer was read")
    with pytest.raises(PanelError) as e:
        scorecheck.bars_from_panel(list(got), Fewer())
    assert e.value.code == "index-members"


def test_a_link_on_the_way_to_the_folder_is_refused(tmp_path):
    shutil.copytree(VECTORS / "good", tmp_path / "real" / "panel")
    (tmp_path / "via").symlink_to(tmp_path / "real")
    with pytest.raises(PanelError) as e:
        panelfmt.read_panel(tmp_path / "via" / "panel", vector_cases("results"), week=WEEK, tree=TREE, done="here",
                            owner=os.getuid())
    assert e.value.code == "panel-entry"


def test_owner_is_required_where_the_writer_is_another_user(tmp_path):
    with pytest.raises(ValueError):
        panelfmt.read_panel(VECTORS / "good", vector_cases("results"), week=WEEK, tree=TREE, done="here")
    with pytest.raises(ValueError):
        panelfmt.read_panel(VECTORS / "good", vector_cases("set"), week=WEEK, tree=TREE, done=VECTORS / "good")


def test_pass_four_checks_a_copied_set_against_the_makers_own_done_json(tmp_path):
    maker = tmp_path / "maker"
    shutil.copytree(VECTORS / "good", maker)
    copy = tmp_path / "set" / "panel"
    shutil.copytree(VECTORS / "good", copy)
    (copy / panelfmt.DONE_NAME).unlink()
    me = os.getuid()
    panelfmt.read_panel(copy, vector_cases("set"), week=WEEK, tree=TREE, done=maker, done_owner=me)
    with pytest.raises(PanelError) as e:
        panelfmt.read_panel(copy, vector_cases("set"), week=WEEK, tree=TREE, done=maker, done_owner=me + 1)
    assert e.value.code == "panel-owner"
    case = META["cases"][0]["case"]
    (copy / case / "B1.json").rename(copy / case / "c.json")    # a member file under another name: the owner
    with pytest.raises(PanelError) as e:                        # fault comes first
        panelfmt.read_panel(copy, vector_cases("set"), week=WEEK, tree=TREE, done=maker, done_owner=me + 1)
    assert e.value.code == "panel-owner"
    (copy / case / "c.json").rename(copy / case / "B1.json")
    data = (copy / case / "B1.json").read_bytes()
    (copy / case / "B1.json").write_bytes(data[:-1] + (b"]" if data[-1:] != b"]" else b"}"))
    with pytest.raises(PanelError) as e:                   # the copy changed after the maker's done.json
        panelfmt.read_panel(copy, vector_cases("set"), week=WEEK, tree=TREE, done=maker, done_owner=me)
    assert e.value.code in ("answer-hash", "done")


def test_the_same_fault_whatever_the_listing_order(tmp_path, monkeypatch):
    folder, expected = apply(VECTORS / "bad" / "31-two-faults-in-case-order", tmp_path)
    real = os.scandir

    class Reversed:
        def __init__(self, fd):
            self.it = list(real(fd))[::-1]

        def __enter__(self):
            return iter(self.it)

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(os, "scandir", Reversed)
    with pytest.raises(PanelError) as e:
        run_vector(folder, expected)
    assert e.value.code == expected["code"]


def test_a_member_changed_after_read_panel_is_refused_when_used(tmp_path):
    folder, expected = apply(VECTORS / "ok" / "35-good-set", tmp_path)
    panel = run_vector(folder, expected)
    case = META["cases"][1]["case"]
    assert panel.member_bytes(case, "T3-ets") == (folder / case / "T3-ets.json").read_bytes()
    (folder / case / "T3-ets.json").write_bytes(b"null")
    with pytest.raises(PanelError) as e:
        panel.member_bytes(case, "T3-ets")
    assert e.value.code == "answer-size"


def test_a_member_replaced_by_a_link_after_read_panel_is_refused_when_used(tmp_path):
    folder, expected = apply(VECTORS / "ok" / "35-good-set", tmp_path)
    panel = run_vector(folder, expected)
    case = META["cases"][1]["case"]
    target = folder / case / "T3-ets.json"
    copy = tmp_path / "same.json"
    copy.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(copy)
    with pytest.raises(PanelError) as e:
        panel.member_bytes(case, "T3-ets")
    assert e.value.code == "panel-entry"


def test_parsed_is_bound_to_the_manifest_case_and_a_void_answer_is_ours(tmp_path):
    folder, expected = apply(VECTORS / "ok" / "35-good-set", tmp_path)
    panel = run_vector(folder, expected)
    recs = records()
    a, b = sorted(recs)
    got = panel.parsed(b, "T4-sim", recs[b])
    assert got.void is None and got.case_sha256 == META["cases"][1]["case_sha256"]
    with pytest.raises(ValueError) as wiring:
        panel.parsed(b, "T4-sim", recs[a])
    assert type(wiring.value) is ValueError                # our wiring, refused before the file is read
    with pytest.raises(ValueError, match="one record per case"):
        panel.check_answers([recs[a]])                    # a record short
    folder, expected = apply(VECTORS / "bad" / "30-answer-void", tmp_path / "v")
    expected = {**expected, "check_answers": False}
    panel = run_vector(folder, expected)
    with pytest.raises(PanelError) as e:
        panel.check_answers(recs[c] for c in sorted(recs))
    assert e.value.code == "answer-void"
    with pytest.raises(ValueError):
        panel.check_answers([recs[b]])


def test_errors_are_one_bounded_printable_line(tmp_path):
    folder = tmp_path / "p"
    shutil.copytree(VECTORS / "good", folder)
    (folder / ("\x1b[31m" + "n" * 240)).write_bytes(b"")
    (folder / panelfmt.DONE_NAME).unlink()
    with pytest.raises(PanelError) as e:
        panelfmt.read_panel(folder, vector_cases("results"), week=WEEK, tree=TREE, done="here", owner=os.getuid())
    text = str(e.value)
    assert "\x1b" not in text and "\n" not in text and len(text) <= panelfmt.MESSAGE_MAX


def test_a_panel_is_made_only_by_read_panel():
    with pytest.raises(TypeError):
        panelfmt.Panel("x", {}, {}, None, {})


# The tree hash.

def test_tree_hash_is_gits_on_a_plain_extract(tmp_path):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout to compare with")
    out = tmp_path / "x"
    out.mkdir()
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)
    tree = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD^{tree}"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert panelfmt.tree_hash(out) == tree
    (out / "invoera" / "numpy.py").write_text("")
    assert panelfmt.tree_hash(out) != tree


def test_tree_hash_on_a_small_folder_and_its_refusals(tmp_path):
    root = tmp_path / "t"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.py").write_bytes(b"x = 1\n")
    (root / "b.txt").write_bytes(b"")
    (root / "a.txt").write_bytes(b"sorted before the folder a, as git sorts it\n")
    (root / "run.sh").write_bytes(b"#!/bin/sh\n")
    os.chmod(root / "run.sh", 0o755)
    assert panelfmt.tree_hash(root) == _git_tree(root)
    (root / "empty").mkdir()
    with pytest.raises(panelfmt.CheckoutError):
        panelfmt.tree_hash(root)
    (root / "empty").rmdir()
    (root / "l").symlink_to("b.txt")
    with pytest.raises(panelfmt.CheckoutError):
        panelfmt.tree_hash(root)


def _git_tree(root: Path) -> str:
    """The tree git writes for the files under root (a copy, so root holds no .git)."""
    if shutil.which("git") is None:
        pytest.skip("needs git to compare with")
    work = root.parent / "git-copy"
    shutil.copytree(root, work, symlinks=True)
    env = {"HOME": str(root.parent), "PATH": os.environ.get("PATH", ""), "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q"], cwd=work, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=work, check=True, env=env)
    return subprocess.run(["git", "write-tree"], cwd=work, capture_output=True, text=True, check=True,
                          env=env).stdout.strip()


# The loader: a manifest of the second form and the panel folder.

def _set_with_panel(tmp_path, *, panel=True, keys_on_all=True):
    from tests.test_cases import manifest_bytes, toy
    folder = tmp_path / "w-set"
    (folder / "cases").mkdir(parents=True)
    (folder / "score" / "truths").mkdir(parents=True)
    lines = []
    for case_name, truth_name, group in (("toy_case.json", "toy_truth.json", "1"),
                                         ("toy_case_1.json", "toy_truth_1.json", "2")):
        case, truth = toy(case_name, truth_name)
        cid = case["case"]
        (folder / "cases" / f"{cid}.json").write_text(json.dumps(case))
        (folder / "score" / "truths" / f"{cid}.json").write_bytes(
            json.dumps(truth, sort_keys=True, separators=(",", ":")).encode())
        from invoera.schema import truth_hash
        meta = next(c for c in META["cases"] if c["case"] == cid)
        line = {"case": cid, "case_sha256": case_hash(case), "truth_sha256": truth_hash(truth), "group": group,
                "cold": False}
        if keys_on_all or not lines:
            line["panel_sha256"] = meta["panel_sha256"]
        lines.append(line)
    data = manifest_bytes(sorted(lines, key=lambda x: x["case"]))
    (folder / "score" / "manifest.jsonl").write_bytes(data)
    if panel:
        shutil.copytree(VECTORS / "good", folder / "score" / "panel")
        (folder / "score" / "panel" / panelfmt.DONE_NAME).unlink()
    return folder, hashlib.sha256(data).hexdigest()


def test_a_set_with_a_panel_is_read_whole_and_its_bars_come_from_the_stored_files(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    got = cases.open_set(folder, manifest_sha256=sha)
    assert all(line.panel_sha256 for line in got.lines)
    panel = got.read_panel(week=WEEK, tree=TREE)
    bars = scorecheck.bars_from_panel(list(got), panel)
    assert set(bars) == {"T1", "T2", "T3", "T4"}
    for track, (skill, member) in bars.items():
        assert type(skill) is int and panelfmt.MEMBER_TRACK[member] == track
    with pytest.raises(PanelError):
        got.read_panel(week=WEEK + 1, tree=TREE)
    with pytest.raises(PanelError):
        got.read_panel(week=WEEK, tree="6" * 40)


def test_a_void_member_refuses_the_set_when_its_panel_is_read(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    vector = VECTORS / "bad" / "30-answer-void"
    expected = json.loads((vector / "expected.json").read_text())
    for path, stored in expected["write"].items():
        (folder / "score" / "panel" / path).write_bytes((vector / stored).read_bytes())
    manifest = folder / "score" / "manifest.jsonl"
    lines = [json.loads(x) for x in manifest.read_text().splitlines()]
    for line in lines:
        line["panel_sha256"] = expected["panel_sha256"].get(line["case"], line["panel_sha256"])
    from tests.test_cases import manifest_bytes
    manifest.write_bytes(manifest_bytes(lines))
    got = cases.open_set(folder, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(PanelError) as e:
        got.read_panel(week=WEEK, tree=TREE)
    assert e.value.code == "answer-void"


def test_bars_never_compute_the_panel(tmp_path, monkeypatch):
    folder, sha = _set_with_panel(tmp_path)
    got = cases.open_set(folder, manifest_sha256=sha)
    panel = got.read_panel(week=WEEK, tree=TREE)

    def never(*a, **k):
        raise AssertionError("the panel was computed")
    monkeypatch.setattr(scorecheck, "panel_answer", never)
    monkeypatch.setattr(scorecheck, "panel_parsed", never)
    import inspect
    assert "allow_missing" not in inspect.signature(scorecheck.bars_from_panel).parameters
    assert scorecheck.bars_from_panel(list(got), panel)


def test_each_member_is_judged_on_its_own_track_only(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    got = cases.open_set(folder, manifest_sha256=sha)
    panel = got.read_panel(week=WEEK, tree=TREE)
    bars = scorecheck.bars_from_panel(list(got), panel)
    # every member holds the same answer file here, so on each track the first member in panel order wins the tie
    assert {t: m for t, (_, m) in bars.items()} == {"T1": "C", "T2": "T2-share", "T3": "T3-snaive", "T4": "T4-clim"}


def test_a_set_whose_cases_hold_only_t1_queries_has_only_a_t1_bar(tmp_path):
    folder, sha = _set_with_panel(tmp_path)
    got = cases.open_set(folder, manifest_sha256=sha)
    panel = got.read_panel(week=WEEK, tree=TREE)
    only_t1 = [pc for pc in got if {panelfmt.TRACK[q["scenario"]] for q in pc.record.queries} == {"T1"}]
    assert len(only_t1) == 1 and panel.members(only_t1[0].case) == ("C", "B1", "B2", "B3")
    bars = scorecheck.bars_from_panel(only_t1, panel)      # members of T2 to T4 answer no case: no bar, no error
    assert set(bars) == {"T1"} and bars["T1"][1] == "C" and type(bars["T1"][0]) is int


def test_the_manifest_forms_and_the_panel_folder(tmp_path):
    folder, sha = _set_with_panel(tmp_path / "a", keys_on_all=False)
    with pytest.raises(cases.SetError, match="same keys"):
        cases.open_set(folder, manifest_sha256=sha)
    folder, sha = _set_with_panel(tmp_path / "b", panel=False)
    with pytest.raises(cases.SetError, match="panel: missing"):
        cases.open_set(folder, manifest_sha256=sha)
    from tests.test_cases import write_set
    plain = write_set(tmp_path / "c")
    (plain / "score" / "panel").mkdir()
    data = (plain / "score" / "manifest.jsonl").read_bytes()
    with pytest.raises(cases.SetError, match="does not name"):
        cases.open_set(plain, manifest_sha256=hashlib.sha256(data).hexdigest())
    (plain / "score" / "panel").rmdir()
    opened = cases.open_set(plain, manifest_sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(cases.SetError, match="pins no panel"):
        opened.read_panel(week=WEEK, tree=TREE)


def test_a_panel_sha_with_bad_hex_is_refused_in_the_manifest():
    line = {"case": "c_0123456789abcdef", "case_sha256": "a" * 64, "truth_sha256": "b" * 64, "group": "1",
            "cold": False, "panel_sha256": "C" * 64}
    with pytest.raises(cases.SetError, match="panel_sha256"):
        cases.parse_manifest((json.dumps(line) + "\n").encode())


# The command.

def _cases_folder(tmp_path):
    folder = tmp_path / "cases"
    folder.mkdir()
    for record in records().values():
        name = "toy_case.json" if record.case["case"] == "c_5d0c47e21a9b3f86" else "toy_case_1.json"
        (folder / f"{record.case['case']}.json").write_bytes((SCHEMA / name).read_bytes())
    return folder


def _toy_answer(name, record, seed):
    file = "toy_answer.json" if record.case["case"] == "c_5d0c47e21a9b3f86" else "toy_answer_1.json"
    return json.loads((SCHEMA / file).read_text())


def test_make_writes_the_layout_and_a_second_run_writes_nothing(tmp_path):
    src = _cases_folder(tmp_path)
    out = tmp_path / "out"
    first = panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    good = tmp_path / "good"
    shutil.copytree(VECTORS / "good", good)
    assert _tree_bytes(out) == _tree_bytes(good)           # the command's folder is the good vector, byte for byte
    stamp = {p: p.stat().st_mtime_ns for p in out.rglob("*")}
    assert panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=None) == first
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*")} == stamp


def _tree_bytes(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_make_twice_gives_the_same_bytes_and_an_unfinished_folder_is_made_again(tmp_path):
    src = _cases_folder(tmp_path)
    panelset.make(src, tmp_path / "o1", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    (tmp_path / "o2" / "c_5d0c47e21a9b3f86").mkdir(parents=True)
    (tmp_path / "o2" / "c_5d0c47e21a9b3f86" / "C.json").write_bytes(b"half")
    panelset.make(src, tmp_path / "o2", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert _tree_bytes(tmp_path / "o1") == _tree_bytes(tmp_path / "o2")


@pytest.mark.parametrize("plant", ["foreign-top", "foreign-in-case", "link-in-case", "link-top", "other-name",
                                   "tmp-folder"])
def test_make_removes_only_its_own_unfinished_folder(tmp_path, plant):
    src = _cases_folder(tmp_path)
    out = tmp_path / "out"
    case = out / "c_5d0c47e21a9b3f86"
    case.mkdir(parents=True)
    (case / "C.json").write_bytes(b"half")
    (out / ".done.json.tmp").write_bytes(b"x")
    keep = tmp_path / "important.txt"
    keep.write_bytes(b"keep me")
    if plant == "foreign-top":
        victim = out / "important.txt"
        victim.write_bytes(b"keep me")
    elif plant == "foreign-in-case":
        victim = case / "notes.txt"
        victim.write_bytes(b"keep me")
    elif plant == "link-in-case":
        victim = case / "B1.json"
        victim.symlink_to(keep)
    elif plant == "link-top":
        victim = out / "c_8e3b19d04f6a2c75"
        victim.symlink_to(tmp_path)
    elif plant == "tmp-folder":
        (out / ".done.json.tmp").unlink()
        victim = out / ".done.json.tmp"
        victim.mkdir()
    else:
        victim = out / "c_8e3b19d04f6a2c75.old"
        victim.mkdir()
    with pytest.raises(panelset.Refused, match="did not write: nothing removed"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert victim.is_symlink() or victim.exists()
    assert (case / "C.json").read_bytes() == b"half" and (out / ".done.json.tmp").exists()
    assert keep.read_bytes() == b"keep me"


def test_make_removes_nothing_in_an_out_folder_owned_by_another_user(tmp_path, monkeypatch):
    src = _cases_folder(tmp_path)
    out = tmp_path / "out"
    (out / "c_5d0c47e21a9b3f86").mkdir(parents=True)
    (out / "c_5d0c47e21a9b3f86" / "C.json").write_bytes(b"half")
    ino = out.stat().st_ino
    real = os.fstat

    def as_other(fd):
        info = real(fd)
        if info.st_ino == ino:
            fields = list(info)
            fields[4] = os.getuid() + 1
            return os.stat_result(fields)
        return info
    monkeypatch.setattr(os, "fstat", as_other)
    with pytest.raises(panelset.Refused, match="owned by another user"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    monkeypatch.undo()
    assert (out / "c_5d0c47e21a9b3f86" / "C.json").exists()


def _unfinished_out(tmp_path):
    out = tmp_path / "out"
    case = out / "c_5d0c47e21a9b3f86"
    case.mkdir(parents=True)
    (case / "C.json").write_bytes(b"half")
    (out / ".done.json.tmp").write_bytes(b"x")
    return out, case


def test_a_folder_changed_while_it_is_checked_or_removed_stops_with_refused(tmp_path, monkeypatch):
    src = _cases_folder(tmp_path)
    out, case = _unfinished_out(tmp_path)
    real_stat, real_rmdir = os.stat, os.rmdir

    for error in (FileNotFoundError(2, "gone"), NotADirectoryError(20, "swapped")):
        def vanished(name, *a, **k):     # an entry gone or swapped between the listing and its stat
            if name == "C.json":
                raise error
            return real_stat(name, *a, **k)
        monkeypatch.setattr(os, "stat", vanished)
        with pytest.raises(panelset.Refused, match="changed while it was checked: nothing removed"):
            panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
        assert (case / "C.json").exists() and (out / ".done.json.tmp").exists()
    monkeypatch.setattr(os, "stat", real_stat)

    def refilled(name, *a, **k):         # a file put back into a case folder before it is removed
        if name == case.name:
            raise OSError(39, "Directory not empty")
        return real_rmdir(name, *a, **k)
    monkeypatch.setattr(os, "rmdir", refilled)
    with pytest.raises(panelset.Refused, match="changed while it was removed: stopped"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)


def test_the_last_removal_goes_through_the_parent_and_spares_a_swapped_in_folder(tmp_path, monkeypatch):
    src = _cases_folder(tmp_path)
    out, case = _unfinished_out(tmp_path)
    real_rmdir, calls = os.rmdir, []

    def swap(name, *a, **k):              # once the case folder is gone, out is renamed and an empty one put there
        calls.append((name, k.get("dir_fd")))
        real_rmdir(name, *a, **k)
        if name == case.name:
            out.rename(tmp_path / "moved")
            out.mkdir()
    monkeypatch.setattr(os, "rmdir", swap)
    with pytest.raises(panelset.Refused, match="changed while it was removed: stopped"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert out.is_dir() and (tmp_path / "moved").is_dir()      # neither the swapped-in folder nor ours is removed
    assert all(fd is not None for _, fd in calls)              # no removal by path

    monkeypatch.setattr(os, "rmdir", lambda name, *a, **k: (calls.append((name, k.get("dir_fd"))),
                                                            real_rmdir(name, *a, **k))[1])
    shutil.rmtree(tmp_path / "moved")
    out.rmdir()
    out, case = _unfinished_out(tmp_path)
    calls.clear()
    panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert calls[-1][0] == "out" and calls[-1][1] is not None   # out itself, by name, through its parent's descriptor
    assert (out / panelfmt.DONE_NAME).exists()


def test_a_folder_opened_as_out_must_be_the_one_its_parent_names(tmp_path, monkeypatch):
    src = _cases_folder(tmp_path)
    out, case = _unfinished_out(tmp_path)
    other = tmp_path / "other"
    (other / "c_5d0c47e21a9b3f86").mkdir(parents=True)
    (other / "c_5d0c47e21a9b3f86" / "C.json").write_bytes(b"keep")
    real_open = panelfmt._open_folder
    monkeypatch.setattr(panelfmt, "_open_folder", lambda path, *a: real_open(other if Path(path) == out else path, *a))
    with pytest.raises(panelset.Refused, match="changed while it was checked: nothing removed"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert (other / "c_5d0c47e21a9b3f86" / "C.json").read_bytes() == b"keep" and (case / "C.json").exists()


def test_an_out_named_dot_or_dot_dot_is_refused_before_anything(tmp_path):
    with pytest.raises(panelset.Refused, match="--out must name a folder"):
        panelset._remove_unfinished(Path(tmp_path) / "x" / "..")
    with pytest.raises(panelset.Refused, match="--out must name a folder"):
        panelset._remove_unfinished(Path("/"))


@pytest.mark.parametrize("who", ["c_5d0c47e21a9b3f86", "C.json", ".done.json.tmp"])
def test_make_removes_nothing_owned_by_another_user(tmp_path, monkeypatch, who):
    src = _cases_folder(tmp_path)
    out = tmp_path / "out"
    (out / "c_5d0c47e21a9b3f86").mkdir(parents=True)
    (out / "c_5d0c47e21a9b3f86" / "C.json").write_bytes(b"half")
    (out / ".done.json.tmp").write_bytes(b"x")
    real = os.stat

    def as_other(path, *a, **k):
        info = real(path, *a, **k)
        if path == who and k.get("dir_fd") is not None:
            fields = list(info)
            fields[4] = os.getuid() + 1
            return os.stat_result(fields)
        return info
    monkeypatch.setattr(os, "stat", as_other)
    with pytest.raises(panelset.Refused, match="nothing removed"):
        panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    monkeypatch.undo()
    assert (out / "c_5d0c47e21a9b3f86" / "C.json").exists() and (out / ".done.json.tmp").exists()


def test_make_refuses_an_out_that_is_a_file_or_a_link(tmp_path):
    src = _cases_folder(tmp_path)
    (tmp_path / "f").write_bytes(b"keep me")
    with pytest.raises(panelset.Refused):
        panelset.make(src, tmp_path / "f", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert (tmp_path / "f").read_bytes() == b"keep me"
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").write_bytes(b"keep me")
    (tmp_path / "l").symlink_to(tmp_path / "d")
    with pytest.raises(panelset.Refused):
        panelset.make(src, tmp_path / "l", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    assert (tmp_path / "d" / "x").read_bytes() == b"keep me"


def test_make_writes_files_0640_and_folders_0750_whatever_the_umask(tmp_path):
    src = _cases_folder(tmp_path)
    old = os.umask(0o077)
    try:
        panelset.make(src, tmp_path / "out", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    finally:
        os.umask(old)
    out = tmp_path / "out"
    modes = {p.relative_to(out).as_posix(): p.stat().st_mode & 0o7777 for p in [out, *out.rglob("*")]}
    assert modes["."] == 0o750
    for path, mode in modes.items():
        if path != ".":
            assert mode == (0o750 if (out / path).is_dir() else 0o640), path


def test_make_refuses_a_done_json_that_does_not_check_and_removes_nothing(tmp_path):
    src = _cases_folder(tmp_path)
    out = tmp_path / "out"
    panelset.make(src, out, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
    with pytest.raises(panelset.Refused):
        panelset.make(src, out, week=WEEK + 1, tree=TREE, env=ENV, answer=_toy_answer)
    assert (out / panelfmt.DONE_NAME).exists()


def test_make_stops_on_a_void_answer_of_ours(tmp_path):
    src = _cases_folder(tmp_path)

    def void(name, record, seed):
        return {"format": "cwm-answer/1", "case": "c_ffffffffffffffff", "answers": []}
    with pytest.raises(panelset.Refused, match="our fault"):
        panelset.make(src, tmp_path / "out", week=WEEK, tree=TREE, env=ENV, answer=void)
    assert not (tmp_path / "out" / panelfmt.DONE_NAME).exists()


@pytest.mark.parametrize("name", ["notes.txt", "c_0123.json", "C_5D0C47E21A9B3F86.json"])
def test_make_reads_only_case_files(tmp_path, name):
    src = _cases_folder(tmp_path)
    (src / name).write_text("{}")
    with pytest.raises(panelset.Refused, match="not a case file"):
        panelset.make(src, tmp_path / "out", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)


def test_make_refuses_a_good_case_under_another_name(tmp_path):
    src = _cases_folder(tmp_path)
    (src / "c_5d0c47e21a9b3f86.json").rename(src / "copy.json")
    with pytest.raises(panelset.Refused, match="not a case file"):
        panelset.make(src, tmp_path / "out", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)


def test_make_refuses_a_linked_case_file(tmp_path):
    src = _cases_folder(tmp_path)
    target = src / "c_5d0c47e21a9b3f86.json"
    real = tmp_path / "elsewhere.json"
    target.rename(real)
    target.symlink_to(real)
    with pytest.raises(panelset.Refused):
        panelset.make(src, tmp_path / "out", week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)


def test_make_opens_nothing_but_its_cases_its_output_and_the_code(tmp_path):
    src = _cases_folder(tmp_path)
    script = tmp_path / "audit.py"
    script.write_text(f"""
import json, os, sys
sys.path.insert(0, {str(ROOT)!r})
opened = []
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        opened.append(os.fsdecode(args[0]))
from invoera import panelset
from tests.test_panelfmt import _toy_answer, ENV, WEEK, TREE
sys.addaudithook(hook)
panelset.make({str(src)!r}, {str(tmp_path / 'out')!r}, week=WEEK, tree=TREE, env=ENV, answer=_toy_answer)
print(json.dumps(opened))
""")
    got = subprocess.run([PY, "-B", str(script)], capture_output=True, text=True, cwd=tmp_path)
    assert got.returncode == 0, got.stderr
    import re
    opened = json.loads(got.stdout.splitlines()[-1])
    layout = re.compile(r"\.|c_[0-9a-f]{16}(\.json)?|[A-Za-z0-9-]{1,16}\.json|\.done\.json\.tmp")
    roots = (str(src) + "/", str(tmp_path / "out"), str(ROOT) + "/", sys.prefix + "/", sys.base_prefix + "/")
    assert opened
    for path in opened:
        if path.startswith("/"):                           # a folder opened by path, or the code
            assert path == "/" or path.startswith(roots) or path == str(src), path
        else:                                              # a name opened relative to a held folder
            assert layout.fullmatch(path) or path in Path(src).parts or path in (tmp_path / "out").parts, path
        assert "truth" not in path


def test_the_command_refuses_to_start_off_its_rules(tmp_path):
    src = _cases_folder(tmp_path)
    pycache = tmp_path / "pyc"
    pycache.mkdir()
    start = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import runpy; "
             "runpy.run_module('invoera.panelset', run_name='__main__')")
    args = ["make", "--cases", str(src), "--out", str(tmp_path / "out"), "--week", str(WEEK), "--tree", TREE]
    got = subprocess.run([PY, "-I", "-B", "-X", f"pycache_prefix={pycache}", "-c", start, *args],
                         capture_output=True, text=True, cwd=tmp_path)
    assert got.returncode == 2 and "refused" in got.stderr and "tree" in got.stderr, got.stderr
    got = subprocess.run([PY, "-B", "-c", start, *args], capture_output=True, text=True, cwd=tmp_path)
    assert got.returncode == 2 and "isolated" in got.stderr
    got = subprocess.run([PY, "-I", "-c", start, *args], capture_output=True, text=True, cwd=tmp_path)
    assert got.returncode == 2 and "bytecode" in got.stderr
    assert not (tmp_path / "out").exists()


def test_pins_of_a_hash_pinned_lock():
    lock = (b"numpy==2.1.3 \\\n    --hash=sha256:" + b"a" * 64 + b"\nScikit_Learn==1.6.1 \\\n"
            b"    --hash=sha256:" + b"b" * 64 + b"\n    # via x\nlightgbm==4.5.0\n")
    assert panelset.pins(lock) == [["lightgbm", "4.5.0"], ["numpy", "2.1.3"], ["scikit-learn", "1.6.1"]]


def test_the_shipped_panel_lock_gives_an_env_the_format_records():
    lock = (ROOT / "requirements" / "panel.lock").read_bytes()
    packages = panelset.pins(lock)
    assert "lightgbm" in dict(packages) and len(packages) <= panelfmt.PACKAGES_MAX
    assert panelfmt.check_env({**ENV, "lock": hashlib.sha256(lock).hexdigest(), "packages": packages}) is None


def test_the_env_this_machine_records_follows_the_rules():
    env = panelset.current_env(b"numpy==2.1.3\n")
    assert env["threads"] == 1 and env["lock"] == hashlib.sha256(b"numpy==2.1.3\n").hexdigest()
    if env["machine"] in panelfmt.MACHINES and env["libc"].startswith("glibc-"):
        assert panelfmt.check_env(env) is None


# What the reading side imports: no third-party package.

def test_the_reader_and_the_loader_import_only_the_standard_library_and_invoera():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import invoera.cases, invoera.panelfmt; "
            "import json; print(json.dumps(sorted(sys.modules)))")
    got = subprocess.run([PY, "-I", "-S", "-c", code], capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    mods = json.loads(got.stdout)
    outside = [m for m in mods if m.split(".")[0] not in sys.stdlib_module_names and m.split(".")[0] != "invoera"
               and not m.startswith("_")]
    assert outside == []
    assert not any(m.startswith(("numpy", "lightgbm", "invoera.baselines")) for m in mods)
