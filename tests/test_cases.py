"""Tests for invoera.cases: a set folder is read only as its manifest names it, every file checked by hash."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from invoera import cases
from invoera.cases import SetError, parse_manifest
from invoera.schema import case_hash, check_case, check_truth, truth_hash
from tests.test_cwm_v1 import hand_case

SCHEMA = Path(cases.__file__).parent / "schema"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def cold_case():
    """A cold-start case (5 days of history) with no query, and its truth."""
    case = hand_case(days=5).case
    truth = {"format": "cwm-truth/1", "case": case["case"], "case_sha256": case_hash(case), "salt": "ab" * 32,
             "draws": 1, "truths": {}}
    return case, truth


def toy(name: str, truth_name: str):
    return (json.loads((SCHEMA / name).read_text()), json.loads((SCHEMA / truth_name).read_text()))


def entries():
    """(case, truth, group, cold) of the three cases of the test set."""
    c0, t0 = cold_case()
    c1, t1 = toy("toy_case.json", "toy_truth.json")
    c2, t2 = toy("toy_case_1.json", "toy_truth_1.json")
    return [(c0, t0, "cold", True), (c1, t1, "1", False), (c2, t2, "2", False)]


def manifest_bytes(lines) -> bytes:
    return "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines).encode("ascii")


def write_set(root: Path, items=None) -> Path:
    """A set folder in the layout the loader reads, case files in a non-canonical layout (as a generator may write
    them), truth files canonical. Returns the folder."""
    folder = root / "w7-exam-x"
    (folder / "cases").mkdir(parents=True)
    (folder / "score" / "truths").mkdir(parents=True)
    lines = []
    for case, truth, group, cold in sorted(items or entries(), key=lambda e: e[0]["case"]):
        cid = case["case"]
        (folder / "cases" / f"{cid}.json").write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
        (folder / "score" / "truths" / f"{cid}.json").write_bytes(canonical(truth))
        lines.append({"case": cid, "case_sha256": case_hash(case), "truth_sha256": truth_hash(truth),
                      "group": group, "cold": cold})
    (folder / "score" / "manifest.jsonl").write_bytes(manifest_bytes(lines))
    return folder


def open_set(folder, **kw):
    """The loader, pinned to the manifest's hash as the pool recorded it: here, the hash of the file as written."""
    if "manifest_sha256" not in kw:
        path = Path(folder) / "score" / "manifest.jsonl"
        kw["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "0" * 64
    return cases.open_set(folder, **kw)


def read_lines(folder: Path) -> list[dict]:
    return [json.loads(x) for x in (folder / "score" / "manifest.jsonl").read_text().splitlines()]


def rewrite_manifest(folder: Path, lines) -> None:
    (folder / "score" / "manifest.jsonl").write_bytes(manifest_bytes(lines))


@pytest.fixture
def folder(tmp_path):
    return write_set(tmp_path)


def test_a_good_set_loads_every_case_with_its_stratum_and_truths(folder):
    data = (folder / "score" / "manifest.jsonl").read_bytes()
    got = cases.open_set(folder, manifest_sha256=hashlib.sha256(data).hexdigest())
    assert got.manifest_sha256 == hashlib.sha256(data).hexdigest() and len(got) == 3
    loaded = list(got)
    assert [(c.group, c.cold) for c in loaded] == [("cold", True), ("1", False), ("2", False)]
    for item, (case, truth, _, _) in zip(loaded, sorted(entries(), key=lambda e: e[0]["case"])):
        assert item.case == case["case"] and item.record.case == case
        assert item.truths == check_truth(check_case(case), truth)
        assert item.case_bytes == canonical(case) and hashlib.sha256(item.case_bytes).hexdigest() == item.case_sha256
        assert item.case_sha256 == case_hash(case) and item.truth_sha256 == truth_hash(truth)
    assert got.check() == 3
    assert got.load(loaded[1].case).truths == loaded[1].truths


def test_the_expected_manifest_hash_is_required_and_enforced(folder):
    with pytest.raises(SetError, match="its sha-256 is"):
        cases.open_set(folder, manifest_sha256="0" * 64)
    for bad in ("ABC", None, "A" * 64):
        with pytest.raises(SetError, match="64 lowercase hex"):
            cases.open_set(folder, manifest_sha256=bad)
    with pytest.raises(TypeError):
        cases.open_set(folder)  # no default: the hash comes from the pool's record, never from the folder
    with pytest.raises(TypeError):
        cases.open_set(folder, "0" * 64)  # keyword only


def test_a_private_folder_is_allowed_and_never_opened(folder):
    (folder / "private").mkdir()
    (folder / "private" / "anything").write_text("x")
    os.symlink("/etc", folder / "private" / "elsewhere")
    assert open_set(folder).check() == 3


@pytest.mark.parametrize("place", ["", "cases", "score", "score/truths"])
def test_an_extra_file_anywhere_refuses_the_set(folder, place):
    (folder / place / "c_0123456789abcdef.json").write_text("{}")
    with pytest.raises(SetError, match="which this set does not name"):
        open_set(folder)


@pytest.mark.parametrize("place", ["", "cases", "score", "score/truths"])
def test_an_extra_folder_anywhere_refuses_the_set(folder, place):
    (folder / place / "more").mkdir()
    with pytest.raises(SetError, match="which this set does not name"):
        open_set(folder)


@pytest.mark.parametrize("missing", ["cases", "score", "score/manifest.jsonl", "score/truths"])
def test_a_missing_part_refuses_the_set(folder, missing):
    path = folder / missing
    if path.is_dir():
        for p in sorted(path.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        path.rmdir()
    else:
        path.unlink()
    with pytest.raises(SetError, match="missing"):
        open_set(folder)


@pytest.mark.parametrize("part", ["cases", "score/truths"])
def test_a_missing_case_or_truth_file_refuses_the_set(folder, part):
    cid = read_lines(folder)[1]["case"]
    (folder / part / f"{cid}.json").unlink()
    with pytest.raises(SetError, match=f"{part}/{cid}.json: missing"):
        open_set(folder)


@pytest.mark.parametrize("part", ["cases", "score/truths"])
def test_a_file_removed_after_open_is_refused_when_read(folder, part):
    got = open_set(folder)
    cid = got.lines[1].case
    (folder / part / f"{cid}.json").unlink()
    with pytest.raises(SetError, match="missing"):
        got.check()


@pytest.mark.parametrize("part", ["cases", "score/truths", "score/manifest"])
def test_a_link_in_place_of_a_file_refuses_the_set(folder, tmp_path, part):
    name = "manifest.jsonl" if part == "score/manifest" else f"{read_lines(folder)[1]['case']}.json"
    where = folder / ("score" if part == "score/manifest" else part) / name
    copy = tmp_path / "copy"
    copy.write_bytes(where.read_bytes())  # the very same bytes, only reached through a link
    where.unlink()
    os.symlink(copy, where)
    with pytest.raises(SetError, match="is a link"):
        open_set(folder)


@pytest.mark.parametrize("part", ["cases", "score", "score/truths", "private"])
def test_a_link_in_place_of_a_folder_refuses_the_set(folder, tmp_path, part):
    where = folder / part
    moved = tmp_path / "moved"
    if where.exists():
        where.rename(moved)
    else:
        moved.mkdir()
    os.symlink(moved, where)
    with pytest.raises(SetError, match="is a link"):
        open_set(folder)


def test_the_set_folder_itself_must_not_be_a_link(folder, tmp_path):
    link = tmp_path / "link"
    os.symlink(folder, link)
    with pytest.raises(SetError, match="is a link or not a folder"):
        open_set(link)
    with pytest.raises(SetError, match="is a link or not a folder"):
        open_set(folder / "score" / "manifest.jsonl")


def test_a_link_swapped_in_after_open_is_refused_when_read(folder, tmp_path):
    got = open_set(folder)
    cid = got.lines[2].case
    where = folder / "cases" / f"{cid}.json"
    copy = tmp_path / "copy"
    copy.write_bytes(where.read_bytes())
    where.unlink()
    os.symlink(copy, where)
    with pytest.raises(SetError, match="is a link"):
        got.load(cid)


def test_a_fifo_named_as_a_case_is_refused_without_waiting(folder):
    cid = read_lines(folder)[1]["case"]
    (folder / "cases" / f"{cid}.json").unlink()
    os.mkfifo(folder / "cases" / f"{cid}.json")
    with pytest.raises(SetError, match="not a plain file"):
        open_set(folder)


def test_a_fifo_swapped_in_after_open_is_refused_without_waiting(folder):
    got = open_set(folder)
    cid = got.lines[1].case
    (folder / "cases" / f"{cid}.json").unlink()
    os.mkfifo(folder / "cases" / f"{cid}.json")
    with pytest.raises(SetError, match="not a plain file"):
        got.load(cid)


def test_a_case_changed_after_open_is_refused_when_read(folder):
    got = open_set(folder)
    cid = got.lines[1].case
    path = folder / "cases" / f"{cid}.json"
    case = json.loads(path.read_text())
    case["calendar"]["weekday0"] = (case["calendar"]["weekday0"] + 1) % 7
    path.write_text(json.dumps(case))
    with pytest.raises(SetError, match="its case_hash is not the manifest's case_sha256"):
        got.check()


def test_a_truth_changed_after_open_is_refused_when_read(folder):
    got = open_set(folder)
    cid = got.lines[1].case
    path = folder / "score" / "truths" / f"{cid}.json"
    truth = json.loads(path.read_text())
    truth["salt"] = "ef" * 32
    path.write_bytes(canonical(truth))
    with pytest.raises(SetError, match="do not hash to the manifest's truth_sha256"):
        got.check()


def test_a_truth_in_another_byte_form_is_refused_though_its_content_hashes_right(folder):
    cid = read_lines(folder)[1]["case"]
    path = folder / "score" / "truths" / f"{cid}.json"
    path.write_text(json.dumps(json.loads(path.read_text()), indent=1))
    with pytest.raises(SetError, match="do not hash to the manifest's truth_sha256"):
        open_set(folder).check()


def test_a_truth_whose_bytes_hash_right_but_are_not_canonical_is_refused(folder):
    lines = read_lines(folder)
    path = folder / "score" / "truths" / f"{lines[1]['case']}.json"
    data = json.dumps(json.loads(path.read_text()), indent=1).encode()
    path.write_bytes(data)
    lines[1]["truth_sha256"] = hashlib.sha256(data).hexdigest()
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="not in canonical form"):
        open_set(folder).check()


def test_the_case_hash_in_the_manifest_must_match(folder):
    lines = read_lines(folder)
    lines[2]["case_sha256"] = "1" * 64
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="case_hash is not the manifest's case_sha256"):
        open_set(folder).check()


def test_a_case_file_of_another_case_is_refused(folder):
    lines = read_lines(folder)
    a, b = lines[1]["case"], lines[2]["case"]
    (folder / "cases" / f"{b}.json").write_bytes((folder / "cases" / f"{a}.json").read_bytes())
    with pytest.raises(SetError, match="its case_hash is not the manifest's case_sha256"):
        open_set(folder).load(b)
    lines[2]["case_sha256"] = lines[1]["case_sha256"]   # a manifest that pins the other case's file under this id
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match=f"is case {a}, not {b}"):
        open_set(folder).load(b)


def test_a_truth_of_another_case_is_refused_by_check_truth(folder):
    lines = read_lines(folder)
    a, b = lines[1]["case"], lines[2]["case"]
    data = (folder / "score" / "truths" / f"{a}.json").read_bytes()
    (folder / "score" / "truths" / f"{b}.json").write_bytes(data)
    lines[2]["truth_sha256"] = hashlib.sha256(data).hexdigest()
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="truth: case must be"):
        open_set(folder).load(b)


def test_a_case_that_fails_its_format_is_refused(folder):
    lines = read_lines(folder)
    path = folder / "cases" / f"{lines[1]['case']}.json"
    case = json.loads(path.read_text())
    case["format"] = "cwm-events/9"
    path.write_text(json.dumps(case))
    with pytest.raises(SetError, match="its case_hash is not the manifest's case_sha256"):
        open_set(folder).check()
    lines[1]["case_sha256"] = case_hash(case)   # pinned: only then does the schema see it
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="format must be"):
        open_set(folder).check()


def test_a_changed_case_file_is_refused_as_changed_before_the_schema_sees_it(folder, monkeypatch):
    # Two queries sharing a 2,000-character id: the schema's own message would name the id first and be cut before
    # its cause. The file is not the one the manifest pins, and the refusal says exactly that.
    lines = read_lines(folder)
    cid = lines[1]["case"]
    path = folder / "cases" / f"{cid}.json"
    case = json.loads(path.read_text())
    long_id = "\x1b" * 2000
    case["queries"] = [dict(q, id=long_id) for q in case["queries"][:2]]
    path.write_text(json.dumps(case))
    seen = []
    monkeypatch.setattr(cases, "check_case", lambda c: seen.append(c) or check_case(c))
    with pytest.raises(SetError) as e:
        open_set(folder).load(cid)
    assert str(e.value).endswith("its case_hash is not the manifest's case_sha256") and len(str(e.value)) < 200
    assert seen == []


def test_a_case_that_cannot_be_put_in_canonical_form_is_refused(folder, monkeypatch):
    def deep(obj):
        raise RecursionError("maximum recursion depth exceeded")
    monkeypatch.setattr(cases, "_canonical", deep)
    with pytest.raises(SetError, match="cannot be put in canonical form: maximum recursion depth"):
        open_set(folder).check()


def test_a_message_is_escaped_once():
    # a value the message already shows with repr() keeps its one escape; a raw control character gets one
    assert str(SetError(f"id {chr(27)!r} and {chr(7)} and {chr(0xe9)}")) == "id '\\x1b' and \\x07 and \\xe9"
    assert str(SetError("a\\b")) == "a\\b"


def test_only_open_set_makes_a_case_set(folder):
    made = open_set(folder)
    with pytest.raises(TypeError, match="a CaseSet comes only from open_set"):
        cases.CaseSet(folder, made.lines, made.manifest_sha256)
    with pytest.raises(TypeError, match="a CaseSet comes only from open_set"):
        cases.CaseSet(folder, made.lines, made.manifest_sha256, _opened=object())


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', "{", "\xff"])
def test_bad_json_in_a_case_file_is_refused(folder, text):
    cid = read_lines(folder)[1]["case"]
    (folder / "cases" / f"{cid}.json").write_bytes(text.encode("latin-1"))
    with pytest.raises(SetError, match="not valid JSON"):
        open_set(folder).load(cid)


@pytest.mark.parametrize("index, cold, group", [(0, False, "1"), (1, True, "cold")])
def test_the_cold_flag_must_match_the_record(folder, index, cold, group):
    lines = read_lines(folder)
    lines[index].update(cold=cold, group=group)
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="in the manifest, but its record says"):
        open_set(folder).check()


@pytest.mark.parametrize("case", ["../c_0123456789abcdef", "c_0123456789abcdef/../../x", "/etc/passwd",
                                  "c_0123456789ABCDEF", "c_0123456789abcdef.json", "", 7])
def test_a_manifest_case_that_is_not_a_case_id_is_refused(folder, case):
    lines = read_lines(folder)
    lines[0]["case"] = case
    rewrite_manifest(folder, lines)
    with pytest.raises(SetError, match="case must be a case id"):
        open_set(folder)


GOOD = {"case": "c_0123456789abcdef", "case_sha256": "a" * 64, "truth_sha256": "b" * 64, "group": "1",
        "cold": False}


@pytest.mark.parametrize("change, message", [
    ({"extra": 3}, "exactly the keys"),
    ({"group": None}, "group must be"),
    ({"group": "Group 1"}, "group must be"),
    ({"group": "cold"}, "group is 'cold' but cold is false"),
    ({"cold": True}, "group is '1' but cold is true"),
    ({"cold": 0}, "cold must be true or false"),
    ({"case_sha256": "A" * 64}, "case_sha256 must be"),
    ({"truth_sha256": "b" * 63}, "truth_sha256 must be"),
])
def test_a_bad_manifest_line_is_refused(change, message):
    line = {**GOOD, **change}
    with pytest.raises(SetError, match=message):
        parse_manifest(manifest_bytes([line]))


def test_a_manifest_line_missing_a_key_is_refused():
    line = dict(GOOD)
    del line["cold"]
    with pytest.raises(SetError, match="exactly the keys"):
        parse_manifest(manifest_bytes([line]))


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (manifest_bytes([GOOD])[:-1], "does not end with a newline"),
    (manifest_bytes([GOOD]) + b"\n", "not valid JSON"),
    (manifest_bytes([GOOD, GOOD]), "is not after"),
    (manifest_bytes([{**GOOD, "case": "c_1123456789abcdef"}, GOOD]), "is not after"),
    (b'{"case": "c_0123456789abcdef", "case": "c_0123456789abcdee"}\n', "appears twice"),
    ("{\"case\": \"c_0123456789abcdéf\"}\n".encode("utf-8"), "not valid JSON"),
    (b"[1]\n", "exactly the keys"),
])
def test_a_bad_manifest_is_refused(data, message):
    with pytest.raises(SetError, match=message):
        parse_manifest(data)


def test_a_good_manifest_parses_in_order():
    lines = [GOOD, {**GOOD, "case": "c_1123456789abcdef", "group": "cold", "cold": True}]
    got = parse_manifest(manifest_bytes(lines))
    assert [(x.case, x.group, x.cold) for x in got] == [("c_0123456789abcdef", "1", False),
                                                       ("c_1123456789abcdef", "cold", True)]


def test_a_case_the_manifest_does_not_name_cannot_be_loaded(folder):
    with pytest.raises(SetError, match="names no case"):
        open_set(folder).load("c_ffffffffffffffff")


def test_a_model_is_shown_the_canonical_case_whatever_the_file_layout(folder):
    cid = read_lines(folder)[1]["case"]
    path = folder / "cases" / f"{cid}.json"
    case = json.loads(path.read_text())
    path.write_text(json.dumps(case, indent=7).replace('"format"', '"\\u0066ormat"') + " " * 100_000)
    item = open_set(folder).load(cid)
    assert path.stat().st_size > 100_000 and item.case_bytes == canonical(case)
    assert hashlib.sha256(item.case_bytes).hexdigest() == item.case_sha256 == case_hash(case)


def test_a_name_in_a_refusal_is_escaped_and_cut(folder, tmp_path):
    name = "\x1b]0;owned\x07\x1b[2J" + "x" * 200
    os.symlink(tmp_path, folder / "cases" / name)
    with pytest.raises(SetError) as e:
        open_set(folder)
    text = str(e.value)
    assert "\x1b" not in text and "\x07" not in text and "\\x1b]0;owned" in text and "..." in text
    assert len(text) <= cases.MESSAGE_CHARS and text.isascii() and text.isprintable()


def test_a_long_repeated_key_is_cut_in_the_refusal(folder):
    cid = read_lines(folder)[1]["case"]
    key = "k" * 1_000_000
    (folder / "cases" / f"{cid}.json").write_text('{"%s": 1, "%s": 2}' % (key, key))
    with pytest.raises(SetError, match="appears twice") as e:
        open_set(folder).load(cid)
    assert len(str(e.value)) <= cases.MESSAGE_CHARS


def test_every_refusal_is_one_short_line_of_printable_ascii():
    e = SetError("a\nb\x1b\u00e9" + "z" * 1000)
    assert "\n" not in str(e) and str(e).isascii() and str(e).isprintable() and len(str(e)) == cases.MESSAGE_CHARS


@pytest.mark.parametrize("part", ["cases", "score/truths"])
def test_a_file_over_the_limit_is_refused_before_it_is_read(folder, part):
    cid = read_lines(folder)[1]["case"]
    with open(folder / part / f"{cid}.json", "r+b") as f:
        f.truncate(cases.MAX_FILE_BYTES + 1)  # sparse: nothing is written, nothing must be read
    with pytest.raises(SetError, match=rf"{cases.MAX_FILE_BYTES + 1} bytes, over the limit"):
        open_set(folder).load(cid)


def test_a_manifest_over_the_limit_is_refused(folder, monkeypatch):
    monkeypatch.setattr(cases, "MAX_FILE_BYTES", 100)
    with pytest.raises(SetError, match="over the limit of 100"):
        open_set(folder)


def test_every_loaded_case_is_in_the_group_case_group_gives(folder):
    from invoera.scores import case_group
    assert all(case_group(c.record, c.group) == c.group for c in open_set(folder))
