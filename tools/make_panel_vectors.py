"""Write the cwm-panel/1 test vectors: tests/vectors/cwm-panel/, made only by the subnet's own writer from the
committed toy cases and toy answers (invoera/schema/toy_*.json) and made-up values (week, tree, env). Nothing else is
read: no real set, and no statistic of one.

    python tools/make_panel_vectors.py            write the vectors
    python tools/make_panel_vectors.py --check    exit 1 if the committed vectors differ from what it would write

The layout and the meaning of each file are in docs/panel-format.md (section "Test vectors").
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from invoera import panelfmt  # noqa: E402
from invoera.answers import answer_bytes  # noqa: E402
from invoera.schema import case_hash, load_case  # noqa: E402
from invoera.weekrecord import canonical  # noqa: E402

DEST = ROOT / "tests" / "vectors" / "cwm-panel"
SCHEMA = ROOT / "invoera" / "schema"
TOYS = (("toy_case.json", "toy_answer.json"), ("toy_case_1.json", "toy_answer_1.json"))
WEEK = 3061                       # made up
TREE = "5" * 40                   # made up
ENV = {"lock": "a1" * 32, "packages": [["lightgbm", "4.5.0"], ["numpy", "2.1.3"], ["scikit-learn", "1.6.1"],
                                       ["scipy", "1.15.1"]],
       "python": "3.12.8", "machine": "x86_64", "cpu": "0f1e2d3c4b5a6978", "libc": "glibc-2.39", "threads": 1}


def toys():
    """[(PanelCase, member bytes, record)] in case-id order: every member of a case gets the case's toy answer."""
    out = []
    for case_name, answer_name in TOYS:
        record = load_case(SCHEMA / case_name)
        data = answer_bytes(json.loads((SCHEMA / answer_name).read_text(encoding="utf-8")))
        out.append((panelfmt.panel_case(record, case_hash(record.case)), data, record))
    return sorted(out, key=lambda t: t[0].case)


def members_of(pc, data):
    sha = hashlib.sha256(data).hexdigest()
    return [(name, sha, len(data)) for name in pc.members]


def index_obj(pc, data, **change):
    obj = {"format": panelfmt.FORMAT, "case": pc.case, "case_sha256": pc.case_sha256, "week": WEEK,
           "subnet_tree": TREE, "members": [list(m) for m in members_of(pc, data)], "env": ENV}
    obj.update(change)
    return obj


def write_good(folder: Path, items) -> dict:
    """The good panel (a folder the command made, with done.json); {case: panel_sha256}."""
    files, shas = [], {}
    for pc, data, _ in items:
        (folder / pc.case).mkdir(parents=True)
        for name in pc.members:
            (folder / pc.case / f"{name}.json").write_bytes(data)
            files.append((f"{pc.case}/{name}.json", hashlib.sha256(data).hexdigest(), len(data)))
        index = panelfmt.index_bytes(pc, week=WEEK, tree=TREE, env=ENV, members=members_of(pc, data))
        (folder / pc.case / panelfmt.INDEX_NAME).write_bytes(index)
        files.append((f"{pc.case}/{panelfmt.INDEX_NAME}", hashlib.sha256(index).hexdigest(), len(index)))
        shas[pc.case] = hashlib.sha256(index).hexdigest()
    (folder / panelfmt.DONE_NAME).write_bytes(panelfmt.done_bytes(week=WEEK, tree=TREE, env=ENV, files=files))
    return shas


def vectors(items, shas):
    """[(name, expected, {relative path: bytes})]: one fault each unless the name says otherwise."""
    (a, a_data, _), (b, b_data, _) = items
    A, B = a.case, b.case
    out = []

    def add(name, code, mode, reader="pool", files=None, **more):
        out.append((name, {"verdict": "refused" if code else "ok", "code": code, "reader": reader, "mode": mode,
                           **more}, files or {}))

    def index(pc, data, **change):
        return canonical(index_obj(pc, data, **change))

    def text_index(pc, data, old: bytes, new: bytes):
        raw = canonical(index_obj(pc, data))
        assert raw.count(old) >= 1, (old, raw[:80])
        return raw.replace(old, new, 1)

    # The folder as a whole (a folder the command made, with done.json).
    add("01-entry-link", "panel-entry", "results", make=[{"path": f"{A}/C.json", "kind": "link", "to": "B1.json"}])
    add("02-entry-fifo", "panel-entry", "results", make=[{"path": f"{B}/T4-sim.json", "kind": "fifo"}])
    add("03-entry-folder", "panel-entry", "results", make=[{"path": f"{A}/index.json", "kind": "folder"}])
    add("04-entry-name", "panel-entry", "results", files={"notes.txt": b"x\n"}, remove=[panelfmt.DONE_NAME])
    add("05-owner", "panel-owner", "results", owner="other")
    add("06-extra-case", "panel-extra", "results", files={"c_ffffffffffffffff/index.json": b"{}\n"},
        remove=[panelfmt.DONE_NAME])
    add("06b-extra-count", "panel-extra", "results", files={"c_ffffffffffffffff/index.json": b"{}\n"})
    add("06c-extra-count-before-entry", "panel-extra", "results", files={"notes.txt": b"x\n"})
    add("07-extra-member-case", "panel-extra", "results", files={f"{B}/c.json": a_data},
        remove=[f"{B}/T2-share.json"])
    add("07b-extra-member-count", "panel-extra", "results", files={f"{B}/c.json": a_data})
    add("08-missing-index", "panel-missing", "results", remove=[f"{A}/index.json"])
    add("09-missing-member", "panel-missing", "results", remove=[f"{B}/T3-gbt.json"])
    add("10-total", "panel-total", "results",
        make=[{"path": f"{A}/B2.json", "kind": "size", "size": panelfmt.total_cap([a, b], True) + 1}])
    add("11-done-missing", "done", "results", remove=[panelfmt.DONE_NAME])
    done = json.loads((DEST_TMP / "good" / panelfmt.DONE_NAME).read_bytes())
    short = dict(done, files=done["files"][1:])
    add("12-done-unlisted", "done", "results", files={panelfmt.DONE_NAME: canonical(short)})
    wrong = json.loads(json.dumps(done))
    for f in wrong["files"]:
        if f[0] == f"{B}/T2-share.json":
            f[1] = "0" * 64
    add("13-done-sha", "done", "results", files={panelfmt.DONE_NAME: canonical(wrong)})
    add("14-done-not-canonical", "done", "results",
        files={panelfmt.DONE_NAME: json.dumps(done, sort_keys=True).encode() + b"\n"})
    add("14b-done-extra-key", "done", "results", files={panelfmt.DONE_NAME: canonical(dict(done, label="x"))})
    add("14c-done-missing-key", "done", "results",
        files={panelfmt.DONE_NAME: canonical({k: v for k, v in done.items() if k != "env"})})
    add("14d-done-week", "done", "results", files={panelfmt.DONE_NAME: canonical(dict(done, week=WEEK + 1))})
    add("14e-done-tree", "done", "results", files={panelfmt.DONE_NAME: canonical(dict(done, subnet_tree="6" * 40))})
    add("14f-done-unsorted", "done", "results",
        files={panelfmt.DONE_NAME: canonical(dict(done, files=done["files"][::-1]))})
    add("14g-done-path-twice", "done", "results",
        files={panelfmt.DONE_NAME: canonical(dict(done, files=sorted(done["files"] + done["files"][:1])))})
    sized = json.loads(json.dumps(done))
    for f in sized["files"]:
        if f[0] == f"{B}/T2-share.json":
            f[2] += 1
    add("14h-done-size", "done", "results", files={panelfmt.DONE_NAME: canonical(sized)})
    index_sha = json.loads(json.dumps(done))
    for f in index_sha["files"]:
        if f[0] == f"{A}/index.json":
            f[1] = "0" * 64
    add("14i-done-index-sha", "done", "results", files={panelfmt.DONE_NAME: canonical(index_sha)})
    # A case's index (a set's panel folder, no done.json; panel_sha256 from vectors.json unless changed).
    add("15-index-size", "index-size", "set", files={f"{A}/index.json": b" " * (panelfmt.INDEX_MAX + 1)})
    for tag, old, new in (("neg-zero", b'"week":3061', b'"week":-0'),
                          ("float", b'"threads":1', b'"threads":1.0'),
                          ("exponent", b'"threads":1', b'"threads":1e0'),
                          ("leading-zero", b'"week":3061', b'"week":03061'),
                          ("escape", b'"format":"cwm-panel/1"', b'"format":"cwm-panel\\u002f1"'),
                          ("duplicate-key", b'"week":3061', b'"week":3061,"week":3061'),
                          ("space", b'"week":3061', b'"week": 3061'),
                          ("two-newlines", b"}\n", b"}\n\n"),
                          ("no-newline", b"}\n", b"}"),
                          ("bom", b'{"case"', b'\xef\xbb\xbf{"case"'),
                          ("not-ascii", b'"x86_64"', b'"x86_\xc3\xa964"')):
        add(f"16-index-bytes-{tag}", "index-bytes", "set", files={f"{A}/index.json": text_index(a, a_data, old, new)})
    add("17-index-keys", "index-keys", "set", files={f"{A}/index.json": index(a, a_data, label="x")})
    add("18-index-format", "index-format", "set", files={f"{A}/index.json": index(a, a_data, format="cwm-panel/2")})
    add("19-index-case", "index-case", "set", files={f"{A}/index.json": index(a, a_data, case_sha256="e" * 64)})
    add("20-index-week", "index-week", "set", files={f"{A}/index.json": index(a, a_data, week=WEEK + 1)})
    add("21-index-tree", "index-tree", "set", files={f"{A}/index.json": index(a, a_data, subnet_tree="6" * 40)})
    swapped = [list(m) for m in members_of(a, a_data)]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    add("22-index-members-order", "index-members", "set", files={f"{A}/index.json": index(a, a_data, members=swapped)})
    upper = [list(m) for m in members_of(a, a_data)]
    upper[2][1] = upper[2][1].upper()
    add("23-index-members-upper-hex", "index-members", "set",
        files={f"{A}/index.json": index(a, a_data, members=upper)})
    over = [list(m) for m in members_of(a, a_data)]
    over[0][2] = a.cap + 1
    add("24-index-members-over-cap", "index-members", "set",
        files={f"{A}/index.json": index(a, a_data, members=over)})
    add("25-index-env-key", "index-env", "set", files={f"{A}/index.json": index(a, a_data, env={**ENV, "gpu": "x"})})
    add("26-index-env-differs", "index-env", "set",
        files={f"{B}/index.json": index(b, b_data, env={**ENV, "cpu": "f" * 16})})
    other = [list(m) for m in members_of(a, a_data)]
    other[0][1] = "d" * 64
    add("27-panel-hash", "panel-hash", "set", files={f"{A}/index.json": index(a, a_data, members=other)})
    add("28-answer-size", "answer-size", "set", files={f"{B}/T3-ets.json": b_data + b" "})
    add("28b-answer-size-shorter", "answer-size", "set", files={f"{B}/T3-ets.json": b_data[:-1]})
    flipped = bytearray(b_data)
    flipped[-2:-1] = b"]" if flipped[-2:-1] != b"]" else b"}"
    add("29-answer-hash", "answer-hash", "set", files={f"{B}/T3-ets.json": bytes(flipped)})
    void = b"null"
    void_members = [list(m) for m in members_of(b, b_data)]
    void_members[5] = [void_members[5][0], hashlib.sha256(void).hexdigest(), len(void)]
    void_index = index(b, b_data, members=void_members)
    add("30-answer-void", "answer-void", "set", reader="subnet", check_answers=True,
        files={f"{B}/{void_members[5][0]}.json": void, f"{B}/index.json": void_index},
        panel_sha256={B: hashlib.sha256(void_index).hexdigest()})
    add("31-two-faults-in-case-order", "answer-hash", "set",
        files={f"{A}/B1.json": a_data[:-2] + (b"]" if a_data[-2:-1] != b"]" else b"}") + a_data[-1:],
               f"{B}/index.json": index(b, b_data, week=WEEK + 1)})
    # The index cap at its bound and one past it: the longer index (B's) padded through env, both cases alike.
    # The index cap: a file of exactly INDEX_MAX bytes is read (and refused as not canonical: no valid index is
    # that long, see docs/panel-format.md); one byte more is refused by its size before it is read (15 above).
    add("32-index-at-cap-is-read", "index-bytes", "set",
        files={f"{B}/index.json": b" " * panelfmt.INDEX_MAX})
    add("34-good-results", None, "results")
    add("35-good-set", None, "set")
    add("36-good-set-checked", None, "set", reader="subnet", check_answers=True)
    return out


DEST_TMP = DEST


def build(dest: Path) -> None:
    global DEST_TMP
    DEST_TMP = dest
    items = toys()
    shas = write_good(dest / "good", items)
    cases = [{"case": pc.case, "case_sha256": pc.case_sha256, "panel_sha256": shas[pc.case],
              "members": list(pc.members), "answer_cap": pc.cap} for pc, _, _ in items]
    (dest / "vectors.json").write_bytes(canonical({"week": WEEK, "tree": TREE, "env": ENV, "cases": cases,
                                                   "total_cap": panelfmt.total_cap([i[0] for i in items], True),
                                                   "done_cap": panelfmt.done_cap([i[0] for i in items])}))
    for name, expected, files in vectors(items, shas):
        folder = dest / "bad" / name if expected["code"] else dest / "ok" / name
        folder.mkdir(parents=True)
        if files:
            expected["write"] = {}
            for i, (path, data) in enumerate(sorted(files.items())):
                stored = f"files/{i:02d}"
                (folder / "files").mkdir(exist_ok=True)
                (folder / stored).write_bytes(data)
                expected["write"][path] = stored
        (folder / "expected.json").write_bytes(canonical(expected))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not a.check:
        if DEST.exists():
            shutil.rmtree(DEST)
        build(DEST)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        cmp = filecmp.dircmp(tmp, DEST)
        return 0 if _same(cmp) else 1


def _same(cmp) -> bool:
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(cmp.left, cmp.right, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(_same(sub) for sub in cmp.subdirs.values())


if __name__ == "__main__":
    sys.exit(main())
