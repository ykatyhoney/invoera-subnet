"""The pool's published records (invoera.poolfiles): the vector files byte for byte, every refusal of the strict
readers, and the notice's remark for a contract's pool lists."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from invoera import contract as contracts
from invoera import poolfiles as pf
from invoera.weekrecord import RecordError, canonical
from tests.test_pay import EDGE, EDGE_WEEKS, IN_FORCE, IN_FORCE_WEEKS, OPEN, POOL_LISTS_REFUSED, world

VECTORS = Path(__file__).resolve().parent / "vectors" / "pool-files"
WEEK = 30
DELETE = object()
LISTS = [{"from_week": 10, "to_week": 61, "list_sha256": "a" * 64, "supersedes": None},
         {"from_week": WEEK, "to_week": WEEK + 51, "list_sha256": "b" * 64,
          "supersedes": {"list_sha256": "a" * 64, "record_sha256": "PLACEHOLDER"}}]


def good() -> dict:
    """The vector records: week WEEK's exam and confirmation, and the supersession from WEEK with its notice."""
    exam = {"format": pf.EXAM_FORMAT, "week": WEEK, "list_sha256": "b" * 64,
            "sets": [{"label": "exam-a", "manifest_sha256": "d" * 64, "count": 400},
                     {"label": "exam-b", "manifest_sha256": "e" * 64, "count": 1200}]}
    supersede = {"format": pf.SUPERSEDE_FORMAT, "old_list_sha256": "a" * 64, "new_list_sha256": "b" * 64,
                 "from_week": WEEK, "reason": "method"}
    notice = {"format": pf.NOTICE_FORMAT, "block": 4_100_000, "extrinsic_index": 7, "event_index": 31,
              "remark": pf.REMARK_PREFIX + "c" * 64}
    confirm = {"format": pf.CONFIRM_FORMAT, "week": WEEK, "network": "finney", "netuid": 7, "list_sha256": "b" * 64,
               "closing_block": {"number": 4_200_000, "hash": "0x" + "f" * 64},
               "sets": [{"label": "w30-confirm-a0", "manifest_sha256": "1" * 64, "count": 800},
                        {"label": "w30-confirm-a2", "manifest_sha256": "2" * 64, "count": 800}]}
    return {"exam": exam, "confirm": confirm, "supersede": supersede, "notice": notice}


def lists() -> list:
    """LISTS with the vector supersession record's sha-256 in place."""
    out = copy.deepcopy(LISTS)
    out[1]["supersedes"]["record_sha256"] = hashlib.sha256(pf.supersede_bytes(good()["supersede"])).hexdigest()
    return out


def _edit(obj, path, value):
    obj = copy.deepcopy(obj)
    at = obj
    for key in path[:-1]:
        at = at[key]
    if value is DELETE:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return obj


def read(kind, data):
    if kind == "exam":
        return pf.read_exam(data, week=WEEK)
    if kind == "confirm":
        return pf.read_confirm(data, week=WEEK, network="finney", netuid=7)
    if kind == "supersede":
        return pf.read_supersede(data, from_week=WEEK)
    return pf.read_notice(data)


def _refusals(g):
    sets = g["exam"]["sets"]
    return [
        ("exam", ["format"], "invoera-pool-exam/2", "format must be invoera-pool-exam/1"),
        ("exam", ["week"], -1, "week must be an integer from 0"),
        ("exam", ["week"], True, "week must be an integer from 0"),
        ("exam", ["list_sha256"], "b" * 63, "list_sha256 must be a sha-256"),
        ("exam", ["list_sha256"], "B" * 64, "list_sha256 must be a sha-256"),
        ("exam", ["sets"], [], "names at least one set"),
        ("exam", ["sets"], sets[::-1], "must be sorted, each label once"),
        ("exam", ["sets"], [sets[0], dict(sets[0])], "must be sorted, each label once"),
        ("exam", ["sets", 0, "count"], 0, "sets must be a list of"),
        ("exam", ["sets", 0, "label"], "Exam-a", "sets must be a list of"),
        ("exam", ["sets", 0, "kind"], "exam", "sets must be a list of"),
        ("exam", ["sets", 0, "manifest_sha256"], "d" * 65, "sets must be a list of"),
        ("exam", ["panel"], "x", "an exam record has exactly the keys"),
        ("exam", ["list_sha256"], DELETE, "an exam record has exactly the keys"),
        ("confirm", ["format"], pf.EXAM_FORMAT, "format must be invoera-pool-confirm/1"),
        ("confirm", ["week"], 10 ** 6, "week must be an integer from 0"),
        ("confirm", ["list_sha256"], "b" * 65, "list_sha256 must be a sha-256"),
        ("confirm", ["closing_block", "hash"], "f" * 64, "closing_block must be {number, hash}"),
        ("confirm", ["closing_block", "hash"], "0x" + "F" * 64, "closing_block must be {number, hash}"),
        ("confirm", ["closing_block", "number"], -1, "closing_block must be {number, hash}"),
        ("confirm", ["closing_block", "number"], "4200000", "closing_block must be {number, hash}"),
        ("confirm", ["closing_block", "time"], 0, "closing_block must be {number, hash}"),
        ("confirm", ["closing_block"], None, "closing_block must be {number, hash}"),
        ("confirm", ["sets"], [], "names at least one set"),
        ("confirm", ["sets", 0, "count"], 2 ** 20 + 1, "sets must be a list of"),
        ("confirm", ["sets"], [{"label": "w30-confirm-a2", "manifest_sha256": "2" * 64, "count": 800},
                               {"label": "w30-confirm-a0", "manifest_sha256": "1" * 64, "count": 800}],
         "must be sorted, each label once"),
        ("confirm", ["closing_block"], DELETE, "a pool confirmation record has exactly the keys"),
        ("confirm", ["network"], DELETE, "a pool confirmation record has exactly the keys"),
        ("confirm", ["network"], "Finney", "network must be a network's name"),
        ("confirm", ["network"], "ws://127.0.0.1:9944", "network must be a network's name"),
        ("confirm", ["netuid"], 65536, "netuid must be a subnet id, 0 to 65535"),
        ("confirm", ["netuid"], True, "netuid must be a subnet id"),
        ("confirm", ["netuid"], "7", "netuid must be a subnet id"),
        ("confirm", ["block"], 4_200_000, "a pool confirmation record has exactly the keys"),
        ("supersede", ["format"], pf.EXAM_FORMAT, "format must be invoera-pool-supersede/1"),
        ("supersede", ["new_list_sha256"], "a" * 64, "replaces a list by another"),
        ("supersede", ["old_list_sha256"], "0x" + "a" * 62, "must be sha-256"),
        ("supersede", ["new_list_sha256"], "b" * 63, "must be sha-256"),
        ("supersede", ["from_week"], 10 ** 6, "from_week must be a week number"),
        ("supersede", ["from_week"], "30", "from_week must be a week number"),
        ("supersede", ["reason"], "", "reason must be one of ['defect', 'exposure', 'method']"),
        ("supersede", ["reason"], "Method", "reason must be one of"),
        ("supersede", ["reason"], "method ", "reason must be one of"),
        ("supersede", ["reason"], "the T3 rule changed", "reason must be one of"),
        ("supersede", ["reason"], ["method"], "reason must be one of"),
        ("supersede", ["reason"], 7, "reason must be one of"),
        ("supersede", ["reason"], None, "reason must be one of"),
        ("supersede", ["week"], WEEK, "a supersession record has exactly the keys"),
        ("notice", ["format"], pf.SUPERSEDE_FORMAT, "format must be invoera-pool-notice/1"),
        ("notice", ["block"], 0, "block must be a block number from 1"),
        ("notice", ["block"], 2 ** 32, "block must be a block number from 1"),
        ("notice", ["extrinsic_index"], -1, "extrinsic_index and event_index must be indexes"),
        ("notice", ["event_index"], 2 ** 32, "extrinsic_index and event_index must be indexes"),
        ("notice", ["event_index"], 1.0, "extrinsic_index and event_index must be indexes"),
        ("notice", ["remark"], "invoera-pool-lists/1 " + "C" * 64, "remark must be"),
        ("notice", ["remark"], "invoera-pool-lists/1 " + "c" * 63, "remark must be"),
        ("notice", ["remark"], "invoera-pool-lists/1  " + "c" * 64, "remark must be"),
        ("notice", ["remark"], "invoera-pool-lists/2 " + "c" * 64, "remark must be"),
        ("notice", ["week"], WEEK, "a notice record has exactly the keys"),
    ]


@pytest.fixture
def g():
    return good()


def test_the_vector_records_are_the_writers_bytes_and_read_back(g):
    meta = json.loads((VECTORS / "vectors.json").read_bytes())
    for kind, obj in g.items():
        data = (VECTORS / f"{kind}.json").read_bytes()
        assert data == pf._WRITERS[kind](obj) == canonical(obj)
        assert hashlib.sha256(data).hexdigest() == meta["sha256"][kind]
        assert read(kind, data) == obj
    assert meta["week"] == WEEK and meta["pool_lists"] == lists()
    assert meta["file_names"] == {k: v.format(week=WEEK) for k, v in pf.FILE_NAMES.items()}


@pytest.mark.parametrize("item", range(len(_refusals(good()))))
def test_every_refusal_of_the_strict_readers(g, item):
    kind, path, value, message = _refusals(g)[item]
    bad = _edit(g[kind], path, value)
    with pytest.raises(RecordError, match=re.escape(message)):
        pf._WRITERS[kind](bad)
    with pytest.raises(RecordError, match=re.escape(message)):
        read(kind, json.dumps(bad, sort_keys=True, separators=(",", ":")).encode() + b"\n")


def test_the_readers_take_only_the_writers_bytes(g):
    for kind, obj in g.items():
        data = pf._WRITERS[kind](obj)
        for other in (data[:-1], data + b"\n", data.replace(b",", b", ", 1),
                      json.dumps(obj, sort_keys=False, separators=(",", ":")).encode() + b"\n"):
            if other != data:
                with pytest.raises(RecordError):
                    read(kind, other)
        repeated = data[:-2] + b',"format":' + json.dumps(obj["format"]).encode() + b"}\n"
        with pytest.raises(RecordError):
            read(kind, repeated)
        with pytest.raises(RecordError, match="read from bytes"):
            read(kind, data.decode())
        with pytest.raises(RecordError, match=f"at most {pf.CAPS[kind]} bytes"):
            read(kind, b" " * (pf.CAPS[kind] + 1))


def test_a_record_of_another_week_is_refused(g):
    with pytest.raises(RecordError, match="for week 31, not 30"):
        pf.read_exam(pf.exam_bytes({**g["exam"], "week": 31}), week=WEEK)
    with pytest.raises(RecordError, match="pool confirmation record is for week 29, not 30"):
        pf.read_confirm(pf.confirm_bytes({**g["confirm"], "week": 29}), week=WEEK, network="finney", netuid=7)
    with pytest.raises(RecordError, match="week must be an integer"):
        pf.read_confirm(pf.confirm_bytes(g["confirm"]), week=None, network="finney", netuid=7)


def test_a_pool_confirmation_of_another_subnet_is_refused(g):
    """The week number is the same on every network: a testnet pool's record must not be read as mainnet's."""
    data = pf.confirm_bytes(g["confirm"])
    assert pf.read_confirm(data, week=WEEK, network="finney", netuid=7) == g["confirm"]
    for network, netuid, why in (("test", 7, "network"), ("finney", 8, "netuid")):
        with pytest.raises(RecordError, match=f"pool confirmation record is for {why}"):
            pf.read_confirm(data, week=WEEK, network=network, netuid=netuid)
    for network, netuid in ((None, 7), ("finney", None), ("finney", "7")):
        with pytest.raises(RecordError, match="read for a network and a netuid"):
            pf.read_confirm(data, week=WEEK, network=network, netuid=netuid)
    with pytest.raises(RecordError, match="for from_week 29, not 30"):
        pf.read_supersede(pf.supersede_bytes({**g["supersede"], "from_week": 29}), from_week=WEEK)
    with pytest.raises(RecordError, match="week must be an integer"):
        pf.read_exam(pf.exam_bytes(g["exam"]), week="30")


def test_the_caps_hold_the_largest_records(g):
    assert pf.CAPS == {"exam": 65536, "confirm": 65536, "supersede": 4096, "notice": 1024}
    assert pf.FILE_NAMES == {"exam": "exam-{week}.json", "confirm": "pool-confirm-{week}.json",
                             "supersede": "supersede-{week}.json", "notice": "supersede-notice-{week}.json"}
    assert json.loads((VECTORS / "vectors.json").read_bytes())["caps"] == pf.CAPS
    sets = [{"label": f"exam-{i:02d}", "manifest_sha256": "d" * 64, "count": 2 ** 20} for i in range(64)]
    assert len(pf.exam_bytes({**g["exam"], "sets": sets})) <= pf.CAPS["exam"]
    top = {**g["confirm"], "week": 10 ** 6 - 1, "sets": sets,
           "closing_block": {"number": 2 ** 53 - 1, "hash": "0x" + "f" * 64}}
    assert len(pf.confirm_bytes(top)) <= pf.CAPS["confirm"]
    assert len(pf.supersede_bytes({**g["supersede"], "reason": "exposure"})) <= pf.CAPS["supersede"]
    big = {**g["notice"], "block": 2 ** 32 - 1, "extrinsic_index": 2 ** 32 - 1, "event_index": 2 ** 32 - 1}
    assert len(pf.notice_bytes(big)) <= pf.CAPS["notice"]
    with pytest.raises(RecordError, match="sets must be a list of"):
        pf.exam_bytes({**g["exam"], "sets": sets + [{"label": "exam-zz", "manifest_sha256": "d" * 64, "count": 1}]})


def test_the_notice_remark_names_the_contracts_pool_lists(tmp_path):
    vc = world(tmp_path, **{**OPEN, "pool_lists": lists()})
    meta = json.loads((VECTORS / "vectors.json").read_bytes())
    want = hashlib.sha256(canonical(lists())).hexdigest()
    assert pf.pool_lists_sha256(vc) == want == meta["pool_lists_sha256"]
    remark = pf.notice_remark(vc, WEEK)
    assert remark == pf.REMARK_PREFIX + want == meta["remark"] and len(remark.encode()) == 85
    assert pf.read_notice(pf.notice_bytes({**good()["notice"], "remark": remark}))["remark"] == remark
    with pytest.raises(RecordError, match="the pool list from week 10 supersedes nothing: it has no notice"):
        pf.notice_remark(vc, 10)
    for week in (11, "30", 30.0, True, None):
        with pytest.raises(RecordError, match="names no pool list from week"):
            pf.notice_remark(vc, week)
    with pytest.raises(RecordError, match="names no pool lists"):
        pf.pool_lists_sha256(world(tmp_path, name="e.json"))
    for bad in (pf.pool_lists_sha256, lambda c: pf.notice_remark(c, WEEK)):
        with pytest.raises(ValueError, match="load_world"):
            bad(object())


def test_a_notice_names_the_lists_up_to_its_entry_so_later_entries_leave_it_alone(tmp_path):
    """The prefix rule (the vectors' notice_prefix): a from 10; b supersedes a from 20; c supersedes b from 30; a
    plain d from 82. The remarks of b and c are the same under [a, b, c] and [a, b, c, d] (and b's under [a, b]),
    while the whole value's hash changes; a change to an earlier entry changes every later remark."""
    meta = json.loads((VECTORS / "vectors.json").read_bytes())["notice_prefix"]
    value = meta["pool_lists"]
    assert value == IN_FORCE and [e["from_week"] for e in value] == [10, 20, 30, 82]
    contracts_ = {n: world(tmp_path, name=f"n{n}.json", **{**OPEN, "pool_lists": value[:n]}) for n in (2, 3, 4)}
    for n, vc in contracts_.items():
        for week, remark in meta["remarks"].items():
            if int(week) <= value[n - 1]["from_week"]:
                assert pf.notice_remark(vc, int(week)) == remark
        assert pf.pool_lists_sha256(vc) == meta["whole_sha256"][str(n)]
    assert len(set(meta["whole_sha256"].values())) == 3 and len(set(meta["remarks"].values())) == 2
    assert meta["remarks"]["20"] == pf.REMARK_PREFIX + hashlib.sha256(canonical(value[:2])).hexdigest()
    assert meta["remarks"]["30"] == pf.REMARK_PREFIX + hashlib.sha256(canonical(value[:3])).hexdigest()
    with pytest.raises(RecordError, match="from week 82 supersedes nothing"):
        pf.notice_remark(contracts_[4], 82)
    changed = copy.deepcopy(value)
    changed[0]["list_sha256"] = changed[1]["supersedes"]["list_sha256"] = "f" * 64
    moved = world(tmp_path, name="moved.json", **{**OPEN, "pool_lists": changed})
    assert all(pf.notice_remark(moved, int(w)) != r for w, r in meta["remarks"].items())


class Liar(str):
    """A str that says it equals anything: only a writer's caller can hand one in, never a reader's bytes."""

    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


def test_the_reasons_are_three_fixed_codes(g):
    assert pf.REASONS == ("defect", "exposure", "method")
    with pytest.raises(RecordError, match="reason must be one of"):
        pf.supersede_bytes({**g["supersede"], "reason": Liar("free text")})
    for reason in pf.REASONS:
        data = pf.supersede_bytes({**g["supersede"], "reason": reason})
        assert pf.read_supersede(data, from_week=WEEK)["reason"] == reason


def test_a_supersession_record_is_read_only_as_the_contracts_entry_names_it(tmp_path, g):
    vc = world(tmp_path, **{**OPEN, "pool_lists": lists()})
    data = (VECTORS / "supersede.json").read_bytes()
    assert pf.read_supersession(data, vc, WEEK) == g["supersede"]
    with pytest.raises(RecordError, match="supersede-30.json is not the record the contract names"):
        pf.read_supersession(pf.supersede_bytes({**g["supersede"], "reason": "defect"}), vc, WEEK)
    with pytest.raises(RecordError, match="the pool list from week 10 supersedes nothing"):
        pf.read_supersession(data, vc, 10)
    with pytest.raises(RecordError, match="names no pool list from week 31"):
        pf.read_supersession(data, vc, 31)
    with pytest.raises(RecordError, match="read from bytes"):
        pf.read_supersession(data.decode(), vc, WEEK)
    # the contract pins a record that replaces other lists, or is for another week: refused though its sha matches
    for change in ({"old_list_sha256": "c" * 64}, {"new_list_sha256": "c" * 64}, {"from_week": WEEK + 1}):
        other = pf.supersede_bytes({**g["supersede"], **change})
        value = lists()
        value[1]["supersedes"]["record_sha256"] = hashlib.sha256(other).hexdigest()
        pinned = world(tmp_path, name=f"p{len(change)}{sorted(change)[0]}.json", **{**OPEN, "pool_lists": value})
        with pytest.raises(RecordError, match="replaces other lists than the contract's entry|for from_week 31, not 30"):
            pf.read_supersession(other, pinned, WEEK)


def test_the_contract_names_the_vector_supersession_record(tmp_path):
    vc = world(tmp_path, **{**OPEN, "pool_lists": lists()})
    entry = vc.pool_lists[1]
    data = (VECTORS / "supersede.json").read_bytes()
    assert entry.supersedes.record_sha256 == hashlib.sha256(data).hexdigest()
    record = pf.read_supersede(data, from_week=entry.from_week)
    assert (record["old_list_sha256"], record["new_list_sha256"]) == (entry.supersedes.list_sha256,
                                                                      entry.list_sha256)


def test_the_refusal_vectors_for_ports(g):
    """vectors.json's refused list (bytes a port's reader must refuse, with words its message holds) is refused
    here."""
    meta = json.loads((VECTORS / "vectors.json").read_bytes())
    assert len(meta["refused"]) == len(_refusals(g))
    for item in meta["refused"]:
        with pytest.raises(RecordError, match=re.escape(item["message"])):
            read(item["kind"], item["bytes"].encode())


def test_the_pool_lists_vectors_for_ports(tmp_path):
    """vectors.json's pool_lists part: a value with the list in force at each week (null: none), and values
    load_world refuses, open or closed, each with words of its message (a regular expression)."""
    meta = json.loads((VECTORS / "vectors.json").read_bytes())["pool_lists_vectors"]
    assert (meta["value"], meta["edge"]["value"]) == (IN_FORCE, EDGE)
    for part in (meta, meta["edge"]):      # edge: a supersession from the replaced list's last week
        vc = world(tmp_path, name="v.json", pool_lists=part["value"])
        assert contracts.pool_lists_value(vc) == part["value"]
        for week, want in part["in_force"].items():
            found = contracts.list_in_force(vc.pool_lists, int(week))
            assert (found and found.list_sha256) == want
    assert len(meta["refused"]) == len(POOL_LISTS_REFUSED)
    for i, item in enumerate(meta["refused"]):
        with pytest.raises(ValueError, match=item["message"]):
            world(tmp_path, name=f"r{i}.json", pool_lists=item["value"])


def regenerate() -> None:
    """Write tests/vectors/pool-files (run by hand when a format changes)."""
    g = good()
    VECTORS.mkdir(parents=True, exist_ok=True)
    sha = {}
    for kind, obj in g.items():
        data = pf._WRITERS[kind](obj)
        (VECTORS / f"{kind}.json").write_bytes(data)
        sha[kind] = hashlib.sha256(data).hexdigest()
    refused = [{"kind": k, "message": m,
                "bytes": json.dumps(_edit(g[k], p, v), sort_keys=True, separators=(",", ":")) + "\n"}
               for k, p, v, m in _refusals(g)]
    value = lists()
    digest = hashlib.sha256(canonical(value)).hexdigest()
    meta = {"week": WEEK, "sha256": sha, "caps": pf.CAPS,
            "file_names": {k: v.format(week=WEEK) for k, v in pf.FILE_NAMES.items()},
            "pool_lists": value, "pool_lists_sha256": digest, "remark": pf.REMARK_PREFIX + digest,
            "notice_prefix": {"pool_lists": IN_FORCE,
                              "remarks": {str(e["from_week"]): pf.REMARK_PREFIX + hashlib.sha256(
                                  canonical(IN_FORCE[:i + 1])).hexdigest()
                                  for i, e in enumerate(IN_FORCE) if e["supersedes"] is not None},
                              "whole_sha256": {str(n): hashlib.sha256(canonical(IN_FORCE[:n])).hexdigest()
                                               for n in (2, 3, 4)}},
            "refused": refused,
            "pool_lists_vectors": {"value": IN_FORCE,
                                   "in_force": {str(w): s and s * 64 for w, s in IN_FORCE_WEEKS.items()},
                                   "edge": {"value": EDGE,
                                            "in_force": {str(w): s and s * 64 for w, s in EDGE_WEEKS.items()}},
                                   "refused": [{"value": v, "message": m} for v, m in POOL_LISTS_REFUSED]}}
    (VECTORS / "vectors.json").write_bytes(json.dumps(meta, indent=1, sort_keys=True).encode() + b"\n")
