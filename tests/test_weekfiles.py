"""The world-model week's files (invoera.weekfiles): the vector week byte for byte, every refusal of the strict
readers, the files against each other, and the record built from weekpay's own result."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from invoera import weekfiles as wf
from invoera import weekpay
from invoera import weekrecord as wr
from invoera.weekrecord import RecordError, canonical
from tests.test_pay import world
from tests.test_weekpay import BASE_COLD, BASE_HOT, T2_ONLY, WEEK, week_files

VECTORS = Path(__file__).resolve().parent / "vectors" / "week-files"
TREE = "1" * 40
NETWORK, NETUID = "finney", 123
HEAD = {"week": WEEK, "contract_version": "contract-v2.0", "subnet_tree": TREE, "network": NETWORK, "netuid": NETUID}
PLATFORM = {"python": "3.12.3", "libmpdec": "2.5.1", "decimal": "C", "machine": "x86_64", "bits": 64,
            "float_repr": "short"}
MEMBERS = {"panel:seasonal": "panel:T2-share", "panel:trees": "panel:T2-choice"}


def _attempts(name, status):
    if status == "complete":
        return {"confirm-a": ["done"]}
    return {"confirm-a": ["exit", "deadline"] if status == "incomplete" else []}


def index_bytes(tested: dict, network: str = NETWORK, netuid: int = NETUID) -> bytes:
    """The vector week's answer index: one answer of the first tested pack (answers-W.json, weekrecord's format)."""
    first = tested["tested"][0]
    return wr.index_bytes(WEEK, [(first["hotkey"], first["pack_sha256"], "confirm-a", 1, "c_0000000000000001",
                                  "a" * 64)], network=network, netuid=netuid)


def read_answers(data: bytes, network: str = NETWORK, netuid: int = NETUID) -> dict:
    return wr.read_index(data, week=WEEK, network=network, netuid=netuid)


def build(vc=None, network: str = NETWORK, netuid: int = NETUID) -> dict:
    """The vector week's six files as objects: weekpay's vector week in the formats of weekfiles (on another network
    and subnet when given)."""
    head = {**HEAD, "network": network, "netuid": netuid}
    close, tested, scores = week_files()
    open_ = {"format": wf.OPEN_FORMAT, **head, "list_sha256": "b" * 64, "exam_sha256": "c" * 64, "exam": None,
             "sets": [{"label": "exam-a", "manifest_sha256": "d" * 64, "count": 4}]}
    close = {"format": wf.CLOSE_FORMAT, **head, "closing_block": close["closing_block"], "slots": close["slots"],
             "owner_coldkey": close["owner_coldkey"], "chain_source": "own-node", "chain_disagreement": False}
    tested = {"format": wf.TESTED_FORMAT, **head, "slots_sha256": tested["slots_sha256"],
              "rank_rule": "last", "rank_fallback": None,
              "tested": sorted(tested["tested"], key=lambda t: t["hotkey"]), "zero": tested["zero"],
              "references": tested["references"], "lineage": tested["lineage"],
              "ranks": {n: [0, "0/1"] for names in tested["references"].values() for n in names[1:]},
              "cut": {h: [len(names) - 1, None] for h, names in tested["references"].items()}}
    confirm = {"format": wf.CONFIRM_FORMAT, **head, "closing_block": close["closing_block"], "list_sha256": "b" * 64,
               "confirm_sha256": "e" * 64, "sets": [{"label": "confirm-a", "manifest_sha256": "f" * 64, "count": 4}]}
    scores = {"format": wf.SCORES_FORMAT, **head, "cases": scores["cases"],
              "rows": {MEMBERS.get(k, k): v for k, v in scores["rows"].items()},
              "runs": scores["runs"], "attempts": {k: _attempts(k, s) for k, s in scores["runs"].items()},
              "bars": {"T2": "T2-share"}}
    files = {"open": open_, "close": close, "tested": tested, "confirm": confirm, "scores": scores}
    hashes = {k: hashlib.sha256(wf._WRITERS[k](v)).hexdigest() for k, v in files.items()}
    result = weekpay.week_result(vc, WEEK, close, tested, scores, (BASE_COLD, BASE_HOT)) if vc is not None else None
    record = {"format": wf.RECORD_FORMAT, **head, "settled": True, "failed": None, "cause": None,
              "validator_image": "sha256:" + "8" * 64, "platform": PLATFORM,
              "closing_block": close["closing_block"], "slots_sha256": tested["slots_sha256"], "list_sha256": "b" * 64,
              "chain_source": "own-node", "chain_disagreement": False,
              "sets": [{"label": "confirm-a", "kind": "confirm", "manifest_sha256": "f" * 64},
                       {"label": "exam-a", "kind": "exam", "manifest_sha256": "d" * 64}],
              "tested": tested["tested"], "rank_rule": "last", "rank_fallback": None,
              "hotkeys": result.hotkeys if result else {}, "small": result.small if result else {},
              "shares": result.shares if result else {}, "unearned": result.unearned if result else "1/1",
              "bars": {"T2": {"member": "T2-share", "skill_micro": 0}}, "carried": {},
              "answers_sha256": hashlib.sha256(index_bytes(tested, network, netuid)).hexdigest(), "scores_sha256": hashes["scores"], "tested_sha256": hashes["tested"],
              "confirm_sha256": hashes["confirm"]}
    return {**files, "record": record}


@pytest.fixture(scope="module")
def vc(tmp_path_factory):
    return world(tmp_path_factory.mktemp("c"), **T2_ONLY)


@pytest.fixture(scope="module")
def good(vc):
    return build(vc)


@pytest.fixture(scope="module")
def answers(good):
    return read_answers(index_bytes(good["tested"]))


READERS = {"open": wf.read_open, "close": wf.read_close, "tested": wf.read_tested, "confirm": wf.read_confirm,
           "scores": wf.read_scores, "record": wf.read_record}


def read(kind, data, week=WEEK, tree=TREE, network=NETWORK, netuid=NETUID):
    return READERS[kind](data, week=week, subnet_tree=tree, network=network, netuid=netuid)


# --- the vector week ----------------------------------------------------------------------------------------------

def test_the_vector_files_are_the_writers_bytes_and_read_back(good):
    meta = json.loads((VECTORS / "vectors.json").read_bytes())
    data = index_bytes(good["tested"])
    assert data == (VECTORS / "answers.json").read_bytes() and read_answers(data)["network"] == NETWORK
    assert hashlib.sha256(data).hexdigest() == meta["sha256"]["answers"] == good["record"]["answers_sha256"]
    for kind, obj in good.items():
        data = wf._WRITERS[kind](obj)
        assert data == (VECTORS / f"{kind}.json").read_bytes(), kind
        assert hashlib.sha256(data).hexdigest() == meta["sha256"][kind]
        assert read(kind, data) == obj
    assert meta["week"] == WEEK and meta["subnet_tree"] == TREE
    assert meta["network"] == NETWORK and meta["netuid"] == NETUID


def test_the_record_carries_weekpays_result_and_pay_reads_the_files_as_the_readers_give_them(vc, good):
    files = {k: read(k, wf._WRITERS[k](v)) for k, v in good.items()}
    result = weekpay.week_result(vc, WEEK, files["close"], files["tested"], files["scores"], (BASE_COLD, BASE_HOT))
    assert result.failed is None and result.shares == files["record"]["shares"]
    assert files["record"]["shares"] and files["record"]["unearned"] == "7/10"


def test_the_files_agree(good, answers):
    hashes = {k: hashlib.sha256(wf._WRITERS[k](v)).hexdigest() for k, v in good.items()}
    hashes["answers"] = good["record"]["answers_sha256"]
    wf.check_week(open_=good["open"], close=good["close"], tested=good["tested"], confirm=good["confirm"],
                  scores=good["scores"], record=good["record"], answers=answers, hashes=hashes)


def test_write_file_writes_once_under_the_files_name(tmp_path, good):
    sha = wf.write_file(tmp_path, "close", good["close"])
    data = (tmp_path / f"close-{WEEK}.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha and read("close", data) == good["close"]
    with pytest.raises(RecordError):
        wf.write_file(tmp_path, "record-v1", good["close"])


# --- every reader: the generic refusals ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", sorted(READERS))
def test_a_reader_refuses_another_week_or_tree_and_any_other_bytes(good, kind):
    data = wf._WRITERS[kind](good[kind])
    with pytest.raises(RecordError, match="file is for week"):
        read(kind, data, week=WEEK + 1)
    with pytest.raises(RecordError, match="file is for subnet_tree"):
        read(kind, data, tree="2" * 40)
    with pytest.raises(RecordError, match="not the ones this module writes"):
        read(kind, data[:-1] + b" \n")
    with pytest.raises(RecordError, match="not the ones this module writes"):
        read(kind, json.dumps(json.loads(data), sort_keys=True, indent=1).encode() + b"\n")
    with pytest.raises(RecordError, match="a key appears twice"):
        read(kind, b'{"week":1,' + data[1:])
    with pytest.raises(RecordError, match="is read from bytes"):
        read(kind, data.decode())


@pytest.mark.parametrize("kind", sorted(READERS))
def test_a_reader_refuses_a_file_over_its_cap_before_parsing(good, kind, monkeypatch):
    data = wf._WRITERS[kind](good[kind])
    monkeypatch.setitem(wf.CAPS, kind, len(data) - 1)
    monkeypatch.setattr(wf, "_verified", lambda *a: pytest.fail("parsed"))
    with pytest.raises(RecordError, match=f"at most {len(data) - 1} bytes"):
        read(kind, data)


# --- each file's own refusals -------------------------------------------------------------------------------------

def _edit(obj, path, value):
    if path is None:                      # several edits: value is [(path, value), ...]
        for p, v in value:
            obj = _edit(obj, p, v)
        return obj
    obj = copy.deepcopy(obj)
    *head, last = path
    target = obj
    for key in head:
        target = target[key]
    if value is DELETE:
        del target[last]
    else:
        target[last] = value
    return obj


DELETE = object()


def _refusals(good):
    slots = good["close"]["slots"]
    tested = good["tested"]["tested"]
    hk0, pack0 = tested[0]["hotkey"], tested[0]["pack_sha256"]
    champ = next(n for names in good["tested"]["references"].values() for n in names[1:])
    hk_c = next(h for h, names in good["tested"]["references"].items() if champ in names)
    other = next(n for names in good["tested"]["references"].values() for n in names[1:] if champ not in names)
    crash_pack = next(k for k, s in good["scores"]["runs"].items() if s == "validator-crash" and k.startswith("pack:"))
    done_pack = next(k for k, s in good["scores"]["runs"].items() if s == "complete" and k.startswith("pack:"))
    done_champ = next(k for k, s in good["scores"]["runs"].items() if s == "complete" and k.startswith("champion:"))
    some_row = good["scores"]["rows"]["r0"][0]
    inc_champ = next(k for k, s in good["scores"]["runs"].items() if s == "incomplete")
    zero_hk = next(iter(good["tested"]["zero"]))
    paid_hk = next(h for h, e in good["record"]["hotkeys"].items() if e["reference"])
    return [
        ("open", ["contract_version"], "contract-v1.4", "contract_version must be contract-v2.0"),
        ("open", ["subnet_tree"], "A" * 40, "subnet_tree must be 40 lowercase hex digits"),
        ("open", ["exam"], "late", "exam must be null or one of"),
        ("open", ["exam"], "exam-refused", "has exam sets exactly when exam is null"),
        ("open", ["exam_sha256"], None, "exam_sha256 is null exactly when"),
        ("open", ["sets", 0, "count"], 0, "sets must be a list of"),
        ("open", ["list_sha256"], "b" * 63, "list_sha256 must be a sha-256"),
        ("open", ["network"], "Finney", "network must be a network's name"),
        ("open", ["network"], "wss://entrypoint-finney.opentensor.ai:443", "network must be a network's name"),
        ("open", ["netuid"], 65536, "netuid must be a subnet id"),
        ("open", ["netuid"], DELETE, "an open file has exactly the keys"),
        ("close", ["closing_block", "number"], 2 ** 53, "closing_block must be"),
        ("close", ["owner_coldkey"], DELETE, "a close file has exactly the keys"),
        ("close", ["owner_coldkey"], "5" * 48, "owner_coldkey must be an SS58 address or null"),
        ("close", ["slots"], slots[::-1], "sorted by uid"),
        ("close", ["slots"], slots + [[99, slots[0][1], slots[0][2]]], "a hotkey holds one slot"),
        ("close", ["slots"], slots + [[99, "5" * 48, slots[0][2]]], "slots must be [[uid, hotkey, coldkey]]"),
        ("close", ["slots", 0, 0], 65536, "slots must be [[uid, hotkey, coldkey]]"),
        ("close", ["chain_source"], "public", "chain_source must be one of"),
        ("close", ["chain_disagreement"], 0, "chain_disagreement must be true or false"),
        ("close", ["closing_block", "hash"], "0x" + "A" * 64, "closing_block must be"),
        ("tested", ["tested"], tested[::-1], "sorted by hotkey"),
        ("tested", ["tested", 1, "pack_sha256"], pack0, "two hotkeys never have the same tested pack"),
        ("tested", ["tested", 0, "fallback"], "late", "tested must be [{hotkey"),
        ("tested", ["tested", 0, "fallback"], True, "tested must be [{hotkey"),
        ("tested", ["zero", hk0], "no-pack", "in tested or in zero, never both"),
        ("tested", ["zero", slots[0][1]], "No-Pack", "zero must be {hotkey: code}"),
        ("tested", ["zero", zero_hk], "made-up-code", "zero must be {hotkey: code}"),
        ("tested", ["references", hk0], [champ, "bar"], "a reference list is \"bar\" then"),
        ("tested", ["references", hk0], ["bar", champ, pack0], "its champion only first"),
        ("tested", ["ranks", champ], [2, "0/1"], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], [0, "2/4"], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], [0, "-0/1"], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], [0, "1/0"], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], [0, 1], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], [True, "0/1"], "ranks must be {sha-256: [tier 0 or 1"),
        ("tested", ["ranks", champ], DELETE, "every champion but an exact copy's own pack has a ranking input"),
        ("tested", ["ranks", "a" * 64], [0, "0/1"], "ranks holds exactly the champions taken by rank"),
        ("tested", ["cut"], DELETE, "a tested file has exactly the keys"),
        ("tested", ["cut", hk_c], [1, "bar"], "cut must be {tested hotkey"),
        ("tested", ["cut", hk_c], [-1, None], "cut must be {tested hotkey"),
        ("tested", ["cut", hk_c], DELETE, "cut must be {tested hotkey"),
        ("tested", ["cut", hk_c], [5, None], "names a pack left out exactly when there is one"),
        ("tested", ["cut", hk_c], [2, champ], "names a pack left out exactly when there is one"),
        ("tested", ["cut", hk_c], [0, None], "names a pack left out exactly when there is one"),
        ("tested", ["cut", hk_c], [0, "a" * 64], "names a pack left out exactly when there is one"),
        ("tested", ["cut", hk_c], [2, "a" * 64], "the strongest pack left out has a ranking input"),
        ("tested", ["lineage", champ], [other], "only packs named next to it"),
        ("tested", ["references", hk0], ["bar"] + ["%064x" % i for i in range(9)], "at most 8 distinct"),
        ("tested", ["references", hk0], DELETE, "one list per tested hotkey"),
        ("tested", ["references", hk0], ["bar", champ, champ], "a reference list is \"bar\" then"),
        ("tested", ["lineage", "a" * 64], [], "exactly the champions the references name"),
        ("tested", ["lineage", champ], [champ], "not itself"),
        ("tested", ["rank_fallback"], "no-exam", "only for rank_rule \"best_exam\""),
        ("tested", ["rank_rule"], "best", "rank_rule must be one of"),
        ("confirm", ["sets"], [], "at least one set"),
        ("confirm", ["confirm_sha256"], None, "must be sha-256"),
        ("scores", ["rows", "panel:seasonal"], [], "a rows owner is r0, panel:<member>"),
        ("scores", ["rows", "r0"], [some_row, some_row], "rows must be sorted, each row once"),
        ("scores", ["rows", "r0", 0, 2], 7, "any other row null"),
        ("scores", ["rows", "r0", 0, 1], "T3", "has its horizon"),
        ("scores", ["rows", "r0", 0, 4], "0x1.0p+0", "a loss is float.hex"),
        ("scores", ["rows", "r0", 0, 4], "inf", "a loss is float.hex"),
        ("scores", ["rows", "r0", 0, 4], "nan", "a loss is float.hex"),
        ("scores", ["rows", "r0", 0, 4], (-1.0).hex(), "a loss is float.hex"),
        ("scores", ["rows", "r0", 0, 4], (-0.0).hex(), "a loss is float.hex"),
        ("scores", ["rows", "panel:T2-share", 0, 4], (-0.5).hex(), "a loss is float.hex"),
        ("scores", ["rows", "panel:T2-share", 0, 4], "-inf", "a loss is float.hex"),
        ("scores", ["rows", done_pack, 0, 4], "NaN", "a loss is float.hex"),
        ("scores", ["rows", done_pack, 0, 4], "0x1.0p+0", "a loss is float.hex"),
        ("scores", ["rows", "r0", 0, 0], "c_00000000000000ff", "names a case the scores file does not hold"),
        ("scores", ["runs", crash_pack], "incomplete", "a tested pack's run is never incomplete"),
        ("scores", ["runs", "r0"], "complete", "runs are of pack: and champion: owners only"),
        ("scores", ["attempts", done_pack, "confirm-a"], ["exit", "done"], "a second attempt only after"),
        ("scores", ["attempts", done_pack, "confirm-a"], [], "a complete run has an attempt on every set"),
        ("scores", ["attempts", done_champ, "confirm-a"], ["exit"], "keeps its first attempt that ended done"),
        ("scores", ["attempts", done_champ, "confirm-a"], ["done", "done"], "keeps its first attempt that ended done"),
        ("scores", ["attempts", done_pack, "confirm-a"], ["killed"], "an attempts list holds at most 2"),
        ("scores", ["attempts", crash_pack], DELETE, "one entry per run"),
        ("scores", ["attempts", done_pack], ["done"], "one list for each set of the cases"),
        ("scores", ["attempts", done_pack, "confirm-b"], ["done"], "one list for each set of the cases"),
        ("scores", ["bars", "T2"], "T3-ets", "bars must be {track"),
        ("scores", None, [(["rows", "panel:T3-ets"], good["scores"]["rows"]["panel:T2-share"]),
                          (["bars", "T2"], "T3-ets")], "bars must be {track"),
        ("scores", ["rows", done_pack], DELETE, "a complete run has its rows"),
        ("scores", ["rows", "pack:" + "a" * 64], [], "every pack and champion owner has a run"),
        ("scores", ["attempts", inc_champ, "confirm-a"], ["exit"], "an incomplete champion has two faulted attempts on some set"),
        ("scores", ["attempts", inc_champ, "confirm-a"], ["exit", "done"], "an incomplete champion has two faulted attempts on some set"),
        ("scores", ["cases", "c_0000000000000001", "label"], "Confirm", "cases must be {case"),
        ("record", ["unearned"], "6/10", "lowest terms"),
        ("record", ["unearned"], "3/5", "add up to exactly 1"),
        ("record", ["failed"], "files", "failed must be null or one of"),
        ("record", ["cause"], "files", "cause is null in a settled week"),
        ("record", ["failed"], "settle-overrun", "cause is null in a settled week"),
        ("record", ["sets"], list(reversed(good["record"]["sets"])), "sorted, each label once"),
        ("record", ["carried", hk0], "0/1", "a carried amount is above 0"),
        ("record", ["bars", "T2", "member"], "T3-ets", "bars must be {track"),
        ("record", ["answers_sha256"], None, "null only in a failed week"),
        ("record", ["settled"], False, "settled must be true"),
        ("record", ["validator_image"], "registry.example:5000/validator@sha256:" + "8" * 64,
         "validator_image must be the image's digest"),
        ("record", ["validator_image"], "invoera-validator:0.3.0", "validator_image must be the image's digest"),
        ("record", ["hotkeys", zero_hk, "zero"], "made-up-code", "a hotkey's zero is null or a code"),
        ("record", None, [(["hotkeys", zero_hk, "reference"], {"T2": "bar"}),
                          (["hotkeys", zero_hk, "gain"], {"T2": None})], "has no reference and earns nothing"),
        ("record", ["hotkeys", zero_hk, "earned"], {"T2": "1/2"}, "has no reference and earns nothing"),
        ("record", ["hotkeys", paid_hk, "gain"], {}, "a gain for each reference"),
        ("record", None, [(["failed"], "settle-lost"), (["cause"], "files"), (["hotkeys"], {}), (["small"], {}),
                          (["shares"], {}), (["unearned"], "1/1"), (["carried"], {hk0: "1/2"})],
         "a failed week has no hotkeys, small, shares or carried"),
    ]


def _generic(good):
    """Refusals of the bytes themselves, which a port most often gets wrong: (kind, bytes, words of the message)."""
    def data(kind, path=None, value=None):
        return canonical(good[kind] if path is None else _edit(good[kind], path, value))
    return [
        ("open", data("open").replace(b'"exam":null,', b'"exam":null,"exam":null,', 1), "a key appears twice"),
        ("close", data("close").replace(b",", b", ", 1), "the bytes are not the ones this module writes"),
        ("tested", data("tested")[:-1], "the bytes are not the ones this module writes"),
        ("confirm", data("confirm", ["week"], WEEK + 1), "is for week"),
        ("scores", data("scores", ["subnet_tree"], "2" * 40), "is for subnet_tree"),
        ("record", data("record", ["network"], "test"), "is for network"),
        ("open", data("open", ["netuid"], NETUID + 1), "is for netuid"),
        ("record", data("record", ["tested", 0, "block"], 2 ** 53), "tested must be the tested file's list"),
        ("record", data("record", ["tested", 0, "block"], 2 ** 53 - 1), "the record's tested list is not"),
    ]


def _disagree(good):
    """Records each reader accepts and check_week refuses against the good week: (kind, object, words)."""
    zero_hk = next(iter(good["tested"]["zero"]))
    paid = next(h for h in sorted(good["record"]["shares"]))
    outside = good["close"]["slots"][0][2]                     # an address that holds no slot (a coldkey)
    shares = dict(good["record"]["shares"])
    moved = {**{h: v for h, v in shares.items() if h != paid}, zero_hk: shares[paid]}
    return [
        ("record", _edit(_edit(good["record"], ["hotkeys", zero_hk, "zero"], None), ["shares"], moved),
         "the record's zero codes are not the tested file's"),
        ("record", _edit(good["record"], ["shares"], {**{h: v for h, v in shares.items() if h != paid},
                                                      outside: shares[paid]}),
         "a share or a carried amount goes to a hotkey that is not an earning slot hotkey"),
        ("record", _edit(good["record"], ["carried", outside], "1/10"),
         "a share or a carried amount goes to a hotkey that is not an earning slot hotkey"),
        ("record", _edit(good["record"], ["carried", zero_hk], "1/10"),
         "a share or a carried amount goes to a hotkey that is not an earning slot hotkey"),
        ("record", _edit(good["record"], ["bars", "T2", "member"], "T2-choice"), "the record's bars are not"),
    ]


def test_the_generic_refusals(good):
    generic = _generic(good)
    for kind, data, message in generic[:-1]:
        with pytest.raises(RecordError, match=re.escape(message)):
            read(kind, data)
    kind, data, message = generic[-1]                 # the largest whole number reads; it is not the tested file's
    with pytest.raises(RecordError, match=re.escape(message)):
        _check(good, **{kind: read(kind, data)})


def test_a_record_that_pays_or_codes_against_the_tested_file_is_refused(good):
    for kind, obj, message in _disagree(good):
        assert read(kind, wf._WRITERS[kind](obj)) == obj                  # each file alone reads
        with pytest.raises(RecordError, match=re.escape(message)):
            _check(good, **{kind: obj})


def test_the_record_is_checked_against_the_sha256_of_the_files_given(good, answers):
    with pytest.raises(RecordError, match="must be given"):
        _check(good, scores=None)
    with pytest.raises(RecordError, match="the record names the answers file by sha-256: it must be given"):
        _check(good, answers=None)
    files = {"open_": good["open"], "close": good["close"], "tested": good["tested"], "confirm": good["confirm"],
             "scores": good["scores"], "record": good["record"], "answers": answers}
    wf.check_week(**files)                                                # computed here, no hashes needed
    with pytest.raises(RecordError, match="a sha-256 given is not of the file given"):
        wf.check_week(**files, hashes={"scores": "a" * 64})


def test_every_listed_refusal(good):
    for kind, path, value, message in _refusals(good):
        bad = _edit(good[kind], path, value)
        with pytest.raises(RecordError, match=re.escape(message)):
            wf._WRITERS[kind](bad)
        with pytest.raises(RecordError, match=re.escape(message)):
            read(kind, canonical(bad))


def test_a_failed_week_has_no_pay_and_names_its_cause(good):
    failed = {**good["record"], "failed": "settle-overrun", "cause": "files", "hotkeys": {}, "small": {}, "shares": {},
              "unearned": "1/1", "carried": {}, "answers_sha256": None, "scores_sha256": None,
              "confirm_sha256": None}
    assert read("record", wf.record_bytes(failed))["cause"] == "files"
    with pytest.raises(RecordError, match="every share unearned"):
        wf.record_bytes({**failed, "unearned": "7/10", "shares": good["record"]["shares"]})
    owner = good["close"]["owner_coldkey"]
    for to in (owner, good["close"]["slots"][0][1]):         # a failed week has no earners: it carries nothing
        with pytest.raises(RecordError, match="a failed week has no hotkeys, small, shares or carried"):
            wf.record_bytes({**failed, "failed": "settle-lost", "carried": {to: "1/2"}})
    assert "settle-overrun" in wf.FAIL_CODES and "files" not in wf.FAIL_CODES and "files" in wf.FAIL_CAUSES


def test_a_tested_pack_retry_is_taken_only_when_the_journal_rule_allows_it(good, monkeypatch):
    done_pack = next(k for k, s in good["scores"]["runs"].items() if s == "complete" and k.startswith("pack:"))
    two = _edit(good["scores"], ["attempts", done_pack, "confirm-a"], ["deadline", "done"])
    monkeypatch.setattr(wf, "TESTED_RETRY_OUTCOMES", frozenset({"deadline", "memory"}))
    assert read("scores", wf.scores_bytes(two))["attempts"][done_pack] == {"confirm-a": ["deadline", "done"]}
    with pytest.raises(RecordError, match="a second attempt only after"):
        wf.scores_bytes(_edit(good["scores"], ["attempts", done_pack, "confirm-a"], ["exit", "done"]))


def test_attempts_are_kept_per_set_and_an_incomplete_champion_needs_two_faults_on_one_set(good):
    scores = copy.deepcopy(good["scores"])
    scores["cases"]["c_00000000000000fe"] = {"label": "confirm-b", "group": "1"}
    for name, by_label in scores["attempts"].items():
        by_label["confirm-b"] = list(by_label["confirm-a"])
    inc = next(k for k, s in scores["runs"].items() if s == "incomplete")
    scores["attempts"][inc]["confirm-b"] = ["done"]
    assert read("scores", wf.scores_bytes(scores))["attempts"][inc] == {"confirm-a": ["exit", "deadline"],
                                                                         "confirm-b": ["done"]}
    scores["attempts"][inc]["confirm-a"] = ["done"]
    with pytest.raises(RecordError, match="two faulted attempts on some set"):
        wf.scores_bytes(scores)


def test_a_packs_or_champions_loss_may_be_any_float_and_r0s_and_the_panels_only_finite(good):
    """A pack's NaN, inf or negative loss is written as float.hex and kept: the pay rule zeroes that hotkey alone.
    R0's and the panel's are the week's facts and must be finite and at least 0, with no minus sign."""
    pack = next(k for k, s in good["scores"]["runs"].items() if s == "complete" and k.startswith("pack:"))
    champ = next(k for k, s in good["scores"]["runs"].items() if s == "complete" and k.startswith("champion:"))
    for name in (pack, champ):
        for value in (float("nan"), float("inf"), float("-inf"), -2.5, -0.0):
            scores = _edit(good["scores"], ["rows", name, 0, 4], value.hex())
            assert read("scores", wf.scores_bytes(scores))["rows"][name][0][4] == value.hex()
    for value in (-1.0, -0.0):                       # the pay rule reads R0's and the panel's as at least 0
        with pytest.raises(RecordError, match="a loss is float.hex"):
            wf.scores_bytes(_edit(good["scores"], ["rows", "r0", 0, 4], value.hex()))
    assert read("scores", wf.scores_bytes(_edit(good["scores"], ["rows", "r0", 0, 4], (0.0).hex())))


def test_open_file_forms_of_a_week_without_an_exam(good):
    none = {**good["open"], "exam": "no-exam", "exam_sha256": None, "sets": []}
    assert read("open", wf.open_bytes(none))["exam"] == "no-exam"
    refused = {**good["open"], "exam": "exam-panel", "sets": []}
    assert read("open", wf.open_bytes(refused))["exam_sha256"] == "c" * 64


# --- the files against each other ---------------------------------------------------------------------------------

def _check(good, **changes):
    files = {"open_": good["open"], "close": good["close"], "tested": good["tested"], "confirm": good["confirm"],
             "scores": good["scores"], "record": good["record"]}
    hashes = {k.rstrip("_"): hashlib.sha256(wf._WRITERS[k.rstrip("_")](v)).hexdigest()
              for k, v in files.items() if k not in changes}          # the unchanged files' (each file's own)
    if "answers" not in changes:
        files["answers"] = read_answers(index_bytes(good["tested"]))
        hashes["answers"] = good["record"]["answers_sha256"]
    wf.check_week(**{**files, **changes}, hashes=hashes)


def test_the_answer_index_is_held_to_the_record_and_to_the_weeks_network(good):
    """A rehearsal's index of the same week on another network or subnet, or another index of this week, is refused
    against this week's record."""
    other_rows = wr.index_bytes(WEEK, [], network=NETWORK, netuid=NETUID)
    with pytest.raises(RecordError, match="the record's answers_sha256 is not the answers file's"):
        _check(good, answers=read_answers(other_rows))
    for network, netuid in (("test", NETUID), (NETWORK, NETUID + 1)):
        rehearsal = read_answers(index_bytes(good["tested"], network, netuid), network, netuid)
        with pytest.raises(RecordError, match="the answer index is of another week, network or netuid"):
            _check(good, answers=rehearsal)
    with pytest.raises(RecordError, match="a sha-256 given is not of the file given"):
        wf.check_week(open_=good["open"], close=good["close"], tested=good["tested"],
                      answers=read_answers(index_bytes(good["tested"])), hashes={"answers": "a" * 64})


def test_a_whole_week_on_another_network_is_read_and_checked_on_that_network(vc):
    """Nothing in the readers or check_week assumes finney: the vector week on test/124 reads back on test/124 and
    passes check_week with its own index, and no file of it reads on finney/123."""
    other = build(vc, "test", 124)
    for kind in READERS:
        data = wf._WRITERS[kind](other[kind])
        assert read(kind, data, network="test", netuid=124) == other[kind]
        with pytest.raises(RecordError):
            read(kind, data)
    index = read_answers(index_bytes(other["tested"], "test", 124), "test", 124)
    wf.check_week(open_=other["open"], close=other["close"], tested=other["tested"], confirm=other["confirm"],
                  scores=other["scores"], record=other["record"], answers=index,
                  hashes={"answers": other["record"]["answers_sha256"]})


@pytest.mark.parametrize("which, path, value, message", [
    ("confirm", ["closing_block", "number"], 4999, "not of the closing block"),
    ("confirm", ["list_sha256"], "a" * 64, "not of the open file's pool list"),
    ("tested", ["slots_sha256"], "a" * 64, "not of the close file's slots"),
    ("record", ["tested_sha256"], "a" * 64, "tested_sha256 is not the tested file's"),
    ("record", ["scores_sha256"], "a" * 64, "scores_sha256 is not the scores file's"),
    ("record", ["confirm_sha256"], "a" * 64, "confirm_sha256 is not the confirm file's"),
    ("record", ["chain_disagreement"], True, "does not repeat the close and open files' facts"),
    ("record", ["rank_fallback"], "no-exam", "tested list is not the file's"),
    ("record", ["sets", 0, "manifest_sha256"], "0" * 64, "sets are not the open and confirm files'"),
    ("scores", ["cases", "c_0000000000000001", "label"], "exam-a", "of a set the confirm file does not hold"),
    ("close", ["week"], WEEK + 1, "different weeks, trees, networks or netuids"),
    ("tested", ["network"], "test", "different weeks, trees, networks or netuids"),
    ("record", ["netuid"], NETUID + 1, "different weeks, trees, networks or netuids"),
])
def test_files_that_disagree_are_refused(good, which, path, value, message):
    key = "open_" if which == "open" else which
    with pytest.raises(RecordError, match=message):
        _check(good, **{key: _edit(good[which], path, value)})


def test_a_slot_hotkey_missing_from_tested_and_zero_is_refused(good):
    hk = next(iter(good["tested"]["zero"]))
    tested = _edit(good["tested"], ["zero", hk], DELETE)
    with pytest.raises(RecordError, match="every slot hotkey is in exactly one"):
        _check(good, tested=tested)


def test_a_scores_file_with_a_run_the_tested_file_does_not_name_is_refused(good):
    extra = "champion:" + "a" * 64
    scores = _edit(_edit(good["scores"], ["runs", extra], "validator-crash"), ["attempts", extra], {"confirm-a": []})
    with pytest.raises(RecordError, match="runs are not the tested file's packs and champions"):
        _check(good, scores=scores)


def test_a_record_without_an_entry_for_each_slot_hotkey_is_refused(good):
    hk = next(iter(good["record"]["hotkeys"]))
    with pytest.raises(RecordError, match="one entry per slot hotkey"):
        _check(good, record=_edit(good["record"], ["hotkeys", hk], DELETE))


def test_a_scores_file_missing_a_champions_run_is_refused(good):
    name = next(k for k in good["scores"]["runs"] if k.startswith("champion:"))
    scores = _edit(_edit(good["scores"], ["runs", name], DELETE), ["attempts", name], DELETE)
    with pytest.raises(RecordError, match="runs are not the tested file's packs and champions"):
        _check(good, scores=scores)


def test_the_refusal_vectors_for_ports(good):
    """vectors.json's refused list (bytes a port's reader must refuse, with words its message holds, as plain
    text) is refused here."""
    meta = json.loads((VECTORS / "vectors.json").read_bytes())
    assert len(meta["refused"]) == len(_refusals(good)) + len(_generic(good)) - 1
    for item in meta["refused"]:
        with pytest.raises(RecordError, match=re.escape(item["message"])):
            read(item["kind"], item["bytes"].encode())
    assert len(meta["disagree"]) == len(_disagree(good)) + 1
    for item in meta["disagree"]:
        obj = read(item["kind"], item["bytes"].encode())
        with pytest.raises(RecordError, match=re.escape(item["message"])):
            _check(good, **{item["kind"]: obj})


def regenerate(vc) -> None:
    """Write tests/vectors/week-files from build(vc) (run by hand when a format changes)."""
    good = build(vc)
    VECTORS.mkdir(parents=True, exist_ok=True)
    sha = {}
    for kind, obj in good.items():
        data = wf._WRITERS[kind](obj)
        (VECTORS / f"{kind}.json").write_bytes(data)
        sha[kind] = hashlib.sha256(data).hexdigest()
    index = index_bytes(good["tested"])
    (VECTORS / "answers.json").write_bytes(index)
    sha["answers"] = hashlib.sha256(index).hexdigest()
    generic = _generic(good)
    refused = [{"kind": k, "message": m, "bytes": canonical(_edit(good[k], path, v)).decode()}
               for k, path, v, m in _refusals(good)] + [{"kind": k, "message": m, "bytes": b.decode()}
                                                         for k, b, m in generic[:-1]]
    disagree = [{"kind": k, "message": m, "bytes": wf._WRITERS[k](o).decode()} for k, o, m in _disagree(good)]
    k, b, m = generic[-1]                                   # 2^53 - 1 reads; the record then disagrees
    disagree.append({"kind": k, "message": m, "bytes": b.decode()})
    meta = {"week": WEEK, "subnet_tree": TREE, "network": NETWORK, "netuid": NETUID, "sha256": sha,
            "refused": refused, "disagree": disagree}
    (VECTORS / "vectors.json").write_bytes(json.dumps(meta, indent=1, sort_keys=True).encode() + b"\n")
