"""The week open (invoera.weekopen): the pool list in force, the owner's notice of a supersession read on two archive
nodes, and the week's exam sets, on the fake chain."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from invoera import poolfiles as pf
from invoera import weekfiles as wf
from invoera.chain import CheckedChain, FakeChain, OwnerRemark
from invoera.weekopen import OPEN_FAULTS, NotOpen, honoured, open_week
from invoera.weekrecord import RecordError
from tests.test_cases import read_lines, rewrite_manifest, write_set
from tests.test_pay import OPEN, world

NETUID, OWNER, TREE, NETWORK = 7, "5Owner-coldkey", "ab" * 20, "finney"
W = 30                                    # the week opened, and the superseding list's from_week
ROUND, OFFSET, BLOCK_SECONDS = 604800, 432000, 12


def week_block(week: int) -> int:
    """The first block at or after week_start(week) on the fake chain (genesis 0, 12 s blocks)."""
    return -(-(week * ROUND + OFFSET) // BLOCK_SECONDS)


DEADLINE = (W - 1) * ROUND + OFFSET       # week_start(W - 1)
ON_TIME, LATE = week_block(W - 2) + 1000, week_block(W - 1) + 1000
RECORD = {"format": pf.SUPERSEDE_FORMAT, "old_list_sha256": "a" * 64, "new_list_sha256": "b" * 64,
          "from_week": W, "reason": "method"}


def lists(record=RECORD, extra=()):
    return [{"from_week": 10, "to_week": 61, "list_sha256": "a" * 64, "supersedes": None},
            {"from_week": W, "to_week": W + 51, "list_sha256": "b" * 64,
             "supersedes": {"list_sha256": "a" * 64,
                            "record_sha256": hashlib.sha256(pf.supersede_bytes(record)).hexdigest()}}, *extra]


class Week:
    """A contract with lists a and b (b supersedes a from week 30), a pool with b's record, its notice and week 30's
    exam (two sets with panels), and two fake archive nodes at week 30's start plus an hour."""

    def __init__(self, tmp_path: Path, notice_block: int = ON_TIME, **contract):
        self.tmp = tmp_path
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.contract = world(tmp_path, **{**OPEN, "netuid": NETUID, "pool_lists": lists(), **contract})
        self.pool = tmp_path / "pool"
        (self.pool / "published").mkdir(parents=True)
        (self.pool / "sets").mkdir()
        superseding = any(e.from_week == W and e.supersedes for e in self.contract.pool_lists)
        self.remark = pf.notice_remark(self.contract, W) if superseding else pf.REMARK_PREFIX + "0" * 64
        self.publish("supersede", W, pf.supersede_bytes(RECORD))
        self.publish("notice", W, pf.notice_bytes({"format": pf.NOTICE_FORMAT, "block": notice_block,
                                                   "extrinsic_index": 2, "event_index": 0, "remark": self.remark}))
        self.sets = [self.add_set("w30-exam-a"), self.add_set("w30-exam-b")]
        self.exam()
        head = week_block(W) + 300
        self.data = {"block": head, "neurons": [], "commitments": {}, "owner_uid": None, "weights": {},
                     "weights_block": None, "netuid": NETUID, "owner_coldkey": OWNER,
                     "remarks": [self.event(notice_block)]}
        self.save()

    def event(self, block, extrinsic=2, event=0, **change):
        return {"block": block, "extrinsic": extrinsic, "event": event, "netuid": NETUID, "owner": OWNER,
                "remark": self.remark, **change}

    def publish(self, kind, week, data: bytes):
        (self.pool / "published" / pf.FILE_NAMES[kind].format(week=week)).write_bytes(data)

    def add_set(self, label, panel=True) -> dict:
        folder = write_set(self.tmp / "made" / label)
        if panel:
            rewrite_manifest(folder, [{**line, "panel_sha256": "e" * 64} for line in read_lines(folder)])
            (folder / "score" / "panel").mkdir()
        shutil.move(folder, self.pool / "sets" / label)
        manifest = (self.pool / "sets" / label / "score" / "manifest.jsonl").read_bytes()
        return {"label": label, "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "count": 3}

    def exam(self, **change):
        record = {"format": pf.EXAM_FORMAT, "week": W, "list_sha256": "b" * 64, "sets": self.sets, **change}
        data = pf.exam_bytes(record) if not change else json.dumps(record, sort_keys=True,
                                                                     separators=(",", ":")).encode() + b"\n"
        self.publish("exam", W, data)
        return data

    def save(self, second=None):
        for name, data in (("a.json", self.data), ("b.json", second or self.data)):
            (self.tmp / name).write_text(json.dumps(data), encoding="utf-8")
        self.nodes = (FakeChain(self.tmp / "a.json"), FakeChain(self.tmp / "b.json"))

    def open(self, week=W, contract=None):
        return open_week(contract or self.contract, week, pool=self.pool, nodes=self.nodes, subnet_tree=TREE,
                         network=NETWORK, netuid=NETUID)


@pytest.fixture
def wk(tmp_path):
    return Week(tmp_path)


def levels(opening):
    return [level for level, _ in opening.alerts]


# --- the open file --------------------------------------------------------------------------------------------------

def test_a_week_opens_on_the_superseding_list_with_its_exam_sets(wk, tmp_path):
    opening = wk.open()
    exam = (wk.pool / "published" / "exam-30.json").read_bytes()
    assert opening.open == {"format": wf.OPEN_FORMAT, "week": W, "contract_version": "contract-v2.0",
                            "subnet_tree": TREE, "network": NETWORK, "netuid": NETUID, "list_sha256": "b" * 64,
                            "exam_sha256": hashlib.sha256(exam).hexdigest(), "exam": None, "sets": wk.sets}
    assert opening.alerts == ()
    sha = wf.write_file(tmp_path, "open", opening.open)
    data = (tmp_path / "open-30.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    assert wf.read_open(data, week=W, subnet_tree=TREE, network=NETWORK, netuid=NETUID) == opening.open


def test_the_open_names_its_subnet_and_looks_for_the_notice_on_that_netuid(wk):
    """The open runs for contract.subnet()'s network and netuid: the file names them, and an owner's notice of the
    contract's netuid is not the notice on another subnet (a testnet run of the same contract)."""
    other = open_week(wk.contract, W, pool=wk.pool, nodes=wk.nodes, subnet_tree=TREE, network="test",
                      netuid=NETUID + 1)
    assert (other.open["network"], other.open["netuid"], other.open["list_sha256"]) == ("test", NETUID + 1, "a" * 64)
    assert "holds no such notice" in other.alerts[0][1]
    for network, netuid, why in (("Finney", NETUID, "network must be"), (NETWORK, 65536, "netuid must be"),
                                 (NETWORK, True, "netuid must be"), (None, NETUID, "network must be")):
        with pytest.raises(RecordError, match=why):                       # before any chain or pool read
            open_week(wk.contract, W, pool=None, nodes=None, subnet_tree=TREE, network=network, netuid=netuid)


def test_the_weeks_before_the_supersession_open_on_the_old_list(wk):
    wk.publish("exam", 29, pf.exam_bytes({"format": pf.EXAM_FORMAT, "week": 29, "list_sha256": "a" * 64,
                                          "sets": wk.sets}))
    opening = wk.open(29)
    assert (opening.open["list_sha256"], opening.open["exam"], opening.alerts) == ("a" * 64, None, ())


def test_a_week_before_its_start_on_both_finalized_heads_waits(wk):
    wk.data["block"] = week_block(W) + 2          # the head is past the start, the finalized head is not
    wk.save()
    with pytest.raises(NotOpen) as e:
        wk.open()
    assert (e.value.code, e.value.level) == ("not-started", None)
    second = {**wk.data, "block": week_block(W) + 300}
    wk.data["block"] = week_block(W) + 300
    wk.save({**second, "block": week_block(W) + 1})   # one node behind: the lower finalized head decides
    with pytest.raises(NotOpen, match="has not started"):
        wk.open()


def test_a_week_no_honoured_list_holds_cannot_open(wk):
    for week in (5, 9):
        with pytest.raises(NotOpen, match=f"week {week}: no honoured pool list holds it") as e:
            wk.open(week)
        assert (e.value.code, e.value.level) == ("no-list", "critical")
    assert "no-list" in wf.FAIL_CAUSES and set(OPEN_FAULTS) == {"not-started", "nodes", "no-list"}


def test_a_first_week_no_list_holds_loads_but_cannot_open(tmp_path):
    wk = Week(tmp_path, pool_lists=[{"from_week": 31, "to_week": 82, "list_sha256": "b" * 64, "supersedes": None}])
    assert wk.contract.first_week == 10
    with pytest.raises(NotOpen, match="week 30: no honoured pool list holds it") as e:
        wk.open()
    assert (e.value.code, e.value.level) == ("no-list", "critical")


# --- the notice of a supersession ---------------------------------------------------------------------------------

def test_supersede_without_notice_on_both_archive_nodes_is_refused(wk):
    wk.data["remarks"] = []
    wk.save()
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64                      # the old list holds
    assert opening.open["exam"] == "exam-refused"                       # the exam built under b names b
    assert levels(opening) == ["critical", "critical"]
    assert "the pool list from week 30 is void: block" in opening.alerts[0][1]
    # on one node only: the nodes disagree, so the open waits; it never refuses on that
    wk.save({**wk.data, "remarks": [wk.event(ON_TIME)]})
    with pytest.raises(NotOpen, match="disagree about the owner remarks") as e:
        wk.open()
    assert (e.value.code, e.value.level) == ("nodes", "warning")


def test_a_node_that_cannot_read_the_notice_makes_the_open_wait(wk):
    wk.save({**wk.data, "keeps_from": ON_TIME + 1})                     # the second node is pruned
    with pytest.raises(NotOpen, match="a node cannot be read .*State already discarded") as e:
        wk.open()
    assert e.value.code == "nodes"


def test_two_remarks_earliest_finalized_counts(tmp_path):
    wk = Week(tmp_path, notice_block=LATE)                              # the pointer names the late one
    wk.data["remarks"] = [wk.event(ON_TIME, extrinsic=4, event=1), wk.event(ON_TIME + 500), wk.event(LATE)]
    wk.save()
    opening = wk.open()
    assert opening.open["list_sha256"] == "b" * 64 and opening.open["exam"] is None
    assert levels(opening) == ["warning"]
    assert f"the earliest notice, at block {ON_TIME}, counts" in opening.alerts[0][1]
    # the same with the pointer on the earliest: honoured, the later one changes nothing
    wk2 = Week(tmp_path / "2")
    wk2.data["remarks"] = [wk2.event(ON_TIME), wk2.event(LATE, extrinsic=3)]
    wk2.save()
    assert wk2.open().alerts == () and wk2.open().open["list_sha256"] == "b" * 64


def test_a_late_pointer_whose_only_on_time_remark_is_before_its_window_is_void(tmp_path):
    early = week_block(W - 2) - 50                                       # on time, but before week_start(W' - 2)
    wk = Week(tmp_path, notice_block=LATE)
    wk.data["remarks"] = [wk.event(early), wk.event(LATE)]
    wk.save()
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64
    assert "landed after week_start(29)" in opening.alerts[0][1]


def test_remark_after_week_start_w_minus_1_voids_supersession_for_w(tmp_path):
    wk = Week(tmp_path, notice_block=week_block(W - 1) + 1)             # the first block after the deadline
    wk.data["remarks"] = [wk.event(week_block(W - 1) + 1)]
    wk.save()
    assert wk.open().open["list_sha256"] == "a" * 64
    wk.publish("exam", 31, pf.exam_bytes({"format": pf.EXAM_FORMAT, "week": 31, "list_sha256": "a" * 64,
                                          "sets": wk.sets}))
    wk.data["block"] = week_block(31) + 300
    wk.save()
    later = wk.open(31)                                                  # void for every one of its weeks
    assert (later.open["list_sha256"], later.open["exam"]) == ("a" * 64, None)
    wk.data["block"] = week_block(62) + 300
    wk.save()
    with pytest.raises(NotOpen, match="no honoured pool list") as e:     # a's weeks end at 61, b is void
        wk.open(62)
    assert e.value.code == "no-list"
    # the last block at or before the deadline is on time
    wk2 = Week(tmp_path / "2", notice_block=week_block(W - 1))
    assert (wk2.open().open["list_sha256"], wk2.open().alerts) == ("b" * 64, ())   # on time: no late-pointer scan


@pytest.mark.parametrize("change, why", [
    ({"netuid": 8}, "holds no such notice"),
    ({"owner": ""}, "holds no such notice"),
    ({"remark": pf.REMARK_PREFIX + "0" * 64}, "holds no such notice"),
    ({"event": 1}, "holds no such notice"),
    ({"extrinsic": 3}, "holds no such notice"),
    ({"pallet": "System"}, "holds no such notice"),
    ({"name": "Remarked"}, "holds no such notice"),
])
def test_the_event_at_the_pointer_must_be_exact(wk, change, why):
    wk.data["remarks"] = [wk.event(ON_TIME, **change)]
    wk.save()
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64 and why in opening.alerts[0][1]


@pytest.mark.parametrize("pointer", [week_block(W) + 299, 10 ** 9])
def test_a_late_pointer_past_the_finalized_head_is_void_at_once(tmp_path, pointer):
    """It names no event that can be read, so no owner to look for: void without the scan, even with an on-time remark
    on chain, and never a wait that may last for ever."""
    wk = Week(tmp_path, notice_block=pointer)
    wk.data["remarks"] = [wk.event(ON_TIME)]
    wk.save()
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64 and levels(opening)[0] == "critical"
    assert f"names block {pointer}, after week_start(29) and past the finalized head" in opening.alerts[0][1]


def test_only_an_on_time_pointer_not_final_yet_waits(wk):
    entry = wk.contract.pool_lists[1]
    high = DEADLINE // BLOCK_SECONDS                                   # block_at(deadline): the last on-time block
    for pointer, final in ((high, high - 1), (high + 1, high)):        # each just past the finalized head
        wk.publish("notice", W, pf.notice_bytes({"format": pf.NOTICE_FORMAT, "block": pointer, "extrinsic_index": 2,
                                                  "event_index": 0, "remark": wk.remark}))
        if pointer == high:                                            # on time: it waits
            with pytest.raises(NotOpen, match=f"block {high} is not final on both nodes yet"):
                honoured(wk.contract, entry, pool=wk.pool, nodes=wk.nodes, final=final, netuid=NETUID)
        else:                                                          # the first late block: decided at once
            ok, why = honoured(wk.contract, entry, pool=wk.pool, nodes=wk.nodes, final=final, netuid=NETUID)
            assert not ok and f"names block {high + 1}, after week_start(29) and past the finalized head" in why
    wk.publish("notice", W, pf.notice_bytes({"format": pf.NOTICE_FORMAT, "block": ON_TIME, "extrinsic_index": 2,
                                              "event_index": 0, "remark": wk.remark}))
    with pytest.raises(NotOpen, match=f"block {ON_TIME} is not final on both nodes yet") as e:
        honoured(wk.contract, entry, pool=wk.pool, nodes=wk.nodes, final=ON_TIME - 1, netuid=NETUID)
    assert e.value.code == "nodes"
    assert honoured(wk.contract, entry, pool=wk.pool, nodes=wk.nodes, final=ON_TIME, netuid=NETUID) == (True, "")


class Unbounded(FakeChain):
    """A node that answers owner_remarks with every subnet's remarks of every block, whatever range it is asked."""

    def owner_remarks(self, start, end):
        return super().owner_remarks(0, self.block())


@pytest.mark.parametrize("block, change", [(ON_TIME, {"owner": "5Stranger"}), (ON_TIME, {"netuid": NETUID + 1}),
                                           (week_block(W - 2) - 50, {}), (ON_TIME, {"pallet": "System"}),
                                           (ON_TIME, {"remark": pf.REMARK_PREFIX + "0" * 64})])
def test_the_late_scan_takes_only_the_pointed_owners_remark_of_this_subnet_in_its_window(tmp_path, block, change):
    """The remark's bytes are public: another subnet's owner, or anyone, may post them. The scan takes only a remark
    that _matches, by the pointed event's owner, inside block_at(week_start(W' - 2))..block_at(week_start(W' - 1))."""
    wk = Week(tmp_path, notice_block=LATE)
    wk.data["remarks"] = [wk.event(block, **change), wk.event(LATE)]
    wk.save()
    wk.nodes = (Unbounded(tmp_path / "a.json"), Unbounded(tmp_path / "b.json"))
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64
    assert levels(opening)[0] == "critical" and "landed after week_start(29)" in opening.alerts[0][1]
    wk.data["remarks"] = [wk.event(ON_TIME), wk.event(LATE)]           # the same remark by the owner: honoured
    wk.save()
    wk.nodes = (Unbounded(tmp_path / "a.json"), Unbounded(tmp_path / "b.json"))
    assert wk.open().open["list_sha256"] == "b" * 64


def test_nodes_that_disagree_about_the_event_or_a_time_make_the_open_wait(wk):
    wk.save({**wk.data, "remarks": [wk.event(ON_TIME, owner="5Other")]})
    with pytest.raises(NotOpen, match="disagree about the owner remarks of block"):
        wk.open()
    wk.save({**wk.data, "genesis": 1})
    with pytest.raises(NotOpen, match="disagree about the time of block"):
        wk.open()
    with pytest.raises(NotOpen, match="two nodes run by different operators"):
        open_week(wk.contract, W, pool=wk.pool, nodes=(wk.nodes[0], wk.nodes[0]), subnet_tree=TREE, network=NETWORK,
                  netuid=NETUID)
    one, two = wk.nodes                     # a checked pair answers owner_remarks from its primary: still one node
    for pair in ((CheckedChain(one, two), one), (two, CheckedChain(two, one)),
                 (CheckedChain(one, two), CheckedChain(one, two))):
        with pytest.raises(NotOpen, match="two nodes run by different operators"):
            open_week(wk.contract, W, pool=wk.pool, nodes=pair, subnet_tree=TREE, network=NETWORK, netuid=NETUID)


def test_the_owner_at_the_notices_block_counts_not_todays(wk):
    """The runtime makes the event only from the subnet's owner at that block: an owner changed since (a new owner
    coldkey, or none) does not void a supersession whose weeks may already have run."""
    for today in ("5New-owner", None):
        wk.data["owner_coldkey"] = today
        wk.save()
        opening = wk.open()
        assert (opening.open["list_sha256"], opening.alerts) == ("b" * 64, ())


@pytest.mark.parametrize("damage, why", [
    ("no-record", "supersede-30.json is not published"),
    ("no-notice", "supersede-notice-30.json is not published"),
    ("other-record", "is not the record the contract names"),
    ("bad-notice", "supersede-notice-30.json cannot be read"),
    ("other-remark", "is not the one for the contract's lists up to week 30"),
])
def test_the_supersession_record_and_the_notice_file_must_be_the_contracts(wk, damage, why):
    published = wk.pool / "published"
    if damage == "no-record":
        os.remove(published / "supersede-30.json")
    elif damage == "no-notice":
        os.remove(published / "supersede-notice-30.json")
    elif damage == "other-record":
        wk.publish("supersede", W, pf.supersede_bytes({**RECORD, "reason": "defect"}))
    elif damage == "bad-notice":
        wk.publish("notice", W, b"{}\n")
    else:
        notice = json.loads((published / "supersede-notice-30.json").read_bytes())
        wk.publish("notice", W, pf.notice_bytes({**notice, "remark": pf.REMARK_PREFIX + "0" * 64}))
    opening = wk.open()
    assert opening.open["list_sha256"] == "a" * 64 and why in opening.alerts[0][1]


def test_a_record_that_replaces_other_lists_voids_the_entry(tmp_path):
    other = {**RECORD, "old_list_sha256": "c" * 64}
    wk = Week(tmp_path, pool_lists=lists(record=other))
    wk.publish("supersede", W, pf.supersede_bytes(other))
    assert "replaces other lists than the contract's entry" in wk.open().alerts[0][1]
    wk.publish("supersede", W, pf.supersede_bytes({**RECORD, "from_week": W + 1}))
    assert "is not the record the contract names" in wk.open().alerts[0][1]


def test_the_notice_survives_a_later_entry_and_dies_with_a_changed_earlier_one(wk, tmp_path):
    later = world(tmp_path, name="later.json", **{**OPEN, "netuid": NETUID, "pool_lists": lists(extra=[
        {"from_week": 82, "to_week": 133, "list_sha256": "c" * 64, "supersedes": None}])})
    assert wk.open(contract=later).open["list_sha256"] == "b" * 64
    changed = lists()
    changed[0]["list_sha256"] = changed[1]["supersedes"]["list_sha256"] = "d" * 64
    other_record = {**RECORD, "old_list_sha256": "d" * 64}
    changed[1]["supersedes"]["record_sha256"] = hashlib.sha256(pf.supersede_bytes(other_record)).hexdigest()
    wk.publish("supersede", W, pf.supersede_bytes(other_record))
    moved = world(tmp_path, name="moved.json", **{**OPEN, "netuid": NETUID, "pool_lists": changed})
    opening = wk.open(contract=moved)
    assert opening.open["list_sha256"] == "d" * 64 and "is not the one for the contract's lists" in opening.alerts[0][1]


def test_honoured_reads_nothing_for_the_nodes_once_a_file_voids_it(wk):
    class Silent:
        def __getattr__(self, name):
            raise AssertionError(f"read {name}")
    os.remove(wk.pool / "published" / "supersede-30.json")
    ok, why = honoured(wk.contract, wk.contract.pool_lists[1], pool=wk.pool, nodes=(Silent(), Silent()), final=10 ** 7,
                       netuid=NETUID)
    assert (ok, why) == (False, "supersede-30.json is not published")


# --- the exam ---------------------------------------------------------------------------------------------------------

def test_a_week_without_an_exam_record_has_no_exam(wk):
    os.remove(wk.pool / "published" / "exam-30.json")
    opening = wk.open()
    assert (opening.open["exam"], opening.open["exam_sha256"], opening.open["sets"]) == ("no-exam", None, [])
    assert levels(opening) == ["critical"]


@pytest.mark.parametrize("change, why", [
    ({"week": 31}, "cannot be read: the exam record is for week 31, not 30"),
    ({"list_sha256": "a" * 64}, "names another pool list than the one in force"),
    ({"format": "invoera-pool-exam/2"}, "cannot be read"),
])
def test_an_exam_record_that_is_not_this_weeks_is_refused(wk, change, why):
    data = wk.exam(**change)
    opening = wk.open()
    assert opening.open["exam"] == "exam-refused" and opening.open["sets"] == []
    assert opening.open["exam_sha256"] == hashlib.sha256(data).hexdigest()
    assert levels(opening) == ["critical"] and why in opening.alerts[0][1]


def test_an_exam_set_that_cannot_be_opened_or_counted_refuses_the_exam(wk):
    wk.exam(sets=[{**wk.sets[0], "manifest_sha256": "0" * 64}, wk.sets[1]])
    assert "exam set w30-exam-a is refused" in wk.open().alerts[0][1]
    wk.exam(sets=[wk.sets[0], {**wk.sets[1], "count": 4}])
    assert "exam set w30-exam-b holds 3 cases, not 4" in wk.open().alerts[0][1]
    wk.exam(sets=[*wk.sets, {**wk.sets[0], "label": "w30-exam-c"}])
    assert "exam set w30-exam-c is refused" in wk.open().alerts[0][1]


def test_an_exam_set_without_its_panel_is_exam_panel(wk):
    wk.sets.append(wk.add_set("w30-exam-c", panel=False))
    data = wk.exam()
    opening = wk.open()
    assert (opening.open["exam"], opening.open["sets"]) == ("exam-panel", [])
    assert opening.open["exam_sha256"] == hashlib.sha256(data).hexdigest()
    assert opening.alerts == (("critical", "open week 30: exam-panel: exam set w30-exam-c has no panel"),)
    wk.exam(sets=[wk.sets[2], {**wk.sets[0], "manifest_sha256": "0" * 64}])   # a refused set comes first
    assert wk.open().open["exam"] == "exam-refused"


def test_an_exam_file_that_is_too_big_or_not_a_plain_file_is_refused(wk, tmp_path):
    big = b" " * (pf.CAPS["exam"] + 10)
    wk.publish("exam", W, big)
    opening = wk.open()
    assert (opening.open["exam"], opening.open["exam_sha256"]) == ("exam-refused", hashlib.sha256(big).hexdigest())
    target = tmp_path / "elsewhere.json"
    target.write_bytes(wk.exam())
    os.remove(wk.pool / "published" / "exam-30.json")
    os.symlink(target, wk.pool / "published" / "exam-30.json")
    opening = wk.open()
    assert (opening.open["exam"], opening.open["exam_sha256"]) == ("exam-refused", hashlib.sha256(b"").hexdigest())


# --- the fake chain's owner remarks -------------------------------------------------------------------------------

def test_the_fake_chain_gives_every_subnets_owner_remarks_in_chain_order(tmp_path):
    chain = FakeChain(tmp_path / "c.json")
    chain.data.update({"block": 100, "netuid": NETUID, "owner_coldkey": OWNER})
    chain.owner_remark(b"x")
    chain.owner_remark("y", netuid=9, owner="5Nine", extrinsic=3)
    chain.data["block"] = 101
    chain.owner_remark("z")
    again = FakeChain(tmp_path / "c.json")
    assert again.owner_remarks(100, 101) == [OwnerRemark(100, 1, 0, NETUID, OWNER, b"x"),
                                              OwnerRemark(100, 3, 1, 9, "5Nine", b"y"),
                                              OwnerRemark(101, 1, 0, NETUID, OWNER, b"z")]
    assert again.owner_remarks(101, 101) == [OwnerRemark(101, 1, 0, NETUID, OWNER, b"z")]
    with pytest.raises(RuntimeError, match="no block 102 yet"):
        again.owner_remarks(100, 102)
    again.data["keeps_from"] = 101
    with pytest.raises(RuntimeError, match="State already discarded for block 100"):
        again.owner_remarks(100, 101)
