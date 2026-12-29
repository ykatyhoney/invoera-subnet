"""contract-v2.0's receipts (invoera.weekreceipts): the event read block by block, the cursor, the gap rule, one
receipt per (hotkey, block), and a restart mid-scan, on the fake chain."""
from __future__ import annotations

import json

import pytest

from invoera.chain import ChainMismatch, CheckedChain, FakeChain, Life, Standing
from invoera.commitment import PackCommitment
from invoera import weekly, weekreceipts
from invoera.weekreceipts import REFUSALS, Receipts, one_per_hotkey, used_today
from tests.test_pay import KEYS, OPEN, world

SERVICE, FEE = KEYS[-1], 25_000_000_000
MINERS = KEYS[:3]
SWAPPED, STRANGER = KEYS[3], KEYS[4]  # a hotkey a miner swaps to, and an unrelated one
START = 540_000                       # week 10's first block (12 s blocks from 0): the competition's first
NEXT_DAY = START + 7200               # START is a UTC day's first block: the next day's first


def commitment(hotkey: str, n: int = 0) -> str:
    return PackCommitment.of("miner/pack", f"{n:040x}", f"{n:064x}", hotkey).encode()


class Node(FakeChain):
    """A fake node that can also fail on chosen blocks (down, or events that do not decode), or answer with
    receipts of another block than the one asked."""

    def __init__(self, path, broken=(), shape=False, shift=0, unregistered=(), late=False):
        super().__init__(path)
        self.broken, self.shape, self.shift, self.reads = set(broken), shape, shift, []
        self.unregistered, self.late, self.standings = set(unregistered), late, []

    def standing(self, hotkey, block):
        self.standings.append((hotkey, block))
        if block in self.unregistered:
            raise ConnectionError(f"block {block}: the state cannot be read")
        found = super().standing(hotkey, block)
        return Standing(found.uid, block + 1) if self.late and found.uid is not None else found

    def paid_commitments(self, start, end):
        self.reads.append((start, end))
        if start in self.broken:
            raise ConnectionError(f"block {start}: the node is down")
        found = super().paid_commitments(start - self.shift, end - self.shift)
        return [("not", "a receipt")] if self.shape and found else found


class Echo:
    """The second node of a test pair: the same fake node's answers, each read logged once (on the node itself)."""

    def __init__(self, node):
        self.node, self.hotkey = node, node.hotkey

    def __getattr__(self, name):   # block, finalized, timestamp, lives, ...: the node's own
        return getattr(self.node, name)

    def _quiet(self, log, read):
        before = len(log)
        try:
            return read()
        finally:
            del log[before:]

    def paid_commitments(self, start, end):
        return self._quiet(self.node.reads, lambda: self.node.paid_commitments(start, end))

    def standing(self, hotkey, block):
        return self._quiet(self.node.standings, lambda: self.node.standing(hotkey, block))


def pair(node) -> CheckedChain:
    """A plain fake node made a checked pair with its own Echo: the faults a test sets on the node are then the
    pair's (it fails first, before the echo is asked). A CheckedChain is returned as it is."""
    return node if isinstance(node, CheckedChain) else CheckedChain(node, Echo(node))


def scan(receipts, contract, node, **kw):
    return weekreceipts.scan(receipts, contract, pair(node), **kw)


def start_cursor(contract, node):
    return weekreceipts.start_cursor(contract, pair(node))


class Uids:
    """A node that only lists the uids (chain.Life) at a block: the close's read, for void_lapsed."""

    def __init__(self, lives, asked=None):
        self.hotkey, self.answer, self.asked = "validator", lives, asked if asked is not None else []

    def block(self):
        return START + 100

    def lives(self, block):
        self.asked.append(block)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def contract(tmp_path):
    return world(tmp_path, **{**OPEN, "submission_service": SERVICE})


def chain(tmp_path, name="node.json", holds=None, **kw) -> Node:
    """A node at START whose miner i holds uid i, registered at block 0 (or as `holds` says: [[uid, hotkey,
    registered, from, last or None], ...])."""
    node = Node(tmp_path / name, **kw)
    node.data["block"] = START
    node.data["holds"] = holds or [[i, m, 0, 0, None] for i, m in enumerate(MINERS)]
    node.save()
    return node


def swapped(at: int) -> dict:
    """MINERS[0] (uid 0, registered at 0) swapped to SWAPPED at block `at`: the uid and its block move."""
    return {"holds": [[0, MINERS[0], 0, 0, at - 1], [0, SWAPPED, 0, at, None], [1, MINERS[1], 0, 0, None]]}


def submit(node, block, hotkey, text=None, gamma=FEE, service=SERVICE):
    node.data["block"] = block
    node.commit_gamma(commitment(hotkey, block) if text is None else text, service, gamma, hotkey=hotkey)


def twin(tmp_path, node, name, **kw) -> Node:
    """Another node holding `node`'s chain (a copy, without its pruning)."""
    other = Node(tmp_path / name, **kw)
    other.data.update({k: v for k, v in json.loads(json.dumps(node.data)).items() if k != "keeps_from"})
    other.save()
    return other


def archives(tmp_path, node, first=None, second=None) -> CheckedChain:
    """The archive: two nodes holding `node`'s chain that must agree (each built with the faults given)."""
    return CheckedChain(twin(tmp_path, node, "archive.json", **(first or {})),
                        twin(tmp_path, node, "archive2.json", **(second or {})))


def ahead(node, block):
    node.data["block"] = block
    node.save()


def keys(receipts):
    return list(receipts.queue)


# --- the read -------------------------------------------------------------------------------------------------------

def test_receipts_are_read_block_by_block_in_chain_order(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 2, MINERS[0])
    submit(node, START + 2, MINERS[1])
    submit(node, START + 5, MINERS[2])
    ahead(node, START + 13)                                         # finalized: START + 10
    receipts, saved = Receipts(START - 1), []
    result = scan(receipts, contract, node, save=lambda r: saved.append(r.cursor))
    assert result.cursor == receipts.cursor == START + 10 and result.gap is None
    assert keys(receipts) == [f"{START + 2}-0", f"{START + 2}-1", f"{START + 5}-0"]
    assert [e["hotkey"] for e in result.added] == [MINERS[0], MINERS[1], MINERS[2]]
    assert all(e["status"] == "queued" and e["week"] == 10 for e in result.added)
    assert saved == list(range(START, START + 11))                 # saved after every block read whole
    assert node.reads == [(b, b) for b in range(START, START + 11)]  # one block per read
    again = scan(receipts, contract, node)                           # nothing new: a no-op
    assert (again.cursor, again.added) == (START + 10, ())


def test_a_block_is_read_only_once_final(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 5, MINERS[0])
    ahead(node, START + 7)                                          # finalized: START + 4
    receipts = Receipts(START - 1)
    assert scan(receipts, contract, node).added == () and receipts.cursor == START + 4
    ahead(node, START + 8)
    assert [e["block"] for e in scan(receipts, contract, node).added] == [START + 5]


def test_max_blocks_bounds_one_call(tmp_path, contract):
    node = chain(tmp_path)
    ahead(node, START + 103)
    receipts = Receipts(START - 1)
    assert scan(receipts, contract, node, max_blocks=40).cursor == START + 39
    assert scan(receipts, contract, node, max_blocks=40).cursor == START + 79
    assert scan(receipts, contract, node).cursor == START + 100


# --- the gap rule ---------------------------------------------------------------------------------------------------

def test_a_pruned_block_stops_the_cursor_unless_the_archive_node_reads_it(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0])
    submit(node, START + 6, MINERS[1])
    ahead(node, START + 13)
    node.data["keeps_from"] = START + 4                             # our node is pruned below START + 4
    node.save()
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node)
    assert (result.cursor, result.added, result.gap[0]) == (START - 1, (), START)
    assert "State already discarded" in result.gap[1] and result.alerts[-1][0] == "warning"
    assert node.reads == [(START, START)]                           # nothing after the gap is read
    archive = archives(tmp_path, node)
    result = scan(receipts, contract, node, archive=archive)
    assert result.gap is None and result.cursor == START + 10
    assert keys(receipts) == [f"{START + 1}-0", f"{START + 6}-0"]
    for one in (archive.primary, archive.second):                     # only the pruned blocks, on both
        assert one.reads == [(b, b) for b in range(START, START + 4)]


def test_a_block_neither_node_reads_holds_the_cursor_before_it(tmp_path, contract):
    node = chain(tmp_path, broken={START + 3})
    submit(node, START + 1, MINERS[0])
    submit(node, START + 5, MINERS[1])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node, archive=archives(tmp_path, node, {"broken": {START + 3}}))
    assert result.cursor == START + 2 and result.gap[0] == START + 3   # the receipt before the gap is kept
    assert keys(receipts) == [f"{START + 1}-0"]
    assert "the node is down; on the archive node: block" in result.gap[1]
    node.broken.clear()                                                # the node is back: the scan goes on
    result = scan(receipts, contract, node)
    assert result.gap is None and keys(receipts) == [f"{START + 1}-0", f"{START + 5}-0"]


@pytest.mark.parametrize("kind", [{"shape": True}, {"shift": 1}])
def test_events_of_a_shape_not_known_are_a_gap_not_a_skip(tmp_path, contract, kind):
    """Anything but a list of receipts of the block asked: another shape, or a receipt of another block."""
    node = chain(tmp_path, **kind)
    submit(node, START + 2, MINERS[0])
    ahead(node, START + 13)
    result = scan(Receipts(START - 1), contract, node)
    assert result.cursor == START + 1 + kind.get("shift", 0) and "shape this release does not know" in result.gap[1]


@pytest.mark.parametrize("lie", ["a receipt", "a standing"])
@pytest.mark.parametrize("archive", ["the honest node", "the lying node"])
def test_two_nodes_that_disagree_stop_the_scan_and_the_archive_is_not_asked(tmp_path, contract, lie, archive):
    """One of the two checked nodes lies about a block (a receipt it adds, or a standing it moves). The scan stops
    before that block, as a late settle, whichever node the archive is: one node's answer never settles what the
    two-node check refused."""
    honest = chain(tmp_path, "honest.json")
    submit(honest, START + 2, MINERS[0])
    submit(honest, START + 5, MINERS[1])
    ahead(honest, START + 13)
    liar = chain(tmp_path, "liar.json")
    liar.data.update(json.loads(json.dumps(honest.data)))
    if lie == "a receipt":
        submit(liar, START + 2, STRANGER)
    else:
        liar.data["holds"] = [[0, MINERS[0], START + 3, START + 3, None]] + liar.data["holds"][1:]
    ahead(liar, START + 13)
    receipts = Receipts(START - 1)
    store = archives(tmp_path, honest if archive == "the honest node" else liar)
    result = scan(receipts, contract, CheckedChain(honest, liar), archive=store)
    assert (result.cursor, receipts.cursor, receipts.queue) == (START + 1, START + 1, {})
    assert result.gap[0] == START + 2 and "disagree" in result.gap[1] and result.added == ()
    for node in (honest, liar):                                  # each read once, as one of the pair, never again
        assert node.reads.count((START + 2, START + 2)) == 1 and node.standings.count((MINERS[0], START + 2)) <= 1
    assert (START + 2, START + 2) not in store.primary.reads + store.second.reads


@pytest.mark.parametrize("ours", ["pruned", "the second node refuses"])
@pytest.mark.parametrize("refusing", ["the first archive node", "the second archive node"])
def test_a_block_only_one_node_answers_stops_the_scan(tmp_path, contract, ours, refusing):
    """Our pair cannot read the block (our node pruned, or the second node refusing it) and one of the two archive
    nodes refuses it too: one node answers, so the scan stops before that block (a late settle), never takes it."""
    honest = chain(tmp_path, "honest.json")
    submit(honest, START + 2, MINERS[0])
    ahead(honest, START + 13)
    if ours == "pruned":
        honest.data["keeps_from"] = START + 3
        honest.save()
        node = CheckedChain(honest, twin(tmp_path, honest, "second.json"))
    else:
        node = CheckedChain(honest, twin(tmp_path, honest, "second.json", broken={START + 2}))
    down = {"broken": {START + 2}}
    store = archives(tmp_path, honest, *((down, None) if refusing == "the first archive node" else (None, down)))
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node, archive=store)
    assert (result.cursor, result.gap[0], result.added, receipts.queue) == (START + 1, START + 2, (), {})
    assert "on the archive node" in result.gap[1]
    store.primary.broken = store.second.broken = set()                  # both archive nodes answer: it is read
    assert scan(receipts, contract, node, archive=store).gap is None and len(receipts.queue) == 1


def test_a_node_that_is_one_node_is_refused(tmp_path, contract):
    """One node never decides a block alone, our own included: the scan's node must be two different nodes that must
    agree, refused before anything is read."""
    node = chain(tmp_path)
    submit(node, START + 2, MINERS[0])
    ahead(node, START + 13)
    for source in (node, CheckedChain(node, node), "a node"):
        receipts, saved = Receipts(START - 1), []
        with pytest.raises(ValueError, match="node must be two different nodes that must agree"):
            weekreceipts.scan(receipts, contract, source, save=saved.append)
        assert (receipts.cursor, receipts.queue, saved, node.reads, node.standings) == (START - 1, {}, [], [], [])
    pair = CheckedChain(node, twin(tmp_path, node, "second.json"))
    assert weekreceipts.scan(Receipts(START - 1), contract, pair).added[0]["block"] == START + 2


def test_an_archive_that_is_one_node_is_refused(tmp_path, contract):
    """One node never decides a block alone: an archive must be two different nodes that must agree."""
    node = chain(tmp_path)
    ahead(node, START + 13)
    one = twin(tmp_path, node, "archive.json")
    for archive in (one, CheckedChain(one, one), "a node"):
        receipts = Receipts(START - 1)
        with pytest.raises(ValueError, match="archive must be two different nodes that must agree"):
            scan(receipts, contract, node, archive=archive)
        assert receipts.cursor == START - 1 and node.reads == []
    pair = CheckedChain(one, twin(tmp_path, node, "b.json"))
    assert scan(Receipts(START - 1), contract, node, archive=pair).gap is None


def test_a_cursor_behind_the_state_window_without_an_archive_node_is_alerted(tmp_path, contract):
    node = chain(tmp_path)
    ahead(node, START + 300)
    result = scan(Receipts(START - 1), contract, node, max_blocks=1)
    assert any(level == "warning" and "(behind)" in line for level, line in result.alerts)
    assert not any("(behind)" in line for _, line in scan(Receipts(START - 1), contract, node, max_blocks=1,
                                                          archive=archives(tmp_path, node)).alerts)


# --- a restart --------------------------------------------------------------------------------------------------------

def test_a_restart_mid_scan_reads_each_receipt_once(tmp_path, contract):
    node = chain(tmp_path)
    for i, block in enumerate((START + 1, START + 3, START + 3, START + 7, START + 9)):
        submit(node, block, MINERS[i % 3])
    ahead(node, START + 13)
    whole = Receipts(START - 1)
    scan(whole, contract, node)
    state = tmp_path / "state.json"
    state.write_text(json.dumps(Receipts(START - 1).to_dict()))

    class Crash(Exception):
        pass

    def save_then_crash(r, after=[5]):
        state.write_text(json.dumps(r.to_dict()))
        after[0] -= 1
        if after[0] == 0:
            raise Crash                                              # the process dies after its 5th block
    with pytest.raises(Crash):
        scan(Receipts.from_dict(json.loads(state.read_text())), contract, node, save=save_then_crash)
    saved = Receipts.from_dict(json.loads(state.read_text()))
    assert saved.cursor == START + 4 and keys(saved) == [f"{START + 1}-0", f"{START + 3}-0", f"{START + 3}-1"]
    # a crash between a block's queue and its save: the block is read again, a no-op for what it holds
    saved.cursor = START + 2
    result = scan(saved, contract, node, save=lambda r: state.write_text(json.dumps(r.to_dict())))
    assert [e["block"] for e in result.added] == [START + 7, START + 9]
    assert Receipts.from_dict(json.loads(state.read_text())).to_dict() == whole.to_dict()


# --- one receipt per (hotkey, block) --------------------------------------------------------------------------------

def test_two_commits_by_one_hotkey_in_one_block_leave_one_receipt(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 2, MINERS[0], commitment(MINERS[0], 1))
    submit(node, START + 2, MINERS[1])
    submit(node, START + 2, MINERS[0], commitment(MINERS[0], 2))   # replaces the first in storage
    ahead(node, START + 13)
    assert [r["data"] is None for r in node.data["paid"]] == [True, False, False]
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node)
    assert keys(receipts) == [f"{START + 2}-1", f"{START + 2}-2"]
    last = receipts.queue[f"{START + 2}-2"]
    assert (last["hotkey"], last["commitment"], last["status"]) == (MINERS[0], commitment(MINERS[0], 2), "queued")
    assert receipts.used("0@0", last["day"]) == 1                    # the replaced one counts toward nothing
    assert any(level == "info" and "only its last is a receipt" in line for level, line in result.alerts)


def test_one_per_hotkey_keeps_each_hotkeys_last_in_chain_order(tmp_path):
    node = chain(tmp_path)
    for hotkey in (MINERS[0], MINERS[1], MINERS[0], MINERS[2], MINERS[1]):
        submit(node, START, hotkey)
    kept, dropped = one_per_hotkey(node.paid_commitments(START, START))
    assert ([(r.hotkey, r.event) for r in kept], dropped) == ([(MINERS[0], 2), (MINERS[2], 3), (MINERS[1], 4)], 2)


# --- what is a submission, and its refusals -------------------------------------------------------------------------

def test_the_daily_limit_refuses_later_receipts_of_a_utc_day(tmp_path, contract):
    node = chain(tmp_path)
    for i in range(4):
        submit(node, START + 1 + i, MINERS[0])
    next_day = (START * 12 // 86400 + 1) * 86400 // 12
    submit(node, next_day, MINERS[0])
    ahead(node, next_day + 3)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["status"], r["code"]) for r in receipts.queue.values()] == [("queued", None)] * 3 + [
        ("refused", "over-daily-limit"), ("queued", None)]


def test_a_text_that_names_no_pack_is_refused_and_still_counts(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0], "cwm-pack-v1:miner/pack@" + "0" * 40 + ":" + "A" * 32)
    submit(node, START + 2, MINERS[0])
    node.commit("a free commitment later in the block", hotkey=MINERS[0])   # replaces block START + 2's text
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["commitment"] is None, r["code"]) for r in receipts.queue.values()] == [(False, "no-pack"),
                                                                                        (True, "no-pack")]
    assert receipts.used("0@0", receipts.queue[f"{START + 1}-0"]["day"]) == 2 and REFUSALS == (
        "over-daily-limit", "no-pack", "before-registration")


def test_what_is_not_a_paid_submission_of_an_open_week_is_not_queued(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START - 5, MINERS[0])                               # week 9: before first_week
    submit(node, START + 1, MINERS[0], gamma=FEE - 1)                # under the fee
    submit(node, START + 2, MINERS[1], service=KEYS[5])              # at another service
    submit(node, START + 3, MINERS[2])
    ahead(node, START + 13)
    receipts = Receipts(START - 10)
    scan(receipts, contract, node)
    assert keys(receipts) == [f"{START + 3}-0"]
    closed = world(tmp_path, name="closed.json", submission_service=SERVICE)
    idle = Receipts(START - 10)
    assert scan(idle, closed, node).cursor == START - 10 and node.reads[-1] == (START + 10, START + 10)


def test_the_first_cursor_is_before_the_week_under_way(tmp_path, contract):
    node = chain(tmp_path)
    ahead(node, START + 50_400 + 7)                                  # in week 11
    assert start_cursor(contract, node) == START + 50_400 - 1
    ahead(node, START - 10)                                          # week 9: not open yet
    assert start_cursor(contract, node) is None
    assert start_cursor(world(tmp_path, name="closed.json"), node) is None


def test_the_first_cursor_is_set_only_on_two_nodes_and_at_the_finalized_head(tmp_path, contract):
    """A cursor set too late skips receipts: one node never sets it alone, and the week is the finalized head's."""
    node = chain(tmp_path)
    ahead(node, START + 50_400 + 2)                  # the latest block is in week 11; the finalized head in week 10
    assert start_cursor(contract, node) == START - 1
    for source in (node, CheckedChain(node, node), "a node"):
        with pytest.raises(ValueError, match="one node never sets the cursor alone"):
            weekreceipts.start_cursor(contract, source)
    closed = world(tmp_path, name="closed.json")
    with pytest.raises(ValueError, match="one node never sets the cursor alone"):
        weekreceipts.start_cursor(closed, node)


@pytest.mark.parametrize("change", [
    {"cursor": -1}, {"cursor": True}, {"cursor": True, "queue": {}}, {"cursor": START}, {"extra": 1},
    {"queue": {"1-0": {}}},
])
def test_the_saved_state_is_read_strictly(tmp_path, contract, change):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0])
    ahead(node, START + 13)
    good = Receipts(START - 1)
    scan(good, contract, node)
    assert Receipts.from_dict(json.loads(json.dumps(good.to_dict()))).to_dict() == good.to_dict()
    with pytest.raises(ValueError):
        Receipts.from_dict({**good.to_dict(), **change})


@pytest.mark.parametrize("field, value", [
    ("status", "scored"), ("code", "fee"), ("code", None), ("block", START + 99), ("event", 1), ("hotkey", None),
    ("gamma", -1), ("commitment", 7), ("extra", 1), ("registered", -1), ("registered", True), ("identity", None),
    ("identity", "0@1"), ("identity", "00@0"), ("identity", 7), ("uid", -1), ("uid", True), ("uid", "0"), ("uid", None),
])
def test_a_queue_entry_of_another_shape_is_refused(tmp_path, contract, field, value):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0], "not a pack")
    ahead(node, START + 13)
    good = Receipts(START - 1)
    scan(good, contract, node)
    data = good.to_dict()
    data["queue"][f"{START + 1}-0"][field] = value
    with pytest.raises(ValueError, match="has the wrong shape"):
        Receipts.from_dict(data)


def test_a_queue_out_of_chain_order_is_refused(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0])
    submit(node, START + 2, MINERS[1])
    ahead(node, START + 13)
    good = Receipts(START - 1)
    scan(good, contract, node)
    data = good.to_dict()
    data["queue"] = dict(reversed(list(data["queue"].items())))
    with pytest.raises(ValueError, match="not in chain order"):
        Receipts.from_dict(data)


def test_a_queued_entry_needs_a_registration_at_or_before_its_block(tmp_path, contract):
    node = chain(tmp_path)
    submit(node, START + 1, MINERS[0])
    ahead(node, START + 13)
    good = Receipts(START - 1)
    scan(good, contract, node)
    data = good.to_dict()
    assert data["queue"][f"{START + 1}-0"]["registered"] == 0
    for value in (None, START + 2):
        data["queue"][f"{START + 1}-0"]["registered"] = value
        with pytest.raises(ValueError, match="has the wrong shape"):
            Receipts.from_dict(data)


# --- identity, and a pack counts only while its registration lives ------------------------------------------------

def test_a_pack_counts_from_its_hotkeys_registration_block(tmp_path, contract):
    """One block before the hotkey registered: refused; at the registration block: queued."""
    node = chain(tmp_path, holds=[[0, MINERS[0], START + 5, START + 5, None]])
    submit(node, START + 4, MINERS[0])
    submit(node, START + 5, MINERS[0])
    submit(node, START + 6, MINERS[1])                                  # never registered, and nothing after it
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["block"], r["status"], r["code"], r["identity"], r["uid"], r["registered"])
            for r in receipts.queue.values()] == [
        (START + 4, "refused", "before-registration", None, None, None),
        (START + 5, "queued", None, f"0@{START + 5}", 0, START + 5),
        (START + 6, "refused", "before-registration", None, None, None)]
    assert receipts.used(f"0@{START + 5}", receipts.queue[f"{START + 4}-0"]["day"]) == 1    # no uid: no miner


def close(receipts, node, block):
    """The close's call: the uids as stored at the closing block."""
    return [(r["block"], r["hotkey"]) for r in receipts.void_lapsed(pair(node), block)]


def test_a_hotkey_swap_keeps_the_packs_of_before_and_one_identity(tmp_path, contract):
    node = chain(tmp_path, **swapped(START + 5))
    submit(node, START + 1, MINERS[0])
    submit(node, START + 6, SWAPPED)
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["hotkey"], r["identity"], r["uid"], r["registered"], r["status"]) for r in receipts.queue.values()] == [
        (MINERS[0], "0@0", 0, 0, "queued"), (SWAPPED, "0@0", 0, 0, "queued")]
    assert close(receipts, node, START + 10) == []
    assert [r["status"] for r in receipts.queue.values()] == ["queued", "queued"]


def test_the_daily_limit_is_the_identitys_across_a_swap(tmp_path, contract):
    node = chain(tmp_path, **swapped(START + 3))
    submit(node, START + 1, MINERS[0])
    submit(node, START + 2, MINERS[0])
    submit(node, START + 4, SWAPPED)
    submit(node, START + 5, SWAPPED)                                    # the identity's 4th of the day
    submit(node, START + 5, MINERS[1])                                  # another identity: its own 3
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["hotkey"], r["code"]) for r in receipts.queue.values()] == [
        (MINERS[0], None), (MINERS[0], None), (SWAPPED, None), (SWAPPED, "over-daily-limit"), (MINERS[1], None)]


def identities(tmp_path, contract, holds, sent):
    """The identity each receipt keeps, and its code, for receipts `sent` [(block, hotkey)] on a node holding
    `holds`, all in one UTC day."""
    node = chain(tmp_path, holds=holds)
    for block, hotkey in sent:
        submit(node, block, hotkey)
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    return [(r["hotkey"], r["identity"], r["code"]) for r in receipts.queue.values()]


def test_a_root_key_registered_again_and_swapped_on_is_a_new_miner(tmp_path, contract):
    """A swaps to B on uid 0; A registers again (uid 5) and swaps to D: B and D are two miners, each with its own
    daily limit (3 each here, 6 in all)."""
    A, B, D = MINERS[0], SWAPPED, MINERS[2]
    holds = [[0, A, 0, 0, START], [0, B, 0, START + 1, None], [5, A, START + 2, START + 2, START + 3],
             [5, D, START + 2, START + 4, None]]
    sent = [(START + 1, B), (START + 2, A), (START + 3, A), (START + 4, D), (START + 5, B), (START + 5, D),
            (START + 6, B), (START + 6, D)]
    assert identities(tmp_path, contract, holds, sent) == [
        (B, "0@0", None), (A, f"5@{START + 2}", None), (A, f"5@{START + 2}", None), (D, f"5@{START + 2}", None),
        (B, "0@0", None), (D, f"5@{START + 2}", "over-daily-limit"), (B, "0@0", None), (D, f"5@{START + 2}",
                                                                                         "over-daily-limit")]


def test_a_swap_destination_registered_again_is_a_new_miner(tmp_path, contract):
    """A swaps to B, B swaps to C (uid 0 throughout); B registers again on uid 6: B and C are two miners."""
    A, B, C = MINERS[0], SWAPPED, MINERS[2]
    holds = [[0, A, 0, 0, START], [0, B, 0, START + 1, START + 1], [0, C, 0, START + 2, None],
             [6, B, START + 3, START + 3, None]]
    sent = [(START + 1, B), (START + 2, C), (START + 4, B), (START + 4, C), (START + 5, C)]
    assert identities(tmp_path, contract, holds, sent) == [
        (B, "0@0", None), (C, "0@0", None), (B, f"6@{START + 3}", None), (C, "0@0", None),
        (C, "0@0", "over-daily-limit")]


def test_a_released_root_key_taken_by_another_coldkey_is_another_miner(tmp_path, contract):
    """A swaps to B; A is released and registered by a stranger's coldkey on uid 7: no shared identity and no shared
    daily limit, whoever owns the key."""
    A, B = MINERS[0], SWAPPED
    holds = [[0, A, 0, 0, START], [0, B, 0, START + 1, None], [7, A, START + 4, START + 4, None]]
    sent = [(START + 1, B), (START + 2, B), (START + 3, B), (START + 5, A), (START + 6, A)]
    assert identities(tmp_path, contract, holds, sent) == [
        (B, "0@0", None), (B, "0@0", None), (B, "0@0", None), (A, f"7@{START + 4}", None),
        (A, f"7@{START + 4}", None)]


def test_a_key_deregistered_and_registered_again_is_a_new_miner(tmp_path, contract):
    """MINERS[0] loses uid 0 and registers again on uid 0: the same key and uid, a new block, a new miner with a
    daily limit of its own."""
    holds = [[0, MINERS[0], 0, 0, START + 2], [0, MINERS[0], START + 3, START + 3, None]]
    sent = [(START + 1, MINERS[0]), (START + 2, MINERS[0]), (START + 2, MINERS[0]), (START + 4, MINERS[0])]
    assert identities(tmp_path, contract, holds, sent) == [
        (MINERS[0], "0@0", None), (MINERS[0], "0@0", None), (MINERS[0], f"0@{START + 3}", None)]


def test_a_new_registration_voids_the_packs_of_before_across_a_swap(tmp_path, contract):
    """MINERS[0] swaps to SWAPPED on uid 0; SWAPPED is deregistered (uid 0 goes to STRANGER) and registers again on
    uid 5: every pack of the earlier registration is void, of both hotkeys; the new one's count."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 4], [0, SWAPPED, 0, START + 5, START + 7],
                                  [0, STRANGER, START + 8, START + 8, None], [5, SWAPPED, START + 9, START + 9, None],
                                  [1, MINERS[1], 0, 0, None]])
    submit(node, START + 1, MINERS[0])
    submit(node, START + 2, MINERS[0], "not a pack")                     # refused already: keeps its own code
    submit(node, START + 2, MINERS[1])
    submit(node, START + 6, SWAPPED)
    submit(node, NEXT_DAY, SWAPPED)
    ahead(node, NEXT_DAY + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert receipts.queue[f"{NEXT_DAY}-0"]["identity"] == f"5@{START + 9}"
    assert close(receipts, node, NEXT_DAY + 10) == [(START + 1, MINERS[0]), (START + 6, SWAPPED)]
    assert [(r["hotkey"], r["status"], r["code"]) for r in receipts.queue.values()] == [
        (MINERS[0], "refused", "before-registration"), (MINERS[0], "refused", "no-pack"),
        (MINERS[1], "queued", None), (SWAPPED, "refused", "before-registration"), (SWAPPED, "queued", None)]
    assert close(receipts, node, NEXT_DAY + 10) == []
    assert Receipts.from_dict(json.loads(json.dumps(receipts.to_dict()))).to_dict() == receipts.to_dict()


def test_a_new_registration_on_the_same_uid_voids_the_packs_of_before(tmp_path, contract):
    """MINERS[0] is deregistered and registers again into its own pruned uid: the same uid, a new block."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 4], [0, MINERS[0], START + 6, START + 6, None]])
    submit(node, START + 1, MINERS[0])
    submit(node, START + 7, MINERS[0])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert close(receipts, node, START + 10) == [(START + 1, MINERS[0])]
    assert [r["status"] for r in receipts.queue.values()] == ["refused", "queued"]


def test_a_fresh_registration_of_a_swapped_away_hotkey_voids_none_of_its_successors(tmp_path, contract):
    """MINERS[0] swaps to SWAPPED, then registers again on its own on uid 5: two miners, neither voided."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 4], [0, SWAPPED, 0, START + 5, None],
                                  [5, MINERS[0], START + 8, START + 8, None]])
    submit(node, START + 1, MINERS[0])
    submit(node, START + 6, SWAPPED)
    submit(node, START + 9, MINERS[0])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert [(r["identity"], r["uid"], r["registered"]) for r in receipts.queue.values()] == [
        ("0@0", 0, 0), ("0@0", 0, 0), (f"5@{START + 8}", 5, START + 8)]
    assert close(receipts, node, START + 10) == []


def test_a_uid_taken_by_an_unrelated_hotkey_voids_the_old_packs(tmp_path, contract):
    """uid 0 goes to STRANGER (a new registration block); uid 1 holds no hotkey at the close: both void."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 4], [0, STRANGER, START + 5, START + 5, None],
                                  [1, MINERS[1], 0, 0, START + 6], [2, MINERS[2], 0, 0, None]])
    submit(node, START + 1, MINERS[0])
    submit(node, START + 1, MINERS[1])
    submit(node, START + 1, MINERS[2])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert close(receipts, node, START + 10) == [(START + 1, MINERS[0]), (START + 1, MINERS[1])]
    assert [r["status"] for r in receipts.queue.values()] == ["refused", "refused", "queued"]


def test_a_life_on_the_same_uid_with_another_block_voids_the_old_packs(tmp_path, contract):
    """Whoever holds the uid at the close, only its registration block decides: another block, the pack is void."""
    receipts, node = Receipts(START - 1), chain(tmp_path)
    submit(node, START + 1, MINERS[0])
    ahead(node, START + 13)
    scan(receipts, contract, node)
    kept = {0: Life(STRANGER, 0)}
    assert receipts.void_lapsed(CheckedChain(Uids(kept), Uids(kept)), START + 10) == []
    moved = {0: Life(MINERS[0], 1)}
    assert [r["block"] for r in receipts.void_lapsed(CheckedChain(Uids(moved), Uids(moved)), START + 10)] == [START + 1]


def test_void_lapsed_reads_the_uids_once_and_changes_nothing_on_a_bad_read(tmp_path, contract):
    node = chain(tmp_path)
    for i in range(3):
        submit(node, START + 1 + i, MINERS[0])
    submit(node, START + 2, MINERS[1])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    before = receipts.to_dict()
    asked, lives = [], node.lives(START + 10)
    assert receipts.void_lapsed(CheckedChain(Uids(lives, asked), Uids(lives, asked)), START + 10) == []
    assert asked == [START + 10, START + 10]                                # once on each node, at the block asked
    for bad in (Life(MINERS[0], -1), Life(MINERS[0], True), Life(MINERS[0], None), (0, MINERS[0]),
                {"registered": 0}):
        with pytest.raises(ValueError, match="has a shape"):
            receipts.void_lapsed(CheckedChain(Uids({0: bad, 1: bad}), Uids({0: bad, 1: bad})), START + 10)
        assert receipts.to_dict() == before
    for bad in ([(0, lives[0])], None):
        with pytest.raises(ValueError, match="the uids at block"):
            receipts.void_lapsed(CheckedChain(Uids(bad), Uids(bad)), START + 10)
        assert receipts.to_dict() == before
    down = ConnectionError("the node is down")
    with pytest.raises(ConnectionError):
        receipts.void_lapsed(CheckedChain(Uids(down), Uids(lives)), START + 10)
    assert receipts.to_dict() == before


def test_void_lapsed_refuses_a_plain_node_before_reading(tmp_path, contract):
    """One node never voids a receipt alone: the close's uids are read on two different nodes that must agree."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 5], [0, MINERS[2], START + 6, START + 6, None]])
    submit(node, START + 1, MINERS[0])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    before, asked = receipts.to_dict(), []
    for source in (Uids({}, asked), CheckedChain(*[Uids({}, asked)] * 2), node, "a node"):
        with pytest.raises(ValueError, match="one node never voids a receipt alone"):
            receipts.void_lapsed(source, START + 10)
        assert receipts.to_dict() == before and asked == []
    assert close(receipts, node, START + 10) == [(START + 1, MINERS[0])]   # a pair: the lapsed pack is voided


@pytest.mark.parametrize("kind", [{"unregistered": {START + 2}}, {"late": True}])
def test_a_standing_that_cannot_be_read_is_a_gap(tmp_path, contract, kind):
    """The standing is read like the events: our node, else the archive node, else the scan stops there."""
    node = chain(tmp_path, **kind)
    submit(node, START + 2, MINERS[0])
    ahead(node, START + 13)
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node)
    assert result.cursor == START + 1 and result.gap[0] == START + 2 and receipts.queue == {}
    assert scan(receipts, contract, node, archive=archives(tmp_path, node)).gap is None and len(receipts.queue) == 1


@pytest.mark.parametrize("bad", [Standing(0, None), Standing(None, 0), Standing(-1, 0), Standing(True, 0),
                                 Standing(0, -1), Standing(0, START + 3), Standing("0", 0), (0, 0)])
def test_a_standing_of_another_shape_is_a_gap(tmp_path, contract, bad):
    node = chain(tmp_path)
    node.standing = lambda hotkey, block: bad
    submit(node, START + 2, MINERS[0])
    ahead(node, START + 13)
    result = scan(Receipts(START - 1), contract, node)
    assert result.gap[0] == START + 2 and "standing" in result.gap[1]


def test_the_fake_chain_reads_standings_lives_and_uid_counts_as_stored_at_a_block(tmp_path):
    node = chain(tmp_path, holds=[[0, MINERS[0], 10, 10, 19], [0, SWAPPED, 10, 20, 29], [3, SWAPPED, 30, 30, None]])
    assert [node.standing(MINERS[0], b) for b in (9, 10, 19, 20)] == [Standing(), Standing(0, 10), Standing(0, 10),
                                                                     Standing()]
    assert [node.standing(SWAPPED, b) for b in (19, 20, 29, 30)] == [Standing(), Standing(0, 10), Standing(0, 10),
                                                                     Standing(3, 30)]
    assert node.lives(25) == {0: Life(SWAPPED, 10)} and node.lives(35) == {3: Life(SWAPPED, 30)}
    node.data["uid_counts"] = [[30, 4], [20, 6]]
    assert [node.uid_count(b) for b in (19, 20, 29, 30)] == [256, 6, 6, 4]
    node.data["keeps_from"] = 25
    for read in (lambda: node.standing(MINERS[0], 24), lambda: node.lives(24), lambda: node.uid_count(24)):
        with pytest.raises(RuntimeError, match="State already discarded"):
            read()
    del node.data["holds"]                                              # none: a listed neuron's registered_block
    node.data["neurons"] = [{"uid": 1, "hotkey": MINERS[2], "stake": 0.0, "validator_permit": False,
                             "registered_block": 40}]
    assert (node.standing(MINERS[2], 39), node.standing(MINERS[2], 40)) == (Standing(), Standing(1, 40))
    assert node.lives(40) == {1: Life(MINERS[2], 40)}


def test_an_identity_is_one_fixed_text_of_the_uid_and_its_registration_block():
    """"<uid>@<block>" in plain decimal: one text per registration, never an SS58 address (base58 has no "@"), and
    none for a hotkey that holds no uid."""
    from invoera.chain import identity, is_identity
    assert identity(Standing()) is None
    assert [identity(Standing(u, b)) for u, b in ((0, 0), (12, 345), (65535, 2 ** 64 - 1))] == [
        "0@0", "12@345", f"65535@{2 ** 64 - 1}"]
    assert identity(Standing(1, 23)) != identity(Standing(12, 3))
    assert all(is_identity(identity(Standing(u, b))) for u, b in ((0, 0), (12, 345), (65535, 2 ** 64 - 1)))
    for bad in ("", "0", "@0", "0@", "00@0", "0@00", "-1@0", "+1@0", " 0@0", "0@0 ", "0@0\n", "1@2@3", "65536@0",
                f"0@{2 ** 64}", "0@1e3", "٣@0", MINERS[0], None, 0, b"0@0", ("0", "0"),
                type("S", (str,), {})("0@0")):
        assert not is_identity(bad), bad
    assert all("@" not in key for key in MINERS + [SWAPPED, STRANGER])


def test_two_nodes_must_agree_about_standings_lives_and_uid_counts(tmp_path):
    one = chain(tmp_path, "one.json")
    two = chain(tmp_path, "two.json", holds=[[i, m, 5, 5, None] for i, m in enumerate(MINERS)])
    two.data["uid_counts"] = [[0, 9]]
    two.save()
    behind = CheckedChain(one, chain(tmp_path, "four.json"))
    reads = {"standing": lambda c, b: c.standing(MINERS[0], b), "uids": lambda c, b: c.lives(b),
             "uid count": lambda c, b: c.uid_count(b)}
    for what, read in reads.items():
        with pytest.raises(ChainMismatch, match=what):
            read(CheckedChain(one, two), START)
        with pytest.raises(ChainMismatch, match="has not reached"):
            read(behind, START + 1)
    three = CheckedChain(one, chain(tmp_path, "three.json"))
    assert three.standing(MINERS[0], START) == Standing(0, 0) and three.uid_count(START) == 256
    assert three.lives(START) == {i: Life(m, 0) for i, m in enumerate(MINERS)}


# --- the miner's count before it pays -------------------------------------------------------------------------------

def test_a_miner_counts_its_identitys_receipts_of_the_day_as_the_scan_does(tmp_path, contract):
    node = chain(tmp_path, **swapped(START + 3))
    submit(node, START - 5, MINERS[0])                                  # the day before
    submit(node, START + 1, MINERS[0])
    submit(node, START + 2, MINERS[1])                                  # another identity
    submit(node, START + 4, SWAPPED)
    submit(node, START + 5, SWAPPED)
    submit(node, START + 5, SWAPPED)                                    # one receipt per hotkey and block
    submit(node, START + 6, SWAPPED, gamma=FEE - 1)                     # not a paid submission
    ahead(node, START + 13)
    assert used_today(contract, node, SWAPPED) == 3
    assert used_today(contract, node, MINERS[1]) == 1 and used_today(contract, node, MINERS[2]) == 0
    assert used_today(contract, node, MINERS[0]) == 0                   # holds no uid now: no miner
    calls = []
    assert used_today(contract, node, SWAPPED, read_blocks=2, call=lambda read: calls.append(1) or read()) == 3
    assert len(calls) > 7                                               # every read goes through `call`
    receipts = Receipts(START - 1)
    scan(receipts, contract, node)
    assert receipts.used("0@0", receipts.queue[f"{START + 1}-0"]["day"]) == 3


def test_a_miners_count_starts_at_its_registration_and_leaves_out_its_old_one(tmp_path, contract):
    """MINERS[0] registers again on uid 0 in START + 3: its two receipts of the old registration are another
    miner's, and no receipt before the new registration block is looked up."""
    node = chain(tmp_path, holds=[[0, MINERS[0], 0, 0, START + 2], [0, MINERS[0], START + 3, START + 3, None],
                                  [1, MINERS[1], 0, 0, None]])
    submit(node, START + 1, MINERS[0])
    submit(node, START + 2, MINERS[0])
    submit(node, START + 2, MINERS[1])
    submit(node, START + 4, MINERS[0])
    submit(node, START + 4, MINERS[1])
    ahead(node, START + 13)
    node.standings.clear()
    assert used_today(contract, node, MINERS[0]) == 1
    assert sorted(node.standings) == sorted([(MINERS[0], START + 4), (MINERS[0], START + 13), (MINERS[1], START + 4)])


def test_a_miners_count_counts_a_commitment_the_chain_removed(contract):
    """A receipt whose commitment the chain removed in its own block (pruned and registered again there) is counted
    as the scan counts it, by the registration it holds at that block's end: a single node's CommitmentRemoved is
    its answer, never a failure."""
    from invoera.chain import CommitmentRemoved

    state = removed({("Uids", 7, MINERS[0], START + 9): 5, ("BlockAtRegistration", 7, 5, START + 9): B})

    def node():
        found = live(state)
        found.block_at = lambda timestamp: timestamp // 12              # 12 s blocks from 0, as live() keeps time
        return found
    with pytest.raises(CommitmentRemoved):
        node().paid_commitments(START, START + 9)                       # what one node alone answers
    assert used_today(contract, node(), MINERS[0]) == 1
    assert used_today(contract, CheckedChain(node(), node()), MINERS[0]) == 1
    receipts = Receipts(START)
    scan(receipts, contract, CheckedChain(live(state), live(state)))
    assert receipts.used(f"5@{B}", weekly.day_of(12 * B)) == 1


def test_a_miners_count_reads_the_whole_day_and_only_that_day(tmp_path, contract):
    """From the day's first block to the newest, whatever the chunk size; yesterday's receipts do not count."""
    node = chain(tmp_path)
    submit(node, START, MINERS[0])                                      # the day's first block
    submit(node, NEXT_DAY - 1, MINERS[0])                               # its last
    ahead(node, NEXT_DAY - 1)
    assert [used_today(contract, node, MINERS[0], read_blocks=n) for n in (1, 7, 600, 10 ** 6)] == [2] * 4
    submit(node, NEXT_DAY, MINERS[0])                                   # the next day's first block, also the newest
    assert [used_today(contract, node, MINERS[0], read_blocks=n) for n in (1, 7)] == [1, 1]



def test_a_miners_count_leaves_out_the_block_before_midnight_it_starts_from(tmp_path, contract):
    """No block falls on midnight: the day's reads start at the last block before it, whose receipts are of the
    day before."""
    node = chain(tmp_path)
    node.data["genesis"] = -6                                           # block START is 6 s before midnight
    submit(node, START, MINERS[0])
    submit(node, START + 1, MINERS[0])
    ahead(node, START + 5)
    assert node.block_at(NEXT_DAY * 12 - 7200 * 12) == START and used_today(contract, node, MINERS[0]) == 1


def test_a_block_whose_events_a_live_node_gives_as_empty_is_a_gap(contract):
    """The SDK reads a node's null for System.Events as []: the live read refuses it (chain.sealed), so the scan
    stops before that block instead of reading it as a block without receipts."""
    from types import SimpleNamespace

    from tests.test_weekly import bittensor_chain, event
    inherent = event("System", "ExtrinsicSuccess", {}, 0)

    async def query(item, params, block=None):
        if item == ("SubtensorModule", "SubnetworkN"):
            return 256
        assert item == ("System", "Events")
        return [] if block == START + 6 else [inherent]
    one, two = (bittensor_chain(SimpleNamespace(query=query)) for _ in range(2))   # two live nodes, both giving []
    for live in (one, two):
        live.finalized = live.block = lambda: START + 9
    receipts = Receipts(START + 4)
    result = scan(receipts, contract, CheckedChain(one, two))
    assert (result.cursor, result.gap[0]) == (START + 5, START + 6)
    assert "missing or hold no timestamp inherent" in result.gap[1]


# A commitment the chain itself removes in its own block (subtensor 601): read on two live nodes, which must agree.

B = START + 2   # the block of the receipt in question


def live(state, asked=None, down=()):
    """A live node (chain.BittensorChain on a stand-in SDK client, netuid 7) at the finalized head START + 9, answering
    from `state`: "events" {block: [event records]} after the timestamp inherent, and (storage name, *params, block):
    value; CommitmentOf and Uids default to none, NetworksAdded to true and SubnetworkN
    to 256. Each storage read is logged in
    `asked`; a block in `down` cannot be read."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from tests.test_weekly import bittensor_chain, event
    inherent = event("System", "ExtrinsicSuccess", {}, 0)

    async def query(item, params, block=None):
        if asked is not None:
            asked.append((item[1], block))
        if block in down:
            raise ConnectionError(f"block {block}: the node is down")
        if item == ("System", "Events"):
            return [inherent, *state.get("events", {}).get(block, [])]
        return state.get((item[1], *(params or ()), block),
                         {"NetworksAdded": True, "SubnetworkN": 256}.get(item[1]))

    async def timestamp(block=None):
        return datetime.fromtimestamp(12 * block, timezone.utc)

    node = bittensor_chain(SimpleNamespace(query=query, timestamp=timestamp))
    node.finalized = node.block = lambda: START + 9
    return node


def paid(hotkey, extrinsic=1):
    from tests.test_weekly import committed, spent
    return [spent(hotkey, extrinsic, amount=FEE, service=SERVICE), committed(hotkey, extrinsic)]


def stored(text, block):
    raw = text.encode()
    return {"deposit": 0, "block": block, "info": {"fields": [{f"Raw{len(raw)}": "0x" + raw.hex()}]}}


def removed(change=None):
    """MINERS[0] (uid 0, registered at 0) commits and pays in B; a registration later in B prunes it (its commitment
    purged) and its own coldkey registers it again in B, on uid 5. MINERS[1] submits in START + 4 as usual."""
    text = commitment(MINERS[1], 4)
    state = {"events": {B: paid(MINERS[0]), START + 4: paid(MINERS[1])},
             ("Uids", 7, MINERS[0], B): 5, ("BlockAtRegistration", 7, 5, B): B,
             ("Uids", 7, MINERS[1], START + 4): 1, ("BlockAtRegistration", 7, 1, START + 4): 0,
             ("CommitmentOf", 7, MINERS[1], START + 4): stored(text, START + 4)}
    state.update(change or {})
    return state


def test_a_commitment_both_nodes_say_the_chain_removed_is_a_receipt_without_a_pack_and_the_scan_goes_on(contract):
    """Both nodes answer the chain's state: the hotkey holds a uid at the end of B and no commitment of B is stored.
    That is the miner's doing: its receipt has no text and is refused "no-pack" (it paid, so it counts toward the day),
    an info alert names the block and the reason, and the scan reads on. Its standing is the registration it holds at
    the block's end: the new uid, registered in B."""
    for change, reason in (({}, "missing"), ({("CommitmentOf", 7, MINERS[0], B): stored("old", B - 1)}, f"block {B - 1}")):
        receipts = Receipts(START)
        result = scan(receipts, contract, CheckedChain(live(removed(change)), live(removed(change))))
        assert (result.cursor, result.gap) == (START + 9, None)
        entry = receipts.queue[f"{B}-2"]
        assert (entry["status"], entry["code"], entry["commitment"]) == ("refused", "no-pack", None)
        assert (entry["uid"], entry["registered"], entry["identity"]) == (5, B, f"5@{B}")
        assert receipts.queue[f"{START + 4}-2"]["status"] == "queued"
        assert [a for a in result.alerts if a[0] == "info"] == [
            ("info", f"receipts: block {B}: the chain holds no commitment of that block for {MINERS[0]}, which holds a "
                     f"uid there ({reason}): removed in its own block, a receipt without a pack")]
        assert receipts.used(f"5@{B}", weekly.day_of(12 * B)) == 1


@pytest.mark.parametrize("liar", ["primary", "second"])
def test_one_node_alone_never_turns_a_readable_commitment_into_none(contract, liar):
    """One node answers the commitment as removed, the other holds its text: a disagreement. The scan stops before
    the block (ours, a late settle), nothing is refused, and the archive is not asked, however it would answer."""
    honest = removed({("CommitmentOf", 7, MINERS[0], B): stored(commitment(MINERS[0], 2), B)})
    nodes = {"primary": live(removed()), "second": live(honest)}
    if liar == "second":
        nodes = {"primary": live(honest), "second": live(removed())}
    asked = []
    archive = CheckedChain(live(removed(), asked), live(removed(), asked))
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(nodes["primary"], nodes["second"]), archive=archive)
    assert (result.cursor, result.gap[0]) == (B - 1, B) and "disagree" in result.gap[1]
    assert receipts.queue == {} and asked == []


def test_two_nodes_that_give_different_reasons_disagree(contract):
    other = removed({("CommitmentOf", 7, MINERS[0], B): stored("old", B - 1)})
    result = scan(Receipts(START), contract, CheckedChain(live(removed()), live(other)))
    assert result.gap[0] == B and "disagree" in result.gap[1]


def test_a_removed_commitment_only_one_node_answers_is_ours(contract):
    """The primary answers the commitment as removed and the second cannot read the block: a block only one node
    answers. Without an archive the scan stops there; with one, the archive's two nodes decide it, as any gap."""
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(removed()), live(removed(), down={B})))
    assert (result.cursor, result.gap[0], receipts.queue) == (B - 1, B, {})
    assert "the node is down" in result.gap[1]
    honest = removed({("CommitmentOf", 7, MINERS[0], B): stored(commitment(MINERS[0], 2), B)})
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(removed()), live(removed(), down={B})),
                  archive=CheckedChain(live(honest), live(honest)))
    assert result.gap is None and receipts.queue[f"{B}-2"]["status"] == "queued"


def test_a_dissolved_subnet_stops_the_scan_as_ours(contract):
    """Both nodes say the subnet no longer exists at B (NetworksAdded false: its commitments purged while its uids
    linger): the scan stops before B with a critical alert (dissolved), nothing is refused, and the archive is not
    asked. Read on the archive, after the node failed, the same stop."""
    gone = removed({("NetworksAdded", 7, B): False})
    asked = []
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(gone), live(gone)),
                  archive=CheckedChain(live(gone, asked), live(gone, asked)))
    assert (result.cursor, result.gap[0], receipts.queue, asked) == (B - 1, B, {}, [])
    assert result.alerts == (("critical", f"receipts: block {B}: the subnet is dissolved there, the cursor stays at "
                                          f"{B - 1} (dissolved): block {B}: both chain nodes say the subnet no longer "
                                          "exists there"),)
    result = scan(Receipts(START), contract, CheckedChain(live(gone, down={B}), live(gone)),
                  archive=CheckedChain(live(gone), live(gone)))
    assert result.gap[0] == B and result.alerts[-1][0] == "critical" and "(dissolved)" in result.alerts[-1][1]
    assert "dissolved" in weekreceipts.GAP_CODES


@pytest.mark.parametrize("before", [True, False], ids=["swap before the commit", "swap after the commit"])
def test_a_hotkey_swap_in_the_block_of_a_commit(contract, before):
    """A swap moves the uid and leaves CommitmentOf on the old hotkey (subtensor 601). Swapped before it commits, the
    new hotkey's commitment is stored with B and its receipt is queued under the old hotkey's
    registration. Swapped after, the
    old hotkey's commitment is still stored with B, but it holds no uid at B: refused "before-registration". Neither
    is a removed commitment."""
    hotkey = SWAPPED if before else MINERS[0]
    text = commitment(hotkey, 2)
    state = {"events": {B: paid(hotkey)}, ("CommitmentOf", 7, hotkey, B): stored(text, B),
             ("Uids", 7, SWAPPED, B): 0,
             ("BlockAtRegistration", 7, 0, B): 0}
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(state), live(state)))
    entry = receipts.queue[f"{B}-2"]
    assert result.gap is None and entry["commitment"] == text and entry["identity"] == ("0@0" if before else None)
    assert (entry["status"], entry["code"]) == (("queued", None) if before else ("refused", "before-registration"))
    assert not [a for a in result.alerts if a[0] == "info"]


def test_a_timelock_only_commitment_and_two_commits_in_one_block_read_on_two_live_nodes(contract):
    """A timelock-only commitment is stored with its block (a later block's reveal removes it): "no-pack", no alert.
    Two paid commits by one hotkey in one block: the last is the receipt, the earlier one is dropped."""
    text = commitment(MINERS[1], 2)
    timelock = {"deposit": 0, "block": B, "info": {"fields": [{"TimelockEncrypted": {"reveal_round": 9}}]}}
    state = {"events": {B: [*paid(MINERS[0], 1), *paid(MINERS[1], 2), *paid(MINERS[1], 3)]},
             ("CommitmentOf", 7, MINERS[0], B): timelock, ("CommitmentOf", 7, MINERS[1], B): stored(text, B),
             ("Uids", 7, MINERS[0], B): 0, ("BlockAtRegistration", 7, 0, B): 0,
             ("Uids", 7, MINERS[1], B): 1, ("BlockAtRegistration", 7, 1, B): 0}
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(state), live(state)))
    assert result.gap is None and keys(receipts) == [f"{B}-2", f"{B}-6"]
    assert [(e["status"], e["code"], e["commitment"]) for e in receipts.queue.values()] == [
        ("refused", "no-pack", None), ("queued", None, text)]
    assert [a for a in result.alerts if a[0] == "info"] == [
        ("info", f"receipts: block {B}: 1 earlier commitment(s) of a hotkey replaced in the same block: only its last "
                 "is a receipt")]


class Answers:
    """A node whose paid_commitments answers `answer`: a list, or an exception it raises."""

    def __init__(self, answer, head=START + 9):
        self.answer, self.hotkey, self.head = answer, "validator", head

    def block(self):
        return self.head

    def paid_commitments(self, start, end):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_a_checked_pair_takes_a_removed_commitment_only_from_both_nodes():
    """A removed commitment is taken only when both nodes raise it with the same answer; one raising it while the
    other answers a list is a disagreement, even a list that would compare equal; two that agree on a dissolved
    subnet raise SubnetDissolved, naming its first block."""
    from invoera.chain import CommitmentRemoved, PaidCommitment, SubnetDissolved

    def receipt(block, why):
        return PaidCommitment(block, 2, 12 * block, MINERS[0], SERVICE, FEE, None, why)
    found = [receipt(B, "missing")]
    both = CheckedChain(Answers(CommitmentRemoved("x", found)), Answers(CommitmentRemoved("y", list(found))))
    assert both.paid_commitments(B, B) == found
    for one, other in ((CommitmentRemoved("x", found), list(found)), (list(found), CommitmentRemoved("x", found))):
        with pytest.raises(ChainMismatch, match="one holds a commitment the other says is removed"):
            CheckedChain(Answers(one), Answers(other)).paid_commitments(B, B)
    gone = [receipt(B, "dissolved"), receipt(B + 1, "dissolved")]
    with pytest.raises(SubnetDissolved, match=f"^block {B}: both chain nodes"):
        CheckedChain(Answers(CommitmentRemoved("x", gone)),
                     Answers(CommitmentRemoved("y", list(gone)))).paid_commitments(B, B + 1)


def test_a_checked_pair_waits_for_a_second_node_behind_the_last_block_asked():
    """The receipts of blocks start..end are read only once the second node holds block end: one still behind it
    is a disagreement to try again later (never a block neither can read, which would go to the archive pair), even
    when both answer the same; one that holds exactly block end is enough."""
    from invoera.chain import PaidCommitment
    found = [PaidCommitment(B, 2, 12 * B, MINERS[0], SERVICE, FEE, "text")]
    with pytest.raises(ChainMismatch, match=f"has not reached block {B + 1} yet"):
        CheckedChain(Answers(found), Answers(list(found), head=B)).paid_commitments(B, B + 1)
    assert CheckedChain(Answers(found), Answers(list(found), head=B + 1)).paid_commitments(B, B + 1) == found


# --- a trim of the subnet's uids moves registrations between uids: the scan stops before it ----------------------

def trimmed(tmp_path, counts):
    """MINERS[0] submits in START + 1, START + 3 and START + 5, on a node whose uid count follows `counts`
    ([[from block, count], ...])."""
    node = chain(tmp_path)
    node.data["uid_counts"] = counts
    for block in (START + 1, START + 3, START + 5):
        submit(node, block, MINERS[0])
    ahead(node, START + 13)
    return node


def test_a_trim_stops_the_scan_before_its_block_as_ours(tmp_path, contract):
    """The uid count falls in START + 3: the receipts before it are queued, nothing of that block or after it is,
    a critical alert names the block, and every scan after stops there again until a ruling."""
    node = trimmed(tmp_path, [[0, 10], [START + 3, 8]])
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node)
    assert (result.cursor, result.gap) == (START + 2, (START + 3, "the subnet's uid count fell from 10 to 8"))
    assert [r["block"] for r in receipts.queue.values()] == [START + 1]
    assert [level for level, line in result.alerts if "(trimmed)" in line] == ["critical"]
    again = scan(receipts, contract, node)
    assert (again.cursor, again.gap[0], again.added) == (START + 2, START + 3, ())
    assert "trimmed" in weekreceipts.GAP_CODES


@pytest.mark.parametrize("max_blocks", [None, 1, 2])
def test_a_trim_followed_by_registrations_is_still_seen(tmp_path, contract, max_blocks):
    """Registrations in later blocks bring the count back above where it was: each block is compared with the one
    before it, so the fall is seen however the scan is cut into calls (a restart reads the block before again)."""
    node = trimmed(tmp_path, [[0, 10], [START + 3, 8], [START + 4, 10], [START + 5, 12]])
    receipts = Receipts(START - 1)
    for _ in range(8):
        result = scan(receipts, contract, node, max_blocks=max_blocks)
        if result.gap:
            break
    assert (receipts.cursor, result.gap[0]) == (START + 2, START + 3)
    assert [r["block"] for r in receipts.queue.values()] == [START + 1]


def test_a_fall_after_a_rise_is_a_trim_too(tmp_path, contract):
    """Each block is compared with the block just before it, not with an older count."""
    node = trimmed(tmp_path, [[0, 10], [START + 2, 12], [START + 3, 11]])
    result = scan(Receipts(START - 1), contract, node)
    assert (result.cursor, result.gap) == (START + 2, (START + 3, "the subnet's uid count fell from 12 to 11"))


def test_the_uid_count_costs_one_read_per_block_read(tmp_path, contract):
    """One scan call reads the count at the end of each block it reads, and once of the block before its first (each
    read on both nodes of the pair)."""
    node = trimmed(tmp_path, [[0, 10]])
    asked = []
    count = node.uid_count
    node.uid_count = lambda block: asked.append(block) or count(block)
    receipts = Receipts(START - 1)
    scan(receipts, contract, node, max_blocks=4)
    assert asked == [b for b in range(START - 1, START + 4) for _ in "12"]
    asked.clear()
    scan(receipts, contract, node)
    assert asked == [b for b in range(START + 3, START + 11) for _ in "12"]


def test_the_archive_pair_reads_the_uid_count_once_per_block_too(tmp_path, contract):
    """Our pair has pruned every block read: the archive pair reads each block's count once, carried from block to
    block, and the block before the first once."""
    node = trimmed(tmp_path, [[0, 10]])
    node.data["keeps_from"] = START + 20
    node.save()
    archive, asked = archives(tmp_path, node), []
    for twin in (archive.primary, archive.second):
        twin.uid_count = (lambda count: lambda block: asked.append(block) or count(block))(twin.uid_count)
    result = scan(Receipts(START - 1), contract, node, archive=archive, max_blocks=3)
    assert result.gap is None and asked == [b for b in range(START - 1, START + 3) for _ in "12"]


def test_a_rising_or_steady_uid_count_is_no_trim(tmp_path, contract):
    node = trimmed(tmp_path, [[0, 10], [START + 2, 11], [START + 4, 11]])
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node)
    assert (result.cursor, result.gap) == (START + 10, None) and len(receipts.queue) == 3


def test_a_trim_read_on_the_archive_pair_stops_the_scan_too(tmp_path, contract):
    """Our pair cannot read the block before the trim or the trim's block (pruned): the archive pair's counts
    decide, the same way."""
    node = trimmed(tmp_path, [[0, 10], [START + 3, 8]])
    node.data["keeps_from"] = START + 6
    node.save()
    receipts = Receipts(START - 1)
    result = scan(receipts, contract, node, archive=archives(tmp_path, node))
    assert (result.cursor, result.gap) == (START + 2, (START + 3, "the subnet's uid count fell from 10 to 8"))
    assert [r["block"] for r in receipts.queue.values()] == [START + 1]


@pytest.mark.parametrize("bad", [-1, True, None, "8", 8.0])
def test_a_uid_count_of_another_shape_is_a_gap_not_a_trim(tmp_path, contract, bad):
    node = trimmed(tmp_path, [[0, 10]])
    node.uid_count = lambda block: bad
    result = scan(Receipts(START - 1), contract, node)
    assert result.gap[0] == START and "uid count" in result.gap[1] and "(trimmed)" not in str(result.alerts)


def test_the_live_uid_count_is_subnetworkn_at_the_block(contract):
    asked = []
    node = live({("SubnetworkN", 7, START + 4): 9}, asked)
    assert node.uid_count(START + 4) == 9 and asked == [("SubnetworkN", START + 4)]
    for bad in (None, -1, True, "9"):
        with pytest.raises(ValueError, match="uid count"):
            live({("SubnetworkN", 7, START + 4): bad}).uid_count(START + 4)


def test_a_miner_replaced_in_the_block_it_committed_in_holds_no_uid_there(contract):
    """MINERS[0] commits and pays in B; a later registration in B replaces it on uid 0 (its commitment purged) with
    STRANGER, registered in B. At the block's end MINERS[0] holds no uid: its receipt is refused
    "before-registration", it never takes STRANGER's identity (0@B), and the scan goes on."""
    state = {"events": {B: paid(MINERS[0])}, ("Uids", 7, STRANGER, B): 0, ("BlockAtRegistration", 7, 0, B): B}
    receipts = Receipts(START)
    result = scan(receipts, contract, CheckedChain(live(state), live(state)))
    entry = receipts.queue[f"{B}-2"]
    assert (result.cursor, result.gap) == (START + 9, None)
    assert (entry["hotkey"], entry["identity"], entry["uid"], entry["code"]) == (
        MINERS[0], None, None, "before-registration")
    assert receipts.used(f"0@{B}", weekly.day_of(12 * B)) == 0
