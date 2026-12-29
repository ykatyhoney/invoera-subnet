"""contract-v2.0's week open: the pool list in force for a week and the week's exam sets, as open-W.json holds them.

open_week(contract, week, pool=..., nodes=..., subnet_tree=..., network=..., netuid=...) runs once per week, when
the week's start is past on the finalized head of two chain nodes run by different operators (archive nodes). The
network and netuid are contract.subnet()'s: the open file names them, as every week file does, and the owner's notice
is looked for on that netuid. It reads, and nothing else:

  the contract's pool_lists           the entries whose weeks hold the week, latest from_week first
  pool/published/supersede-W'.json    for an entry that supersedes a list from week W': the supersession record,
  pool/published/supersede-notice-W'.json   and the pointer to the subnet owner's notice on chain
  the two nodes                       the notice's event, block times and the finalized head
  pool/published/exam-W.json          the week's exam record (invoera-pool-exam/1)
  pool/sets/<label>/                  each exam set, through cases.open_set with the record's manifest_sha256

and returns the open file's content (weekfiles.open_bytes) with the alerts it raises. The caller writes it once
(weekfiles.write_file(folder, "open", ...)); with the file present the step is skipped.

The list in force. Of the contract's entries whose weeks hold the week, the one with the greatest from_week that is
honoured. An entry that supersedes nothing is always honoured. An entry from week W' that supersedes a list is
honoured only when all of these hold, and is otherwise void for every one of its weeks:
  - supersede-W'.json is the record the entry names (its sha-256 is record_sha256), for from_week W', replacing
    the list the entry supersedes by the entry's own list;
  - supersede-notice-W'.json is read, and its remark is poolfiles.notice_remark(contract, W'): the sha-256 of
    pool_lists up to and including the entry, so an earlier entry can never change without voiding every later
    supersession;
  - on both nodes, the event at the pointer (its block P, extrinsic index and event index, exactly) is
    SubtensorModule's SubnetOwnerRemark with the week's netuid and exactly those bytes (_matches: the runtime
    lines that make the event's owner the subnet's owner at its block),
    and P is final on both;
  - the earliest such remark is at or before week_start(W' - 1), the deadline. When P's block time is at or before
    it, P settles it: the earliest is no later. When P is late, the blocks
    from block_at(week_start(W' - 2)) to block_at(deadline) are read on both nodes, and the earliest remark there
    that matches and has the pointed event's owner counts (the owner is compared only with that event's, as a belt
    against a remark of the same public bytes from anyone else). A late pointer whose only on-time remark lies
    before week_start(W' - 2) leaves the entry void: a deliberate refusal, since the pool's own tool writes the
    pointer to the remark it sent, and no node is asked to read further back.
  - a late pointer past the finalized head is void at once, without the scan: it names no event that can be read,
    so it gives no owner to look for, and since the pool's tool always points at the remark it sent, such a pointer
    is broken or forged. Of the pointers, only one at or before block_at(deadline) that is not final yet makes the
    open wait.
A void entry raises a critical alert; the old list then stays in force for as long as its own weeks last. A week no
honoured entry holds cannot open: NotOpen "no-list", critical, a fault of ours that never pays as a miner's (the
week's record, if it is ever written at its bound, carries the cause "no-list"). That is also the one outcome for a
first_week that no list holds, which load_world does not refuse, and for the weeks of a superseding entry whose notice
is missing or late once the list it replaced has ended.

The two nodes. Every chain read is made on both, and the two answers must be equal. Nodes that disagree, or a read
that fails (a pruned node, a node down), never refuse anything: the open waits (NotOpen "nodes", a late open with a
warning) and is tried again. Before the week's start is past on both finalized heads it waits too ("not-started",
no alert).

The exam. Without exam-W.json the week has no exam ("no-exam"). The record is refused ("exam-refused") when it
cannot be read as week W's, names another list than the one in force, or names a set that open_set refuses or whose
case count differs; a set whose manifest pins no panel gives "exam-panel" (the pool refuses to publish one, so it is
a fault of ours). Each is loud (a critical alert) but never a pay fault: the exam never touches pay. exam_sha256 is
the sha-256 of the record's bytes whenever one was published (of no bytes when the file cannot be opened as a plain
file).

Wiring. The nodes must give owner_remarks(start, end) as chain.FakeChain does. chain.BittensorChain has no
owner_remarks yet, so nothing may call open_week from a running validator until it has one, built on the runtime's
SubnetOwnerRemark event as _matches cites it.

Nothing here writes, and nothing is unpickled.
"""
from __future__ import annotations

import errno
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from invoera import cases, poolfiles
from invoera.chain import OwnerRemark
from invoera.contract import WORLD_VERSION, PoolList, WorldContract, check_world
from invoera.safetext import safe_text
from invoera.weekfiles import OPEN_FORMAT, _subnet, open_bytes
from invoera.weekly import week_start
from invoera.weekrecord import RecordError, _week

__all__ = ["OPEN_FAULTS", "NotOpen", "Opening", "open_week", "honoured"]

# Why a week cannot open now, with its alert level (None: none). "no-list" is also a week record's cause.
OPEN_FAULTS = {"not-started": None, "nodes": "warning", "no-list": "critical"}
PUBLISHED, SETS = "published", "sets"
READ_CHUNK = 1 << 16


class NotOpen(RuntimeError):
    """The week cannot open now: code is one of OPEN_FAULTS, level its alert level."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.level = code, OPEN_FAULTS[code]


@dataclass(frozen=True)
class Opening:
    open: dict      # the open file's content, checked by weekfiles.open_bytes
    alerts: tuple   # (level, line)


# --- reading the pool's published files --------------------------------------------------------------------------

def _published(pool: Path, name: str, cap: int):
    """(the first cap + 1 bytes, the sha-256 of all of them) of pool/published/<name>, opened without following a link;
    None when there is no such file; (None, sha-256 of no bytes) when it is not a plain file that can be read."""
    try:
        fd = os.open(Path(pool) / PUBLISHED / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        return None, hashlib.sha256(b"").hexdigest()
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, hashlib.sha256(b"").hexdigest()
        head, digest = bytearray(), hashlib.sha256()
        while chunk := os.read(fd, READ_CHUNK):
            digest.update(chunk)
            if len(head) <= cap:
                head += chunk[:cap + 1 - len(head)]
        return bytes(head), digest.hexdigest()
    except OSError as e:
        if e.errno == errno.EISDIR:
            return None, hashlib.sha256(b"").hexdigest()
        raise
    finally:
        os.close(fd)


# --- the two nodes ------------------------------------------------------------------------------------------------

def _both(nodes, what: str, read):
    """read(node) on both nodes, required equal; NotOpen "nodes" when a read fails or they differ."""
    answers = []
    for node in nodes:
        try:
            answers.append(read(node))
        except Exception as e:   # a node down, pruned or answering in a shape we do not know: wait, never refuse
            why = safe_text(str(e) or type(e).__name__, 120)
            raise NotOpen("nodes", f"{what}: a node cannot be read ({why})") from None
    if answers[0] != answers[1]:
        raise NotOpen("nodes", f"the two nodes disagree about {what}")
    return answers[0]


def _matches(r, netuid: int, remark: bytes) -> bool:
    """The subnet's own notice: SubtensorModule's SubnetOwnerRemark event, of the week's netuid, with exactly the
    remark's bytes. Its owner is not compared with today's owner. On subtensor v601 (26b0fa553) only call 181
    subnet_owner_remark emits that event (pallets/subtensor/src/macros/dispatches.rs:3516-3535), and it does so only
    after checking SubnetOwner[netuid] == the signer (utils/misc.rs:38-70, the owner check at 43-47), with owner = the
    signer (misc.rs:64-68; macros/events.rs:1190-1198). Through a proxy the signer is the real account, and through a
    multisig its derived account. So the event alone shows the owner at its block, and a later change of owner must
    not void a supersession whose weeks may have run."""
    return (isinstance(r, OwnerRemark) and r.pallet == "SubtensorModule" and r.name == "SubnetOwnerRemark"
            and r.netuid == netuid and type(r.owner) is str and r.owner != "" and r.remark == remark)


# --- the list in force ----------------------------------------------------------------------------------------------

def honoured(contract: WorldContract, entry: PoolList, *, pool: Path, nodes, final: int,
             netuid: int) -> tuple[bool, str]:
    """Whether a superseding entry is honoured (module docstring), and why not. final: the lower finalized head of
    the two nodes; netuid: the subnet the week runs on (contract.subnet()'s). Raises NotOpen "nodes" when the nodes
    cannot settle it."""
    w = entry.from_week
    found = _published(pool, poolfiles.FILE_NAMES["supersede"].format(week=w), poolfiles.CAPS["supersede"])
    if found is None:
        return False, f"supersede-{w}.json is not published"
    try:
        poolfiles.read_supersession(found[0], contract, w)
    except RecordError as e:
        return False, str(e)
    found = _published(pool, poolfiles.FILE_NAMES["notice"].format(week=w), poolfiles.CAPS["notice"])
    if found is None:
        return False, f"supersede-notice-{w}.json is not published"
    try:
        notice = poolfiles.read_notice(found[0])
    except RecordError as e:
        return False, f"supersede-notice-{w}.json cannot be read: {e}"
    remark = poolfiles.notice_remark(contract, w)
    if notice["remark"] != remark:
        return False, f"the notice's remark is not the one for the contract's lists up to week {w}"
    p = notice["block"]
    deadline = week_start(contract, w - 1)
    high = _both(nodes, "the last block before the notice's deadline", lambda n: n.block_at(deadline))
    if p > final:
        if p > high:   # late and unreadable: decided now, never waited on
            return False, (f"the pointer names block {p}, after week_start({w - 1}) and past the finalized head: "
                           "no event can be read there")
        raise NotOpen("nodes", f"the notice's block {p} is not final on both nodes yet")
    events = _both(nodes, f"the owner remarks of block {p}", lambda n: list(n.owner_remarks(p, p)))
    at = [r for r in events if isinstance(r, OwnerRemark) and (r.block, r.extrinsic_index, r.event_index)
          == (p, notice["extrinsic_index"], notice["event_index"])]
    if len(at) != 1 or not _matches(at[0], netuid, remark.encode()):
        return False, f"block {p} holds no such notice at the pointer's indexes"
    if _both(nodes, f"the time of block {p}", lambda n: n.timestamp(p)) <= deadline:
        return True, ""
    owner = at[0].owner
    low = _both(nodes, "the first block of the notice's week", lambda n: n.block_at(week_start(contract, w - 2)))
    events = _both(nodes, f"the owner remarks of blocks {low} to {high}", lambda n: list(n.owner_remarks(low, high)))
    early = sorted((r.block, r.extrinsic_index, r.event_index) for r in events
                   if _matches(r, netuid, remark.encode()) and r.owner == owner and low <= r.block <= high)
    if early and _both(nodes, f"the time of block {early[0][0]}", lambda n: n.timestamp(early[0][0])) <= deadline:
        return True, (f"the pointer names block {p}, after the deadline; the earliest notice, at block "
                      f"{early[0][0]}, counts")
    return False, f"the notice landed after week_start({w - 1}), at block {p}"


def _in_force(contract: WorldContract, week: int, pool: Path, nodes, final: int, netuid: int,
              alerts: list) -> PoolList:
    for entry in sorted((e for e in contract.pool_lists or () if e.from_week <= week <= e.to_week),
                        key=lambda e: -e.from_week):
        if entry.supersedes is None:
            return entry
        ok, why = honoured(contract, entry, pool=pool, nodes=nodes, final=final, netuid=netuid)
        if ok:
            if why:
                alerts.append(("warning", f"open week {week}: pool list from week {entry.from_week}: {why}"))
            return entry
        alerts.append(("critical", f"open week {week}: the pool list from week {entry.from_week} is void: {why}"))
    raise NotOpen("no-list", f"week {week}: no honoured pool list holds it")


# --- the exam -------------------------------------------------------------------------------------------------------

def _exam(week: int, list_sha256: str, pool: Path) -> tuple[str | None, str | None, list, str]:
    """(exam_sha256, exam code or None, sets, why) for the week's exam record."""
    found = _published(pool, poolfiles.FILE_NAMES["exam"].format(week=week), poolfiles.CAPS["exam"])
    if found is None:
        return None, "no-exam", [], "no exam record is published"
    data, sha = found
    if data is None:
        return sha, "exam-refused", [], "the exam record is not a plain file"
    try:
        record = poolfiles.read_exam(data, week=week)
    except RecordError as e:
        return sha, "exam-refused", [], f"the exam record cannot be read: {e}"
    if record["list_sha256"] != list_sha256:
        return sha, "exam-refused", [], "the exam record names another pool list than the one in force"
    without = []
    for s in record["sets"]:
        try:
            opened = cases.open_set(Path(pool) / SETS / s["label"], manifest_sha256=s["manifest_sha256"])
        except cases.SetError as e:
            return sha, "exam-refused", [], f"exam set {s['label']} is refused: {e}"
        if len(opened) != s["count"]:
            return sha, "exam-refused", [], f"exam set {s['label']} holds {len(opened)} cases, not {s['count']}"
        if not opened.lines or opened.lines[0].panel_sha256 is None:
            without.append(s["label"])
    if without:
        return sha, "exam-panel", [], f"exam set {without[0]} has no panel"
    return sha, None, record["sets"], ""


# --- the open ---------------------------------------------------------------------------------------------------------

def open_week(contract: WorldContract, week: int, *, pool: Path, nodes, subnet_tree: str, network: str,
              netuid: int) -> Opening:
    """Week `week`'s open file content and alerts (module docstring), for the subnet `network` and `netuid`
    (contract.subnet()'s, which the file names and every later week file is read against). Raises NotOpen when it
    cannot open now."""
    check_world(contract)
    _week(week)
    _subnet({"network": network, "netuid": netuid}, "an open file")
    # A chain.CheckedChain answers owner_remarks from its primary alone: the two that answer must be two.
    if len(nodes) != 2 or getattr(nodes[0], "primary", nodes[0]) is getattr(nodes[1], "primary", nodes[1]):
        raise NotOpen("nodes", "the open needs two nodes run by different operators")
    try:
        final = min(n.finalized() for n in nodes)   # the nodes' heads may differ: the lower is final on both
    except Exception as e:
        why = safe_text(str(e) or type(e).__name__, 120)
        raise NotOpen("nodes", f"a node's finalized head cannot be read ({why})") from None
    if _both(nodes, f"the time of block {final}", lambda n: n.timestamp(final)) < week_start(contract, week):
        raise NotOpen("not-started", f"week {week} has not started on both nodes' finalized heads")
    alerts: list = []
    entry = _in_force(contract, week, Path(pool), nodes, final, netuid, alerts)
    sha, code, sets, why = _exam(week, entry.list_sha256, Path(pool))
    if code is not None:
        alerts.append(("critical", f"open week {week}: {code}: {why}"))
    obj = {"format": OPEN_FORMAT, "week": week, "contract_version": WORLD_VERSION, "subnet_tree": subnet_tree,
           "network": network, "netuid": netuid, "list_sha256": entry.list_sha256, "exam_sha256": sha, "exam": code,
           "sets": sets}
    open_bytes(obj)
    return Opening(obj, tuple(alerts))
