"""contract-v2.0's receipts: every paid submission, read from the chain's events block by block, with a cursor.

A submission is a hotkey's commitment and its gamma spend in one transaction (chain.PaidCommitment, from the
Commitments.Commitment and SubtensorModule.GammaSpent events of one extrinsic). Each commitment overwrites the
hotkey's one stored commitment, so a read of storage sees only a hotkey's last one: receipts are taken from events
only, and a receipt's text is the commitment stored at its own block (CommitmentOf at that block, whose Registration
block must be the event's block: chain.BittensorChain.paid_commitments).

scan(receipts, contract, node, archive=...) reads the blocks after the cursor, one block at a time, up to the
finalized head of `node`, at finalized blocks only, in (block, event) order. `node` is two nodes that must agree
(chain.CheckedChain of two different nodes: our own and a second one), and so is `archive` when one is given; any
other source is refused (ValueError) before anything is read. No single node decides a receipt:

  - The cursor is the last block whose events were read whole. It moves one block at a time, after that block's
    receipts are in the queue, and `save` is called then, so a crash loses at most the block being read. After a
    restart the scan starts again at the cursor + 1; the queue is keyed by (block, event), so a receipt read again
    is a no-op.
  - The gap rule: a block whose events cannot be read on `node` (either of its nodes pruned, down, or answering
    events that do not decode, or a commitment of its block that one node alone says is removed:
    chain.BittensorChain.paid_commitments) is read on `archive`, when one is given. A block that only one node
    answers (ours pruned and one archive node refusing, say) is a block neither can read. A block
    neither can read stops the scan there: the cursor stays before it, nothing after it is read, and the scan is
    tried again later. A missed block is a late settle (the week cannot close until the cursor has passed its
    closing block), never a missed receipt.
  - When the two nodes of `node` disagree, or the second has not reached the block (chain.ChainMismatch), the scan
    stops there too, and the archive is not asked: one node's answer never
    settles what the two-node check refused.
  - A commitment the chain itself removed in its own block, while its hotkey holds a uid at the block's end (pruned
    and registered again in that block: chain.BittensorChain.paid_commitments), is the miner's doing once both nodes
    of the pair say so: the receipt has no text ("no-pack"), an info alert names the block and the reason, and the
    scan goes on. It never stops the scan, which would then stop at that block for ever. When both say the subnet no
    longer exists at the block (chain.SubnetDissolved), the scan stops there with a critical alert (dissolved): ours.
  - A trim: the subnet's uid count (SubnetworkN, node.uid_count) is read at the end of each block read and of the
    block before the first; a registration adds a uid or replaces one, so only a trim of the subnet's uids (by its
    owner or root) or its end makes it fall. A trim moves neurons into freed uids together with their registration
    blocks, so two miners registered in one block could swap identities (chain.identity). Where the count falls, the
    scan stops before that block with a critical alert (trimmed): ours, until a ruling, and nothing that depends on
    an identity (the daily limit here; the copy check and the champions, which read only queued receipts) goes past
    it. Comparing each block with the one before it sees a trim even when later blocks register new uids again.
  - One receipt per (hotkey, block): two commitments by one hotkey in one block leave only the last in storage, so
    the last is the receipt, and the earlier ones in that block are not receipts at all (they count toward nothing).
  - A receipt belongs to the week of its block's time. One of a week before the contract's first_week, or one that
    did not pay the fee at the contract's service (weekly.paid), is not a submission and is not queued. While the
    competition is closed nothing is read.
  - Each receipt keeps its hotkey's standing at the receipt's block (chain.Standing, node.standing, read like the
    events: our node, else the archive node, else the scan stops there): "uid", "registered", the block that uid was
    last registered at, and "identity", the miner they make (chain.identity: one registration; a hotkey swap keeps
    it, any new registration is a new miner; None when the hotkey held no uid). It is fixed there and never read
    again.
  - Each receipt is queued, or refused with a code that never stops the scan: "over-daily-limit" (past the
    identity's submissions_per_day in its UTC day, counted over every hotkey of that identity, in chain order; still
    paid, not refunded), "before-registration" (its hotkey held no uid at its block, or the block is before the
    uid's registration) or "no-pack" (its text is not a cwm-pack-v1 commitment: a malformed one, a timelock field,
    one replaced later in its block, or one the chain removed in its block). Refused receipts still count toward the daily limit, as they paid.
  - The life rule: a pack counts only while the registration it was sent under lives. At a week's close, whoever
    uses the queue calls void_lapsed(node, block) with the closing block, whose uids it reads (node.lives): a queued
    receipt counts iff its uid's registration block there is still its "registered". A deregistration (the uid taken by
    another hotkey, or the hotkey registered again, which writes a new block) voids every pack of before,
    "before-registration"; a hotkey swap keeps the uid and its block, so the packs of the hotkey before the swap
    still count.

A miner counts its own identity's receipts of the UTC day before it pays for another (used_today), the way the
scan will count them, so it never pays for a receipt the validators refuse "over-daily-limit".

Nothing here writes a file: the caller keeps Receipts.to_dict() in its state file, replaced atomically by `save`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from invoera import weekly
from invoera.chain import (ChainMismatch, CheckedChain, CommitmentRemoved, Life, PaidCommitment, Standing,
                           SubnetDissolved, identity)
from invoera.commitment import PackCommitment
from invoera.contract import WorldContract, check_world
from invoera.safetext import safe_text
from invoera.weekrecord import STATE_BLOCKS

__all__ = ["REFUSALS", "GAP_CODES", "Receipts", "Scan", "scan", "start_cursor", "one_per_hotkey", "used_today"]

REFUSALS = ("over-daily-limit", "no-pack", "before-registration")   # a receipt's own refusal: it scores nothing
GAP_CODES = ("unreadable", "behind", "dissolved", "trimmed")   # why the scan stopped early, or may stop soon (alerts)
_FIELDS = {"block", "event", "time", "week", "day", "hotkey", "service", "gamma", "commitment", "status", "code",
           "identity", "uid", "registered"}


def _whole(x, least: int = 0) -> bool:
    return type(x) is int and x >= least


class Receipts:
    """The receipts part of the state file: the cursor (the last block read whole) and the queue, keyed "<block>-<event>"
    and kept in chain order."""

    def __init__(self, cursor: int):
        if not _whole(cursor):
            raise ValueError("the receipts' cursor is a block number")
        self.cursor = cursor
        self.queue: dict[str, dict] = {}

    def to_dict(self) -> dict:
        return {"cursor": self.cursor, "queue": {k: dict(v) for k, v in self.queue.items()}}

    @classmethod
    def from_dict(cls, data) -> Receipts:
        """The state file's part, read strictly: a value of another shape is refused (ValueError), never guessed."""
        if type(data) is not dict or set(data) != {"cursor", "queue"} or type(data["queue"]) is not dict:
            raise ValueError("the receipts' state must be {cursor, queue}")
        out = cls(data["cursor"])
        for key, r in data["queue"].items():
            if (type(r) is not dict or set(r) != _FIELDS or not all(_whole(r[k]) for k in ("block", "event", "time",
                                                                                              "week", "day", "gamma"))
                    or key != f"{r['block']}-{r['event']}" or r["block"] > out.cursor
                    or r["status"] not in ("queued", "refused")
                    or (r["code"] is None) != (r["status"] == "queued")
                    or (r["code"] is not None and r["code"] not in REFUSALS)
                    or type(r["hotkey"]) is not str or type(r["service"]) is not str
                    or not (r["commitment"] is None or type(r["commitment"]) is str)
                    or not (r["uid"] is None or _whole(r["uid"])) or (r["uid"] is None) != (r["registered"] is None)
                    or not (r["registered"] is None or _whole(r["registered"]))
                    or r["identity"] != identity(Standing(r["uid"], r["registered"]))
                    or (r["status"] == "queued" and (r["registered"] is None or r["registered"] > r["block"]))):
                raise ValueError(f"the receipts' queue entry {safe_text(key, 40)} has the wrong shape")
            out.queue[key] = dict(r)
        order = [(r["block"], r["event"]) for r in out.queue.values()]
        if order != sorted(order):
            raise ValueError("the receipts' queue is not in chain order")
        return out

    def used(self, miner: str, day: int) -> int:
        """The receipts of identity `miner` (chain.identity) in UTC day `day`: every hotkey of that miner counts."""
        return sum(1 for r in self.queue.values() if r["identity"] == miner and r["day"] == day)

    def add(self, contract: WorldContract, r: PaidCommitment, standing: Standing) -> dict | None:
        """Queue one receipt (module docstring), whose hotkey's standing at its block is `standing`; None when it is
        not a submission or is queued already."""
        key = f"{r.block}-{r.event}"
        week = weekly.week_of(contract, r.time)
        if key in self.queue or not weekly.is_open(contract, week) or not weekly.paid(contract, r):
            return None
        day = weekly.day_of(r.time)
        entry = {"block": r.block, "event": r.event, "time": r.time, "week": week, "day": day, "hotkey": r.hotkey,
                 "service": r.service, "gamma": r.gamma, "commitment": r.data, "status": "queued", "code": None,
                 "identity": identity(standing), "uid": standing.uid, "registered": standing.registered}
        if standing.uid is None:                  # held no uid at its block (a registration is at or before it)
            entry.update(status="refused", code="before-registration")
        elif self.used(entry["identity"], day) >= contract.submissions_per_day:
            entry.update(status="refused", code="over-daily-limit")
        elif PackCommitment.parse(r.data) is None:
            entry.update(status="refused", code="no-pack")
        self.queue[key] = entry
        return entry

    def void_lapsed(self, node, block: int) -> list[dict]:
        """The life rule at a week's close (module docstring), at the closing block `block`: node.lives(block) is read
        once, on two different nodes that must agree (chain.CheckedChain; any other node is refused, ValueError,
        before anything is read), and a uid absent from it holds no hotkey there. Each queued receipt whose uid's
        registration block is no longer its own is refused "before-registration". Returns them, in chain
        order. Whatever the read raises is raised, and nothing is changed then."""
        if not _pair(node):
            raise ValueError("the receipts' node must be two different nodes that must agree (chain.CheckedChain): "
                             "one node never voids a receipt alone")
        queued = [r for r in self.queue.values() if r["status"] == "queued"]
        stored = node.lives(block)
        if not isinstance(stored, dict):
            raise ValueError(f"the uids at block {block} have a shape this release does not know")
        lives = {uid: stored.get(uid) for uid in sorted({r["uid"] for r in queued})}
        for uid, life in lives.items():
            if not (life is None or (isinstance(life, Life) and _whole(life.registered))):
                raise ValueError(f"the life of uid {uid} has a shape this release does not know")
        voided = [r for r in queued if lives[r["uid"]] is None or lives[r["uid"]].registered != r["registered"]]
        for r in voided:
            r.update(status="refused", code="before-registration")
        return voided


@dataclass(frozen=True)
class Scan:
    cursor: int                                   # where the cursor stands after this scan
    added: tuple = ()                             # the queue entries added, in chain order
    gap: tuple | None = None                      # (block, why) of the block that stopped the scan, or None
    alerts: tuple = field(default=())             # (level, line)


def one_per_hotkey(found: list[PaidCommitment]) -> tuple[list[PaidCommitment], int]:
    """One block's receipts with only each hotkey's last kept, in chain order, and how many were dropped."""
    last: dict[str, PaidCommitment] = {}
    for r in found:
        if r.hotkey not in last or r.event > last[r.hotkey].event:
            last[r.hotkey] = r
    kept = sorted(last.values(), key=lambda r: r.event)
    return kept, len(found) - len(kept)


def start_cursor(contract: WorldContract, node) -> int | None:
    """Where a first start's cursor stands: the block before the start of the week under way at `node`'s finalized
    head, once the competition is open (in its first week, that week's start); None while it is closed or not open
    yet. A cursor set too late would skip receipts, so `node` is two different nodes that must agree
    (chain.CheckedChain; any other node is refused, ValueError, before anything is read), and the week is taken
    from the finalized head's time, which both confirm, not from the latest block's."""
    check_world(contract)
    if not _pair(node):
        raise ValueError("the receipts' node must be two different nodes that must agree (chain.CheckedChain): "
                         "one node never sets the cursor alone")
    if contract.first_week is None:
        return None
    week = weekly.week_of(contract, node.timestamp(node.finalized()))
    if not weekly.is_open(contract, week):
        return None
    return max(node.block_at(weekly.week_start(contract, week)) - 1, 0)


def _read(node, block: int) -> list[PaidCommitment]:
    found = node.paid_commitments(block, block)
    if not isinstance(found, list) or not all(isinstance(r, PaidCommitment) and r.block == block for r in found):
        raise ValueError(f"the receipts of block {block} have a shape this release does not know")
    return found


def _standings(node, kept: list[PaidCommitment], block: int) -> dict:
    """{hotkey: its Standing at `block`} for the block's kept receipts."""
    out = {}
    for r in kept:
        found = node.standing(r.hotkey, block)
        if not (isinstance(found, Standing) and (found.uid is None) == (found.registered is None)
                and (found.uid is None
                     or (_whole(found.uid) and _whole(found.registered) and found.registered <= block))):
            raise ValueError(f"the standing of a hotkey at block {block} has a shape this release does not know")
        out[r.hotkey] = found
    return out


def _whole_block(node, block: int, before: int | None):
    """(kept receipts, dropped count, standings, the uid count before the block, the uid count at its end) of one
    block, all read on `node`; `before` is the count at the end of the block before, when the scan holds it."""
    kept, dropped = one_per_hotkey(_read(node, block))
    if before is None:
        before = _count(node, block - 1)
    return kept, dropped, _standings(node, kept, block), before, _count(node, block)


def _count(node, block: int) -> int:
    found = node.uid_count(block)
    if type(found) is not int or found < 0:
        raise ValueError(f"the uid count at block {block} has a shape this release does not know")
    return found


def _pair(source) -> bool:
    """Whether `source` is two different nodes whose answers must agree."""
    return isinstance(source, CheckedChain) and source.primary is not source.second


def scan(receipts: Receipts, contract: WorldContract, node, *, archive=None, save=None,
         max_blocks: int | None = None) -> Scan:
    """Read the blocks after the cursor up to `node`'s finalized head (at most max_blocks of them), block by block,
    and queue their receipts (module docstring). `save(receipts)` is called after each block read whole."""
    check_world(contract)
    if not _pair(node):
        raise ValueError("the receipts' node must be two different nodes that must agree (chain.CheckedChain): "
                         "one node never decides a block alone")
    if archive is not None and not _pair(archive):
        raise ValueError("the receipts' archive must be two different nodes that must agree (chain.CheckedChain): "
                         "one node never decides a block alone")
    if contract.first_week is None:
        return Scan(receipts.cursor)
    final = node.finalized()
    end = final if max_blocks is None else min(final, receipts.cursor + max_blocks)
    added, alerts, count = [], [], None
    if archive is None and final - receipts.cursor > STATE_BLOCKS:
        alerts.append(("warning", f"receipts: the cursor (block {receipts.cursor}) is {final - receipts.cursor} "
                                  f"blocks behind finality and no archive node is set: a pruned node keeps "
                                  f"{STATE_BLOCKS} (behind)"))
    for block in range(receipts.cursor + 1, end + 1):
        try:
            kept, dropped, standing, before, after = _whole_block(node, block, count)
        except ChainMismatch as split:   # the two nodes disagree, or one lags: never settled by the archive alone
            return _stopped(receipts, added, alerts, block, safe_text(str(split), 120))
        except SubnetDissolved as gone:  # both nodes agree: ours, never a receipt refused
            return _dissolved(receipts, added, alerts, block, gone)
        except Exception as mine:   # pruned, down or undecodable: the archive node, else stop here
            why = safe_text(str(mine) or type(mine).__name__, 120)
            if archive is None:
                return _stopped(receipts, added, alerts, block, why)
            try:
                kept, dropped, standing, before, after = _whole_block(archive, block, count)
            except SubnetDissolved as gone:
                return _dissolved(receipts, added, alerts, block, gone)
            except Exception as theirs:
                why = f"{why}; on the archive node: {safe_text(str(theirs) or type(theirs).__name__, 120)}"
                return _stopped(receipts, added, alerts, block, why)
        if after < before:   # a trim (or the subnet's end): uids moved with their registration blocks
            return _trimmed(receipts, added, alerts, block, before, after)
        count = after
        if dropped:
            alerts.append(("info", f"receipts: block {block}: {dropped} earlier commitment(s) of a hotkey replaced in "
                                   "the same block: only its last is a receipt"))
        for r in kept:
            if r.removed is not None:
                alerts.append(("info", f"receipts: block {block}: the chain holds no commitment of that block for "
                                       f"{safe_text(r.hotkey, 64)}, which holds a uid there ({safe_text(r.removed, 24)}"
                                       "): removed in its own block, a receipt without a pack"))
            entry = receipts.add(contract, r, standing[r.hotkey])
            if entry is not None:
                added.append(entry)
        receipts.cursor = block
        if save is not None:
            save(receipts)
    return Scan(receipts.cursor, tuple(added), None, tuple(alerts))


def _stopped(receipts: Receipts, added: list, alerts: list, block: int, why: str) -> Scan:
    alerts.append(("warning", f"receipts: block {block} cannot be read, the cursor stays at {receipts.cursor} "
                              f"(unreadable): {why}"))
    return Scan(receipts.cursor, tuple(added), (block, why), tuple(alerts))


def _trimmed(receipts: Receipts, added: list, alerts: list, block: int, before: int, after: int) -> Scan:
    why = f"the subnet's uid count fell from {before} to {after}"
    alerts.append(("critical", f"receipts: block {block}: {why}, so its uids were trimmed (or the subnet is gone): a "
                               f"trim moves registrations between uids, so no identity after it is read until a "
                               f"ruling; the cursor stays at {receipts.cursor} (trimmed)"))
    return Scan(receipts.cursor, tuple(added), (block, why), tuple(alerts))


def _dissolved(receipts: Receipts, added: list, alerts: list, block: int, gone: SubnetDissolved) -> Scan:
    why = safe_text(str(gone), 120)
    alerts.append(("critical", f"receipts: block {block}: the subnet is dissolved there, the cursor stays at "
                               f"{receipts.cursor} (dissolved): {why}"))
    return Scan(receipts.cursor, tuple(added), (block, why), tuple(alerts))


def used_today(contract: WorldContract, node, hotkey: str, *, read_blocks: int = 600, call=None) -> int:
    """The receipts the identity of `hotkey` has in the current UTC day, as the scan counts them toward the daily
    limit, read on `node` up to its newest block: what a miner checks before it pays for another submission.

    The identity is the hotkey's registration at the newest block (chain.identity; none, and so 0, when it holds no
    uid there). A receipt counts when it is a paid submission of the day, the last of its hotkey in its block, and
    its hotkey's identity at its block is that one (a day is never in two weeks, by the contract's clock, so the
    miner's check that the week is open covers the day's receipts). A receipt before the registration block cannot
    be of it, so only the later ones are looked up (node.standing). A receipt whose commitment the chain removed in
    its own block still counts, as the scan counts it: a single node gives it as CommitmentRemoved, whose answer is
    taken here (it decides only this miner's own count, never a receipt). The day's blocks are read read_blocks at a
    time; `call(read)` runs each read (by default, once), so a miner can retry a read its node refuses."""
    check_world(contract)
    call = call or (lambda read: read())
    head = call(node.block)
    today = weekly.day_of(call(lambda: node.timestamp(head)))
    standing = call(lambda: node.standing(hotkey, head))
    mine = identity(standing)
    if mine is None:
        return 0
    start = max(call(lambda: node.block_at(today * weekly.DAY_SECONDS)), standing.registered)
    used = 0
    for first in range(start, head + 1, read_blocks):
        last = min(head, first + read_blocks - 1)
        found = call(lambda: _receipts(node, first, last))
        for block in sorted({r.block for r in found}):
            kept, _ = one_per_hotkey([r for r in found if r.block == block])
            for r in kept:
                if (weekly.paid(contract, r) and weekly.day_of(r.time) == today
                        and identity(call(lambda: node.standing(r.hotkey, r.block))) == mine):
                    used += 1
    return used


def _receipts(node, start: int, end: int) -> list[PaidCommitment]:
    """node.paid_commitments, with a single node's CommitmentRemoved taken as its whole answer."""
    try:
        return node.paid_commitments(start, end)
    except CommitmentRemoved as removed:
        return removed.found
