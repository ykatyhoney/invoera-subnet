"""The pool's published records that a validator reads at a week's open (docs/pool-files.md).

The pool publishes, under its published/ folder, four kinds of file that cross from the pool to every validator:

  exam-W.json                 invoera-pool-exam/1       week W's exam sets: {format, week, list_sha256, sets}
  pool-confirm-W.json         invoera-pool-confirm/1    week W's confirmation sets, built from its closing block:
                                                        {format, week, network, netuid, list_sha256,
                                                        closing_block {number, hash}, sets}
  supersede-W.json            invoera-pool-supersede/1  a pool list replaced from week W on: {format,
                                                        old_list_sha256, new_list_sha256, from_week, reason (a code
                                                        of REASONS)}
  supersede-notice-W.json     invoera-pool-notice/1     where the owner's notice of that supersession landed on
                                                        chain: {format, block, extrinsic_index, event_index, remark}

They hold digests, labels, counts, chain positions and hashes, and one fixed reason code only: nothing of a world, a case or an
answer, and no free text.

Each file is one canonical JSON object (weekrecord.canonical: sorted keys, no spaces, ASCII, a final newline). Each
has a writer, which checks every field and returns the bytes, and a strict reader, which refuses bytes over the
file's cap before parsing, a repeated key, anything but the exact bytes the writer gives for the same content, and a
file of another week. The confirmation record also names the subnet's network and netuid, as the week files do, and
its reader refuses another subnet's: the week number is the same on every network, and that record is drawn from one
chain's closing block. The readers return plain dicts.

The contract names a superseding list with the sha-256 of its supersession record's bytes (record_sha256 in
pool_lists, invoera/contract.py). The owner's notice is SubtensorModule's subnet_owner_remark call, whose remark is
notice_remark(contract, W): "invoera-pool-lists/1 " and the sha-256 of the canonical bytes of the contract's
pool_lists value up to and including the entry from week W (pool_lists_sha256): the value as it stood when that entry
was added, so later entries leave it unchanged, and an earlier entry can never change without voiding the notice of
every later supersession. Checking a notice against the chain is the week's open; this module reads
files only.

Nothing here reads the chain, the clock or a setting, and nothing is unpickled.
"""
from __future__ import annotations

import hashlib
import re

from invoera.contract import WEEK_MAX, WorldContract, check_world, pool_lists_value
from invoera.weekfiles import _block, _for_subnet, _hex64, _int, _keys, _sets, _subnet
from invoera.safetext import safe_text
from invoera.weekrecord import RecordError, _bound, _need, _verified, _week, canonical

__all__ = ["EXAM_FORMAT", "CONFIRM_FORMAT", "SUPERSEDE_FORMAT", "NOTICE_FORMAT", "FILE_NAMES", "CAPS",
           "REMARK_PREFIX", "REASONS", "exam_bytes", "confirm_bytes", "supersede_bytes", "notice_bytes", "read_exam",
           "read_confirm", "read_supersede", "read_notice",
           "read_supersession", "pool_lists_sha256", "notice_remark", "RecordError"]

EXAM_FORMAT = "invoera-pool-exam/1"
CONFIRM_FORMAT = "invoera-pool-confirm/1"
SUPERSEDE_FORMAT = "invoera-pool-supersede/1"
NOTICE_FORMAT = "invoera-pool-notice/1"
# pool-confirm, not confirm: the validator's own week file is confirm-W.json (invoera-week-confirm/1), whose
# confirm_sha256 is the sha-256 of this file's bytes.
FILE_NAMES = {"exam": "exam-{week}.json", "confirm": "pool-confirm-{week}.json", "supersede": "supersede-{week}.json",
              "notice": "supersede-notice-{week}.json"}
CAPS = {"exam": 2 ** 16, "confirm": 2 ** 16, "supersede": 2 ** 12, "notice": 2 ** 10}   # the most bytes a reader
                                                                                         # parses
REMARK_PREFIX = "invoera-pool-lists/1 "
# Why a list is superseded, as a fixed code (the record is public, so it holds no text of the pool's):
REASONS = ("defect",     # a fault was found in the list or in sets built under it
           "exposure",   # sets or keys under the list may have been seen outside the pool
           "method")     # the generator's rules or recipe changed
CHAIN_INDEX_MAX = 2 ** 32 - 1          # a block number, an extrinsic's or an event's index: a u32 on chain
_REMARK = re.compile(re.escape(REMARK_PREFIX) + r"[0-9a-f]{64}")


# --- exam-W.json ---------------------------------------------------------------------------------------------------

_EXAM_KEYS = {"format", "week", "list_sha256", "sets"}


def exam_bytes(obj: dict) -> bytes:
    """exam-W.json: week W's exam sets as the pool released them. list_sha256: the pool list the sets were built
    from; sets: [{label, manifest_sha256, count}], at least one, sorted by label, each label once (a week with no
    exam has no file)."""
    _keys(obj, _EXAM_KEYS, "an exam record")
    _need(obj["format"] == EXAM_FORMAT, f"an exam record: format must be {EXAM_FORMAT}")
    _week(obj["week"])
    _need(_hex64(obj["list_sha256"]), "an exam record's list_sha256 must be a sha-256")
    _sets(obj["sets"], "an exam record's sets")
    _need(len(obj["sets"]) >= 1, "an exam record names at least one set")
    return canonical(obj)


# --- pool-confirm-W.json -------------------------------------------------------------------------------------------

_CONFIRM_KEYS = {"format", "week", "network", "netuid", "list_sha256", "closing_block", "sets"}


def confirm_bytes(obj: dict) -> bytes:
    """pool-confirm-W.json: week W's confirmation sets as the pool built them from the week's closing block.
    network and netuid: the subnet's, under the week files' rule (weekfiles._subnet); list_sha256: the pool list in
    force; closing_block: {number, hash} (0x and 64 hex digits) of the block whose
    hash the sets were drawn from; sets: [{label, manifest_sha256, count}], at least one, sorted by label, each label
    once. The validator's confirm-W.json names this file's sha-256 as confirm_sha256."""
    _keys(obj, _CONFIRM_KEYS, "a pool confirmation record")
    _need(obj["format"] == CONFIRM_FORMAT, f"a pool confirmation record: format must be {CONFIRM_FORMAT}")
    _week(obj["week"])
    _subnet(obj, "a pool confirmation record")
    _need(_hex64(obj["list_sha256"]), "a pool confirmation record's list_sha256 must be a sha-256")
    _block(obj["closing_block"], "a pool confirmation record's closing_block")
    _sets(obj["sets"], "a pool confirmation record's sets")
    _need(len(obj["sets"]) >= 1, "a pool confirmation record names at least one set")
    return canonical(obj)


# --- supersede-W.json ----------------------------------------------------------------------------------------------

_SUPERSEDE_KEYS = {"format", "old_list_sha256", "new_list_sha256", "from_week", "reason"}


def supersede_bytes(obj: dict) -> bytes:
    """supersede-W.json: the pool list old_list_sha256 is replaced by new_list_sha256 from week from_week on (W),
    for `reason`, one of REASONS."""
    _keys(obj, _SUPERSEDE_KEYS, "a supersession record")
    _need(obj["format"] == SUPERSEDE_FORMAT, f"a supersession record: format must be {SUPERSEDE_FORMAT}")
    _need(_hex64(obj["old_list_sha256"]) and _hex64(obj["new_list_sha256"]),
          "a supersession record's old_list_sha256 and new_list_sha256 must be sha-256")
    _need(obj["old_list_sha256"] != obj["new_list_sha256"], "a supersession record replaces a list by another")
    _need(_int(obj["from_week"], 0, WEEK_MAX), "a supersession record's from_week must be a week number")
    _need(type(obj["reason"]) is str and obj["reason"] in REASONS,
          f"a supersession record's reason must be one of {list(REASONS)}")
    return canonical(obj)


# --- supersede-notice-W.json ---------------------------------------------------------------------------------------

_NOTICE_KEYS = {"format", "block", "extrinsic_index", "event_index", "remark"}


def notice_bytes(obj: dict) -> bytes:
    """supersede-notice-W.json: the block, the extrinsic's index in it and the event's index in it of the owner's
    notice (subnet_owner_remark) for the supersession from week W, and its remark: REMARK_PREFIX and 64 lowercase hex
    digits.
    The week is the file's name only: the notice's remark names the contract's lists, not a week."""
    _keys(obj, _NOTICE_KEYS, "a notice record")
    _need(obj["format"] == NOTICE_FORMAT, f"a notice record: format must be {NOTICE_FORMAT}")
    _need(_int(obj["block"], 1, CHAIN_INDEX_MAX), "a notice record's block must be a block number from 1")
    _need(_int(obj["extrinsic_index"], 0, CHAIN_INDEX_MAX) and _int(obj["event_index"], 0, CHAIN_INDEX_MAX),
          "a notice record's extrinsic_index and event_index must be indexes from 0")
    _need(type(obj["remark"]) is str and _REMARK.fullmatch(obj["remark"]) is not None,
          f"a notice record's remark must be {REMARK_PREFIX!r} and 64 lowercase hex digits")
    return canonical(obj)


# --- the readers ---------------------------------------------------------------------------------------------------

_WRITERS = {"exam": exam_bytes, "confirm": confirm_bytes, "supersede": supersede_bytes, "notice": notice_bytes}


def _read(kind: str, data: bytes) -> dict:
    _need(type(data) is bytes, "a pool record is read from bytes")
    _need(len(data) <= CAPS[kind], f"a pool {kind} record is at most {CAPS[kind]} bytes")
    return _verified(data, _WRITERS[kind])


def read_exam(data: bytes, *, week: int) -> dict:
    """exam-W.json's content, verified, and refused unless it is week `week`'s."""
    return _bound(_read("exam", data), "exam record", week=_week(week))


def read_confirm(data: bytes, *, week: int, network: str, netuid: int) -> dict:
    """pool-confirm-W.json's content, verified, and refused unless it is week `week`'s of that network and netuid
    (contract.subnet()'s, as for the week files: the week number is the same on every network)."""
    subnet = _for_subnet(network, netuid, "a pool confirmation record")
    return _bound(_read("confirm", data), "pool confirmation record", week=_week(week), **subnet)


def read_supersede(data: bytes, *, from_week: int) -> dict:
    """supersede-W.json's content, verified, and refused unless it supersedes from week `from_week`."""
    return _bound(_read("supersede", data), "supersession record", from_week=_week(from_week))


def read_notice(data: bytes) -> dict:
    """supersede-notice-W.json's content, verified. Which week it is for is its file's name; what it proves is read
    from the chain at its block (the week's open)."""
    return _read("notice", data)


def read_supersession(data: bytes, contract: WorldContract, from_week: int) -> dict:
    """supersede-W.json's content for the contract's entry from week from_week, which must supersede a list: refused
    unless the bytes are the record the entry names (their sha-256 is its record_sha256), for that from_week, and
    replace the list the entry supersedes by the entry's own list. The one rule for every reader of a supersession."""
    check_world(contract)
    entry = _entry(contract, from_week)
    _need(entry.supersedes is not None, f"the pool list from week {from_week} supersedes nothing")
    _need(type(data) is bytes, "a pool record is read from bytes")
    _need(hashlib.sha256(data).hexdigest() == entry.supersedes.record_sha256,
          f"supersede-{from_week}.json is not the record the contract names")
    record = read_supersede(data, from_week=from_week)
    _need((record["old_list_sha256"], record["new_list_sha256"]) == (entry.supersedes.list_sha256, entry.list_sha256),
          f"supersede-{from_week}.json replaces other lists than the contract's entry")
    return record


# --- the contract's lists, as the notice names them ----------------------------------------------------------------

def _entry(contract: WorldContract, from_week):
    entry = next((e for e in contract.pool_lists or () if type(from_week) is int and e.from_week == from_week), None)
    if entry is None:
        raise RecordError(f"the contract names no pool list from week {safe_text(from_week, 20)}")
    return entry


def pool_lists_sha256(contract: WorldContract, from_week: int | None = None) -> str:
    """The sha-256 of the canonical bytes (weekrecord.canonical, final newline included) of the contract's
    pool_lists value as its file holds it: the whole value, or with from_week its prefix that ends at the entry of
    that from_week. Refused for a contract without pool lists, or a from_week no entry has."""
    check_world(contract)
    value = pool_lists_value(contract)
    if value is None:
        raise RecordError("the contract names no pool lists")
    if from_week is not None:
        value = value[:contract.pool_lists.index(_entry(contract, from_week)) + 1]
    return hashlib.sha256(canonical(value)).hexdigest()


def notice_remark(contract: WorldContract, from_week: int) -> str:
    """The remark of the owner's notice for the contract's entry from week from_week, which must supersede a list:
    REMARK_PREFIX and the sha-256 of pool_lists up to and including that entry (85 ASCII bytes, within the call's
    256). The notice names the value as it stood when the entry was added, so later entries never change it, and an
    earlier entry can never change without voiding the notice of every later supersession."""
    check_world(contract)
    entry = _entry(contract, from_week)
    if entry.supersedes is None:
        raise RecordError(f"the pool list from week {from_week} supersedes nothing: it has no notice")
    return REMARK_PREFIX + pool_lists_sha256(contract, from_week)
