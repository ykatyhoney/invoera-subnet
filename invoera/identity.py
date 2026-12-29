"""A miner's identity: one registration on the subnet, written as one fixed text.

A miner is the uid slot it holds and the block that uid was registered at (BlockAtRegistration), read at a pack's
receipt block from the hotkey's standing there (invoera.chain.Standing) and never read again later. A hotkey swap
moves the uid to the new hotkey and keeps its registration block, so it keeps the miner; any new registration, of a
new hotkey or of one used before, is a new miner. The copy check, the daily limit and the champions compare miners
only through this text. Two miners never share it at a block's end: a registration writes the block it is made in,
and a neuron replaced in that same block holds no uid at its end. Only a trim of the subnet's uids moves a
registration to another uid, which the receipts scan stops at (invoera.weekreceipts).

This module imports nothing of the chain or the network, so the modules that compare identities need neither.
"""
from __future__ import annotations

import re

__all__ = ["UID_MAX", "identity", "is_identity"]

UID_MAX = 65_535                      # a uid is a u16 on the chain
_IDENTITY = re.compile(r"(0|[1-9][0-9]{0,4})@(0|[1-9][0-9]{0,19})")


def identity(standing) -> str | None:
    """The miner a hotkey's standing at a block belongs to (an invoera.chain.Standing, or anything with its `uid` and
    `registered`), as the text "<uid>@<registration block>", both in decimal without leading zeros; None when the
    hotkey held no uid there. It holds an "@", which no SS58 address does (base58 has no such character), so it is
    never taken for a hotkey, and each (uid, block) has exactly one text."""
    if standing.uid is None:
        return None
    return f"{standing.uid}@{standing.registered}"


def is_identity(x) -> bool:
    """Whether x is a miner's identity text exactly as identity() writes it."""
    found = _IDENTITY.fullmatch(x) if type(x) is str else None
    return found is not None and int(found[1]) <= UID_MAX and int(found[2]) < 2 ** 64
