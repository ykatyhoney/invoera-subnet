"""The listed architectures: the contract's arch pairs checked against our code, and a pack loaded into its model.

The contract lists architectures as [id, spec sha-256] pairs (1 to MAX_LISTED, no id twice). Each id must be one this
code implements and its hash must be that module's SPEC_SHA256: a pair that is not is refused when the validator
starts (ValueError, ours), never when a pack is read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from invoera.arch import gbt, seq
from invoera.arch.pack import Pack, PackError, load_pack

MODULES = {gbt.ID: gbt, seq.ID: seq}
MAX_LISTED = 8
_HEX64 = re.compile(r"[0-9a-f]{64}")

__all__ = ["MAX_LISTED", "MODULES", "Loaded", "check_listed", "load"]


def check_listed(pairs) -> dict:
    """{id: module} for the contract's arch pairs, or ValueError."""
    if type(pairs) is not list or not 1 <= len(pairs) <= MAX_LISTED:
        raise ValueError(f"arch must list 1 to {MAX_LISTED} [id, spec sha-256] pairs")
    out = {}
    for pair in pairs:
        if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not str \
                or not _HEX64.fullmatch(pair[1]):
            raise ValueError("an arch entry must be [id, spec sha-256 in lower-case hex]")
        aid, sha = pair
        if aid in out:
            raise ValueError("an architecture listed twice")
        if aid not in MODULES:
            raise ValueError("the contract lists an architecture this code does not implement")
        if MODULES[aid].SPEC_SHA256 != sha:
            raise ValueError("the contract's spec hash differs from this code's for a listed architecture")
        out[aid] = MODULES[aid]
    return out


@dataclass(frozen=True)
class Loaded:
    pack: Pack
    module: object          # gbt or seq
    model: object           # its Model


def load(folder, *, digest: str, max_bytes: int, max_params: int, listed: dict) -> Loaded:
    """The pack in folder, read (invoera.arch.pack) and built into its architecture's model, or PackError.

    digest is the pack digest the receipt names (the commitment's). The digest of the bytes actually read is compared
    with it after invoera.arch.pack's checks (header, layout, values) and before the model is built: a file changed in
    place while it was read, or any other file, is refused here ("read")."""
    if type(digest) is not str or not _HEX64.fullmatch(digest):
        raise RuntimeError("the receipt's pack digest must be 64 lower-case hex digits")
    pack = load_pack(folder, max_bytes=max_bytes, max_params=max_params,
                     archs={aid: m.layout for aid, m in listed.items()})
    if pack.digest != digest:
        raise PackError("read", "the bytes read are not the pack the receipt names")
    module = listed[pack.arch]
    return Loaded(pack, module, module.build(pack.tensors))
