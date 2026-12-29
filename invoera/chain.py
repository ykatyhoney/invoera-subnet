"""What the miner and validator need from the chain, behind one small interface.

BittensorChain talks to a real network through the bittensor 11 SDK; FakeChain keeps the same
state in a JSON file, for tests and dry runs without a chain.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from . import VERSION_KEY, status as statuses
from .identity import identity, is_identity  # noqa: F401 - the miner a standing makes, beside Standing

log = logging.getLogger(__name__)
BLOCK_SECONDS = 12  # the chain's target block time: only used to guess where to start a search


@dataclass(frozen=True)
class Neuron:
    uid: int
    hotkey: str
    stake: float
    validator_permit: bool
    registered_block: int
    coldkey: str | None = None  # the coldkey that owns the hotkey (on chain: the first to register it)
    last_update: int = 0        # the block of its last weights (on a commit-reveal subnet: of its last commit)


@dataclass(frozen=True)
class Commitment:
    hotkey: str
    data: str
    block: int  # block of the hotkey's latest commitment; every new commitment resets it


@dataclass(frozen=True)
class PaidCommitment:
    """A commitment on the subnet and a gamma spend on the subnet made in one transaction by the same hotkey, as the
    chain's events record them: one Commitments.Commitment and one SubtensorModule.GammaSpent with the same extrinsic
    index. A transaction holds both only if both succeeded; the miner signs them as one atomic batch."""
    block: int
    event: int        # the place of its Commitment event among its block's events: with the block, its place in chain order
    time: int         # unix seconds of its block
    hotkey: str       # the hotkey that committed and spent
    service: str      # the hotkey of the service the gamma was spent at
    gamma: int        # what it spent, in units of 10^-9 gamma
    data: str | None  # its text; None if that cannot be read (not one text field, or replaced later in the same block)
    removed: str | None = None   # why its hotkey holds a uid at the block's end with no commitment of that block
    #                              stored: "missing", "block <n>" (one of an earlier block) or "dissolved" (the subnet
    #                              is gone); data is None then. Only a checked pair returns one (CheckedChain)


@dataclass(frozen=True)
class Standing:
    """A hotkey on the subnet as stored at one block: the registration it holds then, if any.

    A miner is one registration: the uid slot and the block that uid was registered at (identity). A hotkey swap
    moves the uid to the new hotkey and keeps its registration block (subtensor 601, 26b0fa553:
    swap/swap_hotkey.rs 1150-1156; BlockAtRegistration is keyed by uid and the swap does not write it), so it keeps
    the miner; any new registration, of a new hotkey or of one used before, is a new miner."""
    uid: int | None = None            # Uids(netuid, hotkey); None when it held no uid
    registered: int | None = None     # BlockAtRegistration(netuid, uid): the block its uid was last registered at


@dataclass(frozen=True)
class Life:
    """A uid as stored at one block: the hotkey that holds it and the block it was last registered at. A pack's
    receipt keeps its uid's registration block; the pack counts while that registration lives."""
    hotkey: str
    registered: int


@dataclass(frozen=True)
class OwnerRemark:
    """A SubtensorModule.SubnetOwnerRemark event { netuid, owner, remark }: what the subnet_owner_remark call leaves,
    with the remark's full bytes. On subtensor v601 (26b0fa553) only that call emits it
    (pallets/subtensor/src/macros/dispatches.rs:3516-3535), and only after SubnetOwner[netuid] == signer
    (utils/misc.rs:38-70, the owner check at 43-47), with owner = the signer (misc.rs:64-68, macros/events.rs:1190-1198):
    the event alone shows who owned the subnet at its block. block, extrinsic_index and event_index say where it is:
    the block, its extrinsic's index in the block, its index among the block's events. pallet and name are the
    decoded event's own (a reader takes no other event for one)."""
    block: int
    extrinsic_index: int
    event_index: int
    netuid: int
    owner: str        # the owner coldkey that made it (the full account, SS58; a multisig's derived account)
    remark: bytes
    pallet: str = "SubtensorModule"
    name: str = "SubnetOwnerRemark"


def _key(key):
    """A query_map key as one value: the SDK may give a map's last key alone or in a tuple."""
    key = key[0] if isinstance(key, (tuple, list)) and len(key) == 1 else key
    return getattr(key, "value", key)


def _account(value) -> str | None:
    """An account read from storage, as its SS58 text; None for none."""
    value = getattr(value, "value", value)
    return None if value is None else str(value)


def _registration(value, block: int) -> int:
    """A BlockAtRegistration value read at `block`: a block number at or before it, or the read is refused."""
    value = getattr(value, "value", value)
    if type(value) is bool or not isinstance(value, int) or not 0 <= value <= block:
        raise ValueError(f"block {block}: a registration block of {value!r} cannot be")
    return value


def raw_fields(info) -> list[bytes] | None:
    """The raw fields of a commitment's info as the SDK decodes it ({"fields": [{"Raw<n>": "0x..."}]}), or None if
    any field is of another kind."""
    found = []
    for field in (info or {}).get("fields") or []:
        if not isinstance(field, dict) or len(field) != 1:
            return None
        (kind, value), = field.items()
        if not kind.startswith("Raw"):
            return None
        if isinstance(value, str):
            try:
                value = bytes.fromhex(value[2:] if value.startswith("0x") else value)
            except ValueError:
                return None
        elif isinstance(value, (list, tuple)):
            value = bytes(value)
        if not isinstance(value, bytes) or len(value) > 128:
            return None
        found.append(value)
    return found


def stored_text(stored, block: int) -> str | None:
    """The text of a commitment as stored at `block` (a Registration, as the SDK decodes it), if it was written in that
    block and is one text field; else None."""
    if not isinstance(stored, dict) or stored.get("block") != block:
        return None
    fields = raw_fields(stored.get("info"))
    if not fields or len(fields) != 1:
        return None
    try:
        return fields[0].decode("utf-8")
    except UnicodeDecodeError:
        return None


def extrinsic_of(event) -> int | None:
    """The index of the extrinsic an event of System.Events belongs to, or None (block initialisation or
    finalisation, or a shape not known)."""
    phase = event.get("phase")
    index = event.get("extrinsic_idx") if phase == "ApplyExtrinsic" else (
        phase.get("ApplyExtrinsic") if isinstance(phase, dict) else None)
    return index if type(index) is int else None


class EventsUnreadable(RuntimeError):
    """A block's System.Events cannot be trusted: read again later or on another node, never as a block without
    events."""


class CommitmentRemoved(EventsUnreadable):
    """One node's answer that a hotkey holding a uid at the end of a block it committed in has no commitment of that
    block stored (BittensorChain.paid_commitments). One node alone never decides it: read alone, it is a block not
    read, as any EventsUnreadable. `found` is that node's whole answer, each such receipt with data None and its
    `removed` reason; CheckedChain takes it only when the second node gives the same."""

    def __init__(self, message: str, found: list):
        super().__init__(message)
        self.found = found


class SubnetDissolved(RuntimeError):
    """Both nodes of a checked pair agree that the subnet no longer exists at a block that holds one of its
    submissions: the week cannot be read on, and that is ours to handle, never a miner's receipt refused."""


def sealed(events) -> bool:
    """Whether a block's System.Events (as the SDK decodes it) can be trusted as that block's whole list: it is a
    non-empty list holding System.ExtrinsicSuccess of extrinsic 0, the timestamp inherent's, which every block from 1
    on carries (subtensor 601, 26b0fa553: vendor/polkadot-sdk/substrate/frame/timestamp/src/lib.rs 229-230; every
    applied extrinsic deposits ExtrinsicSuccess or ExtrinsicFailed, frame/executive/src/lib.rs 839). System.Events is
    a ValueQuery (frame/system/src/lib.rs 1055-1060), so the SDK decodes a node's null for it as an empty list: an
    empty list is a faulty or lying node's answer, never a block without events."""
    if not isinstance(events, list) or not events:
        return False
    for record in events:
        record = record.value if hasattr(record, "value") else record
        event = record.get("event", record) if isinstance(record, dict) else None
        kind = (event.get("module_id"), event.get("event_id")) if isinstance(event, dict) else None
        if kind == ("System", "ExtrinsicSuccess") and extrinsic_of(record) == 0:
            return True
    return False


def paid_in(events: list, netuid: int) -> list[tuple[int, str, str, int, bool]]:
    """The submissions of `netuid` among one block's events, in chain order, as (place, hotkey, service, gamma, last):
    each extrinsic that holds exactly one Commitment of the subnet and exactly one GammaSpent of the subnet, by the same
    hotkey. `place` is the Commitment's place among the events, and `last` whether it is that hotkey's last Commitment
    of the subnet in the block, whose text is the one stored at the block's end.

    Not a submission: a spend alone, a commitment alone, the two in different transactions, a spend by one hotkey with
    a commitment by another, and a transaction with two commitments of the subnet, whatever it spent."""
    commits: dict[int, list] = {}
    spends: dict[int, list] = {}
    last: dict[str, int] = {}
    for place, record in enumerate(events):
        record = record.value if hasattr(record, "value") else record
        # The SDK decodes a record as {"phase", "extrinsic_idx", "event": {"module_id", "event_id", "attributes"}};
        # a record with the event's fields at its top level is read the same way.
        event = record.get("event", record) if isinstance(record, dict) else None
        attributes = event.get("attributes") if isinstance(event, dict) else None
        if not isinstance(attributes, dict) or attributes.get("netuid") != netuid:
            continue
        kind, index = (event.get("module_id"), event.get("event_id")), extrinsic_of(record)
        if kind == ("Commitments", "Commitment"):
            last[attributes.get("who")] = place
            if index is not None:
                commits.setdefault(index, []).append((place, attributes.get("who")))
        elif kind == ("SubtensorModule", "GammaSpent") and index is not None:
            spends.setdefault(index, []).append((attributes.get("hotkey"), attributes.get("service"),
                                                 attributes.get("amount")))
    found = []
    for index, committed in commits.items():
        paid = spends.get(index, [])
        if len(committed) != 1 or len(paid) != 1:
            continue
        (place, hotkey), (spender, service, amount) = committed[0], paid[0]
        if spender != hotkey or not isinstance(hotkey, str) or not isinstance(service, str) or type(amount) is not int:
            continue
        found.append((place, hotkey, service, amount, last[hotkey] == place))
    return sorted(found)


@dataclass(frozen=True)
class Gate:
    """What the chain says before a weight row is sent, read at one block: `uid` this hotkey's (None: none); `block`;
    `commit_reveal`; `rate_limit` and `last_update` (blocks); `permit`; `version_key`; `balance` (rao) of the account
    that sends the row (the weight delegate); `min_weights` (MinAllowedWeights) and `n` (SubnetworkN), the row-length
    rule's two values; `unregistered` the uids asked about that hold no hotkey at that block; `delegate` whether this
    hotkey names the sending account its weight delegate for mechanism 0; `delegate_pending` whether a change of
    this hotkey's weight delegates is pending (a purge or a move); `owner_uid` the subnet owner hotkey's uid
    (None: none); `consensus` the subnet's epoch consensus, "Yuma" or "Null"; `mechanisms` MechanismCountCurrent.
    The release-601 runtime has no working max-weight limit (a constant u16::MAX), so none is read."""
    uid: int | None
    block: int
    commit_reveal: bool
    rate_limit: int
    last_update: int
    permit: bool
    version_key: int
    balance: int
    min_weights: int
    n: int
    unregistered: tuple
    delegate: bool
    delegate_pending: bool
    owner_uid: int | None
    consensus: str
    mechanisms: int


@dataclass(frozen=True)
class Sent:
    """What became of a row given to the sender: `kind` unsent (the sender's own read of the chain refused it first;
    `error` the setting code, invoera/weekweights.py), refused (when submitted; `code` the pool's custom code when it
    has one, `error` its name), lost (never included, or no answer), or included (at `block`; `error` the dispatch
    error's name when the row was not set, else None)."""
    kind: str
    code: int | None = None
    block: int | None = None
    error: str | None = None


class Chain(Protocol):
    hotkey: str  # ss58 address of this wallet's hotkey

    def block(self) -> int: ...
    def neurons(self) -> list[Neuron]: ...
    def commitments(self) -> list[Commitment]: ...
    def owner_uid(self) -> int | None: ...
    def owner_uids(self) -> set[int]: ...                       # the owner hotkey's uid and those on the owner's coldkey
    def weight_row(self, uid: int) -> dict[int, int]: ...      # that uid's weights as the chain stores them (u16)
    def commit(self, data: str) -> None: ...
    def can_set_weights(self) -> bool: ...
    def set_weights(self, weights: dict[int, float]) -> None: ...
    # A settled week's row (invoera/weekweights.py): the chain's values read before sending, and the row itself, sent
    # as exact 16-bit values with this release's VERSION_KEY, once the chain's version key is found not above it.
    def owner_coldkey(self) -> str | None: ...                  # the subnet owner's coldkey
    def weights_gate(self, uids: tuple = ()) -> Gate: ...       # read at one block; `uids` checked for a hotkey
    def send_row(self, row: dict[int, int]) -> Sent: ...        # checked again and sent by the weight delegate
    def sign_status(self, body: dict) -> str: ...               # the hotkey's signature of a status heartbeat
    # The chain's clock: weeks follow the blocks' timestamps.
    def time(self) -> int: ...                                  # unix seconds of the latest block
    def timestamp(self, block: int) -> int: ...                 # unix seconds of that block
    def block_at(self, timestamp: int) -> int: ...              # the last block at or before that time
    def finalized(self) -> int: ...                             # the newest finalized block
    def block_hash(self, block: int) -> str: ...                # that block's hash, 0x and hex
    # The weekly contract: a submission is a commitment and a gamma spend in one transaction, read from its events.
    def paid_commitments(self, start: int, end: int) -> list[PaidCommitment]: ...   # in blocks start..end
    def owner_remarks(self, start: int, end: int) -> list[OwnerRemark]: ...   # in blocks start..end, every subnet's
                                                                              # (FakeChain only so far)
    def standing(self, hotkey: str, block: int) -> Standing: ...    # its uid and registration, at `block`
    def lives(self, block: int) -> dict[int, Life]: ...             # every uid that holds a hotkey, at `block`
    def uid_count(self, block: int) -> int: ...                     # SubnetworkN: the uids in use, at `block`
    def commit_gamma(self, data: str, service: str, amount: int) -> None: ...      # signed by the hotkey, fee-free


POOL_CODES = {"RateLimitExceeded": 6, "StakeAmountTooLow": 1, "HotKeyNotRegisteredInSubNet": 19,
              "InvalidRealAccount": 22, "BadRequest": 255}   # the SDK's names of the pool's custom codes we may meet
LOST = ("Usurped", "Retracted", "FinalityTimeout", "Dropped")   # watch statuses: never included, not refused


def sent_from(result) -> Sent:
    """A Sent from the SDK's ExtrinsicResult (bittensor 11.3): included when it names its block (extrinsic_id
    "block-index"), with the dispatch error's name when it failed; else lost for a watch status or when no error is
    named (the SDK may stop waiting while the row is still in the pool: it is read back at the next setting), else
    refused."""
    extrinsic = getattr(result, "extrinsic_id", None)
    block = None
    if isinstance(extrinsic, str) and extrinsic.split("-")[0].isdigit():
        block = int(extrinsic.split("-")[0])
    name = getattr(getattr(result, "error", None), "name", None)
    name = name if isinstance(name, str) and name else None
    if getattr(result, "success", False) is True:
        return Sent("included", None, block, None) if block is not None else Sent("lost")
    if block is not None:
        return Sent("included", None, block, name or "unknown")
    if name is None or name in LOST:
        return Sent("lost", None, None, name)
    return Sent("refused", POOL_CODES.get(name), None, name)


class BittensorChain:
    """One subnet on a Bittensor network, reached through `endpoint` (a ws:// node) if given, else through the
    network's default endpoint. The SDK runs on Linux and macOS only (no Windows build)."""


    def __init__(self, network: str, netuid: int, wallet_name: str | None, wallet_hotkey: str | None,
                 wallet_path: str | None, endpoint: str | None = None, hotkey_address: str | None = None,
                 delegate_name: str | None = None):
        """With `hotkey_address` and no wallet name the chain is read-only: it knows whose view it reads (the
        validator's own uid, its rate limit) but holds no key, and commit and set_weights refuse. A validator
        started with --signer runs so, and the key stays with the signer process (invoera/signer.py).
        `delegate_name` names the wallet (under `wallet_path`) whose coldkey is this hotkey's mechanism weight
        delegate: a settled week's row is sent by it (send_row), and without it send_row refuses."""
        import bittensor as bt

        self.bt, self.network, self.netuid = bt, endpoint or network, netuid
        self.network_name = network       # the network's name (finney, test, local), as a contract names it
        self._metagraph, self._fetched = None, 0.0
        self.delegate = None if delegate_name is None else bt.Wallet(name=delegate_name, path=wallet_path)
        if wallet_name is None:
            if not hotkey_address:
                raise ValueError("a read-only chain needs the hotkey's address")
            self.wallet, self.hotkey = None, hotkey_address
            return
        self.wallet = bt.Wallet(name=wallet_name, hotkey=wallet_hotkey, path=wallet_path)
        try:
            self.hotkey = self.wallet.hotkeypub.ss58_address
        except FileNotFoundError:  # older wallets have no public hotkey file; the SDK falls back the same way
            self.hotkey = self.wallet.hotkey.ss58_address

    def _call(self, work):
        """Run `await work(client)` on a fresh connection; a validator pass makes only a few calls."""
        async def run():
            async with self.bt.Subtensor(self.network) as client:
                return await work(client)
        return asyncio.run(run())

    def metagraph(self):
        """The subnet's neurons and commitments, read at one block; reused for a few seconds."""
        if self._metagraph is None or time.monotonic() - self._fetched > 10:
            metagraph = self._call(lambda client: client.subnets.metagraph(self.netuid))
            if metagraph is None:
                raise RuntimeError(f"subnet {self.netuid} does not exist on {self.network}")
            self._metagraph, self._fetched = metagraph, time.monotonic()
        return self._metagraph

    def block(self) -> int:
        return self._call(lambda client: client.block())

    def neurons(self) -> list[Neuron]:
        return [Neuron(n.uid, n.hotkey, float(n.total_stake.amount), bool(n.validator_permit), n.block_at_registration,
                       n.coldkey, int(n.last_update or 0)) for n in self.metagraph().neurons]

    def weight_row(self, uid: int) -> dict[int, int]:
        """The weights of `uid` as the chain stores them (mechanism 0): target uid -> u16 value. Only their proportions
        count: under Yuma the chain scales them so the largest is 65535, under Null it keeps them as sent. On a
        commit-reveal subnet, the last revealed ones."""
        row = self._call(lambda client: client.query(("SubtensorModule", "Weights"), [self.netuid, uid]))
        return {int(target): int(value) for target, value in row or []}

    def commitments(self) -> list[Commitment]:
        return [Commitment(n.hotkey, n.commitment.data, n.commitment.block)
                for n in self.metagraph().neurons if n.commitment is not None]

    def owner_uid(self) -> int | None:
        metagraph = self.metagraph()
        owner = metagraph.by_hotkey(metagraph.owner_hotkey)
        return owner.uid if owner is not None else None

    def owner_coldkey(self) -> str | None:
        return self.metagraph().owner_coldkey

    def owner_uids(self) -> set[int]:
        """The uids the chain counts as the subnet owner's: the owner hotkey's, and every uid whose hotkey belongs to
        the owner's coldkey."""
        metagraph = self.metagraph()
        return {n.uid for n in metagraph.neurons
                if n.hotkey == metagraph.owner_hotkey or n.coldkey == metagraph.owner_coldkey}

    def time(self) -> int:
        return int(self._call(lambda client: client.timestamp()).timestamp())

    def timestamp(self, block: int) -> int:
        return int(self._call(lambda client: client.timestamp(block)).timestamp())

    def block_at(self, timestamp: int) -> int:
        """The last block whose timestamp is at or before `timestamp`; the latest block if that time is still ahead.

        Found by bisection on block timestamps, starting from a guess at BLOCK_SECONDS per block, on one connection.
        """
        async def search(client):
            seen: dict = {}

            async def stamp(block: int) -> float:
                if block not in seen:
                    seen[block] = (await client.timestamp(block)).timestamp()
                return seen[block]

            high = await client.block()
            if await stamp(high) <= timestamp:
                return high
            low = max(1, high - int((await stamp(high) - timestamp) // BLOCK_SECONDS) - 1)
            step = 16
            while low > 1 and await stamp(low) > timestamp:  # blocks can be slower than the target, never faster
                high, low, step = low, max(1, low - step), step * 2
            if await stamp(low) > timestamp:
                raise RuntimeError(f"no block of {self.network} is as old as timestamp {timestamp}")
            while high - low > 1:  # stamp(low) <= timestamp < stamp(high)
                middle = (low + high) // 2
                if await stamp(middle) <= timestamp:
                    low = middle
                else:
                    high = middle
            return low
        return self._call(search)

    def finalized(self) -> int:
        return self._call(lambda client: client.finalized_block())

    def block_hash(self, block: int) -> str:
        info = self._call(lambda client: client.block_info(block))
        if info is None or not info.hash:
            raise RuntimeError(f"{self.network} has no block {block} yet")
        return str(info.hash)

    def _signing(self) -> None:
        if self.wallet is None:
            raise RuntimeError("this chain is read-only: commitments and weights go through the signer")

    def commit(self, data: str) -> None:
        self._signing()
        payload = data.encode()
        call = self.bt.calls.Commitments.set_commitment(netuid=self.netuid,
                                                        info={"fields": [{f"Raw{len(payload)}": payload}]})
        # Commitments are signed by the hotkey; the SDK's default signer is the coldkey.
        result = self._call(lambda client: client.submit_call(call, self.wallet, signer="hotkey",
                                                              wait_for_finalization=False))
        result.raise_for_failure()

    def paid_commitments(self, start: int, end: int) -> list[PaidCommitment]:
        """The submissions of this subnet in blocks `start` to `end`, in chain order, from their events (paid_in), each
        with its text as stored at its block. A later commitment of the same hotkey replaces the stored one, so only
        events see them all; reading past blocks needs a node that keeps their state, as an archive node does. A
        block from 1 on whose events are not sealed() raises EventsUnreadable: it is never read as empty.

        A hotkey's last Commitment event in a block usually means its CommitmentOf at that block holds a Registration
        written in that block: set_commitment stores it, stamped with the current block, and deposits the event in one
        call (subtensor 601, 26b0fa553: pallets/commitments/src/lib.rs 555-593). Text is None for such a Registration
        whose info is not one UTF-8 text field (a timelock field, say), for a hotkey without a uid at that block (it
        lost it later in the block: a deregistration, or a swap, which leaves CommitmentOf on the old hotkey; its
        standing refuses the receipt "before-registration" whatever its text), and for a commitment that is not its
        hotkey's last in the block.

        The chain itself can also take the commitment away in its own block while the hotkey holds a uid at the
        block's end: another registration in the block prunes the hotkey, and purge_neuron takes its CommitmentOf
        (pallets/subtensor/src/subnets/uids.rs 86-121, the purge at 121; pallets/commitments/src/lib.rs 1659-1670),
        then its own coldkey registers it again in the same block, which nothing forbids
        (pallets/subtensor/src/subnets/registration.rs 231-261). So none stored, while Uids holds the hotkey, is the
        chain's truth when the nodes agree: the miner's doing, never a stop. Such a receipt has data None and
        `removed` "missing"; one of an earlier block stored has "block <n>"; and when NetworksAdded no longer holds
        the subnet there (a dissolved subnet: subnets/dissolution.rs 189, 978-986) it has "dissolved". One node
        alone never decides it: the node's whole answer is raised as CommitmentRemoved, which CheckedChain takes
        only when the second node gives the same, and which anyone else reads as EventsUnreadable. A stored block
        later than the block read, or a value of another shape, cannot be that block's state (the stamp is the
        writing block, and a timelock reveal keeps it: lib.rs 1365-1383): EventsUnreadable, read again or on
        another node."""
        async def read(client):
            found, removed = [], None
            for block in range(start, end + 1):
                events = await client.query(("System", "Events"), None, block=block)
                if block >= 1 and not sealed(events):
                    raise EventsUnreadable(f"block {block}: its events are missing or hold no timestamp inherent")
                paid = paid_in(events or [], self.netuid)
                if not paid:
                    continue
                stamp = int((await client.timestamp(block)).timestamp())
                for place, hotkey, service, gamma, last in paid:
                    text, why = None, None
                    if last:
                        stored = await client.query(("Commitments", "CommitmentOf"), [self.netuid, hotkey],
                                                    block=block)
                        stored = getattr(stored, "value", stored)
                        if isinstance(stored, dict) and stored.get("block") == block:
                            text = stored_text(stored, block)
                        elif await client.query(("SubtensorModule", "Uids"), [self.netuid, hotkey],
                                                block=block) is not None:
                            why = await self._removed(client, stored, block)
                    removed = block if removed is None and why is not None else removed
                    found.append(PaidCommitment(block, place, stamp, hotkey, service, gamma, text, why))
            if removed is not None:
                raise CommitmentRemoved(f"block {removed}: a hotkey with a uid committed in it, and the commitment "
                                        "stored for it there is missing or of another block", found)
            return found
        return self._call(read)

    async def _removed(self, client, stored, block: int) -> str:
        """Why a hotkey with a uid at `block` that committed in it has no commitment of that block stored (`stored`,
        unwrapped): paid_commitments. Anything that cannot be that block's state raises EventsUnreadable."""
        at = stored.get("block") if isinstance(stored, dict) else None
        if not (stored is None or (type(at) is int and 0 <= at < block)):
            raise EventsUnreadable(f"block {block}: a hotkey with a uid committed in it, and the commitment stored "
                                   "for it there is of a block or shape that cannot be")
        added = await client.query(("SubtensorModule", "NetworksAdded"), [self.netuid], block=block)
        added = getattr(added, "value", added)
        if type(added) is not bool:
            raise EventsUnreadable(f"block {block}: whether the subnet exists there has a shape this release does "
                                   "not know")
        return "dissolved" if not added else "missing" if stored is None else f"block {at}"

    def standing(self, hotkey: str, block: int) -> Standing:
        """`hotkey` on the subnet as stored at `block` (Standing): two storage reads at that block (subtensor 601,
        26b0fa553): Uids(netuid, hotkey) -> uid (pallets/subtensor/src/lib.rs 3543-3546), then
        BlockAtRegistration(netuid, uid) (lib.rs 3636-3647). Uids and BlockAtRegistration are written together by
        append_neuron and replace_neuron (subnets/uids.rs 226-227 and 146-147) with the block of the registering
        extrinsic (subnets/registration.rs 236-252); a hotkey swap moves the uid and keeps its block. Reading a past
        block needs a node that keeps its state, as an archive node does."""
        async def read(client):
            uid = await client.query(("SubtensorModule", "Uids"), [self.netuid, hotkey], block=block)
            if uid is None:
                return Standing()
            at = await client.query(("SubtensorModule", "BlockAtRegistration"), [self.netuid, int(uid)], block=block)
            return Standing(int(uid), _registration(at, block))
        return self._call(read)

    def lives(self, block: int) -> dict[int, Life]:
        """{uid: Life} of every uid that holds a hotkey on the subnet at `block`: Keys and BlockAtRegistration listed
        at that block (lib.rs 3547-3558, 3636-3647). Keys is a ValueQuery map (a missing uid reads as a default
        account), so the uids are the map's keys, as the weights gate lists them."""
        async def read(client):
            keys = {int(_key(key)): _account(value) for key, value in
                    await client.query_map(("SubtensorModule", "Keys"), [self.netuid], block=block) or []}
            blocks = {int(_key(key)): value for key, value in
                      await client.query_map(("SubtensorModule", "BlockAtRegistration"), [self.netuid],
                                             block=block) or []}
            return {uid: Life(hotkey, _registration(blocks.get(uid, 0), block)) for uid, hotkey in sorted(keys.items())}
        return self._call(read)

    def uid_count(self, block: int) -> int:
        """SubnetworkN(netuid) as stored at `block`: the number of uids in use (subtensor 601, 26b0fa553). A
        registration adds one (append_neuron) or replaces one (replace_neuron, the same count); only a trim of the
        subnet's uids (sudo_trim_to_max_allowed_uids, sudo_trim_null_uids_batch: owner or root) or its dissolution
        lowers it."""
        async def read(client):
            value = await client.query(("SubtensorModule", "SubnetworkN"), [self.netuid], block=block)
            value = getattr(value, "value", value)
            if type(value) is not int or value < 0:
                raise ValueError(f"block {block}: a uid count of {value!r} cannot be")
            return value
        return self._call(read)

    def commit_gamma(self, data: str, service: str, amount: int) -> None:
        """Commit `data` for this wallet's hotkey and spend `amount` (10^-9 gamma) of its gamma deposit on this subnet
        at `service`, in one transaction: Utility.batch_all, signed by the hotkey. Both calls are free, so the hotkey
        needs no TAO, and the chain applies both or neither: a spend that fails (too little gamma, a service not
        listed, the deposit's daily cap) refuses the commitment too, and the reverse."""
        self._signing()
        payload = data.encode()

        async def submit(client):
            spend = await client.compose(("SubtensorModule", "spend_gamma",
                                          {"service": service, "netuid": self.netuid, "amount": int(amount)}))
            commit = await client.compose(("Commitments", "set_commitment",
                                           {"netuid": self.netuid, "info": {"fields": [{f"Raw{len(payload)}": payload}]}}))
            return await client.submit_call(("Utility", "batch_all", {"calls": [spend, commit]}), self.wallet,
                                            signer="hotkey", wait_for_finalization=False)
        self._call(submit).raise_for_failure()

    def can_set_weights(self) -> bool:
        async def check(client):
            metagraph = await client.subnets.metagraph(self.netuid, commitments=False)
            me = metagraph.by_hotkey(self.hotkey) if metagraph is not None else None
            if me is None:
                log.warning("weights not set: hotkey %s holds no uid on subnet %d", self.hotkey, self.netuid)
                return False
            limit = await client.hyperparameters.weights_rate_limit(self.netuid)
            since = await client.epochs.blocks_since_last_update(self.netuid, me.uid)
            if since is not None and since < limit:
                log.info("weights not set: the rate limit allows them again in %d blocks", limit - since)
                return False
            return True
        return self._call(check)

    def set_weights(self, weights: dict[int, float]) -> None:
        self._signing()
        # Blocks until included and raises bittensor.ChainError on failure; handles commit-reveal itself.
        self.bt.set_weights(self.netuid, weights, wallet=self.wallet, version_key=VERSION_KEY,
                            network=self.network, retries=2)

    def _delegate_address(self) -> str:
        if self.delegate is None:
            raise RuntimeError("no weight delegate: a settled week's row is sent by the delegate's wallet")
        return self.delegate.coldkeypub.ss58_address

    async def _gate(self, client, uids) -> Gate:
        """The Gate, every item read at the one block `client.block()` gives (storage names of release 601)."""
        block = await client.block()

        async def item(name, params, pallet="SubtensorModule"):
            return await client.query((pallet, name), params, block=block)
        uid = await item("Uids", [self.netuid, self.hotkey])
        uid = None if uid is None else int(uid)
        last_update, permit = 0, False
        if uid is not None:
            # LastUpdate is keyed by the mechanism's storage index, mecid x 4096 + netuid (mechanism.rs 458-463):
            # mechanism 0's is the netuid. ValidatorPermit is keyed by the netuid itself, for every mechanism.
            updates = list(await item("LastUpdate", [self.netuid]) or [])
            permits = list(await item("ValidatorPermit", [self.netuid]) or [])
            last_update = int(updates[uid]) if uid < len(updates) else 0
            permit = bool(permits[uid]) if uid < len(permits) else False
        # Keys is a ValueQuery map (a missing uid reads as a default account) and the chain asks contains_key, so the
        # uids that hold a hotkey are the map's keys, listed at that block.
        held = {int(key[0] if isinstance(key, (tuple, list)) else key) for key, _ in
                await client.query_map(("SubtensorModule", "Keys"), [self.netuid], block=block) or []}
        unregistered = [target for target in sorted(set(uids)) if target not in held]
        # MechWeightDelegate is keyed by (storage index, hotkey), the index mecid x 4096 + netuid: the netuid for
        # mechanism 0.
        named = await item("MechWeightDelegate", [self.netuid, self.hotkey])
        # A pending change of this hotkey's delegates, as the chain's mech_weight_delegate_lifecycle_pending
        # (mechanism.rs 184-192): the purge queue holds (netuid, hotkey), or the move queue or the move origins hold
        # an entry under (netuid, hotkey). The purge queue's value is an Option, so its keys are listed, not its value
        # read; the others are listed under their (netuid, hotkey) prefix. Each listing is iterated, as Keys is: the
        # SDK's result may be an object that is true even when it holds nothing.
        purged = {str(key[0] if isinstance(key, (tuple, list)) else key) for key, _ in
                  await client.query_map(("SubtensorModule", "MechWeightDelegatePurgeQueue"), [self.netuid],
                                         block=block) or []}
        pending = self.hotkey in purged
        for name in ("MechWeightDelegateMoveQueue", "MechWeightDelegateMoveOrigins"):
            if any(True for _ in await client.query_map(("SubtensorModule", name), [self.netuid, self.hotkey],
                                                        block=block) or []):
                pending = True
        # The owner hotkey's uid, as the chain's get_owner_uid (utils/misc.rs 1026-1031): Uids of SubnetOwnerHotkey.
        owner = await item("SubnetOwnerHotkey", [self.netuid])
        owner_uid = None if owner is None else await item("Uids", [self.netuid, str(owner)])
        consensus = await item("SubnetEpochConsensus", [self.netuid])     # a unit enum: its name, Yuma by default
        if isinstance(consensus, dict) and len(consensus) == 1:
            consensus = next(iter(consensus))
        account = await item("Account", [self._delegate_address()], pallet="System") or {}
        free = (account.get("data") or {}).get("free", 0) if isinstance(account, dict) else 0
        return Gate(uid, int(block), bool(await item("CommitRevealWeightsEnabled", [self.netuid])),
                    int(await item("WeightsSetRateLimit", [self.netuid]) or 0), last_update, permit,
                    int(await item("WeightsVersionKey", [self.netuid]) or 0), int(free),
                    int(await item("MinAllowedWeights", [self.netuid]) or 0),
                    int(await item("SubnetworkN", [self.netuid]) or 0), tuple(unregistered),
                    named is not None and str(named) == self._delegate_address(), pending,
                    None if owner_uid is None else int(owner_uid), "Yuma" if consensus is None else str(consensus),
                    int(await item("MechanismCountCurrent", [self.netuid]) or 0))

    def weights_gate(self, uids: tuple = ()) -> Gate:
        """What the chain says now about sending a row (Gate), for this hotkey and its weight delegate."""
        return self._call(lambda client: self._gate(client, uids))

    def send_row(self, row: dict[int, int]) -> Sent:
        """Send a settled week's row as SubtensorModule.set_mechanism_weights_for (call 171), signed by the weight
        delegate's wallet, for this hotkey on mechanism 0, with this release's VERSION_KEY (never one a request
        gives). The chain's values are read first at one block and the row is sent only when
        invoera/weekweights.refusal finds nothing (else Sent "unsent"; "version" while the chain's version key is above
        VERSION_KEY), so no fee is paid for a row the chain would refuse for a reason that can be read. Waits for
        inclusion, not finality; a submission whose outcome cannot be told is "lost" (read back at the next
        setting)."""
        from .weekweights import refusal          # here, not at the top: weekweights imports this module
        dests = sorted(row)

        async def send(client):
            gate = await self._gate(client, tuple(dests))
            found = refusal(gate, row)
            if found is not None:
                return Sent("unsent", None, None, found[0])
            call = ("SubtensorModule", "set_mechanism_weights_for",
                    {"netuid": self.netuid, "mecid": 0, "hotkey": self.hotkey, "dests": dests,
                     "weights": [row[uid] for uid in dests], "version_key": VERSION_KEY})
            try:
                result = await client.submit_call(call, self.delegate, signer="coldkey", wait_for_inclusion=True,
                                                  wait_for_finalization=False)
            except Exception as exc:   # the connection dropped or the node did not answer: the row may have landed
                log.warning("a row was sent and no outcome came back: %s", str(exc)[:200])
                return Sent("lost")
            return sent_from(result)
        return self._call(send)

    @property
    def status_signer(self) -> str:
        """The key that signs this validator's status heartbeats: here always the hotkey (a status key of its own is
        not served by this release)."""
        return self.hotkey

    def sign_status(self, body: dict) -> str:
        """The hotkey's signature of a status heartbeat (invoera/status.py), and of nothing else."""
        self._signing()
        if not statuses.signable(body, self.hotkey, self.hotkey, self.netuid, getattr(self, "network_name", None)):
            raise ValueError("only a status heartbeat of this hotkey on this subnet, signed by the hotkey, is signed")
        return "0x" + bytes(self.wallet.hotkey.sign(statuses.message(body))).hex()


class FakeChain:
    """A chain kept in a JSON file: {"block", "neurons", "commitments", "owner_uid", "weights", "weights_block"}, and
    optionally "owner_coldkey_uids": the other uids whose hotkeys belong to the owner's coldkey, and "rows": other
    validators' weights as the chain stores them ({uid: {target uid: u16 value}}).

    It also keeps a clock: block b has the timestamp "genesis" + b x "block_seconds" (0 and 12 unless the file
    says otherwise).

    For the weekly contract, "paid" lists the submissions as their events record them ({"block", "event", "hotkey",
    "service", "gamma", "data"}). Optionally "services" lists the hotkeys with a listed gamma service (none: every
    service is listed) and "gamma" each hotkey's gamma deposit on the subnet, in 10^-9 gamma (none: as much as is
    spent); a spend the chain would refuse refuses its commitment too. "coldkeys" gives the coldkey of a hotkey (by
    default "<hotkey>-coldkey"). "holds" says which hotkey held which uid when, [[uid, hotkey, registered, from block,
    last block or null], ...], registered being the uid's registration block (from, on a registration; earlier, after a
    hotkey swap); none: each listed neuron holds its uid from its registered_block on. Blocks
    are final FINALITY_BLOCKS behind the newest, and with "keeps_from" the node stands for a pruned one: it refuses
    the events and the state of blocks before that one."""

    FINALITY_BLOCKS = 3

    def __init__(self, path: Path, hotkey: str = "validator"):
        self.path, self.hotkey = Path(path), hotkey
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "block": 0, "neurons": [], "commitments": {}, "owner_uid": None, "weights": {}, "weights_block": None}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")

    def block(self) -> int:
        return self.data["block"]

    def neurons(self) -> list[Neuron]:
        coldkeys = self.data.get("coldkeys", {})
        return [Neuron(**{**n, "coldkey": n.get("coldkey") or coldkeys.get(n["hotkey"], f"{n['hotkey']}-coldkey")})
                for n in self.data["neurons"]]

    def add_neuron(self, neuron: Neuron) -> None:
        self.data["neurons"] = [n for n in self.data["neurons"] if n["uid"] != neuron.uid] + [asdict(neuron)]
        self.save()

    def commitments(self) -> list[Commitment]:
        return [Commitment(hotkey, c["data"], c["block"]) for hotkey, c in self.data["commitments"].items()]

    def owner_uid(self) -> int | None:
        return self.data.get("owner_uid")

    def owner_uids(self) -> set[int]:
        owner = self.data.get("owner_uid")
        return set(self.data.get("owner_coldkey_uids", [])) | ({owner} if owner is not None else set())

    def weight_row(self, uid: int) -> dict[int, int]:
        return {int(target): value for target, value in self.data.get("rows", {}).get(str(uid), {}).items()}

    def commit(self, data: str, hotkey: str | None = None) -> None:
        """The hotkey's free commitment (`hotkey`: another hotkey's, for tests). It replaces the stored text of a
        submission the hotkey made earlier in the same block, as on chain."""
        hotkey = hotkey or self.hotkey
        for record in self.data.get("paid", []):
            if record["hotkey"] == hotkey and record["block"] == self.block():
                record["data"] = None
        self.data["commitments"][hotkey] = {"data": data, "block": self.block()}
        self.save()

    def timestamp(self, block: int) -> int:
        return int(self.data.get("genesis", 0) + block * self.data.get("block_seconds", BLOCK_SECONDS))

    def time(self) -> int:
        return self.timestamp(self.block())

    def block_at(self, timestamp: int) -> int:
        block = int((timestamp - self.data.get("genesis", 0)) // self.data.get("block_seconds", BLOCK_SECONDS))
        return max(0, min(block, self.block()))

    def finalized(self) -> int:
        return max(0, self.block() - self.FINALITY_BLOCKS)

    def block_hash(self, block: int) -> str:
        if block > self.block():
            raise RuntimeError(f"there is no block {block} yet")
        return "0x" + hashlib.sha256(f"{self.data.get('genesis', 0)}:{block}".encode()).hexdigest()


    def paid_commitments(self, start: int, end: int) -> list[PaidCommitment]:
        if start < self.data.get("keeps_from", 0):
            raise RuntimeError(f"State already discarded for block {start}")
        found = [PaidCommitment(r["block"], r["event"], self.timestamp(r["block"]), r["hotkey"], r["service"],
                                r["gamma"], r["data"])
                 for r in self.data.get("paid", []) if start <= r["block"] <= end]
        return sorted(found, key=lambda r: (r.block, r.event))

    def _state(self, block: int) -> None:
        if block < self.data.get("keeps_from", 0):
            raise RuntimeError(f"State already discarded for block {block}")

    def _holds(self, block: int) -> list:
        if "holds" not in self.data:
            return [(n.uid, n.hotkey, n.registered_block) for n in self.neurons() if n.registered_block <= block]
        return [(uid, hotkey, at) for uid, hotkey, at, start, last in self.data["holds"]
                if start <= block and (last is None or block <= last)]

    def standing(self, hotkey: str, block: int) -> Standing:
        self._state(block)
        held = next(((uid, at) for uid, held, at in self._holds(block) if held == hotkey), None)
        return Standing() if held is None else Standing(*held)

    def lives(self, block: int) -> dict[int, Life]:
        self._state(block)
        return {uid: Life(hotkey, at) for uid, hotkey, at in sorted(self._holds(block))}

    def uid_count(self, block: int) -> int:
        """From "uid_counts", [[from block, count], ...], the last entry at or before `block`; none: 256."""
        self._state(block)
        return max(((start, n) for start, n in self.data.get("uid_counts", ()) if start <= block),
                   default=(0, 256))[1]

    def owner_remarks(self, start: int, end: int) -> list[OwnerRemark]:
        """Every SubnetOwnerRemark event in blocks start..end, of any subnet, in chain order, from "remarks": [{"block",
        "extrinsic", "event", "netuid", "owner", "remark" (text, its UTF-8 bytes), and optionally "pallet" and "name"
        (an event of that shape from elsewhere)}]. As an archive node: with
        "keeps_from" it stands for a pruned one and refuses blocks before that one; a block not reached yet is
        refused too."""
        if start < self.data.get("keeps_from", 0):
            raise RuntimeError(f"State already discarded for block {start}")
        if end > self.block():
            raise RuntimeError(f"there is no block {end} yet")
        found = [OwnerRemark(r["block"], r["extrinsic"], r["event"], r["netuid"], r["owner"], r["remark"].encode(),
                             r.get("pallet", "SubtensorModule"), r.get("name", "SubnetOwnerRemark"))
                 for r in self.data.get("remarks", []) if start <= r["block"] <= end]
        return sorted(found, key=lambda r: (r.block, r.event_index))

    def owner_remark(self, remark: bytes | str, netuid: int | None = None, owner: str | None = None,
                     extrinsic: int = 1) -> None:
        """Stands in for the subnet_owner_remark call in this block: its event, by default of this file's netuid and
        owner coldkey, after the block's other events."""
        text = remark.decode() if isinstance(remark, bytes) else remark
        remarks = self.data.setdefault("remarks", [])
        remarks.append({"block": self.block(), "extrinsic": extrinsic,
                        "event": sum(1 for r in remarks if r["block"] == self.block()),
                        "netuid": self.netuid if netuid is None else netuid,
                        "owner": self.owner_coldkey() if owner is None else owner, "remark": text})
        self.save()

    def commit_gamma(self, data: str, service: str, amount: int, hotkey: str | None = None) -> None:
        """A commitment and a gamma spend in one transaction (`hotkey`: another hotkey's, for tests). Refused whole,
        as the chain refuses it, if the service is not listed or the spend is not one the deposit allows."""
        hotkey = hotkey or self.hotkey
        if "services" in self.data and service not in self.data["services"]:
            raise RuntimeError(f"Transaction refused: {service} lists no gamma service on this subnet")
        balances = self.data.get("gamma")
        if balances is not None:
            held = balances.get(hotkey, 0)
            if amount > held or (amount < 100_000_000 and amount != held):
                raise RuntimeError(f"Transaction refused: the gamma deposit of {hotkey} holds {held}, and {amount} "
                                   "cannot be spent from it")
            balances[hotkey] = held - amount
        for record in self.data.get("paid", []):   # its commitment replaces the stored text of one earlier in the block
            if record["hotkey"] == hotkey and record["block"] == self.block():
                record["data"] = None
        receipts = self.data.setdefault("paid", [])
        receipts.append({"block": self.block(), "event": sum(1 for r in receipts if r["block"] == self.block()),
                         "hotkey": hotkey, "service": service, "gamma": amount, "data": data})
        self.data["commitments"][hotkey] = {"data": data, "block": self.block()}
        self.save()

    def can_set_weights(self) -> bool:
        return True

    def set_weights(self, weights: dict[int, float]) -> None:
        self.data["weights"] = {str(uid): w for uid, w in sorted(weights.items())}
        self.data["weights_block"] = self.block()
        self.save()

    def owner_coldkey(self) -> str | None:
        return self.data.get("owner_coldkey")

    def weights_gate(self, uids: tuple = ()) -> Gate:
        """From the file: "commit_reveal" (default false), "rate_limit" (100), "version_key" (0), "balance" (1 TAO
        in rao) of the account that sends rows, "min_allowed_weights" (1, as on a new subnet), "subnetwork_n" (the
        number of neurons), "delegate_named" (true), "delegate_pending" (false), "consensus" ("Yuma"), "mechanisms"
        (1); this hotkey's uid, permit
        and last update from its neuron; the uids in `uids` that no neuron holds; "owner_uid" while a neuron holds
        it."""
        me = next((n for n in self.data["neurons"] if n["hotkey"] == self.hotkey), None)
        held = {n["uid"] for n in self.data["neurons"]}
        return Gate(None if me is None else me["uid"], self.block(), bool(self.data.get("commit_reveal", False)),
                    self.data.get("rate_limit", 100), 0 if me is None else me.get("last_update", 0),
                    bool(me and me["validator_permit"]), self.data.get("version_key", 0),
                    self.data.get("balance", 10 ** 9), self.data.get("min_allowed_weights", 1),
                    self.data.get("subnetwork_n", len(self.data["neurons"])),
                    tuple(sorted(u for u in set(uids) if u not in held)), bool(self.data.get("delegate_named", True)),
                    bool(self.data.get("delegate_pending", False)),
                    self.data.get("owner_uid") if self.data.get("owner_uid") in held else None,
                    self.data.get("consensus", "Yuma"), self.data.get("mechanisms", 1))

    def send_row(self, row: dict[int, int]) -> Sent:
        """As BittensorChain.send_row: the gate read and checked first (Sent "unsent"), then the row stored as this
        hotkey's ("rows"), its last update moved to this block and "row_fee" (0) taken
        from "balance". "send" stands in for the chain's other answers: {"kind": "refused", "code": n} or
        {"kind": "lost"} (nothing stored, nothing paid), {"kind": "included", "error": name} (the fee paid, nothing
        stored), or {"kind": "included", "stored": {uid: value}} (that row stored instead)."""
        from .weekweights import refusal
        found = refusal(self.weights_gate(tuple(row)), row)
        if found is not None:
            return Sent("unsent", None, None, found[0])
        me = next(n for n in self.data["neurons"] if n["hotkey"] == self.hotkey)
        answer = self.data.get("send") or {"kind": "included"}
        if answer["kind"] != "included":
            return Sent(answer["kind"], answer.get("code"), None, answer.get("error"))
        self.data["balance"] = self.data.get("balance", 10 ** 9) - self.data.get("row_fee", 0)
        error = answer.get("error")
        if error is None:
            stored = answer.get("stored", row)
            self.data.setdefault("rows", {})[str(me["uid"])] = {str(u): v for u, v in sorted(stored.items())}
            me["last_update"] = self.block()
        self.save()
        return Sent("included", None, self.block(), error)

    @property
    def status_signer(self) -> str:
        """The key that signs status heartbeats: "status_signer" in the file, else the hotkey."""
        return self.data.get("status_signer", self.hotkey)

    @property
    def netuid(self) -> int | None:
        """The subnet this file stands for: "netuid" in the file, else None (any)."""
        return self.data.get("netuid")

    @property
    def network_name(self) -> str | None:
        """Its network: "network" in the file, else None (any)."""
        return self.data.get("network")

    def sign_status(self, body: dict) -> str:
        """Stands in for the signature of a status heartbeat by status_signer: 64 bytes that depend on the body."""
        if not statuses.signable(body, self.hotkey, self.status_signer, self.netuid, self.network_name):
            raise ValueError("only a status heartbeat of this hotkey, naming its signer, is signed")
        return "0x" + hashlib.sha512(statuses.message(body)).hexdigest()


class ChainMismatch(RuntimeError):
    """Two nodes of the same network disagree about the chain's past: one of them is wrong, or lying."""


def _answer(node, start: int, end: int):
    """A node's receipts of blocks start..end, or the CommitmentRemoved it raises (with its whole answer)."""
    try:
        return node.paid_commitments(start, end)
    except CommitmentRemoved as removed:
        return removed


class CheckedChain:
    """A chain whose reads of the past are confirmed by a second node before they are used.

    What a week is built on comes from those reads: the block it starts at, that block's hash, which seeds the
    week's draw, and the events of paid submissions. A node that lies about them could move the week, pick its
    documents, or add, drop or reorder submissions. Reads of the present (the latest block, the current
    commitments) and every write go to `primary` alone; the second node may lag behind, and a pass in which it
    cannot confirm a read fails and is tried again."""

    def __init__(self, primary, second):
        self.primary, self.second = primary, second
        self.hotkey = primary.hotkey

    def __getattr__(self, name):  # block, neurons, commitments, owner_uid(s), the writes and signatures, time
        return getattr(self.primary, name)

    def _same(self, what: str, mine, theirs):
        if mine != theirs:
            raise ChainMismatch(f"the two chain nodes disagree about {what}: check both, and the network they are on")
        return mine

    def timestamp(self, block: int) -> int:
        return self._same(f"the time of block {block}", self.primary.timestamp(block), self.second.timestamp(block))

    def block_at(self, timestamp: int) -> int:
        block = self.primary.block_at(timestamp)
        if self.second.block() <= block:
            raise ChainMismatch(f"the second chain node has not reached block {block + 1} yet; trying again later")
        # The same last block at or before that time: both nodes agree on its time and on the next block's.
        if not self.timestamp(block + 1) > timestamp >= self.timestamp(block):
            raise ChainMismatch(f"the two chain nodes disagree about the last block before {timestamp}")
        return block

    def finalized(self) -> int:
        """The newest block both nodes hold final."""
        return min(self.primary.finalized(), self.second.finalized())

    def block_hash(self, block: int) -> str:
        """A week's draw is seeded with a block hash: a node that lies about it could pick the week's documents."""
        return self._same(f"the hash of block {block}", self.primary.block_hash(block), self.second.block_hash(block))

    def paid_commitments(self, start: int, end: int) -> list[PaidCommitment]:
        """The weekly contract's submissions: a node that lies about events could add, drop or reorder them.

        A commitment the chain removed in its own block (CommitmentRemoved, BittensorChain.paid_commitments) is
        taken only when both nodes answer it, the same: one node alone never turns a readable commitment into none,
        and one answering it while the other reads the text is a disagreement. When they agree that the subnet is
        dissolved there, SubnetDissolved is raised."""
        if self.second.block() < end:
            raise ChainMismatch(f"the second chain node has not reached block {end} yet; trying again later")
        mine, theirs = (_answer(node, start, end) for node in (self.primary, self.second))
        if isinstance(mine, CommitmentRemoved) != isinstance(theirs, CommitmentRemoved):
            raise ChainMismatch(f"the two chain nodes disagree about the receipts of blocks {start} to {end}: one "
                                "holds a commitment the other says is removed")
        found = self._same(f"the receipts of blocks {start} to {end}", *(getattr(answer, "found", answer)
                                                                          for answer in (mine, theirs)))
        gone = sorted({r.block for r in found if isinstance(r, PaidCommitment) and r.removed == "dissolved"})
        if gone:
            raise SubnetDissolved(f"block {gone[0]}: both chain nodes say the subnet no longer exists there")
        return found

    def _past(self, block: int, what: str, read):
        if self.second.block() < block:
            raise ChainMismatch(f"the second chain node has not reached block {block} yet; trying again later")
        return self._same(f"{what} at block {block}", read(self.primary), read(self.second))

    def standing(self, hotkey: str, block: int) -> Standing:
        """A receipt's registration, its miner (identity): a node that lies about it could void, keep or move packs."""
        return self._past(block, f"the standing of {hotkey}", lambda node: node.standing(hotkey, block))

    def lives(self, block: int) -> dict[int, Life]:
        """The uids at a week's close: a node that lies about them could void or keep packs."""
        return self._past(block, "the subnet's uids", lambda node: node.lives(block))

    def uid_count(self, block: int) -> int:
        """The uid count the scan watches for a trim: a node that lies about it could hide one or stop the scan."""
        return self._past(block, "the subnet's uid count", lambda node: node.uid_count(block))
