"""A validator's status heartbeat: what it is doing, signed by its hotkey and sent to a status service.

A validator started with --status-url (or INVOERA_STATUS_URL) sends one every INTERVAL seconds, and soon after
its state changes; without it, nothing is sent. A heartbeat says what the validator is doing and on which round,
which evaluation is under way (whose submission, how many of its documents are done, when it should end) and how
the last one ended. It is made of fixed words, integers and hotkeys only: `check` refuses anything else, so no
file name, log line or error text can leave the machine in one.

The signature (sr25519, by the hotkey) covers PREFIX + canonical(body), so it cannot stand for anything but a
heartbeat. The body is sent as JSON with the signature added:

  {"v": 1, "hotkey", "ts", "round", "state", "version",
   "job": {"kind", "miner", "documents_done", "documents_total", "started_at", "eta_at"},       while one runs
   "last_result": {"round", "kind", "miner", "score_micro", "full", "ok", "finished_at"},     once one ended
   "settled_round", "paid_today",                                                              weekly contract
   "signature": "0x..."}

Times are unix seconds, and a score is sent in millionths (0 to 1,000,000): a submission's final score only, never
a document's, and never the base model's. `miner` is a hotkey, or null for the base model, whose result carries
no score. A package refused before it was evaluated ends with "refused" added to last_result: "copy", with
"copy_of", the hotkey whose earlier package it copies, or "over_daily_limit".
Under the weekly contract a pack that scores nothing for good for any other reason ends with "refused": "failed": its
commitment names no package, its repo cannot be read, its package fails the checks, its evaluation failed for good,
or it was not run before its week had to settle. So every pack ends with a result.

Under the weekly contract "round" is the week, "settled_round" the last week settled and "paid_today" the paid
submissions each hotkey has made in the current UTC day (at most the contract's submissions_per_day are shown). A
pack's job and its result, a refused one included, also name the pack by its receipt: "committed_block", the block
it was paid in, and "event", the receipt's place among that block's events.

Version 2 (contract-v2.0, the world-model week; WeekStatus) is signed after PREFIX_V2 by `signer`, the key named in
the body: the validator's hotkey, or a status key of its own that the status service pairs with that hotkey in its
own settings. Every byte is ASCII and every number an integer:

  {"v": 2, "hotkey", "signer", "ts", "round", "state", "version" (X.Y.Z), "contract", "decimals", "netuid", "network",
   "job": {"kind", "miner", "done_permille", "started_at", "eta_at", ["pack", "committed_block", "event"]},
   "last_result": {"round", "kind", "miner", "set", "full", "ok", "finished_at",
                   ["pack", "committed_block", "event", "tracks"], ["refused", "copy_of"]},
   "settled": {"round", "record_sha256", "scores_sha256"},
   "signature": "0x..."}

An exam result's "tracks" names every track of the contract, each an integer in units of 10^-decimals of skill
(track_value) or null when that track has no score; a baseline's job and result name no pack and carry no tracks,
and a confirmation's result is never sent. done_permille moves in steps of 10, so it does not give the case count
away. No paid_today: the validator enforces the daily limit itself. After the status service refuses a week's
"settled" as already reported (409, code "settled-reported", naming that week), the validator leaves it out.

An exam result's "round" is its pack's week: the week, on the contract's clock, of the block its pack was paid in
(committed_block), never the week under way when it was scored. A pack of week W - 1 scored after week W opened is
a week W - 1 result. The status service computes that week from committed_block itself and refuses a result that
names another (409, code "result-week", naming the round the result named). The validator then drops that
last_result and sends again without it, so one refused result never takes it offline. A result whose block the
service has not reached, or whose time it cannot read, is early, not wrong: the service answers 503 and the result
is kept and sent again. WeekStatus.end and
WeekStatus.refused therefore take the pack's week from the caller. (The version 1 loop in neurons/validator.py
labels a result with the week under way; the version 2 wiring must not.)

The status service takes a round from the open week back WINDOW_WEEKS weeks only, so a "last_result" or "settled"
of an older week is left out of the body (a validator with no run for weeks still sends a heartbeat that is taken).
Under the contract's exam_reveal "close", an exam result's tracks are sent as null until its week's bar is final (the
week closes: WeekStatus.bar_final, or its settle); under "scored", as soon as they are computed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from fractions import Fraction

from invoera.network import NETWORK_RULE, is_network  # noqa: F401  (re-exported: the names' own module)

log = logging.getLogger(__name__)

PREFIX = "invoera-status-v1:"
INTERVAL = 30          # seconds between two heartbeats while nothing changes
QUIET = 2              # seconds at least between two heartbeats
TIMEOUT = 10           # seconds one heartbeat may take
MAX_BYTES = 40 << 10   # the most one heartbeat may weigh, signature included
STATES = ("idle", "evaluating", "confirming", "setting_weights", "error")
KINDS = ("exam", "confirm", "baseline")
RESULT_KINDS = ("exam", "baseline")  # a confirmation's result is never sent (docs/weekly.md)
MAX_DOCUMENTS = 100_000
FIELDS = {"v", "hotkey", "ts", "round", "state", "version", "job", "last_result", "settled_round", "paid_today"}
REQUIRED = {"v", "hotkey", "ts", "round", "state", "version"}
JOB = {"kind", "miner", "documents_done", "documents_total", "started_at", "eta_at"}
RESULT = {"round", "kind", "miner", "score_micro", "full", "ok", "finished_at"}
RESULT_MORE = {"refused", "copy_of"}
PACK = ("committed_block", "event")  # optional, both or neither: the pack a job or result is of (the weekly contract)
REFUSED = ("copy", "over_daily_limit", "failed")  # why a package scores nothing: last_result["refused"]
MAX_PAYERS = 512      # hotkeys paid_today may list
MAX_EVENT = 1 << 20   # a receipt's place among its block's events
_VERSION = re.compile(r"[0-9]{1,6}(\.[0-9]{1,6}){0,3}")

PREFIX_V2 = "invoera-status-v2:"
TRACK_NAMES = ("T1", "T2", "T3", "T4")       # contract.WORLD_TRACKS
DECIMALS_MAX = 6
SKILL_FLOOR = -1000                          # a track value at the floor means "skill -1000 or worse"
V2_REQUIRED = {"v", "hotkey", "signer", "ts", "round", "state", "version", "contract", "decimals", "netuid",
               "network"}
V2_FIELDS = V2_REQUIRED | {"job", "last_result", "settled"}
V2_PACK = ("pack", "committed_block", "event")
V2_JOB = {"kind", "miner", "done_permille", "started_at", "eta_at"}
V2_RESULT = {"round", "kind", "miner", "set", "full", "ok", "finished_at"}
V2_SETTLED = {"round", "record_sha256", "scores_sha256"}
CONFLICT_CODES = ("settled-reported", "round-window", "result-week")   # the status service's 409 codes ("code")
WINDOW_WEEKS = 2       # K: the status service takes rounds from the open week back K weeks
EXAM_REVEAL = ("scored", "close")                       # contract-v2.0's exam_reveal
_VERSION3 = re.compile(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}")
_CONTRACT = re.compile(r"[a-z0-9.-]{1,32}")
_SET = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def canonical(value) -> str:
    """The text that is signed: keys sorted at every level, no spaces, other than ASCII left as it is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def message(body: dict) -> bytes:
    """The bytes a heartbeat's signature covers: after PREFIX for version 1, after PREFIX_V2 (ASCII only) for 2."""
    if isinstance(body, dict) and body.get("v") == 2 and type(body.get("v")) is int:
        return (PREFIX_V2 + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)).encode("ascii")
    return (PREFIX + canonical(body)).encode("utf-8")


def is_ss58(text, prefix: int | None = None) -> bool:
    """Whether `text` is the SS58 address of a 32-byte key, with a checksum that holds (and, given `prefix`, of that
    network prefix: 42 on Bittensor)."""
    if not isinstance(text, str) or not 40 <= len(text) <= 50 or any(c not in _BASE58 for c in text):
        return False
    number = 0
    for c in text:
        number = number * 58 + _BASE58.index(c)
    raw = b"\0" * (len(text) - len(text.lstrip("1"))) + number.to_bytes((number.bit_length() + 7) // 8, "big")
    if not ((len(raw) == 35 and raw[0] < 64) or (len(raw) == 36 and 64 <= raw[0] < 128)):
        return False
    if prefix is not None and not (len(raw) == 35 and raw[0] == prefix):
        return False
    return hashlib.blake2b(b"SS58PRE" + raw[:-2], digest_size=64).digest()[:2] == raw[-2:]


def _number(value, high: int) -> bool:
    return type(value) is int and 0 <= value <= high


def _moment(value) -> bool:
    return _number(value, 1 << 40)


def _miner(value) -> bool:
    return value is None or is_ss58(value)


def _pack(part: dict) -> bool:
    """A job's or result's pack: "committed_block" and "event" together, both integers, or neither."""
    named = [name for name in PACK if name in part]
    return not named or (len(named) == 2 and _moment(part["committed_block"]) and _number(part["event"], MAX_EVENT))


def check(body, most_paid: int | None = None) -> bool:
    """Whether `body` (a heartbeat without its signature) holds exactly the allowed fields, each of its type and
    range. Nothing else is signed or sent. `most_paid` is the contract's submissions_per_day: the most paid_today may
    show for a hotkey (without it, paid_today must be empty)."""
    if not isinstance(body, dict) or not REQUIRED <= set(body) <= FIELDS:
        return False
    if not (_number(body["v"], 1) and body["v"] == 1 and is_ss58(body["hotkey"]) and _moment(body["ts"])
            and _moment(body["round"]) and isinstance(body["state"], str) and body["state"] in STATES
            and isinstance(body["version"], str) and _VERSION.fullmatch(body["version"])):
        return False
    if "settled_round" in body and not _moment(body["settled_round"]):
        return False
    paid = body.get("paid_today", {})
    if not (isinstance(paid, dict) and len(paid) <= MAX_PAYERS
            and all(is_ss58(hotkey) and _number(count, most_paid or 0) for hotkey, count in paid.items())):
        return False
    job = body.get("job")
    if job is not None and not (
            isinstance(job, dict) and JOB <= set(job) <= JOB | set(PACK) and _pack(job)
            and isinstance(job["kind"], str)
            and job["kind"] in KINDS and _miner(job["miner"]) and _number(job["documents_done"], MAX_DOCUMENTS)
            and _number(job["documents_total"], MAX_DOCUMENTS) and _moment(job["started_at"])
            and (job["eta_at"] is None or _moment(job["eta_at"]))):
        return False
    last = body.get("last_result")
    if last is not None and not (
            isinstance(last, dict) and RESULT <= set(last) <= RESULT | RESULT_MORE | set(PACK)
            and _pack(last) and _moment(last["round"]) and isinstance(last["kind"], str)
            and last["kind"] in RESULT_KINDS and _miner(last["miner"])
            and (last["score_micro"] is None or (_number(last["score_micro"], 1_000_000) and last["kind"] != "baseline"))
            and type(last["full"]) is bool and type(last["ok"]) is bool and _moment(last["finished_at"])
            and ("refused" not in last or (isinstance(last["refused"], str) and last["refused"] in REFUSED))
            and ("copy_of" not in last or (last.get("refused") == "copy" and is_ss58(last["copy_of"])))):
        return False
    return True


@dataclass(frozen=True)
class Card:
    """What a version 2 heartbeat is checked against, from the contract in force for its round: the contract's
    version, its public_score_decimals, the subnet (netuid and network) and its track names; and its exam_reveal,
    which says when an exam's tracks may be sent (never itself sent)."""
    contract: str
    decimals: int
    netuid: int
    network: str
    tracks: tuple
    exam_reveal: str = "scored"


def card(contract) -> Card:
    """The Card of a world contract (contract.load_world). Refused (ValueError) while the contract names no netuid or
    no public_score_decimals: no version 2 heartbeat can be sent before both are fixed."""
    from .contract import WORLD_TRACKS            # here, not at the top: contract.py imports this module
    if contract.netuid is None or contract.public_score_decimals is None:
        raise ValueError("a version 2 heartbeat needs the contract's netuid and public_score_decimals")
    found = Card(contract.version, contract.public_score_decimals, contract.netuid, contract.network,
                 tuple(t for t in WORLD_TRACKS if t in contract.tracks), contract.exam_reveal)
    if not _card(found):
        raise ValueError("the contract's version, decimals, subnet or tracks cannot be sent in a heartbeat")
    return found


def _card(c) -> bool:
    return (type(c) is Card and isinstance(c.contract, str) and _CONTRACT.fullmatch(c.contract) is not None
            and _number(c.decimals, DECIMALS_MAX) and _number(c.netuid, 65535) and is_network(c.network)
            and type(c.tracks) is tuple and len(c.tracks) > 0
            and len(set(c.tracks)) == len(c.tracks) and all(t in TRACK_NAMES for t in c.tracks)
            and isinstance(c.exam_reveal, str) and c.exam_reveal in EXAM_REVEAL)


def track_value(skill_micro: int, decimals: int) -> int:
    """A track's skill, given in millionths, as sent: rounded half to even to units of 10^-decimals, never below
    SKILL_FLOOR. No float is used."""
    if type(skill_micro) is not int or not _number(decimals, DECIMALS_MAX):
        raise ValueError("a skill is whole millionths and decimals 0 to 6")
    return max(round(Fraction(skill_micro, 10 ** (6 - decimals))), SKILL_FLOOR * 10 ** decimals)


def done_permille(done: int, total: int) -> int:
    """The share of a run done, in thousandths, in steps of 10."""
    return 0 if total <= 0 else 10 * (100 * min(max(done, 0), total) // total)


def _ascii(value) -> bool:
    return all(0x20 <= ord(ch) <= 0x7e for ch in canonical(value))


def _value(value, decimals: int) -> bool:
    return value is None or (type(value) is int and SKILL_FLOOR * 10 ** decimals <= value <= 10 ** decimals)


def _v2_pack(part: dict, kind: str) -> bool:
    """A baseline names no pack; any other kind names its pack and receipt."""
    if kind == "baseline":
        return not set(V2_PACK) & set(part) and part["miner"] is None
    return (set(V2_PACK) <= set(part) and isinstance(part["pack"], str) and _HEX64.fullmatch(part["pack"]) is not None
            and _moment(part["committed_block"]) and _number(part["event"], MAX_EVENT) and is_ss58(part["miner"]))


def check_v2(body, card: Card | None = None) -> bool:
    """Whether `body` (a version 2 heartbeat without its signature) holds exactly the allowed fields, each of its type
    and range, every byte ASCII. With `card`, also that it is of that contract and subnet, with exactly its tracks;
    without, the tracks are some of TRACK_NAMES (the signer, which holds no contract's card, checks so)."""
    if not isinstance(body, dict) or not V2_REQUIRED <= set(body) <= V2_FIELDS:
        return False
    if not (type(body["v"]) is int and body["v"] == 2 and is_ss58(body["hotkey"]) and is_ss58(body["signer"])
            and _moment(body["ts"]) and _number(body["round"], 10 ** 6) and isinstance(body["state"], str)
            and body["state"] in STATES and isinstance(body["version"], str) and _VERSION3.fullmatch(body["version"])
            and isinstance(body["contract"], str) and _CONTRACT.fullmatch(body["contract"])
            and _number(body["decimals"], DECIMALS_MAX) and _number(body["netuid"], 65535)
            and is_network(body["network"])):
        return False
    if card is not None and not (_card(card) and (body["contract"], body["decimals"], body["netuid"],
                                                  body["network"]) == (card.contract, card.decimals, card.netuid,
                                                                       card.network)):
        return False
    tracks = card.tracks if card is not None else None
    job = body.get("job")
    if job is not None and not (
            isinstance(job, dict) and V2_JOB <= set(job) <= V2_JOB | set(V2_PACK) and isinstance(job["kind"], str)
            and job["kind"] in KINDS and _v2_pack(job, job["kind"]) and _number(job["done_permille"], 1000)
            and job["done_permille"] % 10 == 0 and _moment(job["started_at"])
            and (job["eta_at"] is None or _moment(job["eta_at"]))):
        return False
    last = body.get("last_result")
    if last is not None:
        if not (isinstance(last, dict) and isinstance(last.get("kind"), str) and last["kind"] in RESULT_KINDS):
            return False
        extra = set(V2_PACK) | {"tracks"} if last["kind"] == "exam" else set()
        if not (V2_RESULT | extra <= set(last) <= V2_RESULT | extra | RESULT_MORE
                and _number(last["round"], 10 ** 6) and _v2_pack(last, last["kind"])
                and isinstance(last["set"], str) and _SET.fullmatch(last["set"])
                and type(last["full"]) is bool and type(last["ok"]) is bool and _moment(last["finished_at"])
                and ("refused" not in last or (isinstance(last["refused"], str) and last["refused"] in REFUSED))
                and ("copy_of" not in last or (last.get("refused") == "copy" and is_ss58(last["copy_of"])))):
            return False
        if last["kind"] == "exam":
            given = last["tracks"]
            if not (isinstance(given, dict) and len(given) > 0 and all(t in TRACK_NAMES for t in given)
                    and (tracks is None or tuple(t for t in TRACK_NAMES if t in given) == tracks)
                    and all(_value(v, body["decimals"]) for v in given.values())):
                return False
    settled = body.get("settled")
    if settled is not None and not (
            isinstance(settled, dict) and set(settled) == V2_SETTLED and _number(settled["round"], 10 ** 6)
            and all(isinstance(settled[k], str) and _HEX64.fullmatch(settled[k]) for k in ("record_sha256",
                                                                                         "scores_sha256"))):
        return False
    return _ascii(body)


def signable(body, hotkey: str, signer: str | None = None, netuid: int | None = None,
             network: str | None = None) -> bool:
    """Whether the key `signer` (the hotkey when None) may sign `body` for `hotkey`: a version 1 heartbeat of that
    hotkey, signed by the hotkey itself, or a version 2 heartbeat of that hotkey that names `signer` as its signer
    and, when they are given, the subnet `netuid` on `network` that the signing chain is on."""
    if isinstance(body, dict) and type(body.get("v")) is int and body["v"] == 2:
        return (check_v2(body) and body["hotkey"] == hotkey and body["signer"] == (signer or hotkey)
                and (netuid is None or body["netuid"] == netuid) and (network is None or body["network"] == network))
    return check(body) and body["hotkey"] == hotkey and (signer or hotkey) == hotkey


def conflict(reply: bytes) -> tuple[str, int] | None:
    """(code, round) from the status service's 409 reply {"error", "code", "round"}, or None for any other reply,
    one with a repeated key included (read as the week files are: invoera/weekrecord.py)."""
    from .weekrecord import _strict_json         # here, not at the top: a reader only the heartbeat's thread needs
    try:
        data = _strict_json(reply[:4096])
    except ValueError:
        return None
    if (isinstance(data, dict) and data.get("code") in CONFLICT_CODES and isinstance(data["code"], str)
            and _number(data.get("round"), 10 ** 6)):
        return data["code"], data["round"]
    return None


def micro(score) -> int | None:
    """A score from 0 to 1 in millionths; None for anything else."""
    return round(score * 1_000_000) if isinstance(score, (int, float)) and 0 <= score <= 1 else None


class Status:
    """What the validator is doing now. The validator's thread changes it; the heartbeat's thread reads it."""

    def __init__(self, clock=time.time):
        self._lock, self._clock = threading.Lock(), clock
        self.changed = threading.Event()  # set on every change of state, so the next heartbeat goes out soon
        self.round, self.state, self.job, self.last = 0, "idle", None, None
        self._pace: float | None = None   # seconds per document of the last evaluation that ended well
        self.settled_round: int | None = None  # the weekly contract: the last week settled
        self.paid_today: dict | None = None    # the weekly contract: hotkey -> paid submissions in the current UTC day
        self.most_paid: int | None = None      # the weekly contract's submissions_per_day: paid_today shows no more

    def week(self, settled_round: int | None, paid_today: dict, most_paid: int) -> None:
        """The weekly contract: the last week settled, and the paid submissions of the current UTC day per hotkey,
        each shown up to `most_paid`, the contract's submissions_per_day."""
        paid = {hotkey: min(int(count), most_paid) for hotkey, count in sorted(paid_today.items()) if count > 0}
        with self._lock:
            self.most_paid = most_paid
            if (settled_round, paid) != (self.settled_round, self.paid_today):
                self.settled_round, self.paid_today = settled_round, paid
                self.changed.set()

    def set(self, state: str | None = None, round_index: int | None = None) -> str:
        """Note the state (one of STATES) and the round; returns the state it replaces. Any state but evaluating
        and confirming ends the evaluation under way, if one is."""
        if state is not None and state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        with self._lock:
            before = self.state
            if round_index is not None:
                self.round = int(round_index)
            if state is not None and state != before:
                self.state = state
                if state not in ("evaluating", "confirming"):
                    self.job = None
                self.changed.set()
        return before

    def resume(self, round_index: int) -> None:
        """A new pass, on `round_index`: an error noted in the last pass is over."""
        self.set("idle" if self.state == "error" else None, round_index)

    def begin(self, kind: str, miner: str | None, documents: int, pack: tuple[int, int] | None = None) -> None:
        """An evaluation starts: of `miner`'s submission (None: the base model) on `documents`, and of the pack
        whose receipt is (block, event) `pack`, if given."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        with self._lock:
            started = int(self._clock())
            self.job = {"kind": kind, "miner": miner, "documents_done": 0, "documents_total": int(documents),
                        "started_at": started,
                        "eta_at": None if self._pace is None else started + round(self._pace * documents)}
            if pack is not None:
                self.job["committed_block"], self.job["event"] = int(pack[0]), int(pack[1])
            self.state = "confirming" if kind == "confirm" else "evaluating"
            self.changed.set()

    def advance(self, documents: int) -> None:
        """`documents` more of the evaluation under way are done: its end is estimated from its own pace."""
        with self._lock:
            job = self.job
            if job is None:
                return
            job["documents_done"] = min(job["documents_total"], job["documents_done"] + int(documents))
            spent = int(self._clock()) - job["started_at"]
            if job["documents_done"] and spent > 0:
                job["eta_at"] = job["started_at"] + round(spent * job["documents_total"] / job["documents_done"])
            self.changed.set()

    def end(self, score: float | None, full: bool, ok: bool, documents: int | None = None, shown: bool = True) -> None:
        """The evaluation under way ended, after `documents` documents (default: all of them): with `score` from 0
        to 1 (None: no score), on the whole set or not, and without error or not. A baseline's score is never shown.
        With `shown` False the last result stays the one before: the job is not to be shown (the weekly contract's
        confirmation runs)."""
        with self._lock:
            job = self.job
            if job is None:
                return
            now = int(self._clock())
            done = job["documents_total"] if documents is None else int(documents)
            if ok and done > 0 and now > job["started_at"]:
                self._pace = (now - job["started_at"]) / done
            if shown:
                shown_score = None if job["kind"] == "baseline" else micro(score)
                self.last = {"round": self.round, "kind": job["kind"], "miner": job["miner"],
                             "score_micro": shown_score, "full": bool(full), "ok": bool(ok), "finished_at": now}
                self.last.update({name: job[name] for name in PACK if name in job})
            self.job, self.state = None, "idle"
            self.changed.set()

    def refused(self, miner: str, reason: str, original: str | None = None,
                pack: tuple[int, int] | None = None) -> None:
        """A package of `miner` is not evaluated, or its score does not count, for `reason` (one of REFUSED); a copy
        names `original`, the hotkey whose package it copies, and a pack its receipt, (block, event) `pack`. An
        evaluation of `miner` under way ends."""
        if reason not in REFUSED:
            raise ValueError(f"unknown reason {reason!r}")
        with self._lock:
            self.last = {"round": self.round, "kind": "exam", "miner": miner, "score_micro": None, "full": False,
                         "ok": False, "finished_at": int(self._clock()), "refused": reason}
            if original is not None:
                self.last["copy_of"] = original
            if pack is not None:
                self.last["committed_block"], self.last["event"] = int(pack[0]), int(pack[1])
            if self.job is not None and self.job["miner"] == miner:
                self.job, self.state = None, "idle"
            self.changed.set()

    def valid(self, body) -> bool:
        return check(body, self.most_paid)

    def body(self, hotkey: str, version: str, ts: int) -> dict:
        """The heartbeat for this moment, without its signature; "job" and "last_result" only when there is one."""
        with self._lock:
            body = {"v": 1, "hotkey": hotkey, "ts": int(ts), "round": self.round, "state": self.state,
                    "version": version}
            if self.job is not None:
                body["job"] = dict(self.job)
            if self.last is not None:
                body["last_result"] = dict(self.last)
            if self.settled_round is not None:
                body["settled_round"] = self.settled_round
            if self.paid_today is not None:
                body["paid_today"] = dict(self.paid_today)
            return body


def _receipt(miner, pack) -> bool:
    """A miner's hotkey and its pack (sha-256, block, event) as a version 2 heartbeat can carry them."""
    return (is_ss58(miner) and isinstance(pack, tuple) and len(pack) == 3 and isinstance(pack[0], str)
            and _HEX64.fullmatch(pack[0]) is not None and _moment(pack[1]) and _number(pack[2], MAX_EVENT))


class WeekStatus:
    """What the validator is doing now, sent as a version 2 heartbeat (the world-model week). `card` is the contract
    in force's (card()); `signer` the key that signs the heartbeats: the hotkey, or the validator's status key. The
    validator's thread changes it; the heartbeat's thread reads it."""

    def __init__(self, card: Card, signer: str, clock=time.time):
        if not _card(card) or not is_ss58(signer):
            raise ValueError("a week status needs a contract's Card and the signer's address")
        self.card, self.signer, self._clock = card, signer, clock
        self._lock = threading.Lock()
        self.changed = threading.Event()
        self.round, self.state, self.job, self.last, self.settled = 0, "idle", None, None, None
        self._count = (0, 0)               # the run under way: (cases done, cases in all); never sent
        self._held = None                  # under exam_reveal "close": the last exam's tracks until its bar is final
        self._final = -1                   # the latest week whose bar is known final
        self._pace: float | None = None
        self._dropped: set = set()         # weeks whose "settled" the status service refused as already reported

    def set(self, state: str | None = None, round_index: int | None = None) -> str:
        """As Status.set."""
        if state is not None and state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        with self._lock:
            before = self.state
            if round_index is not None:
                self.round = int(round_index)
            if state is not None and state != before:
                self.state = state
                if state not in ("evaluating", "confirming"):
                    self.job = None
                self.changed.set()
        return before

    def resume(self, round_index: int) -> None:
        self.set("idle" if self.state == "error" else None, round_index)

    def begin(self, kind: str, miner: str | None, cases: int, pack: tuple[str, int, int] | None = None) -> None:
        """A run starts: `kind` of KINDS, of `miner`'s pack (sha-256, block, event) `pack` on `cases` cases; a
        baseline names neither."""
        if kind not in KINDS or not (pack is None and miner is None if kind == "baseline" else _receipt(miner, pack)):
            raise ValueError("a baseline names no miner and no pack; any other run names both")
        with self._lock:
            started = int(self._clock())
            self.job = {"kind": kind, "miner": miner, "done_permille": 0, "started_at": started,
                        "eta_at": None if self._pace is None else started + round(self._pace * cases)}
            if pack is not None:
                self.job.update(pack=str(pack[0]), committed_block=int(pack[1]), event=int(pack[2]))
            self._count = (0, int(cases))
            self.state = "confirming" if kind == "confirm" else "evaluating"
            self.changed.set()

    def advance(self, cases: int) -> None:
        """`cases` more cases of the run under way are done."""
        with self._lock:
            if self.job is None:
                return
            done, total = min(self._count[1], self._count[0] + int(cases)), self._count[1]
            self._count = (done, total)
            self.job["done_permille"] = done_permille(done, total)
            spent = int(self._clock()) - self.job["started_at"]
            if done and spent > 0:
                self.job["eta_at"] = self.job["started_at"] + round(spent * total / done)
            self.changed.set()

    def end(self, set_label: str, skills_micro: dict | None, full: bool, ok: bool, shown: bool = True, *,
            week: int | None = None) -> None:
        """The run under way ended, on the set `set_label`: an exam's `skills_micro` {track: skill in millionths},
        a track missing or None when it has no score (a baseline's: None, and never sent). With `shown` False the
        last result stays the one before (a confirmation run's). An exam's result is labelled `week`, its pack's
        week (module docstring), which it must name; a baseline's is labelled the week under way. A set label,
        skill or week that cannot be sent raises ValueError before anything changes."""
        tracks = self._tracks(skills_micro or {})
        if not (isinstance(set_label, str) and _SET.fullmatch(set_label)):
            raise ValueError("a set label is 1 to 32 of a-z, 0-9, _ and -")
        if week is not None and not _number(week, 10 ** 6):
            raise ValueError("a week is a whole number from 0 to 10^6")
        with self._lock:
            job = self.job
            if job is None:
                return
            if job["kind"] == "exam" and shown and week is None:
                raise ValueError("an exam result is labelled with its pack's week: give week=")
            now = int(self._clock())
            if ok and self._count[1] and now > job["started_at"]:
                self._pace = (now - job["started_at"]) / self._count[1]
            if shown and job["kind"] != "confirm":
                label = int(week) if job["kind"] == "exam" else self.round
                last = {"round": label, "kind": job["kind"], "miner": job["miner"], "set": set_label,
                        "full": bool(full), "ok": bool(ok), "finished_at": now}
                self._held = None
                if job["kind"] == "exam":
                    last.update({k: job[k] for k in V2_PACK})
                    if self.card.exam_reveal == "close" and label > self._final:
                        last["tracks"], self._held = dict.fromkeys(self.card.tracks), tracks
                    else:
                        last["tracks"] = tracks
                self.last = last
            self.job, self.state = None, "idle"
            self.changed.set()

    def _tracks(self, skills: dict) -> dict:
        if not isinstance(skills, dict):
            raise ValueError("skills are {track: skill in millionths}")
        return {t: None if skills.get(t) is None else track_value(skills[t], self.card.decimals)
                for t in self.card.tracks}

    def refused(self, miner: str, reason: str, pack: tuple[str, int, int], set_label: str,
                original: str | None = None, *, week: int) -> None:
        """A pack of `miner` scores nothing for `reason` (one of REFUSED); a copy names `original`. The result is
        labelled `week`, the pack's week (module docstring)."""
        if (reason not in REFUSED or not _receipt(miner, pack) or (original is not None and not is_ss58(original))
                or not (isinstance(set_label, str) and _SET.fullmatch(set_label)) or not _number(week, 10 ** 6)):
            raise ValueError(f"unknown reason {reason!r}, or a miner, pack, original or week that cannot be sent")
        with self._lock:
            self.last = {"round": int(week), "kind": "exam", "miner": miner, "set": set_label, "full": False,
                         "ok": False, "finished_at": int(self._clock()), "refused": reason,
                         "pack": str(pack[0]), "committed_block": int(pack[1]), "event": int(pack[2]),
                         "tracks": self._tracks({})}
            if original is not None:
                self.last["copy_of"] = original
            self._held = None
            if self.job is not None and self.job["miner"] == miner:
                self.job, self.state = None, "idle"
            self.changed.set()

    def bar_final(self, round_index: int) -> None:
        """Week `round_index`'s bar is final (the week closed): under exam_reveal "close", the last exam result's
        tracks held back for that week or an earlier one are sent from now on."""
        if not _number(round_index, 10 ** 6):
            raise ValueError("a week is a whole number from 0 to 10^6")
        with self._lock:
            self._final = max(self._final, round_index)
            if self._held is not None and self.last is not None and self.last["round"] <= self._final:
                self.last["tracks"], self._held = self._held, None
                self.changed.set()

    def settle(self, round_index: int, record_sha256: str, scores_sha256: str) -> None:
        """A week settled: its record's and scores' sha-256, sent until a later week settles (not after the status
        service refused it as already reported). A settled week's bar is final (bar_final)."""
        if not (_number(round_index, 10 ** 6) and all(isinstance(h, str) and _HEX64.fullmatch(h)
                                                       for h in (record_sha256, scores_sha256))):
            raise ValueError("a settled week is its index and two lower-case sha-256 hex digests")
        self.bar_final(round_index)
        with self._lock:
            if round_index in self._dropped:
                return
            self.settled = {"round": int(round_index), "record_sha256": record_sha256, "scores_sha256": scores_sha256}
            self.changed.set()

    def drop_settled(self, round_index: int) -> None:
        """The status service refused this week's "settled" as already reported: it is not sent again."""
        with self._lock:
            self._dropped.add(int(round_index))
            if self.settled is not None and self.settled["round"] == int(round_index):
                self.settled = None
                self.changed.set()

    def drop_result(self, sent: dict) -> bool:
        """The status service refused `sent`, a body's last_result, as not labelled with its pack's week (409
        result-week): it is not sent again. A result that has replaced it since is kept. Returns whether one was
        dropped."""
        with self._lock:
            if self.last is None or not isinstance(sent, dict) or any(
                    self.last.get(k) != sent.get(k) for k in ("round", "kind", "miner", "finished_at", *V2_PACK)):
                return False
            self.last, self._held = None, None
            self.changed.set()
            return True

    def valid(self, body) -> bool:
        return check_v2(body, self.card)

    def body(self, hotkey: str, version: str, ts: int) -> dict:
        with self._lock:
            body = {"v": 2, "hotkey": hotkey, "signer": self.signer, "ts": int(ts), "round": self.round,
                    "state": self.state, "version": version, "contract": self.card.contract,
                    "decimals": self.card.decimals, "netuid": self.card.netuid, "network": self.card.network}
            oldest = self.round - WINDOW_WEEKS          # the status service refuses an older week (409 round-window)
            for name, value in (("job", self.job), ("last_result", self.last), ("settled", self.settled)):
                if value is not None and (name == "job" or value["round"] >= oldest):
                    body[name] = copy.deepcopy(value)
            return body


def host(url: str) -> str:
    """The host of an address, to name it in logs without a path or query that may hold a token."""
    return urllib.parse.urlsplit(url).hostname or "?"


def post(url: str, data: bytes) -> None:
    """POST one heartbeat; raises unless the service took it."""
    request = urllib.request.Request(url, data=data, method="POST", headers={
        "content-type": "application/json", "user-agent": "invoera-validator"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:  # 4xx and 5xx raise HTTPError
        if reply.status not in (200, 202, 204):
            raise RuntimeError(f"the service answered {reply.status}")


class Heartbeat:
    """Sends `status` to `url` from a thread of its own: every INTERVAL seconds, and soon after the state changes.
    `sign(body)` returns the body's signature by `hotkey` ("0x" and 128 hex digits). A heartbeat that fails is not
    sent again, since the next one replaces it, and nothing here can stop or slow the validator."""

    def __init__(self, url: str, status: Status, hotkey: str, version: str, sign, clock=time.time, send=post):
        if not url.startswith(("https://", "http://")):
            raise ValueError("--status-url must be an https:// or http:// address")
        self.url, self.status, self.hotkey, self.version, self.sign = url, status, hotkey, version, sign
        self.clock, self.send_data = clock, send
        self.last_ts, self.failing = 0, False
        self._stop, self._thread = threading.Event(), None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="status-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.status.changed.set()
        if self._thread is not None:
            self._thread.join(TIMEOUT + QUIET + 1)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.send()
            self.status.changed.wait(INTERVAL)
            self.status.changed.clear()
            self._stop.wait(QUIET)

    def send(self) -> bool:
        """Send one heartbeat now; returns whether the service took it."""
        ts = max(int(self.clock()), self.last_ts + 1)  # the service takes only a newer one than the last it took
        body = self.status.body(self.hotkey, self.version, ts)
        if not self.status.valid(body):
            self._failed("this validator's status is not a valid heartbeat (is the hotkey an SS58 address?)")
            return False
        try:
            data = json.dumps({**body, "signature": self.sign(body)}, separators=(",", ":"),
                              ensure_ascii=False).encode("utf-8")
            if len(data) > MAX_BYTES:
                raise ValueError(f"the heartbeat weighs {len(data)} bytes, more than {MAX_BYTES}")
            self.send_data(self.url, data)
        except urllib.error.HTTPError as exc:
            self._refused(exc, body)
            return False
        except Exception as exc:  # the service is down, refused it, or the signer is away: the next one may pass
            self._failed(str(exc)[:200])
            return False
        self.last_ts = ts
        if self.failing:
            log.info("status heartbeats are taken again")
            self.failing = False
        return True

    def _refused(self, exc, body: dict) -> None:
        """The service refused the heartbeat. A 409 "settled-reported" for the week this body's "settled" names makes
        the validator leave that week's "settled" out from now on. A 409 "result-week" for the round this body's
        version 2 last_result names drops that result and sends again at once. Any other refusal is only logged."""
        found = None
        if exc.code == 409:
            try:
                found = conflict(exc.read(4097))
            except Exception:
                found = None
        settled = body.get("settled")
        if found is not None and found[0] == "settled-reported" and settled and settled["round"] == found[1]:
            log.critical("the status service already holds other hashes for week %d: its \"settled\" is no longer sent",
                      found[1])
            self.status.drop_settled(found[1])
            return
        last = body.get("last_result")
        if (found is not None and found[0] == "result-week" and body.get("v") == 2 and last
                and last["round"] == found[1] and self.status.drop_result(last)):
            log.error("the status service puts the pack of the last result in another week than %d: that result is no "
                      "longer sent", found[1])
            return
        self._failed(f"the service answered {exc.code}")

    def _failed(self, why: str) -> None:
        if not self.failing:  # said once, not every INTERVAL seconds
            log.warning("a status heartbeat failed: %s; trying again every %d seconds", why, INTERVAL)
            self.failing = True
