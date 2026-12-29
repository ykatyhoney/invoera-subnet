"""A settled week's weight row, and setting it on chain: from the week's shares to the chain's 16-bit row.

A settled week's record gives each hotkey's share of the miner emission (weekpay.week_result) and never a uid. The
row is built again at every weight setting, from the uid map and the coldkeys read then, until the next week
settles, so a share follows its hotkey and the zero rule holds at every setting, not only at the close:

1. week_row: each share goes to its hotkey's uid at this setting, except when the hotkey
   - holds no uid now: `no-uid`;
   - is now on the subnet owner's coldkey (the chain withholds its pay), or on the base-model miner's coldkey and is
     not the miner's named hotkey: `coldkey`;
   - is a listed provider's hotkey that the chain does not show owned by the listed coldkey: `provider-key`.
   Each such share is added to the base-model miner's, which is 1 minus the shares paid. The named hotkey's own
   share is the base-model miner's too (one uid). The base-model miner is paid only while its named hotkey holds a
   uid and is owned by its named coldkey; otherwise its part goes to `no_base_uid`, which the caller gives (where it
   goes in that case is the subnet owner's decision), and with none the row is refused (`no-base`).
   pay.to_u16 turns the uid shares into the row: its largest value is exactly 65535, so the chain keeps the row as
   sent under either consensus mode; no uid but the base-model miner's is above its share; the base-model miner gets
   every rounding remainder. A uid whose value rounds to 0 is left out of the row. A failed week has no shares:
   its row is all-to-base (failed_row), never last week's.
2. set_row: before sending, the chain's own values are read at one block (Gate) and checked (refusal): this
   hotkey's uid, commit-reveal, its permit as the subnet's consensus asks it, the version key, that it names the
   sending account its mechanism weight delegate with no change of its delegates pending, the row's shape (every rule the chain checks
   only when the call runs, where a failure costs the fee: the row's length against SubnetworkN and a Null subnet's
   row cap, every uid below SubnetworkN and holding a hotkey now, at least min(MinAllowedWeights, SubnetworkN)
   entries, the max-weight rule, which on release 601 never refuses), the rate limit and this hotkey's last update,
   and the balance of the sending account (one row's fee above the existential deposit). A row the chain already
   holds is not sent again. The row goes to the sender (the signer process, invoera/signer.py), which reads the gate
   again itself and sends it as call 171, with this release's VERSION_KEY, only when refusal finds nothing. While
   the chain's version key is above VERSION_KEY nothing is sent (`version`): that is how the subnet owner makes
   validators upgrade. A compromised validator can neither choose the version key nor make the sender pay a fee for
   a row the chain would refuse for a reason it can read.
   After sending, one of four outcomes: not sent (the sender's own read refused it), refused when submitted (nothing
   is paid; the pool's code names the reason where it can: the rate limit, the stake threshold, no uid, or its
   catch-all 255), no outcome (never included, or no answer: read back at the next setting), or included, and then
   confirmed only by reading the row back. A read of the chain or a call to the sender that raises, or answers in a
   shape this release does not know, ends the setting too (`unread` or `gate` with nothing sent, or `lost` once the
   row was given to the sender), never as an error. Each outcome has a fixed code and an alert level.
3. set_week_row: steps 1 and 2 at one weight setting, with the uid map and the owner's coldkey read from the chain.
   A row that cannot be built from what the chain shows (the base-model miner cannot be paid and no uid is given for
   its part, or a uid map that is not addresses) ends as a critical setting with nothing sent; last week's row is
   never sent by us in its place.

Everything here is a pure function of its arguments except set_row and set_week_row, which talk to the chain
through the calls of the Chain protocol named in their docstrings. Neither private setting (the base-model miner's
keys, the provider list) appears in a result beyond 6 + 4 characters of a key.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from invoera import VERSION_KEY, pay
from invoera.chain import Gate, Sent
from invoera.pay import U16_MAX, Provider
from invoera.weekrecord import canonical

__all__ = ["Row", "Gate", "Sent", "Setting", "RowError", "week_row", "failed_row", "row_bytes", "set_row",
           "set_week_row", "refusal", "fee_bound", "MOVE_CODES", "SETTING_CODES", "SENT_KINDS", "EXISTENTIAL_RAO",
           "BALANCE_ROWS", "NULL_ROW_BUDGET", "MAX_WEIGHT_LIMIT", "null_row_cap",
           "VERSION_KEY_MAX"]

MOVE_CODES = frozenset({"no-uid", "coldkey", "provider-key"})
SENT_KINDS = frozenset({"unsent", "refused", "lost", "included"})
# Every setting ends on one of these; the level says how loudly (info, warning, critical).
SETTING_CODES = {
    "set": "info",               # the row was sent, included and read back equal
    "held": "info",              # the chain already holds this row: nothing sent
    "wait": "info",              # the rate limit allows a row again in some blocks
    "lost": "warning",           # sent, and no outcome came back: read back at the next setting
    "unread": "warning",         # the chain or the sender did not answer a read: tried again at the next setting
    "gate": "critical",          # the chain's values came in a shape this release does not know: nothing sent
    "no-uid": "critical",        # this hotkey holds no uid
    "commit-reveal": "critical",  # the subnet takes no plain row until its owner turns commit-reveal off
    "permit": "critical",        # this hotkey holds no validator permit
    "version": "critical",       # the chain's version key is above this release's: upgrade
    "delegate": "critical",      # this hotkey does not name the sending account its weight delegate, or a change of
                                 # its delegates is pending
    "row-shape": "critical",     # the row breaks a rule the chain checks only when it runs the call (refusal)
    "no-base": "critical",       # the base-model miner cannot be paid and no uid is given for its part: nothing sent
    "uid-map": "critical",       # the uid map or the owner's coldkey read from the chain are not addresses
    "balance": "critical",       # the sending account cannot pay one row's fee
    "stake": "critical",         # refused when submitted: this hotkey's stake is under the chain's StakeThreshold
    "refused-255": "critical",   # refused when submitted with the pool's catch-all code (set_row lists its causes)
    "refused": "critical",       # refused when submitted for another reason (the pool code is in the detail)
    "failed": "critical",        # included, but the row was not set (the dispatch error is in the detail)
    "mismatch": "critical",      # included, but the row read back is not the one sent
}
EXISTENTIAL_RAO = 500     # the chain's existential deposit (release 601)
BALANCE_ROWS = 20         # alert while the sending account holds less than this many rows' fees above it
VERSION_KEY_MAX = 2 ** 64 - 1
NULL_ROW_BUDGET = 2_500   # a Null subnet's row cap, shared by its mechanisms (mechanism.rs 35-38, release 601)
MAX_WEIGHT_LIMIT = U16_MAX   # release 601: get_max_weight_limit is a const fn returning u16::MAX (misc.rs 599-602)
_SHARE = re.compile(r"(0|[1-9][0-9]*)/([1-9][0-9]*)")


class RowError(ValueError):
    """A row that cannot be built from what was given: only our own inputs can cause one. `code` names the check."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def _need(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise RowError(message, code)


def _short(key: str) -> str:
    return f"{key[:6]}...{key[-4:]}"


@dataclass(frozen=True)
class Row:
    """A weight row: `row` {uid: u16 value}, sorted; `base_uid` the uid that took the base-model miner's part (its
    named hotkey's, or no_base_uid); `moved` {code: [hotkeys]}: the shares added to the base-model miner's part and
    why; `sha256` of row_bytes(row)."""
    row: dict
    base_uid: int
    base_paid: bool
    moved: dict
    sha256: str


def row_bytes(row: dict) -> bytes:
    """The row's canonical bytes: [[uid, value], ...] sorted by uid."""
    return canonical([[uid, value] for uid, value in sorted(row.items())])


def _slots(slots) -> dict:
    """{hotkey: (uid, coldkey)} from the uid map read at this setting: [[uid, hotkey, coldkey], ...]."""
    _need(type(slots) is list and all(type(s) is list and len(s) == 3 and type(s[0]) is int and 0 <= s[0] <= U16_MAX
                                      and type(s[1]) is str and pay._address(s[1]) and type(s[2]) is str
                                      and pay._address(s[2]) for s in slots),
          "slots", "the uid map is not [[uid, hotkey, coldkey], ...] with addresses")
    _need(len({s[0] for s in slots}) == len(slots) and len({s[1] for s in slots}) == len(slots),
          "slots", "the uid map holds a uid or a hotkey twice")
    return {hotkey: (uid, coldkey) for uid, hotkey, coldkey in slots}


def _shares(shares) -> dict:
    """{hotkey: Fraction} from the record's shares {hotkey: "p/q"} (lowest terms, more than 0), summing to at most 1."""
    _need(type(shares) is dict and all(type(h) is str and pay._address(h) and type(s) is str
                                       for h, s in shares.items()),
          "shares", "the shares are not {hotkey: \"p/q\"}")
    out = {}
    for hotkey, text in shares.items():
        m = _SHARE.fullmatch(text)
        _need(m is not None, "shares", "a share is not \"p/q\"")
        value = Fraction(int(m.group(1)), int(m.group(2)))
        _need(f"{value.numerator}/{value.denominator}" == text and 0 < value <= 1, "shares",
              "a share is not in lowest terms, or not more than 0 and at most 1")
        out[hotkey] = value
    _need(sum(out.values(), Fraction(0)) <= 1, "shares", "the shares add up to more than 1")
    return out


def week_row(shares: dict, slots: list, owner_coldkey: str | None, base_miner: tuple, providers=(),
             no_base_uid: int | None = None) -> Row:
    """The row for this setting (module docstring, step 1). `shares`: the settled record's {hotkey: "p/q"}, empty for
    a failed week; `slots`: the uid map and coldkeys read now; `owner_coldkey`: the subnet owner's, read now (None:
    the chain names none); `base_miner`: (its coldkey, its named hotkey); `providers`: pay.Provider items;
    `no_base_uid`: where the base-model miner's part goes while it cannot be paid (a uid of the map), or None."""
    held = _slots(slots)
    paid = _shares(shares)
    _need(owner_coldkey is None or (type(owner_coldkey) is str and pay._address(owner_coldkey)), "owner",
          "the owner coldkey is not an address or None")
    _need(type(base_miner) is tuple and len(base_miner) == 2 and all(type(k) is str and pay._address(k)
                                                                     for k in base_miner),
          "base-miner", "the base-model miner must be given as (coldkey, named hotkey)")
    base_coldkey, base_hotkey = base_miner
    _need(type(providers) in (tuple, list) and all(type(p) is Provider and type(p.hotkey) is str
                                                   and type(p.coldkey) is str for p in providers),
          "providers", "the providers are not Provider items")
    listed = {p.hotkey: p.coldkey for p in providers}
    _need(len(listed) == len(providers), "providers", "a provider hotkey is listed twice")
    at = held.get(base_hotkey)
    base_paid = at is not None and at[1] == base_coldkey and base_coldkey != owner_coldkey
    if base_paid:
        base_uid = at[0]
    else:
        _need(no_base_uid is not None, "no-base",
              "the base-model miner cannot be paid now and no uid is given for its part")
        _need(type(no_base_uid) is int and no_base_uid in {uid for uid, _ in held.values()}, "no-base",
              "the uid given for the base-model miner's part is not a uid of the map")
        base_uid = no_base_uid
    moved: dict = {}
    uid_shares: dict = {}
    for hotkey in sorted(paid):
        if hotkey == base_hotkey:
            continue                                  # the named hotkey's share is the base-model miner's part
        at = held.get(hotkey)
        if at is None:
            code = "no-uid"
        elif (owner_coldkey is not None and at[1] == owner_coldkey) or at[1] == base_coldkey:
            code = "coldkey"
        elif hotkey in listed and listed[hotkey] != at[1]:
            code = "provider-key"
        else:
            _need(at[0] != base_uid, "no-base", "the uid given for the base-model miner's part holds a share")
            uid_shares[at[0]] = paid[hotkey]
            continue
        moved.setdefault(code, []).append(hotkey)
    try:
        row = pay.to_u16(uid_shares, base_uid)
    except pay.PayError as exc:                       # only our own inputs: shares checked above
        raise RowError(f"the row cannot be built: {exc}", "to-u16") from None
    row = {uid: value for uid, value in row.items() if value}   # a zero says nothing: not sent (the top is 65535)
    return Row(row, base_uid, base_paid, moved, hashlib.sha256(row_bytes(row)).hexdigest())


def failed_row(slots: list, owner_coldkey: str | None, base_miner: tuple, no_base_uid: int | None = None) -> Row:
    """A failed week's row: everything to the base-model miner, set explicitly so last week's row never stands."""
    return week_row({}, slots, owner_coldkey, base_miner, (), no_base_uid)


def fee_bound(n: int) -> int:
    """A lower bound, in rao, of one row's fee for a row of n uids sent as the mechanism weight delegate's call, at a
    fee multiplier of 1.0 (release 601 source): the call's weight (750,993,103 + 27,709,327 n ps), the extrinsic base
    weight (108,157,000 ps), at 0.00025 rao per ps; the length at 0.5 rao per byte for about 150 + 4 n bytes; and
    174,000 rao for the weight guard and the nonce."""
    _need(type(n) is int and 1 <= n <= U16_MAX + 1, "n", "a row holds 1 to 65536 uids")
    weight = Fraction(750_993_103 + 27_709_327 * n + 108_157_000) / 4000
    return math.ceil(weight) + math.ceil(Fraction(150 + 4 * n, 2)) + 174_000


@dataclass(frozen=True)
class Setting:
    """One weight setting: `code` of SETTING_CODES and its `level`; `block` the gate's; the row's `sha256`;
    `detail` one line; `alerts` [(level, line)]; `record` what the state file keeps."""
    code: str
    level: str
    block: int | None
    sha256: str
    detail: str
    alerts: tuple = field(default=())
    record: dict = field(default_factory=dict)


def _count(x, top: int = VERSION_KEY_MAX) -> bool:
    return type(x) is int and 0 <= x <= top


def _gate(gate) -> Gate:
    """`gate` when every field has the shape this release knows, else RowError (code "gate") naming the first field
    that does not and its type. set_row turns that into a Setting: the gate is the chain's answer."""
    if type(gate) is not Gate:
        raise RowError(f"the chain's gate is a {type(gate).__name__}, not a Gate", "gate")
    checks = (("uid", gate.uid is None or _count(gate.uid, U16_MAX)), ("block", _count(gate.block)),
              ("commit_reveal", type(gate.commit_reveal) is bool), ("rate_limit", _count(gate.rate_limit)),
              ("last_update", _count(gate.last_update)), ("permit", type(gate.permit) is bool),
              ("version_key", _count(gate.version_key)), ("balance", _count(gate.balance)),
              ("min_weights", _count(gate.min_weights, U16_MAX)), ("n", _count(gate.n, U16_MAX + 1)),
              ("unregistered", type(gate.unregistered) is tuple
               and all(_count(u, U16_MAX) for u in gate.unregistered)),
              ("delegate", type(gate.delegate) is bool), ("delegate_pending", type(gate.delegate_pending) is bool),
              ("owner_uid", gate.owner_uid is None or _count(gate.owner_uid, U16_MAX)),
              ("consensus", gate.consensus in ("Yuma", "Null")), ("mechanisms", _count(gate.mechanisms, 255)))
    bad = next((name for name, ok in checks if not ok), None)
    _need(bad is None, "gate", f"the chain's gate holds a {bad} this release does not know (a "
                               f"{type(getattr(gate, bad or 'uid')).__name__})")
    return gate


def null_row_cap(mechanisms: int) -> int:
    """A Null subnet's longest row: NULL_ROW_BUDGET shared by its mechanisms, at least 1 (max_null_weights_per_row,
    weights.rs 167-174; a count of 0 divides to 0, then 1)."""
    return max(NULL_ROW_BUDGET // mechanisms if mechanisms else 0, 1)


def _self_weight(gate: Gate, row: dict) -> bool:
    """The chain's is_self_weight (weights.rs 1625-1636): one entry, on this hotkey's own uid."""
    return len(row) == 1 and gate.uid in row


def _permitted(gate: Gate, row: dict) -> bool:
    """The chain's has_set_weights_permit (weights.rs 1553-1563): under Null a validator permit, always (checked in
    the pool too); under Yuma a permit, or this hotkey holds the subnet owner hotkey's uid, or the row is a single
    entry on its own uid (checked only when the call runs, so a fee is paid if it fails)."""
    if gate.consensus == "Null":
        return gate.permit
    return gate.permit or gate.uid == gate.owner_uid or _self_weight(gate, row)


def _max_weight_limited(gate: Gate, row: dict) -> bool:
    """The chain's max-weight rule (weights.rs 1245-1258, 1608-1622), on the values as stored: a self-weight row
    passes; under Null the largest value times 65535 is at most the sum times the limit; under Yuma a limit of
    u16::MAX passes. On release 601 the limit is the constant u16::MAX, so the rule never refuses a row: under Null
    it reads max <= sum. A Yuma limit under u16::MAX is checked by the chain on fixed-point normalised values that
    this release does not reproduce, so such a row is not sent."""
    if _self_weight(gate, row):
        return True
    if gate.consensus == "Null":
        return max(row.values(), default=0) * U16_MAX <= sum(row.values()) * MAX_WEIGHT_LIMIT
    return MAX_WEIGHT_LIMIT == U16_MAX


STANDING = ("no-uid", "commit-reveal", "permit", "version")    # about this hotkey and release, whatever the row
REFUSALS = STANDING + ("delegate", "row-shape", "wait", "balance")   # the codes refusal() gives


def refusal(gate: Gate, row: dict) -> tuple[str, str] | None:
    """Why the chain would not take `row` ({uid: value}) now, from `gate` read with the row's uids: (code of
    SETTING_CODES, one line), checked in this order: no-uid, commit-reveal, permit, version, delegate, row-shape,
    wait, balance. None when it may be sent. The validator checks it before asking the sender; the sender checks it again
    on its own read before it pays a fee.

    Every rule the chain applies to call 171 only when the call runs (weights.rs 1154-1260), where a failure is
    included and its fee paid, is checked here as the chain checks it: the permit (_permitted); at most SubnetworkN
    entries; under Null at most null_row_cap entries; every uid below SubnetworkN and holding a hotkey; no uid twice
    (a dict holds each once, and the sender sends its keys); at least min(MinAllowedWeights, SubnetworkN) entries,
    the minimum capped by null_row_cap under Null, unless the row is a single entry on this hotkey's own uid
    (check_length, weights.rs 1565-1592); the max-weight rule (_max_weight_limited); the version key: the row is
    sent with this release's VERSION_KEY, which the chain takes when its own key is 0 or not above it
    (check_version_key, weights.rs 1487-1493). The stake rule is not: the
    stake it compares is computed from several maps with fixed-point rounding (lib.rs 4794-4805), and the pool runs
    the same check first, so a hotkey under the threshold is refused when submitted, with nothing paid (`stake`)."""
    gate = _gate(gate)
    if gate.uid is None:
        return "no-uid", "this hotkey holds no uid"
    if gate.commit_reveal:
        return "commit-reveal", "commit-reveal is on: the subnet owner must turn it off before a row can be set"
    if not _permitted(gate, row):
        return "permit", "this hotkey holds no validator permit"
    if gate.version_key and VERSION_KEY < gate.version_key:
        return "version", (f"the chain's version key {gate.version_key} is above this release's {VERSION_KEY}: "
                           f"upgrade")
    if not gate.delegate:
        return "delegate", "this hotkey does not name the sending account its weight delegate"
    if gate.delegate_pending:
        return "delegate", "a change of this hotkey's weight delegates is pending"
    if len(row) > gate.n:
        return "row-shape", f"the row holds {len(row)} uids and the subnet {gate.n}"
    null = gate.consensus == "Null"
    cap = null_row_cap(gate.mechanisms)
    if null and len(row) > cap:
        return "row-shape", f"the row holds {len(row)} uids and a Null subnet's row at most {cap}"
    beyond = sum(1 for uid in row if uid >= gate.n)
    if beyond:
        return "row-shape", f"{beyond} uids of the row are not below the subnet's {gate.n}"
    if gate.unregistered:
        return "row-shape", f"{len(gate.unregistered)} uids of the row hold no hotkey now"
    need = min(min(gate.min_weights, cap) if null else gate.min_weights, gate.n)
    if len(row) < need and not _self_weight(gate, row):
        return "row-shape", f"the row holds {len(row)} uids and the chain asks for at least {need}"
    if not _max_weight_limited(gate, row):
        return "row-shape", "the row breaks the chain's max-weight rule"
    left = gate.last_update + gate.rate_limit - gate.block
    if left > 0:
        return "wait", f"the rate limit allows a row in {left} blocks"
    fee = fee_bound(len(row))
    if gate.balance < EXISTENTIAL_RAO + fee:
        return "balance", (f"the sending account holds {gate.balance} rao, under one row's fee ({fee}) above the "
                           f"existential deposit")
    return None


def _done(code: str, week: int, row: Row | None, block, detail: str, alerts=()) -> Setting:
    level = SETTING_CODES[code]
    if level != "info":
        alerts = ((level, f"weights week {week}: {code}: {detail}"),) + tuple(alerts)
    sha = "" if row is None else row.sha256
    record = {"week": week, "block": block, "row_sha256": sha or None, "outcome": code}
    return Setting(code, level, block, sha, detail, tuple(alerts), record)


class _Unanswered(Exception):
    """A call to the chain or the sender raised: `name` the error's type (its text may hold an endpoint)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


def _ask(call, *args):
    """call(*args), with any error it raises (a node or the signer that does not answer, or answers an error) turned
    into _Unanswered. RowError, which only our own inputs cause, still raises."""
    try:
        return call(*args)
    except RowError:
        raise
    except Exception as exc:
        raise _Unanswered(type(exc).__name__) from None


def set_row(chain, week: int, row: Row) -> Setting:
    """Set `row` for `week` (module docstring, step 2) through `chain`: weights_gate(uids) -> Gate, weight_row(uid) ->
    {uid: value}, send_row(row) -> Sent. Never raises for what the chain answers, nor when it gives no answer: a read
    that raises ends as `unread` (nothing sent, or the row included and not read back), a gate of a shape this
    release does not know as `gate` (nothing sent), a send that raises or answers in such a shape as `lost` (read
    back at the next setting). The same row set again is harmless, so a setting cut by a crash is simply run
    again."""
    _need(type(row) is Row, "row", "the row is not a Row")
    _need(type(week) is int and week >= 0, "week", "week must be a week number")
    alerts: list = [("warning", f"weights week {week}: {code}: {len(keys)} hotkeys' shares to the base-model "
                                f"miner ({', '.join(_short(k) for k in keys[:3])})")
                    for code, keys in sorted(row.moved.items())]
    if not row.base_paid:
        alerts.append(("critical", f"weights week {week}: the base-model miner cannot be paid; its part goes to "
                                   f"uid {row.base_uid}"))
    try:
        answer = _ask(chain.weights_gate, tuple(row.row))
    except _Unanswered as exc:
        return _done("unread", week, row, None, f"nothing sent: the chain's values could not be read ({exc.name})",
                     alerts)
    try:
        gate = _gate(answer)
    except RowError as exc:                           # the chain's answer, not our input
        return _done("gate", week, row, None, f"nothing sent: {exc}", alerts)
    found = refusal(gate, row.row)
    if found is not None and found[0] in STANDING:
        return _done(found[0], week, row, gate.block, found[1], alerts)
    try:
        held = _ask(chain.weight_row, gate.uid)
    except _Unanswered as exc:
        return _done("unread", week, row, gate.block, f"nothing sent: the row the chain holds could not be read "
                                                      f"({exc.name})", alerts)
    if held == row.row:
        return _done("held", week, row, gate.block, "the chain already holds this row", alerts)
    if found is not None:
        return _done(found[0], week, row, gate.block, found[1], alerts)
    fee = fee_bound(len(row.row))
    if gate.balance < EXISTENTIAL_RAO + BALANCE_ROWS * fee:
        alerts.append(("warning", f"weights week {week}: the sending account holds {gate.balance} rao, under "
                                  f"{BALANCE_ROWS} rows' fees"))
    try:
        sent = _ask(chain.send_row, dict(row.row))
    except _Unanswered as exc:
        return _done("lost", week, row, gate.block, f"given to the sender, no outcome came back ({exc.name}): read "
                                                    f"back at the next setting", alerts)
    if type(sent) is not Sent or sent.kind not in SENT_KINDS:
        return _done("lost", week, row, gate.block, "given to the sender, whose answer has a shape this release does "
                                                    "not know: read back at the next setting", alerts)
    if sent.kind == "unsent":
        code = sent.error if sent.error in REFUSALS else "refused"
        return _done(code, week, row, gate.block, f"not sent: the sender's own read of the chain found {code}",
                     alerts)
    if sent.kind == "refused":
        code = sent.code if type(sent.code) is int else None
        if code == 6:                                 # the rate limit, counted by the chain from a later update
            return _done("wait", week, row, gate.block, "refused when submitted: the rate limit (6)", alerts)
        if code == 1:                                 # NotEnoughStakeToSetWeights, on this hotkey (not the owner's)
            return _done("stake", week, row, gate.block, "refused when submitted: this hotkey's stake is under the "
                                                         "chain's StakeThreshold (1)", alerts)
        if code == 19:                                # HotKeyNotRegisteredInSubNet
            return _done("no-uid", week, row, gate.block, "refused when submitted: this hotkey holds no uid (19)",
                         alerts)
        if code == 255:
            # The pool's catch-all (BadRequest) for call 171 on release 601, one of: the sender is not this hotkey's
            # mechanism weight delegate, or this hotkey holds no uid (MechWeightDelegate, Uids); a delegate change
            # for this hotkey is pending (the delegate purge and move queues); the hotkey-owner policy refuses the
            # sender; commit-reveal is on; no validator permit under Null; the row is longer than a Null subnet's
            # row cap; mechanism 0 does not exist. The code alone does not say which.
            return _done("refused-255", week, row, gate.block, "refused when submitted with the pool's catch-all "
                                                               "code (255)", alerts)
        name = f" ({str(sent.error)[:64]})" if sent.error else ""
        return _done("refused", week, row, gate.block, f"refused when submitted, pool code {code}{name}", alerts)
    if sent.kind == "lost":
        return _done("lost", week, row, gate.block, "sent, never included: tried again at the next setting", alerts)
    if sent.error is not None:
        return _done("failed", week, row, sent.block, f"included, not set: {str(sent.error)[:64]}", alerts)
    try:
        back = _ask(chain.weight_row, gate.uid)
    except _Unanswered as exc:
        return _done("unread", week, row, sent.block, f"included, and the row could not be read back ({exc.name}): "
                                                      f"read back at the next setting", alerts)
    if back != row.row:
        return _done("mismatch", week, row, sent.block, "included, but the row read back differs", alerts)
    return _done("set", week, row, sent.block, f"set and read back: {len(row.row)} uids", alerts)


def set_week_row(chain, week: int, shares: dict, base_miner: tuple, providers=(),
                 no_base_uid: int | None = None) -> Setting:
    """Build the row for `week` from its settled `shares` ({} for a failed week) with the uid map (neurons()) and the
    owner's coldkey (owner_coldkey()) read from `chain` now, and set it (module docstring, step 3). What the chain
    shows never raises: a row that cannot be built from it is a critical Setting ("no-base", "uid-map") with
    nothing sent, and a read that raises is `unread`. Our own inputs (`shares`, `base_miner`, `providers`) of the
    wrong shape raise RowError."""
    _need(type(week) is int and week >= 0, "week", "week must be a week number")
    try:
        slots = [[n.uid, n.hotkey, n.coldkey] for n in _ask(chain.neurons)]
        owner = _ask(chain.owner_coldkey)
    except _Unanswered as exc:
        return _done("unread", week, None, None, f"no row sent: the uid map could not be read ({exc.name})")
    try:
        row = week_row(shares, slots, owner, base_miner, providers, no_base_uid)
    except RowError as exc:
        if exc.code == "no-base":
            return _done("no-base", week, None, None, f"no row sent: {exc}")
        if exc.code in ("slots", "owner"):
            return _done("uid-map", week, None, None, f"no row sent: {exc}")
        raise
    return set_row(chain, week, row)
