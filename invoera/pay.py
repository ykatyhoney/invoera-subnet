"""The world-model pay rule: from each hotkey's scores to its share of the miner emission, exactly.

Every number here is an integer or a Fraction: no float enters a decision, and nothing depends on the platform's
maths, so every validator and every auditor gets the same shares from the same inputs. Losses arrive as floats from
the scorer and are taken exactly (Fraction of the float); everything after that is exact.

The rule, for a week under a WorldContract (only contract.load_world makes one):

1. Gain and its standard error, per hotkey and track. What is the same for every hotkey is given once a week per
   track: track_base takes the week's set of worlds with R0's losses and the bar's, which are the week's own, and the
   champions' (earlier models some hotkeys are measured against), each checked on its own. gain_and_se takes that
   base, the name of the hotkey's reference and the hotkey's model losses only. For each world
   w (one case) and each stratum s the case is scored in (scores.stratum: its group, and for T3 also the horizon),
   with the track's part weights re-weighted over the parts the stratum has:
       d(w, s) = sum over parts k of w_k (ref(w, k) - model(w, k)) / Rbar(s, k)
   where ref is the hotkey's reference (the one the week's code names for it, on the same worlds), and Rbar(s, k)
   the mean R0 loss of part k over the stratum's worlds. The mean of d over a stratum is exactly the hotkey's skill
   minus the reference's skill there. The gain is G = sum over strata of a_s mean_s(d), with a_s = (1 - COLD_WEIGHT)
   / (warm strata) for a warm stratum and COLD_WEIGHT / (cold strata) for a cold one, as scores.track_skills weighs
   them (with no cold stratum the warm ones share 1).
   Worlds are the sampling units and groups the sampling strata. The SE treats each stratum's gain as the ratio of
   two means it is: with u(w, s) = sum over parts k of w_k (Delta(w, k) - g(s, k) r0(w, k)) / Rbar(s, k), where
   Delta = ref - model and g(s, k) = sum of Delta / sum of r0 over the stratum (its own gain ratio on part k), and
   c(w) = sum over the world's strata of a_s u(w, s) / n_s, Var(G) = sum over groups g of n_g / (n_g - 1) x sum over
   the group's worlds of (c(w) - mean_g c)^2 (the linearised variance of a ratio; the gain itself is unchanged).
   G and SE = sqrt(Var) go to micro-units (10^-6 of skill), the gain rounded half to even, SE to the nearest integer
   of the exact square root, ties to even (math.isqrt, no floating point).
   A gain is computed on the base's TrackSet (the worlds, by stratum, with their case ids), and with a stratum of
   fewer than 2 worlds or none warm it is None.
2. The earned fraction (earned): LCB = G - round_half_even(z x SE); e = clip((LCB - min_gain) / (G_full - min_gain),
   0, 1), z the contract's decimal string taken exactly.
3. The week (week_pay): the model pool (1 - data_share) pays each hotkey sum over paying tracks t of
   wt_t x e(h, t) / max(1, sum over hotkeys of e(., t)), wt normalised over the paying tracks (weight and G_full
   both set); never renormalised across hotkeys. Before the contract's first week, or with no paying track, every
   model share is unearned. A paying track pays nobody in a week whose set (track_set) lacks a stratum the contract
   expects for it, or holds one under min_worlds_per_stratum worlds (small_tracks), or whose base has no gain to
   compute; its share is unearned. Every tested hotkey's gain must be of the week's base of its track.
   The providers' part (data_share) pays provider p min(cap, B_p / B_full), B_p its accepted business-weeks this
   week, each business-week counted once: one claimed by two providers counts for neither. When those fractions add
   up to more than 1, every provider's is scaled by the same factor, so the providers take exactly data_share.
   The providers' part reads the provider list only, never the entries.
   Everything not paid is `unearned`, which goes to the base-model miner.
   The family bound behind test_z (at most test_family_alpha a week that any score is paid on luck) rests on at most
   test_slots tested hotkeys, one tested pack each a week: week_pay refuses more tested entries; the caller passes
   one entry per hotkey, for hotkeys that hold a slot.
4. The weights (to_u16): the caller maps hotkeys to their current uids at every weight setting; a share whose
   hotkey has no uid, or cannot be paid, is added to the base-model miner's. to_u16 turns the uid shares into the
   chain's integer weights, with the largest weight exactly 65535 so that a chain that rescales rows to that
   largest weight keeps the row unchanged, and no uid but the base-model miner's above its share.

Faults. Every function checks its own inputs and raises a PayError (one line, for people, of at most MESSAGE_MAX
characters in all, carrying at most TEXT_MAX characters of any value it was given, and `code`, one fixed word per
check, of HOTKEY_CODES or WEEK_CODES, for grouping) on anything it cannot pay on exactly, of one of two kinds. Inputs
are taken by exact type (a dict, list, tuple, str, int or float, never a subclass, and every type compared by
identity) and each value is read once, so no input runs code of its own here: no method of a caller's value or of its
type is ever called. With more than one fault in its inputs, a function raises the same one whatever the order they
were given in: worlds are checked in the order of their case ids, a world's strata in a fixed order, then its parts by
name; entries by hotkey; the provider list and the uid map check by check over every item. A
HotkeyFault comes from what differs from one hotkey to another (its model losses, the reference it is measured
against, its hotkey and entry): on a HotkeyFault the caller drops that entry and computes the week again, without
it. A WeekFault comes from what is the same for the whole week (the contract, the week's set of worlds, R0's and the
bar's losses, the bases and which gain is of which base, the number of tested entries, the provider list, the uid
map): the week pays everything to the base-model miner, with an alert. The two are kept apart by the inputs
themselves: track_base raises only WeekFaults, on the week's own values, and refuses a champion alone, with no
fault, since a champion's losses come from a miner's pack; gain_and_se takes one hotkey's losses and a base and
raises only HotkeyFaults, but for a contract or a base our code did not make. Nothing that differs per entry raises
a WeekFault, so no entry can send the whole week to the base-model miner.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from invoera.contract import HORIZON_MAX, SS58_PREFIX, WorldContract, check_world
from invoera.scores import COLD, COLD_WEIGHT, WEIGHTS
from invoera.status import is_ss58

__all__ = ["PayError", "HotkeyFault", "WeekFault", "TrackSet", "TrackBase", "TrackGain", "Entry", "Provider",
           "WeekPay", "track_set", "track_base", "gain_and_se", "earned", "small_tracks", "week_pay", "to_u16",
           "paying_tracks", "round_half_even", "nearest_sqrt", "BAR", "BUSINESS_ID", "MICRO", "U16_MAX", "TRACKS",
           "HOTKEY_CODES", "WEEK_CODES", "REFUSAL_CODES"]

MICRO = 10 ** 6
U16_MAX = 65535
TRACKS = ("T1", "T2", "T3", "T4")
BUSINESS_ID = re.compile(r"[a-z0-9]{16}")   # a business, as the subnet owner names it when the provider is vetted
BAR = "bar"   # the bar's name among a base's references; no champion may take it

# Every fault carries one of these codes, one per check, so that equal faults can be grouped whatever their message.
HOTKEY_CODES = frozenset({
    "entry-hotkey",        # an entry's hotkey is not an address
    "entry-type",          # an entry is not an Entry
    "entry-gains",         # an entry's gains are not TrackGains by track
    "entry-zero",          # an entry's zero is not a reason or None
    "gain-value",          # a gain or SE is not whole micro-units
    "reference-unknown",   # the base holds no reference of that name
    "reference-refused",   # the reference is a champion the base refused this week
    "model-type",          # the model's losses are not a mapping of case ids
    "model-missing",       # the model gives no losses on some of the week's worlds
    "model-extra",         # the model gives losses on worlds outside the week's set
    "model-strata",        # the model's strata of a world are not the world's
    "model-parts",         # the model's parts of a stratum are not the stratum's
    "model-loss",          # a model loss is not a finite number at least 0
})
WEEK_CODES = frozenset({
    "contract",            # the contract is not load_world's, or changed since
    "track",               # an unknown track
    "sqrt",                # a square root of a negative number
    "set",                 # the week's set is not a list of (case id, group, strata) items
    "case-id",             # a world without a case id of its own
    "group",               # a world's group is not a name
    "no-stratum",          # a world in no stratum
    "stratum",             # a stratum not of its world's group (and, on T3, a horizon)
    "no-world",            # an empty set
    "parts",               # a stratum's parts are not the track's
    "r0-loss",             # an R0 loss is not a finite number at least 0
    "r0-zero",             # R0's total on a part of a stratum is 0
    "bar",                 # the bar's losses do not fit the week's set
    "champions",           # the champions are not a mapping of names (or one takes the bar's name)
    "base",                # a base track_base did not make under this contract, or changed since
    "base-track",          # a base given for another track
    "bases",               # the week's bases are not a mapping of tracks
    "gain-base",           # a tested gain not computed on the week's base of its track
    "sets",                # the week's sets are not a mapping of tracks
    "set-missing",         # a paying track without its TrackSet (or with one track_set did not shape)
    "set-strata",          # a week's set with strata the contract does not expect
    "paying",              # a track that does not pay under the contract
    "week",                # not a week number
    "entries",             # the entries are not a mapping
    "entry-key",           # a key of the entries that is not a string
    "slots",               # more tested entries than test_slots
    "providers",           # the provider list is not a list
    "provider",            # a provider that is not a Provider with two keys
    "hotkey-twice",        # a provider hotkey listed twice
    "coldkey-twice",       # a provider coldkey listed twice
    "business-week",       # a business-week that is not (business id, week number)
    "key-crossed",         # a key that is one provider's hotkey and another's coldkey
    "base-uid",            # the base-model miner's uid is not a uid
    "uid-map",             # the shares are not a mapping of uids
    "uid",                 # a uid that is not 0 to 65535
    "share",               # a share that is not exact and at least 0
    "share-sum",           # shares that add up to more than 1
    "base-share",          # the base-model miner's share is not 1 minus the others'
})
# Why track_base refused a champion (TrackBase.refused): its losses are not a mapping, or do not cover exactly the
# week's worlds, a world's strata, a stratum's parts, or hold a loss that is not a finite number at least 0.
REFUSAL_CODES = frozenset({"mapping", "worlds", "strata", "parts", "loss"})


MESSAGE_MAX = 400   # characters of a fault's whole message
TEXT_MAX = 64       # characters of caller-supplied text a message carries


class PayError(ValueError):
    """Pay that cannot be computed exactly from what was given. The message is one line of printable text, for people,
    of at most MESSAGE_MAX characters whatever built it (a character that does not print is escaped, and a longer
    message is cut, ending in a marker that gives its length); `code` names the check, for grouping."""

    def __init__(self, message: str, code: str):
        text = message if type(message) is str else "<message>"
        if not text.isprintable():
            text = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)
        if len(text) > MESSAGE_MAX:
            mark = f"...[{len(text)} characters]"
            text = text[:MESSAGE_MAX - len(mark)] + mark
        super().__init__(text)
        self.code = code

    def __reduce__(self):
        # Across a process boundary (pickle, a worker pool) a fault keeps its kind, its code and its bounded message,
        # and nothing else: no attribute added later, no note, no cause.
        return type(self), (self.args[0], self.code)


class HotkeyFault(PayError):
    """One entry's own values cannot be paid on: that hotkey gets nothing this week. `hotkey` names it when known."""

    def __init__(self, message: str, code: str, hotkey: str | None = None):
        super().__init__(message, code)
        self.hotkey = hotkey

    def __reduce__(self):
        return type(self), (self.args[0], self.code, self.hotkey)


class WeekFault(PayError):
    """What the week rests on cannot be paid on: everything goes to the base-model miner, with an alert."""


def _week(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise WeekFault(message, code)


def _hot(cond: bool, code: str, message: str, hotkey=None) -> None:
    if not cond:
        raise HotkeyFault(message, code, hotkey if type(hotkey) is str else None)


def _address(x) -> bool:
    return type(x) is str and is_ss58(x, SS58_PREFIX)


_SHOWN_INT = 10 ** 100   # a whole number shown in a message is under this in size (repr refuses very long ones)


def _shown(x, depth: int = 4) -> bool:
    """x is built of exact str, bool, None and int (under _SHOWN_INT in size), in exact tuples and lists, at most
    `depth` deep: its repr is Python's own, and runs no code of the caller's. Reads only exact types (by identity)."""
    kind = type(x)
    if kind is str or kind is bool or x is None:
        return True
    if kind is int:
        return -_SHOWN_INT < x < _SHOWN_INT
    return depth > 0 and (kind is tuple or kind is list) and all(_shown(item, depth - 1) for item in x)


def _text(x) -> str:
    """The repr of caller-supplied text or a value, for a message, cut to TEXT_MAX characters with a marker, so no
    input can make a message long. A value _shown does not accept is "<value>": nothing of its type is called (not
    even its name). Never raises."""
    text = repr(x) if _shown(x) else "<value>"
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX] + f"...[{len(text)} characters]"


def _plain(x, depth: int = 4) -> bool:
    """x is built of exact str, int, bool and None, in exact tuples (hashing or comparing it runs no caller code)."""
    kind = type(x)
    if x is None or kind is str or kind is int or kind is bool:
        return True
    return depth > 0 and kind is tuple and all(_plain(item, depth - 1) for item in x)


def _order(x) -> tuple:
    """A sort key for any value, by its own value for an exact str and its text otherwise: a fixed order that runs no
    code of the caller's."""
    return (0, x, "") if type(x) is str else (1, "", _text(x))


def _int(x) -> bool:
    return type(x) is int


def _short(key: str) -> str:
    return f"{key[:6]}...{key[-4:]}"


def _exact(x) -> Fraction | None:
    """x as a Fraction if it is an exact int (not a bool) or an exact Fraction of exact int parts, else None. Reads
    only exact types: no code of the caller's runs."""
    if type(x) is int:
        return Fraction(x)
    if type(x) is Fraction:
        num, den = x.numerator, x.denominator
        if type(num) is int and type(den) is int and den > 0:
            return Fraction(num, den)
    return None


def round_half_even(x: Fraction) -> int:
    """The integer nearest x, a half to the even one. For values this module made: x is an exact int or Fraction, and
    any other type is a programming error (TypeError, raised without calling into x), not a pay fault."""
    value = _exact(x)
    if value is None:
        raise TypeError("round_half_even takes an exact int or Fraction")
    return round(value)


def nearest_sqrt(x: Fraction) -> int:
    """The integer nearest the square root of x >= 0, exactly, a half to the even one. For values this module made:
    x is an exact int or Fraction, and any other type is a programming error (TypeError, raised without calling into
    x), not a pay fault; a negative x is the WeekFault "sqrt"."""
    value = _exact(x)
    if value is None:
        raise TypeError("nearest_sqrt takes an exact int or Fraction")
    _week(value >= 0, "sqrt", "a square root of a negative number")
    return _sqrt_of_square_sum(value)


def _sqrt_of_square_sum(x: Fraction) -> int:
    # x >= 0 by construction (a sum of squares): nearest_sqrt's rounding, with no check to raise.
    r = math.isqrt(x.numerator // x.denominator)          # r <= sqrt(x) < r + 1
    half = Fraction(r * r + r) + Fraction(1, 4)           # (r + 1/2)^2
    if x < half:
        return r
    if x > half:
        return r + 1
    return r if r % 2 == 0 else r + 1


def _loss(x) -> Fraction | None:
    """A loss taken exactly, or None if it is not a finite number at least 0. Never raises."""
    kind = type(x)
    if not (kind is int or (kind is float and math.isfinite(x))):
        return None
    value = Fraction(x)
    return value if value >= 0 else None


def _contract(contract) -> WorldContract:
    why = "a WorldContract comes only from contract.load_world"
    if type(contract) is WorldContract:            # by identity: nothing of another type is asked anything
        try:
            check_world(contract)
            return contract
        except ValueError as exc:
            why = str(exc)
    raise WeekFault(f"pay needs the contract as contract.load_world made it: {why}", "contract")


def paying_tracks(contract) -> dict[str, Fraction]:
    """{track: its normalised weight} over the tracks whose weight and G_full are both set; empty if none."""
    tracks = _contract(contract).tracks
    paying = {t: tracks[t]["weight_ppm"] for t in TRACKS
              if tracks[t]["weight_ppm"] is not None and tracks[t]["g_full_micro"] is not None}
    total = sum(paying.values())
    return {t: Fraction(w, total) for t, w in paying.items()}


@dataclass(frozen=True)
class TrackSet:
    """The worlds a track was scored on this week: `basis`, a sha-256 of every stratum with the ids of its worlds, and
    `counts`, ((stratum, worlds), ...) sorted. A fact of the week's case set, the same for every hotkey."""
    basis: str
    counts: tuple


@dataclass(frozen=True)
class TrackGain:
    """A hotkey's gain over its reference on one track, in micro-units, the TrackSet it was computed on, its track,
    and `base`, the digest of the TrackBase it was computed on. The gain and SE are None when the base is small (a
    stratum of fewer than 2 worlds, or none warm). Only gain_and_se makes one for pay: a TrackGain built any other
    way is our own code's mistake, and week_pay refuses a tested one that is not of the week's base of its track
    (WeekFault)."""
    gain_micro: int | None
    se_micro: int | None
    worlds: TrackSet
    track: str
    base: str


def _key_text(key: tuple) -> str:
    return json.dumps(list(key), separators=(",", ":"))


def _items(worlds, code: str, what: str) -> list:
    _week(type(worlds) is list or type(worlds) is tuple, code, f"{what} must be a list")
    return list(worlds)

def _track_set(track: str, items) -> TrackSet:
    """items: (case id, group, stratum keys) per world, each already a 3-tuple. Any fault is the week's. Checked in
    a fixed order, whatever the order of the items: every case id first, then world by world in the order of the case
    ids, its group, then its strata in the order of their text."""
    case_ids = [case_id for case_id, _, _ in items]
    seen, twice = set(), set()
    named = all(type(case_id) is str and case_id != "" for case_id in case_ids)
    for case_id in case_ids if named else ():
        (twice if case_id in seen else seen).add(case_id)
    _week(named and not twice, "case-id", f"{track}: every world needs a case id of its own" +
          (f": {_text(min(twice))} is given to more than one" if twice else ""))
    by_stratum: dict = {}
    for case_id, group, keys in sorted(items, key=lambda item: item[0]):    # case ids are distinct strings
        world = _text(case_id)
        _week(type(group) is str, "group", f"{track}: world {world}: its group must be a name")
        _week(bool(keys), "no-stratum", f"{track}: world {world} is in no stratum")
        listed: set = set()
        for key in sorted(keys, key=_text):
            ok = (type(key) is tuple and len(key) == (2 if track == "T3" else 1) and type(key[0]) is str
                  and key[0] == group and (track != "T3" or (_int(key[1]) and 0 < key[1] < HORIZON_MAX)))
            _week(ok, "stratum", f"{track}: world {world}: stratum {_text(key)} is not of its group" +
                  (" and a horizon" if track == "T3" else ""))
            _week(key not in listed, "stratum", f"{track}: world {world}: stratum {_text(key)} is listed twice")
            listed.add(key)
            by_stratum.setdefault(key, []).append(case_id)
    _week(bool(by_stratum), "no-world", f"{track}: no world")
    keys = sorted(by_stratum, key=_key_text)
    text = json.dumps([[list(k), sorted(by_stratum[k])] for k in keys], separators=(",", ":"), ensure_ascii=True)
    return TrackSet(hashlib.sha256(text.encode("ascii")).hexdigest(), tuple((k, len(by_stratum[k])) for k in keys))


def track_set(track: str, worlds) -> TrackSet:
    """The TrackSet of the week's case set on a track, from (case id, group, stratum keys) per world: the same as the
    `worlds` of the track's base on that set."""
    _week(type(track) is str and track in TRACKS, "track", f"unknown track {_text(track)}")
    items = _items(worlds, "set", f"{track}: the week's set")
    _week(all(type(item) is tuple and len(item) == 3 and (type(item[2]) is tuple or type(item[2]) is list)
              for item in items), "set", f"{track}: every world must be (case id, group, stratum keys)")
    return _track_set(track, [(c, g, tuple(k)) for c, g, k in items])

_BASE = object()   # only track_base passes it: a TrackBase built anywhere else is refused


@dataclass(frozen=True)
class TrackBase:
    """What one track's gains rest on in a week, the same for every hotkey: the week's set of worlds with R0's losses
    and the references' losses on them, made by track_base. `worlds` is its TrackSet; `references` the names a gain
    can be measured against, BAR first, then the champions held (sorted); `refused` ((name, code), ...) sorted, the
    champions refused this week and why (a code of REFUSAL_CODES); `small` whether the track has no gain to compute
    this week (a stratum of fewer than 2 worlds, or none warm). Only track_base makes one; gain_and_se and week_pay
    refuse any other, and one whose values changed after it was made (a digest of every value is compared on every
    call)."""
    track: str
    worlds: TrackSet
    references: tuple
    refused: tuple
    small: bool
    _cells: tuple = field(repr=False, compare=False)   # per world: (case id, group, ((stratum, ((part, r0, refs),
    _contract: str = field(repr=False, compare=False)  # ...)), ...)), refs in the order of `references`
    _digest: str = field(default="", repr=False, compare=False)
    _made: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._made is not _BASE:
            raise ValueError("a TrackBase comes only from pay.track_base")


def _canon(x, out: list) -> None:
    """An exact, unambiguous text of a str, int, bool, Fraction or nested tuple of them: strings length-prefixed,
    numbers in hexadecimal (so no decimal conversion limit applies to a very large whole loss)."""
    kind = type(x)
    if kind is tuple:
        out.append("(")
        for item in x:
            _canon(item, out)
        out.append(")")
    elif kind is Fraction:
        num, den = x.numerator, x.denominator
        if type(num) is not int or type(den) is not int:
            raise TypeError("not a value of a base")
        out.append(f"F{num:x}/{den:x};")
    elif kind is bool:
        out.append("B1;" if x else "B0;")
    elif kind is int:
        out.append(f"I{x:x};")
    elif kind is str:
        out.append(f"S{len(x)}:{x}")
    else:
        raise TypeError("not a value of a base")


def _base_digest(track, worlds, references, refused, small, cells, contract_digest) -> str:
    out: list = []
    _canon((track, worlds.basis, worlds.counts, references, refused, small, cells, contract_digest), out)
    return hashlib.sha256("".join(out).encode("utf-8", "surrogatepass")).hexdigest()


def _base(base, contract: WorldContract) -> TrackBase:
    ok = (type(base) is TrackBase and base._made is _BASE and type(base.worlds) is TrackSet
          and type(base._digest) is str and type(base._contract) is str)
    if ok:
        try:
            ok = (_base_digest(base.track, base.worlds, base.references, base.refused, base.small, base._cells,
                               base._contract) == base._digest and base._contract == contract._digest)
        except (TypeError, RecursionError):      # a value changed into one no base holds: not track_base's
            ok = False
    _week(ok, "base", "pay needs the track's base as track_base made it, under this contract")
    return base


def _read_losses(losses, shape: dict):
    """Read {case id: {stratum: {part: loss}}} against `shape` ({case id: {stratum: frozenset of parts}}). Every
    mapping must be an exact dict, every key an exact str (a stratum an exact tuple), and each loss is read once and
    taken exactly. Returns (values, None, None), values {(case id, stratum, part): Fraction}, or (None, kind, where)
    with kind one of "mapping", "extra", "missing", "strata", "parts", "loss" and `where` the worlds (extra,
    missing; in a fixed order) or the (case id, stratum) at fault, the first in the order of case ids, strata and
    parts. Never raises, and runs no code of the caller's."""
    if type(losses) is not dict:
        return None, "mapping", None
    case_ids = list(losses)
    extra = [c for c in case_ids if type(c) is not str or c not in shape]
    if extra:
        return None, "extra", sorted(extra, key=_order)
    missing = sorted(c for c in shape if c not in losses)
    if missing:
        return None, "missing", missing
    values = {}
    for case_id in sorted(shape):
        got = losses[case_id]
        if type(got) is not dict:
            return None, "strata", (case_id, None)
        keys = list(got)
        if not all(type(key) is tuple and _plain(key, 1) for key in keys) or set(keys) != set(shape[case_id]):
            return None, "strata", (case_id, None)
        for key in sorted(shape[case_id], key=_key_text):
            parts = got[key]
            if type(parts) is not dict:
                return None, "parts", (case_id, key)
            names = list(parts)
            if not all(type(part) is str for part in names) or set(names) != shape[case_id][key]:
                return None, "parts", (case_id, key)
            for part in sorted(names):
                value = _loss(parts[part])
                if value is None:
                    return None, "loss", (case_id, key)
                values[case_id, key, part] = value
    return values, None, None


_REFUSAL = {"mapping": "mapping", "extra": "worlds", "missing": "worlds", "strata": "strata", "parts": "parts",
            "loss": "loss"}


def track_base(contract, track: str, worlds, bar, champions=None) -> TrackBase:
    """The week's base on one track (module docstring, step 1), made once for every hotkey.

    `worlds`: one item per world (case) of the week's set on the track, each (case id, group, {stratum: {part: R0's
    loss}}): the world's case id, its sampling group (its scores.case_group), and per stratum it is scored in
    (scores.stratum's key, whose first item is the group) R0's total loss on each part. `bar`: the bar's losses,
    {case id: {stratum: {part: loss}}}, on exactly the same worlds, strata and parts. The set, R0's losses and the
    bar's are the week's own: any fault in them, or in the arguments' shape, is a WeekFault.

    `champions`: {name: losses} in the bar's shape, the earlier models some hotkeys are measured against under the
    champion rule. A champion's losses come from running a miner's pack, so they are never a week fact: each champion
    is checked on its own, and one whose losses do not fit is refused alone (left out, its name and why in
    `refused`), with no fault. Only the mapping itself is ours (string names, none BAR): a WeekFault otherwise.

    Every mapping is an exact dict and every list or tuple of the exact type, and each value is read once: the value
    checked is the value kept. The worlds are kept in the order of their case ids (Python's str order, by code point;
    the set's own check makes case ids unique), so the base and its digest do not depend on the order given."""
    contract = _contract(contract)
    _week(type(track) is str and track in TRACKS, "track", f"unknown track {_text(track)}")
    weights = WEIGHTS[track]
    items = _items(worlds, "set", f"{track}: the week's set")
    _week(all(type(item) is tuple and len(item) == 3 and type(item[2]) is dict and len(item[2]) > 0 for item in items),
          "set", f"{track}: every world must be (case id, group, {{stratum: parts}}) with at least one stratum")
    read = [(item[0], item[1], tuple(item[2].items())) for item in items]   # each world's strata read once
    world_set = _track_set(track, [(c, g, tuple(key for key, _ in strata)) for c, g, strata in read])
    snapshot = {}
    for case_id, group, strata in sorted(read, key=lambda item: item[0]):   # case ids: distinct strings (checked)
        world, r0_of = _text(case_id), {}
        for key, parts in sorted(strata, key=lambda pair: _key_text(pair[0])):   # strata: distinct, checked
            _week(type(parts) is dict and len(parts) > 0, "parts",
                  f"{track}: world {world}: stratum {_text(key)} must give parts of {sorted(weights)}")
            pairs = tuple(parts.items())                                 # each stratum's parts read once
            _week(all(type(part) is str and part in weights for part, _ in pairs), "parts",
                  f"{track}: world {world}: stratum {_text(key)} must give parts of {sorted(weights)}")
            r0_of[key] = {}
            for part, value in sorted(pairs, key=lambda pair: pair[0]):  # part names: distinct strings
                z = _loss(value)
                _week(z is not None, "r0-loss", f"{track}: world {world}: stratum {_text(key)}: {part}: R0's loss "
                                                f"must be a finite number at least 0")
                r0_of[key][part] = z
        snapshot[case_id] = (group, r0_of)
    shape = {case_id: {key: frozenset(parts) for key, parts in r0_of.items()}
             for case_id, (_, r0_of) in snapshot.items()}
    bar_values, kind, _ = _read_losses(bar, shape)
    _week(kind is None, "bar", f"{track}: the bar's losses do not fit the week's set ({_REFUSAL.get(kind)})")
    names_given = list(champions) if type(champions) is dict else None
    _week(champions is None or (names_given is not None and all(type(name) is str and name and name != BAR
                                                                for name in names_given)), "champions",
          f"{track}: champions must map names (not {BAR!r}) to losses")
    held, refused = {}, {}
    for name in sorted(names_given or ()):
        values, why, _ = _read_losses(champions[name], shape)
        if why is None:
            held[name] = values
        else:
            refused[name] = _REFUSAL[why]
    names = (BAR,) + tuple(sorted(held))
    losses = (bar_values,) + tuple(held[name] for name in names[1:])
    cells, by_stratum = [], {}
    for case_id in sorted(snapshot):
        group, r0_of = snapshot[case_id]
        stratum_cells = []
        for key in sorted(r0_of, key=_key_text):
            part_cells = tuple((part, r0_of[key][part], tuple(ref[case_id, key, part] for ref in losses))
                               for part in sorted(r0_of[key]))
            stratum_cells.append((key, part_cells))
            by_stratum.setdefault(key, []).append({part: z for part, z, _ in part_cells})
        cells.append((case_id, group, tuple(stratum_cells)))
    small = (not any(k[0] != COLD for k in by_stratum)) or any(len(m) < 2 for m in by_stratum.values())
    if not small:          # a small track has no gain to compute: its R0 means are never divided by
        for key in sorted(by_stratum, key=_key_text):
            members = by_stratum[key]
            for part in sorted({part for parts in members for part in parts}):
                _week(sum((parts[part] for parts in members if part in parts), Fraction(0)) > 0, "r0-zero",
                      f"{track}: stratum {_text(key)}: R0's mean loss on {part} is 0")
    cells, refused = tuple(cells), tuple(sorted(refused.items()))
    return TrackBase(track, world_set, names, refused, small, cells, contract._digest,
                     _base_digest(track, world_set, names, refused, small, cells, contract._digest), _BASE)

def gain_and_se(contract, base, reference: str, model) -> TrackGain:
    """One hotkey's gain over its reference and the gain's standard error on one track (module docstring, step 1).

    `base`: the week's TrackBase on the track (track_base); `reference`: the name of the reference the week's code
    measures this hotkey against, BAR or a champion's; `model`: the hotkey's model losses, {case id: {stratum: {part:
    loss}}}, on exactly the base's worlds, strata and parts. Every fault in these is the hotkey's (HotkeyFault): a
    reference the base refused this week ("reference-refused") or never held ("reference-unknown"), a world, stratum
    or part missing or extra against the base, a loss that is not a finite number at least 0. The only WeekFaults are
    a contract load_world did not make and a base track_base did not make under that contract: R0's and the
    references' losses are not inputs here, so nothing a hotkey's call holds can fault the week."""
    contract = _contract(contract)
    base = _base(base, contract)
    track, weights = base.track, WEIGHTS[base.track]
    refused = dict(base.refused)
    why = refused.get(reference) if type(reference) is str else None
    _hot(why is None, "reference-refused", f"{track}: reference {_text(reference)} was refused this week ({why})")
    _hot(type(reference) is str and reference in base.references, "reference-unknown",
         f"{track}: the base holds no reference {_text(reference)}")
    ref_at = base.references.index(reference)
    shape = {case_id: {key: frozenset(part for part, _, _ in part_cells) for key, part_cells in stratum_cells}
             for case_id, _, stratum_cells in base._cells}
    values, kind, where = _read_losses(model, shape)     # every mapping an exact dict, each loss read once
    count = len(where) if kind in ("extra", "missing") else 0
    some = ", ".join(_text(c) for c in where[:3]) if kind in ("extra", "missing") else ""
    world = _text(where[0]) if kind in ("strata", "parts", "loss") else ""
    stratum = _text(where[1]) if kind in ("parts", "loss") else ""
    _hot(kind != "mapping", "model-type", f"{track}: the model's losses must map case ids to strata")
    _hot(kind != "extra", "model-extra", f"{track}: the model has losses on {count} worlds outside the week's set "
                                         f"({some})")
    _hot(kind != "missing", "model-missing", f"{track}: the model has no losses on {count} of the week's worlds "
                                             f"({some})")
    _hot(kind != "strata", "model-strata", f"{track}: world {world}: the model must give exactly the world's strata")
    _hot(kind != "parts", "model-parts",
         f"{track}: world {world}: stratum {stratum}: the model must give exactly the stratum's parts")
    _hot(kind != "loss", "model-loss",
         f"{track}: world {world}: stratum {stratum}: the model's loss must be a finite number at least 0")
    by_stratum: dict = {}
    groups: dict = {}
    for n, (case_id, group, stratum_cells) in enumerate(base._cells):   # the base's order, never the model's
        groups.setdefault(group, []).append(n)
        for key, part_cells in stratum_cells:
            exact = {part: (values[case_id, key, part], refs[ref_at], z) for part, z, refs in part_cells}
            by_stratum.setdefault(key, []).append((n, exact))
    if base.small:
        return TrackGain(None, None, base.worlds, track, base._digest)   # small this week (week_pay)
    warm = [k for k in by_stratum if k[0] != COLD]
    cold = [k for k in by_stratum if k[0] == COLD]
    c = {n: Fraction(0) for members in groups.values() for n in members}    # for the variance (ratio term)
    gain = Fraction(0)
    for key, members in by_stratum.items():
        n_s = len(members)
        present = sorted({part for _, parts in members for part in parts})
        r0_sum = {k: sum((parts[k][2] for _, parts in members if k in parts), Fraction(0)) for k in present}
        delta_sum = {k: sum((parts[k][1] - parts[k][0] for _, parts in members if k in parts), Fraction(0))
                     for k in present}
        rbar = {k: r0_sum[k] / n_s for k in present}                       # > 0: track_base checked it
        ratio = {k: delta_sum[k] / r0_sum[k] for k in present}             # the stratum's own gain ratio per part
        total = sum(weights[k] for k in present)
        if key[0] == COLD:
            a = COLD_WEIGHT / len(cold)
        else:
            a = (1 - COLD_WEIGHT if cold else Fraction(1)) / len(warm)
        gain += a * sum((weights[k] / total * ratio[k] for k in present), Fraction(0))
        for n, parts in members:
            u = sum((weights[k] / total * (parts[k][1] - parts[k][0] - ratio[k] * parts[k][2]) / rbar[k]
                     for k in parts), Fraction(0))
            c[n] += a * u / n_s
    var = Fraction(0)
    for members in groups.values():   # each holds at least one stratum's worlds, so at least 2
        n_g = len(members)
        mean = sum((c[n] for n in members), Fraction(0)) / n_g
        var += Fraction(n_g, n_g - 1) * sum(((c[n] - mean) ** 2 for n in members), Fraction(0))
    return TrackGain(round_half_even(gain * MICRO), _sqrt_of_square_sum(var * MICRO * MICRO), base.worlds,
                     track, base._digest)


def small_tracks(contract, sets) -> dict:
    """{track: why} for the paying tracks that pay nobody this week, from the week's TrackSets against the contract:
    an expected stratum missing, or one under min_worlds_per_stratum worlds. A stratum the contract does not expect,
    or a paying track with no TrackSet, is a WeekFault: the set is not the contract's."""
    contract = _contract(contract)
    _week(type(sets) is dict and all(type(track) is str for track in sets), "sets", "sets must map tracks to TrackSets")
    out = {}
    for track in paying_tracks(contract):
        world_set = sets.get(track)
        _week(type(world_set) is TrackSet and type(world_set.basis) is str and type(world_set.counts) is tuple
              and all(type(item) is tuple and len(item) == 2 and type(item[0]) is tuple and _plain(item[0], 1)
                      and _int(item[1]) for item in world_set.counts), "set-missing",
              f"{track}: the week's TrackSet is missing, or not one track_set made")
        expected = set(contract.tracks[track]["strata"])   # a paying track's strata are set (load_world)
        counts = dict(world_set.counts)
        extra = sorted((k for k in counts if k not in expected), key=_key_text)
        _week(not extra, "set-strata",
              f"{track}: the week's set has strata the contract does not expect: {_text(extra)}")
        missing = sorted((k for k in expected if k not in counts), key=_key_text)
        thin = sorted((k for k, n in counts.items() if n < contract.min_worlds_per_stratum), key=_key_text)
        if missing:
            out[track] = f"expected strata missing: {', '.join(_key_text(k) for k in missing)}"
        elif thin:
            out[track] = (f"strata under {contract.min_worlds_per_stratum} worlds: "
                          f"{', '.join(_key_text(k) for k in thin)}")
    return out


def earned(contract, track: str, gain_micro: int, se_micro: int) -> Fraction:
    """The fraction of full pay a gain earns on a paying track (module docstring, step 2)."""
    contract = _contract(contract)
    _week(type(track) is str and track in paying_tracks(contract), "paying",
          f"{_text(track)} does not pay under this contract")
    _hot(_int(gain_micro) and _int(se_micro) and se_micro >= 0, "gain-value",
         "the gain and its SE must be whole micro-units")
    z, delta, full = Fraction(contract.test_z), contract.min_gain_micro, contract.tracks[track]["g_full_micro"]
    lcb = gain_micro - round_half_even(z * se_micro)
    return min(max(Fraction(lcb - delta, full - delta), Fraction(0)), Fraction(1))


@dataclass(frozen=True)
class Entry:
    """One hotkey's week: its gain per track, and `zero` (a reason, or None) when it earns nothing whatever its gains:
    its pack failed or was refused, it failed a quality gate or a veto, or it is on the subnet owner's coldkey (the
    caller decides that from the chain). An entry with `zero` set is not tested: its gains are not read."""
    gains: dict
    zero: str | None = None


@dataclass(frozen=True)
class Provider:
    """One accepted provider: its hotkey and coldkey (the list is keyed by both, never by uid) and the business-weeks
    accepted from it for this week's pay, as (business id, week) pairs; a business id matches BUSINESS_ID."""
    hotkey: str
    coldkey: str
    business_weeks: frozenset


@dataclass(frozen=True)
class WeekPay:
    shares: dict                 # hotkey -> its Fraction of the week's miner emission
    unearned: Fraction           # 1 - sum(shares): the base-model miner's
    earned: dict                 # hotkey -> {track: e}
    business_weeks: dict         # provider hotkey -> B_p as counted
    small: dict = field(default_factory=dict)   # paying track -> why it pays nobody this week
    notes: tuple = field(default=())


def _check_entry(hotkey, entry) -> None:
    _hot(_address(hotkey), "entry-hotkey", "an entry's hotkey is not an address", hotkey)
    _hot(type(entry) is Entry, "entry-type", "an entry must be an Entry", hotkey)
    _hot(type(entry.gains) is dict and all(type(t) is str and t in TRACKS and type(g) is TrackGain
                                           for t, g in entry.gains.items()),
         "entry-gains", "an entry's gains must be TrackGains by track", hotkey)
    _hot(entry.zero is None or type(entry.zero) is str, "entry-zero", "an entry's zero must be a reason or None",
         hotkey)


def week_pay(contract, week: int, entries: dict, providers=(), bases=None) -> WeekPay:
    """The shares of one week (module docstring, step 3). `entries`: hotkey -> Entry, one per hotkey that holds a
    slot; `providers`: Provider items; `bases`: track -> the week's TrackBase (track_base), needed for every paying
    track in an open week. Which tracks pay nobody is a fact of the week's bases, never of one entry. A tested
    entry's gain on a paying track that is not of that track's base is a WeekFault: a hotkey gives only its model's
    losses, so only our own code can pair a gain with another base or track. A key of `entries` that is not a string
    is the week's own map gone wrong (WeekFault); a string that is not an address is that entry's."""
    contract = _contract(contract)
    _week(_int(week) and week >= 0, "week", "week must be a week number")
    _week(type(entries) is dict, "entries", "entries must map hotkeys to Entry")
    pairs = list(entries.items())                       # read once: every later read is of this copy
    _week(all(type(hotkey) is str for hotkey, _ in pairs), "entry-key",
          "an entry's hotkey must be a string: the week's own map of entries is wrong")
    for hotkey, entry in sorted(pairs, key=lambda pair: pair[0]):   # by hotkey: distinct strings (checked)
        _check_entry(hotkey, entry)
    entries = {hotkey: Entry(dict(entry.gains), entry.zero) for hotkey, entry in pairs}
    tested = sorted(h for h, entry in entries.items() if entry.zero is None)
    _week(len(tested) <= contract.test_slots, "slots",
          f"{len(tested)} tested entries, over test_slots {contract.test_slots}: test_z does not cover them")
    notes = []
    tracks = paying_tracks(contract)
    open_week = contract.first_week is not None and week >= contract.first_week
    if not open_week:
        notes.append("closed week: every model share is unearned")
    elif not tracks:
        notes.append("no track pays under this contract")
    small: dict = {}
    if open_week and tracks:
        _week(type(bases) is dict and all(type(track) is str for track in bases), "bases",
              "bases must map the paying tracks to the week's TrackBases")
        week_bases = {}
        for track in tracks:
            week_bases[track] = _base(bases.get(track), contract)
            _week(week_bases[track].track == track, "base-track", f"{track}: the week's base is another track's")
        small = small_tracks(contract, {track: base.worlds for track, base in week_bases.items()})
        for track, base in week_bases.items():
            if base.small and track not in small:
                small[track] = "no gain to compute on the week's set"
        notes.extend(f"{t}: nobody earns on it ({why})" for t, why in sorted(small.items()))
        for hotkey in tested:
            for track in tracks:
                g = entries[hotkey].gains.get(track)
                if g is not None:
                    base = week_bases[track]
                    same = (type(g.track) is str and g.track == track and type(g.base) is str
                            and g.base == base._digest and type(g.worlds) is TrackSet
                            and _plain((g.worlds.basis, g.worlds.counts), 5) and g.worlds == base.worlds)
                    _week(same, "gain-base",
                          f"{track}: the gain of {_short(hotkey)} is not of the week's base: our own code's mistake")
    e: dict = {}
    for hotkey in sorted(entries):
        entry = entries[hotkey]
        if entry.zero is not None:
            notes.append(f"{_short(hotkey)} earns nothing: {_text(entry.zero)}")
        e[hotkey] = {}
        for track in tracks:
            g = entry.gains.get(track)
            if not open_week or track in small or entry.zero is not None or g is None:
                e[hotkey][track] = Fraction(0)
                continue
            try:
                e[hotkey][track] = earned(contract, track, g.gain_micro, g.se_micro)
            except HotkeyFault as exc:
                raise HotkeyFault(f"{track}: {_short(hotkey)}: {exc}", exc.code, hotkey) from None
    model = 1 - Fraction(contract.data_share_ppm, MICRO)
    shares: dict = {}
    for track, wt in tracks.items():
        total = sum((e[h][track] for h in e), Fraction(0))
        for hotkey in e:
            if e[hotkey][track]:
                shares[hotkey] = shares.get(hotkey, Fraction(0)) + model * wt * e[hotkey][track] / max(Fraction(1),
                                                                                                        total)
    # The providers' part reads the provider list only, never the entries: on this chain a third party can make an
    # account another's hotkey (by registering it) or move its own hotkeys under another's coldkey (by a coldkey swap),
    # so no relation between a provider's keys and an entry's is evidence of anything. Whether one party may hold both
    # places is decided when a provider is vetted and listed.
    counted = _business_weeks(providers, notes)
    cap, full = Fraction(contract.provider_cap_ppm, MICRO), contract.provider_full_bweeks
    raw = {hotkey: min(cap, Fraction(b, full)) for hotkey, b in sorted(counted.items())}
    total = sum(raw.values(), Fraction(0))
    if total > 1:
        notes.append(f"the providers' fractions add up to {total}: each is scaled by {1 / total}")
    data = Fraction(contract.data_share_ppm, MICRO)
    for hotkey, part in raw.items():
        if part:
            shares[hotkey] = shares.get(hotkey, Fraction(0)) + data * part / max(Fraction(1), total)
    paid = sum(shares.values(), Fraction(0))
    return WeekPay({h: s for h, s in sorted(shares.items()) if s}, 1 - paid, e, counted, small, tuple(notes))


def _business_weeks(providers, notes: list) -> dict:
    """{provider hotkey: its business-weeks counted}. Any fault in the list is the week's: it reads our own list."""
    items = _items(providers, "providers", "providers")
    _week(all(type(p) is Provider and _address(p.hotkey) and _address(p.coldkey) and p.hotkey != p.coldkey
              and type(p.business_weeks) is frozenset for p in items), "provider",
          "a provider must be a Provider with two keys")
    listed = [(p.hotkey, p.coldkey, p.business_weeks) for p in items]          # read once
    hotkeys, coldkeys = [h for h, _, _ in listed], [c for _, c, _ in listed]
    _week(len(set(hotkeys)) == len(hotkeys), "hotkey-twice", "a provider hotkey is listed twice")
    _week(len(set(coldkeys)) == len(coldkeys), "coldkey-twice",
          "a provider coldkey is listed twice: one provider, one cap")
    _week(not set(hotkeys) & set(coldkeys), "key-crossed",
          "a key is listed as one provider's hotkey and another's coldkey")
    seen: dict = {}
    for hotkey, _, weeks in listed:
        for bw in weeks:
            _week(type(bw) is tuple and len(bw) == 2 and type(bw[0]) is str
                  and BUSINESS_ID.fullmatch(bw[0]) is not None and _int(bw[1]) and bw[1] >= 0,
                  "business-week",
                  "a business-week must be (business id of 16 lowercase letters or digits, week number)")
            seen.setdefault(bw, set()).add(hotkey)
    counted = {hotkey: 0 for hotkey in sorted(hotkeys)}
    claimed_twice = 0
    for bw, by in seen.items():
        if len(by) == 1:
            counted[next(iter(by))] += 1
        else:
            claimed_twice += 1
    if claimed_twice:
        notes.append(f"{claimed_twice} business-weeks claimed by more than one provider count for none")
    return counted


def to_u16(uid_shares: dict, base_uid: int) -> dict:
    """The chain's integer weights from {uid: Fraction share}, the base-model miner's uid included or not (its share
    is 1 minus the others'). With k uids in all, s the shares, and W the sum of the weights returned:

    - the largest weight is exactly 65535, so a chain that rescales every row to a largest weight of 65535 keeps the
      row as it is (the factor is exactly 1);
    - every uid but the base-model miner's gets at most its share: w <= s x W, so a share under one step can get 0;
    - the base-model miner gets every remainder: w_base >= s_base x W, and w_base - s_base x W < k.

    If the base-model miner's share is at least every other's, it gets 65535 and the others floor(s x N), N the
    largest whole number with s x N <= 65535 for each of them and s_base x N + (k - 1) <= 65535. Otherwise the uid of
    the largest share gets 65535, N = 65535 / its share, the others floor(s x N) and the
    base-model miner the ceiling of N minus their sum; if that is over 65535, the first way is used. A chain may also
    refuse a row whose largest weight is over a set share of the row's sum: that limit is the caller's to check."""
    _week(_int(base_uid) and 0 <= base_uid <= U16_MAX, "base-uid", "the base-model miner's uid must be a uid")
    _week(type(uid_shares) is dict, "uid-map", "the shares must map uids to fractions")
    pairs = list(uid_shares.items())
    _week(all(_int(uid) and 0 <= uid <= U16_MAX for uid, _ in pairs), "uid",
          "a uid must be a whole number from 0 to 65535")
    shares = {}
    for uid, s in pairs:
        shares[uid] = _exact(s)
        _week(shares[uid] is not None and shares[uid] >= 0, "share", "a share must be exact and >= 0")
    others = {uid: s for uid, s in shares.items() if uid != base_uid}
    base = 1 - sum(others.values(), Fraction(0))
    _week(base >= 0, "share-sum", "the shares add up to more than 1")
    if base_uid in shares:
        _week(shares[base_uid] == base, "base-share", "the base-model miner's share is not 1 minus the others'")
    k = len(others) + 1
    top = max(others.values(), default=Fraction(0))
    if top > base:
        big_n = Fraction(U16_MAX) / top                  # floor(top x N) = 65535 exactly
        weights = {uid: math.floor(s * big_n) for uid, s in others.items()}
        base_weight = math.ceil(big_n - sum(weights.values()))
        if base_weight <= U16_MAX:
            weights[base_uid] = base_weight
            return dict(sorted(weights.items()))
    limits = [Fraction(U16_MAX) / s for s in others.values() if s > 0]
    if base > 0:
        limits.append(Fraction(U16_MAX - (k - 1)) / base)
    big_n = math.floor(min(limits))
    weights = {uid: math.floor(s * big_n) for uid, s in others.items()}
    weights[base_uid] = U16_MAX
    return dict(sorted(weights.items()))
