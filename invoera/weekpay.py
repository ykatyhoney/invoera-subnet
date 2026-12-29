"""A settled week's pay, from its files: who is tested, against which references, and what each hotkey earns.

week_result is a pure function of the week's three files, as their strict readers return them (the close file, the
tested file and the scores file), the contract, and the private settings (the base-model miner's coldkey and named
hotkey, and the provider list). It never reads the chain, the clock or a setting of its own, so every validator and
every auditor gets the same result from the same files.

The steps (each a rule of the pay design):

1. Entries: one per hotkey of the slot list at the closing block. A hotkey earns nothing (its `zero` code) when:
   - its coldkey is the subnet owner's (read from the chain at the closing block, in the close file; a week that
     pays refuses a close file without it), or the
     base-model miner's and it is not the miner's named hotkey: `coldkey`, one code for both rules;
   - it has no tested pack: `no-pack`, or the code of its last pack's refusal or failure (the tested file);
   - its tested pack has the digest of another slot hotkey's tested pack with an earlier receipt (block, event),
     or its reference list names its own tested pack (the exact copy of a pack another identity submitted first,
     in any earlier week): `copy`, whatever that champion's run did, with no run needed (the earliest receipt keeps
     the pack; the tested file's writer zeroes such a copy first, invoera.champions.copies);
   - its tested pack was closed because its run, re-run alone, crashed the validator again with no attempt to keep:
     `validator-crash` (a pack whose deadline or memory retry our crashes cut keeps its first attempt: complete);
   - a champion it is measured against was refused and is the root of its lineage: `champion-refused`;
   - its own losses cannot be paid on: the code of the HotkeyFault (pay.HOTKEY_CODES).
   The first rule that applies gives the code, in that order. A loss in a pack's or a champion's rows may be any
   float.hex, NaN, infinite and negative included: such a value is that entry's (a `model-loss` zero, or that
   champion refused), never the week's. Only R0's and the panel's losses must be finite and at least 0 here.
2. Bases: track_base once per paying track, with the week's worlds, R0's losses, the bar's (the panel member the
   scores file names for the track) and every champion of the tested file whose run is complete.
3. A champion is refused for the week when its run is incomplete (both attempts faulted) or track_base refused its
   losses on any paying track. A refused champion that is the root of a hotkey's lineage (none of its own champions
   is still held in the hotkey's list) zeroes that hotkey; one whose own champions are still held is dropped from the
   list and the hotkey is measured against the rest. A champion closed as `validator-crash` is dropped from every list,
   never a zero (the crash is ours). The bar is always in the list.
4. Gains: gain_and_se once per paying track and per name in the hotkey's list, and the reference that gives the
   smallest earned fraction is the hotkey's on that track (ties to the earlier name in the list, the bar first), so a
   lucky reference can only lower pay. A refused reference is never caught and replaced by another.
5. week_pay with those entries and bases. A HotkeyFault zeroes its hotkey and the week is computed again (each pass
   removes one tested entry, so at most one pass more than the slots). A WeekFault fails the week: every share is
   unearned, `failed` holds its code.
6. Faults by code: {code: [hotkeys]} for one alert line per code (alert_lines), with keys shortened to 6+4
   characters. Nothing of the private settings is in the result.

Nothing here is unpickled, and nothing runs in another process: the result is plain data.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from fractions import Fraction

from invoera import pay
from invoera.pay import BAR, Entry, HotkeyFault, PayError, WeekFault
from invoera.weekrecord import canonical

__all__ = ["WeekResult", "week_result", "alert_lines", "fraction_text", "ZERO_CODES", "SMALL_CODES", "STATUSES"]

STATUSES = frozenset({"complete", "incomplete", "validator-crash"})
ZERO_CODES = frozenset({"coldkey", "no-pack", "copy", "validator-crash",   # plus the pack's own codes
                        "champion-refused"})                                # and pay.HOTKEY_CODES
SMALL_CODES = frozenset({"strata-missing", "strata-thin", "no-gain"})
FILES = "files"            # the week's own files disagree with each other: our fault, the week fails

_HEX64 = re.compile(r"[0-9a-f]{64}")
_CODE = re.compile(r"[a-z][a-z0-9-]{0,31}")
_GROUP = re.compile(r"[A-Za-z0-9_-]{1,32}")
_HEXFLOAT = re.compile(r"0x[01]\.[0-9a-f]+p[+-][0-9]{1,4}")
_HEXFLOAT_ANY = re.compile(r"-?0x[01]\.[0-9a-f]+p[+-][0-9]{1,4}|nan|-?inf")   # a model's: pay judges the value
_PANEL = "panel:"
_PACK = "pack:"            # a tested pack's rows and run: its first attempt
_CHAMPION = "champion:"    # a champion's rows and run: the attempt its role keeps
_R0 = "r0"


@dataclass(frozen=True)
class WeekResult:
    """The week's pay in the record's spelling. `hotkeys`: {hotkey: {zero, reference {track: name}, gain {track:
    [G, SE] or None}, earned {track: "p/q"}}} for every slot hotkey (empty on a failed week); `small` {track: {"code", "strata"}};
    `shares` {hotkey: "p/q"}; `unearned` "p/q"; `failed` None or a code. `faults` ({code: [hotkeys]}) and `notes` are
    for the operator's alert only, never for the record."""
    failed: str | None
    hotkeys: dict
    small: dict
    shares: dict
    unearned: str
    faults: dict = field(default_factory=dict)
    notes: tuple = ()


def fraction_text(x: Fraction) -> str:
    """An exact fraction as "p/q" in lowest terms, always with its slash ("0/1", "1/1")."""
    if type(x) is not Fraction:
        raise TypeError("fraction_text takes a Fraction")
    return f"{x.numerator}/{x.denominator}"


def alert_lines(faults: dict) -> list[str]:
    """One line per code, sorted: the code, the count and the hotkeys shortened (6+4 characters)."""
    return [f"{code}: {len(keys)} ({', '.join(pay._short(k) for k in sorted(keys))})"
            for code, keys in sorted(faults.items())]


def _files(cond: bool, message: str) -> None:
    if not cond:
        raise WeekFault(message, FILES)


def _small(contract, bases: dict, small: dict) -> dict:
    """{track: {"code", "strata"}} for the tracks week_pay found paying nobody, from the bases themselves (never from
    its sentences): an expected stratum missing (those strata), one under min_worlds_per_stratum worlds (those), or no
    gain to compute (the strata of fewer than 2 worlds; none when no stratum is warm)."""
    out = {}
    for track in sorted(small):
        expected = contract.tracks[track]["strata"]
        counts = dict(bases[track].worlds.counts)
        missing = [k for k in expected if k not in counts]
        thin = [k for k, n in counts.items() if n < contract.min_worlds_per_stratum]
        if missing:
            code, strata = "strata-missing", missing
        elif thin:
            code, strata = "strata-thin", thin
        else:
            code, strata = "no-gain", [k for k, n in counts.items() if n < 2]
        out[track] = {"code": code, "strata": [list(k) for k in sorted(strata, key=pay._key_text)]}
    return out


def _loss(text, model=False):
    """A loss's float.hex text. R0's and the panel's must be finite and at least 0 (week facts); a model's (`model`: a
    pack's or a champion's) may be any float.hex, and pay's per-entry rule judges its value."""
    spelling = _HEXFLOAT_ANY if model else _HEXFLOAT
    _files(type(text) is str and spelling.fullmatch(text) is not None, "a loss in the scores file is not float.hex")
    value = float.fromhex(text)
    _files(value.hex() == text, "a loss in the scores file is not float.hex")
    return value


def _cells(rows, cases, track, model=False):
    """{case id: {stratum: {part: loss}}} of one owner's rows on one track (`model`: a pack's or a champion's)."""
    out: dict = {}
    for row in rows:
        _files(type(row) is list and len(row) == 5, "a scores row is [case, track, h, part, loss]")
        case_id, row_track, h, part, loss = row
        if row_track != track:
            continue
        _files(type(case_id) is str and case_id in cases, "a scores row names a case the scores file does not hold")
        group = cases[case_id]
        if track == "T3":
            _files(type(h) is int, "a T3 scores row needs its horizon")
            key = (group, h)
        else:
            _files(h is None, "only a T3 scores row has a horizon")
            key = (group,)
        _files(type(part) is str, "a scores row's part is not a name")
        parts = out.setdefault(case_id, {}).setdefault(key, {})
        _files(part not in parts, "a scores row is given twice")
        parts[part] = _loss(loss, model)
    return out


def _read(week, close, tested, scores, base_miner):
    """Check the three files against each other and against the week; return what pay needs. Any fault is ours."""
    for name, obj in (("close", close), ("tested", tested), ("scores", scores)):
        _files(type(obj) is dict and obj.get("week") == week and type(obj.get("week")) is int,
               f"the {name} file is not of week {week}")
    slots = close.get("slots")
    _files(type(slots) is list and all(type(s) is list and len(s) == 3 and type(s[0]) is int
                                       and type(s[1]) is str and type(s[2]) is str for s in slots),
           "the close file's slots are not [uid, hotkey, coldkey]")
    _files(all(0 <= s[0] <= pay.U16_MAX and pay._address(s[1]) and pay._address(s[2]) for s in slots),
           "a slot is not a uid with a hotkey and a coldkey address")
    hotkeys = [s[1] for s in slots]
    _files(len(set(hotkeys)) == len(hotkeys) and len({s[0] for s in slots}) == len(slots),
           "the close file lists a hotkey or a uid twice")
    _files("owner_coldkey" in close, "the close file gives no owner coldkey")
    owner = close["owner_coldkey"]
    _files(owner is None or pay._address(owner), "the close file's owner coldkey is not an address or null")
    _files(tested.get("slots_sha256") == hashlib.sha256(canonical(slots)).hexdigest(),
           "the tested file is not of the close file's slots")
    entries = tested.get("tested")
    _files(type(entries) is list and all(type(t) is dict and type(t.get("hotkey")) is str
                                         and type(t.get("pack_sha256")) is str
                                         and _HEX64.fullmatch(t["pack_sha256"]) is not None for t in entries),
           "the tested file's tested list is not [{hotkey, pack_sha256, ...}]")
    _files(all(type(t.get(k)) is int and t[k] >= 0 for t in entries for k in ("block", "event")),
           "a tested pack's receipt is not (block, event)")
    pack_of = {t["hotkey"]: t["pack_sha256"] for t in entries}
    _files(len(pack_of) == len(entries), "the tested file lists a hotkey twice")
    receipt = {t["hotkey"]: (t["block"], t["event"]) for t in entries}
    _files(len(set(receipt.values())) == len(entries), "two tested packs have one receipt")
    zero = tested.get("zero")
    _files(type(zero) is dict and all(type(c) is str and _CODE.fullmatch(c) for c in zero.values()),
           "the tested file's zero codes are not {hotkey: code}")
    _files(set(pack_of) | set(zero) == set(hotkeys) and not set(pack_of) & set(zero),
           "every slot hotkey must be in exactly one of the tested file's tested and zero")
    references = tested.get("references")
    _files(type(references) is dict and set(references) == set(pack_of),
           "the tested file's references are not one list per tested hotkey")
    lineage = tested.get("lineage")
    _files(type(lineage) is dict and all(type(v) is list and all(type(x) is str for x in v)
                                         for v in lineage.values()), "the tested file's lineage is not {sha: [shas]}")
    for hotkey, names in references.items():
        _files(type(names) is list and names[:1] == [BAR]
               and all(type(n) is str and _HEX64.fullmatch(n) for n in names[1:]) and len(set(names)) == len(names),
               "a reference list is not the bar then distinct pack digests")
        _files(all(n in lineage for n in names[1:]), "a champion has no lineage in the tested file")
    status = scores.get("runs")
    needed = ({_PACK + p for p in pack_of.values()}
              | {_CHAMPION + n for names in references.values() for n in names[1:]})
    _files(type(status) is dict and set(status) == needed and all(type(s) is str and s in STATUSES
                                                                  for s in status.values()),
           "the scores file's runs are not one status per role of each pack of the week's runs")
    _files(all(status[_PACK + p] != "incomplete" for p in pack_of.values()),
           "a tested pack's run cannot be incomplete: a tested pack keeps the answers it gave")
    cases = scores.get("cases")
    _files(type(cases) is dict and all(type(c) is str and type(v) is dict and type(v.get("group")) is str
                                       and _GROUP.fullmatch(v["group"]) for c, v in cases.items()),
           "the scores file's cases are not {case: {label, group}}")
    groups = {c: v["group"] for c, v in cases.items()}
    rows = scores.get("rows")
    _files(type(rows) is dict and all(type(v) is list for v in rows.values()), "the scores file's rows are not lists")
    bars = scores.get("bars")
    _files(type(bars) is dict and all(type(m) is str and _PANEL + m in rows for m in bars.values()),
           "the scores file's bars do not name panel members it holds")
    _files(_R0 in rows, "the scores file has no R0 rows")
    _files(all(p in rows for p, s in status.items() if s == "complete"),
           "the scores file has no rows for a complete run")
    _files(type(base_miner) is tuple and len(base_miner) == 2 and all(pay._address(k) for k in base_miner),
           "the base-model miner must be given as (coldkey, named hotkey)")
    return slots, owner, pack_of, receipt, dict(zero), references, lineage, status, groups, rows, bars


def _failed(fault: WeekFault, notes) -> WeekResult:
    return WeekResult(fault.code, {}, {}, {}, fraction_text(Fraction(1)), {}, tuple(notes) + (f"failed: {fault}",))


def week_result(contract, week: int, close: dict, tested: dict, scores: dict, base_miner: tuple,
                providers=()) -> WeekResult:
    """The week's pay (module docstring). `close`, `tested`, `scores`: the readers' output of close-W.json,
    tested-W.json and scores-W.json; `base_miner`: (its coldkey, its named hotkey); `providers`: pay.Provider items."""
    notes: list = []
    try:
        contract = pay._contract(contract)
        return _settle(contract, week, close, tested, scores, base_miner, providers, notes)
    except WeekFault as fault:
        return _failed(fault, notes)


def _settle(contract, week, close, tested, scores, base_miner, providers, notes) -> WeekResult:
    (slots, owner, pack_of, receipt, zero, references, lineage, status, groups, rows,
     bars) = _read(week, close, tested, scores, base_miner)
    base_coldkey, base_hotkey = base_miner
    first: dict = {}                          # pack digest -> the hotkey of its earliest receipt
    for hotkey in sorted(pack_of, key=receipt.__getitem__):
        first.setdefault(pack_of[hotkey], hotkey)
    codes: dict = {}                          # hotkey -> its zero code
    for _, hotkey, coldkey in sorted(slots):
        if (owner is not None and coldkey == owner) or (coldkey == base_coldkey and hotkey != base_hotkey):
            codes[hotkey] = "coldkey"
        elif hotkey in zero:
            codes[hotkey] = zero[hotkey]
        elif first[pack_of[hotkey]] != hotkey or references[hotkey][1:2] == [pack_of[hotkey]]:
            codes[hotkey] = "copy"
        elif status[_PACK + pack_of[hotkey]] == "validator-crash":
            codes[hotkey] = "validator-crash"
    tracks = pay.paying_tracks(contract)
    open_week = contract.first_week is not None and week >= contract.first_week and bool(tracks)
    _files(owner is not None or not open_week,
           "the close file has no owner coldkey: a week that pays cannot skip the owner's zero rule")
    bases: dict = {}
    names: dict = {}                          # hotkey -> its reference list after the champion rule
    if open_week:
        run = {n: status[_CHAMPION + n] for refs in references.values() for n in refs[1:]}
        champions = sorted(n for n, s in run.items() if s == "complete")
        refused = {n: "incomplete" for n, s in run.items() if s == "incomplete"}
        for track in tracks:
            _files(track in bars, f"{track}: the scores file names no bar")
            r0 = _cells(rows[_R0], groups, track)
            worlds = [(case_id, groups[case_id], strata) for case_id, strata in sorted(r0.items())]
            bases[track] = pay.track_base(contract, track, worlds, _cells(rows[_PANEL + bars[track]], groups, track),
                                          {n: _cells(rows[_CHAMPION + n], groups, track, True) for n in champions})
            for name, why in bases[track].refused:
                refused.setdefault(name, why)
        notes.extend(f"champion {n[:10]} refused for the week ({why})" for n, why in sorted(refused.items()))
        for hotkey in sorted(pack_of):
            if hotkey in codes:
                continue
            refs = references[hotkey]
            held = [n for n in refs[1:] if n not in refused and run[n] != "validator-crash"]
            roots = [n for n in refs[1:] if n in refused and not set(lineage[n]) & set(held)]
            if roots:
                codes[hotkey] = "champion-refused"
            else:
                names[hotkey] = [BAR] + held
    faults: dict = {}
    for hotkey, code in codes.items():
        if code in ("champion-refused", "validator-crash") or (code == "copy" and hotkey not in zero):
            faults.setdefault(code, []).append(hotkey)
    chosen: dict = {}                         # hotkey -> {track: (name, TrackGain)}
    for hotkey in sorted(names):
        try:
            chosen[hotkey] = _references(contract, bases, names[hotkey], rows[_PACK + pack_of[hotkey]], groups)
        except HotkeyFault as fault:
            codes[hotkey] = fault.code
            faults.setdefault(fault.code, []).append(hotkey)
    for _ in range(len(slots) + 2):
        entries = {hotkey: Entry({}, codes[hotkey]) if hotkey in codes
                   else Entry({t: g for t, (_, g) in chosen.get(hotkey, {}).items()}) for _, hotkey, _ in slots}
        try:
            result = pay.week_pay(contract, week, entries, providers, bases if open_week else None)
            break
        except HotkeyFault as fault:
            if fault.hotkey not in entries or fault.hotkey in codes:
                raise WeekFault(f"a hotkey fault the week cannot place: {fault}", fault.code) from None
            codes[fault.hotkey] = fault.code
            faults.setdefault(fault.code, []).append(fault.hotkey)
    else:                                     # every pass removes a tested entry: unreachable
        raise RuntimeError("week_pay did not settle")
    out = {}
    for _, hotkey, _ in sorted(slots, key=lambda s: s[1]):
        picked = chosen.get(hotkey, {}) if hotkey not in codes else {}
        out[hotkey] = {
            "zero": codes.get(hotkey),
            "reference": {t: name for t, (name, _) in sorted(picked.items())},
            "gain": {t: None if g.gain_micro is None else [g.gain_micro, g.se_micro] for t, (_, g) in
                     sorted(picked.items())},
            "earned": {t: fraction_text(e) for t, e in sorted(result.earned.get(hotkey, {}).items())},
        }
    return WeekResult(None, out, _small(contract, bases, result.small),
                      {h: fraction_text(s) for h, s in sorted(result.shares.items())}, fraction_text(result.unearned),
                      {code: sorted(keys) for code, keys in sorted(faults.items())},
                      tuple(notes) + result.notes)


def _references(contract, bases, names, rows, groups) -> dict:
    """{track: (name, TrackGain)}: on each paying track, the reference of the list that gives the smallest earned
    fraction (ties to the earlier name). A HotkeyFault from any call is the hotkey's: it is not caught here."""
    out = {}
    for track, base in bases.items():
        model = _cells(rows, groups, track, True)
        best = None
        for name in names:
            g = pay.gain_and_se(contract, base, name, model)
            e = Fraction(0) if g.gain_micro is None else pay.earned(contract, track, g.gain_micro, g.se_micro)
            if best is None or e < best[0]:
                best = (e, name, g)
        out[track] = (best[1], best[2])
    return out
