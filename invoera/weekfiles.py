"""The world-model week's files: open, close, tested, confirm, scores /2 and the week record /2 (docs/week-files.md).

Each file is one canonical JSON object (weekrecord.canonical: sorted keys, no spaces, a final newline) that names its
format, week, contract version and subnet tree. Each has a writer, which checks every field and returns the bytes,
and a strict reader, which refuses bytes over the file's cap before parsing, a repeated key, anything but the exact
bytes the writer gives for the same content, and a file of another week, contract version or subnet tree. The
readers return plain dicts and lists, in the shapes weekpay.week_result takes. Files are written once
(weekrecord.write_once) under the names FILE_NAMES gives.

A week's files must also agree with each other (check_week): the confirm file with the close file's block and the
open file's list, the tested file with the close file's slots, the scores file with the tested file's packs, and the
record with every file it names by sha-256.

Nothing here reads the chain, the clock or a setting, and nothing is unpickled.
"""
from __future__ import annotations

import hashlib
import re
from fractions import Fraction
from pathlib import Path

from invoera import pay
from invoera.arch.pack import CODES as PACK_CODES
from invoera.contract import HORIZON_MAX, WORLD_VERSION
from invoera.panelfmt import MEMBER_TRACK
from invoera.network import NETWORK_RULE, is_network
from invoera.weekpay import FILES, SMALL_CODES, STATUSES, ZERO_CODES
from invoera.weekrecord import (OUTCOMES, TESTED_RETRY_OUTCOMES, RecordError, _bound, _need, _verified, _week,
                                canonical, index_bytes, write_once)

__all__ = ["OPEN_FORMAT", "CLOSE_FORMAT", "TESTED_FORMAT", "CONFIRM_FORMAT", "SCORES_FORMAT", "RECORD_FORMAT",
           "FILE_NAMES", "CAPS", "EXAM_CODES", "FALLBACKS", "RANK_FALLBACKS", "CHAIN_SOURCES", "FAIL_CODES", "FAIL_CAUSES",
           "SLOTS_MAX", "REFERENCES_MAX", "HOTKEY_ZERO_CODES", "open_bytes", "close_bytes", "tested_bytes",
           "confirm_bytes", "scores_bytes", "record_bytes", "read_open", "read_close", "read_tested", "read_confirm", "read_scores",
           "read_record", "check_week", "write_file", "slots_sha256"]

OPEN_FORMAT = "invoera-week-open/1"
CLOSE_FORMAT = "invoera-week-close/1"
TESTED_FORMAT = "invoera-week-tested/2"
CONFIRM_FORMAT = "invoera-week-confirm/1"
SCORES_FORMAT = "invoera-week-scores/2"
RECORD_FORMAT = "invoera-week-record/2"
FILE_NAMES = {"open": "open-{week}.json", "close": "close-{week}.json", "tested": "tested-{week}.json",
              "confirm": "confirm-{week}.json", "scores": "scores-{week}.json", "record": "week-{week}.json"}
# The most bytes a reader parses, checked before parsing.
CAPS = {"open": 2 ** 20, "close": 2 ** 22, "tested": 2 ** 22, "confirm": 2 ** 20, "scores": 2 ** 31,
        "record": 2 ** 24}

# Closed code lists.
EXAM_CODES = ("no-exam", "exam-refused", "exam-panel")   # a week without an exam: none published, a set refused,
                                                          # a set without its panel
FALLBACKS = (None, "refused", "failed", "fetch")          # why the tested pack is not the hotkey's last ready one
RANK_RULES = ("last", "best_exam")
RANK_FALLBACKS = (None, "no-exam", "exam-panel")          # why "best_exam" ranked as "last" this week
CHAIN_SOURCES = ("own-node", "agreement")
SET_KINDS = ("exam", "confirm")
# A hotkey's zero code (the tested file's zero, the record's hotkeys): weekpay's, a pack refusal's or pay's own.
HOTKEY_ZERO_CODES = frozenset(ZERO_CODES | set(PACK_CODES) | pay.HOTKEY_CODES)
# A week fails only at its bound: a fault of ours (the pay rule's week faults, week files that disagree, no
# confirmation, or simply not settled in time) is a late settle until settle_bound_seconds, then settle_overrun
# applies. failed: "settle-overrun" (switch "fail") or "settle-lost" (switch "carry", a week whose data is lost);
# cause: what held it.
FAIL_CODES = ("settle-overrun", "settle-lost")
FAIL_CAUSES = frozenset(pay.WEEK_CODES | {FILES, "no-confirmation", "not-settled", "no-list"})   # "no-list": no
# honoured pool list holds the week, so it cannot open (invoera/weekopen.py)
SLOTS_MAX = 4096
REFERENCES_MAX = 9          # the bar and at most champions_max (8) champions
LINEAGE_MAX = SLOTS_MAX * (REFERENCES_MAX - 1)   # champions named in one week: at most champions_max per hotkey
RANKS_MAX = SLOTS_MAX * REFERENCES_MAX          # ranked packs (champions.RANKED_MAX): champions_max + 1 per hotkey
_RANK = re.compile(r"(0|-?[1-9][0-9]{0,99})/[1-9][0-9]{0,99}")
SETS_MAX = 64
CASES_MAX = 2 ** 20

_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_BLOCK_HASH = re.compile(r"0x[0-9a-f]{64}")
_LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_CASE = re.compile(r"c_[0-9a-f]{16}")
_GROUP = re.compile(r"[A-Za-z0-9_-]{1,32}")
_PART = re.compile(r"[A-Za-z0-9_-]{1,32}")
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")      # the image's digest only: no registry host, name or tag
_PY_VERSION = re.compile(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}[a-z0-9]{0,8}")
_MACHINE = re.compile(r"[A-Za-z0-9_-]{1,32}")
_FRACTION = re.compile(r"(0|[1-9][0-9]{0,99})/([1-9][0-9]{0,99})")
_HEXFLOAT = re.compile(r"0x[01]\.[0-9a-f]+p[+-][0-9]{1,4}")          # R0's and the panel's: at least 0
_HEXFLOAT_ANY = re.compile(r"-?0x[01]\.[0-9a-f]+p[+-][0-9]{1,4}")     # a pack's or a champion's: any sign
_INT_MAX = 2 ** 53 - 1      # every whole number in a week file is under 2^53, so every port holds it exactly
_MICRO_MAX = 10 ** 15


def _int(x, least: int = 0, most: int = _INT_MAX) -> bool:
    return type(x) is int and least <= x <= most


def _hex64(x) -> bool:
    return type(x) is str and _HEX64.fullmatch(x) is not None


def _keys(obj, keys, what: str) -> None:
    _need(type(obj) is dict and set(obj) == set(keys), f"{what} has exactly the keys {sorted(keys)}")


def _head(obj: dict, fmt: str, what: str) -> None:
    _need(obj["format"] == fmt, f"{what}: format must be {fmt}")
    _week(obj["week"])
    _need(obj["contract_version"] == WORLD_VERSION, f"{what}: contract_version must be {WORLD_VERSION}")
    _need(type(obj["subnet_tree"]) is str and _HEX40.fullmatch(obj["subnet_tree"]) is not None,
          f"{what}: subnet_tree must be 40 lowercase hex digits")
    _subnet(obj, what)


def _subnet(obj: dict, what: str) -> None:
    """The network and netuid a file names: every week file, and the pool's confirmation record (poolfiles)."""
    _need(type(obj["network"]) is str and is_network(obj["network"]), f"{what}: network must be {NETWORK_RULE}")
    _need(_int(obj["netuid"], 0, pay.U16_MAX), f"{what}: netuid must be a subnet id, 0 to {pay.U16_MAX}")


def _for_subnet(network, netuid, what: str) -> dict:
    """The network and netuid a reader is given, as _bound takes them: a file of another subnet is refused."""
    _need(type(network) is str and type(netuid) is int, f"{what} is read for a network and a netuid")
    return {"network": network, "netuid": netuid}


def _block(b, what: str) -> None:
    _need(type(b) is dict and set(b) == {"number", "hash"} and _int(b["number"])
          and type(b["hash"]) is str and _BLOCK_HASH.fullmatch(b["hash"]) is not None,
          f"{what} must be {{number, hash}} (0x and 64 hex digits)")


def _sets(sets, what: str, kinds: bool = False) -> None:
    keys = {"label", "kind", "manifest_sha256"} if kinds else {"label", "manifest_sha256", "count"}
    _need(type(sets) is list and len(sets) <= SETS_MAX and all(
        type(s) is dict and set(s) == keys and type(s["label"]) is str and _LABEL.fullmatch(s["label"])
        and _hex64(s["manifest_sha256"]) and (s["kind"] in SET_KINDS if kinds else _int(s["count"], 1, CASES_MAX))
        for s in sets), f"{what} must be a list of {sorted(keys)}")
    labels = [s["label"] for s in sets]
    order = [(s["kind"], s["label"]) for s in sets] if kinds else labels
    _need(order == sorted(order) and len(set(labels)) == len(labels), f"{what} must be sorted, each label once")


def _fraction(x, what: str, most: Fraction | None = Fraction(1)) -> Fraction:
    m = _FRACTION.fullmatch(x) if type(x) is str else None
    _need(m is not None, f"{what} must be an exact fraction \"p/q\"")
    value = Fraction(int(m[1]), int(m[2]))
    _need(value.numerator == int(m[1]) and value.denominator == int(m[2]), f"{what} must be in lowest terms")
    _need(most is None or value <= most, f"{what} must be at most {most}")
    return value


def slots_sha256(slots) -> str:
    """The sha-256 of a slot list's canonical bytes: how the tested file and the record name the close file's
    slots."""
    return hashlib.sha256(canonical(slots)).hexdigest()


# --- open-W.json --------------------------------------------------------------------------------------------------

_OPEN_KEYS = {"format", "week", "contract_version", "subnet_tree", "network", "netuid",
              "list_sha256", "exam_sha256", "exam", "sets"}


def open_bytes(obj: dict) -> bytes:
    """open-W.json: the week's opening. list_sha256: the pool list in force; exam_sha256: the sha-256 of the
    pool's exam-W.json bytes (null when none was published); exam: null, or the code of a week without an exam
    (EXAM_CODES); sets: the exam sets [{label, manifest_sha256, count}], empty exactly when exam is a code."""
    _keys(obj, _OPEN_KEYS, "an open file")
    _head(obj, OPEN_FORMAT, "an open file")
    _need(_hex64(obj["list_sha256"]), "an open file's list_sha256 must be a sha-256")
    _need(obj["exam_sha256"] is None or _hex64(obj["exam_sha256"]), "exam_sha256 must be null or a sha-256")
    _need(obj["exam"] is None or obj["exam"] in EXAM_CODES, f"exam must be null or one of {list(EXAM_CODES)}")
    _sets(obj["sets"], "an open file's sets")
    _need((obj["exam"] is None) == bool(obj["sets"]), "an open file has exam sets exactly when exam is null")
    _need((obj["exam_sha256"] is None) == (obj["exam"] == "no-exam"),
          "exam_sha256 is null exactly when no exam record was published (exam \"no-exam\")")
    return canonical(obj)


# --- close-W.json -------------------------------------------------------------------------------------------------

_CLOSE_KEYS = {"format", "week", "contract_version", "subnet_tree", "network", "netuid",
               "closing_block", "slots", "owner_coldkey",
               "chain_source", "chain_disagreement"}


def close_bytes(obj: dict) -> bytes:
    """close-W.json: the closing block and what the chain showed at it. slots: [[uid, hotkey, coldkey]] sorted by
    uid, no uid or hotkey twice; owner_coldkey: the subnet owner's coldkey, always present, null only when the chain
    shows no owner (a week that pays then fails as "files"); chain_source: "own-node" or "agreement" (two public
    endpoints: agreement, not proof); chain_disagreement: whether a second source disagreed and the settle went ahead
    on our own node's facts."""
    _keys(obj, _CLOSE_KEYS, "a close file")
    _head(obj, CLOSE_FORMAT, "a close file")
    _block(obj["closing_block"], "closing_block")
    slots = obj["slots"]
    _need(type(slots) is list and len(slots) <= SLOTS_MAX and all(
        type(s) is list and len(s) == 3 and _int(s[0], 0, pay.U16_MAX) and pay._address(s[1]) and pay._address(s[2])
        for s in slots), "slots must be [[uid, hotkey, coldkey]] with SS58 addresses")
    uids = [s[0] for s in slots]
    _need(uids == sorted(set(uids)), "slots must be sorted by uid, each uid once")
    _need(len({s[1] for s in slots}) == len(slots), "a hotkey holds one slot")
    _need(obj["owner_coldkey"] is None or pay._address(obj["owner_coldkey"]),
          "owner_coldkey must be an SS58 address or null")
    _need(obj["chain_source"] in CHAIN_SOURCES, f"chain_source must be one of {list(CHAIN_SOURCES)}")
    _need(type(obj["chain_disagreement"]) is bool, "chain_disagreement must be true or false")
    return canonical(obj)


# --- tested-W.json ------------------------------------------------------------------------------------------------

_TESTED_KEYS = {"format", "week", "contract_version", "subnet_tree", "network", "netuid",
                "slots_sha256", "rank_rule", "rank_fallback",
                "tested", "zero", "references", "lineage", "ranks", "cut"}
_ENTRY_KEYS = {"hotkey", "pack_sha256", "block", "event", "fallback"}


def tested_bytes(obj: dict) -> bytes:
    """tested-W.json: the frozen tested set, written before any confirmation byte exists. tested: [{hotkey,
    pack_sha256, block, event, fallback}] sorted by hotkey; zero: {hotkey: code} for the slot hotkeys without a
    tested pack; references: {tested hotkey: ["bar", champion pack sha-256, ...]}; lineage: {champion sha-256: [its
    own champions among the packs named next to it in some list]}; ranks: {sha-256: [tier, "numerator/denominator"]},
    the exact ranking input of every champion taken by rank and of each hotkey's strongest pack left out
    (invoera.champions), each list's champions in its order; cut: {tested hotkey: [how many packs it could be
    measured against, the strongest left out or null]}; slots_sha256: the close file's slots; rank_rule and
    rank_fallback: how the pack was chosen. Every count is bounded by the slots: no number of packs a miner can
    commit makes a tested file that this refuses."""
    _keys(obj, _TESTED_KEYS, "a tested file")
    _head(obj, TESTED_FORMAT, "a tested file")
    _need(_hex64(obj["slots_sha256"]), "slots_sha256 must be a sha-256")
    _need(obj["rank_rule"] in RANK_RULES, f"rank_rule must be one of {list(RANK_RULES)}")
    _need(obj["rank_fallback"] in RANK_FALLBACKS, f"rank_fallback must be one of {list(RANK_FALLBACKS)}")
    _need(obj["rank_rule"] == "best_exam" or obj["rank_fallback"] is None,
          "rank_fallback is only for rank_rule \"best_exam\"")
    tested = obj["tested"]
    _need(type(tested) is list and len(tested) <= SLOTS_MAX and all(
        type(t) is dict and set(t) == _ENTRY_KEYS and pay._address(t["hotkey"]) and _hex64(t["pack_sha256"])
        and _int(t["block"]) and _int(t["event"], 0, 2 ** 32 - 1) and t["fallback"] in FALLBACKS for t in tested),
        "tested must be [{hotkey, pack_sha256, block, event, fallback}]")
    hotkeys = [t["hotkey"] for t in tested]
    _need(hotkeys == sorted(set(hotkeys)), "tested must be sorted by hotkey, each hotkey once")
    _need(len({t["pack_sha256"] for t in tested}) == len(tested),
          "two hotkeys never have the same tested pack: the later receipt's is refused as a copy")
    zero = obj["zero"]
    _need(type(zero) is dict and len(zero) <= SLOTS_MAX and all(
        pay._address(h) and type(c) is str and c in HOTKEY_ZERO_CODES for h, c in zero.items()),
        "zero must be {hotkey: code}, a code of weekpay.ZERO_CODES, arch.pack.CODES or pay.HOTKEY_CODES")
    _need(not set(zero) & set(hotkeys), "a hotkey is in tested or in zero, never both")
    refs, lineage = obj["references"], obj["lineage"]
    _need(type(refs) is dict and set(refs) == set(hotkeys), "references must hold one list per tested hotkey")
    for names in refs.values():
        _need(type(names) is list and 1 <= len(names) <= REFERENCES_MAX and names[0] == pay.BAR
              and all(_hex64(n) for n in names[1:]) and len(set(names)) == len(names),
              f"a reference list is \"bar\" then at most {REFERENCES_MAX - 1} distinct pack sha-256")
    own = {t["hotkey"]: t["pack_sha256"] for t in tested}
    _need(all(own[h] not in refs[h][2:] for h in hotkeys),
          "a hotkey's tested pack is its champion only first, as the earlier pack it copies exactly")
    _need(type(lineage) is dict and len(lineage) <= LINEAGE_MAX and all(
        _hex64(k) and type(v) is list and all(_hex64(x) for x in v) and v == sorted(set(v)) and k not in v
        for k, v in lineage.items()), "lineage must be {sha-256: [sorted distinct sha-256, not itself]}")
    named = {n for names in refs.values() for n in names[1:]}
    _need(set(lineage) == named, "lineage must hold exactly the champions the references name")
    beside = {n: set() for n in named}
    for names in refs.values():
        for n in names[1:]:
            beside[n].update(names[1:])
    _need(all(set(v) <= beside[k] for k, v in lineage.items()),
          "a champion's lineage holds only packs named next to it in some reference list")
    ranks = obj["ranks"]
    _need(type(ranks) is dict and len(ranks) <= RANKS_MAX and all(
        _hex64(k) and type(v) is list and len(v) == 2 and type(v[0]) is int and v[0] in (0, 1)
        and type(v[1]) is str and _RANK.fullmatch(v[1]) and _rank_value(v[1]) is not None
        for k, v in ranks.items()), 'ranks must be {sha-256: [tier 0 or 1, "n/d" in lowest terms]}')
    cut = obj["cut"]
    _need(type(cut) is dict and set(cut) == set(hotkeys) and all(
        type(c) is list and len(c) == 2 and _int(c[0]) and (c[1] is None or _hex64(c[1])) for c in cut.values()),
        "cut must be {tested hotkey: [a count, the strongest pack left out or null]}")
    taken: set = set()
    for h in hotkeys:
        ranked = refs[h][2:] if refs[h][1:2] == [own[h]] else refs[h][1:]
        _need(all(n in ranks for n in ranked), "every champion but an exact copy's own pack has a ranking input")
        count, left = cut[h]
        _need(left not in refs[h] and (left is None) == (count == len(ranked)) and count >= len(ranked),
              "a hotkey's cut counts its ranked champions and names a pack left out exactly when there is one")
        order = ranked + ([left] if left is not None else [])
        _need(all(n in ranks for n in order), "the strongest pack left out has a ranking input")
        keys = [(-_rank_value(ranks[n][1]), ranks[n][0]) for n in order]
        _need(keys == sorted(keys), "a reference list's champions are in the order of their ranking inputs, "
                                    "and none is weaker than the pack left out")
        taken.update(order)
    _need(set(ranks) == taken, "ranks holds exactly the champions taken by rank and the packs left out")
    return canonical(obj)


def _rank_value(text: str) -> Fraction | None:
    """A ranking input's exact value, or None unless the text is in lowest terms."""
    num, den = (int(x) for x in text.split("/"))
    value = Fraction(num, den)
    return value if (value.numerator, value.denominator) == (num, den) else None


# --- confirm-W.json -----------------------------------------------------------------------------------------------

_CONFIRM_KEYS = {"format", "week", "contract_version", "subnet_tree", "network", "netuid",
                 "closing_block", "list_sha256",
                 "confirm_sha256", "sets"}


def confirm_bytes(obj: dict) -> bytes:
    """confirm-W.json: the confirmation sets, as checked. closing_block and list_sha256 must equal the close and open
    files' (check_week); confirm_sha256: the sha-256 of the pool's pool-confirm-W.json bytes (invoera/poolfiles.py);
    sets: [{label, manifest_sha256, count}], at least one."""
    _keys(obj, _CONFIRM_KEYS, "a confirm file")
    _head(obj, CONFIRM_FORMAT, "a confirm file")
    _block(obj["closing_block"], "closing_block")
    _need(_hex64(obj["list_sha256"]) and _hex64(obj["confirm_sha256"]),
          "a confirm file's list_sha256 and confirm_sha256 must be sha-256")
    _sets(obj["sets"], "a confirm file's sets")
    _need(bool(obj["sets"]), "a confirm file holds at least one set")
    return canonical(obj)


# --- scores-W.json (format 2) -------------------------------------------------------------------------------------

_SCORES_KEYS = {"format", "week", "contract_version", "subnet_tree", "network", "netuid",
                "cases", "rows", "runs", "attempts", "bars"}
_PANEL, _PACK, _CHAMPION, _R0 = "panel:", "pack:", "champion:", "r0"


def _owner(name) -> str:
    """The kind of a rows owner: r0, panel, pack (a tested pack's kept attempt) or champion (a champion's kept
    attempt)."""
    _need(type(name) is str, "a rows owner is a name")
    if name == _R0:
        return "r0"
    if name.startswith(_PANEL) and name[len(_PANEL):] in MEMBER_TRACK:
        return "panel"
    for prefix, kind in ((_PACK, "pack"), (_CHAMPION, "champion")):
        if name.startswith(prefix) and _hex64(name[len(prefix):]):
            return kind
    raise RecordError(f"a rows owner is r0, panel:<member>, pack:<sha-256> or champion:<sha-256>, not "
                      f"{name[:80]!r}")


def _loss(x, miner: bool) -> bool:
    """A loss as float.hex writes it: finite and at least 0 (no minus sign, -0.0 included) for R0 and the panel (the
    week's facts), as the pay rule reads them; for a pack or a champion any float, nan, inf and -inf included, which
    the pay rule judges for that hotkey alone."""
    if miner and x in ("nan", "inf", "-inf"):
        return True
    if type(x) is not str or (_HEXFLOAT_ANY if miner else _HEXFLOAT).fullmatch(x) is None:
        return False
    value = float.fromhex(x)
    return value.hex() == x and value == value and abs(value) != float("inf")


def _row(row, cases, miner: bool) -> tuple:
    _need(type(row) is list and len(row) == 5, "a scores row is [case, track, h, part, loss]")
    case, track, h, part, loss = row
    _need(type(case) is str and case in cases, "a scores row names a case the scores file does not hold")
    _need(track in pay.TRACKS, "a scores row's track is T1 to T4")
    _need((track == "T3" and _int(h, 1, HORIZON_MAX - 1)) or (track != "T3" and h is None),
          "a T3 row has its horizon (1 to 999999 days), any other row null")
    _need(type(part) is str and _PART.fullmatch(part) is not None, "a scores row's part is a name")
    _need(_loss(loss, miner), "a loss is float.hex as float.hex writes it: of a finite float at least 0 for R0 and "
          "the panel, of any float for a pack or a champion")
    return case, track, -1 if h is None else h, part


def scores_bytes(obj: dict) -> bytes:
    """scores-W.json, format 2 (private): every loss the week's pay is computed from, keyed by owner.

    cases: {case: {label, group}} (a case in one set only); rows: {owner: [[case, track, h, part, loss]]}, owners
    r0, panel:<member>, pack:<sha-256> (the tested role's kept attempt) and champion:<sha-256> (the champion role's
    kept attempt), each owner's rows sorted, no (case, track, h, part) twice; runs: {pack or champion owner: status}
    (complete, incomplete for a champion only, validator-crash; one status over every set); attempts: {that owner:
    {label: [outcome, ...]}}, on each set of the cases how each complete attempt ended (weekrecord.OUTCOMES), in
    order, up to the one the role keeps; bars: {track: panel member of that track}."""
    _keys(obj, _SCORES_KEYS, "a scores file")
    _head(obj, SCORES_FORMAT, "a scores file")
    cases = obj["cases"]
    _need(type(cases) is dict and len(cases) <= CASES_MAX and all(
        type(c) is str and _CASE.fullmatch(c) and type(v) is dict and set(v) == {"label", "group"}
        and type(v["label"]) is str and _LABEL.fullmatch(v["label"]) and type(v["group"]) is str
        and _GROUP.fullmatch(v["group"]) for c, v in cases.items()), "cases must be {case: {label, group}}")
    rows = obj["rows"]
    _need(type(rows) is dict and _R0 in rows, "rows must be {owner: rows}, R0's included")
    kinds = {name: _owner(name) for name in rows}
    for name, items in rows.items():
        _need(type(items) is list, "an owner's rows are a list")
        keys = [_row(r, cases, kinds[name] in ("pack", "champion")) for r in items]
        _need(all(a < b for a, b in zip(keys, keys[1:])), f"{name[:80]}'s rows must be sorted, each row once")
    runs, attempts = obj["runs"], obj["attempts"]
    _need(type(runs) is dict and all(type(k) is str for k in runs), "runs must be {owner: status}")
    for name, status in runs.items():
        kind = _owner(name)
        _need(kind in ("pack", "champion"), "runs are of pack: and champion: owners only")
        _need(status in STATUSES, f"a run's status is one of {sorted(STATUSES)}")
        _need(status != "incomplete" or kind == "champion",
              "a tested pack's run is never incomplete: it keeps the answers it gave")
        _need(status != "complete" or name in rows, "a complete run has its rows")
    _need(all(kinds[n] in ("r0", "panel") or n in runs for n in rows), "every pack and champion owner has a run")
    _need(type(attempts) is dict and set(attempts) == set(runs), "attempts must hold one entry per run")
    labels = {v["label"] for v in cases.values()}
    for name, by_label in attempts.items():
        _need(type(by_label) is dict and set(by_label) == labels,
              "an attempts entry is {label: [outcome, ...]}, one list for each set of the cases")
        status, champion = runs[name], name.startswith(_CHAMPION)
        for ends in by_label.values():
            _need(type(ends) is list and len(ends) <= 2 and all(type(e) is str and e in OUTCOMES for e in ends),
                  f"an attempts list holds at most 2 of {sorted(OUTCOMES)}")
            if status == "complete":
                _need(bool(ends), "a complete run has an attempt on every set")
                if champion:
                    _need(ends[-1] == "done" and "done" not in ends[:-1],
                          "a complete champion keeps its first attempt that ended done")
                else:
                    _need(len(ends) == 1 or ends[0] in TESTED_RETRY_OUTCOMES,
                          "a tested pack has a second attempt only after a first that ended on "
                          f"{sorted(TESTED_RETRY_OUTCOMES) or 'no outcome (none is retried)'}")
        if status == "incomplete":
            _need(any(len(e) == 2 and "done" not in e for e in by_label.values()),
                  "an incomplete champion has two faulted attempts on some set")
    bars = obj["bars"]
    _need(type(bars) is dict and all(t in pay.TRACKS and type(m) is str and MEMBER_TRACK.get(m) == t
                                     and _PANEL + m in rows for t, m in bars.items()),
          "bars must be {track: a panel member of that track with rows}")
    return canonical(obj)


# --- week-W.json (record /2) --------------------------------------------------------------------------------------

_RECORD_KEYS = {"format", "week", "settled", "failed", "cause", "contract_version", "subnet_tree", "network",
                "netuid", "validator_image",
                "platform", "closing_block", "slots_sha256", "list_sha256", "chain_source", "chain_disagreement",
                "sets", "tested", "rank_rule", "rank_fallback", "hotkeys", "bars", "small", "shares", "unearned",
                "carried", "answers_sha256", "scores_sha256", "tested_sha256", "confirm_sha256"}
_HOTKEY_KEYS = {"zero", "reference", "gain", "earned"}


def _platform(p) -> None:
    _need(type(p) is dict and set(p) == {"python", "libmpdec", "decimal", "machine", "bits", "float_repr"}
          and p["decimal"] == "C" and p["bits"] == 64 and p["float_repr"] == "short"
          and all(type(p[k]) is str and _PY_VERSION.fullmatch(p[k]) for k in ("python", "libmpdec"))
          and type(p["machine"]) is str and _MACHINE.fullmatch(p["machine"]) is not None,
          "platform must be detscore.platform_record() of a 64-bit build with C decimal")


def _stratum(k) -> bool:
    return (type(k) is list and 1 <= len(k) <= 2 and type(k[0]) is str and _GROUP.fullmatch(k[0]) is not None
            and (len(k) == 1 or _int(k[1], 1, HORIZON_MAX - 1)))


def record_bytes(obj: dict) -> bytes:
    """week-W.json, format 2: the settled week, published exact (docs/week-files.md lists every field). The pay
    fields are weekpay.WeekResult's (hotkeys, small, shares, unearned); a failed week has none of them, every share
    unearned, and may lack the answers and scores (null)."""
    _keys(obj, _RECORD_KEYS, "a week record")
    _head(obj, RECORD_FORMAT, "a week record")
    _need(obj["settled"] is True, "settled must be true")
    failed = obj["failed"]
    _need(failed is None or (type(failed) is str and failed in FAIL_CODES),
          f"failed must be null or one of {list(FAIL_CODES)}")
    _need((failed is None and obj["cause"] is None) or (failed is not None and type(obj["cause"]) is str
                                                         and obj["cause"] in FAIL_CAUSES),
          "cause is null in a settled week, and in a failed one the code of what held it")
    _need(type(obj["validator_image"]) is str and _IMAGE.fullmatch(obj["validator_image"]) is not None,
          "validator_image must be the image's digest, sha256: and 64 lowercase hex digits")
    _platform(obj["platform"])
    _block(obj["closing_block"], "closing_block")
    _need(_hex64(obj["slots_sha256"]) and _hex64(obj["list_sha256"]), "slots_sha256 and list_sha256 are sha-256")
    _need(obj["chain_source"] in CHAIN_SOURCES and type(obj["chain_disagreement"]) is bool,
          "chain_source is own-node or agreement, chain_disagreement true or false")
    _sets(obj["sets"], "a record's sets", kinds=True)
    tested = obj["tested"]
    _need(type(tested) is list and len(tested) <= SLOTS_MAX and all(
        type(t) is dict and set(t) == _ENTRY_KEYS and pay._address(t["hotkey"]) and _hex64(t["pack_sha256"])
        and _int(t["block"]) and _int(t["event"], 0, 2 ** 32 - 1) and t["fallback"] in FALLBACKS for t in tested),
        "tested must be the tested file's list")
    _need([t["hotkey"] for t in tested] == sorted({t["hotkey"] for t in tested}), "tested is sorted, each hotkey once")
    _need(obj["rank_rule"] in RANK_RULES and obj["rank_fallback"] in RANK_FALLBACKS
          and (obj["rank_rule"] == "best_exam" or obj["rank_fallback"] is None), "rank_rule and rank_fallback as "
          "the tested file's")
    for key in ("tested_sha256",):
        _need(_hex64(obj[key]), f"{key} must be a sha-256")
    for key in ("answers_sha256", "scores_sha256", "confirm_sha256"):
        _need(_hex64(obj[key]) or (failed is not None and obj[key] is None),
              f"{key} must be a sha-256 (null only in a failed week)")
    hotkeys, small, shares, bars = obj["hotkeys"], obj["small"], obj["shares"], obj["bars"]
    unearned = _fraction(obj["unearned"], "unearned")
    _need(type(hotkeys) is dict and type(small) is dict and type(shares) is dict and type(bars) is dict,
          "hotkeys, small, shares and bars are objects")
    if failed is not None:
        _need(not hotkeys and not small and not shares and not obj["carried"] and unearned == 1,
              "a failed week has no hotkeys, small, shares or carried, and every share unearned")
    _need(len(hotkeys) <= SLOTS_MAX and all(pay._address(h) for h in hotkeys), "hotkeys are SS58 addresses")
    for h, e in hotkeys.items():
        _keys(e, _HOTKEY_KEYS, "a hotkey's entry")
        _need(e["zero"] is None or (type(e["zero"]) is str and e["zero"] in HOTKEY_ZERO_CODES),
              "a hotkey's zero is null or a code of weekpay.ZERO_CODES, arch.pack.CODES or pay.HOTKEY_CODES")
        for part in ("reference", "gain", "earned"):
            _need(type(e[part]) is dict and all(t in pay.TRACKS for t in e[part]), f"a hotkey's {part} is by track")
        _need(set(e["reference"]) == set(e["gain"]), "a hotkey has a gain for each reference")
        _need(all(n == pay.BAR or _hex64(n) for n in e["reference"].values()), "a reference is bar or a pack sha-256")
        _need(all(g is None or (type(g) is list and len(g) == 2 and _int(g[0], -_MICRO_MAX, _MICRO_MAX)
                                and _int(g[1], 0, _MICRO_MAX)) for g in e["gain"].values()),
              "a gain is null or [G micro, SE micro]")
        earned = [_fraction(v, "an earned fraction") for v in e["earned"].values()]
        _need(e["zero"] is None or not (e["reference"] or any(earned)),
              "a hotkey with a zero code has no reference and earns nothing")
    _need(all(t in pay.TRACKS and type(s) is dict and set(s) == {"code", "strata"} and s["code"] in SMALL_CODES
              and type(s["strata"]) is list and all(_stratum(k) for k in s["strata"]) for t, s in small.items()),
          f"small must be {{track: {{code ({sorted(SMALL_CODES)}), strata}}}}")
    total = sum((_fraction(v, "a share") for v in shares.values()), Fraction(0))
    _need(all(pay._address(h) for h in shares), "a share's key is an SS58 address")
    _need(total + unearned == 1, "the shares and the unearned part add up to exactly 1")
    _need(all(t in pay.TRACKS and type(b) is dict and set(b) == {"member", "skill_micro"}
              and MEMBER_TRACK.get(b["member"]) == t and _int(b["skill_micro"], -_MICRO_MAX, _MICRO_MAX)
              for t, b in bars.items()), "bars must be {track: {member of that track, skill_micro}}")
    carried = obj["carried"]
    _need(type(carried) is dict and all(pay._address(h) for h in carried), "carried must be {hotkey: \"p/q\"}")
    for v in carried.values():
        _need(_fraction(v, "a carried amount") > 0, "a carried amount is above 0")
    return canonical(obj)


# --- readers ------------------------------------------------------------------------------------------------------

_WRITERS = {"open": open_bytes, "close": close_bytes, "tested": tested_bytes, "confirm": confirm_bytes,
            "scores": scores_bytes, "record": record_bytes}


def _read(kind: str, data: bytes, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    _need(type(data) is bytes, "a week file is read from bytes")
    _need(len(data) <= CAPS[kind], f"a {kind} file is at most {CAPS[kind]} bytes")
    subnet = _for_subnet(network, netuid, "a week file")
    return _bound(_verified(data, _WRITERS[kind]), f"{kind} file", week=_week(week), contract_version=WORLD_VERSION,
                  subnet_tree=subnet_tree, **subnet)


def read_open(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("open", data, week, subnet_tree, network, netuid)


def read_close(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("close", data, week, subnet_tree, network, netuid)


def read_tested(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("tested", data, week, subnet_tree, network, netuid)


def read_confirm(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("confirm", data, week, subnet_tree, network, netuid)


def read_scores(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("scores", data, week, subnet_tree, network, netuid)


def read_record(data: bytes, *, week: int, subnet_tree: str, network: str, netuid: int) -> dict:
    return _read("record", data, week, subnet_tree, network, netuid)


def write_file(folder: Path, kind: str, obj: dict) -> str:
    """Write one of the week's files once under its name (FILE_NAMES); its sha-256."""
    _need(kind in _WRITERS, f"a week file is one of {sorted(_WRITERS)}")
    data = _WRITERS[kind](obj)
    write_once(Path(folder), FILE_NAMES[kind].format(week=obj["week"]), data)
    return hashlib.sha256(data).hexdigest()


def _index_bytes(obj: dict) -> bytes:
    """The answer index's bytes from read_index's object."""
    return index_bytes(obj["week"], [tuple(r) for r in obj["rows"]], network=obj["network"], netuid=obj["netuid"])


# --- the files against each other ---------------------------------------------------------------------------------

def check_week(*, open_: dict, close: dict, tested: dict, confirm: dict | None = None, scores: dict | None = None,
               record: dict | None = None, answers: dict | None = None, hashes: dict | None = None) -> None:
    """Refuse (RecordError) a week whose files, each as its reader returns it, disagree: another week, tree, network
    or netuid; a confirm file of another block or list; a tested file of other slots, or whose hotkeys are not the
    slots'; a scores file without a run for each tested pack and named champion; a record that does not repeat the
    files' facts, whose zero codes are not the tested file's, that pays or carries to a hotkey other than an earning
    slot hotkey, whose bars are not the scores file's, or that does not name the sha-256 of each file it names. The
    sha-256 are computed here from the files given (a reader's object gives back its file's exact bytes); hashes, when
    given ({kind: sha-256}), must equal them. A file the record names by sha-256 must be given. answers is the answer
    index answers-W.json as weekrecord.read_index returns it (kind "answers"): it holds no tree, and is held to the
    other files' week, network and netuid."""
    files = {"open": open_, "close": close, "tested": tested, "confirm": confirm, "scores": scores,
             "record": record}
    given = {k: v for k, v in files.items() if v is not None}
    _need(len({(v["week"], v["subnet_tree"], v["network"], v["netuid"]) for v in given.values()}) == 1,
          "the files are of different weeks, trees, networks or netuids")
    if answers is not None:
        _need((answers["week"], answers["network"], answers["netuid"])
              == (open_["week"], open_["network"], open_["netuid"]),
              "the answer index is of another week, network or netuid")
        given["answers"] = answers
    own: dict = {}

    def sha(kind: str) -> str | None:
        """The sha-256 of a given file's bytes, computed once; None for a file not given."""
        if kind not in own:
            write = _index_bytes if kind == "answers" else _WRITERS[kind]
            own[kind] = hashlib.sha256(write(given[kind])).hexdigest() if kind in given else None
        return own[kind]
    slots = close["slots"]
    _need(tested["slots_sha256"] == slots_sha256(slots), "the tested file is not of the close file's slots")
    hotkeys = {s[1] for s in slots}
    named = {t["hotkey"] for t in tested["tested"]} | set(tested["zero"])
    _need(named == hotkeys, "every slot hotkey is in exactly one of the tested file's tested and zero")
    if confirm is not None:
        _need(confirm["closing_block"] == close["closing_block"], "the confirm file is not of the closing block")
        _need(confirm["list_sha256"] == open_["list_sha256"], "the confirm file is not of the open file's pool list")
    if scores is not None:
        needed = ({_PACK + t["pack_sha256"] for t in tested["tested"]}
                  | {_CHAMPION + n for names in tested["references"].values() for n in names[1:]})
        _need(set(scores["runs"]) == needed, "the scores file's runs are not the tested file's packs and champions")
        if confirm is not None:
            labels = {s["label"] for s in confirm["sets"]}
            _need({c["label"] for c in scores["cases"].values()} <= labels,
                  "a scores case is of a set the confirm file does not hold")
    if record is not None:
        _need(record["closing_block"] == close["closing_block"] and record["slots_sha256"] == slots_sha256(slots)
              and record["list_sha256"] == open_["list_sha256"] and record["chain_source"] == close["chain_source"]
              and record["chain_disagreement"] == close["chain_disagreement"],
              "the record does not repeat the close and open files' facts")
        _need(record["tested"] == tested["tested"] and record["rank_rule"] == tested["rank_rule"]
              and record["rank_fallback"] == tested["rank_fallback"], "the record's tested list is not the file's")
        for kind, key in (("tested", "tested_sha256"), ("scores", "scores_sha256"), ("confirm", "confirm_sha256"),
                          ("answers", "answers_sha256")):
            if record[key] is not None:
                _need(kind in given, f"the record names the {kind} file by sha-256: it must be given")
                _need(record[key] == sha(kind), f"the record's {key} is not the {kind} file's")
        if record["failed"] is None:
            _need(record["confirm_sha256"] is not None and confirm is not None, "a settled week has its confirm file")
            sets = [{"label": s["label"], "kind": "exam", "manifest_sha256": s["manifest_sha256"]}
                    for s in open_["sets"]] + [{"label": s["label"], "kind": "confirm",
                                                "manifest_sha256": s["manifest_sha256"]} for s in confirm["sets"]]
            _need(record["sets"] == sorted(sets, key=lambda s: (s["kind"], s["label"])),
                  "the record's sets are not the open and confirm files'")
            _need(set(record["hotkeys"]) == hotkeys, "the record has one entry per slot hotkey")
            _need(all(record["hotkeys"][h]["zero"] == code for h, code in tested["zero"].items()),
                  "the record's zero codes are not the tested file's")
            earning = {h for h, e in record["hotkeys"].items() if e["zero"] is None}
            _need(set(record["shares"]) | set(record["carried"]) <= earning,
                  "a share or a carried amount goes to a hotkey that is not an earning slot hotkey")
            if scores is not None:
                _need({t: b["member"] for t, b in record["bars"].items()} == scores["bars"],
                      "the record's bars are not the scores file's")
    _need(all(k in given and hashes[k] == sha(k) for k in (hashes or {})), "a sha-256 given is not of the file given")
