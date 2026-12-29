"""Champions: the earlier packs a tested pack is measured against, and how the validator runs them.

A tested pack whose model the duplicate check finds close to earlier packs is measured, besides the bar, against
those earlier packs (its champions): it is paid only for what it adds over the best of them. This module decides the
names in each tested hotkey's reference list (the tested file's references and lineage) and runs one champion pack
on one confirmation set. What it needs from the rest of the validator is named by four small interfaces: PackStore
(the validator's own copy of every pack, by digest), Closeness (the duplicate check's stored verdicts), Ranking (our
own results that order the champions, from the validator's week) and Launcher (the runner sandbox). The journal is
invoera.weekrecord.AnswerStore.

The names. A reference list is pay.BAR, then at most champions_max champions, each named by its pack's sha-256 (64
lowercase hex digits). Nothing a miner writes (a repository, a file name, a commitment's text) is ever read here:
every name comes from PackStore or Closeness, is checked to be exactly a str of 64 lowercase hex digits, and is
refused otherwise (ChampionFault "name", ours). So no miner's string can become a name, and "bar" can never be a
champion. A champion's folder is PackStore.pack_dir(sha): an absolute path whose last part is the digest itself,
checked here, so no miner's string can become a path either.

Who is a champion of a tested hotkey (references), at most champions_max of them:
- first, the tested pack itself when another identity submitted that digest first (an exact copy of an earlier
  pack), if it may be a champion: the hotkey is then measured against the very model it copied, and its gain is 0, a
  per-entry result and never a week fault;
- then the packs the duplicate check found close to its tested pack, strongest first: by our own result (Ranking:
  each pack's strength over the bar in its last settled week, then, at an equal value, a pack with only this week's
  exam), ties to the earlier first receipt (block, then event, then digest). However many such packs there are, the
  hotkey takes the strongest that fit and the rest are left out: no number of packs, close lists, lineages or
  identities is ever a fault, of the week or of anyone;
- never a pack whose first submitter is the hotkey's own identity (its own earlier packs; the identity is its
  registration, `identities`, so the packs it sent before a hotkey swap are its own too, and those of an earlier
  registration are not), and never a pack the
  duplicate check marks as not eligible (close to the public base model or a panel model, or not above the bar on
  any paying track on the exam);
- the hotkey's own earlier packs are walked through, though never taken: the packs close to them join the packs
  found. So a model reached through one's own earlier pack (a fine-tune of another's model, then a near-repeat of
  that fine-tune) is still measured against the model it came from;
- a close list may name only packs received strictly earlier than the pack it is close to: any other name is
  dropped with a critical alert (a broken verdict of ours), so a later copier can never become its original's
  champion;
- every champion must be held in the pack store (verify): a missing one is our own fault (ChampionFault "missing"),
  never the hotkey's.
lineage gives, for each champion named, its own champions (the eligible packs close to it) among the packs named
next to it in some list: the pay rule reads only those, to decide whether a refused champion is the root of a
hotkey's list. ranks gives the exact ranking input of every champion taken by rank and of each hotkey's strongest
pack left out; cut gives, for each tested hotkey, how many packs it could be measured against and the strongest one
left out (or None), so the choice can be checked from the tested file. Every count in these is bounded by the
tested hotkeys alone (at most TESTED_MAX, the slot list's bound): at most champions_max + 1 ranked packs and
champions_max lineage entries per hotkey, however many packs have ever been eligible.

A hotkey whose tested pack another identity submitted first (copies) earns nothing, code `copy`, whatever the
original's eligibility or run: the tested file's writer puts it in `zero` and never runs it, and the pay rule also
zeroes a tested hotkey whose list names its own tested pack. The exact copy named first above is a second guard.

A champion run (run_champion), on one set, for the journal key (first submitter, pack, label) with the champion's
caps (invoera.weekrecord: a faulted attempt is retried once alone; two faulted attempts make it incomplete):
- every case's reply limit must be a whole number from 1 to the answer cap (answers.LIMITS["answer_max_bytes"]),
  checked before anything starts (ChampionFault "limit", ours);
- the pack is read only from the store's copy, checked again before each attempt; nothing here goes to the hub or
  the network;
- the launcher starts the runner and the runner boots without opening the pack. A LaunchFault there is ours, and
  so is a RunnerGone (the runner ended before go, so before the pack was handed over): the runner is closed, no journal line is written, and the launch is tried again after `pause` until `deadline`; past
  it, ChampionFault "launch" (the caller settles late, with an alert). A launcher fault never refuses a champion;
- a LaunchFault at go (the runner wrote after boot, before go; no pack byte had been read, and nothing in a pack can
  cause it, since the runner opens no pack file before go and its frame channel is its own descriptor) is ours: the
  runner is closed, a critical alert is logged, and the run is tried again after `pause` until `deadline`, as at
  boot. Its start line has no attempt, so the journal counts it as a crash of ours (CRASH_CAP of them close the
  champion as validator-crash, below);
- after boot, the start line is appended and synced, then the runner is told to go: from go on, a RunnerGone is the
  pack's fault, recorded with the runner's fault code (one of weekrecord.OUTCOMES) and the answers read so far; a
  reply that is not bytes or is longer than its case's limit is the pack's fault "oversize", recorded the same way;
- anything else raised after the start line leaves that start without an attempt, which the journal counts as a
  crash of ours (CRASH_CAP of them close the champion as validator-crash, dropped and never a zero).
run_champion returns the role's verdict: "done", "incomplete" or "validator-crash".
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Protocol, Sequence

from invoera import pay
from invoera.answers import LIMITS
from invoera.identity import is_identity
from invoera.runpipe import LaunchFault, RunnerGone  # LaunchFault: the one class, re-exported
from invoera.safetext import safe_text
from invoera.weekrecord import OUTCOMES, AnswerStore

__all__ = ["ChampionFault", "LaunchFault", "PackStore", "Closeness", "Ranking", "Runner", "Launcher", "FAULT_CODES",
           "CHAMPIONS_MAX", "TESTED_MAX", "RANKED_MAX", "TIERS", "copies", "rank_text", "references", "run_champion"]

log = logging.getLogger("invoera.champions")

FAULT_CODES = ("name", "missing", "launch", "runner", "rank", "limit")
CHAMPIONS_MAX = 8                    # the contract's champions_max is 0 to this
TESTED_MAX = 4096                    # tested hotkeys in one week (the tested file's slot bound)
RANKED_MAX = TESTED_MAX * (CHAMPIONS_MAX + 1)   # ranked packs in one week: never more, by construction
TIERS = (0, 1)                       # 0: a last settled result; 1: this week's exam only
_DIGEST = re.compile(r"[0-9a-f]{64}")
_PACK_FAULTS = OUTCOMES - {"done"}


class ChampionFault(RuntimeError):
    """Ours, for the whole week (never a hotkey's): a name that is not a pack's digest, a champion the store does not
    hold, a launch that kept failing until the deadline, a runner that reported no fault code we know, a ranking
    input that is not (tier, exact number), or a case limit outside the answer cap. Not a
    ValueError: no per-miner handler catches it. The caller makes it a late settle with an alert."""

    def __init__(self, code: str, detail: str):
        if code not in FAULT_CODES:
            raise ValueError(f"a champion fault's code is one of {FAULT_CODES}")
        super().__init__(f"champions: {code}: {safe_text(detail, 200)}")
        self.code = code


class PackStore(Protocol):
    """The validator's own copy of every pack it fetched, by digest (packs/<sha256>/, read-only)."""

    def pack_dir(self, sha: str) -> Path:
        """The absolute path of the pack's folder; its last part is sha."""

    def first_submitter(self, sha: str) -> str:
        """The hotkey (an SS58 key) whose receipt brought the pack first: what a champion's journal lines are keyed
        by."""

    def first_identity(self, sha: str) -> str:
        """The miner whose receipt brought the pack first: its hotkey's identity at that receipt's block
        (invoera.chain.identity, kept in the receipt), so a miner's hotkeys before and after a hotkey swap are one
        submitter. Compared with a tested hotkey's identity (`identities`) only through _own, the one place that says
        what "the hotkey's own" means."""

    def receipt(self, sha: str) -> tuple:
        """(block, event) of the pack's first receipt."""

    def verify(self, sha: str) -> bool:
        """The folder is there and its files hash to sha (checked again whenever the pack is used)."""


class Closeness(Protocol):
    """The duplicate check's stored verdicts (deterministic, offline, made in receipt order)."""

    def close(self, sha: str) -> Sequence[str]:
        """The earlier packs the check found this pack close to (their sha-256), in any order."""

    def eligible(self, sha: str) -> bool:
        """Whether the pack may be a champion: not close to the public base model or a panel model, and above the
        bar on at least one paying track on its exam (always, in a week with no exam)."""


class Ranking(Protocol):
    """Our own results that order a tested pack's champions, strongest first. Provided by the validator's week (the
    settled week records and this week's exam scores), fixed before the tested pack's receipt for tier 0."""

    def rank_input(self, sha: str) -> tuple:
        """(tier, metric) of a pack, one value per pack for the whole week (the same for every tested hotkey).
        Tier 0, a pack with a settled week: its own strength over the bar there, sum over the paying tracks of the
        track's weight times G_bar / G_full, where G_bar is the pack's gain over that week's bar on the track's
        confirmation worlds (pay.gain_and_se against the bar, never against the pack's own references) and G_full the
        contract's; unclipped (above 1 for a pack past G_full, below 0 for one under the bar), and never the earned
        fraction, which is clipped at 1 and measured against the pack's own references, so it would rank a stronger
        fine-tune below the pack it improved on and tie every pack past G_full. The settled week must be fixed
        before the tested pack's receipt. Tier 1, a pack with no settled week: the same sum from this week's exam,
        against the exam's bar. metric is an exact int or Fraction; a larger one is stronger, and at an equal metric
        tier 0 comes first."""


class Runner(Protocol):
    """One runner process for one pack. boot() raises LaunchFault (a RunnerGone before go is read as one); from go()
    on, RunnerGone, after which fault holds the pack's fault code (one of weekrecord.OUTCOMES other than "done")."""

    fault: str | None

    def boot(self) -> None:
        """Wait for the runner's boot frame (its machine checks done, no pack file opened)."""

    def go(self) -> None:
        """Hand the pack over: the runner loads it and says ready."""

    def ask(self, case_bytes: bytes, limit: int) -> bytes:
        """The reply to one case, at most limit bytes."""

    def close(self) -> None:
        """Stop the runner, whatever its state."""


class Launcher(Protocol):
    def launch(self, pack_dir: Path, sha: str) -> Runner:
        """Start a runner for the pack in its sandbox (LaunchFault for any failure)."""


def _digest(x, where: str) -> str:
    if type(x) is not str or not _DIGEST.fullmatch(x):
        raise ChampionFault("name", f"{where} is not a pack's sha-256: {x!r:.80}")
    return x


def _hotkey(x, where: str) -> str:
    if not pay._address(x):
        raise ChampionFault("name", f"{where} is not a hotkey's address: {x!r:.80}")
    return x


def _miner(x, where: str) -> str:
    if not is_identity(x):
        raise ChampionFault("name", f"{where} is not a miner's identity: {x!r:.80}")
    return x


def _own(packs: PackStore, sha: str, identity: str) -> bool:
    """Whether the pack's first submitter is the tested hotkey's own identity (_identity)."""
    return _miner(packs.first_identity(sha), f"the first submitter of {sha}") == identity


def _identity(identities, hotkey: str) -> str:
    """The tested hotkey's identity, from `identities` ({hotkey: identity}): its registration at its tested pack's
    receipt block, as the receipt keeps it (invoera.chain.identity), never read again later. A hotkey swap keeps it, so
    the packs a miner sent from its hotkey before a swap stay its own (never a copy, never its champion); a new
    registration is a new miner, whose earlier registration's packs are another's. A tested hotkey without one is
    our fault."""
    if type(identities) is not dict or hotkey not in identities:
        raise ChampionFault("name", f"identities gives no identity for the tested hotkey {hotkey}")
    return _miner(identities[hotkey], f"the identity of {hotkey}")


def _receipt(packs: PackStore, sha: str) -> tuple:
    r = packs.receipt(sha)
    if not (type(r) is tuple and len(r) == 2 and all(type(v) is int and v >= 0 for v in r)):
        raise ChampionFault("name", f"the receipt of {sha} is not (block, event)")
    return (*r, sha)


def _close(near: Closeness, packs: PackStore, sha: str) -> list:
    """The packs close to sha, each a digest, keeping only those received strictly earlier than sha."""
    found = near.close(sha)
    if type(found) not in (list, tuple):
        raise ChampionFault("name", f"the close list of {sha} is not a list")
    names = [_digest(x, f"a pack close to {sha}") for x in found]
    own = _receipt(packs, sha)[:2]
    kept = [x for x in names if _receipt(packs, x)[:2] < own]          # (block, event): the digest is no time
    for x in sorted(set(names) - set(kept)):
        log.critical("champions: the close list of %s names %s, not received earlier: dropped (a verdict of ours "
                     "broke its rule)", sha, x)
    return kept


def rank_text(metric) -> str:
    """An exact metric as the tested file holds it: "numerator/denominator" in lowest terms, denominator above 0."""
    value = pay._exact(metric)
    if value is None:
        raise ChampionFault("rank", f"a ranking metric is not an exact number: {metric!r:.80}")
    return f"{value.numerator}/{value.denominator}"


def _rank(ranks: Ranking, sha: str) -> tuple:
    r = ranks.rank_input(sha)
    if not (type(r) is tuple and len(r) == 2 and type(r[0]) is int and r[0] in TIERS):
        raise ChampionFault("rank", f"the ranking input of {sha} is not (tier, metric)")
    value = pay._exact(r[1])
    if value is None:
        raise ChampionFault("rank", f"the ranking metric of {sha} is not an exact number")
    return r[0], value


def _held(packs: PackStore, sha: str) -> str:
    if not packs.verify(sha):
        raise ChampionFault("missing", f"champion {sha} is not in the pack store")
    return sha


def copies(tested: dict, *, packs: PackStore, identities: dict) -> list:
    """The tested hotkeys whose tested pack another identity submitted first (an exact copy of an earlier pack, from
    any week), sorted. The tested file's writer puts each in `zero` with code `copy` and never runs it: it earns
    nothing whatever the original's eligibility, champion run or exam, and the decision needs no run. identities
    is {hotkey: its identity} for every tested hotkey (_identity)."""
    if type(tested) is not dict:
        raise ChampionFault("name", "tested must be {hotkey: pack sha-256}")
    return sorted(h for h, sha in tested.items()
                  if not _own(packs, _digest(sha, f"the tested pack of {_hotkey(h, 'a tested hotkey')}"),
                              _identity(identities, h)))


def references(tested: dict, champions_max: int, *, packs: PackStore, near: Closeness,
               ranks: Ranking, identities: dict) -> tuple[dict, dict, dict, dict]:
    """(references, lineage, ranked, cut) for the tested file: tested is {hotkey: its tested pack's sha-256}, at most
    TESTED_MAX of them, and identities {hotkey: its identity} for each (_identity); references is {hotkey: [pay.BAR,
    champion sha-256, ...]}, lineage {champion sha-256: [its own champions named next to it, sorted]}, ranked
    {sha-256: [tier, "n/d"]} for every pack taken by rank or left out first, cut {hotkey: [packs it could be
    measured against, the strongest left out or None]} (the module docstring). ChampionFault for a name that is not
    a digest, a ranking input that is not one, a champion the store does not hold, more tested hotkeys than the slot
    list holds, or a tested hotkey without an identity (ours): never for any number of packs."""
    if type(champions_max) is not int or not 0 <= champions_max <= CHAMPIONS_MAX:
        raise ChampionFault("name", f"champions_max must be a whole number from 0 to {CHAMPIONS_MAX}")
    if type(tested) is not dict or len(tested) > TESTED_MAX:
        raise ChampionFault("name", f"tested must be {{hotkey: pack sha-256}}, at most {TESTED_MAX} of them")
    refs: dict = {}
    cut: dict = {}
    inputs: dict = {}                                     # every candidate's input, read once (any number)
    kept: set = set()                                     # the packs whose input the tested file holds
    for hotkey, sha in sorted(tested.items()):
        _hotkey(hotkey, "a tested hotkey")
        _digest(sha, f"the tested pack of {hotkey}")
        identity = _identity(identities, hotkey)
        chosen: list = []
        if champions_max and not _own(packs, sha, identity) and near.eligible(sha):
            chosen.append(_held(packs, sha))              # an exact copy: measured against what it copied
        found = {x for x in _close(near, packs, sha) if x != sha}
        walk = sorted(x for x in found if _own(packs, x, identity))
        walked: set = set()
        while walk:                                       # through its own earlier packs, never taken
            pick = walk.pop()
            if pick in walked:
                continue
            walked.add(pick)
            for x in _close(near, packs, pick):
                if x not in found:                        # all earlier than sha: never sha itself
                    found.add(x)
                    if _own(packs, x, identity):
                        walk.append(x)
        found = sorted(found)
        candidates = [x for x in found if not _own(packs, x, identity) and near.eligible(x)]
        for x in candidates:
            if x not in inputs:
                inputs[x] = _rank(ranks, x)
        order = sorted(candidates, key=lambda c: (-inputs[c][1], inputs[c][0], _receipt(packs, c)))
        room = champions_max - len(chosen)
        chosen.extend(_held(packs, x) for x in order[:room])
        left = order[room] if len(order) > room else None
        kept.update(order[:room + 1])
        refs[hotkey] = [pay.BAR, *chosen]
        cut[hotkey] = [len(order), left]
    named = sorted({c for names in refs.values() for c in names[1:]})
    beside = {c: set() for c in named}                    # the packs named next to each champion, in any list
    for names in refs.values():
        for c in names[1:]:
            beside[c].update(names[1:])
    lineage = {c: sorted({x for x in _close(near, packs, c) if x != c and x in beside[c] and near.eligible(x)})
               for c in named}
    ranked = {x: [tier, rank_text(value)] for x, (tier, value) in sorted(inputs.items()) if x in kept}
    if len(ranked) > RANKED_MAX:                          # cannot happen: at most champions_max + 1 per hotkey
        raise ChampionFault("rank", f"more than {RANKED_MAX} packs ranked in one week")
    return refs, lineage, ranked, cut


def _pack_dir(packs: PackStore, sha: str) -> Path:
    path = packs.pack_dir(sha)
    if not isinstance(path, Path) or not path.is_absolute() or path.name != sha:
        raise ChampionFault("name", f"the store's folder for {sha} is not an absolute path ending in its digest")
    return path


def _booted(launcher: Launcher, path: Path, sha: str, deadline: float, clock, sleep, pause: float) -> Runner:
    """A runner that has booted, launching again after each LaunchFault, or RunnerGone before go, until the
    deadline."""
    while True:
        runner = None
        try:
            runner = launcher.launch(path, sha)
            runner.boot()
            return runner
        except (LaunchFault, RunnerGone) as e:
            if runner is not None:
                runner.close()
            log.critical("champions: launching champion %s failed before go (ours, tried again): %s", sha,
                         safe_text(str(e), 200))
            if clock() + pause >= deadline:
                raise ChampionFault("launch", f"champion {sha} could not be launched before the deadline") from None
            sleep(pause)


def run_champion(week: int, sha: str, label: str, cases: Sequence[tuple], *, packs: PackStore, journal: AnswerStore,
                 launcher: Launcher, deadline: float, clock=time.monotonic, sleep=time.sleep,
                 pause: float = 5.0) -> str:
    """Run champion pack sha on one set (cases: [(case id, case bytes, reply limit)], in the set's order) until its
    role's verdict is final; that verdict: "done", "incomplete" or "validator-crash" (the module docstring).
    ChampionFault for our own faults."""
    _digest(sha, "a champion")
    submitter = _hotkey(packs.first_submitter(sha), f"the first submitter of {sha}")
    cap = LIMITS["answer_max_bytes"]
    for case in cases:
        if not (type(case) is tuple and len(case) == 3 and type(case[2]) is int and 1 <= case[2] <= cap):
            raise ChampionFault("limit", f"a case of champion {sha} is not (id, bytes, a limit from 1 to {cap})")
    while True:
        verdict = journal.run_state(week, submitter, sha, label, champion=True).verdict
        if verdict not in ("run", "solo"):
            return verdict
        if not packs.verify(sha):
            raise ChampionFault("missing", f"champion {sha} is not in the pack store")
        runner = _booted(launcher, _pack_dir(packs, sha), sha, deadline, clock, sleep, pause)
        try:
            journal.add_start(week, submitter, sha, label, champion=True)
            rows, outcome = [], "done"
            try:
                runner.go()
                for case, data, limit in cases:
                    reply = runner.ask(data, limit)
                    if type(reply) is not bytes or len(reply) > limit:
                        outcome = "oversize"                    # the pack's: more than its case allows
                        break
                    rows.append((case, journal.put(reply)))
            except LaunchFault as e:                            # ours, at go: the runner wrote before go
                log.critical("champions: champion %s failed at go, before the hand-over (ours, tried again): %s", sha,
                             safe_text(str(e), 200))
                if clock() + pause >= deadline:
                    raise ChampionFault("launch", f"champion {sha} could not be launched before the deadline") from None
                sleep(pause)
                continue                                        # the start has no attempt: the journal's crash rule
            except RunnerGone:
                outcome = runner.fault
                if type(outcome) is not str or outcome not in _PACK_FAULTS:
                    raise ChampionFault("runner", f"the runner of {sha} gave no fault code we know") from None
            journal.add_pack(week, submitter, sha, label, rows, outcome)
        finally:
            runner.close()
