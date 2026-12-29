"""Champions (invoera.champions): the names in a reference list, who is a champion, and a champion's run, against
fakes of the pack store, the duplicate check's verdicts and the runner sandbox."""
from __future__ import annotations

import ast
import logging
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from invoera import champions, pay, weekfiles
from invoera.answers import LIMITS
from invoera.champions import ChampionFault, LaunchFault, references, run_champion
from invoera.runpipe import RunnerGone
from invoera.weekrecord import CRASH_CAP, AnswerStore
from tests.test_pay import make_key

W, LABEL = 3061, "confirm-a"
HK = {name: make_key(i + 1) for i, name in enumerate("ABCDEFGH")}
P = {name: (name.lower() * 64)[:64] if name in "abcdef" else f"{i:064x}" for i, name in enumerate(
    "abcdef" + "ghijklmn")}
ID = {h: f"{i}@{10 * i}" for i, h in enumerate(HK.values())}   # each hotkey's registration (invoera.chain.identity)
SELF = dict(ID)                                     # every tested hotkey with its own identity (no hotkey swap)
CASES = [("c_" + f"{i:016x}", f"case {i}".encode(), 1000 + i) for i in range(3)]


class Packs:
    """The pack store: {sha: (first submitter, (block, event))}; pack_dir is packs/<sha> under root."""

    def __init__(self, root: Path, held: dict, missing=()):
        self.root, self.held, self.missing = root, held, set(missing)
        for sha in held:
            (root / "packs" / sha).mkdir(parents=True, exist_ok=True)
            (root / "packs" / sha / "model.bin").write_bytes(sha.encode())

    def pack_dir(self, sha):
        return self.root / "packs" / sha

    def first_submitter(self, sha):
        return self.held[sha][0]

    def first_identity(self, sha):
        return ID.get(self.held[sha][0], self.held[sha][0])

    def receipt(self, sha):
        return self.held[sha][1]

    def verify(self, sha):
        return sha in self.held and sha not in self.missing


class Near:
    """The duplicate check's verdicts: {sha: [the packs it is close to]}, and the packs that may not be champions; and
    the ranking (rank_input): {sha: (tier, metric)}, every other pack (0, 0)."""

    def __init__(self, close: dict, ineligible=(), rank=None):
        self.closes, self.ineligible, self.rank = close, set(ineligible), dict(rank or {})

    def rank_input(self, sha):
        return self.rank.get(sha, (0, 0))

    def close(self, sha):
        return list(self.closes.get(sha, []))

    def eligible(self, sha):
        return sha not in self.ineligible


def world(tmp_path, close, ineligible=(), missing=(), rank=None):
    """Packs a..f submitted by A..F at blocks 10, 20, ... (a earliest); g by A at block 5. rank: {name: (tier,
    metric)}, every other pack (0, 0)."""
    held = {P[n]: (HK[n.upper()], (10 * (i + 1), 0)) for i, n in enumerate("abcdef")}
    held[P["g"]] = (HK["A"], (5, 0))
    return Packs(tmp_path, held, [P[x] for x in missing]), Near({P[k]: [P[x] for x in v] for k, v in close.items()},
                                                {P[x] for x in ineligible},
                                                {P[k]: v for k, v in (rank or {}).items()})


# --- the names ------------------------------------------------------------------------------------------------------

def _tested_file(refs, lineage, tested, ranked, cut):
    return weekfiles.tested_bytes({
        "format": weekfiles.TESTED_FORMAT, "week": W, "contract_version": weekfiles.WORLD_VERSION,
        "subnet_tree": "1" * 40, "network": "finney", "netuid": 123, "slots_sha256": "2" * 64, "rank_rule": "last",
        "rank_fallback": None, "zero": {},
        "tested": [{"hotkey": h, "pack_sha256": s, "block": 99, "event": 0, "fallback": None}
                   for h, s in sorted(tested.items())],
        "references": refs, "lineage": lineage, "ranks": ranked, "cut": cut})


def test_champion_names_are_64_hex_pack_digests(tmp_path):
    """Every name in a list is pay.BAR or a held pack's sha-256, and the lists are what the tested file takes."""
    packs, near = world(tmp_path, {"f": ["a", "b"], "e": ["a"], "b": ["g"]}, rank={"b": (0, Fraction(3, 2))})
    tested = {HK["F"]: P["f"], HK["E"]: P["e"]}
    refs, lineage, ranked, cut = references(tested, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs == {HK["E"]: [pay.BAR, P["a"]], HK["F"]: [pay.BAR, P["b"], P["a"]]}
    assert lineage == {P["a"]: [], P["b"]: []}                   # g is close to b but named in no list
    assert ranked == {P["a"]: [0, "0/1"], P["b"]: [0, "3/2"]}
    assert cut == {HK["E"]: [1, None], HK["F"]: [2, None]}
    assert all(n == pay.BAR or champions._DIGEST.fullmatch(n) for names in refs.values() for n in names)
    _tested_file(refs, lineage, tested, ranked, cut)


class Digest(str):
    """A str that looks like a digest but is not exactly a str."""


HOSTILE = {"bar": "bar", "BAR": "BAR", "a repository's name": "miner/bar", "upper-case hex": "A" * 64,
           "63 hex": "a" * 63, "65 hex": "a" * 65, "a path": "../" + "a" * 61, "a str subclass": Digest("a" * 64),
           "bytes": b"a" * 64, "None": None, "an int": 7, "hex with a line feed": "a" * 64 + "\n"}


def test_the_tested_file_holds_each_list_to_its_ranking_inputs(tmp_path):
    """The tested file takes an exact copy's own pack only first, and each list only in the order of its ranks, so
    the choice can be checked again from the file alone."""
    packs, near = world(tmp_path, {"e": ["a", "b"]}, rank={"a": (0, 2), "b": (1, 2)})
    tested = {HK["C"]: P["e"]}
    refs, lineage, ranked, cut = references(tested, 3, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["C"]] == [pay.BAR, P["e"], P["a"], P["b"]] and cut == {HK["C"]: [2, None]}
    _tested_file(refs, lineage, tested, ranked, cut)
    with pytest.raises(weekfiles.RecordError, match="in the order of their ranking inputs"):
        _tested_file({HK["C"]: [pay.BAR, P["e"], P["b"], P["a"]]}, lineage, tested, ranked, cut)
    with pytest.raises(weekfiles.RecordError, match="only first"):
        _tested_file({HK["C"]: [pay.BAR, P["a"], P["e"], P["b"]]}, lineage, tested, ranked, cut)
    with pytest.raises(weekfiles.RecordError, match="has a ranking input"):
        _tested_file(refs, lineage, tested, {P["a"]: ranked[P["a"]]}, cut)
    refs, lineage, ranked, cut = references(tested, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["C"]] == [pay.BAR, P["e"], P["a"]] and cut == {HK["C"]: [2, P["b"]]}
    _tested_file(refs, lineage, tested, ranked, cut)
    with pytest.raises(weekfiles.RecordError, match="none is weaker than the pack left out"):
        _tested_file(refs, lineage, tested, {**ranked, P["b"]: [0, "3/1"]}, cut)


@pytest.mark.parametrize("name", list(HOSTILE))
def test_no_string_but_a_digest_becomes_a_champion_name(tmp_path, name):
    """A close list holding anything but an exact str of 64 lowercase hex digits is our fault ("name"), never a
    name: so "bar" (or a repository called bar) is never a champion, and nothing a miner writes is ever a name."""
    packs, near = world(tmp_path, {})
    near.closes[P["f"]] = [P["a"], HOSTILE[name]]
    with pytest.raises(ChampionFault) as e:
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "name"


@pytest.mark.parametrize("found", [{"x": 1}, set(), "a" * 64, iter([])])
def test_a_close_list_that_is_not_a_list_is_ours(tmp_path, found):
    packs, near = world(tmp_path, {})
    near.close = lambda sha: found if sha == P["f"] else []
    with pytest.raises(ChampionFault) as e:
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "name"


def test_a_close_list_of_digests_in_a_dict_is_refused_too(tmp_path):
    packs, near = world(tmp_path, {})
    near.close = lambda sha: {P["a"]: 1} if sha == P["f"] else []
    with pytest.raises(ChampionFault, match="not a list"):
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)


@pytest.mark.parametrize("tested", [{HK["F"]: "bar"}, {HK["F"]: Digest(P["f"])}, {"miner": P["f"]},
                                    {HK["F"] + " ": P["f"]}])
def test_a_tested_entry_that_is_not_a_hotkey_and_a_digest_is_ours(tmp_path, tested):
    packs, near = world(tmp_path, {})
    with pytest.raises(ChampionFault) as e:
        references(tested, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "name"


def test_a_submitter_or_receipt_the_store_cannot_name_is_ours(tmp_path):
    packs, near = world(tmp_path, {"f": ["a"]})
    packs.held[P["a"]] = ("miner/bar", (10, 0))
    with pytest.raises(ChampionFault, match="first submitter"):
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    packs.held[P["a"]] = (HK["A"], (10, -1))
    with pytest.raises(ChampionFault, match="receipt"):
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)


@pytest.mark.parametrize("k", [-1, 9, True, 1.0, None])
def test_champions_max_is_a_whole_number_from_0_to_8(tmp_path, k):
    packs, near = world(tmp_path, {})
    with pytest.raises(ChampionFault):
        references({}, k, packs=packs, near=near, ranks=near, identities=SELF)


def test_a_champion_folder_is_the_stores_and_ends_in_its_digest(tmp_path):
    packs, _ = world(tmp_path, {})
    for wrong in (tmp_path / "packs" / "bar", Path("packs") / P["a"], str(tmp_path / "packs" / P["a"])):
        packs.pack_dir = lambda sha, wrong=wrong: wrong
        with AnswerStore(tmp_path / "state") as journal, pytest.raises(ChampionFault) as e:
            run_champion(W, P["a"], LABEL, CASES, packs=packs, journal=journal, launcher=Launcher([]), deadline=1e9)
        assert e.value.code == "name"


# --- who is a champion ----------------------------------------------------------------------------------------------

def test_own_packs_and_ineligible_packs_are_never_champions(tmp_path):
    packs, near = world(tmp_path, {"f": ["g", "b", "c"]}, ineligible=["c"])
    packs.held[P["g"]] = (HK["F"], (5, 0))                          # g is F's own earlier pack
    refs, lineage, ranked, cut = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs == {HK["F"]: [pay.BAR, P["b"]]} and lineage == {P["b"]: []}
    assert ranked == {P["b"]: [0, "0/1"]} and cut == {HK["F"]: [1, None]}    # only the candidates are ranked


def test_the_list_takes_the_strongest_first_then_the_settled_then_the_earlier_up_to_k(tmp_path):
    """Strongest by our own result first; at an equal result a settled one (tier 0) before an exam-only one (tier
    1); then the earlier receipt."""
    packs, near = world(tmp_path, {"f": ["a", "b", "c", "d", "e"]},
                        rank={"a": (0, 1), "b": (0, Fraction(5)), "c": (1, 5), "d": (0, Fraction(6, 2)), "e": (0, 5)})
    full, _, ranked, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert full[HK["F"]] == [pay.BAR, P["b"], P["e"], P["c"], P["d"], P["a"]]
    assert ranked == {P["a"]: [0, "1/1"], P["b"]: [0, "5/1"], P["c"]: [1, "5/1"], P["d"]: [0, "3/1"],
                      P["e"]: [0, "5/1"]}
    order = full[HK["F"]][1:]
    for k in range(6):
        refs, lineage, ranked_k, cut = references({HK["F"]: P["f"]}, k, packs=packs, near=near, ranks=near,
                                                  identities=SELF)
        assert refs[HK["F"]] == full[HK["F"]][:k + 1]
        assert set(lineage) == set(refs[HK["F"]][1:])
        assert ranked_k == {x: ranked[x] for x in order[:k + 1]}   # those taken, and the strongest left out
        assert cut == {HK["F"]: [5, order[k] if k < 5 else None]}


def test_a_copy_of_the_strongest_pack_of_a_lineage_longer_than_k_is_measured_against_it(tmp_path):
    """a < b < c < d < e, each close to the ones before it and each stronger. A copy t of e is close to all five:
    with K = 2 it is measured against e (and d), never only against a and b. An exact copy of e, tested by another
    hotkey, has e itself first."""
    lineage_close = {"b": ["a"], "c": ["a", "b"], "d": ["a", "b", "c"], "e": ["a", "b", "c", "d"],
                     "f": ["a", "b", "c", "d", "e"]}
    packs, near = world(tmp_path, lineage_close, rank={n: (0, i + 1) for i, n in enumerate("abcde")})
    refs, _, _, _ = references({HK["F"]: P["f"]}, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["e"], P["d"]]
    refs, _, _, _ = references({HK["G"]: P["e"]}, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["G"]] == [pay.BAR, P["e"], P["d"]]


def test_a_receipt_tie_goes_to_the_lower_digest(tmp_path):
    """Packs at the same (block, event), which a store that reads the chain never gives, still order the same way on
    every validator: by digest. Eight tied packs, so an order left to a set's iteration would match by chance only
    once in 40,320 runs."""
    tied = ["e", "b", "h", "a", "k", "c", "m", "d"]
    packs, near = world(tmp_path, {"f": tied})
    for i, n in enumerate(tied):
        packs.held[P[n]] = (HK["ABCDEGHA"[i]], (30, 1))
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, *sorted(P[n] for n in tied)]


def test_another_tested_hotkeys_pack_is_a_champion_and_only_ones_own_are_not(tmp_path):
    """E and F are both tested this week and F's pack is close to E's earlier pack: that pack is F's champion (only a
    hotkey's own packs are left out), while E is measured against the others only."""
    packs, near = world(tmp_path, {"f": ["e", "b"], "e": ["a"]})
    tested = {HK["E"]: P["e"], HK["F"]: P["f"]}
    packs.held[P["e"]] = (HK["E"], (50, 0))
    packs.held[P["d"]] = (HK["E"], (40, 0))
    near.closes[P["f"]] = [P["e"], P["b"], P["d"]]
    refs, _, _, _ = references(tested, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["b"], P["d"], P["e"]]
    assert refs[HK["E"]] == [pay.BAR, P["a"]]


def test_ones_own_earlier_pack_is_walked_through_never_taken(tmp_path):
    """F's tested pack is close only to F's own earlier pack, which is close to A's pack: A's pack is F's champion,
    F's own pack is not, and it does not count toward K. A pack that is not eligible is not walked through."""
    packs, near = world(tmp_path, {"f": ["e"], "e": ["a"], "c": ["b"]})
    packs.held[P["e"]] = (HK["F"], (50, 0))
    refs, lineage, _, _ = references({HK["F"]: P["f"]}, 1, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"]] and lineage == {P["a"]: []}
    near.closes[P["e"]] = [P["d"]]                                 # two of its own packs deep: e, then d
    near.closes[P["d"]] = [P["a"]]
    packs.held[P["d"]] = (HK["F"], (40, 0))
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"]]
    near.closes[P["f"]] = [P["c"]]
    near.ineligible = {P["c"]}
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR]


def test_the_walk_never_goes_through_another_miners_pack(tmp_path):
    """F's own earlier pack g is close to B's pack b, and b to A's pack a: b is F's champion, a is not found (only
    the hotkey's own packs are walked through)."""
    packs, near = world(tmp_path, {"f": ["g"], "g": ["b"], "b": ["a"]})
    packs.held[P["g"]] = (HK["F"], (25, 0))
    refs, _, _, cut = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["b"]] and cut == {HK["F"]: [1, None]}


def test_the_walk_keeps_only_packs_received_before_the_own_pack_it_goes_through(tmp_path):
    """F's own earlier pack g (block 15) is close to a (block 10) and b (block 20): b, later than g, is dropped from
    g's list, even though it is earlier than F's tested pack."""
    packs, near = world(tmp_path, {"f": ["g"], "g": ["a", "b"]})
    packs.held[P["g"]] = (HK["F"], (15, 0))
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"]]


def test_receipts_order_by_block_then_event(tmp_path):
    packs, near = world(tmp_path, {"f": ["a", "b", "c"]})
    packs.held[P["a"]] = (HK["A"], (10, 9))
    packs.held[P["b"]] = (HK["B"], (11, 0))
    packs.held[P["c"]] = (HK["C"], (10, 2))
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["c"], P["a"], P["b"]]


def test_a_close_list_naming_a_pack_not_received_earlier_drops_it(tmp_path, caplog):
    """A symmetric verdict (a close to f and f close to a, f the later) never makes the later copier f the original
    a's champion; the name is dropped with a critical line. A pack listed as close to itself is dropped too."""
    packs, near = world(tmp_path, {"a": ["f", "a"], "f": ["a"], "b": ["c", "a"]})
    refs, lineage, _, _ = references({HK["A"]: P["a"], HK["F"]: P["f"]}, 8,
                                     packs=packs, near=near, ranks=near, identities=SELF)
    assert refs == {HK["A"]: [pay.BAR], HK["F"]: [pay.BAR, P["a"]]} and lineage == {P["a"]: []}
    assert any(r.levelname == "CRITICAL" and P["f"] in r.getMessage() for r in caplog.records)
    near.closes[P["f"]] = [P["b"], P["a"], P["c"]]
    refs, lineage, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"], P["b"], P["c"]]
    assert lineage == {P["a"]: [], P["b"]: [P["a"]], P["c"]: []}    # c, close to b, is later than b: dropped
    packs.held[P["a"]] = (HK["A"], (20, 0))              # the same (block, event) as b, either side of its digest:
    packs.held[P["c"]] = (HK["C"], (20, 0))              # neither is earlier
    refs, lineage, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"], P["b"], P["c"]] and lineage[P["b"]] == []


def test_an_exact_copy_of_another_identitys_pack_is_measured_against_it_first(tmp_path):
    """B tests e, whose digest E submitted first: e is B's first champion, so B's gain is 0 (a per-entry result).
    The hotkey whose own pack it is never has it; with K = 0 there is no list; a pack that may not be a champion is
    not put first."""
    packs, near = world(tmp_path, {"e": ["a", "b"]}, rank={"a": (0, 9)})
    refs, lineage, _, _ = references({HK["B"]: P["e"], HK["E"]: P["d"]}, 2,
                                     packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["B"]] == [pay.BAR, P["e"], P["a"]]
    assert lineage[P["e"]] == [P["a"]]                              # b is close to e but named in no list
    refs, _, _, _ = references({HK["E"]: P["e"]}, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["E"]] == [pay.BAR, P["a"], P["b"]]               # its own pack: never its champion
    refs, _, _, _ = references({HK["B"]: P["e"]}, 0, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["B"]] == [pay.BAR]
    near.ineligible = {P["e"]}
    refs, _, _, _ = references({HK["B"]: P["e"]}, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["B"]] == [pay.BAR, P["a"]]                       # b is B's own pack
    near.ineligible = set()
    packs.missing = {P["e"]}
    with pytest.raises(ChampionFault) as e:
        references({HK["B"]: P["e"]}, 2, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "missing"


@pytest.mark.parametrize("given", [(0, 1.5), (0, True), (2, 1), (-1, 1), (True, 1), ((0,), None), [0, 1], (0, 1, 2),
                                   (0, "1"), (0, Fraction(1, 2) + 0.0), None, (0, float("nan"))])
def test_a_ranking_input_that_is_not_a_tier_and_an_exact_number_is_ours(tmp_path, given):
    packs, near = world(tmp_path, {"f": ["a"]})
    near.rank_input = lambda sha: given
    with pytest.raises(ChampionFault) as e:
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "rank"


def test_the_ranked_inputs_are_exact_text_in_lowest_terms_and_the_proven_bound_is_guarded(tmp_path, monkeypatch):
    assert [champions.rank_text(x) for x in (3, Fraction(2, 4), Fraction(-6, 4), 0)] == ["3/1", "1/2", "-3/2", "0/1"]
    with pytest.raises(ChampionFault):
        champions.rank_text(0.5)
    packs, near = world(tmp_path, {"f": ["a", "b", "c"]})
    monkeypatch.setattr(champions, "RANKED_MAX", 2)
    with pytest.raises(ChampionFault) as e:
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "rank"


def test_lineage_holds_each_champions_own_eligible_champions_named_next_to_it(tmp_path):
    """b's own champions are a (eligible, named next to b), c (not eligible), d (eligible, named only in another
    hotkey's list) and e (eligible, named in no list): its lineage is a and d, the only ones the pay rule can read."""
    packs, near = world(tmp_path, {"f": ["a", "b"], "b": ["a", "c", "d", "e"], "h": ["b", "d"]},
                        ineligible=["c"], rank={"b": (0, 2), "d": (0, 3)})
    packs.held[P["b"]] = (HK["B"], (55, 0))
    packs.held[P["f"]] = (HK["F"], (70, 0))
    packs.held[P["h"]] = (HK["H"], (80, 0))
    refs, lineage, _, _ = references({HK["F"]: P["f"], HK["H"]: P["h"]}, 2,
                                     packs=packs, near=near, ranks=near, identities=SELF)
    assert refs == {HK["F"]: [pay.BAR, P["b"], P["a"]], HK["H"]: [pay.BAR, P["d"], P["b"]]}
    assert lineage == {P["a"]: [], P["b"]: [P["a"], P["d"]], P["d"]: []}


def test_a_champion_missing_from_the_store_is_ours(tmp_path):
    packs, near = world(tmp_path, {"f": ["a"]}, missing=["a"])
    with pytest.raises(ChampionFault) as e:
        references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "missing"


def test_any_number_of_eligible_close_packs_settles_with_the_strongest_taken(tmp_path):
    """No count a miner can grow reaches a fault: 4,097 eligible earlier packs (one more than the old week bound)
    close to one tested pack, under sybil identities, give the 8 strongest, ranks for those and the ninth, and a
    tested file the reader takes."""
    n = 4097
    held = {f"{i:064x}": (HK["B"] if i % 2 else HK["C"], (i + 1, 0)) for i in range(n)}
    t = "f" * 64
    held[t] = (HK["A"], (n + 10, 0))
    packs = Packs(tmp_path, held)
    near = Near({t: [f"{i:064x}" for i in range(n)]}, rank={f"{i:064x}": (0, Fraction(i % 1000, 7)) for i in range(n)})
    refs, lineage, ranked, cut = references({HK["A"]: t}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    strongest = sorted(range(n), key=lambda i: (-(i % 1000), i))
    assert refs[HK["A"]] == [pay.BAR] + [f"{i:064x}" for i in strongest[:8]]
    assert cut == {HK["A"]: [n, f"{strongest[8]:064x}"]} and len(ranked) == 9
    _tested_file(refs, lineage, {HK["A"]: t}, ranked, cut)


def test_every_count_in_the_tested_file_is_bounded_by_the_slots_alone():
    """The proof behind the guard: at most champions_max + 1 ranked packs and champions_max lineage entries per
    tested hotkey, and at most the slot bound of tested hotkeys; the file's bounds are those products."""
    assert champions.TESTED_MAX == weekfiles.SLOTS_MAX
    assert champions.RANKED_MAX == weekfiles.RANKS_MAX == weekfiles.SLOTS_MAX * (champions.CHAMPIONS_MAX + 1)
    assert weekfiles.LINEAGE_MAX == weekfiles.SLOTS_MAX * champions.CHAMPIONS_MAX
    assert weekfiles.REFERENCES_MAX == champions.CHAMPIONS_MAX + 1


def test_more_tested_hotkeys_than_the_slot_list_holds_is_ours(tmp_path, monkeypatch):
    packs, near = world(tmp_path, {})
    monkeypatch.setattr(champions, "TESTED_MAX", 1)
    with pytest.raises(ChampionFault) as e:
        references({HK["A"]: P["a"], HK["B"]: P["b"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert e.value.code == "name"
    assert references({HK["A"]: P["a"]}, 8, packs=packs, near=near, ranks=near,
                      identities=SELF)[0] == {HK["A"]: [pay.BAR]}


def test_a_hotkey_swap_keeps_a_miners_packs_its_own_never_a_copy(tmp_path):
    """H is A's hotkey after a swap (it holds A's uid and registration, so A's identity). H tests A's pack a again:
    not a copy, its own
    tested pack is not named first (so the pay rule's own-pack backstop stays off), and A's packs a and g are walked
    through, never its champions. Under another identity the same pack is a copy, named first."""
    packs, near = world(tmp_path, {"a": ["g", "i"], "g": ["j"], "h": ["a", "c"], "c": ["b"]})
    packs.held.update({P["h"]: (HK["A"], (90, 0)), P["i"]: (HK["B"], (3, 0)), P["j"]: (HK["C"], (1, 0))})
    swapped = {**SELF, HK["H"]: ID[HK["A"]]}
    assert champions.copies({HK["H"]: P["a"]}, packs=packs, identities=swapped) == []
    assert champions.copies({HK["H"]: P["a"]}, packs=packs, identities=SELF) == [HK["H"]]
    refs, _, _, _ = references({HK["H"]: P["a"]}, 8, packs=packs, near=near, ranks=near, identities=swapped)
    assert refs == {HK["H"]: [pay.BAR, P["j"], P["i"]]}                   # g is its own too: walked to j, not taken
    refs, _, _, _ = references({HK["H"]: P["h"]}, 8, packs=packs, near=near, ranks=near, identities=swapped)
    assert refs == {HK["H"]: [pay.BAR, P["j"], P["i"], P["c"]]}           # a and g walked; i, j and c are others'
    refs, _, _, _ = references({HK["H"]: P["a"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["H"]][:2] == [pay.BAR, P["a"]]                         # another identity: the copy is named first


@pytest.mark.parametrize("given", [{}, {HK["A"]: ID[HK["A"]]}, {HK["F"]: "not a key"}, {HK["F"]: None}, None,
                                   {HK["F"]: HK["F"]}, {HK["F"]: "05@50"},
                                   [(HK["F"], HK["F"])]])
def test_every_tested_hotkey_needs_its_identity(tmp_path, given):
    packs, near = world(tmp_path, {"f": ["a"]})
    for call in (lambda: references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=given),
                 lambda: champions.copies({HK["F"]: P["f"]}, packs=packs, identities=given)):
        with pytest.raises(ChampionFault) as e:
            call()
        assert e.value.code == "name"


def test_a_hotkey_testing_a_pack_another_identity_submitted_first_is_a_copy_whatever_the_original(tmp_path):
    """copies names it with no run, whether the original may be a champion or not (a copy of a pack that is
    ineligible only through its exam), and with any champions_max; never a hotkey testing its own pack, and never
    a hotkey whose own earlier pack is tested again."""
    packs, near = world(tmp_path, {"e": ["a"]}, ineligible=["e"])
    tested = {HK["B"]: P["e"], HK["E"]: P["d"], HK["G"]: P["g"]}
    packs.held[P["g"]] = (HK["G"], (5, 0))
    assert champions.copies(tested, packs=packs, identities=SELF) == [HK["B"], HK["E"]]
    assert champions.copies({HK["E"]: P["e"], HK["D"]: P["d"]}, packs=packs, identities=SELF) == []
    with pytest.raises(ChampionFault) as e:
        champions.copies({HK["B"]: "bar"}, packs=packs, identities=SELF)
    assert e.value.code == "name"
    with pytest.raises(ChampionFault) as e:
        champions.copies({"miner/bar": P["e"]}, packs=packs, identities=SELF)
    assert e.value.code == "name"
    with pytest.raises(ChampionFault):
        champions.copies([(HK["B"], P["e"])], packs=packs, identities=SELF)


def test_ranking_is_by_strength_over_the_bar_unclipped_so_a_stronger_fine_tune_ranks_first(tmp_path):
    """Two cases under the Ranking rule (strength over the bar, unclipped). a is an original at G_full
    (strength 1); e, a stronger fine-tune of a, has 11/10: a near-copy of e with K = 1 is measured against e, not a.
    Five packs all past G_full rank by their own strengths, the newest strongest first: never earliest first."""
    packs, near = world(tmp_path, {"f": ["a", "e"], "e": ["a"]}, rank={"a": (0, 1), "e": (0, Fraction(11, 10))})
    refs, _, _, _ = references({HK["F"]: P["f"]}, 1, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["e"]]
    packs, near = world(tmp_path, {"f": ["a", "b", "c", "d", "e"]},
                        rank={x: (0, Fraction(10 + i, 9)) for i, x in enumerate("abcde")})
    refs, _, ranked, _ = references({HK["F"]: P["f"]}, 4, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["e"], P["d"], P["c"], P["b"]]
    assert ranked[P["e"]] == [0, "14/9"]


def test_two_metrics_closer_than_any_float_or_rounding_are_ordered_exactly(tmp_path):
    """a (earlier) and b differ by 10^-30: a float or a rounded comparison would tie them and take a first."""
    third = Fraction(1, 3)
    packs, near = world(tmp_path, {"f": ["a", "b"]}, rank={"a": (0, third), "b": (0, third + Fraction(1, 10 ** 30))})
    refs, _, _, _ = references({HK["F"]: P["f"]}, 1, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["b"]]


def test_a_same_block_receipt_with_an_earlier_event_is_earlier(tmp_path):
    """f at (50, 2): a at (50, 1) is earlier and kept; b at (50, 3) is later and dropped."""
    packs, near = world(tmp_path, {"f": ["a", "b"]})
    packs.held[P["f"]] = (HK["F"], (50, 2))
    packs.held[P["a"]] = (HK["A"], (50, 1))
    packs.held[P["b"]] = (HK["B"], (50, 3))
    refs, _, _, _ = references({HK["F"]: P["f"]}, 8, packs=packs, near=near, ranks=near, identities=SELF)
    assert refs[HK["F"]] == [pay.BAR, P["a"]]


# --- a champion's run -----------------------------------------------------------------------------------------------

class Runner:
    """script: "ok"; "launch" (LaunchFault at launch); "boot" (LaunchFault at boot); "bootgone" (RunnerGone at boot); "golaunch" (LaunchFault at go); "gone:<code>:<n>" (RunnerGone
    after n answers, fault code); "big:<n>" and "text:<n>" (a reply over the limit, or not bytes, after n answers);
    "crash" (an error of ours after go)."""

    def __init__(self, script, path, sha, log):
        self.script, self.path, self.sha, self.log = script, path, sha, log
        self.fault, self.closed, self.answered, self.limits = None, False, 0, []
        log.append(("launch", script))
        if script == "launch":
            raise LaunchFault("the sandbox would not start")

    def boot(self):
        if self.script == "boot":
            raise LaunchFault("no boot frame in time")
        if self.script == "bootgone":
            raise RunnerGone("the runner ended before go")

    def go(self):
        self.model = (self.path / "model.bin").read_bytes()          # the store's copy, and nothing else
        assert self.model == self.sha.encode()
        if self.script == "golaunch":
            raise LaunchFault("before go: the runner wrote after boot, before go")
        if self.script == "crash":
            raise OSError("our disk")

    def ask(self, case_bytes, limit):
        self.limits.append(limit)
        if self.script.startswith("big:") and self.answered == int(self.script[4:]):
            return b"x" * (limit + 1)                                  # a reply over its case's limit
        if self.script.startswith("edge:") and self.answered == int(self.script[5:]):
            self.answered += 1
            return b"x" * limit                                        # exactly its case's limit
        if self.script.startswith("text:") and self.answered == int(self.script[5:]):
            return "a str, not bytes"
        if self.script.startswith("gone:"):
            _, code, n = self.script.split(":")
            if self.answered == int(n):
                self.fault = None if code == "none" else code
                raise RunnerGone("the runner broke its time")
        self.answered += 1
        return b'{"answer to":"' + case_bytes.replace(b" ", b"_") + b'"}'

    def close(self):
        self.closed = True
        self.log.append(("close", self.script))


class Launcher:
    def __init__(self, scripts):
        self.scripts, self.log, self.runners = list(scripts), [], []

    def launch(self, pack_dir, sha):
        r = Runner(self.scripts.pop(0) if self.scripts else "ok", pack_dir, sha, self.log)
        self.runners.append(r)
        return r


def run(tmp_path, launcher, packs=None, **kw):
    packs = packs or world(tmp_path, {})[0]
    args = dict(packs=packs, journal=kw.pop("journal"), launcher=launcher, deadline=kw.pop("deadline", 1e9),
                sleep=kw.pop("sleep", lambda s: None))
    args.update(kw)
    return run_champion(W, P["a"], LABEL, CASES, **args)


def test_champion_runs_from_pack_store_with_hub_unreachable(tmp_path, monkeypatch):
    """With every network connection refused, a champion runs from the validator's own copy of the pack (the
    runner reads it from the store's folder) and its answers go to the journal under its first submitter."""
    def no_network(*a, **k):
        raise OSError("the network is unreachable")
    for name in ("connect", "connect_ex", "sendto", "sendmsg"):            # TCP, and UDP datagrams
        monkeypatch.setattr(socket.socket, name, no_network)
    for name in ("create_connection", "getaddrinfo", "gethostbyname"):     # and every name lookup
        monkeypatch.setattr(socket, name, no_network)
    launcher = Launcher(["ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal) == "done"
        rows = journal.kept(W, HK["A"], P["a"], LABEL, champion=True)
        assert [r[3] for r in rows] == [c for c, _, _ in CASES]
        assert journal.get(rows[0][4]) == b'{"answer to":"case_0"}'
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).starts == 1
    assert launcher.runners[0].path == tmp_path / "packs" / P["a"] and launcher.runners[0].closed
    assert launcher.runners[0].limits == [limit for _, _, limit in CASES]       # each case's own reply limit


ALLOWED_IMPORTS = {"__future__", "logging", "re", "time", "pathlib", "typing", "invoera.pay", "invoera.runpipe",
                   "invoera.safetext", "invoera.weekrecord", "invoera.answers", "invoera.identity"}


def _imports(tree) -> set:
    """Every module the source imports, at any depth, by its full name (relative imports resolved to invoera)."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = ("invoera" + ("." + node.module if node.module else "")) if node.level else node.module
            found |= {f"{base}.{a.name}" if base == "invoera" else base for a in node.names}
    return found


def test_the_champion_code_imports_no_hub_and_no_network_module():
    """Read from the import statements themselves, not from text: the module imports only what is listed, never
    importlib or __import__; and importing it in a fresh interpreter loads neither the hub module nor a hub client."""
    tree = ast.parse(Path(champions.__file__).read_text())
    assert _imports(tree) == ALLOWED_IMPORTS
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"__import__", "importlib", "import_module", "exec", "eval"}
    out = subprocess.run([sys.executable, "-c", "import sys, invoera.champions; print(sorted(sys.modules))"],
                         capture_output=True, text=True, check=True, cwd=Path(champions.__file__).parents[1]).stdout
    loaded = set(ast.literal_eval(out))
    assert "invoera.champions" in loaded
    assert not {m for m in loaded if m == "invoera.hub" or m.split(".")[0] in {"huggingface_hub", "requests",
                                                                                "urllib3", "httpx", "aiohttp"}}


@pytest.mark.parametrize("tree, found", [
    ("import invoera.hub", {"invoera.hub"}), ("from invoera import hub", {"invoera.hub"}),
    ("from . import hub", {"invoera.hub"}), ("from .hub import x", {"invoera.hub"}),
    ("def f():\n    import invoera.hub as h", {"invoera.hub"}), ("from invoera.hub import y", {"invoera.hub"})])
def test_the_import_reader_sees_every_form_of_import(tree, found):
    assert _imports(ast.parse(tree)) == found


def test_launcher_fault_on_champion_is_retried_and_never_refuses_it(tmp_path):
    """LaunchFaults (at launch or at boot) leave no line in the journal and are tried again; the champion then runs
    and keeps its answers, its caps untouched."""
    pauses = []
    launcher = Launcher(["launch", "boot", "launch", "boot", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal, sleep=pauses.append, pause=3.0) == "done"
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert (state.starts, state.crashes, state.attempts) == (1, 0, ("done",))
    assert pauses == [3.0] * 4
    assert all(r.closed for r in launcher.runners)


def test_a_runner_gone_before_go_is_a_launch_fault_of_ours(tmp_path):
    """A runner that ends during boot ends before the hand-over: ours, retried like a LaunchFault, never the pack's
    fault and never an exception out of the run; past the deadline it is ChampionFault "launch"."""
    pauses = []
    launcher = Launcher(["bootgone", "bootgone", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal, sleep=pauses.append, pause=2.0) == "done"
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert (state.starts, state.crashes, state.attempts) == (1, 0, ("done",))
    assert pauses == [2.0, 2.0] and all(r.closed for r in launcher.runners)
    now = [0.0]

    def sleep(s):
        now[0] += s
    with AnswerStore(tmp_path / "state2") as journal:
        with pytest.raises(ChampionFault) as e:
            run(tmp_path, Launcher(["bootgone"] * 100), journal=journal, deadline=9.0, clock=lambda: now[0],
                sleep=sleep, pause=5.0)
        assert e.value.code == "launch" and journal.starts(W) == {}


def test_a_launch_failing_until_the_deadline_is_ours_and_leaves_the_champion_untouched(tmp_path):
    now = [0.0]
    launcher = Launcher(["boot"] * 100)

    def sleep(s):
        now[0] += s
    with AnswerStore(tmp_path / "state") as journal:
        with pytest.raises(ChampionFault) as e:
            run(tmp_path, launcher, journal=journal, deadline=20.0, clock=lambda: now[0], sleep=sleep, pause=5.0)
        assert e.value.code == "launch"
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).verdict == "run"
        assert journal.starts(W) == {}
    assert len(launcher.runners) == 4 and all(r.closed for r in launcher.runners)


def test_a_pack_fault_is_retried_once_alone_and_the_done_attempt_kept(tmp_path):
    launcher = Launcher(["gone:deadline:1", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal) == "done"
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).attempts == ("deadline", "done")
        assert journal.kept_attempt(W, HK["A"], P["a"], LABEL, champion=True) == 2
        assert len(journal.kept(W, HK["A"], P["a"], LABEL, champion=True)) == len(CASES)


def test_two_pack_faults_make_the_champion_incomplete(tmp_path):
    launcher = Launcher(["gone:exit:0", "gone:memory:2", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal) == "incomplete"
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).attempts == ("exit", "memory")
    assert len(launcher.runners) == 2


def test_a_reply_over_its_limit_or_not_bytes_is_the_packs_oversize_fault(tmp_path):
    """The pack's fault "oversize", with the answers read before it kept in the attempt, retried once alone; never a
    store error counted as our crash."""
    launcher = Launcher(["big:1", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        added, add = [], journal.add_pack
        journal.add_pack = lambda *a, **k: (added.append((a[4], a[5])), add(*a, **k))[1]
        assert run(tmp_path, launcher, journal=journal) == "done"
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert (state.attempts, state.crashes) == (("oversize", "done"), 0)
        assert [len(rows) for rows, _ in added] == [1, len(CASES)] and added[0][1] == "oversize"
        assert journal.get(added[0][0][0][1]) == b'{"answer to":"case_0"}'      # the answer read before it
    with AnswerStore(tmp_path / "state1") as journal:                # the first reply over: nothing more is asked
        first = Launcher(["big:0", "ok"])
        added, add = [], journal.add_pack
        journal.add_pack = lambda *a, **k: (added.append((a[4], a[5])), add(*a, **k))[1]
        assert run(tmp_path, first, journal=journal) == "done"
        assert first.runners[0].limits == [CASES[0][2]] and added[0] == ([], "oversize")
    with AnswerStore(tmp_path / "state2") as journal:
        assert run(tmp_path, Launcher(["text:0", "big:2"]), journal=journal) == "incomplete"
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert (state.attempts, state.crashes) == (("oversize", "oversize"), 0)


def test_a_reply_of_exactly_its_limit_is_taken(tmp_path):
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, Launcher(["edge:1"]), journal=journal) == "done"
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert state.attempts == ("done",)


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, "9", LIMITS["answer_max_bytes"] + 1, None])
def test_a_case_limit_outside_the_answer_cap_is_ours_before_anything_starts(tmp_path, limit):
    launcher = Launcher(["ok"])
    cases = [CASES[0], (CASES[1][0], CASES[1][1], limit)]
    with AnswerStore(tmp_path / "state") as journal:
        with pytest.raises(ChampionFault) as e:
            run_champion(W, P["a"], LABEL, cases, packs=world(tmp_path, {})[0], journal=journal, launcher=launcher,
                         deadline=1e9, sleep=lambda s: None)
        assert e.value.code == "limit" and journal.starts(W) == {}
    assert launcher.runners == []
    with AnswerStore(tmp_path / "state3") as journal:                # the cap itself is a limit it takes
        cap = [(CASES[0][0], CASES[0][1], LIMITS["answer_max_bytes"])]
        assert run_champion(W, P["a"], LABEL, cap, packs=world(tmp_path, {})[0], journal=journal,
                            launcher=Launcher(["ok"]), deadline=1e9, sleep=lambda s: None) == "done"
    for bad in ([("c_1", b"x")], ["c_1"], [["c_1", b"x", 5]], [("c_1", b"x", 5, "more")]):
        with AnswerStore(tmp_path / "state4") as journal:
            with pytest.raises(ChampionFault, match="limit"):
                run_champion(W, P["a"], LABEL, bad, packs=world(tmp_path, {})[0], journal=journal,
                             launcher=Launcher(["ok"]), deadline=1e9, sleep=lambda s: None)


@pytest.mark.parametrize("code", ["none", "done", "bar", "killed"])
def test_a_runner_that_names_no_pack_fault_is_ours(tmp_path, code):
    launcher = Launcher([f"gone:{code}:1"])
    with AnswerStore(tmp_path / "state") as journal:
        with pytest.raises(ChampionFault) as e:
            run(tmp_path, launcher, journal=journal)
        assert e.value.code == "runner"
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).attempts == ()


def test_our_error_after_the_start_is_a_crash_and_crashes_close_it_as_ours(tmp_path):
    launcher = Launcher(["crash"] * CRASH_CAP)
    with AnswerStore(tmp_path / "state") as journal:
        for n in range(CRASH_CAP):
            with pytest.raises(OSError):
                run(tmp_path, launcher, journal=journal)
        assert run(tmp_path, launcher, journal=journal) == "validator-crash"
        assert journal.run_state(W, HK["A"], P["a"], LABEL, champion=True).crashes == CRASH_CAP
    assert all(r.closed for r in launcher.runners)


def test_a_champion_the_store_no_longer_holds_is_ours_and_never_started(tmp_path):
    packs, _ = world(tmp_path, {}, missing=["a"])
    launcher = Launcher(["ok"])
    with AnswerStore(tmp_path / "state") as journal:
        with pytest.raises(ChampionFault) as e:
            run(tmp_path, launcher, packs=packs, journal=journal)
        assert e.value.code == "missing" and journal.starts(W) == {}
    assert launcher.runners == []


@pytest.mark.parametrize("sha", ["bar", "A" * 64, "../" + "a" * 61])
def test_a_champion_run_takes_only_a_digest(tmp_path, sha):
    with AnswerStore(tmp_path / "state") as journal, pytest.raises(ChampionFault) as e:
        run_champion(W, sha, LABEL, CASES, packs=world(tmp_path, {})[0], journal=journal, launcher=Launcher([]),
                     deadline=1e9)
    assert e.value.code == "name"


def test_a_champion_whose_submitter_is_not_a_hotkey_is_ours(tmp_path):
    packs, _ = world(tmp_path, {})
    packs.held[P["a"]] = ("miner/bar", (10, 0))
    with AnswerStore(tmp_path / "state") as journal, pytest.raises(ChampionFault) as e:
        run(tmp_path, Launcher([]), packs=packs, journal=journal)
    assert e.value.code == "name"


def test_a_finished_champion_is_not_run_again(tmp_path):
    launcher = Launcher(["ok", "ok"])
    with AnswerStore(tmp_path / "state") as journal:
        assert run(tmp_path, launcher, journal=journal) == "done"
        assert run(tmp_path, launcher, journal=journal) == "done"
    assert len(launcher.runners) == 1


def test_a_champion_fault_is_not_a_value_error_and_has_a_fixed_code():
    assert not issubclass(ChampionFault, ValueError)
    with pytest.raises(ValueError):
        ChampionFault("other", "x")
    assert str(ChampionFault("name", "\x1b[31m" + "x" * 500)).isprintable()
    assert champions.FAULT_CODES == ("name", "missing", "launch", "runner", "rank", "limit")


def test_a_launch_fault_at_go_is_ours_and_tried_again(tmp_path, caplog):
    """A runner that wrote before go: the start line has no attempt (the journal's crash rule, ours), the runner is
    closed, a critical alert is logged, and the champion is run again after the pause; never the pack's fault."""
    pauses = []
    launcher = Launcher(["golaunch", "ok"])
    with caplog.at_level(logging.CRITICAL, logger="invoera.champions"):
        with AnswerStore(tmp_path / "state") as journal:
            assert run(tmp_path, launcher, journal=journal, sleep=pauses.append, pause=2.0) == "done"
            state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
            assert (state.starts, state.crashes, state.attempts) == (2, 1, ("done",))
    assert pauses == [2.0] and all(r.closed for r in launcher.runners)
    assert any("failed at go, before the hand-over (ours" in r.getMessage() for r in caplog.records)


def test_a_launch_fault_at_go_past_the_deadline_is_a_launch_fault_of_ours(tmp_path):
    now = [0.0]
    with AnswerStore(tmp_path / "state") as journal:
        with pytest.raises(ChampionFault, match="launch"):
            run(tmp_path, Launcher(["golaunch"]), journal=journal, deadline=1.0, clock=lambda: now[0], pause=5.0)
        state = journal.run_state(W, HK["A"], P["a"], LABEL, champion=True)
        assert (state.starts, state.attempts) == (1, ())
