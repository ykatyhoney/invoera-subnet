"""The week's pay from its files (invoera.weekpay): hand-computed weeks, the zero rule, champions, faults by code."""
from __future__ import annotations

import ast
import hashlib
import inspect
from fractions import Fraction
from pathlib import Path
from unittest import mock

import pytest

from invoera import pay, weekpay
from invoera.pay import HotkeyFault, Provider
from invoera.weekpay import alert_lines, fraction_text, week_result
from invoera.weekrecord import canonical
from tests.test_pay import OPEN, make_key, world

WEEK = 12
# The vector contract: only T2 pays (G_full 35,000, min gain 5,000, z 3.73), its strata t1 and cold, 2 worlds a
# stratum enough; the model pool is 3/10 of the week, the providers' part 7/10.
T2_ONLY = {**OPEN, "min_worlds_per_stratum": 2, "min_confirm_worlds": 2,
           "tracks": {"T1": {"weight_ppm": None, "g_full_micro": None, "strata": None},
                      "T2": {"weight_ppm": 150000, "g_full_micro": 35000, "strata": [["t1"], ["cold"]]},
                      "T3": {"weight_ppm": 300000, "g_full_micro": None, "strata": None},
                      "T4": {"weight_ppm": 300000, "g_full_micro": None, "strata": None}}}

CASES = {"c_0000000000000001": "t1", "c_0000000000000002": "t1",
         "c_0000000000000003": "cold", "c_0000000000000004": "cold"}
W1, W2, C1, C2 = CASES

HK = {name: make_key(i + 1) for i, name in enumerate("ABCDEFGHIJK")}
COLD = {name: make_key(i + 101) for i, name in enumerate("ABCDEFGHIJK")}
OWNER = make_key(200)
BASE_COLD, BASE_HOT = make_key(201), HK["E"]
COLD["C"], COLD["D"], COLD["E"] = OWNER, BASE_COLD, BASE_COLD


def sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def rows(losses: dict) -> list:
    """Rows of one owner on T2: losses {case: loss}, the same loss on both parts."""
    return sorted([case, "T2", None, part, float(loss).hex()] for case, loss in losses.items()
                  for part in ("lost", "units"))


def flat(x):
    return {case: x for case in CASES}


MODEL = {W1: 979, W2: 981, C1: 980, C2: 980}   # 21, 19, 20, 20 under R0's and the bar's 1000


@pytest.fixture
def vc(tmp_path):
    return world(tmp_path, **T2_ONLY)


def week_files(*, tested=None, zero=None, refs=None, lineage=None, runs=None, extra_rows=None, slots=None,
               owner=OWNER):
    """The readers' output of the week's three files, for the vector week unless told otherwise."""
    if slots is None:
        slots = [[i, HK[n], COLD[n]] for i, n in enumerate("ABCDEFGHIJK")]
    packs = {n: sha("pack-" + n) for n in "ABCDEGHIJK"}
    X, Y, Y2, Z, V = (sha(n) for n in ("X", "Y", "Y2", "Z", "V"))
    tested = tested if tested is not None else [
        {"hotkey": HK[n], "pack_sha256": packs[n], "block": 100 + i, "event": 1, "fallback": None}
        for i, n in enumerate("ABCDEGHIJK")]
    zero = zero if zero is not None else {HK["F"]: "no-pack"}
    refs = refs if refs is not None else {HK[n]: ["bar"] for n in "ACDEIJ"} | {
        HK["B"]: ["bar", X], HK["G"]: ["bar", Y], HK["H"]: ["bar", Y2, Z], HK["K"]: ["bar", V]}
    lineage = lineage if lineage is not None else {X: [], Y: [], Y2: [Z], Z: [], V: []}
    model_rows = {"pack:" + packs[n]: rows(MODEL) for n in "ABGHK"}
    model_rows |= {"pack:" + packs[n]: rows(flat(900)) for n in "CD"}
    model_rows["pack:" + packs["E"]] = rows(flat(1000))
    model_rows["pack:" + packs["I"]] = rows({W1: 979, W2: 981, C1: 980})   # no rows on c_...04
    all_rows = {"r0": rows(flat(1000)), "panel:seasonal": rows(flat(1000)), "panel:trees": rows(flat(1010)),
                "champion:" + X: rows(flat(990)), "champion:" + Z: rows(flat(995)), **model_rows,
                **(extra_rows or {})}
    if runs is None:
        runs = {"pack:" + p: "complete" for p in packs.values()} | {"pack:" + packs["J"]: "validator-crash"}
        runs |= {"champion:" + X: "complete", "champion:" + Y: "incomplete", "champion:" + Y2: "incomplete",
                 "champion:" + Z: "complete", "champion:" + V: "validator-crash"}
    close = {"week": WEEK, "contract_version": "contract-v2.0", "subnet_tree": "0" * 40,
             "closing_block": {"number": 5000, "hash": "0x" + "a" * 64}, "slots": slots, "owner_coldkey": owner}
    tested_file = {"week": WEEK, "slots_sha256": hashlib.sha256(canonical(slots)).hexdigest(), "tested": tested,
                   "zero": zero, "references": refs, "lineage": lineage, "runs": [], "rank_rule": "last",
                   "rank_fallback": None}
    scores = {"week": WEEK, "cases": {c: {"label": "confirm-a", "group": g} for c, g in CASES.items()},
              "rows": all_rows, "bars": {"T2": "seasonal"}, "runs": runs}
    return close, tested_file, scores


def settle(vc, files=None, week=WEEK, providers=()):
    close, tested, scores = files or week_files()
    return week_result(vc, week, close, tested, scores, (BASE_COLD, BASE_HOT), providers)


# --- the hand-computed week ----------------------------------------------------------------------------------------

def test_the_vector_week_by_hand(vc):
    """R0 and the bar lose 1000 on every part. A's model loses 979, 981 on the warm worlds and 980 on the cold ones:
    per part the warm stratum's gain ratio is 40/2000 = 0.02, the cold one's 0.02, so G = 4/5 x 0.02 + 1/5 x 0.02 =
    0.02 = 20,000 micro. u on the warm worlds is +-(1/2 + 1/2) x 1/1000 = +-0.001, c = 4/5 x 0.001 / 2 = +-0.0004,
    Var = 2/1 x 2 x 0.0004^2 = 6.4e-7, SE = 0.0008 = 800 micro (the cold worlds add nothing). LCB = 20,000 -
    round(3.73 x 800) = 17,016, e = (17,016 - 5,000) / 30,000 = 751/1875.
    B is measured against the bar and champion X (990 everywhere): against X, G = 10,000, SE 800, e = 2,016/30,000 =
    42/625, the smaller, so X is B's reference. H's list is bar, Y2, Z: Y2 is incomplete but its own champion Z is
    held, so Y2 is dropped; against Z (995), G = 15,000, e = 7,016/30,000 = 877/3750 < 751/1875. K's champion V was
    closed by our crash: dropped, K is measured against the bar. E is the base-model miner's named hotkey, no better
    than the bar: e = 0.
    Sum of e = (1502 + 252 + 877 + 1502)/3750 = 4133/3750 > 1, so each share is 3/10 x e / (4133/3750)."""
    r = settle(vc)
    assert r.failed is None
    assert r.shares == {HK["A"]: "2253/20665", HK["B"]: "378/20665", HK["H"]: "2631/41330", HK["K"]: "2253/20665"}
    assert sum(Fraction(s) for s in r.shares.values()) == Fraction(3, 10)
    assert r.unearned == "7/10"
    h = r.hotkeys
    assert set(h) == set(HK.values())
    assert h[HK["A"]] == {"zero": None, "reference": {"T2": "bar"}, "gain": {"T2": [20000, 800]},
                          "earned": {"T2": "751/1875"}}
    assert h[HK["B"]] == {"zero": None, "reference": {"T2": sha("X")}, "gain": {"T2": [10000, 800]},
                          "earned": {"T2": "42/625"}}
    assert h[HK["H"]]["reference"] == {"T2": sha("Z")} and h[HK["H"]]["gain"] == {"T2": [15000, 800]}
    assert h[HK["H"]]["earned"] == {"T2": "877/3750"}
    assert h[HK["K"]]["reference"] == {"T2": "bar"} and h[HK["K"]]["earned"] == {"T2": "751/1875"}
    assert h[HK["E"]] == {"zero": None, "reference": {"T2": "bar"}, "gain": {"T2": [0, 0]}, "earned": {"T2": "0/1"}}
    zeros = {n: h[HK[n]]["zero"] for n in "CDFGIJ"}
    assert zeros == {"C": "coldkey", "D": "coldkey", "F": "no-pack", "G": "champion-refused", "I": "model-missing",
                     "J": "validator-crash"}
    for n in "CDFGIJ":
        assert h[HK[n]]["reference"] == {} and h[HK[n]]["gain"] == {} and h[HK[n]]["earned"] == {"T2": "0/1"}
    assert r.small == {}
    assert r.faults == {"champion-refused": [HK["G"]], "model-missing": [HK["I"]], "validator-crash": [HK["J"]]}


def test_providers_take_their_part_beside_the_models(vc):
    providers = [Provider(make_key(150), make_key(151), frozenset({("0123456789abcdef", WEEK)}))]
    r = settle(vc, providers=providers)   # B_p 1 of 100 at a cap of 1/5: 7/10 x 1/100
    assert r.shares[make_key(150)] == "7/1000"
    assert Fraction(r.unearned) == Fraction(7, 10) - Fraction(7, 1000)


def test_a_closed_week_builds_no_base_and_pays_no_model(vc):
    with mock.patch.object(pay, "track_base", wraps=pay.track_base) as spy:
        r = settle(vc, week=9, files=week_files_for(9))
    assert spy.call_count == 0
    assert r.failed is None and r.shares == {} and r.unearned == "1/1"
    assert r.hotkeys[HK["A"]] == {"zero": None, "reference": {}, "gain": {}, "earned": {"T2": "0/1"}}
    assert r.hotkeys[HK["C"]]["zero"] == "coldkey"


def week_files_for(week):
    files = week_files()
    for f in files:
        f["week"] = week
    return files


# --- the zero rule --------------------------------------------------------------------------------------------

def test_owner_coldkey_hotkey_with_a_winning_pack_earns_zero_and_its_part_goes_to_base(vc):
    r = settle(vc)
    assert r.hotkeys[HK["C"]]["zero"] == "coldkey" and HK["C"] not in r.shares


@pytest.mark.parametrize("change", [lambda c: c.update(owner_coldkey=None), lambda c: c.pop("owner_coldkey"),
                                    lambda c: c.update(owner_coldkey="not-an-address"),
                                    lambda c: c.update(owner_coldkey=7)], ids=["null", "missing", "text", "int"])
def test_a_week_that_pays_refuses_a_close_file_without_the_owner_coldkey(vc, change):
    """Without the owner's coldkey the owner zero rule would be skipped silently: the week's files are wrong."""
    close, tested, scores = week_files()
    change(close)
    r = settle(vc, (close, tested, scores))
    assert r.failed == "files" and r.shares == {} and r.unearned == "1/1"


def test_a_closed_week_takes_a_null_owner_coldkey_but_never_a_missing_one(vc):
    close, tested, scores = week_files_for(9)
    close["owner_coldkey"] = None
    assert settle(vc, (close, tested, scores), week=9).failed is None
    close.pop("owner_coldkey")
    assert settle(vc, (close, tested, scores), week=9).failed == "files"


def test_second_hotkey_on_base_coldkey_earns_zero_named_one_is_paid(vc):
    r = settle(vc)
    assert r.hotkeys[HK["D"]]["zero"] == "coldkey"
    assert r.hotkeys[HK["E"]]["zero"] is None
    close, tested, scores = week_files()
    r2 = week_result(vc, WEEK, close, tested, scores, (BASE_COLD, HK["D"]))   # D named instead: E is zeroed
    assert r2.hotkeys[HK["D"]]["zero"] is None and r2.hotkeys[HK["E"]]["zero"] == "coldkey"


def test_the_coldkey_rule_comes_before_the_packs_own_code(vc):
    close, tested, scores = week_files()
    scores["runs"]["pack:" + sha("pack-C")] = "validator-crash"
    assert settle(vc, (close, tested, scores)).hotkeys[HK["C"]]["zero"] == "coldkey"
    close, tested, scores = week_files()                                   # and before the tested file's code
    tested["tested"] = [t for t in tested["tested"] if t["hotkey"] != HK["C"]]
    tested["zero"][HK["C"]] = "no-pack"
    del tested["references"][HK["C"]], scores["runs"]["pack:" + sha("pack-C")], scores["rows"]["pack:" + sha("pack-C")]
    assert settle(vc, (close, tested, scores)).hotkeys[HK["C"]]["zero"] == "coldkey"


def test_no_private_setting_or_coldkey_is_in_the_result(vc):
    providers = [Provider(make_key(150), make_key(151), frozenset({("0123456789abcdef", WEEK)}))]
    r = settle(vc, providers=providers)
    text = repr(r)
    for key in [OWNER, BASE_COLD, make_key(151), *COLD.values()]:
        assert key not in text and key[:6] + "..." + key[-4:] not in text


# --- bases and champions ------------------------------------------------------------------------------

def test_track_base_called_once_per_paying_track_with_union_of_complete_champions(vc):
    close, tested, scores = week_files()
    scores["rows"]["champion:" + sha("Y")] = rows(flat(990))     # rows of an incomplete run are never used
    with mock.patch.object(pay, "track_base", wraps=pay.track_base) as spy:
        settle(vc, (close, tested, scores))
    assert spy.call_count == 1
    (_, track, _, _, champions), _ = spy.call_args
    assert track == "T2" and sorted(champions) == sorted([sha("X"), sha("Z")])


def test_refused_champion_zeroes_its_dependents_and_raises_one_alert(vc):
    r = settle(vc)
    assert r.hotkeys[HK["G"]]["zero"] == "champion-refused"
    lines = alert_lines(r.faults)
    assert [line for line in lines if line.startswith("champion-refused")] == [
        f"champion-refused: 1 ({HK['G'][:6]}...{HK['G'][-4:]})"]


def test_a_champion_whose_losses_do_not_fit_is_refused_for_the_week(vc):
    """X's rows lack a world: track_base refuses it; X is the root of B's list, so B earns nothing."""
    close, tested, scores = week_files()
    scores["rows"]["champion:" + sha("X")] = rows({W1: 990, W2: 990, C1: 990})
    r = settle(vc, (close, tested, scores))
    assert r.failed is None and r.hotkeys[HK["B"]]["zero"] == "champion-refused"
    assert any("refused for the week (worlds)" in n for n in r.notes)


def test_a_refused_champion_that_is_not_the_root_is_dropped(vc):
    close, tested, scores = week_files()
    scores["runs"]["champion:" + sha("Z")] = "incomplete"     # now Y2 and Z both refused: Z is the root
    r = settle(vc, (close, tested, scores))
    assert r.hotkeys[HK["H"]]["zero"] == "champion-refused"


def test_refused_reference_gives_zero_not_a_bar_measurement(vc):
    with mock.patch.object(pay, "gain_and_se", wraps=pay.gain_and_se) as spy:
        r = settle(vc)
    assert r.hotkeys[HK["G"]]["gain"] == {} and HK["G"] not in r.shares
    measured = {c.args[2] for c in spy.call_args_list}
    assert sha("Y") not in measured and sha("Y2") not in measured and sha("V") not in measured
    assert spy.call_count == 1 + 2 + 2 + 1 + 1 + 1     # A, B (bar, X), H (bar, Z), K, E, I (raises at the bar)


def test_no_handler_around_gain_and_se_calls_it_again():
    tree = ast.parse(inspect.getsource(weekpay))
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                calls = [n for n in ast.walk(handler) if isinstance(n, ast.Call)]
                assert not any(getattr(c.func, "attr", getattr(c.func, "id", "")) in ("gain_and_se", "_references")
                               for c in calls)


def test_a_pack_in_both_roles_is_measured_by_each_roles_own_rows(vc):
    """A's tested pack is also B's champion: B is measured against the champion role's rows (990 everywhere), never
    against A's tested answers (the 979s), so B's numbers are those of the vector week's champion X."""
    close, tested, scores = week_files()
    pack_a = sha("pack-A")
    tested["references"][HK["B"]] = ["bar", pack_a]
    tested["lineage"] = {**tested["lineage"], pack_a: []}
    scores["runs"]["champion:" + pack_a] = "complete"
    scores["runs"].pop("champion:" + sha("X"))
    tested["lineage"].pop(sha("X"))
    scores["rows"]["champion:" + pack_a] = rows(flat(990))
    r = settle(vc, (close, tested, scores))
    assert r.hotkeys[HK["B"]]["reference"] == {"T2": pack_a} and r.hotkeys[HK["B"]]["earned"] == {"T2": "42/625"}
    assert r.hotkeys[HK["A"]]["earned"] == {"T2": "751/1875"}


def test_ties_go_to_the_earlier_reference(vc):
    close, tested, scores = week_files()
    scores["rows"]["champion:" + sha("X")] = rows(flat(1000))   # X is the bar's twin: the same e
    r = settle(vc, (close, tested, scores))
    assert r.hotkeys[HK["B"]]["reference"] == {"T2": "bar"}


# --- faults by code and the passes --------------------------------------------------------------------------

def test_three_model_missing_faults_give_one_alert_line_with_count_three(vc):
    close, tested, scores = week_files()
    for n in "AK":
        scores["rows"]["pack:" + sha("pack-" + n)] = rows({W1: 979, W2: 981, C1: 980})
    r = settle(vc, (close, tested, scores))
    keys = sorted([HK["A"], HK["I"], HK["K"]])
    assert r.faults["model-missing"] == keys
    assert alert_lines(r.faults).count(
        "model-missing: 3 (" + ", ".join(f"{k[:6]}...{k[-4:]}" for k in keys) + ")") == 1


def test_a_hotkey_fault_in_week_pay_zeroes_that_entry_and_recomputes(vc):
    real, calls = pay.week_pay, []

    def once(contract, week, entries, providers, bases):
        calls.append(sorted(h for h, e in entries.items() if e.zero is None))
        if len(calls) == 1:
            raise HotkeyFault("a fault of A's", "gain-value", HK["A"])
        return real(contract, week, entries, providers, bases)

    with mock.patch.object(pay, "week_pay", once):
        r = settle(vc)
    assert len(calls) == 2 and HK["A"] in calls[0] and HK["A"] not in calls[1]
    assert r.hotkeys[HK["A"]]["zero"] == "gain-value" and r.faults["gain-value"] == [HK["A"]]
    assert r.hotkeys[HK["A"]]["gain"] == {}


def test_a_hotkey_fault_week_pay_cannot_place_fails_the_week(vc):
    with mock.patch.object(pay, "week_pay", side_effect=HotkeyFault("no hotkey", "gain-value")):
        r = settle(vc)
    assert r.failed == "gain-value" and r.shares == {} and r.unearned == "1/1" and r.hotkeys == {}


# --- week faults ---------------------------------------------------------------------------------------------------

def test_a_bar_that_does_not_fit_fails_the_week(vc):
    close, tested, scores = week_files()
    scores["rows"]["panel:seasonal"] = rows({W1: 1000, W2: 1000, C1: 1000})
    r = settle(vc, (close, tested, scores))
    assert r.failed == "bar" and r.shares == {} and r.unearned == "1/1" and r.hotkeys == {}


def test_a_contract_not_load_worlds_fails_the_week():
    r = week_result(object(), WEEK, *week_files(), (BASE_COLD, BASE_HOT))
    assert r.failed == "contract"


def _break(change):
    close, tested, scores = week_files()
    change(close, tested, scores)
    return close, tested, scores


@pytest.mark.parametrize("change", [
    lambda c, t, s: c.update(week=WEEK + 1),
    lambda c, t, s: t.update(slots_sha256="0" * 64),
    lambda c, t, s: t["zero"].update({HK["A"]: "no-pack"}),                  # A both tested and zeroed
    lambda c, t, s: t["zero"].pop(HK["F"]),                                  # F in neither
    lambda c, t, s: s["runs"].pop("champion:" + sha("X")),
    lambda c, t, s: s["runs"].update({"pack:" + sha("pack-A"): "incomplete"}),
    lambda c, t, s: s["runs"].update({"champion:" + sha("X"): "done"}),
    lambda c, t, s: t["references"].update({HK["A"]: [sha("X")]}),           # the bar not first
    lambda c, t, s: t["references"].update({HK["A"]: ["bar", "bar"]}),
    lambda c, t, s: t["references"].update({HK["A"]: ["bar", "my-repo"]}),   # a name not a digest (C1)
    lambda c, t, s: t["references"].update({HK["A"]: ["bar", ["x"], ["x"]]}),
    lambda c, t, s: t["lineage"].pop(sha("X")),
    lambda c, t, s: (s["runs"].update({"champion:" + sha("W"): "complete"}),    # a run of no role this week
                     s["rows"].update({"champion:" + sha("W"): rows(flat(990))})),
    lambda c, t, s: t["references"].update({HK["F"]: ["bar"]}),                 # a list for an untested hotkey
    lambda c, t, s: s["rows"]["r0"].append(list(s["rows"]["r0"][0])),        # a row twice
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:4] + ["1000.0"]),
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:4] + ["0x1.f40p+9"]),   # not canonical
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:2] + [7] + s["rows"]["r0"][0][3:]),
    lambda c, t, s: s["rows"]["r0"].append(["c_00000000000000ff", "T2", None, "units", "0x1.0p+0"]),
    lambda c, t, s: s.update(bars={"T2": "absent"}),
    lambda c, t, s: s.update(bars={}),
    lambda c, t, s: s["rows"].pop("pack:" + sha("pack-A")),
    lambda c, t, s: c["slots"].append([99, HK["A"], COLD["A"]]),             # a hotkey twice
    lambda c, t, s: c["slots"].__setitem__(0, [0, HK["A"], "not-an-address"]),
    lambda c, t, s: c["slots"].__setitem__(0, [70000, HK["A"], COLD["A"]]),
    lambda c, t, s: c.update(owner_coldkey="not-an-address"),
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:4] + ["nan"]),         # R0's: a week fact
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:4] + ["inf"]),
    lambda c, t, s: s["rows"]["r0"].__setitem__(0, s["rows"]["r0"][0][:4] + [(-1000.0).hex()]),
    lambda c, t, s: s["rows"]["panel:seasonal"].__setitem__(0, s["rows"]["panel:seasonal"][0][:4] + ["nan"]),
    lambda c, t, s: s["rows"]["panel:seasonal"].__setitem__(0, s["rows"]["panel:seasonal"][0][:4]
                                                              + [(-1000.0).hex()]),
    lambda c, t, s: t["tested"][0].update(block=None),                       # a receipt not (block, event)
    lambda c, t, s: t["tested"][0].update(event=-1),
    lambda c, t, s: t["tested"][0].update(block=True),
    lambda c, t, s: t["tested"][1].update(block=t["tested"][0]["block"], event=t["tested"][0]["event"]),
], ids=lambda f: str(id(f)))
def test_files_that_disagree_fail_the_week_with_the_files_code(vc, change):
    close, tested, scores = _break(change)
    tested["slots_sha256"] = tested["slots_sha256"] if tested["slots_sha256"] == "0" * 64 else \
        hashlib.sha256(canonical(close["slots"])).hexdigest()
    r = settle(vc, (close, tested, scores))
    assert r.failed == "files" and r.shares == {} and r.hotkeys == {}


@pytest.mark.parametrize("setting", [[BASE_COLD, BASE_HOT], (BASE_COLD,), (BASE_COLD, "not-an-address")])
def test_the_base_miner_setting_must_be_two_keys(vc, setting):
    r = week_result(vc, WEEK, *week_files(), setting)
    assert r.failed == "files"


# --- small tracks --------------------------------------------------------------------------------------------------

def test_a_thin_stratum_gives_its_code_and_its_strata(vc, tmp_path):
    c = world(tmp_path, name="thin.json", **{**T2_ONLY, "min_worlds_per_stratum": 3, "min_confirm_worlds": 3})
    r = settle(c)
    assert r.small == {"T2": {"code": "strata-thin", "strata": [["cold"], ["t1"]]}}
    assert r.shares == {} and r.unearned == "1/1"


def test_a_missing_expected_stratum_gives_its_code_and_its_strata(vc):
    close, tested, scores = week_files()
    for owner in scores["rows"]:
        scores["rows"][owner] = [row for row in scores["rows"][owner] if CASES[row[0]] != "cold"]
    r = settle(vc, (close, tested, scores))
    assert r.small == {"T2": {"code": "strata-missing", "strata": [["cold"]]}}
    assert r.hotkeys[HK["A"]]["earned"] == {"T2": "0/1"}


def test_fraction_text_is_lowest_terms_with_a_slash():
    assert fraction_text(Fraction(6, 4)) == "3/2" and fraction_text(Fraction(0)) == "0/1"
    assert fraction_text(Fraction(1)) == "1/1"
    with pytest.raises(TypeError):
        fraction_text(0.5)


def test_the_module_reads_no_file_chain_or_clock():
    source = Path(weekpay.__file__).read_text(encoding="utf-8")
    for word in ("open(", "import os", "import time", "subprocess", "pickle", "socket", "chain"):
        assert word not in source.split('"""', 2)[2]


def test_the_bar_is_the_member_the_scores_file_names(vc):
    """With the trees member (1010 everywhere) as the bar, A's Delta is 31, 29, 30, 30: G = 30,000, SE 800,
    e = (30,000 - 2,984 - 5,000) / 30,000 = 1376/1875."""
    close, tested, scores = week_files()
    scores["bars"] = {"T2": "trees"}
    r = settle(vc, (close, tested, scores))
    assert r.hotkeys[HK["A"]]["gain"] == {"T2": [30000, 800]} and r.hotkeys[HK["A"]]["earned"] == {"T2": "1376/1875"}


def t3_rows(losses: dict) -> list:
    return sorted([case, "T3", h, part, float(loss).hex()] for case, loss in losses.items() for h in (7, 28)
                  for part in ("cost", "revenue", "units"))


def test_a_t3_week_is_stratified_by_horizon(tmp_path):
    """T3 alone pays, strata t1 and cold at horizons 7 and 28; the same losses on every part and horizon as the T2
    vector give the same gain: G 20,000, SE 800 (each horizon a stratum of its own, each with the same ratio)."""
    c = world(tmp_path, name="t3.json", **{**T2_ONLY, "tracks": {
        **T2_ONLY["tracks"], "T2": {"weight_ppm": 150000, "g_full_micro": None, "strata": None},
        "T3": {"weight_ppm": 300000, "g_full_micro": 35000,
               "strata": [["t1", 7], ["t1", 28], ["cold", 7], ["cold", 28]]}}})
    slots = [[0, HK["A"], COLD["A"]]]
    tested = [{"hotkey": HK["A"], "pack_sha256": sha("pack-A"), "block": 1, "event": 1, "fallback": None}]
    close, tested_file, scores = week_files(slots=slots, tested=tested, zero={}, refs={HK["A"]: ["bar"]}, lineage={},
                                            runs={"pack:" + sha("pack-A"): "complete"})
    scores["rows"] = {"r0": t3_rows(flat(1000)), "panel:seasonal": t3_rows(flat(1000)),
                      "pack:" + sha("pack-A"): t3_rows(MODEL)}
    scores["bars"] = {"T3": "seasonal"}
    r = week_result(c, WEEK, close, tested_file, scores, (BASE_COLD, BASE_HOT))
    assert r.failed is None
    assert r.hotkeys[HK["A"]] == {"zero": None, "reference": {"T3": "bar"}, "gain": {"T3": [20000, 800]},
                                  "earned": {"T3": "751/1875"}}
    assert r.shares == {HK["A"]: "751/6250"}
    scores["rows"]["r0"][0][2] = None                # a T3 row without its horizon
    assert week_result(c, WEEK, close, tested_file, scores, (BASE_COLD, BASE_HOT)).failed == "files"


@pytest.mark.parametrize("code", ["copy", "failed-fetch", "refused-format", "decrypt"])
def test_the_packs_own_zero_code_is_carried_as_given(vc, code):
    close, tested, scores = week_files(zero={HK["F"]: code})
    r = settle(vc, (close, tested, scores))
    assert r.failed is None and r.hotkeys[HK["F"]] == {"zero": code, "reference": {}, "gain": {},
                                                       "earned": {"T2": "0/1"}}
    assert HK["F"] not in r.shares and code not in r.faults        # the pack's code is a zero, not a fault of ours


@pytest.mark.parametrize("code", ["", "Copy", "copy!", "x" * 33, 7, None])
def test_a_zero_code_that_is_not_a_code_fails_the_week(vc, code):
    close, tested, scores = week_files(zero={HK["F"]: code})
    assert settle(vc, (close, tested, scores)).failed == "files"


def test_the_first_week_pays_and_the_week_before_it_does_not(vc):
    """first_week is 10 in the vector contract: week 10 pays exactly as the vector week, week 9 pays no model."""
    assert settle(vc, week_files_for(10), week=10).shares == settle(vc).shares
    assert settle(vc, week_files_for(9), week=9).shares == {}


# --- a model's value is its entry's; a copy of a tested pack is refused ------------------------------------------

def _pack_row(scores, owner, text):
    scores["rows"][owner][0] = scores["rows"][owner][0][:4] + [text]


@pytest.mark.parametrize("text", ["nan", "inf", "-inf", (-979.0).hex(), (-0.0).hex()])
def test_a_packs_nan_infinite_or_negative_loss_zeroes_only_that_hotkey(vc, text):
    """The week is kept: A alone earns nothing (model-loss, or no gain at all for a loss of -0, which is 0), and B, H
    and K are paid as before, against the same references."""
    close, tested, scores = week_files()
    _pack_row(scores, "pack:" + sha("pack-A"), text)
    r = settle(vc, (close, tested, scores))
    assert r.failed is None
    if text == (-0.0).hex():
        assert r.hotkeys[HK["A"]]["zero"] is None                           # a loss of 0: a finite value, paid on
        return
    assert r.hotkeys[HK["A"]]["zero"] == "model-loss" and HK["A"] not in r.shares
    assert r.faults["model-loss"] == [HK["A"]]
    assert set(r.shares) == {HK["B"], HK["H"], HK["K"]} and all(Fraction(v) > 0 for v in r.shares.values())
    base = settle(vc)
    for n in "BHK":
        assert r.hotkeys[HK[n]]["earned"] == base.hotkeys[HK[n]]["earned"]


@pytest.mark.parametrize("text", ["nan", "inf", (-990.0).hex()])
def test_a_champions_nan_infinite_or_negative_loss_refuses_that_champion_only(vc, text):
    close, tested, scores = week_files()
    _pack_row(scores, "champion:" + sha("X"), text)
    r = settle(vc, (close, tested, scores))
    assert r.failed is None and r.hotkeys[HK["B"]]["zero"] == "champion-refused"
    assert any(f"champion {sha('X')[:10]} refused for the week (loss)" == n for n in r.notes)
    assert {HK["A"], HK["H"], HK["K"]} <= set(r.shares)


@pytest.mark.parametrize("owner", ["pack:" + sha("pack-A"), "champion:" + sha("X")])
@pytest.mark.parametrize("text", ["NaN", "-nan", "+inf", "infinity", "-0x1.0p+0 ", "979.0", "0x1.e98p+9", "-0x1p+0"])
def test_a_models_loss_that_is_not_float_hex_is_still_the_weeks_files_fault(vc, owner, text):
    close, tested, scores = week_files()
    _pack_row(scores, owner, text)
    assert settle(vc, (close, tested, scores)).failed == "files"


def _copy(k_block):
    """K's tested pack is A's (A's receipt is block 100): K's own pack and its rows leave the week."""
    close, tested, scores = week_files()
    k = next(t for t in tested["tested"] if t["hotkey"] == HK["K"])
    k.update(pack_sha256=sha("pack-A"), block=k_block)
    del scores["runs"]["pack:" + sha("pack-K")], scores["rows"]["pack:" + sha("pack-K")]
    return close, tested, scores


def test_a_later_receipt_of_the_same_tested_pack_is_a_copy_and_earns_zero(vc):
    r = settle(vc, _copy(109))
    assert r.failed is None
    assert r.hotkeys[HK["K"]]["zero"] == "copy" and HK["K"] not in r.shares
    assert r.faults["copy"] == [HK["K"]]
    assert r.hotkeys[HK["A"]]["zero"] is None and r.hotkeys[HK["A"]]["earned"] == {"T2": "751/1875"}


def _copy_of_y2(y2_run):
    """H tests Y2 itself, a pack another identity submitted in an earlier week: the writer named it first in H's
    list (the exact-copy champion), with Z, Y2's own champion, after it. Y2's champion run ends as given."""
    close, tested, scores = week_files()
    h = next(t for t in tested["tested"] if t["hotkey"] == HK["H"])
    h["pack_sha256"] = sha("Y2")
    scores["rows"]["pack:" + sha("Y2")] = scores["rows"].pop("pack:" + sha("pack-H"))
    scores["runs"]["pack:" + sha("Y2")] = scores["runs"].pop("pack:" + sha("pack-H"))
    scores["runs"]["champion:" + sha("Y2")] = y2_run
    if y2_run == "complete":
        scores["rows"]["champion:" + sha("Y2")] = rows(MODEL)
    return close, tested, scores


@pytest.mark.parametrize("y2_run", ["incomplete", "validator-crash", "complete"])
def test_a_hotkey_whose_list_names_its_own_tested_pack_is_a_copy_whatever_that_champions_run(vc, y2_run):
    """If the copied pack's champion run faults twice or is closed by our crash, it is dropped
    and H would be measured against Z and paid Y2's increment. The list itself says H tests a copy: zero `copy`,
    with no run needed, raised as a fault (the writer should have zeroed it first)."""
    r = settle(vc, _copy_of_y2(y2_run))
    assert r.failed is None
    assert r.hotkeys[HK["H"]]["zero"] == "copy" and HK["H"] not in r.shares
    assert HK["H"] in r.faults["copy"]
    assert r.hotkeys[HK["A"]]["earned"] == {"T2": "751/1875"}


def test_a_copy_the_writer_zeroed_earns_nothing_and_is_no_fault_of_ours(vc):
    """A copy of a pack that may not be a champion is never in any list; the writer zeroes it
    (champions.copies) and it is never run."""
    close, tested, scores = week_files()
    tested["tested"] = [t for t in tested["tested"] if t["hotkey"] != HK["H"]]
    del tested["references"][HK["H"]]
    tested["zero"][HK["H"]] = "copy"
    del scores["runs"]["pack:" + sha("pack-H")], scores["rows"]["pack:" + sha("pack-H")]
    for n in ("Y2", "Z"):
        del scores["runs"]["champion:" + sha(n)]
    r = settle(vc, (close, tested, scores))
    assert r.failed is None and r.hotkeys[HK["H"]]["zero"] == "copy" and HK["H"] not in r.shares
    assert "copy" not in r.faults


def test_the_earliest_receipt_keeps_the_pack_whatever_the_hotkey_order(vc):
    r = settle(vc, _copy(99))
    assert r.hotkeys[HK["A"]]["zero"] == "copy" and r.hotkeys[HK["K"]]["zero"] is None
    assert r.hotkeys[HK["K"]]["earned"] == {"T2": "751/1875"}
    close, tested, scores = _copy(100)
    next(t for t in tested["tested"] if t["hotkey"] == HK["K"])["event"] = 0       # same block, earlier event
    assert settle(vc, (close, tested, scores)).hotkeys[HK["A"]]["zero"] == "copy"
