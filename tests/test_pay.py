"""The world-model pay rule (invoera/pay.py) and contract-v2.0 (contract.load_world).

Every expected value below is worked out by hand and exact: a Fraction or an integer, never a float compared with a
tolerance, except where a test compares with the float scorer in scores.py."""
import dataclasses
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from invoera import contract as contracts
from invoera import pay, scores
from unittest import mock

from invoera.pay import (BAR, Entry, HotkeyFault, PayError, Provider, TrackBase, TrackGain, TrackSet, WeekFault,
                        earned, gain_and_se, to_u16, track_base, week_pay)

KEYS = ["5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",
        "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y", "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy",
        "5HGjWAeFDfFCWPsjFQdVV2Msvz2XtMktvgocEZcCj68kUMaw", "5CiPPseXPECbkjWCa6MnjNokrgYjMqmKndv2rSnekmSK2DjL",
        "5GNJqTPyNqANBkUVMN1LPPrxXnFouWXoe2wNSmmEoLctxiZY", "5HpG9w8EBLe5XCrbczpwq5TSXvedjrBGCwqxK1iQ7qUsSWFc",
        "5Ck5SLSHYac6WFt5UZRSsdJjwmpSZq85fd5TRNAdZQVzEAPT", "5HKPmK9GYtE1PSLsS1qiYU9xQ9Si1NcEhdeCq9sw5bqu4ns8",
        "5FCfAonRZgTFrTd9HREEyeJjDpT397KMzizE6T3DvebLFE7n", "5CDvHBym6RLoxTdX9MS1acpaDbNxaFagqM5LpBiFGjWT6o1n"]
A, B, C, P1, P2, P3, P4, P5, C1, C2, C3, C4 = KEYS


def make_key(i: int) -> str:
    """A valid SS58 address (prefix 42) of the 32-byte key [i] * 32 (i from 0 to 255)."""
    data = bytes([42]) + bytes([i]) * 32
    raw = data + hashlib.blake2b(b"SS58PRE" + data).digest()[:2]
    alphabet, n, text = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz", int.from_bytes(raw, "big"), ""
    while n:
        n, r = divmod(n, 58)
        text = alphabet[r] + text
    return text


def bw(name, week):
    """A business-week: an opaque business id (16 lowercase hex digits here) and a week."""
    return hashlib.sha256(str(name).encode()).hexdigest()[:16], week
SHIPPED = json.loads(contracts.WORLD_PATH.read_text(encoding="utf-8"))
LIMITS = {name: 1000 for name in contracts.ANSWER_LIMITS}
# The run and the week, set for an open contract (made-up values: none is measured yet).
SPEC = "ab" * 32
RUN = {"case_ms": 600, "start_seconds": 10, "pack_memory_bytes": 2 ** 30, "pack_threads": 1,
       "pack_scratch_bytes": 2 ** 20, "fetch_seconds": 86400, "champions_max": 1,
       "arch": [["cwm-gbt/1", SPEC], ["cwm-seq/1", "cd" * 32]], "pack_max_bytes": 2 ** 27, "pack_max_params": 2 ** 24, "machine_class": "x86-64-v3", "public_score_decimals": 3,
       "settle_bound_seconds": 432000, "chain_hold_seconds": 3600, "hub_hold_seconds": 7200, "pack_key": "5" * 64}
# The duplicate check, set for an open contract (made-up values: none is measured yet).
PROBE = {"probe_cases": 128, "probe_min_valid": 96, "probe_digest": "ef" * 32, "divergence_version": "cwm-div/1",
         "copy_ratio_ppm": 250000, "close_ratio_ppm": 500000, "probe_gap": {t: "0.5" for t in contracts.WORLD_TRACKS},
         "probe_floor_ppm": 500000, "public_refs": {"01" * 32: "base", "02" * 32: "neutral"}}
# The vector contract: z 3.73, min gain 5,000, G_full 35,000 on T2 to T4, T1 unset (so the track weights become 1/5,
# 2/5, 2/5), providers' part 7/10 and model part 3/10, open from week 10.
STRATA = {"T2": [["t1"], ["t2"], ["cold"]], "T3": [["t1", 7], ["t1", 28], ["cold", 7], ["cold", 28]],
          "T4": [["t1"], ["t2"]]}   # T4 has no cold cases by design
POOL_LISTS = [{"from_week": 10, "to_week": 61, "list_sha256": "5" * 64, "supersedes": None}]
OPEN = {"first_week": 10, "bar_rule": "champion", "min_confirm_worlds": 400, "submission_service": KEYS[-1],
        "pool_lists": POOL_LISTS,
        "tracks": {"T1": {"weight_ppm": None, "g_full_micro": None, "strata": None},
                   **{t: {"weight_ppm": w, "g_full_micro": 35000, "strata": STRATA[t]}
                      for t, w in (("T2", 150000), ("T3", 300000), ("T4", 300000))}}, **LIMITS, **RUN, **PROBE}
# Tracks with weights but no full-pay gain: none of them pays.
NO_PAYING = {"T1": {"weight_ppm": None, "g_full_micro": None, "strata": None},
             **{t: {"weight_ppm": w, "g_full_micro": None, "strata": None}
                for t, w in (("T2", 200000), ("T3", 400000), ("T4", 400000))}}


def world(tmp_path, name="c.json", **changes):
    path = tmp_path / name
    path.write_text(json.dumps({**SHIPPED, **changes}), encoding="utf-8")
    return contracts.load_world(path)


@pytest.fixture
def vc(tmp_path):
    return world(tmp_path, **OPEN)


def week_set(track, sizes):
    """A TrackSet with sizes[stratum] worlds in each stratum (a T3 world sits in both horizon strata of its group)."""
    worlds = {}
    for key, n in sizes.items():
        for i in range(n):
            case = f"{key[0]}-{i}"
            worlds.setdefault(case, (case, key[0], []))[2].append(key)
    return pay.track_set(track, list(worlds.values()))


SETS = {t: week_set(t, {tuple(k): 200 for k in STRATA[t]}) for t in STRATA}
SETS["T1"] = week_set("T1", {("t1",): 200})   # T1 does not pay under the vector contract


def week_base(c, track, sizes, r0=1):
    """The week's TrackBase on the same worlds as week_set(track, sizes): R0 and the bar lose `r0` on every part."""
    worlds = {}
    for key, n in sizes.items():
        for i in range(n):
            case = f"{key[0]}-{i}"
            worlds.setdefault(case, (case, key[0], {}))[2][key] = {part: r0 for part in scores.WEIGHTS[track]}
    week = list(worlds.values())
    return track_base(c, track, week, {cid: {k: dict(parts) for k, parts in st.items()} for cid, _, st in week})


_BASES: dict = {}


def week_bases(c, **sizes):
    """The week's bases under contract c on the paying tracks: 200 worlds a stratum, unless `sizes` names others."""
    key = (c._digest, repr(sorted(sizes.items())))
    if key not in _BASES:
        _BASES[key] = {t: week_base(c, t, sizes.get(t, {tuple(k): 200 for k in STRATA[t]})) for t in STRATA}
    return _BASES[key]


WEEK = "the week's base"   # a TrackGain's base the helper pay_week fills in with the week's base of its track


def gain(track, g, se=0):
    return TrackGain(g, se, SETS[track], track, WEEK)


def pay_week(c, week, entries, providers=(), bases=None):
    """week_pay with the week's bases (week_bases(c) unless given); every TrackGain whose base is WEEK is given the
    worlds and digest of the base of its track, as gain_and_se would have made it."""
    bases = week_bases(c) if bases is None else bases

    def fill(g):
        if isinstance(g, TrackGain) and g.base == WEEK and isinstance(bases, dict) and isinstance(bases.get(g.track),
                                                                                                  TrackBase):
            return dataclasses.replace(g, worlds=bases[g.track].worlds, base=bases[g.track]._digest)
        return g

    if isinstance(entries, dict):
        entries = {h: dataclasses.replace(e, gains={t: fill(g) for t, g in e.gains.items()})
                   if isinstance(e, Entry) and isinstance(e.gains, dict) else e for h, e in entries.items()}
    return week_pay(c, week, entries, providers, bases)


# --- the contract file ---------------------------------------------------------------------------------------------

def test_shipped_contract_loads_closed_with_its_pay_values():
    c = contracts.load_world()
    assert c.version == "contract-v2.0" and c.first_week is None
    # T1 is scored and shown but carries no weight; T2, T3 and T4 split the model part 1/5, 2/5, 2/5.
    assert pay.paying_tracks(c) == {"T2": Fraction(1, 5), "T3": Fraction(2, 5), "T4": Fraction(2, 5)}
    assert c.tracks["T1"] == {"weight_ppm": None, "g_full_micro": None, "strata": None}
    assert [(c.tracks[t]["weight_ppm"], c.tracks[t]["g_full_micro"]) for t in ("T2", "T3", "T4")] == [
        (200000, 73000), (400000, 40000), (400000, 45000)]
    assert c.min_confirm_worlds == 4000 and c.bar_rule == "panel"
    assert (c.data_share_ppm, c.test_z, c.test_slots, c.min_gain_micro) == (700000, "3.73", 128, 5000)
    assert (c.min_worlds_per_stratum, c.provider_cap_ppm, c.provider_full_bweeks) == (200, 200000, 100)


def test_shipped_contract_names_no_key_of_the_owner():
    # The base-model miner's keys and the owner's validator are a private validator setting, never in the contract.
    text = contracts.WORLD_PATH.read_text(encoding="utf-8")
    assert not any(word in text for word in ("bootstrap", "coldkey", "provider_validator", "hotkey"))
    assert SHIPPED["submission_service"] is None and SHIPPED["netuid"] is None


def test_the_running_loader_refuses_v2():
    with pytest.raises(ValueError, match="this release of the code runs contract-v1.4"):
        contracts.load(contracts.WORLD_PATH)


def test_a_world_contract_is_made_only_by_load_world(vc):
    data = {f.name: getattr(vc, f.name) for f in dataclasses.fields(vc) if f.name != "_made"}
    with pytest.raises(ValueError, match="only from contract.load_world"):
        contracts.WorldContract(**data)
    with pytest.raises(ValueError, match="only from contract.load_world"):
        contracts.WorldContract(**data, _made=object())


@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle 0", "pickle 2", "pickle 5", "reduce_ex"])
def test_a_world_contract_is_not_pickled_or_copied(vc, how):
    # On purpose: only the object load_world made in this process passes check_world, so a copy could never be paid on.
    import copy
    import pickle
    call = {"copy": lambda: copy.copy(vc), "deepcopy": lambda: copy.deepcopy(vc), "pickle 0": lambda: pickle.dumps(vc, 0),
            "pickle 2": lambda: pickle.dumps(vc, 2), "pickle 5": lambda: pickle.dumps(vc, 5),
            "reduce_ex": lambda: vc.__reduce_ex__(4)}[how]
    with pytest.raises(TypeError, match="not pickled or copied: call contract.load_world"):
        call()


def test_a_deeply_nested_contract_file_is_refused_with_a_message_of_ours(tmp_path):
    for depth in (9, 100, 100_000):
        path = tmp_path / f"deep{depth}.json"
        path.write_text(json.dumps({**SHIPPED, "pool_lists": None})[:-1] + ', "x": ' + "[" * depth + "]" * depth
                        + ', "z": [1]}', encoding="utf-8")         # the deepest point, not the last one, counts
        with pytest.raises(ValueError, match="nested deeper than 8") as e:
            contracts.load_world(path)
        assert len(str(e.value)) < 200 + len(str(path))
    # a string holding escapes ends where it ends: a deep value after it is still counted, never left to the parser
    path = tmp_path / "escaped.json"
    path.write_text(json.dumps({**SHIPPED, "e": 'a\\b"c\n'})[:-1] + ', "x": ' + "[" * 100_000 + "]" * 100_000 + "}",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="nested deeper than 8"):
        contracts.load_world(path)
    # brackets inside a string are text, not nesting; 8 levels (the top object and 7) are read (and refused only as an unknown field)
    path = tmp_path / "flat.json"
    path.write_text(json.dumps({**SHIPPED, "x": "[" * 50 + '\\"[' + "{" * 50, "y": [[[[[[[1]]]]]]]}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown fields \['x', 'y'\]"):
        contracts.load_world(path)


@pytest.mark.parametrize("value", ["0.5", "1e3", "NaN", "-Infinity"])
def test_no_json_float_is_read(tmp_path, value):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(SHIPPED)[:-1] + f', "x": {value}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="every number in contract-v2.0 is an integer or a decimal string"):
        contracts.load_world(path)


def test_missing_and_unknown_fields_are_refused(tmp_path):
    data = {k: v for k, v in SHIPPED.items() if k != "test_slots"}
    data["confirm_worlds"] = 400
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing fields \['test_slots'\], unknown fields \['confirm_worlds'\]"):
        contracts.load_world(path)
    path.write_text(json.dumps({**SHIPPED, "version": "contract-v1.4"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a contract-v2.0 file"):
        contracts.load_world(path)


def test_z_at_least_the_bonferroni_value_for_the_slot_count(tmp_path):
    # 128 slots x 4 tracks = 512 tests at family alpha 0.05: the quantile at 1 - 0.05/512 is 3.7250; 192 slots: 3.8261.
    assert float(contracts.bonferroni_z(Fraction(1, 20), 512)) == pytest.approx(3.7250, abs=1e-4)
    assert float(contracts.bonferroni_z(Fraction(1, 20), 768)) == pytest.approx(3.8261, abs=1e-4)
    world(tmp_path, test_z="3.7251")
    with pytest.raises(ValueError, match=r"test_z 3\.72 is under 3\.7250, the Bonferroni value for 128 slots x 4"):
        world(tmp_path, test_z="3.72")
    with pytest.raises(ValueError, match="for 192 slots x 4 tracks at family alpha 0.05"):
        world(tmp_path, test_slots=192)
    world(tmp_path, test_slots=192, test_z="3.83")


@pytest.mark.parametrize("changes, message", [
    ({"test_z": "3"}, "test_z must be a decimal string"),
    ({"test_z": "03.73"}, "test_z must be a decimal string"),
    ({"test_z": 4}, "test_z must be a decimal string"),
    ({"test_quantile": "t"}, 'test_quantile must be "normal"'),
    ({"test_family_alpha": "1.0"}, "test_family_alpha must be a decimal string above 0 and below 1"),
    ({"test_family_alpha": "0.0"}, "test_family_alpha must be a decimal string above 0 and below 1"),
    ({"test_slots": 0}, "test_slots must be at least 1"),
    ({"min_gain_micro": 0}, "min_gain_micro must be at least 1"),
    ({"data_share_ppm": 0}, "data_share_ppm must be a whole number from 1 to 999999"),
    ({"data_share_ppm": 1000000}, "data_share_ppm must be a whole number from 1 to 999999"),
    ({"data_share_ppm": True}, "data_share_ppm must be a whole number from 1 to 999999"),
    ({"tracks": {"T2": {"weight_ppm": 1, "g_full_micro": None, "strata": None}}},
     "tracks must give exactly T1, T2, T3, T4"),
    ({"tracks": {**OPEN["tracks"], "T2": {"weight_ppm": 0, "g_full_micro": None, "strata": None}}},
     "tracks.T2.weight_ppm must be null or a whole number from 1 to 1000000"),
    ({"tracks": {**OPEN["tracks"], "T2": {"weight_ppm": 1, "g_full_micro": 5000, "strata": None}}},
     "tracks.T2.g_full_micro must be null or above min_gain_micro"),
    ({"tracks": {**OPEN["tracks"], "T2": {"weight_ppm": 1, "g_full_micro": None}}},
     "tracks.T2 must give exactly weight_ppm, g_full_micro and strata"),
    *[({"tracks": {**OPEN["tracks"], track: {"weight_ppm": 1, "g_full_micro": None, "strata": bad}}},
       f"tracks.{track}.strata must be null or distinct strata")
      for track, bad in (("T2", []), ("T2", [["cold"]]), ("T2", [["t1"], ["t1"]]), ("T2", [["t1", 7]]),
                         ("T2", [["T1"]]), ("T2", [["t1"], "t2"]), ("T3", [["t1"]]), ("T3", [["t1", 0]]),
                         ("T3", [["t1", True]]), ("T2", {"t1": 1}))],
    ({"bar_rule": "best"}, 'bar_rule must be "panel" or "champion"'),
    ({"min_worlds_per_stratum": 1}, "min_worlds_per_stratum must be at least 2"),
    ({"min_confirm_worlds": 199}, "min_confirm_worlds must be null or at least min_worlds_per_stratum"),
    ({"provider_cap_ppm": 0}, "provider_cap_ppm must be a whole number from 1 to 1000000"),
    ({"provider_full_bweeks": 0}, "provider_full_bweeks must be at least 1"),
    ({"answer_max_depth": 0}, "answer_max_depth must be null or at least 1"),
    ({"round_seconds": 604801}, "must be whole days"),
    ({"settle_seconds": 0}, "settle_seconds must be above 0 and below round_seconds"),
    ({"first_week": -1}, "first_week must be null"),
    ({"submission_fee_gamma": 1}, "submission_fee_gamma must be a whole number"),
    ({"submission_service": "5Grw"}, "submission_service must be null or an SS58 address"),
    ({"netuid": 65536}, "netuid must be null or a subnet id"),
    # one network rule everywhere (status.is_network): the weekly contract, the command line and every week file
    *[({"network": v}, "network must be a network's name")
      for v in ("", "Finney", "wss://entrypoint-finney.opentensor.ai:443", "ws://127.0.0.1:9944", "f" * 33,
                "finney test", "Test", "finney\n", None, 5)],
    *[({name: v}, f"{name} must be null or whole seconds from 1 to 10000000")
      for name in ("fetch_seconds", "chain_hold_seconds", "hub_hold_seconds")   # spelled out
      for v in (0, 10 ** 7 + 1, True, "30")],
    # each run bound, spelled out (not read from the code under test): one below, one above, and a wrong type
    *[({name: v}, f"{name} must be null or {unit} from {least} to {most}")
      for name, least, most, unit in (("case_ms", 10, 60000, "whole milliseconds"),
                                      ("start_seconds", 1, 300, "whole seconds"),
                                      ("pack_memory_bytes", 2 ** 26, 2 ** 34, "bytes"),
                                      ("pack_scratch_bytes", 0, 2 ** 30, "bytes"),
                                      ("champions_max", 0, 8, "a whole number"),
                                      ("pack_max_bytes", 2 ** 20, 2 ** 30, "bytes"),
                                      ("pack_max_params", 1, 2 ** 28, "a whole number"))
      for v in (least - 1, most + 1, True, str(least))],
    *[({"pack_threads": v}, "pack_threads must be null or 1") for v in (0, 2, True, "1")],
    ({"pack_memory_bytes": 2 ** 29 - 1, "pack_max_bytes": 2 ** 27}, "pack_memory_bytes must be at least 4 x pack_max"),
    *[({"arch": v}, "arch must be null or a list of 1 to 8 pairs")
      for v in ("cwm-gbt/1", [], [["cwm-gbt/1", SPEC]] * 2, [[f"m{i}/1", SPEC] for i in range(9)],
                [["cwm-gbt", SPEC]], [["cwm-gbt/0", SPEC]], [["CWM/1", SPEC]], [["a/1.0", SPEC]], [["", SPEC]],
                [["cwm-gbt/1", SPEC.upper()]], [["cwm-gbt/1", SPEC[:-1]]], [["cwm-gbt/1"]],
                [["cwm-gbt/1", SPEC, SPEC]], [("cwm-gbt/1", 1)], [{"cwm-gbt/1": SPEC}], [1])],
    *[({"machine_class": v}, "machine_class must be null or 1 to 32") for v in ("", "X86", "a" * 33, "-x", 3)],
    ({"publish_grace_blocks": None}, "publish_grace_blocks must be a whole number from 1 to 7200"),
    ({"publish_grace_blocks": 0}, "publish_grace_blocks must be a whole number from 1 to 7200"),
    ({"publish_grace_blocks": 7201}, "publish_grace_blocks must be a whole number from 1 to 7200"),
    ({"public_score_decimals": 7}, "public_score_decimals must be null or a whole number from 0 to 6"),
    ({"public_score_decimals": -1}, "public_score_decimals must be null or a whole number from 0 to 6"),
    ({"tested_pack": "best"}, 'tested_pack must be "last" or "best_exam"'),
    ({"tested_pack": None}, 'tested_pack must be "last" or "best_exam"'),
    ({"exam_reveal": "now"}, 'exam_reveal must be "scored" or "close"'),
    ({"settle_overrun": "burn"}, 'settle_overrun must be "carry" or "fail"'),
    ({"pack_keys_public": "after_window"}, 'pack_keys_public must be "never" or "at_settle"'),
    ({"settle_bound_seconds": 0}, "settle_bound_seconds must be null or whole seconds from 1 to 10000000"),
    ({"settle_bound_seconds": 43200}, "settle_bound_seconds must be above settle_seconds and below round_seconds"),
    ({"settle_bound_seconds": 604800}, "settle_bound_seconds must be above settle_seconds and below round_seconds"),
    ({"settle_bound_seconds": 432000, "chain_hold_seconds": 432000}, "chain_hold_seconds must be below settle_bound"),
    ({"settle_bound_seconds": 432000, "hub_hold_seconds": 500000}, "hub_hold_seconds must be below settle_bound"),
    *[({"pack_key": v}, "pack_key must be null or an X25519 public key")
      for v in ("0" * 64, "5" * 63, "A" * 64, "g" * 64, 5)],
    ({"pack_keys_public": "at_settle"}, 'pack_keys_public "at_settle" needs pack_key'),
    ({"tested_pack": "best_exam", "tracks": NO_PAYING}, 'tested_pack "best_exam" needs a paying track'),
])
def test_values_pay_cannot_run_on_are_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(".", r"\.")):
        world(tmp_path, **changes)


@pytest.mark.parametrize("network", ["finney", "test", "local", "f" * 32, "0-net"])
def test_the_world_contract_takes_every_network_name_the_week_files_take(tmp_path, network):
    """contract-v2.0 holds its network to status.is_network, as the weekly contract, --network and every week file
    do, so a contract that loads names a network the week files can carry."""
    assert world(tmp_path, network=network).network == network


def test_a_pay_start_needs_the_champion_bar_a_paying_track_and_every_limit(tmp_path):
    assert world(tmp_path, **OPEN).first_week == 10
    with pytest.raises(ValueError, match='sets first_week must have bar_rule "champion"'):
        world(tmp_path, **{**OPEN, "bar_rule": "panel"})
    with pytest.raises(ValueError, match="must have a track with weight_ppm and g_full_micro"):
        world(tmp_path, **{**OPEN, "tracks": NO_PAYING})
    with pytest.raises(ValueError, match="must set min_confirm_worlds, answer_max_keys"):
        world(tmp_path, **{**OPEN, "min_confirm_worlds": None, "answer_max_keys": None})
    with pytest.raises(ValueError, match="must set submission_service"):
        world(tmp_path, **{**OPEN, "submission_service": None})
    no_t3 = {**OPEN["tracks"], "T3": {**OPEN["tracks"]["T3"], "strata": None}}
    with pytest.raises(ValueError, match="sets first_week must give the strata of T3"):
        world(tmp_path, **{**OPEN, "tracks": no_t3})


def test_the_shipped_run_and_week_fields():
    c = contracts.load_world()
    assert all(getattr(c, name) is None for name in NULL_UNTIL_FIXED)
    assert (c.publish_grace_blocks, c.tested_pack, c.exam_reveal, c.settle_overrun, c.pack_keys_public) == (
        25, "last", "scored", "carry", "never")


NULL_UNTIL_FIXED = ("case_ms", "start_seconds", "pack_memory_bytes", "pack_threads", "pack_scratch_bytes",
                    "fetch_seconds", "champions_max", "arch", "pack_max_bytes", "pack_max_params", "machine_class",
                    "public_score_decimals", "settle_bound_seconds", "chain_hold_seconds", "hub_hold_seconds",
                    "pack_key")   # spelled out here, not read from the code under test


def test_the_fields_that_wait_are_exactly_these():
    assert set(contracts.RUN_FIELDS) == set(NULL_UNTIL_FIXED)


@pytest.mark.parametrize("name", NULL_UNTIL_FIXED)
def test_a_pay_start_needs_every_run_and_week_field(tmp_path, name):
    with pytest.raises(ValueError, match=f"sets first_week must set .*{name}"):
        world(tmp_path, **{**OPEN, name: None})


@pytest.mark.parametrize("edge", [
    {"case_ms": 10, "start_seconds": 1, "pack_scratch_bytes": 0, "champions_max": 0, "pack_max_bytes": 2 ** 20,
     "pack_max_params": 1, "pack_memory_bytes": 2 ** 26, "arch": [["a/1", SPEC]], "first_week": None},
    {"case_ms": 60000, "start_seconds": 300, "pack_scratch_bytes": 2 ** 30, "champions_max": 8,
     "pack_max_bytes": 2 ** 30, "pack_max_params": 2 ** 28, "pack_memory_bytes": 2 ** 34,
     "arch": [[f"m{i}/999999", SPEC] for i in range(8)]},
    {"pack_max_bytes": 2 ** 27, "pack_memory_bytes": 2 ** 29},        # exactly 4 x
    {"pack_max_bytes": None, "pack_memory_bytes": 2 ** 26, "first_week": None},   # the 4 x rule waits on both
])
def test_the_run_bounds_hold_their_edges(tmp_path, edge):
    c = world(tmp_path, **{**OPEN, **edge})
    for name, value in edge.items():
        want = tuple(tuple(p) for p in value) if name == "arch" else value
        assert getattr(c, name) == want


def test_arch_loads_read_only(tmp_path):
    c = world(tmp_path, **OPEN)
    assert c.arch == (("cwm-gbt/1", SPEC), ("cwm-seq/1", "cd" * 32))
    assert isinstance(c.arch, tuple) and all(isinstance(p, tuple) for p in c.arch)


@pytest.mark.parametrize("bound", [10, 43200, 604800, 9999999])
def test_the_settle_bound_is_checked_whatever_the_rounds_offset(tmp_path, bound):
    for offset in (0, 86400, 432000):
        with pytest.raises(ValueError, match="settle_bound_seconds must be above settle_seconds and below round"):
            world(tmp_path, **{**OPEN, "round_offset_seconds": offset, "settle_bound_seconds": bound})
        assert world(tmp_path, **{**OPEN, "round_offset_seconds": offset}).settle_bound_seconds == 432000


def test_a_pay_start_needs_at_least_one_champion(tmp_path):
    with pytest.raises(ValueError, match="must set champions_max to at least 1: with none, a near-copy"):
        world(tmp_path, **{**OPEN, "champions_max": 0})
    assert world(tmp_path, **{**OPEN, "champions_max": 0, "first_week": None}).champions_max == 0
    assert world(tmp_path, **{**OPEN, "champions_max": 1}).champions_max == 1


@pytest.mark.parametrize("old, new", [
    ('"version": "contract-v2.0",', '"version": "contract-v2.0", "version": "contract-v2.0",'),      # the top
    ('"tracks": {', '"tracks": {"T9": null, "T9": null, '),                                           # depth 2
    ('"weight_ppm": null', '"weight_ppm": null, "weight_ppm": null'),                                  # depth 3
    ('"first_week": null', '"first_week": null, "first_week": 7'),                                    # a new value
])
def test_a_repeated_key_is_refused_at_any_depth(tmp_path, old, new):
    text = json.dumps(SHIPPED)
    assert text.count(old) >= 1
    path = tmp_path / "c.json"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="a key repeated in one object .*contract-v2.0 is canonical"):
        contracts.load_world(path)


# X25519: p and the five canonical u of small order, spelled out here (from D. J. Bernstein's list of weak Curve25519
# public keys and libsodium's has_small_order, less their forms at or above p); the tests below derive the set again.
P25519 = 2 ** 255 - 19
SMALL = (0, 1, P25519 - 1, 325606250916557431795983626356110631294008115727848805560023387167927233504,
         39382357235489614581723060781553021112529911719440698176882885853963445705823)


def u_hex(u: int) -> str:
    return u.to_bytes(32, "little").hex()


def _double(x):
    """x(2P) on Curve25519 from x(P) (A = 486662); None for the point at infinity."""
    den = 4 * x * (x * x + 486662 * x + 1) % P25519
    return None if den == 0 else pow(x * x - 1, 2, P25519) * pow(den, -1, P25519) % P25519


def test_each_listed_point_has_order_dividing_8():
    assert contracts.X25519_P == P25519 and contracts.X25519_SMALL_ORDER == frozenset(SMALL)
    for u in SMALL:
        x, steps = u, 0
        while x is not None:
            x, steps = _double(x), steps + 1
        assert 1 <= steps <= 4       # order 2, 4 or 8: infinity after 1, 2 or 3 doublings (and one more step to see it)
    assert _double(9) is not None    # the base point, for contrast


def _poly_mod(a, m):
    a = a[:]
    inv = pow(m[-1], -1, P25519)
    while len(a) >= len(m):
        c, shift = a[-1] * inv % P25519, len(a) - len(m)
        for i, mi in enumerate(m):
            a[shift + i] = (a[shift + i] - c * mi) % P25519
        while a and a[-1] == 0:
            a.pop()
    return a


def _roots_in_field(f) -> int:
    """The number of distinct roots of f in F_p: the degree of gcd(f, x^p - x)."""
    def mul(a, b):
        r = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                r[i + j] = (r[i + j] + ai * bj) % P25519
        return _poly_mod(r, f)
    result, base, e = [1], [0, 1], P25519
    while e:
        if e & 1:
            result = mul(result, base)
        base, e = mul(base, base), e >> 1
    g = result + [0] * max(0, 2 - len(result))
    g[1] = (g[1] - 1) % P25519
    while g and g[-1] == 0:
        g.pop()
    a, b = f, g
    while b:
        a, b = b, _poly_mod(a, b)
    return len(a) - 1


def test_no_other_canonical_point_has_order_dividing_8():
    # order 2: u = 0, or a root of u^2 + A u + 1, of which F_p has none (A^2 - 4 is not a square)
    assert pow((486662 ** 2 - 4) % P25519, (P25519 - 1) // 2, P25519) == P25519 - 1
    # order 4: x(2P) = 0 means (u^2 - 1)^2 = 0, so u = 1 or p - 1
    # order 8: x(2P) = s (s = 1 or p - 1): (u^2 - 1)^2 - 4 s u (u^2 + A u + 1) = 0, a quartic; count its roots in F_p
    counts = {}
    for s in (1, -1):
        quartic = [1, -4 * s % P25519, (-2 - 4 * s * 486662) % P25519, -4 * s % P25519, 1]   # low degree first
        counts[s] = _roots_in_field(quartic)
        for u in SMALL[3:]:
            assert (sum(c * pow(u, i, P25519) for i, c in enumerate(quartic)) % P25519 == 0) == (s == 1)
    assert counts == {1: 2, -1: 0}       # so the two of order 8 listed are all of them


@pytest.mark.parametrize("u", [*SMALL, P25519, P25519 + 1, P25519 + SMALL[3], 2 ** 255 - 1, 2 ** 256 - 1])
def test_a_weak_or_non_canonical_pack_key_is_refused(tmp_path, u):
    assert not contracts.x25519_key_ok(u_hex(u))
    with pytest.raises(ValueError, match="pack_key must be null or an X25519 public key"):
        world(tmp_path, **{**OPEN, "pack_key": u_hex(u)})


@pytest.mark.parametrize("u", [2, 9, P25519 - 2, SMALL[3] + 1, int("55" * 32, 16)])
def test_a_canonical_pack_key_of_large_order_loads(tmp_path, u):
    assert contracts.x25519_key_ok(u_hex(u))
    assert world(tmp_path, **{**OPEN, "pack_key": u_hex(u)}).pack_key == u_hex(u)


def test_best_exam_and_at_settle_load_when_their_needs_are_met(tmp_path):
    c = world(tmp_path, **{**OPEN, "tested_pack": "best_exam", "pack_keys_public": "at_settle",
                           "exam_reveal": "close", "settle_overrun": "fail", "champions_max": 2})
    assert (c.tested_pack, c.pack_keys_public, c.exam_reveal, c.settle_overrun) == (
        "best_exam", "at_settle", "close", "fail")
    paying_closed = {**OPEN, "first_week": None, "tested_pack": "best_exam"}
    assert world(tmp_path, **paying_closed).tested_pack == "best_exam"     # a paying track, the week still closed


def test_pay_refuses_a_contract_changed_after_loading(vc):
    # by replace, valid values included (P2a), and in place, which the read-only tracks refuse (P2b)
    for bad in (dataclasses.replace(vc, test_z="1.0"), dataclasses.replace(vc, bar_rule="panel"),
                dataclasses.replace(vc, min_gain_micro=1, test_z="9.0", data_share_ppm=1)):
        with pytest.raises(WeekFault, match="values are not the ones contract.load_world read"):
            pay_week(bad, 10, {A: Entry({"T3": gain("T3", 30000, 2000)})})
    with pytest.raises(TypeError):
        vc.tracks["T3"]["g_full_micro"] = 1
    with pytest.raises(TypeError):
        vc.tracks["T5"] = {}
    with pytest.raises(WeekFault, match="load_world"):
        earned(SHIPPED, "T3", 30000, 2000)
    contracts.check_world(vc)


def _list(start, sha, supersedes=None, record="9" * 64, weeks=52):
    return {"from_week": start, "to_week": start + weeks - 1, "list_sha256": sha * 64,
            "supersedes": None if supersedes is None else {"list_sha256": supersedes * 64, "record_sha256": record}}


IN_FORCE = [_list(10, "a"), _list(20, "b", "a"), _list(30, "c", "b"), _list(82, "d")]
IN_FORCE_WEEKS = {9: None, 10: "a", 19: "a", 20: "b", 29: "b", 30: "c", 61: "c", 71: "c", 81: "c", 82: "d",
                  133: "d", 134: None}


def test_a_pay_start_needs_a_pool_list(tmp_path):
    assert contracts.load_world().pool_lists is None                 # the shipped file: closed, no list yet
    with pytest.raises(ValueError, match="a contract that sets first_week must set pool_lists"):
        world(tmp_path, **{**OPEN, "pool_lists": None})


def test_the_pool_list_in_force_is_the_latest_that_holds_the_week(tmp_path):
    vc = world(tmp_path, **{**OPEN, "pool_lists": IN_FORCE})
    assert vc.pool_lists[1] == contracts.PoolList(20, 71, "b" * 64, contracts.Supersedes("a" * 64, "9" * 64))
    assert vc.pool_lists[0].supersedes is None
    found = {w: getattr(contracts.list_in_force(vc.pool_lists, w), "list_sha256", "-")[0] for w in IN_FORCE_WEEKS}
    assert found == {w: s or "-" for w, s in IN_FORCE_WEEKS.items()}
    assert IN_FORCE_WEEKS == {9: None, 10: "a", 19: "a", 20: "b", 29: "b", 30: "c", 61: "c", 71: "c", 81: "c",
                              82: "d", 133: "d", 134: None}
    assert contracts.list_in_force(None, 10) is None
    assert contracts.pool_lists_value(vc) == IN_FORCE
    contracts.check_world(vc)                                          # the digest holds the lists as read
    with pytest.raises(dataclasses.FrozenInstanceError):
        vc.pool_lists[0].from_week = 11
    with pytest.raises(ValueError, match="not the ones contract.load_world read"):
        contracts.check_world(dataclasses.replace(vc, pool_lists=vc.pool_lists[:1]))


POOL_LISTS_REFUSED = [   # pool_lists values load_world refuses, open or closed (the pool-files vectors carry them)
    ({"from_week": 10}, "pool_lists must be null or a list of 1 to 64 entries"),
    ([], "pool_lists must be null or a list of 1 to 64 entries"),
    ([_list(10 + 52 * i, "a") for i in range(65)], "pool_lists must be null or a list of 1 to 64 entries"),
    ([{**_list(10, "a"), "x": 1}], "each pool_lists entry must be"),
    ([{k: v for k, v in _list(10, "a").items() if k != "supersedes"}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "from_week": -1}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "from_week": True}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "from_week": 10 ** 6, "to_week": 10 ** 6 + 51}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "to_week": "61"}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "list_sha256": "A" * 64}], "each pool_lists entry must be"),
    ([{**_list(10, "a"), "list_sha256": "a" * 63}], "each pool_lists entry must be"),
    ([_list(10, "a"), {**_list(20, "b"), "supersedes": {"list_sha256": "a" * 64}}], "each pool_lists entry must be"),
    ([_list(10, "a"), {**_list(20, "b"), "supersedes": "a" * 64}], "each pool_lists entry must be"),
    ([_list(10, "a"), {**_list(20, "b", "a"), "supersedes": {"list_sha256": "a" * 64, "record_sha256": "9" * 64,
                                                               "x": None}}], "each pool_lists entry must be"),
    ([_list(10, "a"), _list(20, "b", "a", record="G" * 64)], "each pool_lists entry must be"),
    ([_list(10, "a", weeks=51)], "each pool list must commit 52 weeks"),
    ([_list(10, "a", weeks=53)], "each pool list must commit 52 weeks"),
    ([_list(62, "b"), _list(10, "a")], "sorted by from_week"),
    ([_list(10, "a"), _list(10, "b", "a")], "sorted by from_week"),
    ([_list(10, "a"), _list(62, "a")], "a list_sha256 is named by two pool_lists entries"),
    ([_list(10, "a"), _list(61, "b")], "the pool list from week 61 supersedes nothing, so it must start after"),
    ([_list(10, "a"), _list(20, "b", "a"), _list(62, "c")], "the pool list from week 62 supersedes nothing"),
    ([_list(10, "a"), _list(20, "b", "c")], "the pool list from week 20 supersedes a list no earlier entry names"),
    ([_list(10, "a"), _list(70, "b", "a")], "the pool list from week 70 must supersede the list in force"),
    ([_list(10, "a"), _list(62, "b"), _list(70, "c", "a")], "the pool list from week 70 must supersede the list in force"),
    ([_list(10, "a"), _list(20, "b", "a"), _list(30, "c", "a")], "the pool list from week 30 must supersede"),
]


@pytest.mark.parametrize("lists, message", POOL_LISTS_REFUSED)
def test_a_pool_lists_value_that_cannot_be_read_is_refused(tmp_path, lists, message):
    with pytest.raises(ValueError, match=message):
        world(tmp_path, **{**OPEN, "pool_lists": lists})
    with pytest.raises(ValueError, match=message):                    # closed or open alike
        world(tmp_path, name="closed.json", pool_lists=lists)


EDGE = [_list(10, "a"), _list(61, "b", "a")]      # b supersedes a from a's last week
EDGE_WEEKS = {60: "a", 61: "b", 62: "b", 112: "b", 113: None}


def test_a_supersession_may_start_on_the_replaced_lists_last_week(tmp_path):
    vc = world(tmp_path, **{**OPEN, "pool_lists": EDGE})
    assert vc.pool_lists[0].to_week == vc.pool_lists[1].from_week == 61
    found = {w: getattr(contracts.list_in_force(vc.pool_lists, w), "list_sha256", "-")[0] for w in EDGE_WEEKS}
    assert found == {w: s or "-" for w, s in EDGE_WEEKS.items()}
    with pytest.raises(ValueError, match="the pool list from week 62 must supersede the list in force"):
        world(tmp_path, name="after.json", **{**OPEN, "pool_lists": [_list(10, "a"), _list(62, "b", "a")]})


def test_a_pool_list_from_week_62_after_one_from_week_10_is_the_next_one(tmp_path):
    vc = world(tmp_path, pool_lists=[_list(10, "a"), _list(62, "b"), _list(200, "c")])   # a gap is allowed
    assert [contracts.list_in_force(vc.pool_lists, w).list_sha256[0] for w in (61, 62, 113, 200)] == list("abbc")
    assert contracts.list_in_force(vc.pool_lists, 150) is None


# --- rounding ------------------------------------------------------------------------------------------------------

def test_round_half_even_and_nearest_sqrt():
    assert [pay.round_half_even(Fraction(n, 2)) for n in (-3, -1, 1, 3, 5)] == [-2, 0, 0, 2, 2]
    assert [pay.nearest_sqrt(Fraction(x)) for x in (0, 1, 2, 3, 4)] == [0, 1, 1, 2, 2]
    # Ties: sqrt(2.25) = 1.5 -> 2, sqrt(6.25) = 2.5 -> 2, sqrt(12.25) = 3.5 -> 4.
    assert [pay.nearest_sqrt(Fraction(x, 4)) for x in (9, 25, 49)] == [2, 2, 4]
    # Just either side of a tie.
    assert pay.nearest_sqrt(Fraction(25, 4) + Fraction(1, 10 ** 30)) == 3
    assert pay.nearest_sqrt(Fraction(49, 4) - Fraction(1, 10 ** 30)) == 3
    big = 10 ** 40 + 12345
    assert pay.nearest_sqrt(Fraction(big * big)) == big
    with pytest.raises(WeekFault):
        pay.nearest_sqrt(Fraction(-1))


# --- the vectors ---------------------------------------------------------------------------------------------------

def test_v1_nobody_earns(vc):
    # T3: gain 9,000, SE 2,000: LCB 9,000 - 7,460 = 1,540, under the 5,000 floor.
    out = pay_week(vc, 10, {A: Entry({"T3": gain("T3", 9000, 2000)})})
    assert out.shares == {} and out.unearned == 1 and out.earned[A]["T3"] == 0


def test_v2_one_earns_part(vc):
    # LCB 30,000 - 7,460 = 22,540; e = 17,540 / 30,000 = 877/1500; share 3/10 x 2/5 x e.
    out = pay_week(vc, 10, {A: Entry({"T3": gain("T3", 30000, 2000)})})
    assert out.earned[A] == {"T2": 0, "T3": Fraction(877, 1500), "T4": 0}
    assert out.shares == {A: Fraction(2631, 37500)} and out.unearned == Fraction(34869, 37500)


def test_v3_providers_under_the_cap(vc):
    p1 = Provider(P1, C1, frozenset(bw(f"b{i}", 10) for i in range(15)))
    p2 = Provider(P2, C2, frozenset(bw(f"c{i % 8}", 3 + i // 8) for i in range(40)))
    out = pay_week(vc, 10, {A: Entry({"T3": gain("T3", 30000, 2000)})}, [p1, p2])
    assert out.business_weeks == {P1: 15, P2: 40}
    assert out.shares == {A: Fraction(2631, 37500), P1: Fraction(21, 200), P2: Fraction(7, 50)}
    assert out.unearned == Fraction(8619, 37500) + Fraction(91, 200)
    assert sum(out.shares.values()) + out.unearned == 1


def test_v4_a_closed_week_pays_nobody(tmp_path, vc):
    shipped = contracts.load_world()   # its tracks pay, but it sets no first_week
    for c, week in ((world(tmp_path, **{**OPEN, "first_week": None, "bar_rule": "panel"}), 10), (vc, 9), (shipped, 10)):
        out = pay_week(c, week, {A: Entry({"T3": gain("T3", 30000, 2000)})})
        assert out.shares == {} and out.unearned == 1 and "closed week: every model share is unearned" in out.notes


def test_v4_providers_are_paid_in_a_closed_week(vc):
    out = pay_week(vc, 9, {}, [Provider(P1, C1, frozenset(bw(f"b{i}", 9) for i in range(15)))])
    assert out.shares == {P1: Fraction(21, 200)} and out.unearned == Fraction(179, 200)


def test_v5_shares_divide_by_the_sum_of_e_when_it_is_over_1(vc):
    # T4: e = 3/5, 1/2, 2/5 (sum 3/2): shares 4/25, 2/15, 8/75 of the model part's T4 weight... of the model part.
    entries = {A: Entry({"T4": gain("T4", 23000)}), B: Entry({"T4": gain("T4", 20000)}),
               C: Entry({"T4": gain("T4", 17000)})}
    out = pay_week(vc, 10, entries)
    assert [out.earned[h]["T4"] for h in (A, B, C)] == [Fraction(3, 5), Fraction(1, 2), Fraction(2, 5)]
    assert out.shares == {A: Fraction(3, 10) * Fraction(4, 25), B: Fraction(3, 10) * Fraction(2, 15),
                          C: Fraction(3, 10) * Fraction(8, 75)}
    assert out.unearned == 1 - Fraction(3, 10) * Fraction(2, 5)


def test_shares_are_never_renormalised_when_the_sum_of_e_is_under_1(vc):
    # Two hotkeys with e = 1/4 each on T2: each gets 3/10 x 1/5 x 1/4, the rest of T2's weight is unearned.
    out = pay_week(vc, 10, {A: Entry({"T2": gain("T2", 12500)}), B: Entry({"T2": gain("T2", 12500)})})
    assert out.shares == {A: Fraction(3, 200), B: Fraction(3, 200)} and out.unearned == Fraction(97, 100)


def test_v6_an_unset_track_pays_nothing(vc):
    out = pay_week(vc, 10, {A: Entry({"T1": gain("T1", 50000)})})
    assert out.shares == {} and out.unearned == 1 and "T1" not in out.earned[A]
    with pytest.raises(WeekFault, match="'T1' does not pay under this contract"):
        earned(vc, "T1", 50000, 0)


def test_v7_e_is_clipped_at_1(vc):
    assert earned(vc, "T3", 50000, 0) == 1 and earned(vc, "T3", 35000, 0) == 1 and earned(vc, "T3", 34999, 0) < 1
    out = pay_week(vc, 10, {A: Entry({h: gain(h, 10 ** 9) for h in ("T1", "T2", "T3", "T4")})})
    assert out.shares == {A: Fraction(3, 10)} and out.unearned == Fraction(7, 10)


def test_v8_z_times_se_rounds_half_to_even(vc):
    # SE 50: z x SE = 186.5 -> 186, so a gain of 20,186 has LCB 20,000 and e exactly 1/2. SE 1: 3.73 -> 4.
    assert earned(vc, "T3", 20186, 50) == Fraction(1, 2)
    assert earned(vc, "T3", 20004, 1) == Fraction(1, 2)
    assert earned(vc, "T3", 5000, 0) == 0 and earned(vc, "T3", 5001, 0) == Fraction(1, 30000)


def test_v9_a_hotkey_that_cannot_be_paid_earns_nothing(vc):
    entries = {A: Entry({"T3": gain("T3", 30000, 2000)}, zero="owner coldkey"),
               B: Entry({"T3": gain("T3", 30000, 2000)})}
    out = pay_week(vc, 10, entries)
    assert out.earned[A]["T3"] == 0 and out.shares == {B: Fraction(2631, 37500)}
    assert f"{A[:6]}...{A[-4:]} earns nothing: 'owner coldkey'" in out.notes
    assert not any(A in note for note in out.notes)   # never a full key in a note


def test_v10_providers_at_the_cap(vc):
    providers = [Provider(p, c, frozenset(bw(f"{p}-{i}", 10) for i in range(20 + 30 * n)))
                 for n, (p, c) in enumerate(zip((P1, P2, P3, P4, P5), (C1, C2, C3, C4, B)))]
    out = pay_week(vc, 10, {}, providers)
    assert out.shares == {p: Fraction(7, 50) for p in (P1, P2, P3, P4, P5)} and out.unearned == Fraction(3, 10)


def test_v11_a_small_stratum_stops_the_track_for_everyone(vc):
    # The week's T3 set holds 150 worlds in one stratum: T3 pays nobody, whatever anyone's gains; T4 pays as usual.
    bases = week_bases(vc, T3={("t1", 7): 200, ("t1", 28): 200, ("cold", 7): 150, ("cold", 28): 150})
    entries = {A: Entry({"T3": gain("T3", 30000, 2000), "T4": gain("T4", 20000)}),
               B: Entry({"T3": gain("T3", 30000, 2000)})}
    out = pay_week(vc, 10, entries, bases=bases)
    assert out.earned[A]["T3"] == out.earned[B]["T3"] == 0
    assert out.shares == {A: Fraction(3, 10) * Fraction(2, 5) * Fraction(1, 2)}
    assert out.small == {"T3": 'strata under 200 worlds: ["cold",28], ["cold",7]'}
    assert 'T3: nobody earns on it (strata under 200 worlds: ["cold",28], ["cold",7])' in out.notes


def test_v11b_a_missing_expected_stratum_stops_the_track(vc):
    # No cold T2 cases this week: the warm strata would re-split cold's 1/5 among them, so T2 pays nobody.
    bases = week_bases(vc, T2={("t1",): 300, ("t2",): 300})
    out = pay_week(vc, 10, {A: Entry({"T2": gain("T2", 30000, 0)})}, bases=bases)
    assert out.shares == {} and out.unearned == 1 and out.small == {"T2": 'expected strata missing: ["cold"]'}


def test_p1_a_gain_not_of_the_weeks_base_is_the_weeks_fault(vc):
    # Two entries with the same gains on T2: e = 1/2 each, so each gets 3/10 x 1/5 x 1/2 = 3/100.
    two = {A: Entry({"T2": gain("T2", 20000)}), B: Entry({"T2": gain("T2", 20000)})}
    assert pay_week(vc, 10, two).shares == {A: Fraction(3, 100), B: Fraction(3, 100)}
    # A hotkey gives only its model's losses, and gain_and_se sets a gain's track, worlds and base: a tested gain
    # that is not of the week's base of its track is our own code's mistake, so it is the week's fault. Which track
    # pays nobody is still never one entry's: a gain built on a thin set is refused the same way.
    week = week_bases(vc)
    other_r0 = week_base(vc, "T2", {tuple(k): 200 for k in STRATA["T2"]}, r0=2)    # the same set, other R0 losses
    assert other_r0.worlds == week["T2"].worlds and other_r0._digest != week["T2"]._digest
    thin = week_base(vc, "T2", {("t1",): 200, ("t2",): 200, ("cold",): 3})
    t4 = week["T4"]
    for wrong in (TrackGain(20000, 0, other_r0.worlds, "T2", other_r0._digest),          # another base, same set
                  TrackGain(20000, 0, thin.worlds, "T2", thin._digest),                  # a thin set of its own
                  TrackGain(20000, 0, week["T2"].worlds, "T4", week["T2"]._digest),       # labelled another track
                  TrackGain(20000, 0, t4.worlds, "T4", t4._digest),                      # another track's gain
                  TrackGain(20000, 0, thin.worlds, "T2", week["T2"]._digest)):           # the digest, not the set
        with pytest.raises(WeekFault, match=f"T2: the gain of {B[:6]}...{B[-4:]} is not of the week's base") as e:
            pay_week(vc, 10, dict(two, **{B: Entry({"T2": wrong})}))
        assert e.value.code == "gain-base"
        # an entry that is not tested is not read
        assert pay_week(vc, 10, dict(two, **{B: Entry({"T2": wrong}, zero="refused")})).shares == {A: Fraction(3, 100)}


def test_the_weeks_bases_must_be_the_contracts(vc):
    bases = week_bases(vc)
    for bad, code, message in (({k: v for k, v in bases.items() if k != "T3"}, "base", "the track's base as track_"),
                               (dict(bases, T3="x"), "base", "the track's base as track_base made it"),
                               (dict(bases, T3=bases["T4"]), "base-track", "T3: the week's base is another track's"),
                               ([bases["T2"]], "bases", "bases must map the paying tracks"),
                               (None, "bases", "bases must map the paying tracks"),
                               (dict(bases, T4=week_base(vc, "T4", {("t1",): 200, ("t2",): 200, ("t3",): 200})),
                                "set-strata", r"T4: the week's set has strata the contract does not expect: "
                                              r"\[\('t3',\)\]")):
        with pytest.raises(WeekFault, match=message) as e:
            week_pay(vc, 10, {}, (), bad)
        assert e.value.code == code
    assert week_pay(vc, 9, {}, (), None).unearned == 1   # a closed week needs no base


def test_a_stratum_listed_twice_in_one_world_is_refused():
    # The list form could otherwise count one world twice in a stratum (a base's dict-keyed strata cannot).
    for track, world_ in (("T2", ("a", "t1", [("t1",), ("t1",)])), ("T3", ("a", "t1", [("t1", 7), ("t1", 28), ("t1", 7)])),
                          ("T2", ("a", "t1", (("t1",), ("t1",))))):
        with pytest.raises(WeekFault, match="stratum .* is listed twice") as e:
            pay.track_set(track, [("b", "t1", [("t1", 7)] if track == "T3" else [("t1",)]), world_])
        assert e.value.code == "stratum"
    assert pay.track_set("T3", [("a", "t1", [("t1", 7), ("t1", 28)])]).counts == ((("t1", 28), 1), (("t1", 7), 1))


@pytest.mark.parametrize("fault", [
    PayError("plain", "track"), WeekFault("a week's fault", "base"), HotkeyFault("one hotkey's", "model-extra", A),
    HotkeyFault("no hotkey named", "entry", None), WeekFault("x\u0000y" + "z" * 500, "set"),
    HotkeyFault("\ud800" * 3, "gain", None)])
def test_a_fault_crosses_a_process_boundary_with_its_kind_code_and_message_only(fault):
    import copy
    import pickle
    fault.extra = "added later"
    fault.add_note("a note")
    try:
        raise fault from KeyError("a cause")
    except PayError:
        pass
    for back in [pickle.loads(pickle.dumps(fault, n)) for n in range(6)] + [copy.copy(fault), copy.deepcopy(fault)]:
        assert type(back) is type(fault) and str(back) == str(fault) and back.args == fault.args
        assert back.code == fault.code and getattr(back, "hotkey", "none") == getattr(fault, "hotkey", "none")
        assert vars(back) == {k: v for k, v in vars(fault).items() if k in ("code", "hotkey")}
        assert back.__cause__ is None and back.__traceback__ is None
        assert len(str(back)) <= pay.MESSAGE_MAX and str(back).isprintable()


def test_track_set_refusals():
    with pytest.raises(WeekFault, match="needs a case id of its own"):
        pay.track_set("T2", [("a", "t1", [("t1",)]), ("a", "t1", [("t1",)])])
    with pytest.raises(WeekFault, match="is not of its group and a horizon"):
        pay.track_set("T3", [("a", "t1", [("t1",)])])
    with pytest.raises(WeekFault, match="is not of its group"):
        pay.track_set("T2", [("a", "t1", [("t2",)])])
    with pytest.raises(WeekFault, match="is in no stratum"):
        pay.track_set("T2", [("a", "t1", [])])
    with pytest.raises(WeekFault, match="no world"):
        pay.track_set("T2", [])
    # the same worlds in another order give the same set; one world moved gives another
    one = pay.track_set("T2", [("a", "t1", [("t1",)]), ("b", "t2", [("t2",)])])
    assert one == pay.track_set("T2", [("b", "t2", [("t2",)]), ("a", "t1", [("t1",)])])
    assert one != pay.track_set("T2", [("a", "t2", [("t2",)]), ("b", "t2", [("t2",)])])
    other_ids = pay.track_set("T2", [("a", "t1", [("t1",)]), ("c", "t2", [("t2",)])])   # the same counts
    assert other_ids.counts == one.counts and other_ids != one
    assert one.counts == ((("t1",), 1), (("t2",), 1))


def test_v12_a_business_week_two_providers_claim_counts_for_neither(vc):
    shared = bw("shop", 10)
    p1 = Provider(P1, C1, frozenset({shared, bw("a", 10)}))
    p2 = Provider(P2, C2, frozenset({shared}))
    out = pay_week(vc, 10, {}, [p1, p2])
    assert out.business_weeks == {P1: 1, P2: 0}
    assert out.shares == {P1: Fraction(7, 1000)}
    assert "1 business-weeks claimed by more than one provider count for none" in out.notes


def test_a_provider_key_that_is_also_an_entrys_hotkey_changes_nothing(vc):
    # The providers' part reads the provider list only: P1's provider share is the same with P1 as an entry.
    p1 = [Provider(P1, C1, frozenset({bw("a", 10)}))]
    assert pay_week(vc, 10, {P1: Entry({})}, p1).shares == {P1: Fraction(7, 1000)}
    as_entry = {P1: Entry({"T3": gain("T3", 30000, 2000)})}
    model_share = pay_week(vc, 10, as_entry).shares[P1]
    assert pay_week(vc, 10, as_entry, p1).shares == {P1: model_share + Fraction(7, 1000)}


def test_provider_list_refusals(vc):
    good = Provider(P1, C1, frozenset({bw("a", 10)}))
    for bad, message in (([good, Provider(P1, C2, frozenset())], "provider hotkey is listed twice"),
                         ([good, Provider(P2, C1, frozenset())], "provider coldkey is listed twice"),
                         ([Provider(P1, P1, frozenset())], "a provider must be a Provider with two keys"),
                         ([Provider("x", C1, frozenset())], "a provider must be a Provider with two keys"),
                         ([Provider(P1, C1, {("a", 10)})], "a provider must be a Provider with two keys"),
                         ([Provider(P1, C1, frozenset({(bw("a", 1)[0], 1.0)}))], "a business-week must be"),
                         ([Provider(P1, C1, frozenset({("", 1)}))], r"a business-week must be \(business id"),
                         ([Provider(P1, C1, frozenset({("Shop-7", 1)}))], r"a business-week must be \(business id"),
                         ([Provider(P1, C1, frozenset({("0123456789abcdef0", 1)}))], "a business-week must be"),
                         ([Provider(P1, C1, frozenset({(bw("a", 1)[0], -1)}))], "a business-week must be"),
                         ([Provider(P1, C1, frozenset({(bw("a", 1)[0], True)}))], "a business-week must be"),
                         ([good, Provider(C1, C2, frozenset())], "listed as one provider's hotkey and another's"),
                         (None, "providers must be a list"),
                         ([("x",)], "a provider must be a Provider with two keys")):
        with pytest.raises(WeekFault, match=message):
            pay_week(vc, 10, {}, bad)


def test_entry_refusals_are_the_hotkeys(vc):
    for entries, message, who in (({"5Grw": Entry({})}, "an entry's hotkey is not an address", "5Grw"),
                                  ({A: {"T3": gain("T3", 1)}}, "an entry must be an Entry", A),
                                  ({A: Entry({"T3": (1, 0)})}, "an entry's gains must be TrackGains by track", A),
                                  ({A: Entry({"T9": gain("T2", 1)})}, "an entry's gains must be TrackGains", A),
                                  ({A: Entry({}, zero=1)}, "an entry's zero must be a reason or None", A),
                                  ({A: Entry({"T3": gain("T3", 1.5)})}, "the gain and its SE must be whole", A)):
        with pytest.raises(HotkeyFault, match=message) as e:
            pay_week(vc, 10, entries)
        assert e.value.hotkey == who
    for week in (-1, 1.0, True):
        with pytest.raises(WeekFault, match="week must be a week number"):
            pay_week(vc, week, {})
    with pytest.raises(WeekFault, match="entries must map hotkeys to Entry"):
        pay_week(vc, 10, [A])
    # A key that is not a string is the week's own map gone wrong, not a hotkey's fault: it names no hotkey to drop.
    for key in (None, 1, (A,)):
        with pytest.raises(WeekFault, match="an entry's hotkey must be a string"):
            pay_week(vc, 10, {A: Entry({}), key: Entry({})})


def test_earned_checks_its_own_inputs(vc):
    for g, se in ((30000.0, 2000), (30000, 2000.0), (30000, -1), (True, 0)):
        with pytest.raises(HotkeyFault, match="the gain and its SE must be whole micro-units"):
            earned(vc, "T3", g, se)


def test_shares_and_unearned_always_make_the_whole_emission(vc):
    rng = random.Random(7)
    for _ in range(200):
        entries = {h: Entry({t: gain(t, rng.randrange(-20000, 80000), rng.randrange(0, 9000))
                             for t in ("T2", "T3", "T4")
                             if rng.random() < 0.7}, zero=rng.choice([None, None, None, "failed"]))
                   for h in rng.sample(KEYS[:3], rng.randrange(0, 4))}
        providers = [Provider(p, c, frozenset(bw(f"s{rng.randrange(60)}", 10) for _ in range(rng.randrange(0, 40))))
                     for p, c in zip((P1, P2, P3), (C1, C2, C3)) if rng.random() < 0.6]
        out = pay_week(vc, 10, entries, providers)
        assert out.unearned >= 0 and sum(out.shares.values()) + out.unearned == 1
        assert sum(s for h, s in out.shares.items() if h in entries) <= Fraction(3, 10)
        assert all(out.shares.get(p.hotkey, 0) <= Fraction(7, 50) for p in providers)


# --- the gain and its standard error -------------------------------------------------------------------------------

def ids(worlds):
    """(group, strata) per world -> (case id, group, strata)."""
    return [(f"w{n}", group, strata) for n, (group, strata) in enumerate(worlds)]


def split(worlds):
    """(case id, group, {stratum: {part: (model, ref, r0)}}) per world -> the week's set with R0's losses, the bar's
    losses (the reference) and the model's losses: the shapes track_base and gain_and_se take."""
    week = [(cid, g, {k: {p: v[2] for p, v in parts.items()} for k, parts in st.items()}) for cid, g, st in worlds]
    ref = {cid: {k: {p: v[1] for p, v in parts.items()} for k, parts in st.items()} for cid, _, st in worlds}
    model = {cid: {k: {p: v[0] for p, v in parts.items()} for k, parts in st.items()} for cid, _, st in worlds}
    return week, ref, model


def gain3(c, track, worlds):
    """The gain of the model over the bar on `worlds`, through the week's base."""
    week, bar, model = split(worlds)
    return gain_and_se(c, track_base(c, track, week, bar), BAR, model)


def test_g1_gain_and_se_by_hand(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    # T1 has one part. Stratum a: R0 mean 2, d = 1/2 and 1; stratum b: R0 mean 4, d = 0 and 1/2. No cold stratum, so
    # each warm one weighs 1/2 and G = 1/2 (skill differences 3/4 and 1/4). R0 is the same in each world of a
    # stratum, so the ratio term changes nothing: c(w) = -1/16, 1/16 in a and -1/16, 1/16 in b, Var = 2 x 2 x
    # (1/16)^2 x 2 = 1/32 and SE = 0.1767767 -> 176,777 micro-units.
    worlds = ids([("a", {("a",): {"crps": (1, 2, 2)}}), ("a", {("a",): {"crps": (1, 3, 2)}}),
                  ("b", {("b",): {"crps": (2, 2, 4)}}), ("b", {("b",): {"crps": (1, 3, 4)}})])
    got = gain3(c, "T1", worlds)
    assert (got.gain_micro, got.se_micro) == (500000, 176777)
    assert got.worlds == pay.track_set("T1", [(cid, g, list(st)) for cid, g, st in worlds])
    assert got.worlds.counts == ((("a",), 2), (("b",), 2))


def test_g1_a_cold_stratum_weighs_one_fifth(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    # warm stratum a: d = 1/2, 1 (mean 3/4); cold: d = 1, 1 (mean 1). G = 4/5 x 3/4 + 1/5 x 1 = 4/5.
    # Variance terms: a: 4/5 x (d - 3/4) / 2 = -1/10, 1/10; cold: 0, 0. Var = 2 x 2 x (1/10)^2 = 1/25: SE 1/5.
    cold = scores.COLD
    worlds = ids([("a", {("a",): {"crps": (1, 2, 2)}}), ("a", {("a",): {"crps": (1, 3, 2)}}),
                  (cold, {(cold,): {"crps": (1, 2, 1)}}), (cold, {(cold,): {"crps": (0, 1, 1)}})])
    got = gain3(c, "T1", worlds)
    assert (got.gain_micro, got.se_micro) == (800000, 200000)


def test_g2_the_ratio_term_by_hand(tmp_path):
    # One stratum, two worlds: (model, ref, r0) = (0, 1, 1) and (0, 1, 3). The gain is the same 1 in both, so with R0
    # taken as fixed d = 1/2, 1/2 and the SE would be 0. The stratum's gain ratio is 2/4 = 1/2; u = (1 - 1/2)/2 = 1/4
    # and (1 - 3/2)/2 = -1/4; c = 1/8, -1/8; Var = 2 x 2 x (1/8)^2 = 1/16: SE 1/4. G = 1 - 2/4 ... = 1/2.
    c = world(tmp_path, min_worlds_per_stratum=2)
    got = gain3(c, "T1", ids([("a", {("a",): {"crps": (0, 1, 1)}}), ("a", {("a",): {"crps": (0, 1, 3)}})]))
    assert (got.gain_micro, got.se_micro) == (500000, 250000)


def _old_se(track, worlds):
    """The SE with R0's mean taken as fixed (d in place of u), for comparison."""
    weights = WEIGHTS_OF[track]
    by, groups = {}, {}
    for n, (_, group, strata) in enumerate(worlds):
        groups.setdefault(group, []).append(n)
        for key, parts in strata.items():
            by.setdefault(key, []).append((n, {k: tuple(map(Fraction, v)) for k, v in parts.items()}))
    warm = [k for k in by if k[0] != scores.COLD]
    cold = [k for k in by if k[0] == scores.COLD]
    c = {n: Fraction(0) for n in range(len(worlds))}
    for key, members in by.items():
        present = sorted({k for _, parts in members for k in parts})
        rbar = {k: sum(parts[k][2] for _, parts in members if k in parts) / len(members) for k in present}
        total = sum(weights[k] for k in present)
        a = (scores.COLD_WEIGHT / len(cold) if key[0] == scores.COLD
             else (1 - scores.COLD_WEIGHT if cold else 1) / len(warm))
        for n, parts in members:
            c[n] += a * sum(weights[k] / total * (parts[k][1] - parts[k][0]) / rbar[k] for k in parts) / len(members)
    var = sum(Fraction(len(m), len(m) - 1) * sum((c[n] - sum(c[i] for i in m) / len(m)) ** 2 for n in m)
              for m in groups.values())
    return pay.nearest_sqrt(Fraction(var * 10 ** 12))


WEIGHTS_OF = scores.WEIGHTS


def test_the_ratio_term_never_lowers_the_se_when_gains_do_not_follow_r0(tmp_path):
    # Every gain paired with every R0 level, so their sample covariance is exactly 0: the linearised SE is then at
    # least the SE that takes R0's mean as fixed, by g^2 Var(r0) / Rbar^2.
    c = world(tmp_path, min_worlds_per_stratum=2)
    rng = random.Random(5)
    for _ in range(30):
        levels = [rng.randrange(1, 40) / 4 for _ in range(rng.randrange(2, 6))]
        gains = [rng.randrange(-8, 30) / 8 for _ in range(rng.randrange(2, 6))]
        worlds = []
        for group in ("t1", "t2"):
            for r0 in levels:
                for g in gains:
                    model = rng.randrange(8, 40) / 4   # at least 2, so model + g >= 1
                    worlds.append((f"{group}-{len(worlds)}", group, {(group,): {"crps": (model, model + g, r0)}}))
        new = gain3(c, "T1", worlds).se_micro
        assert new >= _old_se("T1", worlds)


def test_a_track_with_a_thin_or_no_warm_stratum_has_no_gain(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    one = ids([("a", {("a",): {"crps": (1, 2, 2)}}), ("b", {("b",): {"crps": (1, 2, 2)}}),
               ("b", {("b",): {"crps": (1, 2, 2)}})])
    got = gain3(c, "T1", one)
    assert (got.gain_micro, got.se_micro) == (None, None) and got.worlds.counts == ((("a",), 1), (("b",), 2))
    cold = ids([(scores.COLD, {(scores.COLD,): {"crps": (1, 2, 2)}})] * 2)
    assert gain3(c, "T1", cold).gain_micro is None


def test_gain_and_se_takes_huge_whole_losses_exactly(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    got = gain3(c, "T1", ids([("a", {("a",): {"crps": (10 ** 400, 10 ** 400, 10 ** 400)}})] * 2))
    assert (got.gain_micro, got.se_micro) == (0, 0)


# --- the week's base and one hotkey's losses: week facts and entry facts apart --------------------------------------

G1 = ids([("a", {("a",): {"crps": (1, 2, 2)}}), ("a", {("a",): {"crps": (1, 3, 2)}}),
          ("b", {("b",): {"crps": (2, 2, 4)}}), ("b", {("b",): {"crps": (1, 3, 4)}})])


def _g1(c, champions=None):
    week, bar, model = split(G1)
    return track_base(c, "T1", week, bar, champions), model


def _plus(losses, x):
    """The same losses, x more on every part."""
    return {cid: {k: {p: v + x for p, v in parts.items()} for k, parts in st.items()} for cid, st in losses.items()}


def _set(data, path, value):
    """A copy of nested dicts, lists and tuples with the item at `path` set to `value` (added if new), or removed
    when value is _GONE."""
    if not path:
        return value
    head, rest = path[0], path[1:]
    out = dict(data) if isinstance(data, dict) else list(data)
    if rest:
        out[head] = _set(data[head], rest, value)
    elif value is _GONE:
        del out[head]
    else:
        out[head] = value
    return tuple(out) if isinstance(data, tuple) else out


_GONE = object()
WEEK_REFUSALS = [
    # (what to change in (week, bar), the message, the code): the week's own values, so all WeekFaults
    (lambda w, r: ([], r), "no world", "no-world"),
    (lambda w, r: (None, r), "the week's set must be a list", "set"),
    (lambda w, r: (w[:1] + [("w1", "a")] + w[2:], r), r"must be \(case id, group", "set"),
    (lambda w, r: (_set(w, [0, 2], {}), r), "at least one stratum", "set"),
    (lambda w, r: (_set(w, [0], ("w0", "a", {("b",): {"crps": 2}})), r), "is not of its group", "stratum"),
    (lambda w, r: (_set(w, [0], ("w0", ["a"], {("a",): {"crps": 2}})), r), "its group must be a name", "group"),
    (lambda w, r: (_set(w, [1], ("w0", "a", {("a",): {"crps": 2}})), r), "needs a case id of its own", "case-id"),
    (lambda w, r: (_set(w, [0, 2, ("a",)], {"units": 2}), r), r"must give parts of \['crps'\]", "parts"),
    (lambda w, r: (_set(_set(w, [0, 2, ("a",), "crps"], 0), [1, 2, ("a",), "crps"], 0), r),
     "R0's mean loss on crps is 0", "r0-zero"),
    (lambda w, r: (_set(w, [0, 2, ("a",), "crps"], -1), r), "R0's loss must be a finite number at least 0", "r0-loss"),
    (lambda w, r: (_set(w, [0, 2, ("a",), "crps"], "2"), r), "R0's loss must be a finite number", "r0-loss"),
    (lambda w, r: (_set(w, [0, 2, ("a",), "crps"], True), r), "R0's loss must be a finite number", "r0-loss"),
    (lambda w, r: (_set(w, [0, 2, ("a",), "crps"], float("nan")), r), "R0's loss must be a finite number", "r0-loss"),
    (lambda w, r: (w, None), r"the bar's losses do not fit the week's set \(mapping\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0"], _GONE)), r"the bar's losses do not fit the week's set \(worlds\)", "bar"),
    (lambda w, r: (w, _set(r, ["w9"], {("a",): {"crps": 1}})), r"\(worlds\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0"], {})), r"\(strata\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0", ("a",)], {})), r"\(parts\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0", ("a",), "units"], 1)), r"\(parts\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0", ("a",), "crps"], -1)), r"\(loss\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0", ("a",), "crps"], float("inf"))), r"\(loss\)", "bar"),
    (lambda w, r: (w, _set(r, ["w0", ("a",), "crps"], "1")), r"\(loss\)", "bar"),
]


@pytest.mark.parametrize("change, message, code", WEEK_REFUSALS)
def test_track_base_refuses_with_week_faults_only(tmp_path, change, message, code):
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, _ = split(G1)
    week, bar = change(week, bar)
    with pytest.raises(WeekFault, match=message) as e:
        track_base(c, "T1", week, bar)
    assert e.value.code == code


def test_track_base_refuses_an_unknown_track_or_contract_or_champions_map(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, _ = split(G1)
    with pytest.raises(WeekFault, match="unknown track") as e:
        track_base(c, "T9", week, bar)
    assert e.value.code == "track"
    with pytest.raises(WeekFault, match="as contract.load_world made it") as e:
        track_base(dataclasses.replace(c, test_z="1.0"), "T1", week, bar)
    assert e.value.code == "contract"
    # The champions' mapping, and the names in it, are ours: a WeekFault. Their losses are a miner's: never one.
    for champions in ([bar], {BAR: bar}, {"": bar}, {1: bar}, {"older": bar, None: bar}, "older"):
        with pytest.raises(WeekFault, match="champions must map names") as e:
            track_base(c, "T1", week, bar, champions)
        assert e.value.code == "champions"


MODEL_REFUSALS = [
    # (what to change in the model's losses, the message, the code): one hotkey's own values, so all HotkeyFaults
    (lambda m: None, "the model's losses must map case ids", "model-type"),
    (lambda m: list(m.items()), "the model's losses must map case ids", "model-type"),
    (lambda m: _set(m, ["w0"], _GONE), "the model has no losses on 1 of the week's worlds", "model-missing"),
    (lambda m: {}, "the model has no losses on 4 of the week's worlds", "model-missing"),
    (lambda m: _set(m, ["w9"], {("a",): {"crps": 1}}), "has losses on 1 worlds outside the week's set", "model-extra"),
    (lambda m: _set(m, [1], {("a",): {"crps": 1}}), "outside the week's set", "model-extra"),
    (lambda m: _set(m, ["w0"], None), "the model must give exactly the world's strata", "model-strata"),
    (lambda m: _set(m, ["w0"], {}), "the model must give exactly the world's strata", "model-strata"),
    (lambda m: _set(m, ["w0", ("b",)], {"crps": 1}), "the model must give exactly the world's strata", "model-strata"),
    (lambda m: _set(m, ["w0", ("a",)], [1]), "the model must give exactly the stratum's parts", "model-parts"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], _GONE), "the model must give exactly the stratum's parts",
     "model-parts"),
    (lambda m: _set(m, ["w0", ("a",), "units"], 1), "the model must give exactly the stratum's parts", "model-parts"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], -1), "the model's loss must be a finite number at least 0",
     "model-loss"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], float("nan")), "the model's loss must be a finite", "model-loss"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], float("-inf")), "the model's loss must be a finite", "model-loss"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], "1"), "the model's loss must be a finite", "model-loss"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], True), "the model's loss must be a finite", "model-loss"),
    (lambda m: _set(m, ["w0", ("a",), "crps"], Fraction(1)), "the model's loss must be a finite", "model-loss"),
]


@pytest.mark.parametrize("change, message, code", MODEL_REFUSALS)
def test_gain_and_se_refuses_with_hotkey_faults_only(tmp_path, change, message, code):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    with pytest.raises(HotkeyFault, match=message) as e:
        gain_and_se(c, base, BAR, change(model))
    assert e.value.code == code


def test_a_reference_the_base_does_not_hold_is_the_hotkeys_fault(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    for name in ("older", None, 1):
        with pytest.raises(HotkeyFault, match="the base holds no reference") as e:
            gain_and_se(c, base, name, model)
        assert e.value.code == "reference-unknown"


def test_a_base_holds_the_bar_and_champions_by_name(tmp_path):
    # Two references on the same worlds: the gain over each is its own, with the same R0.
    c = world(tmp_path, min_worlds_per_stratum=2)
    _, bar, model = split(G1)
    base, _ = _g1(c, {"older": _plus(bar, 1)})
    assert base.references == (BAR, "older") and base.refused == ()
    assert _g1(c, {"z": bar, "older": bar, "a": bar})[0].references == (BAR, "a", "older", "z")
    got = gain_and_se(c, base, BAR, model)
    assert (got.gain_micro, got.se_micro, got.track, got.base) == (500000, 176777, "T1", base._digest)
    # one more unit of reference loss everywhere: + (1/2) x (1/2 + 1/4) = 3/8 on the gain, the SE unchanged
    got = gain_and_se(c, base, "older", model)
    assert (got.gain_micro, got.se_micro) == (875000, 176777)


def test_a_champion_that_cannot_be_scored_is_refused_alone(tmp_path):
    # A champion's losses come from running a miner's earlier pack. One missing a world is refused alone: the week
    # stands, the gain over the bar is unchanged, and a hotkey measured against that champion has its own fault.
    c = world(tmp_path, min_worlds_per_stratum=2)
    _, bar, model = split(G1)
    good = _plus(bar, 1)
    base, _ = _g1(c, {"gap": _set(good, ["w2"], _GONE), "older": good, "nan": _set(good, ["w0", ("a",), "crps"],
                                                                                    float("nan"))})
    assert base.references == (BAR, "older") and base.refused == (("gap", "worlds"), ("nan", "loss"))
    assert gain_and_se(c, base, BAR, model).gain_micro == 500000
    assert gain_and_se(c, base, "older", model).gain_micro == 875000
    for name, code in (("gap", "worlds"), ("nan", "loss")):
        with pytest.raises(HotkeyFault, match=rf"reference '{name}' was refused this week \({code}\)") as e:
            gain_and_se(c, base, name, model)
        assert e.value.code == "reference-refused"
    # what was refused is part of the base: changing it is refused like any other change
    with pytest.raises(WeekFault, match="the track's base as track_base made it"):
        gain_and_se(c, dataclasses.replace(base, refused=()), BAR, model)


def test_no_champion_can_raise_or_move_another_gain(tmp_path):
    # 3,000 random corruptions of one champion's losses: track_base never raises, the corrupted champion is held or
    # refused with a code of REFUSAL_CODES, and the gains over the bar and over a sound champion never change.
    c = world(tmp_path, min_worlds_per_stratum=2)
    _, bar, model = split(G1)
    good = _plus(bar, 1)
    rng = random.Random(31)
    refused = 0
    for _ in range(3000):
        bad = _corrupt(rng, good)
        base, _ = _g1(c, {"older": good, "x": bad})
        assert set(dict(base.refused).values()) <= pay.REFUSAL_CODES
        refused += "x" in dict(base.refused)
        assert gain_and_se(c, base, BAR, model).gain_micro == 500000
        assert gain_and_se(c, base, "older", model).gain_micro == 875000
    assert refused > 2000


def test_gain_and_se_takes_only_a_base_track_base_made_under_this_contract(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    assert gain_and_se(c, base, BAR, model).gain_micro == 500000
    with pytest.raises(ValueError, match="a TrackBase comes only from pay.track_base"):
        TrackBase(base.track, base.worlds, base.references, base.refused, base.small, base._cells, base._contract)
    changed = base._cells[:1] + (("w1", "a", ((("a",), (("crps", Fraction(9), (Fraction(3),)),)),)),) + base._cells[2:]
    tampered = dataclasses.replace(base)
    object.__setattr__(tampered, "_cells", changed)
    unmarked = dataclasses.replace(base)
    object.__setattr__(unmarked, "_made", object())          # the maker's mark changed after it was made
    other = world(tmp_path, name="d.json", min_worlds_per_stratum=3)
    week, bar, _ = split(G1)
    for bad in ("x", None, dataclasses.replace(base, track="T2"), dataclasses.replace(base, small=True), tampered,
                unmarked, track_base(other, "T1", week, bar)):
        with pytest.raises(WeekFault, match="pay needs the track's base as track_base made it") as e:
            gain_and_se(c, bad, BAR, model)
        assert e.value.code == "base"
    with pytest.raises(WeekFault, match="as contract.load_world made it"):
        gain_and_se(dataclasses.replace(c, test_z="1.0"), base, BAR, model)
    # a base re-labelled for another contract: its digest covers the contract it was made under, so it is refused
    relabelled = dataclasses.replace(base)
    object.__setattr__(relabelled, "_contract", other._digest)
    assert gain_and_se(other, track_base(other, "T1", week, bar), BAR, model).gain_micro == 500000
    with pytest.raises(WeekFault, match="pay needs the track's base as track_base made it"):
        gain_and_se(other, relabelled, BAR, model)


def test_the_canonical_text_tells_every_value_apart():
    # Tuples are bracketed at both ends and a fraction's numerator and denominator separated, so no two different
    # values a base holds share a text.
    def text(x):
        out: list = []
        pay._canon(x, out)
        return "".join(out)
    pairs = [(("a", ("b",)), (("a", "b"),)),                 # without an opening mark these would meet
             ((("a",), "b"), (("a", "b"),)),                 # without a closing mark these would
             (Fraction(1, 37), Fraction(18, 5)),             # hexadecimal 1 and 25, 12 and 5: without the separator
             ((1, 2), (Fraction(1), Fraction(2))), (True, 1), ("1", 1), ((), ("",))]
    for x, y in pairs:
        assert text(x) != text(y), (x, y)
    assert text((Fraction(1, 37), ("ab", True, 255))) == "(F1/25;(S2:abB1;Iff;))"


def _known_week():
    """A small T3 week whose every order counts in the digest: two groups, horizons 1 and 10 (whose texts sort one
    way as JSON and the other way as Python reprs), three parts and three worlds a group, every loss different."""
    worlds, bar = [], {}
    for g in ("t1", "cold"):
        for i in range(3):
            strata = {(g, h): {p: (1 + i + h) / (1 + n) for n, p in enumerate(sorted(scores.WEIGHTS["T3"]))}
                      for h in (1, 10)}
            worlds.append((f"{g}-{i}", g, strata))
            bar[f"{g}-{i}"] = {k: {p: v + 0.25 for p, v in parts.items()} for k, parts in strata.items()}
    return worlds, bar


def test_the_digests_of_a_fixed_week_are_known(vc):
    # Known answers: the order of the worlds, of each world's strata and of each stratum's parts in a base, and the
    # set's own text, are each part of what is hashed. (The contract's digest is set to a fixed value here, so the
    # answer does not move when the shipped contract file does; that it is covered is tested above.) The set's text
    # sorts each stratum's case ids, which the loop already lists in case-id order: that sort cannot change the
    # digest, and no test can see it go.
    worlds, bar = _known_week()
    base = track_base(vc, "T3", worlds, bar)
    assert base.worlds.basis == "a3abdabaec6a93ba6a05a24e52b29df5b06167f7df13aaee8f9b01988b604779"
    assert pay._base_digest(base.track, base.worlds, base.references, base.refused, base.small, base._cells,
                            "0" * 64) == "5c44bc9da6d29c860f0b19ada42ac2b4a768cf51472d313088bd2850410ea0a8"
    assert base == track_base(vc, "T3", list(reversed(worlds)), bar) and not base.small


def test_a_case_id_that_is_not_valid_unicode_still_makes_a_base(tmp_path):
    # Case ids are ours, but the digest takes any str exactly: a lone surrogate is hashed, not an encoding error.
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, model = split([("w\ud800" if cid == "w0" else cid, g, st) for cid, g, st in G1])
    base = track_base(c, "T1", week, bar)
    assert gain_and_se(c, base, BAR, model).gain_micro == 500000


def test_a_call_on_another_set_is_the_hotkeys_fault_whatever_r0_holds(tmp_path):
    # Stratum a's R0 losses are 0, 0, 5, 5: fine on the week's set. A call for one hotkey on the two zero worlds
    # alone cannot reach R0's checks any more: R0 is not an input of gain_and_se, and the hotkey's losses must
    # cover exactly the base's worlds, so the same attempt is that hotkey's fault.
    c = world(tmp_path, min_worlds_per_stratum=2)
    worlds = ids([("a", {("a",): {"crps": (1, 2, 0)}}), ("a", {("a",): {"crps": (1, 2, 0)}}),
                  ("a", {("a",): {"crps": (1, 3, 5)}}), ("a", {("a",): {"crps": (2, 3, 5)}})])
    week, bar, model = split(worlds)
    base = track_base(c, "T1", week, bar)
    assert gain3(c, "T1", worlds).gain_micro == 500000     # (1 + 1 + 2 + 1) / (0 + 0 + 5 + 5) = 1/2
    subset = {cid: model[cid] for cid in ("w0", "w1")}
    with pytest.raises(HotkeyFault, match="the model has no losses on 2 of the week's worlds"):
        gain_and_se(c, base, BAR, subset)
    # A base is only ever the week's: built on that subset it is refused at week level, by our own call.
    with pytest.raises(WeekFault, match="R0's mean loss on crps is 0"):
        track_base(c, "T1", week[:2], {cid: bar[cid] for cid in ("w0", "w1")})


def test_a_world_outside_the_week_is_the_hotkeys_fault_whatever_r0_holds(tmp_path):
    # A world outside the week's set, with R0's loss -1 there: a hotkey's losses on it are its own fault, and R0's
    # loss on it is read by nothing, since R0 is given once, on the week's set.
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    with pytest.raises(HotkeyFault, match="1 worlds outside the week's set"):
        gain_and_se(c, base, BAR, dict(model, w4={("a",): {"crps": 1}}))


def _tree(fn):
    import ast
    import inspect
    return ast.parse(inspect.getsource(fn))


def _calls(tree, *names):
    import ast
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names]


def _names(tree):
    import ast
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def test_the_split_of_faults_is_in_the_code():
    # Read from the source: gain_and_se names no WeekFault but through its two guards (the contract and the base);
    # track_base names no HotkeyFault, and no week-level check of track_base reads a champion's values.
    import ast
    gain = _tree(pay.gain_and_se)
    assert not _names(gain) & {"_week", "WeekFault", "nearest_sqrt", "_track_set", "_items"}
    module_functions = {n for n, v in vars(pay).items() if callable(v) and getattr(v, "__module__", "") == pay.__name__}
    assert {c.func.id for c in _calls(gain, *module_functions)} == {
        "_contract", "_base", "_hot", "_read_losses", "_text", "round_half_even", "_sqrt_of_square_sum", "TrackGain"}
    for helper in (pay.round_half_even, pay._sqrt_of_square_sum, pay._loss, pay._read_losses, pay._text, pay._plain,
                   pay._shown, pay._order, pay._exact):
        assert not _names(_tree(helper)) & {"_week", "_hot", "WeekFault", "HotkeyFault", "_items"}
        raises = [node for node in ast.walk(_tree(helper)) if isinstance(node, ast.Raise)]
        # round_half_even refuses a value of another type, a programming error: never a pay fault
        assert [ast.unparse(node.exc.func) for node in raises] == (["TypeError"] if helper is pay.round_half_even
                                                                   else [])
    base = _tree(pay.track_base)
    assert not _names(base) & {"_hot", "HotkeyFault"}
    champion_names = {"champions", "names_given", "held", "refused", "why", "values"}
    for call in _calls(base, "_week"):
        if _names(call) & champion_names:
            assert call.args[1].value == "champions"     # the mapping and its names: ours
            assert not any(isinstance(node, ast.Subscript) for node in ast.walk(call))   # never a value


def test_every_fault_has_a_code_of_its_own():
    # Every check passes a fixed code, the codes are the closed sets of pay.py, every code is used, and a code sits
    # at more than one check only where the checks mean the same thing (listed here).
    import ast
    import re as regex
    tree = ast.parse(Path(pay.__file__).read_text(encoding="utf-8"))
    sites: dict = {}
    for kind, codes in (("_hot", pay.HOTKEY_CODES), ("_week", pay.WEEK_CODES), ("_items", pay.WEEK_CODES)):
        for call in _calls(tree, kind):
            code = call.args[1]
            if kind == "_week" and isinstance(code, ast.Name) and code.id == "code":
                continue                                  # _items passes its caller's code through
            assert isinstance(code, ast.Constant) and code.value in codes, ast.unparse(call)[:80]
            sites.setdefault(code.value, []).append(call.lineno)
    raises = [node for node in ast.walk(tree) if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
              and getattr(node.exc.func, "id", "") in ("WeekFault", "HotkeyFault")]
    # _week and _hot pass their code through; _contract raises "contract"; week_pay re-raises earned's code
    assert sorted(ast.unparse(node.exc.args[1]) for node in raises) == ["'contract'", "code", "code", "exc.code"]
    assert len([c for c in _calls(tree, "_week") if isinstance(c.args[1], ast.Name)]) == 1
    sites.setdefault("contract", []).append(0)
    assert set(sites) == pay.HOTKEY_CODES | pay.WEEK_CODES and not pay.HOTKEY_CODES & pay.WEEK_CODES
    assert all(regex.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)?", c) for c in pay.HOTKEY_CODES | pay.WEEK_CODES)
    same_meaning = {"track": 2,    # an unknown track, in track_set and in track_base
                    "set": 4,      # the week's set not a list of items, in track_set and in track_base
                    "parts": 2,    # a stratum's parts not a mapping of the track's parts (the mapping, its names)
                    "stratum": 2}  # a world's stratum not of its group (and a horizon on T3), or listed twice
    assert {c: len(lines) for c, lines in sites.items() if len(lines) > 1} == same_meaning
    assert set(pay._REFUSAL.values()) == pay.REFUSAL_CODES


_JUNK = [None, -1, -0.5, float("nan"), float("inf"), "x", "", {}, [], (), True, 0, 10 ** 400, ("a",), {"crps": 1},
         Fraction(1, 2)]


def _paths(data, path=()):
    yield path
    if isinstance(data, dict):
        for key in data:
            yield from _paths(data[key], path + (key,))
    elif isinstance(data, (list, tuple)):
        for i, item in enumerate(data):
            yield from _paths(item, path + (i,))


def _corrupt(rng, data):
    path = rng.choice(list(_paths(data)))
    if path and rng.random() < 0.2:
        return _set(data, list(path), _GONE)
    if rng.random() < 0.2:
        target = data
        for key in path:
            target = target[key]
        if isinstance(target, dict):
            return _set(data, list(path), dict(target, **{rng.choice(["w9", "crps", "units"]): rng.choice(_JUNK)}))
    return _set(data, list(path), rng.choice(_JUNK))


def test_any_corrupted_model_raises_only_hotkey_faults(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c, {"older": _plus(split(G1)[1], 1)})
    rng = random.Random(23)
    faults = 0
    for _ in range(3000):
        bad = _corrupt(rng, model)
        for reference in (BAR, "older"):
            try:
                gain_and_se(c, base, reference, bad)
            except HotkeyFault as exc:
                assert exc.code in pay.HOTKEY_CODES
                faults += 1
    assert faults > 4000


def test_any_corrupted_week_raises_only_week_faults(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, _ = split(G1)
    rng = random.Random(29)
    faults = 0
    for _ in range(3000):
        bad = _corrupt(rng, [week, bar])
        if not isinstance(bad, list) or len(bad) != 2:
            continue                              # the harness's own pair, not an input
        try:
            track_base(c, "T1", bad[0], bad[1])
        except WeekFault as exc:
            assert exc.code in pay.WEEK_CODES
            faults += 1
    assert faults > 2000


# --- the base does not depend on order; exact types, each value read once; bounded messages ----------------------

def _t3_week():
    """A T3 week of 400 worlds (t1 and cold, two horizons each) whose losses differ from world to world."""
    worlds, bar, model = [], {}, {}
    for g in ("t1", "cold"):
        for i in range(200):
            strata = {(g, h): {p: 1 + (i % 7) + h / 7 for p in scores.WEIGHTS["T3"]} for h in (7, 28)}
            worlds.append((f"{g}-{i}", g, strata))
            bar[f"{g}-{i}"] = {k: {p: v + 0.5 for p, v in parts.items()} for k, parts in strata.items()}
            model[f"{g}-{i}"] = {k: {p: v + 0.5 - (i % 3) / 4 for p, v in parts.items()} for k, parts in strata.items()}
    return worlds, bar, model


def _reorder(rng, x):
    """The same value with every dict's and list's order shuffled (tuples kept as they are)."""
    if type(x) is dict:
        items = list(x.items())
        rng.shuffle(items)
        return {k: _reorder(rng, v) for k, v in items}
    if type(x) is list:
        items = [_reorder(rng, v) for v in x]
        rng.shuffle(items)
        return items
    if type(x) is tuple:
        return tuple(_reorder(rng, v) for v in x)
    return x


def test_the_base_does_not_depend_on_the_order_of_the_worlds(vc):
    # The worlds are kept in the order of their case ids, so a week given in any order makes one base: one digest,
    # one TrackSet, the same gains. The model's losses are read against the base, so their order counts for nothing.
    worlds, bar, model = _t3_week()
    first = track_base(vc, "T3", worlds, bar)
    want = gain_and_se(vc, first, BAR, model)
    assert want.gain_micro > 0 and want.se_micro > 0
    rng = random.Random(43)
    for _ in range(20):
        base = track_base(vc, "T3", _reorder(rng, worlds), _reorder(rng, bar))
        assert base._digest == first._digest and base.worlds == first.worlds
        assert gain_and_se(vc, base, BAR, _reorder(rng, model)) == want
    # a gain made on one order is the week's gain on a base made from another
    other = track_base(vc, "T3", list(reversed(worlds)), dict(reversed(list(bar.items()))))
    bases = dict(week_bases(vc), T3=other)
    out = week_pay(vc, 10, {A: Entry({"T3": want})}, (), bases)
    assert out == week_pay(vc, 10, {A: Entry({"T3": want})}, (), dict(week_bases(vc), T3=first))
    assert 0 < out.earned[A]["T3"] < 1


class SubDict(dict):
    pass


class SubList(list):
    pass


class SubTuple(tuple):
    pass


class SubStr(str):
    pass


class SubFloat(float):
    pass


@dataclasses.dataclass(frozen=True)
class SubEntry(Entry):
    pass


class Shifty(dict):
    """A mapping whose values change every time they are read."""

    def __getitem__(self, key):
        self.reads = getattr(self, "reads", 0) + 1
        return dict.__getitem__(self, key) if self.reads == 1 else "changed"


def _sub(path, kind=SubDict):
    """A change that wraps the value at `path` in `kind` (the same contents, another type)."""
    def change(data):
        target = data
        for key in path:
            target = target[key]
        return _set(data, list(path), kind(target))
    return change


WEEK_TYPES = [
    # (what to change in [week, bar], the code): the week's own values, by exact type
    (lambda d: [SubList(d[0]), d[1]], "set"),
    (_sub([0, 0], SubTuple), "set"),
    (_sub([0, 0, 2]), "set"),
    (_sub([0, 0, 2, ("a",)]), "parts"),
    (lambda d: _set(d, [0, 0], (SubStr("w0"), "a", d[0][0][2])), "case-id"),
    (lambda d: _set(d, [0, 0], ("w0", SubStr("a"), d[0][0][2])), "group"),
    (lambda d: _set(d, [0, 0, 2, ("a",), "crps"], SubFloat(2)), "r0-loss"),
    (_sub([1]), "bar"),
    (_sub([1, "w0"]), "bar"),
    (_sub([1, "w0", ("a",)]), "bar"),
    (lambda d: _set(d, [1, "w0", ("a",), "crps"], SubFloat(2)), "bar"),
    (_sub([1], Shifty), "bar"),
]


@pytest.mark.parametrize("change, code", WEEK_TYPES)
def test_the_weeks_values_are_taken_by_exact_type(tmp_path, change, code):
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, _ = split(G1)
    week, bar = change([week, bar])
    with pytest.raises(WeekFault) as e:
        track_base(c, "T1", week, bar)
    assert e.value.code == code


def test_a_champion_of_another_type_is_refused_alone(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, model = split(G1)
    good = _plus(bar, 1)
    for champion, code in ((SubDict(good), "mapping"), (Shifty(good), "mapping"),
                           (_sub(["w0"])(good), "strata"), (_sub(["w0", ("a",)])(good), "parts"),
                           (_set(good, ["w0", ("a",), "crps"], SubFloat(1)), "loss"),
                           (_set(good, ["w0"], Shifty(good["w0"])), "strata")):
        base = track_base(c, "T1", week, bar, {"older": good, "x": champion})
        assert base.refused == (("x", code),) and gain_and_se(c, base, "older", model).gain_micro == 875000
    for champions in (SubDict(older=good), {SubStr("older"): good}):
        with pytest.raises(WeekFault) as e:
            track_base(c, "T1", week, bar, champions)
        assert e.value.code == "champions"


def test_a_hotkeys_values_are_taken_by_exact_type(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    for bad, code in ((SubDict(model), "model-type"), (Shifty(model), "model-type"),
                      (_sub(["w0"])(model), "model-strata"), (_set(model, ["w0"], Shifty(model["w0"])), "model-strata"),
                      (_sub(["w0", ("a",)])(model), "model-parts"),
                      (_set(model, ["w0", ("a",), "crps"], SubFloat(1)), "model-loss"),
                      (dict(_set(model, ["w0"], _GONE), **{SubStr("w0"): model["w0"]}), "model-extra")):
        with pytest.raises(HotkeyFault) as e:
            gain_and_se(c, base, BAR, bad)
        assert e.value.code == code
    with pytest.raises(HotkeyFault) as e:
        gain_and_se(c, base, SubStr(BAR), model)
    assert e.value.code == "reference-unknown"


def test_the_weeks_maps_are_taken_by_exact_type(vc):
    t2 = week_bases(vc)["T2"]
    real = TrackGain(20000, 0, t2.worlds, "T2", t2._digest)
    good = {A: Entry({"T2": real})}
    for entries, providers, bases, fault, code in (
            (SubDict(good), (), None, WeekFault, "entries"),
            ({SubStr(A): Entry({})}, (), None, WeekFault, "entry-key"),
            ({A: Entry(SubDict({"T2": real}))}, (), None, HotkeyFault, "entry-gains"),
            ({A: Entry({}, zero=SubStr("x"))}, (), None, HotkeyFault, "entry-zero"),
            ({A: SubEntry({})}, (), None, HotkeyFault, "entry-type"),
            (good, SubList(), None, WeekFault, "providers"),
            (good, (), SubDict(week_bases(vc)), WeekFault, "bases"),
            (good, (), {SubStr("T2") if k == "T2" else k: v for k, v in week_bases(vc).items()}, WeekFault, "bases")):
        with pytest.raises(fault) as e:
            week_pay(vc, 10, entries, providers, week_bases(vc) if bases is None else bases)
        assert e.value.code == code
    with pytest.raises(WeekFault) as e:
        pay.small_tracks(vc, SubDict(SETS))
    assert e.value.code == "sets"


class Escape(BaseException):
    """An exception of no standard kind: it passes every `except Exception`."""


class _Trip:
    """While `armed` holds an exception type, every method of a hostile value (or of its type) records its name in
    `tripped` and raises it; unarmed, they behave as their base type's, so the harness can build its inputs."""
    armed = None
    tripped: list = []


def _trip(name):
    if _Trip.armed is not None:
        _Trip.tripped.append(name)
        raise _Trip.armed(name)


class _EvilMeta(type):
    """A metaclass whose comparison, hash, repr and every attribute read (its __name__ too) are wired."""

    def __eq__(cls, other):
        _trip("type.__eq__")
        return cls is other

    def __ne__(cls, other):
        _trip("type.__ne__")
        return cls is not other

    def __hash__(cls):
        _trip("type.__hash__")
        return id(cls)

    def __repr__(cls):
        _trip("type.__repr__")
        return "<evil type>"

    def __getattribute__(cls, name):
        _trip(f"type.{name}")
        return type.__getattribute__(cls, name)


_WIRED = ("__hash__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__repr__", "__str__", "__format__",
          "__iter__", "__reversed__", "__len__", "__bool__", "__getitem__", "__contains__", "__index__", "__int__",
          "__float__", "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__",
          "__rtruediv__", "__neg__", "__abs__", "__round__", "keys", "items", "values", "get", "as_integer_ratio",
          "is_integer", "bit_length", "__getattr__")


def _wired_class(base):
    """A subclass of `base` (with _EvilMeta) whose every method in _WIRED, and every attribute read, is wired."""
    namespace = {}
    for name in _WIRED:
        if name == "__hash__" and getattr(base, "__hash__", None) is None:
            continue                                              # unhashable stays unhashable
        def method(self, *args, _name=name):
            _trip(f"{base.__name__}.{_name}")
            if _name == "__bool__" and not hasattr(base, "__bool__"):
                return True
            inherited = getattr(super(cls, self), _name, None)
            if inherited is None:
                raise TypeError(_name)
            return inherited(*args)
        namespace[name] = method

    def __getattribute__(self, name):
        _trip(f"{base.__name__}.{name}")
        return object.__getattribute__(self, name) if base is object else base.__getattribute__(self, name)
    namespace["__getattribute__"] = __getattribute__
    cls = _EvilMeta(f"Evil{base.__name__.title()}", (base,), namespace)
    return cls


Evil, EvilDict, EvilList, EvilTuple, EvilStr, EvilInt, EvilFloat = (_wired_class(b) for b in (object, dict, list, tuple,
                                                                                           str, int, float))
ESCAPES = (RuntimeError, SystemExit, KeyboardInterrupt, GeneratorExit, Escape)


def _hostile_fraction():
    f = Fraction(1, 2)
    f._numerator = EvilInt(1)       # a Fraction whose parts are a caller's
    return f


def _hostile(rng):
    """One hostile value: an instance of a wired type, a plain container holding one, a Fraction of wired parts, very
    long text, a very large whole number, a list holding itself or a deep tuple."""
    def looped():
        x = [1]
        x.append(x)
        return x

    def deep():
        x = ("a",)
        for _ in range(2000):
            x = (x,)
        return x
    return rng.choice([lambda: Evil(), lambda: EvilDict(w0=1), lambda: EvilDict({("a",): {"crps": 1}}),
                       lambda: EvilList([1]), lambda: EvilTuple(("a",)), lambda: EvilStr("w0"), lambda: EvilStr("T2"),
                       lambda: EvilStr("bar"), lambda: EvilInt(1), lambda: EvilInt(10), lambda: EvilFloat(1.0),
                       lambda: "x" * 100000, lambda: 10 ** 5000, lambda: {Evil(): 1}, lambda: [Evil()],
                       lambda: (Evil(),), lambda: (EvilStr("a"),), lambda: ("a", EvilInt(7)),
                       lambda: {("a",): Evil()}, lambda: [EvilInt(1)], lambda: _hostile_fraction(),
                       lambda: frozenset({Evil()}), lambda: looped(), lambda: deep(), lambda: SubDict(a=1),
                       lambda: Shifty(w0=1)])()


def _hostile_key(rng):
    """A hostile value that can be a key (it hashes while the harness builds the input)."""
    value = _hostile(rng)
    try:
        hash(value)
    except TypeError:
        return EvilStr("w0")
    return value


def _hostile_corrupt(rng, data):
    path = rng.choice(list(_paths(data)))
    if path and rng.random() < 0.2:            # a hostile key next to the item
        target = data
        for key in path[:-1]:
            target = target[key]
        if type(target) is dict:
            return _set(data, list(path[:-1]), dict(target) | {_hostile_key(rng): 1})
    return _set(data, list(path), _hostile(rng))


def _tampered(rng, made, names):
    """A copy of a frozen dataclass our code made, one of `names` set to a hostile value behind its back (made field by
    field, as copy.copy would: a WorldContract refuses copy.copy itself)."""
    out = object.__new__(type(made))
    out.__dict__.update(vars(made))
    object.__setattr__(out, rng.choice(names), _hostile(rng))
    return out


def _hostile_calls(rng, c, vc, base, week, bar, model, bases):
    """(name, call) pairs, every argument built before the call: hostile values at every entry point of pay.py."""
    real = TrackGain(20000, 0, bases["T2"].worlds, "T2", bases["T2"]._digest)
    hot = _hostile(rng)
    contract = rng.choice([_hostile(rng), _tampered(rng, rng.choice([c, vc]), [f.name for f in dataclasses.fields(c)])])
    bad_base = rng.choice([_hostile(rng), _tampered(rng, base, ["track", "worlds", "references", "refused", "small",
                                                                "_cells", "_contract", "_digest"])])
    data = _hostile_corrupt(rng, [week, bar, {"older": _plus(bar, 1)}])
    calls = [("track_base", lambda: track_base(c, "T1", *data) if type(data) is list and len(data) == 3 else None),
             ("track_base", lambda: track_base(contract, "T1", week, bar)),
             ("track_base", lambda: track_base(c, hot, week, bar))]
    reference, losses = rng.choice([BAR, "older", _hostile(rng)]), _hostile_corrupt(rng, model)
    calls += [("gain_and_se", lambda: gain_and_se(c, base, reference, losses)),
              ("gain_and_se", lambda: gain_and_se(c, bad_base, BAR, model)),
              ("gain_and_se", lambda: gain_and_se(contract, base, BAR, model))]
    t_worlds = _hostile_corrupt(rng, [(cid, g, list(st)) for cid, g, st in week])
    calls += [("track_set", lambda: pay.track_set(hot, [])), ("track_set", lambda: pay.track_set("T1", t_worlds))]
    gain_, se_ = rng.choice([(hot, 1), (1, hot), (1, 1)])
    calls += [("earned", lambda: earned(vc, hot, 1, 1)), ("earned", lambda: earned(vc, "T2", gain_, se_)),
              ("earned", lambda: earned(contract, "T2", 1, 1)), ("paying_tracks", lambda: pay.paying_tracks(contract))]
    sets = rng.choice([hot, {"T2": hot, "T3": SETS["T3"], "T4": SETS["T4"]}, {**SETS, hot if type(hot) is str
                                                                              else "x": 1},
                       dict(SETS, T2=TrackSet(hot, ())), dict(SETS, T2=TrackSet(SETS["T2"].basis, (hot,))),
                       dict(SETS, T2=TrackSet(SETS["T2"].basis, ((("t1",), hot),))),
                       dict(SETS, T2=TrackSet(SETS["T2"].basis, ((hot, 3),))), {_hostile_key(rng): SETS["T2"]}])
    calls += [("small_tracks", lambda: pay.small_tracks(vc, sets))]
    entries, week_bases_, providers = rng.choice([
        ({_hostile_key(rng): Entry({})}, bases, ()), ({A: hot}, bases, ()), ({A: Entry(hot)}, bases, ()),
        ({A: Entry({"T2": hot})}, bases, ()), ({A: Entry({}, zero=hot)}, bases, ()), (hot, bases, ()),
        ({A: Entry({"T2": real})}, hot, ()), ({A: Entry({"T2": real})}, dict(bases, T2=hot), ()),
        ({A: Entry({"T2": real})}, dict(bases, T2=bad_base), ()),
        ({A: Entry({"T2": real})}, {**bases, "x": hot}, ()),
        ({A: Entry({"T2": real})}, {**bases, _hostile_key(rng): 1}, ()),
        ({_hostile_key(rng): Entry({"T2": real})}, bases, ()),
        ({A: Entry({"T2": _tampered(rng, real, ["gain_micro", "se_micro", "worlds", "track", "base"])})}, bases, ()),
        ({A: Entry({"T2": TrackGain(20000, 0, TrackSet(hot, ()), "T2", real.base)})}, bases, ()),
        ({A: Entry({"T2": TrackGain(20000, 0, TrackSet(real.worlds.basis, (hot,)), "T2", real.base)})}, bases, ()),
        ({A: _tampered(rng, Entry({"T2": real}), ["gains", "zero"])}, bases, ()),
        ({}, bases, hot), ({}, bases, [hot]), ({}, bases, (Provider(P1, C1, frozenset({_hostile_key(rng)})),)),
        ({}, bases, [_tampered(rng, Provider(P1, C1, frozenset()), ["hotkey", "coldkey", "business_weeks"])]),
        ({}, bases, [Provider(P1, C1, frozenset({bw(1, 3), (EvilStr(bw(2, 3)[0]), 3)})),
                     Provider(P1, C1, frozenset({_hostile_key(rng)}))]),
        # the same keys twice, and business-weeks whose hashes meet: ordering them must not compare the weeks
        ({}, bases, [Provider(P1, C1, frozenset({(EvilStr(bw(1, 3)[0]), 3), bw(5, 3)})),
                     Provider(P1, C1, frozenset({bw(1, 3)}))])])
    week_number = rng.choice([10, hot])
    calls += [("week_pay", lambda: week_pay(vc, week_number, entries, providers, week_bases_)),
              ("week_pay", lambda: week_pay(contract, 10, {}, (), bases))]
    shares, base_uid = rng.choice([(hot, 0), ({1: hot}, 0), ({hot if _plain_key(hot) else 1: Fraction(1, 2)}, 0),
                                   ({1: Fraction(1, 2)}, hot), ({0: hot, 1: Fraction(1, 2)}, 0),
                                   ({_hostile_key(rng): Fraction(1, 2)}, 0)])
    calls += [("to_u16", lambda: to_u16(shares, base_uid))]
    return calls


def _plain_key(x):
    return type(x) in (int, str) and not isinstance(x, bool)


def test_no_hostile_input_runs_caller_code_or_raises_anything_but_a_pay_error(vc, tmp_path):
    # From a generator of hostile values (wired types whose every method, and their type's, records the call and
    # raises RuntimeError, SystemExit, KeyboardInterrupt, GeneratorExit or a BaseException of no standard kind; plain
    # containers holding them; tampered values our own code made), put anywhere in the inputs of every entry point:
    # each call returns or raises a HotkeyFault or WeekFault whose code is of its kind's set and whose message is one
    # line of at most MESSAGE_MAX characters; and no method of a caller's value or type ran at all. The maths helpers
    # take only what this module made: round_half_even is watched and never sees another type.
    c = world(tmp_path, min_worlds_per_stratum=2)
    week, bar, model = split(G1)
    base, _ = _g1(c, {"older": _plus(bar, 1)})
    bases = week_bases(vc)
    rng = random.Random(47)
    outcomes = {"ok": 0, "fault": 0}
    seen_entry_points, seen_codes, rounded = set(), set(), []
    real_round = pay.round_half_even

    def watched(x):
        rounded.append(type(x))
        return real_round(x)

    with mock.patch.object(pay, "round_half_even", watched):
        for _ in range(700):
            for name, call in _hostile_calls(rng, c, vc, base, week, bar, model, bases):
                kind = ESCAPES[rng.randrange(len(ESCAPES))]
                _Trip.tripped.clear()
                _Trip.armed = kind
                try:
                    call()
                    outcome = None
                except (HotkeyFault, WeekFault) as exc:
                    outcome = exc
                except BaseException as exc:          # noqa: B036 - the point of the test
                    _Trip.armed = None
                    pytest.fail(f"{name}: {type(exc).__name__} escaped pay, after {_Trip.tripped}")
                finally:
                    _Trip.armed = None
                assert _Trip.tripped == [], (name, _Trip.tripped)
                seen_entry_points.add(name)
                if outcome is None:
                    outcomes["ok"] += 1
                    continue
                outcomes["fault"] += 1
                text = str(outcome)
                codes = pay.HOTKEY_CODES if type(outcome) is HotkeyFault else pay.WEEK_CODES
                assert type(outcome.code) is str and outcome.code in codes, (name, outcome.code)
                assert type(text) is str and len(text) <= pay.MESSAGE_MAX and text.isprintable(), (name, text[:100])
                seen_codes.add(outcome.code)
    assert seen_entry_points == {"track_base", "gain_and_se", "track_set", "earned", "paying_tracks",
                                 "small_tracks", "week_pay", "to_u16"}
    assert outcomes["fault"] > 5000 and outcomes["ok"] > 300 and len(seen_codes) > 30
    assert rounded and set(rounded) <= {Fraction, int}


def test_a_contract_is_checked_without_running_caller_code(vc):
    # A value of another type is refused by its type alone, and a contract load_world made with any field swapped
    # for a hostile value behind its back is refused before any of that value is read: nothing of the caller's runs.
    from types import MappingProxyType
    hostile = [Evil(), EvilDict(T1=1), {("a",): Evil()}, {"T1": Evil()}, MappingProxyType(EvilDict(T1=1)),
               EvilStr("x"), EvilInt(1), [Evil()], (Evil(),)]
    def refused_quietly(call, kind):
        _Trip.tripped.clear()
        _Trip.armed = kind
        try:
            with pytest.raises(ValueError, match="load_world"):
                call()
        finally:
            _Trip.armed = None
        assert _Trip.tripped == []

    for kind in ESCAPES:
        for value in hostile:
            refused_quietly(lambda: contracts.check_world(value), kind)
            refused_quietly(lambda: pay.paying_tracks(value), kind)
            for f in dataclasses.fields(vc):          # the very contract load_world made, changed in place
                kept = getattr(vc, f.name)
                object.__setattr__(vc, f.name, value)
                try:
                    refused_quietly(lambda: contracts.check_world(vc), kind)
                    refused_quietly(lambda: pay.paying_tracks(vc), kind)
                finally:
                    object.__setattr__(vc, f.name, kept)
    assert pay.paying_tracks(vc)        # put back, the contract is taken again


def test_the_maths_helpers_take_only_what_pay_made():
    # round_half_even and nearest_sqrt take an exact int or Fraction; anything else is our own code's mistake, a
    # TypeError raised without calling into the value. No entry point can hand them a caller's value: nearest_sqrt is
    # called by no function of pay, and round_half_even only in gain_and_se (on a Fraction it computed) and in
    # earned, after the check that the SE is a whole number.
    import ast
    assert pay.round_half_even(Fraction(5, 2)) == 2 and pay.round_half_even(-3) == -3
    assert pay.nearest_sqrt(Fraction(25, 4)) == 2 and pay.nearest_sqrt(9) == 3
    for fn in (pay.round_half_even, pay.nearest_sqrt):
        for bad in (True, 2.5, "1/2", None, EvilInt(4), _hostile_fraction(), Evil(), EvilFloat(4.0)):
            for kind in ESCAPES:
                _Trip.tripped.clear()
                _Trip.armed = kind
                try:
                    with pytest.raises(TypeError):
                        fn(bad)
                finally:
                    _Trip.armed = None
                assert _Trip.tripped == []
    tree = ast.parse(Path(pay.__file__).read_text(encoding="utf-8"))
    callers = {}
    for fn in [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]:
        for call in _calls(fn, "round_half_even", "nearest_sqrt"):
            callers.setdefault(call.func.id, set()).add(fn.name)
    assert callers == {"round_half_even": {"gain_and_se", "earned"}}
    earned_tree = _tree(pay.earned)
    checked = min(c.lineno for c in _calls(earned_tree, "_hot") if "se_micro" in ast.unparse(c))
    assert all(c.lineno > checked for c in _calls(earned_tree, "round_half_even"))


def test_the_digest_is_exact_for_any_value(tmp_path):
    # Strings are length-prefixed (so no two different tuples read alike) and numbers hexadecimal (so a whole loss
    # past the decimal conversion limit still has a digest).
    def text(x):
        out = []
        pay._canon(x, out)
        return "".join(out)
    assert text(("aSb",)) != text(("a", "b")) and text((1,)) != text((True,)) and text((Fraction(1),)) != text((1,))
    c = world(tmp_path, min_worlds_per_stratum=2)
    big = 10 ** 5000
    got = gain3(c, "T1", ids([("a", {("a",): {"crps": (big, big, big)}})] * 2))
    assert (got.gain_micro, got.se_micro) == (0, 0)


def test_a_horizon_is_a_bounded_whole_number(vc):
    for horizon in (0, -7, 10 ** 6, 10 ** 5000, True, 7.0):
        with pytest.raises(WeekFault) as e:
            pay.track_set("T3", [("a", "t1", [("t1", horizon)])])
        assert e.value.code == "stratum"


def test_messages_are_bounded_whatever_the_caller_gives(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    long = "x" * 100000
    for call, code in ((lambda: gain_and_se(c, base, BAR, dict(model, **{long: model["w0"]})), "model-extra"),
                       (lambda: gain_and_se(c, base, long, model), "reference-unknown"),
                       (lambda: track_base(c, long, [], {}), "track"),
                       (lambda: pay.track_set(long, []), "track"),
                       (lambda: earned(c, long, 1, 1), "paying")):
        with pytest.raises(PayError) as e:
            call()
        assert e.value.code == code and len(str(e.value)) < 300 and "...[100002 characters]" in str(e.value)
    assert pay._text(long) == repr(long)[:64] + "...[100002 characters]"


def test_every_fault_message_is_bounded_by_its_constructor(tmp_path):
    # The bound is on what a message is, not on how it was built: a message made by concatenation, or by any other
    # route, is cut by PayError itself to MESSAGE_MAX characters, ending in a marker that gives its length.
    assert (pay.MESSAGE_MAX, pay.TEXT_MAX) == (400, 64)
    long = "w" * 100000 + " plus " + "x" * 57          # 100,063 characters, built by concatenation
    for kind, args in ((PayError, ("set",)), (WeekFault, ("set",)), (HotkeyFault, ("model-extra", A))):
        exc = kind(long, *args)
        text = str(exc)
        assert len(text) == pay.MESSAGE_MAX and text.endswith("...[100063 characters]") and text.startswith("w" * 300)
        assert exc.code == args[0] and exc.args == (text,)
    assert str(WeekFault("short", "set")) == "short"
    assert str(WeekFault("y" * pay.MESSAGE_MAX, "set")) == "y" * pay.MESSAGE_MAX
    assert len(str(WeekFault("y" * (pay.MESSAGE_MAX + 1), "set"))) == pay.MESSAGE_MAX
    assert str(WeekFault(None, "set")) == "<message>"
    assert str(WeekFault("a\nb\x1b\u202ec", "set")) == "a\\nb\\x1b\\u202ec"      # one line, printable
    # the longest message pay builds itself (three caller keys of any length, a count) is under the bound, never cut
    c = world(tmp_path, min_worlds_per_stratum=2)
    base, model = _g1(c)
    keys = {"x" * 100000 + str(i): model["w0"] for i in range(3)} | {f"y{i}": 1 for i in range(10 ** 4)}
    with pytest.raises(HotkeyFault) as e:
        gain_and_se(c, base, BAR, dict(model, **keys))
    text = str(e.value)
    assert e.value.code == "model-extra" and len(text) < pay.MESSAGE_MAX and text.count(" characters]") == 3
    assert "on 10003 worlds" in text


def test_one_horizon_bound_for_the_loader_and_pay(tmp_path):
    # contract.HORIZON_MAX is the one bound: a T3 horizon the loader takes is one pay takes, and one pay refuses the
    # loader refuses.
    assert pay.HORIZON_MAX is contracts.HORIZON_MAX == 10 ** 6
    for n, horizon in enumerate((1, 7, contracts.HORIZON_MAX - 1, contracts.HORIZON_MAX, contracts.HORIZON_MAX + 1,
                                 10 ** 18, 0, -1)):
        tracks = dict(OPEN["tracks"], T3={"weight_ppm": 300000, "g_full_micro": 35000, "strata": [["t1", horizon]]})
        try:
            world(tmp_path, name=f"h{n}.json", **{**OPEN, "tracks": tracks})
            loads = True
        except ValueError as exc:
            assert "tracks.T3.strata" in str(exc) and "days from 1 to 999999" in str(exc)
            loads = False
        try:
            pay.track_set("T3", [("a", "t1", [("t1", horizon)])])
            pays = True
        except WeekFault:
            pays = False
        assert loads is pays is (0 < horizon < contracts.HORIZON_MAX), horizon


def test_every_contract_the_loader_takes_gives_strata_pay_takes(tmp_path):
    # For random strata on every track (groups and horizons at and past every edge), each contract load_world takes
    # gives a week, of two worlds per stratum, that track_base takes, whose base has a gain to compute, and that
    # small_tracks finds complete.
    rng = random.Random(53)
    edges = [1, 2, 7, 28, contracts.HORIZON_MAX - 1], [contracts.HORIZON_MAX, contracts.HORIZON_MAX + 1, 10 ** 18, 0]
    groups = ["t1", "t2", "cold", "a" * 16, "0", "z9"], ["a" * 17, "T1", ""]

    def pick(choices):          # mostly what the loader takes, sometimes just past an edge
        return rng.choice(choices[rng.random() < 0.04])
    taken = refused = 0
    for n in range(80):
        strata = {t: [[pick(groups)] + ([pick(edges)] if t == "T3" else []) for _ in range(rng.randint(1, 3))]
                  for t in pay.TRACKS}
        tracks = {t: {"weight_ppm": 250000, "g_full_micro": 35000, "strata": strata[t]} for t in pay.TRACKS}
        try:
            c = world(tmp_path, name=f"s{n}.json", **{**OPEN, "tracks": tracks, "min_worlds_per_stratum": 2,
                                                       "min_confirm_worlds": 2})
        except ValueError:
            refused += 1
            continue
        taken += 1
        bases = {t: week_base(c, t, {tuple(k): 2 for k in strata[t]}) for t in pay.TRACKS}
        assert not any(base.small for base in bases.values())
        assert pay.small_tracks(c, {t: base.worlds for t, base in bases.items()}) == {}
    assert taken > 10 and refused > 10


def _fault(call):
    """What a call raises, as (kind, code, message, hotkey), or None."""
    try:
        call()
    except PayError as exc:
        return type(exc).__name__, exc.code, str(exc), getattr(exc, "hotkey", None)
    return None


def _same_in_any_order(rng, data, call, rounds=12):
    """The fault a call on `data` raises, the same for every order of its lists and dicts."""
    first = _fault(lambda: call(data))
    for _ in range(rounds):
        assert _fault(lambda: call(_reorder(rng, data))) == first
    return first


def _small_t3():
    """A T3 week of six worlds (t1 and cold, two horizons each, every part), with the bar's losses."""
    worlds, bar = [], {}
    for g in ("t1", "cold"):
        for i in range(3):
            strata = {(g, h): {p: 1 + i + h for p in scores.WEIGHTS["T3"]} for h in (7, 28)}
            worlds.append((f"{g}-{i}", g, strata))
            bar[f"{g}-{i}"] = {k: dict(parts) for k, parts in strata.items()}
    return worlds, bar


_PARTS = sorted(scores.WEIGHTS["T3"])
WORLD_FAULTS = [
    # one fault in one world of the week: (case id, group, strata) -> its replacement
    lambda cid, g, st: (cid, g),
    lambda cid, g, st: (cid, g, {}),
    lambda cid, g, st: (7, g, st),
    lambda cid, g, st: ("", g, st),
    lambda cid, g, st: ("t1-0", g, st),
    lambda cid, g, st: ("cold-0", g, st),
    lambda cid, g, st: (cid, [g], st),
    lambda cid, g, st: (cid, g, {**st, ("zz", 7): st[next(iter(st))]}),
    lambda cid, g, st: (cid, g, {**st, (g, 0): st[next(iter(st))], (g,): st[next(iter(st))]}),
    lambda cid, g, st: (cid, g, {k: {"units": 2} for k in st}),
    lambda cid, g, st: (cid, g, {k: 5 for k in st}),
    lambda cid, g, st: (cid, g, {k: {**parts, _PARTS[0]: -1, _PARTS[-1]: "x"} for k, parts in st.items()}),
    lambda cid, g, st: (cid, g, {k: {**parts, _PARTS[1]: float("nan")} for k, parts in st.items()}),
]


def test_a_weeks_fault_is_the_same_whatever_the_order_given(vc):
    # Two faults in the week (any two kinds, in two worlds, or two in one world), and the bar's own faults: track_base
    # raises the same fault, code and message, however the worlds, strata, parts and the bar's maps are ordered.
    rng = random.Random(59)
    worlds, bar = _small_t3()
    codes = set()
    pairs = [(WORLD_FAULTS[9], WORLD_FAULTS[10]), (WORLD_FAULTS[10], WORLD_FAULTS[11])]   # parts, then R0's
    for n in range(120):
        i, j = rng.sample(range(len(worlds)), 2)
        f1, f2 = pairs[n] if n < len(pairs) else rng.sample(WORLD_FAULTS, 2)
        week = list(worlds)
        week[i], week[j] = f1(*week[i]), f2(*week[j])
        got = _same_in_any_order(rng, (week, bar), lambda d: track_base(vc, "T3", d[0], d[1]), rounds=6)
        assert got is not None and got[0] == "WeekFault"
        codes.add(got[1])
    assert codes >= {"set", "case-id", "group", "stratum", "parts", "r0-loss"}
    for bad_bar in (_set(_set(bar, ["t1-0"], _GONE), [7], {}), _set(_set(bar, ["zz"], {}), [("a",)], {}),
                    _set(_set(bar, ["t1-0", ("t1", 7)], {}), ["cold-2", ("cold", 28), _PARTS[0]], -1)):
        got = _same_in_any_order(rng, (worlds, bad_bar), lambda d: track_base(vc, "T3", d[0], d[1]))
        assert got[1] == "bar"
    # of two case ids each given twice, the message names the first in case-id order
    week = list(worlds)
    week[1], week[5] = ("t1-2",) + week[1][1:], ("cold-0",) + week[5][1:]
    got = _same_in_any_order(rng, (week, bar), lambda d: track_base(vc, "T3", d[0], d[1]))
    assert got[1:3] == ("case-id", "T3: every world needs a case id of its own: 'cold-0' is given to more than one")
    # the list form of a week's set, too
    keys_week = [(cid, g, list(st)) for cid, g, st in worlds]
    keys_week[1], keys_week[4] = (7, "t1", [("t1", 7)]), ("cold-1", "cold", [("t1", 7)])
    assert _same_in_any_order(rng, keys_week, lambda d: pay.track_set("T3", d))[1] == "case-id"
    keys_week[1] = ("t1-1", "t1", [("t1", 0), ("t1", -5)])
    assert _same_in_any_order(rng, keys_week, lambda d: pay.track_set("T3", d))[1] == "stratum"


def test_a_hotkeys_fault_is_the_same_whatever_the_order_given(vc):
    # Two faults in a model's losses: gain_and_se raises the same fault and message however the maps are ordered.
    worlds, bar = _small_t3()
    base = track_base(vc, "T3", worlds, bar)
    rng = random.Random(61)
    model = _plus(bar, 1)
    wrong = [_set(model, ["zz"], {}) | {7: {}, ("a",): {}, "yy": {}},
             _set(_set(model, ["zz"], {}), ["t1-0"], _GONE),
             _set(_set(model, ["cold-2", ("cold", 7)], _GONE), ["t1-1", ("t1", 28)], {}),
             _set(_set(model, ["cold-2", ("cold", 28), _PARTS[0]], -1), ["t1-1", ("t1", 7), _PARTS[-1]], "x"),
             _set(_set(model, ["cold-0", ("cold", 28), "units"], 1), ["t1-2", ("t1", 7), _PARTS[1]], _GONE)]
    codes = set()
    for bad in wrong:
        got = _same_in_any_order(rng, bad, lambda d: gain_and_se(vc, base, BAR, d), rounds=20)
        assert got[0] == "HotkeyFault"
        codes.add(got[1])
    assert codes == {"model-extra", "model-strata", "model-loss", "model-parts"}
    # entries: the fault named is the first in hotkey order, whatever the order of the map
    assert sorted([A, B, C]) == [B, C, A]
    entries = {A: Entry({"T2": 5}), B: Entry({}, zero=3), C: Entry({}), "x" * 48: Entry({})}
    got = _same_in_any_order(rng, entries, lambda d: pay_week(vc, 10, d), rounds=20)
    assert got[1:] == ("entry-zero", "an entry's zero must be a reason or None", B)
    del entries[B]
    got = _same_in_any_order(rng, entries, lambda d: pay_week(vc, 10, d), rounds=20)
    assert got[1:] == ("entry-gains", "an entry's gains must be TrackGains by track", A)
    got = _same_in_any_order(rng, {C: Entry({}), "x" * 48: Entry({}), "1" * 48: 5}, lambda d: pay_week(vc, 10, d))
    assert got[1:] == ("entry-hotkey", "an entry's hotkey is not an address", "1" * 48)


def test_the_provider_list_and_the_uid_map_fault_the_same_in_any_order(vc):
    rng = random.Random(67)
    for providers, code in (([Provider(P1, P1, frozenset()), Provider(P2, C1, frozenset()),
                              Provider(P2, C2, frozenset())], "provider"),
                            ([Provider(P1, C1, frozenset({("bad", 1)})), Provider(P2, C2, frozenset()),
                              Provider(P2, C3, frozenset())], "hotkey-twice"),
                            ([Provider(P1, C1, frozenset({("bad", 1)})), Provider(P2, C2, frozenset()),
                              Provider(P3, C2, frozenset())], "coldkey-twice"),
                            ([Provider(P1, C1, frozenset({("bad", 1)})), Provider(P2, P1, frozenset())],
                             "key-crossed")):
        assert _same_in_any_order(rng, providers, lambda d: pay_week(vc, 10, {}, d), rounds=20)[1] == code
    # a good list counts the same, and lists its providers in hotkey order, whatever the order given
    providers = [Provider(P3, C3, frozenset({bw(1, 9)})), Provider(P1, C1, frozenset({bw(1, 9), bw(2, 9)})),
                 Provider(P2, C2, frozenset({bw(3, 9)}))]
    want = pay_week(vc, 10, {}, providers).business_weeks
    assert list(want.items()) == sorted({P1: 1, P2: 1, P3: 0}.items())
    for _ in range(20):
        assert list(pay_week(vc, 10, {}, _reorder(rng, providers)).business_weeks.items()) == list(want.items())
    for shares, code in (({70000: Fraction(1, 2), 3: -1}, "uid"), ({3: -1, 4: "x", 5: Fraction(1, 9)}, "share")):
        assert _same_in_any_order(rng, shares, lambda d: to_u16(d, 0), rounds=20)[1] == code


def test_no_message_carries_caller_text_but_through_the_helper():
    # Read from the source: in every message of a fault (and every note), each value put into an f-string is
    # either _text(...) of it, or one of the values listed here, which are ours or already checked.
    import ast
    tree = ast.parse(Path(pay.__file__).read_text(encoding="utf-8"))
    ours = {"n", "track", "part", "count", "some", "world", "stratum", "why", "exc", "what", "total", "claimed_twice",
            "t", "BAR"}
    calls_ok = {"_text", "_short", "len", "sorted"}
    messages = []
    for call in _calls(tree, "_hot", "_week", "_items", "WeekFault", "HotkeyFault"):
        messages.extend(call.args[2:3] if getattr(call.func, "id", "") in ("_hot", "_week", "_items")
                        else call.args[:1])
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("append",
                                                                                                    "extend"):
            if getattr(node.func.value, "id", "") == "notes":
                messages.extend(node.args)
    def text_of_ours(node):
        # a message is an f-string or a constant, or a + of them (a part may be chosen by a condition): no name or
        # other value is ever added to one
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return text_of_ours(node.left) and text_of_ours(node.right)
        if isinstance(node, ast.IfExp):
            return text_of_ours(node.body) and text_of_ours(node.orelse)
        if isinstance(node, ast.GeneratorExp):                   # notes, one per item
            return text_of_ours(node.elt)
        return isinstance(node, (ast.JoinedStr, ast.Constant)) or ast.unparse(node) in ("message", "why")
    checked = 0
    for message in messages:
        assert text_of_ours(message), ast.unparse(message)
        for value in [v.value for v in ast.walk(message) if isinstance(v, ast.FormattedValue)]:
            checked += 1
            if isinstance(value, ast.Call):
                name = value.func.id if isinstance(value.func, ast.Name) else ast.unparse(value.func)
                assert name in calls_ok or name == "_REFUSAL.get", ast.unparse(value)
            elif isinstance(value, ast.Name):
                assert value.id in ours, value.id
            elif isinstance(value, ast.Attribute):
                assert ast.unparse(value).startswith("contract."), ast.unparse(value)
            elif isinstance(value, ast.BinOp):
                assert ast.unparse(value) == "1 / total", ast.unparse(value)
            else:
                raise AssertionError(ast.unparse(value))
    assert checked > 40


def _skill_difference_case(rng):
    """Random scored cases on T3 (two horizons) and T4 for one model, its reference and R0, as Parts."""
    model_cases, ref_cases, worlds = [], [], {"T3": [], "T4": []}
    for n in range(rng.randrange(12, 30)):
        group = rng.choice(["t1", "t2", scores.COLD])
        m_parts, r_parts, per_track = [], [], {"T3": {}, "T4": {}}
        for scenario, h, parts in (("continue", 7, ("units", "revenue", "cost")),
                                   ("continue", 28, ("units", "revenue", "cost")),
                                   ("state_loss", None, ("loss",)), ("event", None, ("brier", "log"))):
            for part in parts:
                if scenario == "continue" and part == "cost" and rng.random() < 0.3:
                    continue
                r0 = rng.randrange(1, 64) / 8
                m, r = rng.randrange(0, 64) / 8, rng.randrange(0, 64) / 8
                m_parts.append(scores.Part(f"q{h}{part}", scenario, part, h, True, m, r0))
                r_parts.append(scores.Part(f"q{h}{part}", scenario, part, h, True, r, r0))
                track = scores.TRACK[scenario]
                key = scores.stratum(m_parts[-1], group)
                cell = per_track[track].setdefault(key, {})
                old = cell.get(part, (0, 0, 0))
                cell[part] = (old[0] + m, old[1] + r, old[2] + r0)
        model_cases.append((group, m_parts))
        ref_cases.append((group, r_parts))
        for track in worlds:
            worlds[track].append((f"w{n}", group, per_track[track]))
    return model_cases, ref_cases, worlds


def test_the_gain_is_the_skill_difference_the_scorer_reports(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    rng = random.Random(11)
    checked = 0
    for _ in range(40):
        model_cases, ref_cases, worlds = _skill_difference_case(rng)
        model, ref = scores.track_skills(model_cases), scores.track_skills(ref_cases)
        for track in ("T3", "T4"):
            g = gain3(c, track, worlds[track])
            if g.gain_micro is None:
                continue
            assert abs(g.gain_micro - (model[track] - ref[track]) * 10 ** 6) <= 0.5 + 1e-6
            assert g.se_micro > 0
            checked += 1
    assert checked > 40


def test_identical_models_gain_zero_with_zero_se(tmp_path):
    c = world(tmp_path, min_worlds_per_stratum=2)
    worlds = ids([(g, {(g,): {"loss": (x, x, 1 + x), "brier": (x / 2, x / 2, 0.25)}})
                  for g in ("a", "b") for x in (0.5, 0.75)])
    got = gain3(c, "T4", worlds)
    assert (got.gain_micro, got.se_micro) == (0, 0)


# --- the 16-bit weights --------------------------------------------------------------------------------------------

def chain_upscale(row):
    """A model of the chain's rescale of a weight row to a largest weight of 65535 (I32F32 fixed point: 32 fraction
    bits, division truncated, round() half away from zero, saturating at 65535), as the runtime does it outside
    single-validator consensus (vec_max_upscale_to_u16)."""
    one, half, top = 1 << 32, 1 << 31, max(row, default=0)
    if top == 0:
        return list(row)
    out = []
    for e in row:
        if top > 32768:
            bits = e * ((65535 * one) // top)            # e x (65535 / max), the factor truncated to 32 bits
        else:
            bits = (e * 65535 * one) // top              # (e x 65535) / max
        out.append(min(65535, (bits + half) >> 32))
    return out


def _check_u16(shares, base, weights):
    total = sum(weights.values())
    others = {u: Fraction(s) for u, s in shares.items() if u != base}
    k = len(others) + 1
    s_base = 1 - sum(others.values())
    assert max(weights.values()) == 65535 and min(weights.values()) >= 0
    assert all(weights[u] <= s * total for u, s in others.items())
    assert s_base * total <= weights[base] < s_base * total + k
    row = [weights[u] for u in sorted(weights)]
    assert chain_upscale(row) == row       # the chain keeps it as given, under either consensus mode


def test_the_chain_model_rescales_a_row_whose_largest_is_not_65535():
    assert chain_upscale([1, 2]) == [32768, 65535]
    assert chain_upscale([43688, 21844, 65534]) != [43688, 21844, 65534]
    assert chain_upscale([65535, 3, 0]) == [65535, 3, 0]


def test_u1_base_half():
    shares = {0: Fraction(1, 2), 1: Fraction(1, 3), 2: Fraction(1, 6)}
    # the base-model miner holds the largest share: N = min(65535 x 3, 65535 x 6, (65535 - 2) x 2) = 131066,
    # 43688 and 21844 to the others, 65535 to it (W = 131067: 43688 <= 43689 and 21844 <= 21844.5)
    assert to_u16(shares, 0) == {0: 65535, 1: 43688, 2: 21844}
    assert to_u16({1: Fraction(1, 3), 2: Fraction(1, 6)}, 0) == {0: 65535, 1: 43688, 2: 21844}
    _check_u16(shares, 0, to_u16(shares, 0))


def test_u2_a_share_under_one_step_goes_to_the_base_model_miner():
    assert to_u16({5: Fraction(1, 200000)}, 3) == {3: 65535, 5: 0}


def test_u3_another_uid_holds_the_largest_share():
    # N = 65535 / (3/5) = 109225: 65535, floor(32767.5) = 32767, the base-model miner ceil(109225 - 98302) = 10923
    shares = {1: Fraction(3, 5), 2: Fraction(3, 10)}
    assert to_u16(shares, 9) == {1: 65535, 2: 32767, 9: 10923}
    _check_u16(shares, 9, to_u16(shares, 9))


def test_u4_near_tie_falls_back_to_the_base_model_miner_at_65535():
    # A = 1/3 + 10^-9 is largest, but anchored on A the base-model miner (1/3) would need 65536: the row is built with
    # it at 65535 instead. N = floor((65535 - 2) x 3) = 196599: A floor(65533.0002) = 65533,
    # B floor(65532.9998) = 65532.
    tiny = Fraction(1, 10 ** 9)
    shares = {1: Fraction(1, 3) + tiny, 2: Fraction(1, 3) - tiny}
    assert to_u16(shares, 0) == {0: 65535, 1: 65533, 2: 65532}
    _check_u16(shares, 0, to_u16(shares, 0))


def test_u16_edges():
    assert to_u16({}, 4) == {4: 65535}
    # a tie with the base-model miner is built the first way: N = floor((65535 - 1) x 2) = 131068
    assert to_u16({1: Fraction(1, 2)}, 0) == {0: 65535, 1: 65534}
    assert to_u16({1: Fraction(1, 2), 2: Fraction(1, 2)}, 0) == {0: 0, 1: 65535, 2: 65535}
    _check_u16({1: Fraction(1, 2), 2: Fraction(1, 2)}, 0, to_u16({1: Fraction(1, 2), 2: Fraction(1, 2)}, 0))
    with pytest.raises(WeekFault, match="add up to more than 1"):
        to_u16({1: Fraction(2, 3), 2: Fraction(1, 2)}, 0)
    with pytest.raises(WeekFault, match="not 1 minus the others'"):
        to_u16({0: Fraction(1, 3), 1: Fraction(1, 3)}, 0)
    for bad in ({1: 0.5}, {1: Fraction(-1, 2)}, {1: True}, {70000: Fraction(1, 2)}, {"1": Fraction(1, 2)}):
        with pytest.raises(WeekFault):
            to_u16(bad, 0)
    with pytest.raises(WeekFault, match="the shares must map uids to fractions"):
        to_u16([(1, Fraction(1, 2))], 0)
    with pytest.raises(WeekFault, match="the base-model miner's uid must be a uid"):
        to_u16({}, -1)


def test_u16_random_rows_keep_every_rule_and_the_chain_keeps_them():
    rng = random.Random(3)
    for _ in range(3000):
        k = rng.randrange(1, 40)
        cuts = sorted(Fraction(rng.randrange(0, 10 ** 6), 10 ** 6) for _ in range(k))
        shares = {u: hi - lo for u, (lo, hi) in enumerate(zip([Fraction(0)] + cuts, cuts), start=1)}
        base = rng.choice([0] + list(shares))
        if base in shares:
            shares[base] = 1 - sum(s for u, s in shares.items() if u != base)
        _check_u16(shares, base, to_u16(shares, base))


def test_u16_near_ties_keep_every_rule():
    rng = random.Random(9)
    for _ in range(2000):
        k = rng.randrange(1, 12)
        top = Fraction(rng.randrange(10 ** 5, 5 * 10 ** 5), 10 ** 6)
        base = top - Fraction(rng.randrange(0, 4000), 10 ** 9) * rng.choice([1, -1])
        rest = 1 - top - base
        if rest < 0:
            continue
        cuts = sorted(Fraction(rng.randrange(0, 10 ** 6), 10 ** 6) * rest for _ in range(k - 1))
        others = [hi - lo for lo, hi in zip([Fraction(0)] + cuts, cuts + [rest])]
        if any(s > top for s in others):
            continue
        shares = {1: top, **{u: s for u, s in enumerate(others, start=2)}}
        _check_u16(shares, 0, to_u16(shares, 0))


# --- providers over the part, the slot count, refused entries, fault classes ------------------------------------

def _full_providers(n):
    return [Provider(make_key(10 + i), make_key(60 + i), frozenset(bw(f"{i}-{j}", 10) for j in range(100)))
            for i in range(n)]


@pytest.mark.parametrize("n, each", [(6, Fraction(7, 60)), (8, Fraction(7, 80))])
def test_more_full_providers_than_the_cap_allows_share_the_providers_part(vc, n, each):
    # Each would take 1/5 of the providers' part; n of them would take n/5 > 1, so each is scaled by 5/n and the
    # providers take exactly 7/10. Never a refusal, and the model part is untouched.
    out = pay_week(vc, 10, {}, _full_providers(n))
    assert out.shares == {p.hotkey: each for p in _full_providers(n)} and out.unearned == Fraction(3, 10)
    full = {A: Entry({t: gain(t, 10 ** 9) for t in ("T2", "T3", "T4")})}
    out = pay_week(vc, 10, full, _full_providers(n))
    assert out.shares == {A: Fraction(3, 10), **{p.hotkey: each for p in _full_providers(n)}}
    assert out.unearned == 0
    assert any("each is scaled by" in note for note in out.notes)


def test_five_full_providers_are_not_scaled(vc):
    out = pay_week(vc, 10, {}, _full_providers(5))
    assert set(out.shares.values()) == {Fraction(7, 50)} and not any("scaled" in note for note in out.notes)


def test_no_more_tested_entries_than_test_slots(tmp_path):
    c = world(tmp_path, test_slots=2, **OPEN)
    three = {h: Entry({"T2": gain("T2", 20000)}) for h in (A, B, C)}
    with pytest.raises(WeekFault, match="3 tested entries, over test_slots 2"):
        pay_week(c, 10, three)
    three[C] = Entry({"T2": gain("T2", 20000)}, zero="pack failed")   # not tested: within the slots
    assert pay_week(c, 10, three).shares == {A: Fraction(3, 100), B: Fraction(3, 100)}


def test_a_refused_entrys_own_set_changes_nobodys_share(vc):
    # A alone at e = 1 gets 3/10; B, refused, with its own T2 thin, changes nothing.
    alone = {A: Entry({t: gain(t, 10 ** 9) for t in ("T2", "T3", "T4")})}
    assert pay_week(vc, 10, alone).shares == {A: Fraction(3, 10)}
    thin = week_base(vc, "T2", {("t1",): 200, ("t2",): 200, ("cold",): 3})
    with_b = dict(alone, **{B: Entry({"T2": TrackGain(10 ** 9, 0, thin.worlds, "T2", thin._digest)},
                                     zero="pack refused")})
    assert pay_week(vc, 10, with_b).shares == {A: Fraction(3, 10)}


def test_a_providers_share_is_the_same_whatever_entries_exist(vc):
    # On this chain a third party can make any unused address its hotkey, and can move its own hotkeys under another
    # coldkey, so the providers' part reads the provider list only. Entries whose hotkeys are any provider's hotkey
    # or coldkey, tested or not, earning or not, change no provider's share: every key's share with both is its
    # share with the entries alone plus its share with the providers alone.
    rng = random.Random(17)
    seven = _full_providers(7)
    provider_keys = [p.hotkey for p in seven] + [p.coldkey for p in seven]
    alone = pay_week(vc, 10, {}, seven)
    assert alone.shares == {p.hotkey: Fraction(1, 10) for p in seven}
    for _ in range(100):
        hotkeys = rng.sample(provider_keys, rng.randrange(1, 8)) + rng.sample(KEYS[:3], rng.randrange(0, 3))
        entries = {h: Entry({t: gain(t, rng.randrange(-20000, 80000), rng.randrange(0, 9000))
                             for t in ("T2", "T3", "T4") if rng.random() < 0.7},
                            zero=rng.choice([None, None, "failed"])) for h in hotkeys}
        only_entries = pay_week(vc, 10, entries)
        both = pay_week(vc, 10, entries, seven)
        for key in set(both.shares) | set(only_entries.shares) | set(alone.shares):
            assert both.shares.get(key, 0) == only_entries.shares.get(key, 0) + alone.shares.get(key, 0)
        assert both.business_weeks == alone.business_weeks


@pytest.mark.parametrize("call", [
    lambda c: pay.track_set("T9", []),
    lambda c: pay.track_set("T2", None),
    lambda c: pay.track_set("T2", [("a", "t1")]),
    lambda c: pay.small_tracks(c, []),
    lambda c: pay.small_tracks(c, {"T2": "x", "T3": SETS["T3"], "T4": SETS["T4"]}),
    lambda c: pay.week_pay(c, 10, {}, (), []),
    lambda c: pay.nearest_sqrt(Fraction(-1, 4)),
])
def test_faults_of_what_the_week_rests_on_are_week_faults(vc, call):
    assert issubclass(WeekFault, PayError) and issubclass(HotkeyFault, PayError)
    with pytest.raises(WeekFault):
        call(vc)
