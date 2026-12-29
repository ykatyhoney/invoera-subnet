"""The status heartbeat, version 2 (the world-model week): its body, the text that is signed, the two keys it names,
the 409 the validator acts on, and the vectors in tests/vectors/status-v2.json that the status service builds against.

The vectors are rebuilt here from the code and compared with the file; `python -m tests.test_status_v2` rewrites it."""
import copy
import dataclasses
import hashlib
import io
import json
import logging
import sys
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from invoera import VERSION_KEY, __version__, contract, signer, status
from invoera.chain import BittensorChain, FakeChain

VECTORS = Path(__file__).resolve().parent / "vectors" / "status-v2.json"
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"     # the public development keys
BOB = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
CHARLIE = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"
DAVE = "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy"
CARD = status.Card("contract-v2.0", 3, 255, "finney", ("T1", "T2", "T3", "T4"))
PACK = hashlib.sha256(b"an example pack").hexdigest()
RECORD = hashlib.sha256(b"an example week record").hexdigest()
SCORES = hashlib.sha256(b"an example scores file").hexdigest()
TS, WEEK = 1_798_459_200, 2973


def evaluating() -> dict:
    """Signed by the hotkey: an exam under way, the last exam's result and the week settled before."""
    return {"v": 2, "hotkey": ALICE, "signer": ALICE, "ts": TS, "round": WEEK, "state": "evaluating",
            "version": "0.3.0", "contract": "contract-v2.0", "decimals": 3, "netuid": 255, "network": "finney",
            "job": {"kind": "exam", "miner": CHARLIE, "done_permille": 770, "started_at": TS - 600,
                    "eta_at": TS + 180, "pack": PACK, "committed_block": 4_200_000, "event": 3},
            "last_result": {"round": WEEK, "kind": "exam", "miner": DAVE, "set": "exam", "full": True, "ok": True,
                            "finished_at": TS - 900, "pack": PACK[::-1], "committed_block": 4_199_000, "event": 0,
                            "tracks": {"T1": 124, "T2": -2, "T3": None, "T4": -1_000_000}},
            "settled": {"round": WEEK - 1, "record_sha256": RECORD, "scores_sha256": SCORES}}


def idle_by_a_status_key() -> dict:
    """Signed by a status key of the validator's own (Bob) for the hotkey Alice: idle after a refused copy."""
    return {"v": 2, "hotkey": ALICE, "signer": BOB, "ts": TS + 30, "round": WEEK, "state": "idle",
            "version": "0.3.0", "contract": "contract-v2.0", "decimals": 3, "netuid": 255, "network": "finney",
            "last_result": {"round": WEEK, "kind": "exam", "miner": CHARLIE, "set": "exam", "full": False,
                            "ok": False, "finished_at": TS + 20, "refused": "copy", "copy_of": DAVE, "pack": PACK,
                            "committed_block": 4_200_000, "event": 3,
                            "tracks": {"T1": None, "T2": None, "T3": None, "T4": None}}}


def changed(body: dict, path: tuple, value=...) -> dict:
    """`body` with the field at `path` set to `value` (removed when `value` is not given)."""
    out = copy.deepcopy(body)
    *parents, last = path
    part = out
    for key in parents:
        part = part[key]
    if value is ...:
        del part[last]
    else:
        part[last] = value
    return out


def baseline_result() -> dict:
    return {"round": WEEK, "kind": "baseline", "miner": None, "set": "exam", "full": True, "ok": True,
            "finished_at": TS - 60}


# Refused by the body's own shape (the status service answers 400; nothing is stored). "card": only against the
# contract's card, which the signer does not hold.
REFUSED = [
    ("a field of version 1", lambda: changed(evaluating(), ("paid_today",), {}), False),
    ("no signer", lambda: changed(evaluating(), ("signer",)), False),
    ("a signer that is not an address", lambda: changed(evaluating(), ("signer",), "validator"), False),
    ("a hotkey whose checksum fails", lambda: changed(evaluating(), ("hotkey",), ALICE[:-1] + "Z"), False),
    ("a byte that is not ASCII", lambda: changed(evaluating(), ("network",), "fiñney"), False),
    ("an unknown state", lambda: changed(evaluating(), ("state",), "sleeping"), False),
    ("a version that is not X.Y.Z", lambda: changed(evaluating(), ("version",), "0.3"), False),
    ("a round past 10^6", lambda: changed(evaluating(), ("round",), 1_000_001), False),
    ("decimals past 6", lambda: changed(evaluating(), ("decimals",), 7), False),
    ("a netuid past 65535", lambda: changed(evaluating(), ("netuid",), 65536), False),
    ("done_permille not a multiple of 10", lambda: changed(evaluating(), ("job", "done_permille"), 775), False),
    ("done_permille past 1000", lambda: changed(evaluating(), ("job", "done_permille"), 1010), False),
    ("a job of the exam that names no pack", lambda: changed(evaluating(), ("job", "pack")), False),
    ("a pack that is not lower-case sha-256 hex", lambda: changed(evaluating(), ("job", "pack"), PACK.upper()), False),
    ("a baseline job that names a miner", lambda: changed(evaluating(), ("job",), {
        "kind": "baseline", "miner": CHARLIE, "done_permille": 0, "started_at": TS, "eta_at": None}), False),
    ("a baseline job that names a pack", lambda: changed(evaluating(), ("job",), {
        "kind": "baseline", "miner": None, "done_permille": 0, "started_at": TS, "eta_at": None, "pack": PACK,
        "committed_block": 4_200_000, "event": 3}), False),
    ("a baseline result that names a pack", lambda: changed(evaluating(), ("last_result",),
                                                           {**baseline_result(), "pack": PACK}), False),
    ("a baseline result that carries tracks", lambda: changed(evaluating(), ("last_result",),
                                                             {**baseline_result(), "tracks": {"T1": 1}}), False),
    ("a confirmation's result", lambda: changed(evaluating(), ("last_result", "kind"), "confirm"), False),
    ("an exam result without tracks", lambda: changed(evaluating(), ("last_result", "tracks")), False),
    ("a track above a skill of 1", lambda: changed(evaluating(), ("last_result", "tracks", "T1"), 1001), False),
    ("a track below the floor", lambda: changed(evaluating(), ("last_result", "tracks", "T4"), -1_000_001), False),
    ("a track that is not a track", lambda: changed(evaluating(), ("last_result", "tracks", "T5"), 0), False),
    ("a track given as a string", lambda: changed(evaluating(), ("last_result", "tracks", "T1"), "124"), False),
    ("full given as a number", lambda: changed(evaluating(), ("last_result", "full"), 1), False),
    ("copy_of without a refused copy", lambda: changed(idle_by_a_status_key(), ("last_result", "refused"), "failed"),
     False),
    ("an unknown refusal", lambda: changed(idle_by_a_status_key(), ("last_result", "refused"), "late"), False),
    ("settled hashes in upper case", lambda: changed(evaluating(), ("settled", "scores_sha256"), SCORES.upper()),
     False),
    ("settled with another field", lambda: changed(evaluating(), ("settled", "week"), WEEK - 1), False),
    ("settled without its record", lambda: changed(evaluating(), ("settled", "record_sha256")), False),
    ("another contract than the card's", lambda: changed(evaluating(), ("contract",), "contract-v2.1"), True),
    ("other decimals than the card's", lambda: changed(evaluating(), ("decimals",), 4), True),
    ("another subnet than the card's", lambda: changed(evaluating(), ("netuid",), 254), True),
    ("another network than the card's", lambda: changed(evaluating(), ("network",), "test"), True),
    ("an exam result missing a track of the card", lambda: changed(evaluating(), ("last_result", "tracks", "T3")),
     True),
]

# Bodies whose shape is right but that the status service refuses from what only it holds: its clock, its window,
# the hashes it stored, its pairing of status keys, the chain. Nothing of a refused heartbeat is stored.
API_ONLY = [
    ("ts more than the allowed skew from the service's clock", lambda: changed(evaluating(), ("ts",), TS - 3600),
     409, None, None),
    ("a round outside the open week back to the open week minus 2", lambda: changed(evaluating(), ("round",),
                                                                                    WEEK - 3), 409, "round-window",
     WEEK - 3),
    ("a last_result round outside the window", lambda: changed(evaluating(), ("last_result", "round"), WEEK - 3),
     409, "round-window", WEEK - 3),
    ("other settled hashes for a week this hotkey already reported (stored: the vector's own)",
     lambda: changed(evaluating(), ("settled", "scores_sha256"), RECORD), 409, "settled-reported", WEEK - 1),
    ("an exam result whose round is not the week of its pack's committed_block (on the service's chain block "
     "4,199,000 is in week 2973)", lambda: changed(evaluating(), ("last_result", "round"), WEEK - 1), 409,
     "result-week", WEEK - 1),
    ("an exam result whose committed_block is past the service's head (not wrong, only early: retried, kept)",
     lambda: changed(evaluating(), ("last_result", "committed_block"), 9_999_999), 503, None, None),
    ("a signature that is not the signer's", evaluating, 401, None, None),
    ("a signer other than the hotkey that the service's own settings do not pair with it", idle_by_a_status_key,
     403, None, None),
    ("a hotkey without a validator permit on the subnet", lambda: {**evaluating(), "hotkey": DAVE, "signer": DAVE},
     403, None, None),
    ("the chain cannot be read", evaluating, 503, None, None),
    ("a netuid and network that are not the service's own", lambda: changed(evaluating(), ("netuid",), 254), 400,
     None, None),
]

REPLIES = [
    ({"error": "settled hashes for this week already reported", "code": "settled-reported", "round": WEEK - 1},
     ["settled-reported", WEEK - 1]),
    ({"error": "round must be in the window", "code": "round-window", "round": WEEK - 3}, ["round-window", WEEK - 3]),
    ({"error": "last_result.round is not the week of its pack's block", "code": "result-week", "round": WEEK - 1},
     ["result-week", WEEK - 1]),
    ({"error": "x", "code": "result-week", "round": str(WEEK - 1)}, None),
    ({"error": "x", "code": "result_week", "round": WEEK - 1}, None),
    ({"error": "ts is more than 120 s from the API's clock"}, None),
    ({"error": "x", "code": "settled", "round": WEEK - 1}, None),
    ({"error": "x", "code": "settled-reported", "round": str(WEEK - 1)}, None),
    ({"error": "x", "code": "settled-reported", "round": -1}, None),
    ({"error": "x", "code": "settled-reported", "round": True}, None),
    (["settled-reported", WEEK - 1], None),
]

TRACK_VALUES = [(123_456, 3), (123_500, 3), (122_500, 3), (-1_500, 3), (-2_500, 3), (1_000_000, 3),
                (-999_999_999, 3), (-1_000_000_000, 3), (-2_000_000_000, 2), (0, 0), (500_000, 0), (-500_000, 0),
                (-1_500_000, 0), (123_456, 6), (-7, 5)]
DONE = [(0, 9), (7, 9), (1, 1000), (9, 1000), (10, 1000), (999, 1000), (1000, 1000), (5, 0), (12, 10)]


def held_until_close() -> dict:
    """Under exam_reveal "close": an exam result whose week's bar is not final yet, its tracks sent as null."""
    return changed(evaluating(), ("last_result", "tracks"), dict.fromkeys(CARD.tracks))


def v1_body() -> dict:
    return {"v": 1, "hotkey": ALICE, "ts": TS, "round": 20797, "state": "idle", "version": "0.2.4"}


def build() -> dict:
    def signed(name, body):
        data = status.message(body)
        return {"name": name, "signer_is_hotkey": body["signer"] == body["hotkey"], "body": body,
                "canonical": data.decode("ascii")[len(status.PREFIX_V2):], "message_hex": data.hex(),
                "message_sha256": hashlib.sha256(data).hexdigest()}
    return {
        "format": "invoera-status-v2",
        "about": "Test vectors for the version 2 status heartbeat (invoera/status.py). The keys are the public "
                 "development keys: Alice the validator's hotkey, Bob a status key of its own, Charlie and Dave "
                 "miners. The signature is sr25519 by body.signer over the bytes message_hex. netuid 255 is a "
                 "placeholder.",
        "prefix": status.PREFIX_V2,
        "card": {k: v for k, v in dataclasses.asdict(CARD).items() if k != "exam_reveal"} | {"tracks": list(CARD.tracks)},
        "window_weeks": status.WINDOW_WEEKS,
        "held_until_close": held_until_close(),
        "messages": [signed("signer is the hotkey", evaluating()),
                     signed("a status key signs for the hotkey", idle_by_a_status_key())],
        "track_value": [{"skill_micro": s, "decimals": d, "value": status.track_value(s, d)} for s, d in TRACK_VALUES],
        "done_permille": [{"done": d, "total": t, "value": status.done_permille(d, t)} for d, t in DONE],
        "refused_400": [{"why": why, "needs_card": needs, "body": make()} for why, make, needs in REFUSED],
        "refused_by_the_service": [{"why": why, "status": code, "conflict": None if kind is None else
                                    {"code": kind, "round": week}, "body": make()}
                                   for why, make, code, kind, week in API_ONLY],
        "conflict_replies": [{"reply": reply, "acted_on": found} for reply, found in REPLIES],
        "version_1_still_valid": v1_body(),
    }


def test_the_vectors_file_is_what_the_code_makes():
    assert json.loads(VECTORS.read_text(encoding="utf-8")) == json.loads(json.dumps(build()))
    assert VECTORS.read_bytes().isascii()


def test_each_message_vector_is_the_prefix_and_the_ascii_canonical_body():
    v = build()
    for case in v["messages"]:
        body = case["body"]
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        assert case["canonical"] == text and status.message(body) == (status.PREFIX_V2 + text).encode("ascii")
        assert bytes.fromhex(case["message_hex"]) == status.message(body)
        assert case["message_sha256"] == hashlib.sha256(status.message(body)).hexdigest()
        assert status.check_v2(body, CARD) and status.check_v2(body) and not status.check(body)
        assert status.signable(body, body["hotkey"], body["signer"])
        other = BOB if body["signer"] == ALICE else ALICE
        assert not status.signable(body, body["hotkey"], other) and not status.signable(body, CHARLIE, body["signer"])
    assert [c["signer_is_hotkey"] for c in v["messages"]] == [True, False]
    assert {c["message_sha256"] for c in v["messages"]} == {
        hashlib.sha256(status.message(b)).hexdigest() for b in (evaluating(), idle_by_a_status_key())}


def test_track_values_round_half_to_even_and_stop_at_the_floor():
    found = {(s, d): status.track_value(s, d) for s, d in TRACK_VALUES}
    assert found[(123_456, 3)] == 123 and found[(123_500, 3)] == 124 and found[(122_500, 3)] == 122
    assert found[(-1_500, 3)] == -2 and found[(-2_500, 3)] == -2 and found[(1_000_000, 3)] == 1000
    assert found[(-999_999_999, 3)] == -1_000_000 and found[(-1_000_000_000, 3)] == -1_000_000
    assert found[(-2_000_000_000, 2)] == -100_000 and found[(500_000, 0)] == 0 and found[(-500_000, 0)] == 0
    assert found[(-1_500_000, 0)] == -2 and found[(123_456, 6)] == 123_456 and found[(-7, 5)] == -1
    for skill, decimals in ((1.5, 3), (True, 3), (1, 7), (1, -1), (1, True)):
        with pytest.raises(ValueError):
            status.track_value(skill, decimals)


def test_done_permille_moves_in_steps_of_ten():
    assert [status.done_permille(d, t) for d, t in DONE] == [0, 770, 0, 0, 10, 990, 1000, 0, 1000]
    assert all(status.done_permille(d, 9) % 10 == 0 for d in range(10))


@pytest.mark.parametrize("why,make,needs_card", REFUSED, ids=[r[0] for r in REFUSED])
def test_each_refused_shape_is_refused(why, make, needs_card):
    body = make()
    assert not status.check_v2(body, CARD)
    assert status.check_v2(body) is needs_card                 # without the card, only the card's own rules pass
    assert status.signable(body, ALICE, body.get("signer")) is needs_card   # the signer holds no card


def test_floats_and_booleans_are_never_integers():
    for path, value in ((("v",), 2.0), (("ts",), float(TS)), (("decimals",), True), (("round",), float(WEEK)),
                        (("job", "done_permille"), 770.0), (("last_result", "tracks", "T1"), 124.0),
                        (("last_result", "tracks", "T1"), True), (("job", "event"), False)):
        assert not status.check_v2(changed(evaluating(), path, value), CARD), path
    assert not status.check_v2({**evaluating(), "v": True}) and not status.check_v2("{}") and not status.check_v2([])


@pytest.mark.parametrize("why,make,code,kind,week", API_ONLY, ids=[r[0] for r in API_ONLY])
def test_what_only_the_service_can_refuse_passes_the_validators_own_check(why, make, code, kind, week):
    body = make()
    assert status.check_v2(body, None if code == 400 else CARD)


def test_a_version_1_body_is_still_a_version_1_heartbeat():
    body = v1_body()
    assert status.check(body) and not status.check_v2(body) and status.signable(body, ALICE)
    assert status.message(body).startswith(b"invoera-status-v1:") and not status.signable(body, ALICE, BOB)
    assert not status.check({**body, "v": 2}) and not status.signable({**evaluating(), "v": 1}, ALICE)


def test_the_validator_acts_on_the_three_409_codes_only():
    for reply, found in REPLIES:
        assert status.conflict(json.dumps(reply).encode()) == (None if found is None else tuple(found))
    for junk in (b"", b"not json", b"\xff\xfe", b"{" * 5000, json.dumps({"code": "round-window", "round": 1,
                                                                          "error": "x" * 5000}).encode()):
        assert status.conflict(junk) is None


def test_the_card_comes_from_the_world_contract_once_it_names_the_subnet_and_the_decimals():
    world = contract.load_world()
    assert world.netuid is None and world.public_score_decimals is None
    with pytest.raises(ValueError, match="netuid"):
        status.card(world)
    with pytest.raises(ValueError, match="netuid"):
        status.card(dataclasses.replace(world, netuid=255))
    assert status.card(dataclasses.replace(world, netuid=255, public_score_decimals=3)) == CARD
    with pytest.raises(ValueError, match="cannot be sent"):
        status.card(dataclasses.replace(world, netuid=255, public_score_decimals=3, network="Fin ney"))
    for bad in (dataclasses.replace(CARD, tracks=()), dataclasses.replace(CARD, tracks=("T1", "T1")),
                dataclasses.replace(CARD, tracks=("T9",)), dataclasses.replace(CARD, decimals=7)):
        assert not status.check_v2(evaluating(), bad)


def test_the_version_is_0_3_0():
    assert __version__ == "0.3.0" and VERSION_KEY == 300


class Clock:
    def __init__(self, t: int = TS):
        self.t = t

    def __call__(self) -> int:
        return self.t


def test_a_week_status_says_what_runs_and_how_the_last_run_ended():
    clock = Clock()
    now = status.WeekStatus(CARD, BOB, clock)
    now.set(round_index=WEEK)
    body = now.body(ALICE, "0.3.0", clock())
    assert now.valid(body) and body["signer"] == BOB and body["hotkey"] == ALICE and set(body) == status.V2_REQUIRED
    now.begin("baseline", None, 40)
    clock.t += 100
    now.advance(10)
    body = now.body(ALICE, "0.3.0", clock())
    assert now.valid(body) and body["job"]["done_permille"] == 250 and body["job"]["eta_at"] == TS + 400
    assert "pack" not in body["job"] and body["state"] == "evaluating"
    now.end("exam", None, True, True)
    body = now.body(ALICE, "0.3.0", clock())
    assert now.valid(body) and body["last_result"]["kind"] == "baseline" and "tracks" not in body["last_result"]
    now.begin("exam", CHARLIE, 9, (PACK, 4_200_000, 3))
    now.advance(7)
    body = now.body(ALICE, "0.3.0", clock())
    assert now.valid(body) and body["job"]["done_permille"] == 770 and body["job"]["pack"] == PACK
    assert body["job"]["eta_at"] == TS + 100 + 22     # the baseline's pace, 2.5 s a case, for 9 cases
    clock.t += 50
    now.end("exam", {"T1": 123_500, "T2": -1_500, "T4": -5_000_000_000, "T9": 1}, True, True, week=WEEK)
    last = now.body(ALICE, "0.3.0", clock())["last_result"]
    assert last["tracks"] == {"T1": 124, "T2": -2, "T3": None, "T4": -1_000_000}
    assert (last["pack"], last["committed_block"], last["event"], last["miner"]) == (PACK, 4_200_000, 3, CHARLIE)
    now.begin("confirm", CHARLIE, 5, (PACK, 4_200_000, 3))
    assert now.state == "confirming" and now.valid(now.body(ALICE, "0.3.0", clock()))
    now.end("confirm", {"T1": 0}, True, True)
    assert now.body(ALICE, "0.3.0", clock())["last_result"] == last        # a confirmation's result is never sent
    now.refused(DAVE, "copy", (PACK[::-1], 4_200_100, 1), "exam", original=CHARLIE, week=WEEK)
    body = now.body(ALICE, "0.3.0", clock())
    assert now.valid(body) and body["last_result"]["copy_of"] == CHARLIE
    assert body["last_result"]["tracks"] == dict.fromkeys(CARD.tracks)
    with pytest.raises(ValueError):
        now.begin("baseline", None, 4, (PACK, 1, 0))
    with pytest.raises(ValueError):
        now.begin("exam", CHARLIE, 4)
    for miner, pack in ((None, None), (CHARLIE, None), ("validator", (PACK, 1, 0)), (CHARLIE, (PACK.upper(), 1, 0)),
                        (CHARLIE, [PACK, 1, 0]), (CHARLIE, (PACK, -1, 0)), (CHARLIE, (PACK, 1, 1 << 21))):
        with pytest.raises(ValueError):
            now.begin("exam", miner, 4, pack)
        with pytest.raises(ValueError):
            now.refused(miner, "copy", pack, "exam", week=WEEK)
    with pytest.raises(ValueError):
        now.refused(DAVE, "late", (PACK, 1, 0), "exam", week=WEEK)
    with pytest.raises(ValueError):
        now.refused(DAVE, "copy", (PACK, 1, 0), "Exam set", week=WEEK)
    now.begin("exam", CHARLIE, 4, (PACK, 1, 0))
    for label, skills in (("Exam", None), ("", None), ("x" * 33, None), ("exam", {"T1": 0.5}), ("exam", [1])):
        with pytest.raises(ValueError):
            now.end(label, skills, True, True, week=WEEK)
        assert now.job is not None and now.state == "evaluating"      # nothing changed
    with pytest.raises(ValueError):
        now.refused(DAVE, "copy", (PACK, 1, 0), "exam", original="validator", week=WEEK)
    with pytest.raises(ValueError):
        status.WeekStatus(CARD, "validator")
    for bad in (dataclasses.replace(CARD, decimals=9), dataclasses.replace(CARD, tracks=("T1", "T1")), None):
        with pytest.raises(ValueError):
            status.WeekStatus(bad, BOB)


def test_a_refused_settled_week_is_left_out_from_then_on():
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.settle(WEEK - 1, RECORD, SCORES)
    assert now.body(ALICE, "0.3.0", TS)["settled"]["round"] == WEEK - 1
    now.drop_settled(WEEK - 2)                       # another week: nothing changes
    assert "settled" in now.body(ALICE, "0.3.0", TS)
    now.drop_settled(WEEK - 1)
    assert "settled" not in now.body(ALICE, "0.3.0", TS)
    now.settle(WEEK - 1, RECORD, SCORES)             # the same week again: still left out
    assert "settled" not in now.body(ALICE, "0.3.0", TS)
    now.settle(WEEK, RECORD, SCORES)                 # the next week is sent
    assert now.body(ALICE, "0.3.0", TS)["settled"]["round"] == WEEK
    for week, record, scores in ((-1, RECORD, SCORES), (True, RECORD, SCORES), (WEEK, RECORD.upper(), SCORES),
                                 (WEEK, RECORD, SCORES[:-1]), (WEEK, None, SCORES)):
        with pytest.raises(ValueError):
            now.settle(week, record, scores)


class Refusing:
    """Stands in for the status service: refuses with `code` and `reply` while `refuse(body)` holds."""

    def __init__(self, code: int, reply: bytes, refuse):
        self.code, self.reply, self.refuse, self.taken, self.refused = code, reply, refuse, [], []

    def __call__(self, url, data):
        body = json.loads(data)
        if self.refuse(body):
            self.refused.append(body)
            raise urllib.error.HTTPError(url, self.code, "refused", {}, io.BytesIO(self.reply))
        self.taken.append(body)


def beat_with(service, now) -> status.Heartbeat:
    return status.Heartbeat("https://status.example/v2/heartbeat", now, ALICE, "0.3.0", lambda body: "0x" + "ab" * 64,
                            Clock(), service)


def test_after_a_settled_reported_409_the_next_heartbeat_has_no_settled_and_is_taken(caplog):
    caplog.set_level(logging.INFO, logger="invoera.status")
    reply = json.dumps({"error": "settled hashes for this week already reported", "code": "settled-reported",
                        "round": WEEK - 1}).encode()
    service = Refusing(409, reply, lambda body: "settled" in body)
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    now.settle(WEEK - 1, RECORD, SCORES)
    beat = beat_with(service, now)
    assert not beat.send() and len(service.refused) == 1 and "no longer sent" in caplog.text
    assert [r.levelname for r in caplog.records if "no longer sent" in r.message] == ["CRITICAL"]
    assert beat.send() and "settled" not in service.taken[0] and service.taken[0]["signature"] == "0x" + "ab" * 64
    assert status.check_v2({k: v for k, v in service.taken[0].items() if k != "signature"}, CARD)


@pytest.mark.parametrize("reply", [
    {"error": "x", "code": "settled-reported", "round": WEEK - 2},     # another week than the one it holds
    {"error": "x", "code": "round-window", "round": WEEK - 1},         # the window's code: settled is not the cause
    {"error": "ts is more than 120 s from the API's clock"},
    "not json"])
def test_any_other_409_leaves_the_settled_week_in(reply, caplog):
    data = reply.encode() if isinstance(reply, str) else json.dumps(reply).encode()
    service = Refusing(409, data, lambda body: True)
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.settle(WEEK - 1, RECORD, SCORES)
    beat = beat_with(service, now)
    assert not beat.send() and not beat.send()
    assert all("settled" in body for body in service.refused) and beat.failing
    assert caplog.text.count("a status heartbeat failed") == 1 and "answered 409" in caplog.text


def test_a_settled_reported_code_under_another_status_is_not_acted_on():
    reply = json.dumps({"error": "x", "code": "settled-reported", "round": WEEK - 1}).encode()
    for code in (400, 401, 403, 503):
        service = Refusing(code, reply, lambda body: True)
        now = status.WeekStatus(CARD, ALICE, Clock())
        now.settle(WEEK - 1, RECORD, SCORES)
        assert not beat_with(service, now).send() and now.settled is not None


def test_a_heartbeat_body_that_is_not_valid_is_never_signed():
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.settled = {"round": WEEK, "record_sha256": "x", "scores_sha256": SCORES}
    beat = status.Heartbeat("https://status.example/hb", now, ALICE, "0.3.0", lambda body: pytest.fail("signed"),
                            Clock(), lambda url, data: pytest.fail("sent"))
    assert not beat.send()


def test_the_signer_signs_a_version_2_heartbeat_for_its_hotkey_by_the_key_it_names(tmp_path):
    chain = FakeChain(tmp_path / "chain.json", hotkey=ALICE)
    body = evaluating()
    assert chain.status_signer == ALICE
    assert signer.handle(chain, {"op": "status", "body": body}) == {
        "ok": True, "result": "0x" + hashlib.sha512(status.message(body)).hexdigest()}
    for wrong in (idle_by_a_status_key(), {**body, "hotkey": BOB}, {**body, "signer": BOB},
                  changed(body, ("job", "done_permille"), 775)):
        assert signer.handle(chain, {"op": "status", "body": wrong})["ok"] is False
        with pytest.raises(ValueError):
            chain.sign_status(wrong)
    chain.data["status_signer"] = BOB              # a status key of its own
    body = idle_by_a_status_key()
    assert signer.handle(chain, {"op": "status", "body": body})["result"] == \
        "0x" + hashlib.sha512(status.message(body)).hexdigest()
    for wrong in (evaluating(), {**body, "signer": CHARLIE}, {**body, "hotkey": CHARLIE}):
        assert signer.handle(chain, {"op": "status", "body": wrong})["ok"] is False


def test_a_signer_without_a_status_key_of_its_own_signs_as_the_hotkey():
    class Plain:                                     # a chain that names no status_signer
        hotkey = ALICE

        def sign_status(self, body):
            return "0x" + "11" * 64
    assert signer.handle(Plain(), {"op": "status", "body": evaluating()})["ok"] is True
    assert signer.handle(Plain(), {"op": "status", "body": idle_by_a_status_key()})["ok"] is False


def test_a_wallet_signs_a_version_2_heartbeat_only_when_the_hotkey_is_its_signer():
    chain = object.__new__(BittensorChain)          # skips opening a wallet
    signed = []
    chain.hotkey, chain.netuid, chain.network_name = ALICE, 255, "finney"
    chain.wallet = SimpleNamespace(hotkey=SimpleNamespace(sign=lambda data: signed.append(data) or b"\x01" * 64))
    body = evaluating()
    assert chain.status_signer == ALICE
    assert chain.sign_status(body) == "0x" + "01" * 64 and signed == [status.message(body)]
    for wrong in (idle_by_a_status_key(),            # a status key of its own is not served by this release
                  {**body, "netuid": 254}, {**body, "network": "test"}):
        with pytest.raises(ValueError):
            chain.sign_status(wrong)
    assert len(signed) == 1


def test_a_heartbeat_thread_and_the_week_status_share_one_lock():
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    stop, bodies = threading.Event(), []

    def read():
        while not stop.is_set():
            bodies.append(now.body(ALICE, "0.3.0", TS))
    reader = threading.Thread(target=read)
    reader.start()
    try:
        for i in range(200):
            now.begin("exam", CHARLIE, 10, (PACK, 4_200_000, i))
            now.advance(3)
            now.end("exam", {"T1": i}, True, True, week=WEEK)
    finally:
        stop.set()
        reader.join(10)
    assert bodies and all(status.check_v2(b, CARD) for b in bodies)


# --- exam_reveal, the window, the signer's subnet, a strict 409 reader ----------------------------------------------

CLOSE = dataclasses.replace(CARD, exam_reveal="close")


def test_the_card_carries_exam_reveal_and_refuses_any_other_value():
    world = dataclasses.replace(contract.load_world(), netuid=255, public_score_decimals=3)
    assert status.card(world).exam_reveal == world.exam_reveal == "scored"
    assert status.card(dataclasses.replace(world, exam_reveal="close")) == CLOSE
    with pytest.raises(ValueError, match="cannot be sent"):
        status.card(dataclasses.replace(world, exam_reveal="later"))
    with pytest.raises(ValueError):
        status.WeekStatus(dataclasses.replace(CARD, exam_reveal="Close"), ALICE)


def test_under_close_an_exams_tracks_are_held_until_its_weeks_bar_is_final():
    clock = Clock()
    now = status.WeekStatus(CLOSE, ALICE, clock)
    now.set(round_index=WEEK)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 3))
    now.end("exam", {"T1": 123_500, "T2": -1_500}, True, True, week=WEEK)
    body = now.body(ALICE, "0.3.0", TS)
    assert body["last_result"]["tracks"] == dict.fromkeys(CARD.tracks) and now.valid(body)
    now.bar_final(WEEK - 1)                                   # an earlier week: still held
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T1"] is None
    now.changed.clear()
    now.bar_final(WEEK)
    assert now.changed.is_set()
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"] == {"T1": 124, "T2": -2, "T3": None, "T4": None}
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 4))       # a run of a week already final: sent at once
    now.end("exam", {"T3": 7_000}, True, True, week=WEEK)
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T3"] == 7
    now.set(round_index=WEEK + 1)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 5))
    now.end("exam", {"T1": 1_000}, True, True, week=WEEK + 1)
    now.begin("baseline", None, 4)                            # a later run replaces the held result
    now.end("exam", None, True, True)
    now.settle(WEEK + 1, RECORD, SCORES)                      # a settle makes the bar final too
    last = now.body(ALICE, "0.3.0", TS)["last_result"]
    assert last["kind"] == "baseline" and "tracks" not in last
    now.set(round_index=WEEK + 2)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 6))
    now.end("exam", {"T1": 2_000}, True, True, week=WEEK + 2)
    now.settle(WEEK + 2, RECORD, SCORES)
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T1"] == 2
    now.set(round_index=WEEK + 3)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 7))
    now.end("exam", {"T1": 3_000}, True, True, week=WEEK + 3)
    now.refused(DAVE, "copy", (PACK[::-1], 4_200_100, 1), "exam", original=CHARLIE, week=WEEK + 3)   # replaces the held result
    now.bar_final(WEEK + 3)
    last = now.body(ALICE, "0.3.0", TS)["last_result"]
    assert last["refused"] == "copy" and last["tracks"] == dict.fromkeys(CARD.tracks)
    with pytest.raises(ValueError):
        now.bar_final(-1)


def test_under_scored_an_exams_tracks_are_sent_at_once():
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 3))
    now.end("exam", {"T1": 123_500}, True, True, week=WEEK)
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T1"] == 124


def window_service():
    """The status service's window rule (vectors "refused_by_the_service"): a round, last_result round or settled
    round older than the open week minus K is refused with 409 round-window."""
    def refuse(body):
        oldest = WEEK - status.WINDOW_WEEKS
        return any(part is not None and part["round"] < oldest
                   for part in (body.get("last_result"), body.get("settled")))
    return Refusing(409, json.dumps({"error": "round must be in the window", "code": "round-window",
                                     "round": WEEK - 3}).encode(), refuse)


def test_a_validator_with_no_run_for_three_weeks_still_sends_a_heartbeat_that_is_taken():
    clock = Clock()
    now = status.WeekStatus(CARD, ALICE, clock)
    now.set(round_index=WEEK - 3)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 3))
    now.end("exam", {"T1": 0}, True, True, week=WEEK - 3)
    now.settle(WEEK - 4, RECORD, SCORES)
    now.set(round_index=WEEK)                                # three quiet weeks
    stale = {**now.body(ALICE, "0.3.0", TS), "last_result": now.last, "settled": now.settled}
    service = window_service()
    assert service.refuse(stale)                             # what was sent before: refused for good
    beat = beat_with(service, now)
    assert beat.send() and beat.send() and not service.refused
    assert "last_result" not in service.taken[0] and "settled" not in service.taken[0]
    assert now.last is not None and now.settled is not None  # kept, only not sent
    now.set(round_index=WEEK - 1)                            # K = 2: a result of week W-3 is sent in week W-1
    body = now.body(ALICE, "0.3.0", TS)
    assert body["last_result"]["round"] == WEEK - 3 and "settled" not in body
    now.set(round_index=WEEK - 2)
    assert now.body(ALICE, "0.3.0", TS)["settled"]["round"] == WEEK - 4


def test_the_signer_refuses_a_body_for_another_subnet(tmp_path):
    chain = FakeChain(tmp_path / "chain.json", hotkey=ALICE)
    chain.data.update(netuid=255, network="finney")
    body = evaluating()
    assert signer.handle(chain, {"op": "status", "body": body})["ok"] is True
    for wrong in ({**body, "netuid": 254}, {**body, "network": "test"}):
        assert signer.handle(chain, {"op": "status", "body": wrong})["ok"] is False
    assert signer.handle(chain, {"op": "status", "body": v1_body()})["ok"] is True   # version 1 names no subnet


def test_the_signer_checks_the_subnet_whatever_its_chain_checks():
    class Plain:                                     # a chain whose own signing checks nothing
        hotkey, netuid, network_name = ALICE, 255, "finney"

        def sign_status(self, body):
            return "0x" + "11" * 64
    body = evaluating()
    assert signer.handle(Plain(), {"op": "status", "body": body})["ok"] is True
    for wrong in ({**body, "netuid": 254}, {**body, "network": "test"}):
        assert signer.handle(Plain(), {"op": "status", "body": wrong})["ok"] is False


def test_a_409_reply_with_a_repeated_key_is_not_acted_on():
    for text in (b'{"code":"settled-reported","round":3,"code":"round-window","error":"x"}',
                 b'{"code":"settled-reported","round":3,"round":3,"error":"x"}'):
        assert status.conflict(text) is None
    assert status.conflict(b'{"code":"settled-reported","round":3,"error":"x"}') == ("settled-reported", 3)



# --- a result's week, and the 409 result-week -------------------------------------------------------------------------

def test_a_pack_of_the_week_before_scored_after_the_week_opens_is_labelled_with_its_own_week():
    """An exam result's round is its pack's week (the week of committed_block), never the week under way."""
    now = status.WeekStatus(CLOSE, ALICE, Clock())
    now.set(round_index=WEEK)                                  # week W is open
    now.begin("exam", CHARLIE, 4, (PACK, 4_199_000, 3))         # a pack paid in week W - 1
    now.end("exam", {"T1": 123_500}, True, True, week=WEEK - 1)
    body = now.body(ALICE, "0.3.0", TS)
    assert now.valid(body) and body["round"] == WEEK and body["last_result"]["round"] == WEEK - 1
    assert body["last_result"]["tracks"]["T1"] is None          # held: week W - 1's bar is not final yet
    now.bar_final(WEEK - 1)                                     # its own week's bar, not week W's, releases it
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T1"] == 124
    now.begin("exam", CHARLIE, 4, (PACK, 4_199_000, 4))         # week W - 1's bar is final: sent at once
    now.end("exam", {"T1": 7_000}, True, True, week=WEEK - 1)
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["tracks"]["T1"] == 7
    now.refused(DAVE, "failed", (PACK[::-1], 4_199_500, 0), "exam", week=WEEK - 1)
    assert now.body(ALICE, "0.3.0", TS)["last_result"]["round"] == WEEK - 1
    for week in (None, WEEK - 1):                               # a baseline names no pack: the week under way
        now.begin("baseline", None, 4)
        now.end("exam", None, True, True, week=week)
        assert now.body(ALICE, "0.3.0", TS)["last_result"]["round"] == WEEK


def test_an_exam_result_must_name_its_packs_week():
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 3))
    for week in (None, -1, True, 1.0, 10 ** 6 + 1, str(WEEK)):
        with pytest.raises(ValueError):
            now.end("exam", {"T1": 0}, True, True, week=week)
        assert now.job is not None and now.last is None          # nothing changed
    with pytest.raises(TypeError):
        now.refused(DAVE, "copy", (PACK, 1, 0), "exam", original=CHARLIE)
    for week in (-1, True, None):
        with pytest.raises(ValueError):
            now.refused(DAVE, "copy", (PACK, 1, 0), "exam", week=week)
    now.begin("confirm", CHARLIE, 4, (PACK, 4_200_000, 3))      # a confirmation's result is never sent: no week
    now.end("confirm", {"T1": 0}, True, True)
    assert now.last is None and now.job is None


def labelled_wrong() -> status.WeekStatus:
    """Week W open, its settled week W - 1 kept, and an exam result labelled W - 1 whose pack the service puts in W."""
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    now.settle(WEEK - 1, RECORD, SCORES)
    now.begin("exam", CHARLIE, 4, (PACK, 4_199_000, 0))
    now.end("exam", {"T1": 0}, True, True, week=WEEK - 1)
    return now


def result_week_service(week=WEEK - 1):
    """The status service's result rule: a last_result labelled `week` is refused, 409 result-week naming it."""
    return Refusing(409, json.dumps({"error": "last_result.round is not the week of its pack's block",
                                     "code": "result-week", "round": week}).encode(),
                    lambda body: (body.get("last_result") or {}).get("round") == WEEK - 1)


def test_after_a_result_week_409_the_result_is_dropped_and_the_next_heartbeat_is_taken(caplog):
    caplog.set_level(logging.INFO, logger="invoera.status")
    now, service = labelled_wrong(), result_week_service()
    beat = beat_with(service, now)
    now.changed.clear()
    assert not beat.send() and len(service.refused) == 1 and now.last is None and now.changed.is_set()
    assert [r.levelname for r in caplog.records if "no longer sent" in r.message] == ["ERROR"] and not beat.failing
    assert beat.send() and "last_result" not in service.taken[0]
    assert service.taken[0]["settled"]["round"] == WEEK - 1      # only the result is dropped
    now.begin("exam", CHARLIE, 4, (PACK, 4_200_000, 1))         # the next result is sent as usual
    now.end("exam", {"T1": 0}, True, True, week=WEEK)
    assert beat.send() and service.taken[-1]["last_result"]["round"] == WEEK


@pytest.mark.parametrize("case", ["another round", "another status", "a newer result", "version 1"])
def test_a_result_week_409_drops_only_the_result_it_names(case, caplog):
    now = labelled_wrong()
    service = result_week_service(WEEK - 2 if case == "another round" else WEEK - 1)
    if case == "another status":
        service.code = 400
    if case == "a newer result":                               # replaced between the body and the reply
        sent = service.refuse

        def refuse(body):
            if sent(body):
                now.end("exam", {"T1": 0}, True, True, week=WEEK - 1)
                return True
            return False
        now.begin("exam", CHARLIE, 4, (PACK, 4_199_000, 9))
        service.refuse = refuse
    if case == "version 1":
        old = status.Status(Clock())
        old.set(round_index=WEEK - 1)
        old.begin("exam", CHARLIE, 4, pack=(4_199_000, 0))
        old.end(0.5, True, True)
        service.refuse = lambda body: True
        beat = status.Heartbeat("https://status.example/hb", old, ALICE, "0.3.0", lambda body: "0x" + "ab" * 64,
                                Clock(), service)
        assert not beat.send() and old.last is not None and beat.failing
        return
    beat = beat_with(service, now)
    assert not beat.send() and now.last is not None and beat.failing and "answered" in caplog.text



def test_a_result_whose_block_the_service_has_not_reached_is_kept_and_sent_again():
    """503, not 409 result-week: the result is early, not wrong. It stays, and the next heartbeat carries it."""
    now = status.WeekStatus(CARD, ALICE, Clock())
    now.set(round_index=WEEK)
    now.begin("exam", CHARLIE, 4, (PACK, 9_999_999, 0))
    now.end("exam", {"T1": 0}, True, True, week=WEEK)
    head = {"block": 9_999_998}
    service = Refusing(503, json.dumps({"error": "the chain cannot be read, so the week of the result's block is "
                                                 "not known"}).encode(),
                       lambda body: body["last_result"]["committed_block"] > head["block"])
    beat = beat_with(service, now)
    assert not beat.send() and now.last is not None and beat.failing
    head["block"] = 10_000_000                                 # the service has caught up
    assert beat.send() and service.taken[0]["last_result"] == service.refused[0]["last_result"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        VECTORS.write_text(json.dumps(build(), indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
