"""A settled week's weight row (invoera/weekweights.py): built from the shares at every setting, and set on a chain."""
from __future__ import annotations

import hashlib
import json
import random
import threading
from fractions import Fraction
from pathlib import Path

import pytest

from invoera import VERSION_KEY, signer, weekweights
from invoera.chain import FakeChain, Gate, Neuron, Sent
from invoera.pay import Provider
from invoera.weekrecord import canonical
from invoera.weekweights import (BALANCE_ROWS, EXISTENTIAL_RAO, RowError, failed_row, fee_bound, refusal, row_bytes,
                                 set_row, set_week_row, week_row)
from tests.test_pay import make_key

OWNER, A, B, C, BASE, BASE2, PROV = (make_key(i) for i in (1, 2, 3, 4, 5, 6, 7))
COLD = {k: make_key(100 + i) for i, k in enumerate((A, B, C, PROV))}
OWNER_CK, BASE_CK, PROV_CK = make_key(200), make_key(201), COLD[PROV]
BASE_MINER = (BASE_CK, BASE)


def slots(**changes):
    """The uid map now: uid 0 the owner, 1 A, 2 B, 3 C, 4 the base-model miner's named hotkey, 5 a second hotkey on
    its coldkey, 6 a provider. `changes`: name -> None (no uid) or a new coldkey."""
    rows = [[0, OWNER, OWNER_CK], [1, A, COLD[A]], [2, B, COLD[B]], [3, C, COLD[C]], [4, BASE, BASE_CK],
            [5, BASE2, BASE_CK], [6, PROV, PROV_CK]]
    names = {"owner": OWNER, "a": A, "b": B, "c": C, "base": BASE, "base2": BASE2, "prov": PROV}
    for name, coldkey in changes.items():
        key = names[name]
        rows = [r for r in rows if r[1] != key] + ([] if coldkey is None else [[r[0], key, coldkey]
                                                                              for r in rows if r[1] == key])
    return sorted(rows)


def row(shares, providers=(), no_base_uid=None, **changes):
    return week_row(shares, slots(**changes), OWNER_CK, BASE_MINER, providers, no_base_uid)


# --- the row, by hand ---------------------------------------------------------------------------------------------

def test_the_row_by_hand_when_the_base_model_miner_holds_the_largest_share():
    """A 3/10, B 1/5, the base-model miner 1/2. N = min(65535 / (3/10), 65535 / (1/5), (65535 - 2) / (1/2)) =
    131066: A floor(39319.8) = 39319, B floor(26213.2) = 26213, the base-model miner 65535. Sum 131067."""
    r = row({A: "3/10", B: "1/5"})
    assert r.row == {1: 39319, 2: 26213, 4: 65535} and r.base_uid == 4 and r.base_paid and r.moved == {}
    assert r.sha256 == hashlib.sha256(canonical([[1, 39319], [2, 26213], [4, 65535]])).hexdigest()
    assert row_bytes(r.row) == canonical([[1, 39319], [2, 26213], [4, 65535]])


def test_the_row_by_hand_when_a_miner_holds_the_largest_share():
    """A 7/10, the base-model miner 3/10: N = 65535 / (7/10) = 93621.43, A 65535, the base-model miner
    ceil(93621.43 - 65535) = 28087, every remainder."""
    assert row({A: "7/10"}).row == {1: 65535, 4: 28087}


def test_every_row_keeps_the_three_properties():
    """The largest value is exactly 65535; no uid but the base-model miner's is above its share of the row's sum; the
    base-model miner gets every remainder, less than one unit per uid."""
    rng = random.Random(7)
    for _ in range(300):
        k = rng.randint(1, 4)
        parts = [rng.randint(0, 10 ** 6) for _ in range(k + 1)]
        total = sum(parts) or 1
        given = {key: Fraction(p, total) for key, p in zip((A, B, C, PROV), parts[:k]) if p}
        r = week_row({h: f"{s.numerator}/{s.denominator}" for h, s in given.items()}, slots(), OWNER_CK, BASE_MINER)
        assert max(r.row.values()) == 65535
        weight = sum(r.row.values())
        uid = {A: 1, B: 2, C: 3, PROV: 6}
        for h, s in given.items():
            assert r.row.get(uid[h], 0) <= s * weight
        base = 1 - sum(given.values(), Fraction(0))
        assert base * weight <= r.row.get(4, 0) < base * weight + len(given) + 1


# --- the zero rule at every setting --------------------------------------------------------------------------------

def test_hotkey_moved_under_owner_coldkey_after_settle_is_zeroed_at_next_weight_setting():
    before, after = row({A: "3/10", B: "1/5"}), row({A: "3/10", B: "1/5"}, a=OWNER_CK)
    assert 1 in before.row and 1 not in after.row
    assert after.moved == {"coldkey": [A]} and after.row == row({B: "1/5"}).row


def test_a_second_hotkey_on_the_base_coldkey_is_zeroed_and_the_named_ones_share_is_the_base_part():
    r = row({A: "1/5", BASE2: "1/10", BASE: "1/10"}, a=BASE_CK)
    assert r.moved == {"coldkey": [A, BASE2]} and set(r.row) == {4} and r.row == {4: 65535}


def test_a_hotkey_with_no_uid_now_gives_its_share_to_the_base_model_miner():
    r = row({A: "3/10", B: "1/5"}, a=None)
    assert r.moved == {"no-uid": [A]} and r.row == row({B: "1/5"}).row


def test_a_provider_is_paid_only_while_the_chain_shows_its_listed_keys():
    listed = (Provider(PROV, PROV_CK, frozenset()),)
    paid = row({PROV: "1/5"}, listed)
    assert paid.moved == {} and paid.row == {4: 65535, 6: 16383}               # N = (65535 - 1) / (4/5) = 81917
    moved = row({PROV: "1/5"}, listed, prov=COLD[C])
    assert moved.moved == {"provider-key": [PROV]} and moved.row == {4: 65535}


def test_a_failed_week_sets_an_explicit_all_to_base_row():
    assert failed_row(slots(), OWNER_CK, BASE_MINER).row == {4: 65535}
    assert failed_row(slots(base=None), OWNER_CK, BASE_MINER, no_base_uid=0).row == {0: 65535}


@pytest.mark.parametrize("changes", [{"base": None}, {"base": COLD[A]}])
def test_a_base_model_miner_that_cannot_be_paid_needs_the_callers_uid_for_its_part(changes):
    with pytest.raises(RowError) as e:
        row({A: "3/10"}, **changes)
    assert e.value.code == "no-base"
    r = row({A: "3/10"}, no_base_uid=0, **changes)
    assert r.row == {0: 65535, 1: 28086} and r.base_uid == 0 and not r.base_paid   # N = 65534 / (7/10) = 93620


def test_a_base_coldkey_that_is_the_owners_cannot_be_paid():
    with pytest.raises(RowError, match="no uid is given"):
        week_row({}, slots(), BASE_CK, BASE_MINER)


@pytest.mark.parametrize("uid", [99, "0", None])
def test_the_uid_for_the_base_part_must_be_a_uid_of_the_map_with_no_share(uid):
    with pytest.raises(RowError) as e:
        row({A: "3/10"}, no_base_uid=uid, base=None)
    assert e.value.code == "no-base"
    with pytest.raises(RowError, match="holds a share"):
        row({A: "3/10"}, no_base_uid=1, base=None)


def test_a_share_that_rounds_to_zero_is_left_out_of_the_row():
    r = row({A: "1/1000000", B: "1/2"})
    assert 1 not in r.row and r.row[2] == 65535


@pytest.mark.parametrize("shares", [
    {A: "2/10"}, {A: "0/1"}, {A: "3/2"}, {A: "1/2", B: "2/3"}, {A: "0.3"}, {A: Fraction(1, 3)}, {"alice": "1/3"},
    {A: "01/3"}, {A: "1/-3"},
])
def test_shares_must_be_the_records_text(shares):
    with pytest.raises(RowError) as e:
        week_row(shares, slots(), OWNER_CK, BASE_MINER)
    assert e.value.code == "shares"


@pytest.mark.parametrize("uid_map", [
    [[1, A, COLD[A]], [1, B, COLD[B]]], [[1, A, COLD[A]], [2, A, COLD[B]]], [[1, A, "x"]], [[70000, A, COLD[A]]],
    [(1, A, COLD[A])], [[True, A, COLD[A]]],
])
def test_the_uid_map_must_be_uids_with_two_addresses_each_once(uid_map):
    with pytest.raises(RowError) as e:
        week_row({}, uid_map, OWNER_CK, BASE_MINER, (), 1)
    assert e.value.code == "slots"


@pytest.mark.parametrize("base_miner", [[BASE_CK, BASE], (BASE_CK,), (BASE_CK, "x")])
def test_the_base_miner_setting_must_be_two_addresses(base_miner):
    with pytest.raises(RowError) as e:
        week_row({}, slots(), OWNER_CK, base_miner)
    assert e.value.code == "base-miner"


def test_fee_bound_vectors():
    """At n = 2 and 129: the call's weight, the base weight and the length (228,722 and 1,108,747 rao), plus the
    174,000 rao of the weight guard and the nonce."""
    assert fee_bound(2) == 228_722 + 174_000
    assert fee_bound(129) == 1_108_747 + 174_000
    with pytest.raises(RowError):
        fee_bound(0)


# --- setting the row on a chain ------------------------------------------------------------------------------------

VALIDATOR = make_key(50)


@pytest.fixture
def chain(tmp_path):
    """A fake chain whose uid map is slots() (owner coldkey OWNER_CK), with our validator at uid 9 and block 200."""
    fake = FakeChain(tmp_path / "chain.json", hotkey=VALIDATOR)
    for uid, hotkey, coldkey in slots():
        fake.add_neuron(Neuron(uid, hotkey, 1.0, False, 1, coldkey=coldkey))
    fake.add_neuron(Neuron(9, VALIDATOR, 100.0, True, 1, coldkey=make_key(51), last_update=50))
    fake.data.update(block=200, owner_coldkey=OWNER_CK)
    fake.save()
    return fake


def the_row():
    return row({A: "3/10", B: "1/5"})


def gate(**changes) -> Gate:
    values = dict(uid=9, block=200, commit_reveal=False, rate_limit=100, last_update=50, permit=True, version_key=0,
                  balance=10 ** 9, min_weights=1, n=10, unregistered=(), delegate=True, delegate_pending=False,
                  owner_uid=None, consensus="Yuma", mechanisms=1)
    return Gate(**{**values, **changes})


def test_a_row_is_sent_and_read_back(chain):
    chain.data["version_key"] = 7
    chain.save()
    s = set_row(chain, 12, the_row())
    assert (s.code, s.level, s.block, s.alerts) == ("set", "info", 200, ())
    assert s.record == {"week": 12, "block": 200, "row_sha256": the_row().sha256, "outcome": "set"}
    assert chain.weight_row(9) == the_row().row
    again = set_row(chain, 12, the_row())                       # the chain holds it: nothing sent
    assert again.code == "held"


@pytest.mark.parametrize("key, code", [(0, "set"), (VERSION_KEY - 1, "set"), (VERSION_KEY, "set"),
                                       (VERSION_KEY + 1, "version"), (2 ** 64 - 1, "version")])
def test_no_row_is_sent_while_the_chains_version_key_is_above_this_releases(chain, key, code):
    chain.data["version_key"] = key
    chain.save()
    s = set_row(chain, 12, the_row())
    assert (s.code, s.level) == (code, "critical" if code == "version" else "info")
    assert chain.weight_row(9) == ({} if code == "version" else the_row().row)
    if code == "version":
        assert s.detail == f"the chain's version key {key} is above this release's {VERSION_KEY}: upgrade"
        chain.data["rows"] = {"9": {str(u): v for u, v in the_row().row.items()}}
        chain.save()
        assert set_row(chain, 12, the_row()).code == "version"     # told to upgrade even while the row stands


def test_a_row_waits_for_the_rate_limit(chain):
    chain.data["neurons"][-1]["last_update"] = 150
    chain.save()
    s = set_row(chain, 12, the_row())
    assert s.code == "wait" and "50 blocks" in s.detail and chain.weight_row(9) == {}


@pytest.mark.parametrize("field, value, code", [
    ("commit_reveal", True, "commit-reveal"), ("permit", False, "permit"), ("uid", None, "no-uid"),
    ("delegate_named", False, "delegate"), ("delegate_pending", True, "delegate"),
    ("min_allowed_weights", 4, "row-shape"), ("subnetwork_n", 2, "row-shape"),
    ("unregistered", 4, "row-shape"),
])
def test_a_row_the_chain_would_refuse_is_not_sent(chain, field, value, code):
    if field == "permit":
        chain.data["neurons"][-1]["validator_permit"] = value
    elif field == "uid":
        chain.data["neurons"] = chain.data["neurons"][:-1]
    elif field == "unregistered":
        chain.data["neurons"] = [n for n in chain.data["neurons"] if n["uid"] != value]
    else:
        chain.data[field] = value
    chain.data["send"] = {"kind": "refused", "code": 255}       # sending would show up as a refusal
    chain.save()
    s = set_row(chain, 12, the_row())
    assert (s.code, s.level) == (code, "critical") and s.alerts[0][0] == "critical"
    assert chain.weight_row(9) == {} and "sender's own read" not in s.detail     # found before asking the sender
    if field == "unregistered":
        assert s.detail == "1 uids of the row hold no hotkey now"


def test_a_hotkey_that_cannot_set_a_row_is_told_so_even_when_the_chain_holds_the_row(chain):
    chain.data["rows"] = {"9": {str(u): v for u, v in the_row().row.items()}}
    chain.data["commit_reveal"] = True
    chain.save()
    assert set_row(chain, 12, the_row()).code == "commit-reveal"
    chain.data["commit_reveal"] = False
    chain.data["neurons"][-1]["last_update"] = 150                # the rate limit does not hide a held row
    chain.save()
    assert set_row(chain, 12, the_row()).code == "held"


def test_the_row_length_rule_is_min_of_min_weights_and_the_uid_count():
    r = {1: 30_000, 2: 20_000, 4: 65535}
    assert refusal(gate(min_weights=3), r) is None
    assert refusal(gate(min_weights=4), r)[0] == "row-shape"
    low = {0: 30_000, 1: 20_000, 2: 65535}
    assert refusal(gate(min_weights=1024, n=3), low) is None     # the chain asks min(MinAllowedWeights, SubnetworkN)
    assert refusal(gate(min_weights=1024, n=2), low)[0] == "row-shape"   # and never more uids than the subnet holds
    assert refusal(gate(unregistered=(2,)), r)[0] == "row-shape"
    assert refusal(gate(min_weights=0), r) is None
    assert refusal(gate(min_weights=65535, n=65535), {1: 65535})[0] == "row-shape"
    # the order: this hotkey first, then the delegate, the row, the rate limit, the balance
    worst = gate(uid=None, commit_reveal=True, permit=False, version_key=VERSION_KEY + 1, delegate=False,
                 delegate_pending=True, unregistered=(1,), last_update=190, balance=0)
    order = []
    for drop in ({"uid": 9}, {"commit_reveal": False}, {"permit": True}, {"version_key": 0}, {"delegate": True},
                 {"delegate_pending": False}, {"unregistered": ()},
                 {"last_update": 0}, {"balance": 10 ** 9}):
        order.append(refusal(worst, r)[0] if refusal(worst, r) else None)
        worst = Gate(**{**worst.__dict__, **drop})
    order.append(refusal(worst, r))
    assert order == ["no-uid", "commit-reveal", "permit", "version", "delegate", "delegate", "row-shape", "wait",
                     "balance", None]
    pending = ("delegate", "a change of this hotkey's weight delegates is pending")
    assert refusal(gate(delegate_pending=True), r) == pending


def test_no_uid_of_the_row_is_at_or_above_the_subnets_count():
    assert refusal(gate(n=5), {1: 30_000, 4: 65535}) is None
    assert refusal(gate(n=5), {1: 30_000, 5: 65535}) == ("row-shape", "1 uids of the row are not below the subnet's 5")
    assert refusal(gate(n=5, unregistered=(5,)), {5: 65535})[1] == "1 uids of the row are not below the subnet's 5"


def test_a_null_subnets_row_cap_is_its_budget_shared_by_its_mechanisms():
    assert [weekweights.null_row_cap(m) for m in (1, 2, 3, 16, 255, 0)] == [2500, 1250, 833, 156, 9, 1]
    long = {uid: 65535 for uid in range(1251)}
    null = dict(consensus="Null", n=4096)
    assert refusal(gate(mechanisms=2, **null), long) == (
        "row-shape", "the row holds 1251 uids and a Null subnet's row at most 1250")
    assert refusal(gate(mechanisms=2, **null), {uid: 65535 for uid in range(1250)}) is None
    assert refusal(gate(mechanisms=1, **null), long) is None
    assert refusal(gate(mechanisms=2, n=4096), long) is None               # under Yuma the cap is SubnetworkN
    assert refusal(gate(mechanisms=0, **null), {1: 65535}) is None
    assert refusal(gate(mechanisms=0, **null), {1: 65535, 2: 65535})[0] == "row-shape"
    # the minimum is capped by the row cap under Null, so a full row still passes
    assert refusal(gate(mechanisms=2, min_weights=2000, **null), {uid: 65535 for uid in range(1250)}) is None
    assert refusal(gate(mechanisms=2, min_weights=2000, **null), {uid: 65535 for uid in range(1249)}) == (
        "row-shape", "the row holds 1249 uids and the chain asks for at least 1250")
    assert refusal(gate(mechanisms=2, min_weights=2000, n=4096), {uid: 65535 for uid in range(1250)})[1] == (
        "the row holds 1250 uids and the chain asks for at least 2000")


def test_a_single_entry_on_its_own_uid_needs_no_minimum_length():
    for consensus in ("Yuma", "Null"):
        assert refusal(gate(min_weights=3, consensus=consensus), {9: 65535}) is None
        assert refusal(gate(min_weights=3, consensus=consensus), {8: 65535})[0] == "row-shape"
        assert refusal(gate(min_weights=3, consensus=consensus), {8: 1, 9: 65535})[0] == "row-shape"


@pytest.mark.parametrize("consensus, permit, owner_uid, row_, code", [
    ("Yuma", True, None, {1: 65535}, None),
    ("Yuma", False, None, {1: 65535}, "permit"),
    ("Yuma", False, 3, {1: 65535}, "permit"),          # another hotkey holds the owner's uid
    ("Yuma", False, 9, {1: 65535}, None),              # this hotkey holds the owner's uid
    ("Yuma", False, None, {9: 65535}, None),           # a single entry on its own uid
    ("Yuma", False, None, {9: 65535, 1: 1}, "permit"),
    ("Null", True, None, {1: 65535}, None),
    ("Null", False, None, {1: 65535}, "permit"),
    ("Null", False, 9, {1: 65535}, "permit"),          # under Null the owner's uid needs a permit too
    ("Null", False, 3, {1: 65535}, "permit"),
    ("Null", False, None, {9: 65535}, "permit"),
])
def test_the_permit_rule_follows_the_subnets_consensus(consensus, permit, owner_uid, row_, code):
    found = refusal(gate(consensus=consensus, permit=permit, owner_uid=owner_uid), row_)
    assert (found and found[0]) == code


def test_the_max_weight_rule_never_refuses_on_release_601(monkeypatch):
    for consensus in ("Yuma", "Null"):
        for row_ in ({1: 65535}, {1: 65535, 2: 1}, {1: 1, 2: 65535, 3: 65535}):
            assert refusal(gate(consensus=consensus), row_) is None
    assert weekweights.MAX_WEIGHT_LIMIT == 65535
    monkeypatch.setattr(weekweights, "MAX_WEIGHT_LIMIT", 32768)      # the rule as weights.rs applies it to a limit
    null = gate(consensus="Null")
    assert refusal(null, {1: 65535, 2: 65535}) is None                 # 65535 x 65535 <= 131070 x 32768
    assert refusal(null, {1: 65535, 2: 1}) == ("row-shape", "the row breaks the chain's max-weight rule")
    assert refusal(null, {9: 65535}) is None                            # a self-weight passes
    assert refusal(gate(), {1: 65535, 2: 65535})[0] == "row-shape"      # Yuma under u16::MAX: not reproduced
    assert refusal(gate(), {9: 65535}) is None
    monkeypatch.setattr(weekweights, "MAX_WEIGHT_LIMIT", 65534)
    assert refusal(null, {1: 65535})[0] == "row-shape"                  # max x 65535 > sum x 65534
    assert refusal(null, {1: 2, 2: 65535}) is None


def test_the_sending_accounts_balance(chain):
    fee = fee_bound(3)
    chain.data["balance"] = EXISTENTIAL_RAO + fee - 1
    chain.save()
    assert set_row(chain, 12, the_row()).code == "balance"
    chain.data["balance"] = EXISTENTIAL_RAO + fee
    chain.save()
    assert refusal(chain.weights_gate((1, 2, 4)), the_row().row) is None
    chain.data["balance"] = EXISTENTIAL_RAO + BALANCE_ROWS * fee - 1
    chain.save()
    s = set_row(chain, 12, the_row())
    assert s.code == "set" and any("20 rows' fees" in line for _, line in s.alerts)
    chain.data["rows"] = {}
    chain.data["neurons"][-1]["last_update"] = 0
    chain.data["balance"] = EXISTENTIAL_RAO + BALANCE_ROWS * fee
    chain.save()
    assert set_row(chain, 12, the_row()).alerts == ()


@pytest.mark.parametrize("answer, code", [
    ({"kind": "refused", "code": 22}, "refused"), ({"kind": "refused", "code": 6}, "wait"),
    ({"kind": "refused", "code": 1}, "stake"), ({"kind": "refused", "code": 19}, "no-uid"),
    ({"kind": "refused", "code": 255}, "refused-255"), ({"kind": "refused"}, "refused"),
    ({"kind": "lost"}, "lost"), ({"kind": "included", "error": "UidVecContainInvalidOne"}, "failed"),
    ({"kind": "included", "stored": {1: 65535}}, "mismatch"),
])
def test_each_answer_of_the_chain_has_its_code(chain, answer, code):
    chain.data["send"] = answer
    chain.save()
    s = set_row(chain, 12, the_row())
    assert s.code == code and s.record["outcome"] == code
    assert s.level == {"wait": "info", "lost": "warning"}.get(code, "critical")
    if code == "refused" and "code" in answer:
        assert "pool code 22" in s.detail
    if answer.get("code") in (1, 19, 255):
        assert s.detail.endswith(f"({answer['code']})") and s.detail.startswith("refused when submitted")


@pytest.mark.parametrize("code", ["no-uid", "commit-reveal", "permit", "version", "delegate", "row-shape", "wait",
                                  "balance", "set", "nonsense", None])
def test_a_row_the_sender_would_not_send_on_its_own_read(chain, monkeypatch, code):
    """The sender reads the chain again; between the two reads the chain may change."""
    monkeypatch.setattr(FakeChain, "send_row", lambda self, row: Sent("unsent", None, None, code))
    s = set_row(chain, 12, the_row())
    expected = code if code in ("no-uid", "commit-reveal", "permit", "version", "delegate", "row-shape", "wait",
                                "balance") else "refused"
    assert s.code == expected and "sender's own read" in s.detail and chain.weight_row(9) == {}


def test_the_fake_sender_reads_the_chain_itself(chain):
    assert chain.send_row(the_row().row) == Sent("included", None, 200, None)
    chain.data["neurons"][-1]["last_update"] = 0
    chain.data["commit_reveal"] = True
    chain.save()
    assert chain.send_row({1: 65535}) == Sent("unsent", None, None, "commit-reveal")
    assert chain.weight_row(9) == the_row().row


def test_the_fake_chain_gives_the_owners_uid_its_consensus_and_mechanism_count(chain):
    assert (chain.weights_gate().owner_uid, chain.weights_gate().consensus, chain.weights_gate().mechanisms) == (
        None, "Yuma", 1)
    chain.data.update(owner_uid=9, consensus="Null", mechanisms=3)
    chain.save()
    assert (chain.weights_gate().owner_uid, chain.weights_gate().consensus, chain.weights_gate().mechanisms) == (
        9, "Null", 3)
    chain.data["owner_uid"] = 77                                   # no neuron holds it
    chain.save()
    assert chain.weights_gate().owner_uid is None


def test_moved_shares_and_an_unpaid_base_raise_alerts_with_short_keys_only(chain):
    r = row({A: "3/10", B: "1/5"}, a=OWNER_CK, base=None, no_base_uid=0)
    s = set_row(chain, 12, r)
    text = json.dumps([s.detail, s.alerts, s.record])
    assert f"{A[:6]}...{A[-4:]}" in text and A not in text
    for key in (BASE, BASE_CK, OWNER_CK, PROV_CK):
        assert key not in text and key[:10] not in text
    assert ("critical", "weights week 12: the base-model miner cannot be paid; its part goes to uid 0") in s.alerts


def nothing(*args, **kwargs):
    raise signer.SignerError("the signer refused: the node did not answer at wss://node.example:443")


def test_a_read_that_raises_ends_unread_and_sends_nothing(chain, monkeypatch):
    sent = []
    monkeypatch.setattr(FakeChain, "send_row", lambda self, row: sent.append(row))
    moved = row({A: "3/10", B: "1/5"}, a=OWNER_CK)
    monkeypatch.setattr(FakeChain, "weights_gate", nothing)
    s = set_row(chain, 12, moved)
    assert (s.code, s.level, s.block) == ("unread", "warning", None)
    assert s.detail == "nothing sent: the chain's values could not be read (SignerError)"
    assert s.alerts[0] == ("warning", "weights week 12: unread: " + s.detail) and len(s.alerts) == 2
    assert "example" not in json.dumps([s.detail, s.alerts])               # the error's text is not repeated
    monkeypatch.undo()
    monkeypatch.setattr(FakeChain, "send_row", lambda self, row: sent.append(row))
    monkeypatch.setattr(FakeChain, "weight_row", nothing)
    s = set_row(chain, 12, the_row())
    assert (s.code, s.block, s.detail) == ("unread", 200, "nothing sent: the row the chain holds could not be read "
                                                         "(SignerError)")
    assert sent == []
    monkeypatch.setattr(FakeChain, "neurons", nothing)
    s = set_week_row(chain, 12, {A: "3/10"}, BASE_MINER)
    assert (s.code, s.sha256, s.detail) == ("unread", "", "no row sent: the uid map could not be read (SignerError)")
    monkeypatch.undo()
    monkeypatch.setattr(FakeChain, "owner_coldkey", lambda self: (_ for _ in ()).throw(ConnectionError("gone")))
    assert set_week_row(chain, 12, {A: "3/10"}, BASE_MINER).detail == (
        "no row sent: the uid map could not be read (ConnectionError)")


def test_a_send_that_raises_is_lost_and_read_back_next_time(chain, monkeypatch):
    monkeypatch.setattr(FakeChain, "send_row", nothing)
    s = set_row(chain, 12, the_row())
    assert (s.code, s.level, s.block) == ("lost", "warning", 200)
    assert s.detail == "given to the sender, no outcome came back (SignerError): read back at the next setting"
    monkeypatch.undo()
    reads = []

    def weight_row(self, uid):
        reads.append(uid)
        if len(reads) > 1:
            raise TimeoutError("no answer")
        return {}
    monkeypatch.setattr(FakeChain, "weight_row", weight_row)
    s = set_row(chain, 12, the_row())                                  # included, then the read-back raises
    assert (s.code, s.level, s.block) == ("unread", "warning", 200) and reads == [9, 9]
    assert s.detail == "included, and the row could not be read back (TimeoutError): read back at the next setting"
    monkeypatch.undo()
    assert set_row(chain, 12, the_row()).code == "held"


@pytest.mark.parametrize("bad, field", [
    (gate(commit_reveal=0), "commit_reveal"), (gate(delegate=1), "delegate"), (gate(unregistered=[1]), "unregistered"),
    (gate(unregistered=(-1,)), "unregistered"), (gate(min_weights=-1), "min_weights"), (gate(n=1.0), "n"),
    (gate(min_weights=65536), "min_weights"), (gate(n=65537), "n"), (gate(consensus="Dynamic"), "consensus"),
    (gate(consensus="__kind"), "consensus"), (gate(consensus=None), "consensus"), (gate(mechanisms=256), "mechanisms"),
    (gate(mechanisms=-1), "mechanisms"), (gate(mechanisms=True), "mechanisms"), (gate(owner_uid=-1), "owner_uid"),
    (gate(owner_uid=65536), "owner_uid"), (gate(owner_uid="9"), "owner_uid"),
    (gate(delegate_pending=0), "delegate_pending"),
    (gate(uid=65536), "uid"), (gate(block=-1), "block"), (gate(rate_limit=None), "rate_limit"),
    (gate(last_update=True), "last_update"), (gate(permit=None), "permit"), (gate(version_key=2 ** 64), "version_key"),
    (gate(balance=1.5), "balance"), (gate(uid=65536, mechanisms=256), "uid"),        # the first field is named
])
def test_a_gate_of_a_shape_this_release_does_not_know_ends_with_a_code(chain, monkeypatch, bad, field):
    sent = []
    monkeypatch.setattr(FakeChain, "weights_gate", lambda self, uids=(): bad)
    monkeypatch.setattr(FakeChain, "send_row", lambda self, row: sent.append(row))
    s = set_row(chain, 12, the_row())
    assert (s.code, s.level, s.block) == ("gate", "critical", None) and sent == []
    assert s.detail == (f"nothing sent: the chain's gate holds a {field} this release does not know "
                        f"(a {type(getattr(bad, field)).__name__})")


def test_an_answer_of_a_shape_this_release_does_not_know_ends_with_a_code(chain, monkeypatch):
    monkeypatch.setattr(FakeChain, "weights_gate", lambda self, uids=(): {"__kind": "Null"})
    s = set_row(chain, 12, the_row())
    assert (s.code, s.detail) == ("gate", "nothing sent: the chain's gate is a dict, not a Gate")
    monkeypatch.setattr(FakeChain, "weights_gate", lambda self, uids=(): gate())
    for answer in (Sent("maybe"), {"kind": "included"}, None):
        monkeypatch.setattr(FakeChain, "send_row", lambda self, row, answer=answer: answer)
        s = set_row(chain, 12, the_row())
        assert (s.code, s.level, s.block) == ("lost", "warning", 200)
        assert s.detail == ("given to the sender, whose answer has a shape this release does not know: read back at "
                            "the next setting")

    def ours(self, row):
        raise RowError("our own input", "row")
    monkeypatch.setattr(FakeChain, "send_row", ours)                  # not taken for a chain that gave no answer
    with pytest.raises(RowError):
        set_row(chain, 12, the_row())


# --- one weight setting from the shares ----------------------------------------------------------------------------

def test_a_weeks_row_is_built_from_what_the_chain_shows_and_set(chain):
    s = set_week_row(chain, 12, {A: "3/10", B: "1/5"}, BASE_MINER)
    assert s.code == "set" and chain.weight_row(9) == the_row().row
    chain.data["coldkeys"] = {}
    chain.data["neurons"] = [{**n, "coldkey": OWNER_CK} if n["hotkey"] == A else n for n in chain.data["neurons"]]
    chain.data["neurons"][-1]["last_update"] = 0
    chain.save()
    s = set_week_row(chain, 12, {A: "3/10", B: "1/5"}, BASE_MINER)    # A is now on the owner's coldkey: zeroed
    assert s.code == "set" and 1 not in chain.weight_row(9) and any("coldkey" in line for _, line in s.alerts)


def test_a_failed_weeks_row_is_set_from_the_chain_too(chain):
    s = set_week_row(chain, 13, {}, BASE_MINER)
    assert s.code == "set" and chain.weight_row(9) == {4: 65535}


def test_no_uid_for_the_base_part_is_critical_and_sends_nothing(chain):
    chain.data["neurons"] = [n for n in chain.data["neurons"] if n["hotkey"] != BASE]
    chain.data["rows"] = {"9": {"1": 65535}}                     # last week's row: never sent again by us
    chain.save()
    s = set_week_row(chain, 12, {A: "3/10"}, BASE_MINER)
    assert (s.code, s.level, s.sha256) == ("no-base", "critical", "") and s.alerts[0][0] == "critical"
    assert s.record == {"week": 12, "block": None, "row_sha256": None, "outcome": "no-base"}
    assert chain.weight_row(9) == {1: 65535}
    assert set_week_row(chain, 12, {A: "3/10"}, BASE_MINER, no_base_uid=5).code == "set"


def test_a_uid_map_that_is_not_addresses_is_critical_and_sends_nothing(chain):
    chain.data["neurons"][0]["coldkey"] = None
    chain.data["coldkeys"] = {}
    chain.save()                                                  # the fake's default coldkey is not an address
    s = set_week_row(chain, 12, {A: "3/10"}, BASE_MINER)
    assert (s.code, s.level) == ("uid-map", "critical") and chain.weight_row(9) == {}
    chain.data["neurons"][0]["coldkey"] = OWNER_CK
    chain.data["owner_coldkey"] = "owner"
    chain.save()
    assert set_week_row(chain, 12, {A: "3/10"}, BASE_MINER).code == "uid-map"


def test_our_own_inputs_of_the_wrong_shape_still_raise(chain):
    for shares, base_miner in (({A: "0.3"}, BASE_MINER), ({A: "3/10"}, (BASE,))):
        with pytest.raises(RowError):
            set_week_row(chain, 12, shares, base_miner)
    with pytest.raises(RowError):
        set_week_row(chain, -1, {}, BASE_MINER)


# --- through the signer --------------------------------------------------------------------------------------------

def serve(chain):
    from tests.test_signer import load
    path = chain.path.parent / "s.sock"
    fresh = load("neurons/signer.py").FreshFakeChain
    server = signer.Server(path, fresh(chain.path, VALIDATOR))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, signer.SignedChain(fresh(chain.path, VALIDATOR), signer.Client(path))


def test_the_signer_sends_a_row_and_reads_the_gate(chain):
    server, signed = serve(chain)
    try:
        assert signed.weights_gate((1, 2, 4, 77)) == gate(n=8, unregistered=(77,))
        assert set_week_row(signed, 12, {A: "3/10", B: "1/5"}, BASE_MINER).code == "set"
        assert FakeChain(chain.path).weight_row(9) == the_row().row
    finally:
        server.shutdown()
        server.server_close()


def test_when_the_signers_own_read_fails_the_setting_ends_without_raising(chain, monkeypatch):
    server, signed = serve(chain)
    try:
        monkeypatch.setattr(FakeChain, "weights_gate", lambda self, uids=(): (_ for _ in ()).throw(OSError("down")))
        s = set_week_row(signed, 12, {A: "3/10", B: "1/5"}, BASE_MINER)
        assert (s.code, s.detail) == ("unread", "nothing sent: the chain's values could not be read (SignerError)")
        assert FakeChain(chain.path).weight_row(9) == {}
    finally:
        server.shutdown()
        server.server_close()


def test_the_signer_checks_the_chain_itself_before_it_pays(chain):
    """A compromised validator asks the signer to send a row the chain would refuse: nothing is paid."""
    chain.data.update(row_fee=1000, commit_reveal=True)
    chain.save()
    reply = signer.handle(chain, {"op": "send_row", "row": {"1": 65535}})
    assert reply == {"ok": True, "result": {"kind": "unsent", "code": None, "block": None, "error": "commit-reveal"}}
    chain.data["commit_reveal"] = False
    chain.data["neurons"] = [n for n in chain.data["neurons"] if n["uid"] != 3]
    chain.save()
    reply = signer.handle(chain, {"op": "send_row", "row": {"3": 65535}})
    assert reply["result"]["error"] == "row-shape"
    assert FakeChain(chain.path).weight_row(9) == {} and FakeChain(chain.path).data.get("balance", 10 ** 9) == 10 ** 9


@pytest.mark.parametrize("request_, message", [
    ({"row": {}}, "map 1 to"), ({"row": {"1": 65534}}, "exactly 65535"), ({"row": {"1": 0, "2": 65535}}, "1 to 65535"),
    ({"row": {"1": 1.0, "2": 65535}}, "1 to 65535"), ({"row": {"1": True, "2": 65535}}, "1 to 65535"),
    ({"row": {"-1": 65535}}, "not an integer"), ({"row": {"000001": 65535}}, "not an integer"),
    ({"row": {"01": 65535}}, "not an integer"), ({"row": {1: 65535, "1": 1}}, "given twice"),
    ({"row": {"1": 65535}, "version_key": 0}, "only the row"), ({"row": {"1": 65535}, "version_key": 2 ** 63},
                                                                "only the row"),
    ({}, "only the row"),
])
def test_the_signer_refuses_a_row_request_of_the_wrong_shape(chain, request_, message):
    reply = signer.handle(chain, {"op": "send_row", **request_})
    assert reply["ok"] is False and message in reply["error"]
    assert chain.weight_row(9) == {}


@pytest.mark.parametrize("uids, ok", [
    (None, True), ([], True), ([1, 2], True), ([65535], True), ([65536], False), ([-1], False), ([1.0], False),
    ([True], False), ("1", False), ({"1": 1}, False), (list(range(4097)), False),
])
def test_the_signer_checks_the_uids_a_gate_is_asked_for(chain, uids, ok):
    request = {"op": "weights_gate"} if uids is None else {"op": "weights_gate", "uids": uids}
    assert signer.handle(chain, request)["ok"] is ok
    assert signer.handle(chain, {"op": "weights_gate", "uids": [], "row": {}})["ok"] is False
