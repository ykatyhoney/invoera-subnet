"""Tests for BittensorChain against a stand-in for the bittensor 11 SDK (which has no Windows build)."""
import sys
from types import SimpleNamespace

import pytest

from invoera import VERSION_KEY
from invoera.chain import BittensorChain, Commitment, FakeChain, Life, Neuron, Standing


class Metagraph:
    def __init__(self, neurons, owner_hotkey):
        self.neurons, self.owner_hotkey = neurons, owner_hotkey

    def by_hotkey(self, hotkey):
        return next((n for n in self.neurons if n.hotkey == hotkey), None)


def neuron(uid, hotkey, commitment=None):
    return SimpleNamespace(uid=uid, hotkey=hotkey, total_stake=SimpleNamespace(amount=1.5), validator_permit=False,
                           block_at_registration=5, commitment=commitment, coldkey=f"{hotkey}-cold",
                           last_update=40)


def connected(metagraph, since=None, limit=100, hotkey="me", rows=None) -> BittensorChain:
    """A BittensorChain whose SDK serves `metagraph`, with `since` blocks since this hotkey last set weights, and the
    weight rows `rows` ({uid: [(target, u16)]}) in storage."""
    async def get_metagraph(netuid, commitments=True):
        return metagraph

    async def rate_limit(netuid):
        return limit

    async def blocks_since(netuid, uid):
        return since

    async def query(item, params, block=None):
        assert item == ("SubtensorModule", "Weights") and params[0] == 7   # mechanism 0: stored under the netuid
        return (rows or {}).get(params[1])

    client = SimpleNamespace(subnets=SimpleNamespace(metagraph=get_metagraph), query=query,
                             hyperparameters=SimpleNamespace(weights_rate_limit=rate_limit),
                             epochs=SimpleNamespace(blocks_since_last_update=blocks_since))

    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)  # skips opening a wallet
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", 7, hotkey
    chain._metagraph, chain._fetched = None, 0.0
    return chain


def test_a_wallet_without_a_public_hotkey_file(monkeypatch):
    class Wallet:
        hotkey = SimpleNamespace(ss58_address="5Legacy")

        def __init__(self, name, hotkey, path):
            pass

        @property
        def hotkeypub(self):
            raise FileNotFoundError("hotkeys/defaultpub.txt")

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    assert BittensorChain("test", 7, "miner", "default", "~/.bittensor/wallets").hotkey == "5Legacy"


def test_neurons_and_commitments():
    chain = connected(Metagraph([neuron(0, "owner"), neuron(3, "me", SimpleNamespace(data="x", block=9))], "owner"))
    assert chain.neurons()[1] == Neuron(3, "me", 1.5, False, 5, "me-cold", 40)   # with the coldkey that owns the
    # hotkey and the block of its last weights
    assert chain.commitments() == [Commitment("me", "x", 9)]


def test_a_validators_weights_are_read_as_the_chain_stores_them():
    chain = connected(Metagraph([neuron(0, "owner")], "owner"), rows={0: [(2, 65535), [4, 100]]})
    assert chain.weight_row(0) == {2: 65535, 4: 100}
    assert chain.weight_row(1) == {}                                # no weights set


def test_the_owner_is_found_by_hotkey():
    assert connected(Metagraph([neuron(3, "me"), neuron(0, "owner")], "owner")).owner_uid() == 0
    assert connected(Metagraph([neuron(3, "me")], "owner")).owner_uid() is None  # the owner holds no uid


def test_the_weights_rate_limit():
    registered = Metagraph([neuron(0, "owner"), neuron(3, "me")], "owner")
    assert connected(registered, since=None).can_set_weights()  # never set weights
    assert not connected(registered, since=50).can_set_weights()
    assert connected(registered, since=150).can_set_weights()
    assert not connected(Metagraph([neuron(0, "owner")], "owner")).can_set_weights()  # this hotkey holds no uid


def test_an_endpoint_is_reached_instead_of_the_networks_default(monkeypatch):
    class Wallet:
        hotkeypub = SimpleNamespace(ss58_address="5Me")

        def __init__(self, name, hotkey, path):
            pass

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    assert BittensorChain("finney", 7, "v", "default", "~", "ws://node:9944").network == "ws://node:9944"
    assert BittensorChain("finney", 7, "v", "default", "~").network == "finney"


def test_the_weights_reach_the_sdk_exactly_as_mixed():
    """The SDK's set_weights alone turns the floats into the chain's u16 values, so validators that hand it the same
    floats set the same weights: none are scaled, rounded or reordered on the way."""
    from invoera import VERSION_KEY, weekly
    sent = []
    chain = connected(Metagraph([neuron(3, "me")], "owner"))
    chain.wallet = object()
    chain.bt.set_weights = lambda netuid, weights, **kwargs: sent.append((netuid, weights, kwargs))
    mixed = weekly.mix({2: 0.2495, 4: 0.05, 7: 0.0249, 9: 0.6756}, {9: 1.0}, 0.8)
    chain.set_weights(mixed)
    [(netuid, weights, kwargs)] = sent
    assert (netuid, kwargs["version_key"]) == (7, VERSION_KEY)
    assert weights == mixed and list(weights.items()) == list(mixed.items())
    assert all(type(w) is float for w in weights.values())
    import json
    from invoera import signer   # through the signer, as JSON: the same floats arrive
    assert signer.checked_weights(json.loads(json.dumps({str(u): w for u, w in mixed.items()}))) == mixed


def test_the_reason_weights_cannot_be_set_is_logged(caplog):
    with caplog.at_level("INFO", logger="invoera.chain"):
        connected(Metagraph([neuron(0, "owner")], "owner")).can_set_weights()
        connected(Metagraph([neuron(3, "me")], "owner"), since=40).can_set_weights()
    assert "holds no uid" in caplog.text and "again in 60 blocks" in caplog.text


# --- the clock -------------------------------------------------------------------------------------------------

def test_the_fake_chain_keeps_a_clock(tmp_path):
    from invoera.chain import FakeChain
    chain = FakeChain(tmp_path / "chain.json", hotkey="alice")
    chain.data.update(block=200, genesis=1_000_000)
    chain.save()
    chain = FakeChain(tmp_path / "chain.json", hotkey="alice")
    assert (chain.time(), chain.timestamp(100)) == (1_000_000 + 200 * 12, 1_000_000 + 100 * 12)
    assert chain.block_at(1_000_000 + 150 * 12 + 11) == 150 and chain.block_at(1_000_000 + 151 * 12) == 151
    assert chain.block_at(10 ** 12) == 200 and chain.block_at(0) == 0  # never past the head, never below zero


def with_blocks(stamps: dict) -> BittensorChain:
    """A BittensorChain whose SDK knows these block timestamps (block -> unix seconds)."""
    from datetime import datetime, timezone
    asked = []

    async def timestamp(block=None):
        block = max(stamps) if block is None else block
        asked.append(block)
        return datetime.fromtimestamp(stamps[block], timezone.utc)

    async def head():
        return max(stamps)

    client = SimpleNamespace(timestamp=timestamp, block=head)

    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", 7, "me"
    chain._metagraph, chain._fetched, chain.asked = None, 0.0, asked
    return chain


def test_the_block_at_a_time_is_found_by_its_timestamp():
    stamps, clock = {}, 1_000_000
    for block in range(1, 3001):  # mostly 12 seconds apart, with a stall of ten minutes and some slow blocks
        clock += 600 if block == 1500 else 36 if block % 97 == 0 else 12
        stamps[block] = clock
    chain = with_blocks(stamps)
    assert chain.time() == stamps[3000] and chain.timestamp(1234) == stamps[1234]
    for wanted in (1, 2, 700, 1499, 1500, 1501, 2999, 3000):
        assert chain.block_at(stamps[wanted]) == wanted            # exactly on a block
        assert chain.block_at(stamps[wanted] + 5) == wanted        # between two blocks: the earlier one
    assert chain.block_at(stamps[1500] - 1) == 1499                # inside the stall
    assert chain.block_at(stamps[3000] + 10 ** 6) == 3000          # a time still ahead: the head
    chain.asked.clear()
    chain.block_at(stamps[40])
    assert len(chain.asked) < 40                                   # a search, not a walk through every block
    import pytest
    with pytest.raises(RuntimeError, match="as old as"):
        chain.block_at(stamps[1] - 1)


def test_a_submission_is_one_hotkey_signed_batch_of_the_spend_and_the_commitment():
    """The spend and the commitment are composed first, then sent as one Utility.batch_all signed by the hotkey: the
    chain applies both or neither, and both are free, so the hotkey needs no TAO."""
    composed, sent = [], []

    async def compose(call):
        composed.append(call)
        return ("composed", call[1])

    class Result:
        def raise_for_failure(self):
            sent.append("checked")

    async def submit_call(call, wallet, **kwargs):
        sent.append((call, wallet, kwargs))
        return Result()

    chain = connected(Metagraph([], "owner"))
    client = SimpleNamespace(compose=compose, submit_call=submit_call)

    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain.bt, chain.wallet = SimpleNamespace(Subtensor=Subtensor), "the wallet"
    chain.commit_gamma("me/a@" + "0" * 40 + ":" + "1" * 32, "5Service", 25_000_000_000)
    payload = ("me/a@" + "0" * 40 + ":" + "1" * 32).encode()
    assert composed == [("SubtensorModule", "spend_gamma", {"service": "5Service", "netuid": 7, "amount": 25_000_000_000}),
                        ("Commitments", "set_commitment", {"netuid": 7, "info": {"fields": [{"Raw78": payload}]}})]
    assert sent == [(("Utility", "batch_all", {"calls": [("composed", "spend_gamma"), ("composed", "set_commitment")]}),
                     "the wallet", {"signer": "hotkey", "wait_for_finalization": False}), "checked"]


def test_a_read_only_chain_never_spends():
    chain = connected(Metagraph([], "owner"))
    chain.wallet = None
    with pytest.raises(RuntimeError, match="read-only"):
        chain.commit_gamma("x", "5Service", 1)


def test_the_fake_chain_refuses_a_spend_the_chain_refuses_and_writes_nothing(tmp_path):
    chain = FakeChain(tmp_path / "chain.json", hotkey="alice")
    chain.data.update(services=["owner"], gamma={"alice": 30_000_000_000, "bob": 50_000_000})
    with pytest.raises(RuntimeError, match="lists no gamma service"):
        chain.commit_gamma("x", "someone", 25_000_000_000)
    chain.commit_gamma("x", "owner", 25_000_000_000)
    with pytest.raises(RuntimeError, match="holds 5000000000"):
        chain.commit_gamma("y", "owner", 25_000_000_000)                 # 5 gamma left: refused whole
    with pytest.raises(RuntimeError, match="cannot be spent"):
        chain.commit_gamma("z", "owner", 40_000_000, hotkey="bob")       # below 0.1 gamma and not the whole balance
    chain.commit_gamma("z", "owner", 50_000_000, hotkey="bob")           # the whole balance may be below it
    assert [(r["hotkey"], r["gamma"], r["data"]) for r in chain.data["paid"]] == [
        ("alice", 25_000_000_000, "x"), ("bob", 50_000_000, "z")]
    assert chain.data["gamma"] == {"alice": 5_000_000_000, "bob": 0}
    assert {h: c["data"] for h, c in chain.data["commitments"].items()} == {"alice": "x", "bob": "z"}


# --- a settled week's row: the gate read and call 171, by the weight delegate (the SDK stood in for) -----------------

DELEGATE = "5Delegate"


class Live:
    """A stand-in SDK client for the row: storage read at a block, and submit_call recorded."""

    def __init__(self, storage=None, result=None, raises=None, block=500):
        self.storage = {("SubtensorModule", "Uids"): {(7, "me"): 3},
                        ("SubtensorModule", "LastUpdate"): {(7,): [0, 0, 0, 380]},
                        ("SubtensorModule", "ValidatorPermit"): {(7,): [False, False, False, True]},
                        ("SubtensorModule", "CommitRevealWeightsEnabled"): {(7,): False},
                        ("SubtensorModule", "WeightsSetRateLimit"): {(7,): 100},
                        ("SubtensorModule", "WeightsVersionKey"): {(7,): 200},
                        ("SubtensorModule", "MinAllowedWeights"): {(7,): 1},
                        ("SubtensorModule", "SubnetworkN"): {(7,): 4},
                        ("SubtensorModule", "Keys"): {(7,): [(u, f"hk{u}") for u in range(4)]},
                        ("SubtensorModule", "MechWeightDelegate"): {(7, "me"): DELEGATE},
                        ("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "owner"},
                        ("SubtensorModule", "SubnetEpochConsensus"): {(7,): "Yuma"},
                        ("SubtensorModule", "MechanismCountCurrent"): {(7,): 1},
                        ("System", "Account"): {(DELEGATE,): {"nonce": 1, "data": {"free": 10 ** 9}}}}
        for key, value in (storage or {}).items():
            self.storage[key] = value
        self.result, self.raises, self.at, self.reads, self.sent = result, raises, block, [], []

    async def block(self):
        return self.at

    async def query(self, item, params, block=None):
        assert item != ("SubtensorModule", "Keys")      # a ValueQuery map: a missing uid would read as a default
        self.reads.append((item, block))
        return self.storage.get(item, {}).get(tuple(params))

    async def query_map(self, item, params, block=None):
        self.reads.append((item, block))
        return self.storage.get(item, {}).get(tuple(params))

    async def submit_call(self, call, wallet, **kwargs):
        self.sent.append((call, wallet, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.result


def live(client) -> BittensorChain:
    class Subtensor:
        def __init__(self, network):
            pass

        async def __aenter__(self):
            return client

        async def __aexit__(self, *exc):
            return False

    chain = object.__new__(BittensorChain)
    chain.bt, chain.network, chain.netuid, chain.hotkey = SimpleNamespace(Subtensor=Subtensor), "test", 7, "me"
    chain._metagraph, chain._fetched = None, 0.0
    chain.delegate = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=DELEGATE))
    return chain


def included(block=501, ok=True, name=None):
    return SimpleNamespace(success=ok, extrinsic_id=f"{block}-0003", error=SimpleNamespace(name=name))


def test_the_live_gate_is_read_at_one_block():
    from invoera.chain import Gate
    client = Live()
    gate = live(client).weights_gate((0, 2, 9))
    assert gate == Gate(3, 500, False, 100, 380, True, 200, 10 ** 9, 1, 4, (9,), True, False, None, "Yuma", 1)
    assert {block for _, block in client.reads} == {500}
    client = Live({("SubtensorModule", "MechWeightDelegate"): {(7, "me"): "5Other"},
                   ("System", "Account"): {}})
    gate = live(client).weights_gate()
    assert (gate.delegate, gate.balance, gate.unregistered) == (False, 0, ())
    client = Live({("SubtensorModule", "Uids"): {}})                 # this hotkey holds no uid
    gate = live(client).weights_gate()
    assert (gate.uid, gate.permit, gate.last_update) == (None, False, 0)
    assert not any(item[1] in ("LastUpdate", "ValidatorPermit") for item, _ in client.reads)


def test_a_row_is_sent_as_call_171_by_the_delegate_with_this_releases_version_key():
    from invoera.chain import Sent
    client = Live(result=included())
    chain = live(client)
    assert chain.send_row({2: 30_000, 0: 65535}) == Sent("included", None, 501, None)
    [(call, wallet, kwargs)] = client.sent
    assert call == ("SubtensorModule", "set_mechanism_weights_for",
                    {"netuid": 7, "mecid": 0, "hotkey": "me", "dests": [0, 2], "weights": [65535, 30_000],
                     "version_key": VERSION_KEY})
    assert wallet is chain.delegate
    assert kwargs == {"signer": "coldkey", "wait_for_inclusion": True, "wait_for_finalization": False}


@pytest.mark.parametrize("storage, code", [
    ({("SubtensorModule", "CommitRevealWeightsEnabled"): {(7,): True}}, "commit-reveal"),
    ({("SubtensorModule", "ValidatorPermit"): {(7,): [True, True, True, False]}}, "permit"),
    ({("SubtensorModule", "MechWeightDelegate"): {}}, "delegate"),
    ({("SubtensorModule", "MinAllowedWeights"): {(7,): 3}}, "row-shape"),
    ({("SubtensorModule", "Keys"): {(7,): [(0, "hk0"), ((3,), "hk3")]}}, "row-shape"),
    ({("SubtensorModule", "LastUpdate"): {(7,): [0, 0, 0, 450]}}, "wait"),
    ({("System", "Account"): {(DELEGATE,): {"data": {"free": 1000}}}}, "balance"),
    ({("SubtensorModule", "SubnetworkN"): {(7,): 2}}, "row-shape"),            # uid 2 holds a hotkey, but 2 >= n
    ({("SubtensorModule", "WeightsVersionKey"): {(7,): VERSION_KEY + 1}}, "version"),
    ({("SubtensorModule", "MechWeightDelegatePurgeQueue"): {(7,): [("other", None), (("me",), None)]}}, "delegate"),
    ({("SubtensorModule", "MechWeightDelegateMoveQueue"): {(7, "me"): [(0, {"uid": 3})]}}, "delegate"),
    ({("SubtensorModule", "MechWeightDelegateMoveOrigins"): {(7, "me"): [(("old", 0), None)]}}, "delegate"),
    ({("SubtensorModule", "SubnetEpochConsensus"): {(7,): {"Null": None}},
      ("SubtensorModule", "MechanismCountCurrent"): {(7,): 0}}, "row-shape"),   # a Null row cap of 1
    ({("SubtensorModule", "ValidatorPermit"): {(7,): [True, True, True, False]},
      ("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "me"},
      ("SubtensorModule", "SubnetEpochConsensus"): {(7,): "Null"}}, "permit"),  # under Null the owner needs one
])
def test_the_live_sender_pays_nothing_for_a_row_it_can_tell_is_refused(storage, code):
    from invoera.chain import Sent
    client = Live(storage, result=included())
    assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("unsent", None, None, code)
    assert client.sent == []


def test_the_live_gate_reads_the_owners_uid_and_the_consensus():
    client = Live({("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "me"},
                   ("SubtensorModule", "SubnetEpochConsensus"): {(7,): {"Null": None}},
                   ("SubtensorModule", "MechanismCountCurrent"): {(7,): 2}})
    gate = live(client).weights_gate()
    assert (gate.owner_uid, gate.consensus, gate.mechanisms) == (3, "Null", 2)
    assert {block for _, block in client.reads} == {500}
    client = Live({("SubtensorModule", "SubnetOwnerHotkey"): {}, ("SubtensorModule", "SubnetEpochConsensus"): {}})
    gate = live(client).weights_gate()
    assert (gate.owner_uid, gate.consensus) == (None, "Yuma")
    assert sum(1 for item, _ in client.reads if item[1] == "Uids") == 1      # no owner hotkey: its uid is not read
    client = Live({("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "nobody"}})
    assert live(client).weights_gate().owner_uid is None


class Lazy:
    """A query_map result that is not a list: always true, iterated once, as an SDK result object may be."""

    def __init__(self, items):
        self.items = list(items or [])

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(self.items)


class LazyLive(Live):
    async def query_map(self, item, params, block=None):
        return Lazy(await super().query_map(item, params, block=block))


def test_a_listing_is_iterated_whatever_object_holds_it():
    from invoera.chain import Sent
    client = LazyLive(result=included())                              # every listing empty but Keys
    gate = live(client).weights_gate((0, 2, 9))
    assert (gate.delegate_pending, gate.unregistered) == (False, (9,))
    assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("included", None, 501, None)
    moves = (("MechWeightDelegateMoveQueue", (0, {"uid": 3})), ("MechWeightDelegateMoveOrigins", (("old", 0), None)))
    for name, entry in moves:
        client = LazyLive({("SubtensorModule", name): {(7, "me"): [entry]}}, result=included())
        assert live(client).weights_gate().delegate_pending is True
        assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("unsent", None, None, "delegate")
        assert client.sent == []
    client = LazyLive({("SubtensorModule", "MechWeightDelegatePurgeQueue"): {(7,): [("me", None)]}})
    assert live(client).weights_gate().delegate_pending is True


def test_another_hotkeys_pending_delegate_change_does_not_stop_this_one():
    from invoera.chain import Sent
    client = Live({("SubtensorModule", "MechWeightDelegatePurgeQueue"): {(7,): [("other", 5)]},
                   ("SubtensorModule", "MechWeightDelegateMoveQueue"): {(7, "other"): [(0, {"uid": 3})]},
                   ("SubtensorModule", "MechWeightDelegateMoveOrigins"): {(8, "me"): [(("old", 0), None)]}},
                  result=included())
    assert live(client).weights_gate().delegate_pending is False
    assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("included", None, 501, None)
    assert {block for _, block in client.reads} == {500}


def test_the_owners_hotkey_sends_without_a_permit_under_yuma():
    from invoera.chain import Sent
    no_permit = {("SubtensorModule", "ValidatorPermit"): {(7,): [True, True, True, False]}}
    client = Live({**no_permit, ("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "me"}}, result=included())
    assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("included", None, 501, None)
    client = Live({**no_permit, ("SubtensorModule", "SubnetOwnerHotkey"): {(7,): "other"}}, result=included())
    assert live(client).send_row({2: 30_000, 0: 65535}) == Sent("unsent", None, None, "permit")
    assert client.sent == []


@pytest.mark.parametrize("result, raises, sent", [
    (included(ok=False, name="IncorrectWeightVersionKey"), None, ("included", None, 501, "IncorrectWeightVersionKey")),
    (included(ok=False, name=None), None, ("included", None, 501, "unknown")),
    (SimpleNamespace(success=False, extrinsic_id=None, error=SimpleNamespace(name="RateLimitExceeded")), None,
     ("refused", 6, None, "RateLimitExceeded")),
    (SimpleNamespace(success=False, extrinsic_id=None, error=SimpleNamespace(name="Payment")), None,
     ("refused", None, None, "Payment")),
    (SimpleNamespace(success=False, extrinsic_id=None, error=None), None, ("lost", None, None, None)),
    (SimpleNamespace(success=False, extrinsic_id=None, error=SimpleNamespace(name="")), None,
     ("lost", None, None, None)),
    (SimpleNamespace(success=False, extrinsic_id="x-1", error=SimpleNamespace(name=None)), None,
     ("lost", None, None, None)),
    (SimpleNamespace(success=False, extrinsic_id=None, error=SimpleNamespace(name="Dropped")), None,
     ("lost", None, None, "Dropped")),
    (SimpleNamespace(success=True, extrinsic_id=None, error=None), None, ("lost", None, None, None)),
    (None, ConnectionError("the socket closed"), ("lost", None, None, None)),
])
def test_each_outcome_of_call_171(result, raises, sent):
    from invoera.chain import Sent
    assert live(Live(result=result, raises=raises)).send_row({0: 65535}) == Sent(*sent)


def test_without_a_delegate_no_row_is_sent():
    chain = live(Live(result=included()))
    chain.delegate = None
    with pytest.raises(RuntimeError, match="weight delegate"):
        chain.send_row({0: 65535})
    with pytest.raises(RuntimeError, match="weight delegate"):
        chain.weights_gate()


def test_the_owner_coldkey_is_the_metagraphs():
    metagraph = Metagraph([neuron(0, "owner")], "owner")
    metagraph.owner_coldkey = "owner-cold"
    assert connected(metagraph).owner_coldkey() == "owner-cold"


def test_a_delegate_wallet_is_opened_by_name(monkeypatch):
    opened = []

    class Wallet:
        hotkeypub = SimpleNamespace(ss58_address="5Me")
        coldkeypub = SimpleNamespace(ss58_address=DELEGATE)

        def __init__(self, name, hotkey=None, path=None):
            opened.append((name, hotkey, path))

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    chain = BittensorChain("finney", 7, "v", "default", "~/w", delegate_name="weights")
    assert sorted(opened) == [("v", "default", "~/w"), ("weights", None, "~/w")] and chain.network_name == "finney"
    assert chain.delegate.coldkeypub.ss58_address == DELEGATE
    assert BittensorChain("finney", 7, "v", "default", "~/w").delegate is None


def test_a_hotkeys_standing_is_read_at_the_block_asked():
    """Uids(netuid, hotkey), then BlockAtRegistration(netuid, uid), both at that block (release 601), and nothing
    else: HotkeyRoot decides no identity."""
    client = Live({("SubtensorModule", "Uids"): {(7, "alice"): 3, (7, "carol"): 2, (7, "dave"): 1},
                   ("SubtensorModule", "BlockAtRegistration"): {(7, 3): 120, (7, 2): 501, (7, 1): True},
                   ("SubtensorModule", "HotkeyRoot"): {(7, "alice"): "zed"}})
    chain = live(client)
    assert chain.standing("alice", 500) == Standing(3, 120)
    assert client.reads == [(("SubtensorModule", "Uids"), 500), (("SubtensorModule", "BlockAtRegistration"), 500)]
    assert chain.standing("bob", 500) == Standing() and client.reads[-1] == (("SubtensorModule", "Uids"), 500)
    for hotkey in ("carol", "dave"):                          # stored after the block it is read at, or not a number
        with pytest.raises(ValueError, match="cannot be"):
            chain.standing(hotkey, 500)


def test_the_uids_are_listed_at_the_block_asked():
    """Keys and BlockAtRegistration listed at one block: every uid that holds a hotkey, with its registration
    block; nothing else is read."""
    client = Live({("SubtensorModule", "Keys"): {(7,): [((0,), "hk0"), (1, "hk1"), (2, "hk2")]},
                   ("SubtensorModule", "BlockAtRegistration"): {(7,): [((0,), 10), (1, 20)]},
                   ("SubtensorModule", "HotkeyRoot"): {(7,): [(("hk1",), "hk9"), ("old", "older")]}})
    chain = live(client)
    assert chain.lives(500) == {0: Life("hk0", 10), 1: Life("hk1", 20), 2: Life("hk2", 0)}
    assert all(block == 500 for _, block in client.reads)
    assert {item for item, _ in client.reads} == {("SubtensorModule", "Keys"),
                                                  ("SubtensorModule", "BlockAtRegistration")}
    client.storage[("SubtensorModule", "BlockAtRegistration")] = {(7,): [(0, 501)]}
    with pytest.raises(ValueError, match="cannot be"):
        chain.lives(500)
    client.storage[("SubtensorModule", "Keys")] = {}
    assert chain.lives(500) == {}
