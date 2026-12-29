"""The contract: what every miner's adapter and every validator's evaluation must agree on.

The subnet owner publishes a contract file. Miners check their adapters against it before submitting;
validators load it to fetch, run and rank adapters. Changing any field means a new contract version,
announced before the round that uses it; only `network`, `netuid`, `submission_service`, `first_week`,
`bootstrap_hotkey`, `bootstrap_coldkey` and `provider_validator`, which say where and from when a contract runs and
which keys of that network are paid outside the competition, rather than what it is, change without one. The release that runs a
contract which opens the competition (sets `first_week`) or names another `provider_validator` is a new
`__version__`, and the subnet owner raises the chain's weights_version to it: a validator still on the earlier
contract would otherwise keep paying the bootstrap hotkey, or copy the wrong validator.

The file's `version` says which contract it is, and this code runs these only (`load` refuses any other):

  contract-v1.4 (contract.json)       weekly competitions: submissions paid in gamma, each scored by one validator on
                                      documents it draws every week from a hidden pool on its disk (weekly.py),
                                      from the week `first_week` on
  contract-v1.1 (contract-v1.1.json)  the daily rules before it: a hidden benchmark, rounds counted in blocks

Both describe the same adapter package, model input and decoding, so the package checks, the hub and the engine
take either.

contract-v2.0 (contract-v2.0.json), the world-model competition, is read by `load_world` only, never by `load`: it
makes the WorldContract that the pay rule (pay.py, docs/pay-v2.md) takes, and nothing else makes one.

contract-v1.4 says how many documents a week's exam holds (`exam_documents`), not what they are: the exam's
make-up (EXAM_FIELDS) is in the subnet owner's exam file, which only validators hold, and `with_exam` adds it.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
from types import MappingProxyType

from .network import NETWORK_RULE, is_network
from .status import is_ss58

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "contract.json"
V1_PATH = Path(__file__).resolve().parent.parent / "contract-v1.1.json"
MAX_TIER = 20  # difficulty tiers run from 1 to this
WEEKLY_VERSION = "contract-v1.4"  # the weekly contract this code runs
V1_VERSION = "contract-v1.1"
SS58_PREFIX = 42  # Bittensor's address prefix: the keys a contract names are written with it
MIN_GAMMA = 100_000_000  # the chain's least gamma spend (MIN_GAMMA_AMOUNT): 0.1 gamma, in units of 10^-9
EXAM_FIELDS = ("exam_country", "exam_tiers", "documents_per_tier", "exam_captures")  # from the exam file only


@dataclass(frozen=True)
class Contract:
    version: str
    netuid: int | None              # None until the subnet is registered: nothing then runs on a chain (subnet())
    network: str
    # Every adapter is trained on and evaluated with this base model, pinned to one Hugging Face commit.
    base_model: str
    base_revision: str | None
    schema_version: str
    scorer_version: str
    prompt_version: str
    # Adapter package.
    max_lora_rank: int
    lora_module_pattern: str        # every LoRA-wrapped module path must match: language-model linear layers only
    num_layers: int                 # language-model layers of the base model
    module_shapes: dict             # "self_attn.q_proj" -> [in_features, out_features] of that linear layer
    max_adapter_bytes: int
    # Model input and decoding.
    max_pages: int                  # page images per document; OCR text covers every page
    max_image_pixels: int           # pages are resized to at most this many pixels before the model sees them
    max_new_tokens: int
    max_model_len: int
    max_seconds_per_document: int   # generation budget per document: every batch gets it for as many documents as a
                                    # full batch holds; documents still running then get an empty answer
    max_seconds_per_evaluation: int  # for all of one adapter's documents; those not started by then get none
    # Rounds and weights.
    round_blocks: int               # a round's documents stay fixed for this many blocks
    documents_per_round: int
    publish_grace_blocks: int       # wait after a commitment before fetching, so a miner can make the repo public
    max_retry_blocks: int           # a submission Hugging Face keeps failing on scores nothing after this many blocks
    max_evaluations_per_hotkey: int  # per round; later commitments from that hotkey wait for the next round
    first_mover_margin: float       # a submission must beat everything earlier, and the base model, by this much


@dataclass(frozen=True)
class WeeklyContract:
    version: str
    netuid: int | None              # None until the subnet is registered: nothing then runs on a chain (subnet())
    network: str
    base_model: str
    base_revision: str | None
    schema_version: str
    scorer_version: str
    prompt_version: str
    # Adapter package, model input and decoding: as in contract-v1.1.
    max_lora_rank: int
    lora_module_pattern: str
    num_layers: int
    module_shapes: dict
    max_adapter_bytes: int
    max_pages: int
    max_image_pixels: int
    max_new_tokens: int
    max_model_len: int
    max_seconds_per_document: int
    max_seconds_per_evaluation: int
    publish_grace_blocks: int
    max_retry_blocks: int
    # Weeks follow the chain's clock (block timestamps, unix seconds).
    round_seconds: int              # one competition: a week
    round_offset_seconds: int       # weeks start at this offset into each round_seconds of unix time (432000: Tuesday)
    settle_seconds: int             # after a week closes: its shares are set by then, and hold until the next week's
    first_week: int | None          # the competition's first week (weekly.week_of); null: closed, nothing is paid
    # Submissions.
    # A submission is the hotkey's commitment and its fee in one transaction: a gamma spend at submission_service.
    submission_fee_gamma: int       # the least it must spend, in units of 10^-9 gamma (1 gamma is worth $1 at the mint)
    submission_service: str | None  # the hotkey whose gamma service the fee is spent at (the subnet owner hotkey's
                                    # listing); null until the subnet is registered: nothing then is a submission
    submissions_per_day: int        # per hotkey and UTC day, in chain order; later ones are refused and not refunded
    # The week's documents: the exam, and as many others to confirm each hotkey's best pack on.
    exam_documents: int             # the exam's documents; what they are is in the exam file, below
    # Pay.
    margin: float                   # a hotkey is paid only if its confirmed score beats the base model's by more
    pay: str                        # shares by confirmed score ("score"), or by gain over the base model ("gain")
    bootstrap_hotkey: str | None    # the subnet owner's base-model miner: it gets each part of the miner weights
                                    # that has nobody else to pay (weekly.bootstrapping); null: none
    bootstrap_coldkey: str | None   # the coldkey that must own bootstrap_hotkey on chain, or it is not paid: anyone
                                    # can register an unowned hotkey address first; null exactly when the hotkey is
    data_share: float               # the data providers' part of the miner weights (the model pool has the rest)
    provider_validator: str | None  # the subnet owner's validator hotkey: every other validator copies the data
                                    # providers' part from its weights on chain (weekly.providers_part); null: none
    # The exam's make-up: never in the contract file, only in the validator's exam file (with_exam); None without it.
    exam_country: str | None = None         # drawn among documents of this country...
    exam_tiers: list | None = None          # ...of these difficulty tiers...
    documents_per_tier: int | None = None   # ...this many under each...
    exam_captures: list | None = None       # ...of which this many, in the same order, are scans or photos


def load(path: Path | str = DEFAULT_PATH) -> Contract | WeeklyContract:
    """The contract in the file, by its version: a WeeklyContract for WEEKLY_VERSION and a Contract for V1_VERSION.
    Any other version is refused: it needs another release of this code."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("version") if isinstance(data, dict) else None
    if not isinstance(version, str):
        raise ValueError(f"{path}: not a contract file (no version)")
    kind = WeeklyContract if version == WEEKLY_VERSION else Contract if version == V1_VERSION else None
    if kind is None:
        raise ValueError(f"{path} is {version}, and this release of the code runs {WEEKLY_VERSION} and {V1_VERSION}: "
                         "use the contract file of this release, or the release made for that contract")
    names = {f.name for f in fields(kind)} - (set(EXAM_FIELDS) if kind is WeeklyContract else set())
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    contract = kind(**data)
    if kind is WeeklyContract:
        check_weekly(contract, path)
    return contract


NOT_REGISTERED = "this contract names no netuid: the subnet is not registered yet"


def subnet(contract, netuid: int | None, network: str | None) -> tuple[str, int]:
    """The network and subnet a command runs on: those the command line names, else the contract's. One of the two
    given without the other must be the contract's own, since a subnet id names another subnet on another network:
    so neither `--netuid` nor `--network` alone can take a command from the contract's subnet to another network's.
    A contract that names no netuid runs on no chain, whatever the command line names: its subnet is not registered
    yet, and a subnet id given by hand would be someone else's. Every command that reads or writes a chain asks this
    first. Raises ValueError."""
    if contract.netuid is None:
        raise ValueError(NOT_REGISTERED)
    alone = (netuid is None) != (network is None)
    if alone and (netuid not in (None, contract.netuid) or network not in (None, contract.network)):
        given, wanted = (f"--netuid {netuid}", "--network") if netuid is not None else (
            f"--network ({_shown(network)})", "--netuid")
        raise ValueError(f"{given} needs {wanted} as well: {contract.version} names subnet {contract.netuid} on "
                         f"{contract.network}")
    network = contract.network if network is None else network
    if not is_network(network):
        raise ValueError(f"--network must be {NETWORK_RULE} (a node's address goes to --chain-endpoint), got "
                         f"{_shown(network)}")
    return network, contract.netuid if netuid is None else netuid


def _shown(network) -> str:
    """What a message may say of a --network value: never the value itself, whatever its shape, since an address
    can carry a provider's key into a log and a bare key can look like a network's name: "an address (ws://...)" for
    a node's address, else only its length."""
    if isinstance(network, str) and network.lower().startswith(("ws://", "wss://")):
        return "an address (ws://...)"
    return f"a value of {len(network) if isinstance(network, str) else 0} characters"


def check_weekly(contract: WeeklyContract, path="contract") -> None:
    """Refuse a weekly contract whose numbers cannot describe a week."""
    day, problems = 86400, []
    if not is_network(contract.network):
        problems.append(f"network must be {NETWORK_RULE}")
    if contract.netuid is not None and (type(contract.netuid) is not int or not 0 <= contract.netuid <= 65535):
        problems.append("netuid must be null or a subnet id")
    if contract.round_seconds <= 0 or contract.round_seconds % day or contract.round_offset_seconds % day:
        problems.append("round_seconds and round_offset_seconds must be whole days, so no day is in two weeks")
    if not 0 <= contract.round_offset_seconds < contract.round_seconds:
        problems.append("round_offset_seconds must be inside one round")
    if not 0 < contract.settle_seconds < contract.round_seconds:
        problems.append("settle_seconds must be above 0 and below round_seconds")
    if contract.first_week is not None and (type(contract.first_week) is not int or contract.first_week < 0):
        problems.append("first_week must be null (closed) or a week number, as weekly.week_of counts them")
    if type(contract.submission_fee_gamma) is not int or contract.submission_fee_gamma < MIN_GAMMA:
        problems.append(f"submission_fee_gamma must be a whole number of 10^-9 gamma, at least {MIN_GAMMA} (0.1 gamma, "
                        "the least the chain spends)")
    if contract.submission_service is not None and not is_ss58(contract.submission_service, SS58_PREFIX):
        problems.append(f"submission_service must be null or an SS58 address of the network's prefix, {SS58_PREFIX}")
    if contract.first_week is not None and contract.submission_service is None:
        problems.append("a contract that sets first_week must name submission_service: without it nothing is paid")
    if type(contract.submissions_per_day) is not int or contract.submissions_per_day < 1:
        problems.append("submissions_per_day must be at least 1")
    if type(contract.exam_documents) is not int or contract.exam_documents < 1:
        problems.append("exam_documents must be at least 1")
    if type(contract.margin) not in (int, float) or not -1 < contract.margin < 1:
        problems.append("margin must be a number between -1 and 1")
    if contract.pay not in ("score", "gain"):
        problems.append('pay must be "score" or "gain"')
    for name in ("bootstrap_hotkey", "bootstrap_coldkey", "provider_validator"):
        if getattr(contract, name) is not None and not is_ss58(getattr(contract, name), SS58_PREFIX):
            problems.append(f"{name} must be null or an SS58 address of the network's prefix, {SS58_PREFIX}")
    if (contract.bootstrap_hotkey is None) != (contract.bootstrap_coldkey is None):
        problems.append("bootstrap_hotkey and bootstrap_coldkey must both be null or both be given")
    elif contract.bootstrap_hotkey is not None and contract.bootstrap_hotkey == contract.bootstrap_coldkey:
        problems.append("bootstrap_hotkey and bootstrap_coldkey must be different keys")
    if contract.provider_validator is not None and contract.provider_validator in (contract.bootstrap_hotkey,
                                                                                   contract.bootstrap_coldkey):
        problems.append("provider_validator must be another key than the bootstrap keys")
    if type(contract.data_share) is not float or not 0 < contract.data_share < 1:
        problems.append("data_share must be a number above 0 and below 1")
    if not problems and (contract.exam_documents * contract.max_seconds_per_document
                         > contract.max_seconds_per_evaluation):
        problems.append("max_seconds_per_evaluation must give every document of a week's exam its "
                        "max_seconds_per_document")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


def with_exam(contract: WeeklyContract, path: Path | str) -> WeeklyContract:
    """The contract with the exam's make-up from the subnet owner's exam file: a JSON object of `contract`, the
    version it is made for, and EXAM_FIELDS. A file that cannot be read raises OSError; one of another contract, of
    any other fields, or whose exam does not hold the contract's exam_documents raises ValueError. There is no
    default: without the file no week can be drawn."""
    if not isinstance(contract, WeeklyContract):
        raise ValueError(f"{contract.version} has no weekly exam")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:  # not JSON, or not UTF-8
        raise ValueError(f"{path}: not an exam file ({exc})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not an exam file")
    names = {"contract", *EXAM_FIELDS}
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    if data["contract"] != contract.version:
        raise ValueError(f"{path} is the exam of {data['contract']!r}, not of {contract.version}")
    problems, tiers, most, captures = [], data["exam_tiers"], data["documents_per_tier"], data["exam_captures"]
    if (not isinstance(tiers, list) or not tiers or any(type(t) is not int or not 1 <= t <= MAX_TIER for t in tiers)
            or len(set(tiers)) != len(tiers)):
        problems.append(f"exam_tiers must list distinct tiers from 1 to {MAX_TIER}")
    if not isinstance(data["exam_country"], str) or not data["exam_country"]:
        problems.append("exam_country must name a country")
    if type(most) is not int or most < 1:
        problems.append("documents_per_tier must be at least 1")
    if (not isinstance(captures, list) or not isinstance(tiers, list) or len(captures) != len(tiers)
            or any(type(n) is not int or type(most) is not int or not 0 <= n <= most for n in captures)):
        problems.append("exam_captures must give, for each of exam_tiers in order, how many of its "
                        "documents_per_tier documents are scans or photos: from 0 to documents_per_tier")
    if not problems and len(tiers) * most != contract.exam_documents:
        problems.append(f"its exam holds {len(tiers) * most} documents, and {contract.version} has exam_documents "
                        f"{contract.exam_documents}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return replace(contract, **{name: data[name] for name in EXAM_FIELDS})


# contract-v2.0: the world-model competition. Read only by load_world, never by load: no running validator reads it.
WORLD_PATH = Path(__file__).resolve().parent.parent / "contract-v2.0.json"
WORLD_VERSION = "contract-v2.0"
WORLD_TRACKS = ("T1", "T2", "T3", "T4")
WORLD_TESTS_PER_SLOT = len(WORLD_TRACKS)   # one test per hotkey slot and track: the family test_z covers
PPM = 10 ** 6
_DECIMAL = re.compile(r"(0|[1-9][0-9]*)\.[0-9]+")
_STRATUM_GROUP = re.compile(r"[a-z0-9]{1,16}")   # as a case set's manifest writes groups
_MADE = object()   # only load_world passes it: a WorldContract built anywhere else is refused (pay.py takes no other)
_LOADED: dict = {}  # id -> (the contract, its field values): what load_world made, compared by identity in check_world
_NO_COPY = "a WorldContract is not pickled or copied: call contract.load_world on the same file where it is needed"
WORLD_MAX_DEPTH = 8     # arrays and objects nested in a contract-v2.0 file (it needs 4: tracks > T3 > strata > key)
HORIZON_MAX = 10 ** 6   # a T3 stratum's horizon is a whole number of days from 1 to HORIZON_MAX - 1 (pay.py reads it)
ANSWER_LIMITS = ("answer_max_bytes", "answer_max_depth", "answer_max_number_chars", "answer_max_string_chars",
                 "answer_max_keys")
# The run and the week: null until fixed (most need the reference model and the scoring machine measured), and every one
# is fixed before any pay, as the answer limits are.
SECONDS_FIELDS = ("fetch_seconds", "chain_hold_seconds", "hub_hold_seconds")
# The run of one pack: each field's least and most value, and its unit. The bounds are wide of the values the runner is
# designed for, and narrow enough that a slip (a size in the wrong unit, a deadline in seconds for milliseconds) fails.
RUN_BOUNDS = {"case_ms": (10, 60_000, "whole milliseconds"), "start_seconds": (1, 300, "whole seconds"),
              "pack_memory_bytes": (2 ** 26, 2 ** 34, "bytes"), "pack_scratch_bytes": (0, 2 ** 30, "bytes"),
              "champions_max": (0, 8, "a whole number"), "pack_max_bytes": (2 ** 20, 2 ** 30, "bytes"),
              "pack_max_params": (1, 2 ** 28, "a whole number")}
RUN_FIELDS = ("case_ms", "start_seconds", "pack_memory_bytes", "pack_threads", "pack_scratch_bytes",
              "fetch_seconds", "champions_max", "arch", "pack_max_bytes", "pack_max_params", "machine_class",
              "public_score_decimals", "settle_bound_seconds", "chain_hold_seconds", "hub_hold_seconds", "pack_key")
SECONDS_MAX = 10 ** 7          # about 116 days: more than any wait a week can hold
ARCH_MAX = 8                   # reference models listed at once
DECIMALS_MAX = 6               # a public score never shows more than the record's millionths
GRACE_BLOCKS_MAX = 7200        # one day of 12-second blocks
PROBE_FIELDS = ("probe_cases", "probe_min_valid", "probe_digest", "divergence_version", "copy_ratio_ppm",
                "close_ratio_ppm", "probe_gap", "probe_floor_ppm", "public_refs")
PROBE_CASES_MAX = 4096
PUBLIC_REFS_MAX = 64
_DIVERGENCE = re.compile(r"[a-z0-9][a-z0-9-]{0,31}/[1-9][0-9]{0,5}")
_REF_NAME = re.compile(r"base|neutral|panel:[A-Za-z0-9][A-Za-z0-9_-]{0,31}"
                       r"|kit:[a-z0-9][a-z0-9_-]{0,31}/[1-9][0-9]{0,5}:(mean|[1-9][0-9]{0,5})")
SWITCHES = {"tested_pack": ("last", "best_exam"), "exam_reveal": ("scored", "close"),
            "settle_overrun": ("carry", "fail"), "pack_keys_public": ("never", "at_settle")}
_ARCH = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}/[1-9][0-9]{0,5}")   # a reference model: <id>/<version>
_MACHINE = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}")
_KEY = re.compile(r"[0-9a-f]{64}")
POOL_LIST_WEEKS = 52        # a pool list commits 52 weeks: to_week = from_week + 51
POOL_LISTS_MAX = 64         # entries of pool_lists
WEEK_MAX = 10 ** 6 - 1      # the greatest week number a week file holds (weekrecord)


@dataclass(frozen=True)
class Supersedes:
    """What a superseding pool list replaces: the replaced list's sha-256, and the sha-256 of the bytes of the
    supersession record (invoera-pool-supersede/1, invoera/poolfiles.py)."""
    list_sha256: str
    record_sha256: str


@dataclass(frozen=True)
class PoolList:
    """One entry of pool_lists: the pool list `list_sha256` commits the weeks from_week to to_week (52 weeks);
    `supersedes` None, or the list it replaces from from_week on (docs/world-contract.md)."""
    from_week: int
    to_week: int
    list_sha256: str
    supersedes: Supersedes | None
# X25519 (RFC 7748): a public key is the u-coordinate, 32 bytes little-endian. A canonical one is below p. The five
# canonical u of small order (order dividing 8, on the curve or its twist) are the group's structure, not guesses: the
# list of D. J. Bernstein's "Which Curve25519 public keys are weak?" (cr.yp.to/ecdh.html) and libsodium's has_small_order,
# less their non-canonical forms (at or above p, refused by the range). tests/test_pay.py derives the set again.
X25519_P = 2 ** 255 - 19
X25519_SMALL_ORDER = frozenset({
    0, 1, X25519_P - 1,
    325606250916557431795983626356110631294008115727848805560023387167927233504,
    39382357235489614581723060781553021112529911719440698176882885853963445705823})


@dataclass(frozen=True)
class WorldContract:
    """contract-v2.0. Every number is an integer, a decimal string or null: the file holds no JSON float, so every
    validator reads the same values. Fixed at a week's first block for the whole week.

    It is not pickled or copied, on purpose (TypeError): only the object load_world made in this process passes
    check_world, so a copy could never be paid on. A process that needs the contract calls load_world on the same
    file."""
    version: str
    netuid: int | None              # None until the subnet is registered
    network: str
    # Weeks follow the chain's clock, as in contract-v1.4.
    round_seconds: int
    round_offset_seconds: int
    settle_seconds: int
    first_week: int | None          # the first week anyone is paid by score; null: closed, all to the base-model miner
    # Submissions, as in contract-v1.4.
    submission_fee_gamma: int
    submission_service: str | None
    submissions_per_day: int
    # Pay (invoera/pay.py).
    data_share_ppm: int             # the data providers' part of the miner emission, in parts per million
    test_z: str                     # the one-sided normal quantile of the lower bound, a decimal string
    test_quantile: str              # "normal"
    test_family_alpha: str          # the chance, a decimal string, that any of test_slots x 4 tests pays on luck
    test_slots: int                 # the hotkey slots the family covers: test_z is at least its Bonferroni value
    min_gain_micro: int             # the least gain, in 10^-6 of skill, that earns anything
    tracks: dict                    # "T1".."T4" -> {"weight_ppm", "g_full_micro", "strata"}; a track pays when its
                                    # weight and G_full are set. strata: the strata every week's set must hold on it,
                                    # [group] or, on T3, [group, horizon]; no "cold" one if it has no cold cases
    bar_rule: str                   # how a hotkey's reference is chosen: "panel" now, "champion" before any pay
    min_worlds_per_stratum: int     # a track with a smaller stratum pays nobody that week
    min_confirm_worlds: int | None  # the least confirmation worlds a week's pool may hold; the pool's recipe sets it
    provider_cap_ppm: int           # the most one data provider gets, in ppm of the providers' part
    provider_full_bweeks: int       # the business-weeks that earn a provider the cap
    # The answer parser's limits; null until fixed, and every one is fixed before any pay.
    answer_max_bytes: int | None
    answer_max_depth: int | None
    answer_max_number_chars: int | None
    answer_max_string_chars: int | None
    answer_max_keys: int | None
    # The run of one pack: its budgets and limits. Null until measured; every one is set before any pay.
    case_ms: int | None             # the deadline of one reply, in milliseconds; a run's is case_ms x cases + start
    start_seconds: int | None       # the time a runner has to load the pack and say it is ready
    pack_memory_bytes: int | None   # the memory of a runner's whole process group
    pack_threads: int | None        # the threads a runner is given: 1 (fixed, so a reply is the same on every run)
    pack_scratch_bytes: int | None  # the size of a runner's own writable folder
    fetch_seconds: int | None       # how long a pack may stay unreadable on the hub before it fails (fetch)
    champions_max: int | None       # K: the most champions one tested pack is measured against, besides the bar
    arch: tuple | None              # the reference models a pack may be weights for: ((<id>/<version>, spec sha-256),)
    pack_max_bytes: int | None      # the most bytes of a pack's files, in all
    pack_max_params: int | None     # the most parameters (array elements) a pack may hold
    machine_class: str | None       # the machine the seconds above are measured on
    # The week (the validator's week; docs/world-contract.md).
    publish_grace_blocks: int       # blocks after a commitment's block before a validator first fetches the pack
    public_score_decimals: int | None   # the decimals of a public exam score; null until fixed
    tested_pack: str                # "last": a hotkey's last ready pack is tested; "best_exam": its best by the exam
    exam_reveal: str                # "scored": an exam score is shown once computed; "close": once the week closes
    settle_overrun: str             # past settle_bound_seconds: "carry" (row to the base, earners paid later) or "fail"
    settle_bound_seconds: int | None    # from the closing block: when a week not yet settled meets settle_overrun
    chain_hold_seconds: int | None  # how long a second chain source's disagreement may hold the settle
    hub_hold_seconds: int | None    # how long a hub-wide outage may hold the freeze of the tested packs
    pack_keys_public: str           # "never": the packs' content keys are never published; "at_settle": after the record
    pack_key: str | None            # the validator's X25519 public key, 64 hex: packs are encrypted to it
    # The pool lists, oldest first (PoolList; list_in_force): null only while the competition is closed.
    pool_lists: tuple | None
    # The duplicate check at submission (invoera.dupcheck): null until measured, all set before any pay.
    probe_cases: int | None         # the secret probe cases every pack's signature is made on
    probe_min_valid: int | None     # the least probe cases two packs must both answer for one to copy the other
    probe_digest: str | None        # sha-256 of the probe files (dupcheck.probe_digest): a verdict runs only on them
    divergence_version: str | None  # the distance's definition (dupcheck.DIVERGENCE_VERSION)
    copy_ratio_ppm: int | None      # r below this, in ppm: the same model
    close_ratio_ppm: int | None     # r below this, in ppm: close (measured against the earlier pack)
    probe_gap: object | None        # {paying track: G_t}, a scale constant the subnet owner measures for each contract
                                    # version, as the shortest decimal text of a float64
    probe_floor_ppm: int | None     # c, in ppm: a pack's scale is never below c times its distance to the reference
    public_refs: object | None      # {sha-256: public name}: the public models (base, neutral, panel:<m>, kit:<a>:<n>)
    _digest: str = field(default="", repr=False, compare=False)    # of the values load_world read
    _made: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._made is not _MADE:
            raise ValueError("a WorldContract comes only from contract.load_world")

    def __reduce__(self):            # pickle, copy.copy and copy.deepcopy all reach it through object.__reduce_ex__
        raise TypeError(_NO_COPY)


def bonferroni_z(alpha: Fraction, tests: int) -> Fraction:
    """The one-sided normal quantile at 1 - alpha / tests, the least test_z for that family. A float computation
    (statistics.NormalDist) used only to refuse a contract: the contract's own z is what pay uses. For a port: a z
    within about 1e-15 of the bound could load on one machine and not another; keep test_z well clear of it."""
    return Fraction(NormalDist().inv_cdf(1 - float(alpha) / tests))


def _strata_ok(track: str, strata) -> bool:
    if not isinstance(strata, list) or not strata:
        return False
    seen = set()
    for key in strata:
        size = 2 if track == "T3" else 1
        if (not isinstance(key, list) or len(key) != size or not isinstance(key[0], str)
                or _STRATUM_GROUP.fullmatch(key[0]) is None or (size == 2 and not _whole(key[1], 1, HORIZON_MAX - 1))):
            return False
        seen.add(tuple(key))
    return len(seen) == len(strata) and any(key[0] != "cold" for key in strata)


def _no_float(text):
    raise ValueError(f"a JSON float ({text}): every number in {WORLD_VERSION} is an integer or a decimal string")


def x25519_key_ok(key) -> bool:
    """Whether key is a canonical X25519 public key of large order, as 64 lowercase hex digits."""
    if not (isinstance(key, str) and _KEY.fullmatch(key)):
        return False
    u = int.from_bytes(bytes.fromhex(key), "little")
    return u < X25519_P and u not in X25519_SMALL_ORDER


def _no_repeat(pairs):
    out = {}
    for name, value in pairs:
        if name in out:
            raise ValueError(f"a key repeated in one object ({name[:40]!r}): {WORLD_VERSION} is canonical")
        out[name] = value
    return out


def _arch_ok(arch) -> bool:
    if not (isinstance(arch, list) and 1 <= len(arch) <= ARCH_MAX):
        return False
    if not all(isinstance(p, list) and len(p) == 2 and all(isinstance(v, str) for v in p) for p in arch):
        return False
    return (all(_ARCH.fullmatch(i) and _KEY.fullmatch(h) for i, h in arch)
            and len({i for i, _ in arch}) == len(arch))


def _whole(value, least: int, most: int | None = None) -> bool:
    return type(value) is int and value >= least and (most is None or value <= most)


def load_world(path: Path | str = WORLD_PATH) -> WorldContract:
    """The contract-v2.0 in the file, checked: anything the pay rule could not run on exactly is refused
    (ValueError, all problems in one line)."""
    text = Path(path).read_text(encoding="utf-8")
    if _nesting(text) > WORLD_MAX_DEPTH:
        raise ValueError(f"{path}: arrays and objects nested deeper than {WORLD_MAX_DEPTH}")
    try:
        data = json.loads(text, parse_float=_no_float, parse_constant=_no_float, object_pairs_hook=_no_repeat)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    if not isinstance(data, dict) or data.get("version") != WORLD_VERSION:
        raise ValueError(f"{path}: not a {WORLD_VERSION} file")
    names = {f.name for f in fields(WorldContract)} - {"_made", "_digest"}
    missing, unknown = sorted(names - data.keys()), sorted(data.keys() - names)
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    problems = world_problems(data)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    tracks = MappingProxyType({
        name: MappingProxyType({"weight_ppm": t["weight_ppm"], "g_full_micro": t["g_full_micro"],
                                "strata": None if t["strata"] is None else tuple(tuple(k) for k in t["strata"])})
        for name, t in data["tracks"].items()})
    arch = None if data["arch"] is None else tuple(tuple(p) for p in data["arch"])
    lists = None if data["pool_lists"] is None else tuple(
        PoolList(e["from_week"], e["to_week"], e["list_sha256"],
                 None if e["supersedes"] is None else Supersedes(e["supersedes"]["list_sha256"],
                                                                 e["supersedes"]["record_sha256"]))
        for e in data["pool_lists"])
    frozen = {name: None if data[name] is None else MappingProxyType(dict(data[name]))
              for name in ("probe_gap", "public_refs")}
    contract = WorldContract(**{**data, "tracks": tracks, "arch": arch, "pool_lists": lists, **frozen},
                             _digest=_world_digest(data), _made=_MADE)
    _LOADED[id(contract)] = (contract, tuple(getattr(contract, f.name) for f in fields(WorldContract)))
    return contract


def _nesting(text: str) -> int:
    """The deepest nesting of brackets outside JSON strings in text, counted without recursion, so a deeply nested
    file is refused with a message of ours before the json module (which recurses) reads it."""
    depth = deepest = 0
    in_string = escaped = False
    for c in text:
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif c in "]}":
            depth -= 1
    return deepest


def _world_digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _thawed(contract: WorldContract) -> dict:
    data = {f.name: getattr(contract, f.name) for f in fields(WorldContract) if f.name not in ("_made", "_digest")}
    data["tracks"] = {name: {"weight_ppm": t["weight_ppm"], "g_full_micro": t["g_full_micro"],
                             "strata": None if t["strata"] is None else [list(k) for k in t["strata"]]}
                      for name, t in data["tracks"].items()}
    data["pool_lists"] = pool_lists_value(contract)
    for name in ("probe_gap", "public_refs"):
        data[name] = None if data[name] is None else dict(data[name])
    return data


def pool_lists_value(contract: WorldContract):
    """The contract's pool_lists as the file holds them (lists and dicts), or None: what pool_lists_sha256 hashes."""
    if contract.pool_lists is None:
        return None
    return [{"from_week": e.from_week, "to_week": e.to_week, "list_sha256": e.list_sha256,
             "supersedes": None if e.supersedes is None else {"list_sha256": e.supersedes.list_sha256,
                                                              "record_sha256": e.supersedes.record_sha256}}
            for e in contract.pool_lists]


def list_in_force(pool_lists, week: int) -> PoolList | None:
    """The entry of `pool_lists` (a WorldContract's) in force for `week`: of the entries whose weeks hold it, the one
    with the greatest from_week; None when no entry holds it. A superseding entry counts only with its notice on
    chain, which the week's open checks (invoera/weekopen.py); this function does not."""
    found = None
    for entry in pool_lists or ():
        if entry.from_week <= week <= entry.to_week and (found is None or entry.from_week > found.from_week):
            found = entry
    return found


def _pool_lists_problems(value) -> list[str]:
    """Why a pool_lists value cannot be read: empty when it can (docs/world-contract.md, "The pool lists")."""
    if value is None:
        return []
    if not isinstance(value, list) or not 1 <= len(value) <= POOL_LISTS_MAX:
        return [f"pool_lists must be null or a list of 1 to {POOL_LISTS_MAX} entries"]
    keys, superseding = {"from_week", "to_week", "list_sha256", "supersedes"}, {"list_sha256", "record_sha256"}
    for e in value:
        if not (isinstance(e, dict) and set(e) == keys and _whole(e["from_week"], 0, WEEK_MAX)
                and _whole(e["to_week"], 0) and isinstance(e["list_sha256"], str)
                and _KEY.fullmatch(e["list_sha256"]) is not None
                and (e["supersedes"] is None or (isinstance(e["supersedes"], dict)
                                                 and set(e["supersedes"]) == superseding
                                                 and all(isinstance(e["supersedes"][k], str)
                                                         and _KEY.fullmatch(e["supersedes"][k]) is not None
                                                         for k in superseding)))):
            return ["each pool_lists entry must be {from_week, to_week, list_sha256, supersedes}: a week number, "
                    "64 lowercase hex digits, and null or {list_sha256, record_sha256}"]
    problems = []
    if any(e["to_week"] != e["from_week"] + POOL_LIST_WEEKS - 1 for e in value):
        problems.append(f"each pool list must commit {POOL_LIST_WEEKS} weeks: to_week = from_week + "
                        f"{POOL_LIST_WEEKS - 1}")
    starts = [e["from_week"] for e in value]
    if starts != sorted(set(starts)):
        problems.append("pool_lists must be sorted by from_week, each from_week once")
    shas = [e["list_sha256"] for e in value]
    if len(set(shas)) != len(shas):
        problems.append("a list_sha256 is named by two pool_lists entries")
    for i, e in enumerate(value):
        earlier = value[:i]
        if e["supersedes"] is None:
            if any(e["from_week"] <= old["to_week"] for old in earlier):
                problems.append(f"the pool list from week {e['from_week']} supersedes nothing, so it must start after "
                                "every earlier list ends")
            continue
        named = [old for old in earlier if old["list_sha256"] == e["supersedes"]["list_sha256"]]
        if not named:
            problems.append(f"the pool list from week {e['from_week']} supersedes a list no earlier entry names")
            continue
        in_force = max((old for old in earlier if old["from_week"] <= e["from_week"] <= old["to_week"]),
                       key=lambda old: old["from_week"], default=None)
        if in_force is not named[0]:
            problems.append(f"the pool list from week {e['from_week']} must supersede the list in force at that week, "
                            "after that list's own from_week")
    return problems


def check_world(contract: WorldContract) -> None:
    """Refuse a WorldContract that load_world did not make, or whose values are not the ones it read: its `tracks` are
    read-only, every field must still hold the very object load_world put there (compared by identity, so a value
    swapped in is refused before any of it is read, and no code of the caller's runs here), and a digest of every value
    is compared, so a contract changed after loading by any route (in place, or by dataclasses.replace) is refused.
    pay.py asks this on every call."""
    if type(contract) is not WorldContract or contract._made is not _MADE:
        raise ValueError("a WorldContract comes only from contract.load_world")
    made = _LOADED.get(id(contract))
    if made is None or made[0] is not contract or len(made[1]) != len(fields(WorldContract)) or not all(
            getattr(contract, f.name) is value for f, value in zip(fields(WorldContract), made[1])):
        raise ValueError("this WorldContract's values are not the ones contract.load_world read")
    try:
        same = _world_digest(_thawed(contract)) == contract._digest
    except (TypeError, KeyError, AttributeError, ValueError):
        same = False
    if not same:
        raise ValueError("this WorldContract's values are not the ones contract.load_world read")


def world_problems(data: dict) -> list[str]:
    """Every reason the contract-v2.0 values in `data` cannot be paid on: empty when there is none."""
    day, problems = 86400, []
    if not is_network(data["network"]):
        problems.append(f"network must be {NETWORK_RULE}")
    if data["netuid"] is not None and not _whole(data["netuid"], 0, 65535):
        problems.append("netuid must be null or a subnet id")
    clock = (data["round_seconds"], data["round_offset_seconds"], data["settle_seconds"])
    if not all(_whole(v, 0) for v in clock):
        problems.append("round_seconds, round_offset_seconds and settle_seconds must be whole seconds")
    else:
        week, offset, settle = clock
        if week <= 0 or week % day or offset % day or not 0 <= offset < week:
            problems.append("round_seconds and round_offset_seconds must be whole days, the offset inside one round")
        if not 0 < settle < week:
            problems.append("settle_seconds must be above 0 and below round_seconds")
    if data["first_week"] is not None and not _whole(data["first_week"], 0):
        problems.append("first_week must be null (closed) or a week number")
    if not _whole(data["submission_fee_gamma"], MIN_GAMMA):
        problems.append(f"submission_fee_gamma must be a whole number of 10^-9 gamma, at least {MIN_GAMMA}")
    if data["submission_service"] is not None and not is_ss58(data["submission_service"], SS58_PREFIX):
        problems.append(f"submission_service must be null or an SS58 address of the network's prefix, {SS58_PREFIX}")
    if not _whole(data["submissions_per_day"], 1):
        problems.append("submissions_per_day must be at least 1")
    if not _whole(data["data_share_ppm"], 1, PPM - 1):
        problems.append("data_share_ppm must be a whole number from 1 to 999999")
    if data["test_quantile"] != "normal":
        problems.append('test_quantile must be "normal"')
    alpha, z, slots = data["test_family_alpha"], data["test_z"], data["test_slots"]
    if not isinstance(alpha, str) or not _DECIMAL.fullmatch(alpha) or not 0 < Fraction(alpha) < 1:
        problems.append("test_family_alpha must be a decimal string above 0 and below 1")
    elif not _whole(slots, 1):
        problems.append("test_slots must be at least 1")
    elif not isinstance(z, str) or not _DECIMAL.fullmatch(z):
        problems.append("test_z must be a decimal string")
    elif Fraction(z) < bonferroni_z(Fraction(alpha), slots * WORLD_TESTS_PER_SLOT):
        least = float(bonferroni_z(Fraction(alpha), slots * WORLD_TESTS_PER_SLOT))
        problems.append(f"test_z {z} is under {least:.4f}, the Bonferroni value for {slots} slots x "
                        f"{WORLD_TESTS_PER_SLOT} tracks at family alpha {alpha}")
    delta = data["min_gain_micro"]
    if not _whole(delta, 1):
        problems.append("min_gain_micro must be at least 1")
    tracks = data["tracks"]
    if not isinstance(tracks, dict) or sorted(tracks) != list(WORLD_TRACKS):
        problems.append(f"tracks must give exactly {', '.join(WORLD_TRACKS)}")
        tracks = {}
    for name, track in sorted(tracks.items()):
        if not isinstance(track, dict) or sorted(track) != ["g_full_micro", "strata", "weight_ppm"]:
            problems.append(f"tracks.{name} must give exactly weight_ppm, g_full_micro and strata")
            continue
        strata = track["strata"]
        if strata is not None and not _strata_ok(name, strata):
            problems.append(f"tracks.{name}.strata must be null or distinct strata, each [group]"
                            + (f" and a horizon, [group, days], days from 1 to {HORIZON_MAX - 1}"
                               if name == "T3" else "")
                            + ", groups of 1 to 16 lowercase letters or digits, at least one not \"cold\"")
        weight, full = track["weight_ppm"], track["g_full_micro"]
        if weight is not None and not _whole(weight, 1, PPM):
            problems.append(f"tracks.{name}.weight_ppm must be null or a whole number from 1 to 1000000")
        if full is not None and not (_whole(full, 1) and _whole(delta, 1) and full > delta):
            problems.append(f"tracks.{name}.g_full_micro must be null or above min_gain_micro")
    if data["bar_rule"] not in ("panel", "champion"):
        problems.append('bar_rule must be "panel" or "champion"')
    if not _whole(data["min_worlds_per_stratum"], 2):
        problems.append("min_worlds_per_stratum must be at least 2")
    confirm = data["min_confirm_worlds"]
    if confirm is not None and not (_whole(confirm, 2) and _whole(data["min_worlds_per_stratum"], 2)
                                    and confirm >= data["min_worlds_per_stratum"]):
        problems.append("min_confirm_worlds must be null or at least min_worlds_per_stratum")
    if not _whole(data["provider_cap_ppm"], 1, PPM):
        problems.append("provider_cap_ppm must be a whole number from 1 to 1000000")
    if not _whole(data["provider_full_bweeks"], 1):
        problems.append("provider_full_bweeks must be at least 1")
    for name in ANSWER_LIMITS:
        if data[name] is not None and not _whole(data[name], 1):
            problems.append(f"{name} must be null or at least 1")
    for name in SECONDS_FIELDS:
        if data[name] is not None and not _whole(data[name], 1, SECONDS_MAX):
            problems.append(f"{name} must be null or whole seconds from 1 to {SECONDS_MAX}")
    for name, (least, most, unit) in RUN_BOUNDS.items():
        if data[name] is not None and not _whole(data[name], least, most):
            problems.append(f"{name} must be null or {unit} from {least} to {most}")
    memory, pack_bytes = data["pack_memory_bytes"], data["pack_max_bytes"]
    if _whole(memory, 1) and _whole(pack_bytes, 1) and memory < 4 * pack_bytes:
        problems.append("pack_memory_bytes must be at least 4 x pack_max_bytes")
    if data["pack_threads"] not in (None, 1) or type(data["pack_threads"]) is bool:
        problems.append("pack_threads must be null or 1: a reply's bytes are fixed for one thread")
    if data["arch"] is not None and not _arch_ok(data["arch"]):
        problems.append(f"arch must be null or a list of 1 to {ARCH_MAX} pairs [<id>/<version>, spec sha-256]: an id "
                        "of 1 to 32 lowercase letters, digits, _ or -, a version number, 64 lowercase hex digits, "
                        "no id twice")
    machine = data["machine_class"]
    if machine is not None and not (isinstance(machine, str) and _MACHINE.fullmatch(machine)):
        problems.append("machine_class must be null or 1 to 32 lowercase letters, digits, ., _ or -")
    if not _whole(data["publish_grace_blocks"], 1, GRACE_BLOCKS_MAX):
        problems.append(f"publish_grace_blocks must be a whole number from 1 to {GRACE_BLOCKS_MAX}")
    decimals = data["public_score_decimals"]
    if decimals is not None and not _whole(decimals, 0, DECIMALS_MAX):
        problems.append(f"public_score_decimals must be null or a whole number from 0 to {DECIMALS_MAX}")
    for name, allowed in SWITCHES.items():
        if data[name] not in allowed:
            problems.append(f"{name} must be " + " or ".join(f'"{v}"' for v in allowed))
    bound = data["settle_bound_seconds"]
    if bound is not None:
        if not _whole(bound, 1, SECONDS_MAX):
            problems.append(f"settle_bound_seconds must be null or whole seconds from 1 to {SECONDS_MAX}")
        elif _whole(clock[0], 1) and _whole(clock[2], 1) and not clock[2] < bound < clock[0]:
            problems.append("settle_bound_seconds must be above settle_seconds and below round_seconds")
        else:
            for name in ("chain_hold_seconds", "hub_hold_seconds"):
                if _whole(data[name], 1) and not data[name] < bound:
                    problems.append(f"{name} must be below settle_bound_seconds")
    key = data["pack_key"]
    if key is not None and not x25519_key_ok(key):
        problems.append("pack_key must be null or an X25519 public key: 64 lowercase hex digits, a little-endian u "
                        "below 2^255 - 19, not one of the five of small order")
    if data["pack_keys_public"] == "at_settle" and key is None:
        problems.append('pack_keys_public "at_settle" needs pack_key')
    paying = [n for n, t in sorted(tracks.items()) if isinstance(t, dict)
              and t.get("weight_ppm") is not None and t.get("g_full_micro") is not None]
    if data["tested_pack"] == "best_exam" and not paying:
        problems.append('tested_pack "best_exam" needs a paying track (weight_ppm and g_full_micro set): '
                        "with none, every pack would rank the same and the first would be tested")
    problems += _pool_lists_problems(data["pool_lists"])
    problems += _probe_problems(data, paying)
    if data["first_week"] is not None:
        if data["bar_rule"] != "champion":
            problems.append('a contract that sets first_week must have bar_rule "champion": the panel bar pays '
                            "near-copies of one model once each")
        if not paying:
            problems.append("a contract that sets first_week must have a track with weight_ppm and g_full_micro")
        no_strata = [n for n in paying if tracks[n].get("strata") is None]
        if no_strata:
            problems.append(f"a contract that sets first_week must give the strata of {', '.join(no_strata)}")
        unset = [n for n in ("min_confirm_worlds", "submission_service", *ANSWER_LIMITS, *RUN_FIELDS, *PROBE_FIELDS,
                             "pool_lists") if data[n] is None]
        if unset:
            problems.append(f"a contract that sets first_week must set {', '.join(unset)}")
        if _whole(data["champions_max"], 0, 0):
            problems.append("a contract that sets first_week must set champions_max to at least 1: with none, a "
                            "near-copy of a champion is measured only against the bar, which pays the copier")
    return problems


def gap_ok(text) -> bool:
    """Whether text is a probe gap: a plain decimal (no sign, no exponent) above 0 that is the shortest text of its
    float64, so every validator reads the same number: "0.5", "1.25". Above 0, so that c x G, the scale used for a pack
    whose own scale is 0, is above 0 too."""
    if not (isinstance(text, str) and _DECIMAL.fullmatch(text)):
        return False
    value = float(text)
    return math.isfinite(value) and value > 0 and repr(value) == text


def _probe_problems(data: dict, paying: list) -> list[str]:
    """The duplicate check's fields: each null or in its range."""
    problems = []
    cases = data["probe_cases"]
    if cases is not None and not _whole(cases, 1, PROBE_CASES_MAX):
        problems.append(f"probe_cases must be null or a whole number from 1 to {PROBE_CASES_MAX}")
    least = data["probe_min_valid"]
    most = cases if _whole(cases, 1, PROBE_CASES_MAX) else PROBE_CASES_MAX
    if least is not None and not _whole(least, 1, most):
        problems.append("probe_min_valid must be null or a whole number from 1 to probe_cases")
    if data["probe_digest"] is not None and not (isinstance(data["probe_digest"], str)
                                                 and _KEY.fullmatch(data["probe_digest"])):
        problems.append("probe_digest must be null or 64 lowercase hex digits")
    version = data["divergence_version"]
    if version is not None and not (isinstance(version, str) and _DIVERGENCE.fullmatch(version)):
        problems.append("divergence_version must be null or <name>/<version>")
    for name in ("copy_ratio_ppm", "close_ratio_ppm", "probe_floor_ppm"):
        if data[name] is not None and not _whole(data[name], 1, PPM):
            problems.append(f"{name} must be null or a whole number from 1 to {PPM}")
    copy, close = data["copy_ratio_ppm"], data["close_ratio_ppm"]
    if _whole(copy, 1, PPM) and _whole(close, 1, PPM) and not copy < close:
        problems.append("copy_ratio_ppm must be below close_ratio_ppm")
    gap = data["probe_gap"]
    if gap is not None:
        if not isinstance(gap, dict) or not set(gap) <= set(WORLD_TRACKS):
            problems.append(f"probe_gap must be null or {{track: gap}} over {', '.join(WORLD_TRACKS)}")
        else:
            bad = sorted(t for t, v in gap.items() if not gap_ok(v))
            if bad:
                problems.append(f"probe_gap of {', '.join(bad)} must be a decimal string, above 0, finite, the "
                                "shortest text of its float64")
            missing = [t for t in paying if t not in gap]
            if missing:
                problems.append(f"probe_gap must give every paying track: {', '.join(missing)} missing")
    refs = data["public_refs"]
    if refs is not None:
        if not (isinstance(refs, dict) and 1 <= len(refs) <= PUBLIC_REFS_MAX
                and all(isinstance(k, str) and _KEY.fullmatch(k) for k in refs)
                and all(isinstance(v, str) and _REF_NAME.fullmatch(v) for v in refs.values())):
            problems.append(f"public_refs must be null or 1 to {PUBLIC_REFS_MAX} entries {{pack sha-256: public "
                            "name}}, a name base, neutral, panel:<member> or kit:<id>/<version>:<n or mean>")
        elif len(set(refs.values())) != len(refs) or list(refs.values()).count("base") != 1:
            problems.append("public_refs must name each public model once, the base model exactly once")
    return problems
