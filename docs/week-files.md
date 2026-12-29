# The world-model week's files

contract-v2.0's week leaves six files in the validator's week folder, each written once. `invoera/weekfiles.py` has a writer and a strict reader for each. No running validator writes them yet.

| File | Format | Written when | What it holds |
| --- | --- | --- | --- |
| `open-W.json` | `invoera-week-open/1` | the week opens | the pool list in force and the week's exam sets |
| `close-W.json` | `invoera-week-close/1` | the week's closing block is final | the slot list and the owner's coldkey at that block |
| `tested-W.json` | `invoera-week-tested/2` | every receipt up to the close has a final status | each hotkey's tested pack, its references and the champions' lineage |
| `confirm-W.json` | `invoera-week-confirm/1` | the confirmation sets are published and checked | the confirmation sets |
| `scores-W.json` | `invoera-week-scores/2` | every run is done | every loss the pay is computed from (private) |
| `week-W.json` | `invoera-week-record/2` | the week settles | the record, published exact |

The tested file is written before any confirmation byte exists, so no choice of a tested pack or a reference can depend on the confirmation.

## Rules every file follows

- **Canonical bytes:** one JSON object with sorted keys, no spaces and a final newline, as `weekrecord.canonical` writes it. A reader refuses any other bytes for the same content, a key repeated in one object, and a file over its size cap. The cap is checked before parsing.
- **Header:** every file holds `format`, `week`, `contract_version` (`contract-v2.0`), `subnet_tree`, `network` (the network's name: 1 to 32 of a-z, 0-9 and -, such as `finney`; the same rule as the contract's `network` and `--network`, `invoera.network.is_network`) and `netuid`. A reader is given the week, the tree, the network and the netuid it expects (the network and netuid of `contract.subnet()`), and refuses a file of another week, contract version, tree, network or subnet. A backup, a copy or another subnet's file is never read as this week's: the week number alone is the same on every network.
- **Values:**
  - every whole number is under 2^53 (2^53 itself is refused);
  - a sha-256 is 64 lowercase hex digits;
  - an address is SS58 with the network's prefix;
  - an exact fraction is `"p/q"` in lowest terms;
  - a loss is the text `float.hex` gives: for a finite float at least 0 in R0's and the panel's rows (the week's facts; no minus sign, so `-0x0.0p+0` is refused, as the pay rule reads them), for any float, `nan`, `inf` and `-inf` included, in a pack's or a champion's (the pay rule then zeroes that hotkey alone).
- **Closed code lists:** every code is one of the lists below. A hotkey's zero code (the tested file's `zero`, the record's `hotkeys`) is one of `weekfiles.HOTKEY_ZERO_CODES`: `weekpay.ZERO_CODES`, a pack refusal of `invoera/arch/pack.py` (`CODES`), or `pay.HOTKEY_CODES`.
- **No node identity:** no URL, host or key appears in any file; the validator's image is named by its digest only.

## open-W.json

| Field | Value |
| --- | --- |
| `list_sha256` | the pool list in force for the week |
| `exam_sha256` | the sha-256 of the pool's published exam record, `exam-W.json`'s bytes ([pool-files.md](pool-files.md)); null when none was published |
| `exam` | null, or why the week has no exam: `no-exam` (none published), `exam-refused` (a set refused), `exam-panel` (a set without its panel) |
| `sets` | `[{label, manifest_sha256, count}]`, sorted by label; empty exactly when `exam` is a code |

## close-W.json

| Field | Value |
| --- | --- |
| `closing_block` | `{number, hash}` of the week's closing block |
| `slots` | `[[uid, hotkey, coldkey]]` at that block, sorted by uid; no uid or hotkey twice |
| `owner_coldkey` | the subnet owner's coldkey at that block. The field is always present. It is null only when the chain shows no owner, and a week that pays then fails the pay check (code `files`) |
| `chain_source` | `own-node`, or `agreement` (two public endpoints: agreement, not proof) |
| `chain_disagreement` | whether a second source disagreed and the week went ahead on our own node's facts |

## tested-W.json

| Field | Value |
| --- | --- |
| `slots_sha256` | the sha-256 of the close file's `slots`, canonical |
| `rank_rule` | `last` or `best_exam`, the contract's `tested_pack` |
| `rank_fallback` | null, or why `best_exam` ranked as `last` this week: `no-exam`, `exam-panel` |
| `tested` | `[{hotkey, pack_sha256, block, event, fallback}]`, sorted by hotkey. `fallback` is null, or why this is not the hotkey's last ready pack: `refused`, `failed`, `fetch` |
| `zero` | `{hotkey: code}` for every slot hotkey without a tested pack |
| `references` | `{tested hotkey: ["bar", champion pack sha-256, ...]}`: the bar first, at most 8 champions. The hotkey's own tested pack appears only first, when another identity submitted that digest first; then the champions in the order of their `ranks` |
| `lineage` | `{champion sha-256: [its own champions, sorted]}`, exactly for the champions the references name, and holding only packs named next to that champion in some list (the only ones the pay rule reads) |
| `ranks` | `{pack sha-256: [tier, "numerator/denominator"]}`: the exact ranking input (tier 0, its strength over the bar in its last settled week; tier 1, the same from this week's exam only), the fraction in lowest terms, of exactly the champions taken by rank and each hotkey's strongest pack left out |
| `cut` | `{tested hotkey: [count, sha-256 or null]}`: how many packs the hotkey could be measured against, and the strongest one left out (null exactly when none was); each list's ranked champions and then that pack are in the order of their `ranks` |

Every count in the file is bounded by the slots alone: at most `champions_max` champions and `champions_max` + 1 ranked packs per tested hotkey, so no number of packs, close lists or identities makes a file the reader refuses.

Every slot hotkey is in exactly one of `tested` and `zero`. No two hotkeys have the same tested pack: the later receipt's is refused as a copy, and its hotkey is in `zero`.

`invoera/champions.py` (`references`) makes `references` and `lineage`. A name is the bar or a pack's sha-256, taken only from the validator's pack store and the duplicate check's stored verdicts and checked to be exactly 64 lowercase hex digits; nothing a miner writes becomes a name or a path. A hotkey's champions, at most `champions_max`: first its tested pack itself when another identity submitted that digest first (an exact copy is measured against what it copied, so its gain is 0); then the packs found close to its tested pack, strongest first by our own result (each pack's strength over the bar in its last settled week: the sum over the paying tracks of the track's weight times its gain over that week's bar divided by `g_full_micro`, unclipped, never the earned fraction against its own references; at an equal value, a pack with only this week's exam after it), ties to the earlier first receipt. However many packs are found, the hotkey takes the strongest that fit and the rest are left out; no count is ever a fault. A hotkey whose tested pack another identity submitted first, in any week, is put in `zero` with the code `copy` (`copies`) and never run, whether or not that pack may be a champion; the pay rule also zeroes as `copy` a tested hotkey whose list names its own tested pack. Never a pack the hotkey's own identity submitted first (its registration, kept with the receipt of its tested pack, so the packs it sent before a hotkey swap are its own: never a copy and never its champion; those of an earlier registration are another miner's), and never one the duplicate check marks as close to the base model or a panel model, or not above the bar. The hotkey's own earlier packs are walked through without being taken: the packs close to them join those found, so a model reached through one's own earlier pack is still measured against the model it came from. A close list names only packs received strictly earlier than the pack it is close to; any other name is dropped with a critical alert, so a later copier is never its original's champion. A champion the pack store does not hold is our fault. `run_champion` runs a champion from the store's copy only: a launch that fails before the runner is told to go, a runner that ends during its boot included, writes nothing to the journal and is tried again until the settle's deadline (then the settle is late, as our fault), never a refusal; every case's reply limit must be within the answer cap (ours otherwise, before anything starts); from go on, a pack fault, a reply over its case's limit (`oversize`) included, is retried once alone, and two make the champion incomplete.

## confirm-W.json

| Field | Value |
| --- | --- |
| `closing_block` | the close file's |
| `list_sha256` | the open file's |
| `confirm_sha256` | the sha-256 of the pool's published confirmation record, `pool-confirm-W.json`'s bytes ([pool-files.md](pool-files.md)) |
| `sets` | `[{label, manifest_sha256, count}]`, at least one |

## scores-W.json, format 2

| Field | Value |
| --- | --- |
| `cases` | `{case: {label, group}}`: each case once, in one set |
| `rows` | `{owner: [[case, track, h, part, loss]]}`, each owner's rows sorted, no (case, track, h, part) twice; `h` is the horizon in days on T3 and null on the other tracks |
| `runs` | `{owner: status}` for each pack and champion owner: `complete`, `incomplete` (a champion only) or `validator-crash` |
| `attempts` | `{owner: {label: [outcome, ...]}}`: on each set of the cases, how each complete attempt ended, in order, up to the one the role keeps. A pack runs once per set, so its attempts differ by set. The outcomes are the journal's (`done`, `exit`, `signal`, `memory`, `deadline`, `framing`, `oversize`) |
| `bars` | `{track: panel member}`: the bar's member on each track, which has rows |

The owners:
- `r0`: the reference model R0;
- `panel:<member>`: a member of the baseline panel ([panel-format.md](panel-format.md));
- `pack:<sha-256>`: a tested pack's kept attempt. That is its first attempt, or its second when the first ended on a deadline or memory fault and it was run again alone, unless our crashes cut that retry: then its first;
- `champion:<sha-256>`: a champion's kept attempt, its first that ended `done`.

A run is complete only when it is done on every set. A champion goes to `incomplete` before `validator-crash`; a tested pack with no kept attempt on some set goes to `validator-crash`. On each set a complete champion's last attempt ended `done`, and an incomplete one has two faulted attempts on some set. A tested pack keeps the answers it gave, so its run is never incomplete.

`invoera/weekscore.py` (`score_week`) makes this file's content from a sealed week: every case of every confirmation set, scored in separate worker processes from the answer index, the stored answer files and the set's stored panel files. A case an owner did not answer scores twice R0 on every part. A worker reports each step of a task (R0's side, each panel member, each answer), and each step must come within `ANSWER_SECONDS` (measured, in `invoera/weekscore.py`). When a worker fails on a task shared by several owners, each owner is scored alone. A worker that fails before it reaches the owner's answer (on our own case's side) is never held against the owner: the task runs once more, and a second such failure stops the settle as ours. An answer that, scored alone, runs past its time, makes the worker exit or gets a reply we refuse makes every case of that set void for its owner, at twice R0. That is the owner's own outcome, and it is the same whatever order the workers ran in. An answer on which the worker is killed by a signal (the box, out of memory; a return code of 129 to 192 from a shell in front of the worker counts as one) is run alone once more. If that is killed too, only that case is void for the owner, with a critical alert. A signal comes from the machine, not the answer, so a re-run of the week can differ from the first run on such a case; the write-once rule then refuses the second scores file, which is our fault and a late settle. Only bytes cross the workers' pipes (canonical JSON, losses as `float.hex`), never a pickled object. A row's loss is the case's parts of that (track, h, part) added with `math.fsum`. Each track's bar is the panel member with the best skill on its track over every case, computed exactly from the rows; a tie goes to the earlier member in panel order.

## week-W.json, record 2

| Field | Value |
| --- | --- |
| `settled` | true |
| `failed`, `cause` | both null, or a failed week: `failed` is `settle-overrun` (the contract's `settle_overrun` is `fail`) or `settle-lost` (`carry`, and the week's data is lost). `cause` says what held the week: `files`, `no-confirmation`, `not-settled`, `no-list` (no honoured pool list holds the week, so it could not open), or a week code of the pay rule |
| `validator_image`, `platform` | the validator image's digest, `sha256:` and 64 lowercase hex digits (no registry host, name or tag), and `detscore.platform_record()` |
| `closing_block`, `slots_sha256`, `list_sha256`, `chain_source`, `chain_disagreement` | as in the close and open files |
| `sets` | `[{label, kind, manifest_sha256}]`, `kind` `exam` or `confirm`, sorted by kind then label |
| `tested`, `rank_rule`, `rank_fallback` | the tested file's |
| `hotkeys` | `{hotkey: {zero, reference, gain, earned}}` for every slot hotkey: the zero code or null; per paying track the reference (`bar` or a pack sha-256), `[G, SE]` in millionths or null, and the earned fraction |
| `bars` | `{track: {member, skill_micro}}` |
| `small` | `{track: {code, strata}}` for a paying track that pays nobody: `strata-missing`, `strata-thin` or `no-gain` |
| `shares`, `unearned` | `{hotkey: "p/q"}` and `"p/q"`, adding up to exactly 1 |
| `carried` | `{hotkey: "p/q"}`: pay owed to the week's earners for the days the row went to the base model while the week was late |
| `answers_sha256`, `scores_sha256`, `tested_sha256`, `confirm_sha256` | the week's files. The first, second and fourth are null only in a failed week |

A failed week has no `hotkeys`, `small`, `shares` or `carried` (it has no earners), and its `unearned` is `1/1`.

A week fails only at its bound. A fault of ours, such as week files that disagree, a missing confirmation or a week code of the pay rule, makes a late settle with an alert until `settle_bound_seconds`. After that, the contract's `settle_overrun` applies.

## The receipts

`invoera/weekreceipts.py` reads every paid submission from the chain's events, block by block, into the receipts the week's files are made from. A submission is a hotkey's commitment and its gamma spend in one transaction: the `Commitments.Commitment` and `SubtensorModule.GammaSpent` events of one extrinsic. A commitment overwrites the hotkey's one stored commitment, so a read of storage sees only its last: receipts come from events only, and a receipt's text is the commitment stored at its own block (whose registration block must be the event's block).

- **Order and finality:** blocks are read one at a time, from the cursor + 1 to our own node's finalized head, at finalized blocks only, and each block's receipts in event order. A receipt is keyed by its block and event.
- **The cursor** is the last block whose events were read whole. It moves after that block's receipts are queued, and the state is saved then, so a crash loses at most the block being read; a block read again after a restart adds nothing.
- **The gap rule:** a block our node cannot read (pruned, down, or events this release does not decode) is read on the archive node, when one is set. A block's events must be a list holding `System.ExtrinsicSuccess` of extrinsic 0, the timestamp inherent's, which every block from 1 on carries. The SDK reads a node's null for them as an empty list, so a missing or empty list is unreadable, never a block without receipts. A block neither reads stops the scan there, with a warning: the cursor stays before it and nothing after it is read until it can be. A missed block is a late settle, never a missed receipt: the week cannot close until the cursor has passed its closing block. A cursor more than 256 blocks behind finality with no archive node set is a warning too, since a pruned node keeps no more.
- **One receipt per hotkey and block:** two commitments by one hotkey in one block leave only the last stored, so the last is the receipt and the earlier ones count toward nothing, not even the daily limit (an info alert).
- **What is a submission:** a receipt belongs to the week of its block's time. One of a week before `first_week`, or one that did not spend `submission_fee_gamma` at `submission_service`, is not a submission and is not kept. While the competition is closed nothing is read.
- **Identity:** a miner is one registration: the uid its hotkey holds and the block that uid was registered at (`BlockAtRegistration(netuid, uid)`), written as the text `<uid>@<block>` (`invoera/identity.py`). Each receipt keeps its hotkey's standing as stored at the receipt's block, read like the events (our node, else the archive node, else the scan stops there): its `uid` (`Uids(netuid, hotkey)`), `registered`, and the `identity` they make, fixed there and never read again. A hotkey swap moves the uid and keeps its block, so the new hotkey is the same miner and its history moves with it. Any new registration is a new miner, even of a key used before (after a deregistration, a swap away or a release to another coldkey): resubmitting an old pack from it is a copy. A hotkey that holds no uid at its receipt's block is no miner. Neither a coldkey nor the swap lineage (`HotkeyRoot`) is ever an identity.
- **A trim stops the scan:** a registration adds a uid or replaces one, so the subnet's uid count (`SubnetworkN`) falls only when its uids are trimmed (by the owner or root) or it ends. A trim moves neurons into freed uids with their registration blocks, so two miners registered in one block could swap identities. The count is read at the end of every block read (and of the block before the first), and where it falls the scan stops before that block with a critical alert (`trimmed`): ours, until a ruling. Invoera never trims its subnet. Comparing each block with the one before it sees a trim even when later blocks register new uids again.
- **Refusals:** a submission is queued, or refused with a code that never stops the scan: `over-daily-limit` (past the identity's `submissions_per_day` in its UTC day, counted over all its hotkeys, in chain order; still paid, not refunded), `before-registration` (its hotkey held no uid at its block; also below) or `no-pack` (its text is not a `cwm-pack-v1` commitment: malformed, a timelock field, or replaced later in its block). A refused submission still counts toward the daily limit, except one whose hotkey held no uid (it is no miner's). Before a miner pays, `used_today` counts its identity's submissions of the day the same way, a commitment the chain removed in its own block included.
- **The life rule:** a pack counts only while the registration it was sent under lives. At the week's close the uids are read at the closing block (`Keys` and `BlockAtRegistration`, listed at that block). A queued receipt counts if its uid's registration block there is still its `registered`. Otherwise it is refused `before-registration`. So a deregistration (the uid taken by another hotkey) and a new registration (which writes a new block) void every pack of before, while a hotkey swap keeps the uid and its block, and the packs from before the swap still count.
- **The state:** the cursor and the queue are part of the validator's state file, read back strictly: an entry of another shape, a key that is not its block and event, an entry after the cursor or a queue out of chain order is refused, never guessed. A first start sets the cursor to the block before the start of the week under way.

## The files against each other

`check_week` refuses a week whose files disagree:
- files of different weeks, trees, networks or netuids;
- a confirm file of another block or pool list;
- a tested file of other slots, or whose hotkeys are not the slot hotkeys;
- a scores file without a run for each tested pack and named champion, or with a case of a set the confirm file does not hold;
- a record that does not repeat the close, open and tested files' facts, the open and confirm files' sets and one entry per slot hotkey;
- a record whose zero codes are not the tested file's, that gives a share or a carried amount to a hotkey other than an earning slot hotkey (one whose record `zero` is null), or whose bars are not the scores file's;
- a record that does not name the sha-256 of the tested, scores and confirm files and of the answer index. `check_week` computes them from the files given, so a file the record names must be given; `hashes`, when given, must equal them.

The answer index `answers-W.json` (`invoera-answer-index/3`, written by `weekrecord.AnswerStore.seal`) is the week's seventh file. It holds `format`, `week`, `network`, `netuid` and its `rows`, and no tree. `weekrecord.read_index` and `score_week` take the network and netuid it is read for and refuse an index of another one, so a rehearsal of the same week on another network is never scored as this week's. `check_week(answers=...)` holds it to the other files' week, network and netuid, and to the record's `answers_sha256`.

## Test vectors

`tests/vectors/week-files/` holds one week's six files (`open.json` to `record.json`) and its answer index (`answers.json`, the file the record's `answers_sha256` names). `vectors.json` gives:
- their sha-256 (`answers` for the index);
- the week, the tree, the network and the netuid the readers are given;
- `refused`: 95 files a reader must refuse, each with the words its message holds, as plain text. Among them are the refusals of the bytes themselves that a port most often gets wrong: a key repeated in one object, a space, a missing final newline, another week, tree, network or netuid, and 2^53;
- `disagree`: 6 files that their reader accepts but `check_week` refuses against the vector week's other files (a record that pays a hotkey the tested file zeroed, a share or a carried amount outside the earning slot hotkeys, bars that are not the scores file's, a tested list that is not the tested file's), each with the words its message holds.

The record's pay fields are `weekpay.week_result` on the vector week. `tests/test_weekfiles.py` checks every value.
