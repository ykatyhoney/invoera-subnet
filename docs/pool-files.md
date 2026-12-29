# The pool's published files

contract-v2.0's week is drawn from the week pools that the contract's `pool_lists` commits ([world-contract.md](world-contract.md#the-pool-lists)). The pool publishes four kinds of file that every validator reads: the confirmation record after a week's close, the others at its open. `invoera/poolfiles.py` has a writer and a strict reader for each, and `invoera/weekopen.py` reads the exam, supersession and notice files at a week's open. No running validator calls it yet.

| File | Format | What it holds |
| --- | --- | --- |
| `exam-W.json` | `invoera-pool-exam/1` | week W's exam sets |
| `pool-confirm-W.json` | `invoera-pool-confirm/1` | week W's confirmation sets, drawn from its closing block |
| `supersede-W.json` | `invoera-pool-supersede/1` | a pool list replaced by another from week W on |
| `supersede-notice-W.json` | `invoera-pool-notice/1` | where the subnet owner's on-chain notice of that replacement landed |

The files hold digests, labels, counts, chain positions and block hashes, and one fixed reason code only: nothing of a world, a case or an answer, and no free text.

## Rules every file follows

- **Canonical bytes:** one JSON object with sorted keys, no spaces, ASCII and a final newline, as `weekrecord.canonical` writes it. A reader refuses any other bytes for the same content, a key repeated in one object, and a file over its cap. The cap is checked before parsing: 64 KiB for an exam or a confirmation file, 4 KiB for a supersession file, 1 KiB for a notice.
- **Exact keys:** a file with a key missing or a key added is refused.
- **The week:** the exam and confirmation readers are given the week and the supersession reader the `from_week` it expects, and each refuses a file of another week. A notice holds no week: its week is its file's name.
- **The subnet:** the confirmation file names its `network` and `netuid`, as the week files do ([week-files.md](week-files.md)), and its reader is given those of `contract.subnet()` and refuses another subnet's. It is drawn from one chain's closing block, and the week number is the same on every network.
- **Values:** a sha-256 is 64 lowercase hex digits; a week is a whole number from 0 to 999,999; a block is `{number, hash}`, a whole number under 2^53 and `0x` with 64 lowercase hex digits.
- **The validator's week files name these by their bytes:** `open-W.json`'s `exam_sha256` is the sha-256 of `exam-W.json`'s bytes, and `confirm-W.json`'s `confirm_sha256` is the sha-256 of `pool-confirm-W.json`'s bytes ([week-files.md](week-files.md)). The pool's confirmation file is named `pool-confirm-W.json` so that it is never taken for the validator's own `confirm-W.json`.

## exam-W.json

| Field | Value |
| --- | --- |
| `format` | `invoera-pool-exam/1` |
| `week` | W |
| `list_sha256` | the pool list the sets were built from |
| `sets` | `[{label, manifest_sha256, count}]`: 1 to 64 sets, sorted by label, each label once; a label is 1 to 32 lowercase letters, digits, `_` or `-`, starting with a letter or digit; `count` is the set's cases, 1 to 2^20 |

A week with no exam has no file. The week's open file names this file's sha-256 as `exam_sha256` ([week-files.md](week-files.md)).

## pool-confirm-W.json

| Field | Value |
| --- | --- |
| `format` | `invoera-pool-confirm/1` |
| `week` | W |
| `network` | the subnet's network, under the week files' rule (1 to 32 of a-z, 0-9 and -) |
| `netuid` | the subnet's id, 0 to 65535 |
| `list_sha256` | the pool list in force for W |
| `closing_block` | `{number, hash}` of W's closing block, whose hash the sets were drawn from |
| `sets` | as in `exam-W.json`: 1 to 64 sets, sorted by label, each label once, `count` 1 to 2^20 |

The validator's `confirm-W.json` repeats the closing block, the list and the sets, and must agree with its own close and open files (`weekfiles.check_week`).

## supersede-W.json

| Field | Value |
| --- | --- |
| `format` | `invoera-pool-supersede/1` |
| `old_list_sha256` | the list replaced |
| `new_list_sha256` | the list that replaces it, not the same |
| `from_week` | W: the first week the new list is in force |
| `reason` | one fixed code: `defect` (a fault was found in the list or in sets built under it), `exposure` (sets or keys under the list may have been seen outside the pool) or `method` (the generator's rules or recipe changed) |

The contract's entry for the new list names this file's sha-256 as `supersedes.record_sha256`. `poolfiles.read_supersession(data, contract, W)` is the one rule for reading it: the bytes must be the record that entry names, for `from_week` W, replacing the list the entry supersedes by the entry's own list.

## supersede-notice-W.json

| Field | Value |
| --- | --- |
| `format` | `invoera-pool-notice/1` |
| `block` | the block of the notice, from 1 to 2^32 − 1 |
| `extrinsic_index` | the index of the notice's extrinsic in that block, from 0 to 2^32 − 1 |
| `event_index` | the index of its event in that block, from 0 to 2^32 − 1 |
| `remark` | `invoera-pool-lists/1 ` and 64 lowercase hex digits |

The notice is SubtensorModule's `subnet_owner_remark` call, which only the subnet's owner can make and whose event (`SubnetOwnerRemark { netuid, owner, remark }`) holds the remark's full bytes. Its remark is `poolfiles.notice_remark(contract, W)`: `invoera-pool-lists/1 ` and the sha-256 of the canonical bytes (`poolfiles.pool_lists_sha256`, final newline included) of the contract's `pool_lists` value **up to and including the entry from week W**, 85 bytes in all. That is the value as it stood when the entry was added, and it holds the entry's `record_sha256`, so it binds the supersession record too. Entries appended later leave the notice valid, and **an earlier entry can never change without voiding the notice of every later supersession**. The file is a pointer to the event, not a proof: the week's open checks it against the chain. On subtensor v601 the call takes at most 256 bytes and one remark per 100 blocks per subnet (whoever owns it), so two supersession notices must land at least 100 blocks apart, and a notice is best sent well before its deadline.

## How a week opens on them

`invoera/weekopen.py`'s `open_week` makes week W's `open-W.json` ([week-files.md](week-files.md)) once W's start is past on the finalized heads of two archive nodes run by different operators. It runs for `contract.subnet()`'s network and netuid: the file names them, as every week file does, and the notice is looked for on that netuid.

**The list in force** is, of the contract's entries whose weeks hold W, the one with the greatest `from_week` that is honoured. An entry that supersedes nothing is always honoured. An entry from week W' that supersedes a list is honoured only when:
- `supersede-W'.json` is the record the entry names, for W', replacing the entry's `supersedes.list_sha256` by its own list (`read_supersession`);
- `supersede-notice-W'.json` carries the remark `notice_remark(contract, W')`;
- on both nodes, the event at the pointer's block P, extrinsic index and event index is SubtensorModule's `SubnetOwnerRemark` (that pallet and that event, not only its fields) with the week's netuid and exactly those bytes, and P is final on both. The runtime makes that event only from the coldkey that owned the subnet at its block (subtensor v601: `utils/misc.rs` 38-70, the owner check at 43-47), so the event's owner is not compared with today's owner: a later change of owner never voids a supersession whose weeks may have run;
- the earliest such remark is at or before `week_start(W' − 1)`, the deadline. When P is, it settles that. When P is late, the blocks from `block_at(week_start(W' − 2))` to `block_at(week_start(W' − 1))` are read on both nodes, and the earliest remark there that matches and has the pointed event's owner counts. The remark's bytes are public, so a remark from anyone else, or from another subnet, never counts. A late pointer whose only on-time remark lies before `week_start(W' − 2)` leaves the entry void: a deliberate refusal.
- a late pointer past the finalized head leaves the entry void at once, without that scan. It names no event that can be read, so there is no owner to look for, and the pool's tool always points at the remark it sent, so such a pointer is broken or forged. Only a pointer at or before the deadline that is not final yet makes the open wait.

An entry that is not honoured is void for every one of its weeks, with a critical alert, and the list it would have replaced stays in force while its own weeks last. A week that no honoured entry holds cannot open (`no-list`, critical): a fault of ours, never a miner's, and the cause a week record carries if the week reaches its bound that way. That is the one outcome both for a `first_week` that no list holds (which `load_world` does not refuse) and for the weeks after the replaced list ends when a superseding entry's notice is missing or late.

**The two nodes:** every read is made on both and must agree. Nodes that disagree, or a read that fails (a pruned node, a node down), never refuse anything: the open waits and is tried again, with a warning.

**The exam:** without `exam-W.json` the week has no exam (`no-exam`). The record is refused (`exam-refused`) when it cannot be read as week W's, names another list than the one in force, or names a set that `open_set` refuses or whose case count differs. A set whose manifest pins no panel gives `exam-panel`. Each is a critical alert, never a pay fault.

## Test vectors

`tests/vectors/pool-files/` holds one file of each kind (`exam.json`, `confirm.json`, `supersede.json`, `notice.json`). `vectors.json` gives:
- their sha-256, the week and the file names;
- a `pool_lists` value whose superseding entry names `supersede.json`, its sha-256 and its notice's remark;
- `notice_prefix`: a value where b supersedes a from week 20, c supersedes b from week 30 and a plain d follows from week 82, with the remarks of b and c (the same under `[a, b, c]` and `[a, b, c, d]`) and the whole value's sha-256 for its first 2, 3 and 4 entries;
- `refused`: files a reader must refuse, each with the words its message holds, as plain text;
- `pool_lists_vectors`: a value with the list in force at each of twelve weeks (`null`: none), an `edge` value whose supersession starts on the replaced list's last week (in force there: the new list), and the values `load_world` refuses, each with the words of its message.

`tests/test_poolfiles.py` checks every value.
