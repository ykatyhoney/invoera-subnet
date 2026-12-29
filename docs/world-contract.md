# contract-v2.0: the run and the week

`contract-v2.0.json` holds the world-model competition's pay rule ([pay-v2.md](pay-v2.md)) and the values that say how a validator runs a pack and closes a week. Like every value in the file, these are contract facts, not a validator's settings: a budget decides which answers exist, and a switch decides what a miner is paid on or sees, so two validators must never differ. No running validator reads any of them yet.

Each value is a whole number, a fixed word, a list of `arch` pairs or `null`. `null` means "not fixed yet": most of these values wait on the reference model and the scoring machine being measured. `load_world` refuses a contract that sets `first_week` while any of them is still `null`.

## The run of one pack

| Field | Meaning | Accepted |
| --- | --- | --- |
| `case_ms` | The deadline of one reply, in milliseconds. A run's deadline is `case_ms` × cases / 1000 + `start_seconds`. | null, or whole milliseconds from 10 to 60,000 |
| `start_seconds` | The time a runner has to load the pack and say it is ready. | null, or whole seconds from 1 to 300 |
| `pack_memory_bytes` | The memory of a runner's whole process group. | null, or 2^26 (64 MiB) to 2^34 (16 GiB), and at least 4 × `pack_max_bytes` when both are set |
| `pack_threads` | The threads a runner is given, fixed so that a reply's bytes are the same on every run. | null, or 1 |
| `pack_scratch_bytes` | The size of a runner's own writable folder. | null, or 0 to 2^30 (1 GiB) |
| `fetch_seconds` | How long a pack may stay unreadable on the hub before it fails. | null, or whole seconds from 1 to 10,000,000 |
| `champions_max` | The most earlier packs (champions) one tested pack is measured against, besides the bar. | null, or 0 to 8; at least 1 once `first_week` is set, since with none a near-copy of a champion is measured only against the bar |
| `arch` | The reference models a pack may be weights for: a list of pairs `[<id>/<version>, sha-256 of the model's spec file]`. | null, or 1 to 8 pairs; an id of 1 to 32 lowercase letters, digits, `_` or `-`, then `/` and a version number; 64 lowercase hex digits; no id twice |
| `pack_max_bytes` | The most bytes of a pack's files, in all. | null, or 2^20 (1 MiB) to 2^30 (1 GiB) |
| `pack_max_params` | The most parameters (array elements) a pack may hold. | null, or 1 to 2^28 |
| `machine_class` | The machine the deadlines above are measured on, by its name; what each name pins is the runner's. | null, or 1 to 32 lowercase letters, digits, `.`, `_` or `-` |

The bounds are wide of the values the runner is designed for and narrow enough that a slip, such as a size in the wrong unit or a deadline in seconds where milliseconds are meant, is refused. `load_world` does not check that the code implements each `arch` id: that check belongs to the runner.

## The week

| Field | Meaning | Accepted |
| --- | --- | --- |
| `publish_grace_blocks` | Blocks after a commitment's block before a validator first fetches its pack. | 1 to 7200 |
| `public_score_decimals` | The decimals of a public exam score. | null, or 0 to 6 |
| `tested_pack` | Which of a hotkey's packs of the week is tested for pay. `"last"`: its last ready pack. `"best_exam"`: its best on the week's exam, ranked by the pay rule itself on the exam set. | `"last"` or `"best_exam"`; `"best_exam"` only while at least one track pays (`weight_ppm` and `g_full_micro` both set), since with none every pack would rank the same |
| `exam_reveal` | When a pack's exam score is shown. `"scored"`: as soon as it is computed. `"close"`: once the week has closed. | `"scored"` or `"close"` |
| `settle_bound_seconds` | Counted from the week's closing block: when a week not yet settled meets `settle_overrun`. | null, or whole seconds above `settle_seconds` and below `round_seconds` |
| `settle_overrun` | What happens at that bound. `"carry"`: the weights go to the base-model miner while the week keeps settling, and once it settles its earners are paid the days they missed out of the following weeks' unearned part. `"fail"`: the week fails. | `"carry"` or `"fail"` |
| `chain_hold_seconds` | How long a second chain source's disagreement may hold a settle. After it, the validator's own node decides, and the record says the sources disagreed. | null, or whole seconds, below `settle_bound_seconds` when both are set |
| `hub_hold_seconds` | How long a hub-wide outage may hold the freeze of the week's tested packs. After it, a pack not fetched falls back. | as above |
| `pack_key` | The validator's X25519 public key: packs are encrypted to it, so that weights stay private at least until the week settles (for good under `pack_keys_public` "never"). | null, or 64 lowercase hex digits: a little-endian u-coordinate below 2^255 − 19 and not one of the five of small order (0, 1, 2^255 − 20 and the two of order 8) |
| `pack_keys_public` | Whether the packs' content keys are ever published. `"never"`, or `"at_settle"`: after the week's record. | `"never"` or `"at_settle"`; `"at_settle"` needs `pack_key` |

## The pool lists

`pool_lists` names the week pools a validator may test on. A pool list is a file of the pool's own (its weeks and their sets), committed by its sha-256 for 52 weeks before any of them runs; the contract holds only the commitments:

```
"pool_lists": [
  {"from_week": 10, "to_week": 61, "list_sha256": "<64 hex>", "supersedes": null},
  {"from_week": 30, "to_week": 81, "list_sha256": "<64 hex>",
   "supersedes": {"list_sha256": "<the replaced list>", "record_sha256": "<sha-256 of supersede-30.json>"}}
]
```

The list in force for week `w` is, of the entries whose weeks hold `w`, the one with the greatest `from_week` (`contract.list_in_force`); a week no entry holds has none. A list that supersedes another replaces it from its own `from_week` on; the supersession record it names, and the owner's on-chain notice of it, are the pool's published files ([pool-files.md](pool-files.md)). A superseding entry counts only with that notice on time; the notice names `pool_lists` up to and including the entry, so an earlier entry can never change without voiding every later supersession. `load_world` refuses a value unless:

- it is `null` or a list of 1 to 64 entries, each with exactly the keys `from_week`, `to_week`, `list_sha256` and `supersedes`: week numbers from 0 to 999,999, 64 lowercase hex digits, and `null` or exactly `{list_sha256, record_sha256}` in hex;
- each list commits 52 weeks: `to_week` = `from_week` + 51;
- the entries are sorted by `from_week`, each `from_week` once, and no `list_sha256` is named twice;
- an entry that supersedes nothing starts after every earlier entry ends (a gap between lists is allowed);
- an entry that supersedes names the list in force, among the earlier entries, at its own `from_week`: an earlier entry, whose weeks hold that week, and which starts before it.

`pool_lists` is `null` only while the competition is closed: a contract that sets `first_week` must name at least one list. `tests/vectors/pool-files/vectors.json` (`pool_lists_vectors`) holds a value with the list in force at each of twelve weeks, an `edge` value whose supersession starts on the replaced list's last week, and the values refused, each with words of its message.

The file is canonical: a key repeated in one object, at any depth, is refused. A refused value is named in `load_world`'s message, with every other problem of the file, in one line.

## The duplicate check

Each pack is checked at submission, before it is examined, for being the same model as an earlier pack or as a public model ([invoera/dupcheck.py](../invoera/dupcheck.py)). The check compares behaviour, not files: every pack answers the same secret probe cases, our sampler turns its replies into answers with the same random numbers for every pack, and two packs are compared per paying track with the divergence of the score that pays each answer. A pair's ratio divides that distance by the earlier pack's own scale, which depends only on that pack and the two constants below, never on anything another miner submits.

| Field | Meaning | Accepted |
| --- | --- | --- |
| `probe_cases` | The probe cases every pack's signature is made on. | null, or 1 to 4096 |
| `probe_min_valid` | The least probe cases two packs must both have answered for one to be judged a copy of the other. | null, or 1 to `probe_cases` |
| `probe_digest` | sha-256 of the probe files (requests, case records, the panel's answer files, the reference answers, the divergence and sample formats). A validator whose files give another digest does not judge. | null, or 64 lowercase hex digits |
| `divergence_version` | The distance's definition; this code implements `cwm-div/1`. | null, or `<name>/<version>` |
| `copy_ratio_ppm` | Below this ratio, in millionths, on one paying track: the same model (refused, the fee not refunded). | null, or 1 to 1,000,000, below `close_ratio_ppm` |
| `close_ratio_ppm` | Below this ratio on a paying track: close (accepted, and measured against the earlier pack). | null, or 1 to 1,000,000 |
| `probe_gap` | Per paying track, a scale constant the subnet owner measures for each contract version, as the shortest decimal text of a float64 (`"0.5"`, never `"0.50"` or `"5e-1"`). | null, or `{track: text}`, each above 0 and finite, every paying track given |
| `probe_floor_ppm` | c, in millionths: a pack's scale is never below c times its distance to the probe set's reference answers. | null, or 1 to 1,000,000 |
| `public_refs` | The public models, which belong to no one: `{pack sha-256: name}`, a name `base`, `neutral`, `panel:<member>` or `kit:<id>/<version>:<n or mean>`. A pack that only resubmits one of them is refused, the fee not refunded; the base-model miner's exact base model is the one exception. | null, or 1 to 64 entries, each name once, `base` exactly once |

What a miner sees: at submission only a refusal ("same model as an earlier pack: <hotkey>", or "no own work beyond <public name>") or a repeat of its own earlier pack; whether an accepted pack is close or new only after the week settles; a ratio or distance never.

## The pack commitment

A pack is committed as `cwm-pack-v1` ([pack-commitment.md](pack-commitment.md)).
