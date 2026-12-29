# Development

## Code layout

| Path | Role |
| --- | --- |
| [README.md](../README.md) | Public entry point |
| [contract.json](../contract.json) | Contract published with the repo: contract-v1.4, the weekly competition ([weekly.md](weekly.md)) |
| [contract-v1.1.json](../contract-v1.1.json) | The earlier contract, contract-v1.1 |
| [contract-v2.0.json](../contract-v2.0.json) | contract-v2.0, the world-model competition, not in force yet ([pay-v2.md](pay-v2.md)) |
| [min_compute.yml](../min_compute.yml) | Hardware for the subnet listing |
| [neurons/miner.py](../neurons/miner.py) | Miner command line |
| [neurons/validator.py](../neurons/validator.py) | Validator: `State`, one pass in `step()` (contract-v1.1) or `week_step()` (contract-v1.4), the loop in `main()` |
| [invoera/contract.py](../invoera/contract.py) | `Contract` and `WeeklyContract`; `load()` picks by the file's `version` and refuses any other; `with_exam()` adds the exam's make-up from the owner's exam file; `subnet()` takes the network and subnet from the command line and the contract; `load_world()` reads contract-v2.0 into the only `WorldContract` the pay rule takes |
| [invoera/pay.py](../invoera/pay.py) | contract-v2.0's pay rule, exact: the week's base per track (R0's and the references' losses), each hotkey's gain over its reference and the gain's standard error, the earned fraction, the week's shares per hotkey, the 16-bit weights |
| [invoera/weekpay.py](../invoera/weekpay.py) | contract-v2.0: a settled week's pay from its files: the entries and the zero rule, one base per paying track, each hotkey's reference, the shares, faults by code ([pay-v2.md](pay-v2.md) section 7) |
| [invoera/weekfiles.py](../invoera/weekfiles.py) | contract-v2.0: the week's files, each with a writer and a strict reader, and the check that they agree ([week-files.md](week-files.md)) |
| [invoera/champions.py](../invoera/champions.py) | contract-v2.0: the champions in each tested hotkey's reference list (named only by pack sha-256; an exact copy's own pack first, then the close packs strongest first by their strength over the bar, at most `champions_max`, however many there are; `copies`, the hotkeys whose tested pack another identity submitted first) and one champion's run from the validator's own copy of the pack; a launch failure is ours and tried again, never a refusal ([week-files.md](week-files.md)) |
| [invoera/dupcheck.py](../invoera/dupcheck.py) | contract-v2.0: the duplicate check at submission, offline and in receipt order: a pack's signature on the secret probe cases, the per-track distance (the divergence of each score, over pairs i != j, clamped at 0), the scale from the earlier pack's own distance to the probe set's reference answers and two contract constants, the verdicts (copy, no own work, repeat, close, new), the write-once verdict records and what each shows ([world-contract.md](world-contract.md)) |
| [invoera/weekscore.py](../invoera/weekscore.py) | contract-v2.0: the week's scores file settled from the stored bytes: every case scored in worker processes from the answer index, the store and the set's stored panel; our own faults raise `SettleFault` ([week-files.md](week-files.md)) |
| [invoera/poolfiles.py](../invoera/poolfiles.py) | contract-v2.0: the pool's published files (exam, confirmation, supersession, the owner's notice), each with a writer and a strict reader, and the notice's remark for a contract's pool lists ([pool-files.md](pool-files.md)) |
| [invoera/weekopen.py](../invoera/weekopen.py) | contract-v2.0: a week's open: the pool list in force, with a supersession's notice read on two archive nodes, and the week's exam sets ([pool-files.md](pool-files.md)) |
| [invoera/identity.py](../invoera/identity.py) | contract-v2.0: a miner's identity, one registration (the uid and the block it was registered at, read at a pack's receipt block), as the one text `<uid>@<block>` that the copy check, the daily limit and the champions compare |
| [invoera/weekreceipts.py](../invoera/weekreceipts.py) | contract-v2.0: the paid submissions read from the chain's events block by block, with a cursor that stops at a block no node can read, one receipt per hotkey and block, the daily limit per identity (one registration: `invoera/identity.py`), the stop at a trim of the subnet's uids, the life rule at the close, and the miner's count before it pays ([week-files.md](week-files.md)) |
| [invoera/weekly.py](../invoera/weekly.py) | contract-v1.4: the week's clock and opening, which documents a week draws, the copy check by answers, the shares |
| [invoera/prompt.py](../invoera/prompt.py) | prompt-v1: `SYSTEM`, `build()`, `load_image()` |
| [invoera/adapter.py](../invoera/adapter.py) | Package checks from the safetensors header and `adapter_config.json`; the package hash |
| [invoera/arch/pack.py](../invoera/arch/pack.py) | The reader of a world-model pack (cwm-pack/1): one `model.safetensors`, parsed by its own narrowed header parser with fixed refusal codes, its tensors checked against the listed architecture before any is made; the pack digest |
| [invoera/arch/features.py](../invoera/arch/features.py) | The features every architecture reads: the rows of each head (event, continue, removed units, lost units, loss) built from a case record and the panel's answers, the daily series with the product each row is about, and the request a runner gets in its binary format (`cwmreq01`) with its decoder and bounds |
| [invoera/arch/gbt.py](../invoera/arch/gbt.py) | `cwm-gbt/1`: boosted trees stored as arrays; the layout and structure checks (every used node reached once from the root, at most 16 splits deep, a node used if and only if it has a feature) and the forward pass, the same bytes on any x86-64 |
| [invoera/arch/seq.py](../invoera/arch/seq.py) | `cwm-seq/1`: a small patch transformer over each product's daily history with an MLP per head, all float32; its layout check and forward pass |
| [invoera/arch/listed.py](../invoera/arch/listed.py) | The contract's `[id, spec sha-256]` architecture pairs checked against this code, and a pack loaded into its model, its digest compared with the receipt's first |
| [invoera/arch/sample.py](../invoera/arch/sample.py) | From a runner's reply to the answer file: each head's outputs applied to the bar members' stored answers (event probability, continue factors, remove additions or thinning, loss quantiles), each query seeded by its own key (`cwm-sample/1`, the same for every pack), a reply of the wrong length or with a value that is not finite a void case (the pack's); any other failure is ours (`FeatureError`): an error while sampling, a case over the answer limit, an answer outside the reader's layout, a writer that fails, or a file over the case's `answer_cap`; the workers' numpy dispatch check |
| [invoera/duplicates.py](../invoera/duplicates.py) | The copy check: sketches of each package's weight changes, compared with earlier packages of other hotkeys |
| [invoera/commitment.py](../invoera/commitment.py) | The commit-v1 format and its hotkey-bound hash; cwm-pack-v1 and the pack digest ([pack-commitment.md](pack-commitment.md)) |
| [invoera/chain.py](../invoera/chain.py) | `Chain` interface; `BittensorChain` (bittensor 11.3), `FakeChain`, and `CheckedChain` (two nodes that must agree); submissions (a commitment and a gamma spend in one transaction) read from each block's events |
| [invoera/weekweights.py](../invoera/weekweights.py) | contract-v2.0: a settled week's weight row at every setting (the zero rule by the uid map and coldkeys read then, a failed week's all-to-base row) and setting it: the chain's values read first and checked (`refusal`), the outcomes, the read-back, and one setting from the shares and the chain (`set_week_row`) ([pay-v2.md](pay-v2.md) section 4) |
| [invoera/network.py](../invoera/network.py) | A network's name (`is_network`, `NETWORK_RULE`), as the contract, `--network`, a heartbeat and every week file take it; it imports nothing that reaches the network, so the runner can use it |
| [invoera/status.py](../invoera/status.py) | The status heartbeat: version 1 (`Status`) and version 2 for contract-v2.0 (`WeekStatus`: a score per track, the two keys `hotkey` and `signer`, the settled week's hashes), what may be signed, the status service's 409 codes |
| [invoera/hub.py](../invoera/hub.py) | `HfHub` (uploads with huggingface_hub, reads over plain HTTP with httpx) and `LocalHub` |
| [invoera/inference.py](../invoera/inference.py) | `Engine` interface; `VLLMEngine` (vLLM 0.33) and `EchoEngine` |
| [invoera/benchmark.py](../invoera/benchmark.py) | Loads a pool and samples a round's documents |
| [invoera/evaluation.py](../invoera/evaluation.py) | Prompt → engine → score for one adapter: `evaluate()` (contract-v1.1) and `score_week()` (contract-v1.4) |
| [invoera/scoring.py](../invoera/scoring.py) | score-v1 and its per-document score-v1.1 |
| [invoera/weights.py](../invoera/weights.py) | Records and weights by improvement (contract-v1.1) |
| [invoera/workspace.py](../invoera/workspace.py) | Finds the private datasets folder (set by `INVOERA_DATASETS`) |
| [invoera/signer.py](../invoera/signer.py), [neurons/signer.py](../neurons/signer.py) | The signer that holds the hotkey, its client, and a chain that writes through it |
| [invoera/model_files.py](../invoera/model_files.py) | Checks the local base model against the pinned revision's file list |
| [requirements/](../requirements/) | Hash-pinned locks: `pip install --require-hashes -r requirements/validator.lock` |
| [tests/](../tests/) | Tests |

## Interfaces and test doubles

The three parts that touch the outside world sit behind small interfaces, each with a stand-in:

| Interface | Real | Stand-in |
| --- | --- | --- |
| `Chain` | `BittensorChain` | `FakeChain`: neurons, commitments, weights and receipts in a JSON file, with a clock |
| Hub (`upload`, `publish`, `weights_sha256`, `resolve`, `probe`, `download`) | `HfHub` | `LocalHub`: adapters in a local folder |
| `Engine` | `VLLMEngine` | `EchoEngine`: answers from a function |

The tests run the whole miner and validator against the stand-ins, so they need no chain, no Hugging Face and no GPU. `HfHub`, `BittensorChain` and `VLLMEngine` are also tested against stand-ins for the libraries they call, which checks their own logic but not the libraries. So the real classes still need a live check: a local chain (`docker run --rm -p 9944:9944 ghcr.io/raofoundation/subtensor-localnet:devnet`) and a Linux GPU machine.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests     # uses the private datasets folder (set by INVOERA_DATASETS), else tests/standin
```

Without the real private datasets folder the tests run against [tests/standin](../tests/standin/invoera-datasets/README.md), which exists for the tests only. The pytest header names the one in use. A pass against the stand-in does not vouch for the real files.

The tests of the validator image's barrier (`tests/image_env.py`) run only on the image, and elsewhere skip with the barrier's refusal (`invoera.arch.image.Refusal`) as the reason. Any other failure of the machine check fails them everywhere. Inside the image, run the tests with `INVOERA_IMAGE=1`: a refusal there is a wrong pin, so those tests fail instead of skipping.

Run them inside the image on its real file system, as the validator runs, and once more as a user with no capability. The barrier opens each mapped file by its path and matches its device and inode with the line in `/proc/self/maps`. On overlayfs these numbers can differ between the two, depending on the kernel; a difference fails closed (the validator refuses to score), so only a run in the image shows that the image as built can score.

| File | Covers |
| --- | --- |
| `tests/test_scoring.py` | score-v1, including code fences around crafted whitespace, `NaN` and numeric strings that are not plain numbers |
| `tests/test_package.py` | Adapter checks, shapes for the base model, crafted weights and config files, the commitment format and repo ids |
| `tests/test_weights.py` | Records, unpaid competitors, payment by improvement, staircases of hotkeys |
| `tests/test_neurons.py` | Full miner and validator runs: ranking, copies across rounds, replayed and invalid commitments, re-commits and repo moves, retuned configs, ghosts (replaced, departed, failing, revived, kept by rivals and rivals' ghosts), copies kept private or dropped and committed again, capped commitments, pending and bounded retries, outages of reads or downloads and failures that are not one, evaluations tried again, an exact copy ranked ahead of a late-read owner, commitments and repos the miner refuses to make public, an empty benchmark, local problems, carried-over weights, re-commits that cannot freeze weights, round restarts, the evaluation cap, refused weight updates, uids changing hands, the owner burn, state tied to one chain, dry-run state |
| `tests/test_hub.py` | `HfHub` against a stand-in Hugging Face HTTP API: resolving without the weights, verification, size limits, README metadata ignored, which failures are retried, local failures, broken, slow and oversized downloads and replies, a server trickling bytes past the deadline, probing a package without downloading it, uploads to new repos only |
| `tests/test_chain.py` | `BittensorChain` against a stand-in SDK: neurons, owner and rate-limit lookups with logged reasons, legacy wallets, custom endpoints, the hotkey-signed batch of a gamma spend and a commitment; a hotkey's standing (uid, registration block) read at a block, and the uids listed at a block; the gate read at one block and the row sent as call 171 by the weight delegate, with each outcome |
| `tests/test_inference.py` | `VLLMEngine` against a stand-in vLLM: a dead engine, rejected documents, a batch that fails after it was queued, the time budgets, the pinned base revision |
| `tests/test_weekweights.py` | A settled week's row: two rows by hand, the three properties on random shares, the zero rule at a later setting, the base-model miner that cannot be paid (nothing sent), every refusal of the gate in order, every answer of a fake chain, the row through the signer, which reads the chain itself |
| `tests/test_status_v2.py` | The version 2 heartbeat against `tests/vectors/status-v2.json` (rebuilt from the code): the signed bytes for a hotkey and for a status key, the rounding, every refused shape, what only the service refuses, a settled week left out after its 409, an exam result labelled with its pack's week and dropped after a `result-week` 409, the signer and the wallet |
| `tests/test_signer.py` | The signer: what it does and refuses, the subnet it signs for, a validator that opens no wallet, a read-only chain, the check of the chain's past against a second node |
| `tests/test_model_files.py` | The base model against the Hub's file list: changed, missing and extra files, the cache, paging |
| `tests/test_prompt.py` | prompt-v1: page orientation, transparency and scaling, OCR text |
| `tests/test_benchmark.py` | A round's sample: whole lineages, also through documents without annotations, reproducibility |
| `tests/test_evaluation.py` | The contract's versions against the code's, and running a pool in chunks |
| `tests/test_duplicates.py` | The copy check: rescaled, re-factored, padded, re-saved, noised and merged copies, packages trained apart, the earlier commitment read later, a hotkey's own packages, ten hotkeys copying one package, sketches kept across restarts |
| `tests/test_weekly.py` | contract-v1.4: the week's clock and the shipped contract, the owner's exam file (no week is drawn without it, and a bad one is refused), the opening (closed, before and from the first week, for the miner and the validator), the contract's version and subnet, the week's draw, one document per invoice, a week drawn again when the contract changes, submissions read from each block's events (a commitment and a gamma spend of one hotkey in one transaction, and the attacks that are not one), the finalized head and block hashes, a node that no longer holds old blocks, packs scored as they come and confirmed, weeks that wait for their packs or settle without those not run in time, the daily limit, copies by weights and by answers, a package submitted again keeping its place, a best pack later found to be a copy, weeks nobody wins, unreadable repos and Hugging Face outages, the miner's submit in one transaction with its gamma fee, the command line |

## Versions

| What | Where | Change it when |
| --- | --- | --- |
| contract-v1.4 | `version` in `contract.json`, `WEEKLY_VERSION` in `invoera/contract.py` | Any contract field changes, except `network`, `netuid`, `first_week`, `bootstrap_hotkey`, `bootstrap_coldkey` and `provider_validator` |
| contract-v1.1 | `version` in `contract-v1.1.json` | Any contract field changes |
| contract-v2.0 | `version` in `contract-v2.0.json`, `WORLD_VERSION` in `invoera/contract.py` | A draft until the release that switches validators to it: its fields may still change. From that release on, any contract field change, except `network`, `netuid`, `first_week` and `submission_service` |
| prompt-v1 | `prompt_version` in `contract.json`, `invoera/prompt.py` | `SYSTEM`, `build()` or `load_image()` change |
| score-v1 | `SCORER_VERSION` in `invoera/scoring.py` | Any scoring rule changes |
| score-v1.1 | `SCORER_V11` in `invoera/scoring.py` | Any score-v1 rule, or `document_score()`, changes |
| commit-v1 | `invoera/commitment.py` | The commitment format changes |
| `VERSION_KEY` | `invoera/__init__.py`, from `__version__` | Every release validators must run |

Validators and `miner.py evaluate` refuse a contract whose `scorer_version`, `prompt_version` or `schema_version` differs from what the code implements (`SCORER_VERSION` for contract-v1.1, `SCORER_V11` for contract-v1.4, `PROMPT_VERSION` in `invoera/prompt.py`, and the schema's own `schema_version`).

Changes to the contract, prompt or scorer are announced before the round or week that uses them.

## Docs

Docs live in `docs/`, with lowercase, hyphenated file names.
