# Invoera

Bittensor subnet where miners train LoRA adapters that turn invoices into accounting-ready JSON, and validators score those adapters on a hidden benchmark and set weights.

Miners do not run servers. A paid commitment on chain points at an adapter on Hugging Face. Every week, validators download each adapter submitted, run it on invoices the miner never sees, and share the model pay among the hotkeys whose best adapter beats the base model. Copies of someone else's weights earn nothing.

```text
miner:     train adapter ─► check ─► upload (private HF repo) ─► pay for <repo>@<revision>:<hash> on chain ─► make repo public
validator: read paid commitments ─► fetch + verify adapter ─► run base model + adapter on the week's hidden documents
           ─► score (score-v1.1) ─► confirm each hotkey's best ─► at the week's end, share its pay ─► set weights
```

The contract shipped with this repo is [contract.json](contract.json) (`contract-v1.4`, a competition every week): Qwen3-VL-8B-Instruct at a pinned commit, LoRA rank at most 64, on the language-model projections only.

## Status

| | |
| --- | --- |
| Network | Bittensor **mainnet** (`finney`). **The subnet is not registered yet, so it has no netuid:** `contract.json` names the network and leaves `netuid` `null`, and `miner.py`, `validator.py` and `signer.py` refuse every command that reads or writes the chain until a contract names one. The netuid is published in `contract.json` when the subnet is registered; from then on the contract names both (`network`, `netuid`), so neither flag is needed. To use another subnet pass `--network` and `--netuid` together |
| Contract | `contract-v1.4` ([contract.json](contract.json)), the weekly competition ([docs/weekly.md](docs/weekly.md)). **Closed:** it sets no first week (`first_week` is `null`), so `submit` refuses to pay and validators read no submission. The competition opens in the week a later contract sets. `contract-v1.1` ([contract-v1.1.json](contract-v1.1.json)) is the earlier contract |
| Emission | **On mainnet the subnet runs Null consensus: only the weights of the validator with the most stake set the miners' pay, and that is the subnet owner's hotkey (`provider_validator` in the contract).** Other validators earn dividends by their stake; they hold no validator permit and set no weights. 80% of the miner emission (`data_share`) goes to data providers the subnet owner approves, paid through the subnet owner's hotkey's weights, so the subnet owner's hotkey decides who receives it (only the weights on chain show who the providers are), and 20% to model miners. **A base-model miner the subnet owner runs (`bootstrap_hotkey`, owned by `bootstrap_coldkey`) receives the model miners' 20% until the competition's first week settles and in every week no model miner wins:** about 8% of all emission (20% of the miners' 41%), on top of the owner's 18%. **Whenever the subnet owner's hotkey pays no provider it also receives the providers' 80%:** about a third of all emission (80% of 41%), and all of the miners' 41% if no model miner is paid either. Under Yuma consensus every other validator copies the providers' part from the subnet owner's hotkey's weights ([docs/weekly.md](docs/weekly.md) §6) |
| Validators | The subnet owner's validator only, for now |
| Benchmark | The hidden benchmark belongs to the subnet owner and is not published. Miners need nothing private to train, `check`, `submit` and `status`; only `evaluate` and the validator need the owner's files |

## Repository

```text
contract.json          the contract: base model, limits, versions, the week (docs/weekly.md)
contract-v1.1.json     the earlier contract
contract-v2.0.json     the world-model competition's contract, not in force yet (docs/pay-v2.md)
min_compute.yml        hardware for the subnet listing
neurons/miner.py       check, evaluate, upload, commit, publish, status
neurons/validator.py   score committed adapters and set weights
neurons/signer.py      holds the validator's hotkey in a process of its own (docs/validator-guide.md §8)
requirements/          hash-pinned dependency locks for validators and miners
invoera/               the subnet library
docs/                  miner guide, validator guide, and the specifications
tests/                 miner and validator, against stand-ins for the chain, the Hub, and vLLM
tools/                 make_panel_vectors.py: writes tests/vectors/cwm-panel (docs/panel-format.md)
```

The validator also needs the subnet owner's private scoring files ([validator guide](docs/validator-guide.md) §1). Miners don't. The hidden benchmark is not in this repo and is never published.

## Install

Needs Python 3.11 or newer (the hash-pinned locks are resolved for 3.12). The chain SDK has no Windows build. vLLM runs on Linux with an NVIDIA GPU. Mining and validating each get their own virtual environment.

```bash
git clone <this-repo> invoera-subnet
cd invoera-subnet

python -m venv .venv-miner && source .venv-miner/bin/activate
pip install --require-hashes -r requirements/miner.lock && pip install --no-deps -e .

python -m venv .venv-validator && source .venv-validator/bin/activate
pip install --require-hashes -r requirements/validator.lock && pip install --no-deps -e .
```

## Miner

Register a hotkey on the subnet, train an adapter, check the package, then submit. `check` runs the same package checks validators run after download. Each submission is a commitment and its fee in gamma (`submission_fee_gamma` in [contract.json](contract.json), 25 gamma: $25), spent in the same transaction, which the hotkey signs. The miner mints the gamma beforehand on this subnet; its TAO goes into the subnet's pool. Miners run no server: the commitment on chain is the whole submission. The walkthrough is [docs/miner-guide.md](docs/miner-guide.md).

`<netuid>` below is the subnet's id: it is published in `contract.json` when the subnet is registered, and until then there is nothing to register on.

```bash
btcli subnets register --netuid <netuid> --network finney --wallet <coldkey> --wallet-hotkey <hotkey>

python neurons/miner.py check ./adapter
python neurons/miner.py submit ./adapter --repo you/invoera-a1 --wallet.name miner --wallet.hotkey default
python neurons/miner.py status --wallet.name miner --wallet.hotkey default
```

- Use a new Hugging Face repo for every upload. Put the write token in `HF_TOKEN`: `cp .env.example .env`, fill it in, then `set -a; . ./.env; set +a` before you run the miner (the code does not read `.env` itself). Never commit `.env`; `.gitignore` already skips it.
- `submit` checks that the competition is open and that the hotkey has a submission of the UTC day left, uploads to a private repo, commits and pays the fee in one transaction on chain, then makes the repo public. A submission that stays unreadable for `max_retry_blocks` scores nothing.
- **What pays:** the competition opens in the week `first_week` names; until a contract sets it, `submit` takes no payment and nothing is scored. A week runs from Tuesday 00:00 UTC to the next. Each submission is scored on the week's hidden exam, and each hotkey's best on the week's confirmation documents, whose scores nobody sees before the week settles. The hotkeys whose best beats the base model there by more than `margin` share the model pay by how far they beat it (`pay`: gain): those shares set the model miners' weights from the settle (due Tuesday 12:00 UTC; a long queue can hold it back up to 12 hours) until the next week settles. If no entry beats the base model by more than `margin`, no model miner is paid until a week has winners: the model pay goes to the subnet owner's base-model miner (`bootstrap_hotkey`, owned by `bootstrap_coldkey`), as it does until the first week settles. Copies of someone else's weights, even altered ones, are not paid. Full rules: [docs/weekly.md](docs/weekly.md).
- **A daily limit** (`submissions_per_day`). A submission over it is refused, and no fee is refunded, whatever becomes of the submission.

## Checking answers on your own cases

The world-model task's format (`cwm-events`, `invoera/schema`), its scores (`invoera/scores.py`) and its baseline panel (`invoera/baselines`) are in this repo. One command joins them:

```bash
python -m invoera.scorecheck invoera/schema/toy_case_1.json invoera/schema/toy_answer_1.json invoera/schema/toy_truth_1.json --panel
```

- **What it does.** It takes cases, your answers to them and their truth files, three files per case (`cwm-events`, `cwm-answer`, `cwm-truth/1`), and scores them as validators score a case. For each track it prints each part's total scaled loss for your answers and for R0, the reference, and the track's skill against R0. The skill is 1 minus your total over R0's, per part, weighted, over all the cases you give. It names every query whose answer is missing or malformed, which scores twice R0. With `--panel` it also answers the same cases with the public baseline panel and prints each track's bar, the panel's best skill on those cases, beside yours: "skill X against bar Y". The panel's seed is fixed by rule, so anyone gets the same bar on the same cases: every panel member answers a case with the seed `int(case_hash(case)[:7], 16)`, the first 7 hex digits of the case's `case_hash` (its truth file's `case_sha256`) read as a number. `--json` prints the same as JSON.
- **How your answer file is read.** As validators read it (`invoera/answers.py`): a file they refuse voids the whole case, and the command says why. The file must be in the one layout `invoera.answers.answer_bytes` writes: compact JSON with no whitespace (one final line feed is allowed), every number in Python's shortest `repr` of its value (`0.5`, `1e-05`, `1e+16`; not `0.50`, `1e-5`, `1e16` or `-0`), an entry only for a query of the case, only the keys its scenario uses (`lost` only in a case with baskets), every array exactly of its scenario's shape, counts (`paths`, `units`, `loss`) whole and at most 9 characters long, any other number at most 24. Anything else voids the whole case, as does a number that is not a normal float (NaN, an infinity, or a literal that rounds to a subnormal, or to 0 without being written as 0) or a number or string longer than the file's limits (32 and 64 characters); a normal number outside the range its scenario allows marks only its query, as malformed. A file larger than its case's `answer_cap` is refused before it is read: that is the longest file the layout allows for the case (`invoera.schema.case_answer_bytes`), at most 2 MiB, so an answer in the layout always fits. Give the answer as a regular file (not a pipe). If you call the scorers from your own code, pass your file's bytes through `invoera.answers.parse_answer_file(data, record)` and give them what it returns: they take nothing else.
- **What it does not tell you.** It does not predict your exam score. It is a check of plumbing and arithmetic on the cases you bring, and it is only as good as they are. Validators score on cases you never see. Validators split warm cases by a tier group that a case does not carry (here every warm case is in one group, and cold-start cases in another). Pay depends on the week's confirmation and the pay rule, not on this number.
- **Needs:** nothing beyond this repo's dependencies for the scores. `--panel` needs numpy (in the validator lock and the `dev` extra, not in the miner lock). Its B3 and T3-gbt members also need LightGBM; without it they are left out, the command says so, and under each bar that lost a member a line says `panel incomplete`: the full panel's bar may be higher.
- **The bar is exact only under `requirements/panel.lock`** (numpy 2.5.5, LightGBM 4.7.0, scikit-learn 1.10.0, hash-pinned: `pip install --require-hashes --only-binary :all: -r requirements/panel.lock`). The panel's answers that set the bar are made under those versions. Under other versions, the validator lock's numpy 2.3.5 included, the panel can answer with other last digits, and the bar printed here can differ from the published one in its last digits. Nothing checks the installed versions for you.
- The toy files in `invoera/schema/` are a worked example: a 14-day shop, a random answer and a made-up truth.

## Validator

For now only the subnet owner runs a validator (see [Status](#status)). The code it runs is this repository's.

Linux with an NVIDIA GPU, and a chain node of its own that keeps the state of past blocks. Requirements, operation, and how to keep the hotkey out of the validator's process are in [docs/validator-guide.md](docs/validator-guide.md). Hardware for the listing is [min_compute.yml](min_compute.yml).

```bash
python neurons/validator.py --wallet.name validator --wallet.hotkey default \
    --benchmark '/data/hidden/manifests/*.jsonl' --exam-file <exam file> --model-dir /models/Qwen3-VL-8B-Instruct
```

The exam file comes from the subnet owner with the hidden pool. To try it without touching weights, add `--dry-run` (validator guide §9).

## Documentation

| Doc | Covers |
| --- | --- |
| [docs/miner-guide.md](docs/miner-guide.md) | Build a pool, check, submit |
| [docs/validator-guide.md](docs/validator-guide.md) | Run a validator |
| [docs/weekly.md](docs/weekly.md) | contract-v1.4: the weekly competition, its opening, what is scored and what is paid |
| [docs/pay-v2.md](docs/pay-v2.md) | contract-v2.0, not in force yet: how the world-model competition's pay is computed |
| [docs/world-contract.md](docs/world-contract.md) | contract-v2.0, not in force yet: the run of a pack and the week's switches |
| [docs/pack-commitment.md](docs/pack-commitment.md) | cwm-pack-v1: how a pack is committed on chain, and its test vectors |
| [docs/week-files.md](docs/week-files.md) | contract-v2.0, not in force yet: the week's files (open, close, tested, confirm, scores, record), the receipts they are made from, and their test vectors |
| [docs/pool-files.md](docs/pool-files.md) | contract-v2.0, not in force yet: the pool's published files (exam, confirmation, supersession, owner's notice) and their test vectors |
| [docs/panel-format.md](docs/panel-format.md) | The baseline panel's stored answers (cwm-panel/1): layout, reader, command, test vectors |
| [docs/submission-contract.md](docs/submission-contract.md) | What is submitted and fetched; contract-v1.1's evaluation and pay |
| [docs/scoring-specification.md](docs/scoring-specification.md) | What is scored |
| [docs/development.md](docs/development.md) | Code layout, tests, versions |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests
```

The tests need no chain, Hugging Face, or GPU.

## What does not belong in this repo

Wallets, validator state, the hidden benchmark, page images, trained adapters, and base-model weights. `.gitignore` excludes them. Do not force-add those paths.
