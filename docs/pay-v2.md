# Pay under contract-v2.0

`contract-v2.0.json` is the contract of the world-model competition, and `invoera/pay.py` is its pay rule. No running validator reads either yet: validators still run contract-v1.4 (`contract.json`, [weekly.md](weekly.md)). This page says how a week's pay will be computed once a release switches to v2.0, so that anyone can check the shares from a week's public record.

**contract-v2.0 is a draft.** Its fields may still change until the release that switches validators to it; from then on, any change is a new contract version. The field naming the week pools' lists, `pool_lists` ([world-contract.md](world-contract.md#the-pool-lists)), is in the file as `null`, and no pay can start until it names one.

## 1. Numbers are exact

- The contract holds no JSON floats. Every value is an integer, a decimal string (`test_z`, `test_family_alpha`) or `null`. `contract.load_world` refuses any float, including `NaN` and `Infinity`, and any value the rule could not compute on.
- Pay is computed in integers and fractions only. Gains and standard errors are whole micro-units (10⁻⁶ of skill). Rounding is always to the nearest value, with ties going to the even one. The square root is computed exactly in integers.
- So every validator gets the same shares from the same scores. Anyone can recompute a week's pay from the micro-unit values in its record.
- The contract in force at a week's first block governs that whole week. A track that starts paying is announced in a contract published one week ahead.

## 2. What a hotkey earns on a track

1. **The gain.** On each track, a hotkey's skill is compared with the skill of its reference model, on the same worlds.
   - The gain G is the difference between the two skills.
   - Strata are weighted as the scorer weighs them: cold-start worlds carry 1/5 of a track.
   - Its standard error SE treats each world as one sample, and each stratum group as a sampling stratum. Each stratum's gain is a ratio of two means (of the gains and of R0's losses), and the SE counts that: for each world it uses Σ_k w_k (Δ_k − ĝ_k · r0_k) / R̄_k, where ĝ_k is the stratum's own gain ratio on part k. The gain itself is not changed by this.
   - The references' losses are given once a week per track, on the week's set of worlds (`pay.track_base`). A hotkey's gain is then computed from its own model losses only, which must cover exactly the week's worlds (`pay.gain_and_se`).
   - A week may hold more than one reference on a track: the bar, and under the champion rule an earlier model a hotkey is measured against. The week's code names the one each hotkey is measured against.
   - Only the set of worlds, R0's losses and the bar's losses are the week's own. An earlier model's losses come from running a miner's pack, so they are checked one model at a time: one that cannot be scored on every world is left out that week, and a hotkey measured against it is not paid that week, while everyone else's pay stands.
   - Every hotkey's gains on a track in a week are computed on that week's base for the track, and the gain records which base and track it is of.
2. **The lower bound.** LCB = G − round(z · SE), where z is the contract's `test_z`.
   - z is at least the one-sided Bonferroni value for `test_slots` hotkey slots × 4 tracks at `test_family_alpha`. `load_world` refuses a smaller one.
   - With 128 slots and a family alpha of 0.05 that value is 3.7250, and the contract uses 3.73. Over all slots and tracks together, the chance that any score is paid on luck alone is at most 5% a week, given two conditions the validator keeps: at most `test_slots` hotkeys are tested in a week (the pay rule refuses more), and each hotkey has one tested pack a week.
3. **The earned fraction.** e = clip((LCB − `min_gain_micro`) / (`g_full_micro` − `min_gain_micro`), 0, 1).
   - e = 0 means nothing is earned; e = 1 means full pay on the track.
4. **Small or incomplete samples pay nobody.** The contract lists, per track, the strata every week's set must hold (`strata`: the groups, and on T3 the horizons, each a whole number of days from 1 to 999,999, the one bound `load_world` and the pay rule share; a track with no cold cases by design lists no cold stratum). If the week's set lacks one of them, or one holds fewer than `min_worlds_per_stratum` worlds, the track pays no one that week, and its whole share is unearned. Without this rule, a week with no cold cases would give the warm cases the cold cases' fifth, which a miner could foresee.
   - Whether a track pays is a fact of the week's set, never of one hotkey's entry: a gain computed on another set is that hotkey's fault, never the week's.
5. **A hotkey that cannot be paid earns 0 on every track.** That is a hotkey whose pack failed or was refused, or that failed a check, or a hotkey on the subnet owner's coldkey.

A track pays only when the contract sets both its `weight_ppm` and its `g_full_micro`.

In the draft, T1 is scored and shown but has no weight, so it pays nothing. T2, T3 and T4 pay:

| Track | `weight_ppm` | Share of the model part | `g_full_micro` (full pay at a gain of) |
|---|---|---|---|
| T2 | 200,000 | 1/5 | 73,000 (0.073) |
| T3 | 400,000 | 2/5 | 40,000 (0.040) |
| T4 | 400,000 | 2/5 | 45,000 (0.045) |

On every track the least gain that earns anything is `min_gain_micro`, 5,000 (0.005). Nothing is paid by score before `first_week`, which the draft leaves `null`.

## 3. The week's shares

The miner emission is split into two parts:

- **The providers' part** is `data_share_ppm` (70%).
  - A data provider earns min(`provider_cap_ppm`, B / `provider_full_bweeks`) of this part. B is the number of business-weeks accepted from it that week.
  - When those fractions add up to more than 1 (more full providers than the cap allows), every provider's fraction is scaled by the same factor, so the providers together take exactly their part and never any of the model part.
  - A business is named by an opaque id that the subnet owner assigns when the provider is vetted (16 lowercase letters or digits). A business-week claimed by two providers counts for neither. One coldkey is one provider, with one cap, and no key may be one provider's hotkey and another's coldkey.
  - Whether one party may hold both a provider's place and a miner's is decided when the subnet owner vets and lists a provider. The pay rule draws no conclusion from which account owns which, because on this chain a third party can create such a relation: it can register any unused address as its own hotkey, and it can swap its own coldkey into another account, which moves its hotkeys under that account without that account's signature. So the providers' part reads the provider list only, and a provider's share is the same whatever miners there are.
  - The provider list (each provider's hotkey and coldkey) and each provider's accepted business-weeks are inputs to the rule, and are published in the week's record.
- **The model part** is the rest (30%). Hotkey h gets the sum, over the paying tracks t, of w_t · e(h, t) / max(1, Σ e(·, t)).
  - w_t is the track's weight, normalised over the tracks that pay.
  - Shares are never scaled up: when the earned fractions on a track sum to less than 1, the rest of that track's weight is unearned.

**Everything not earned goes to the base-model miner.** That includes:

- the unearned parts of the tracks;
- tracks that do not pay;
- hotkeys that cannot be paid;
- the providers' unfilled part;
- every model share in a week before `first_week` (providers are paid in those weeks as in any other).

The base-model miner is the subnet owner's miner, on its own coldkey. It is scored like any other miner, and it earns by its own score like any other.

**Nothing is burned, and nothing is refunded.** A submission that copies another hotkey's work scores nothing, and its fee is not returned.

## 4. The weights on chain

1. **From hotkeys to uids.** At every weight setting, each hotkey's share goes to the uid that hotkey holds then. A share whose hotkey holds no uid is added to the base-model miner's.
2. **From shares to integers.** `pay.to_u16` turns the uid shares into the chain's 16-bit weights. Let k be the number of uids.
   - If the base-model miner's share is at least every other's: N is the largest integer such that s · N ≤ 65535 for every other uid and s_base · N + (k − 1) ≤ 65535. Every other uid gets ⌊s · N⌋, and the base-model miner 65535.
   - Otherwise the uid with the largest share gets 65535, with N = 65535 / its share. Every other uid gets ⌊s · N⌋, and the base-model miner ⌈N − their sum⌉. If that would be over 65535, the first way is used.
3. **What this guarantees,** with W the sum of the weights:
   - The largest weight is exactly 65535. A chain that rescales each row so its largest weight is 65535 therefore keeps the row exactly as it is given, whichever consensus mode the subnet runs.
   - No uid other than the base-model miner's ever gets more than its share of W; a share under one step rounds to 0.
   - The base-model miner gets every remainder: at least its share of W, and less than k units above it.
4. A chain may also limit a row's largest weight to a set share of the row's sum. On the release-601 runtime that limit is a constant, 65535, so the rule as the runtime applies it never refuses a row (under Null it reads max <= sum); a runtime that changes it must be checked before it is used. The runtime refuses a whole row, after taking its fee, when the row names a uid at or above SubnetworkN or holding no hotkey, has more entries than SubnetworkN (under Null, more than its row cap of 2,500 shared by the mechanisms), or has fewer than min(MinAllowedWeights, SubnetworkN), unless it is a single entry on the validator's own uid: each is checked before a row is sent.
5. **At every setting** (`invoera/weekweights.py`), the row is built again from the settled week's shares, with the uid map and the coldkeys read then, until the next week settles:
   - A share goes to the base-model miner when its hotkey holds no uid, is now on the subnet owner's coldkey, is on the base-model miner's coldkey and is not its named hotkey, or is a listed provider hotkey the chain does not show owned by the listed coldkey.
   - The base-model miner is paid only while its named hotkey holds a uid and is owned by its named coldkey. Otherwise its part goes to a uid the validator is given; with none, nothing is sent and the setting ends critical (`no-base`). Last week's row is never sent in its place.
   - A uid whose weight rounds to 0 is left out. A failed week sets an explicit all-to-base row, so last week's row never stands.
   - Before sending, the validator reads at one block the subnet's commit-reveal setting and epoch consensus, its own uid and permit and the owner hotkey's uid (under Yuma the owner's uid, or a single entry on the validator's own uid, needs no permit; under Null a permit is always needed), whether its hotkey names the sending account its mechanism weight delegate and whether a change of its delegates is pending, SubnetworkN, MinAllowedWeights and the mechanism count, whether each uid of the row holds a hotkey, the rate limit, and the sending account's balance. A row the chain already holds is not sent again.
   - The row is sent by the weight delegate (`set_mechanism_weights_for`) from the signer process, which reads all of this again itself and sends the code's `VERSION_KEY`: the validator's request carries no key. While the chain's version key is above it, nothing is sent (`version`), so the subnet owner can still make validators upgrade. The signer pays no fee for a row its own read refuses.
   - A row given to the signer is not sent, refused, never included, or included; an included row counts only once it is read back equal.

## 5. Before pay can start

`load_world` refuses a contract that sets `first_week` unless all of these hold:

- the bar is the `champion` rule, so that near-copies of one model cannot each be paid;
- at least one track pays, and every paying track lists its `strata`;
- `submission_service`, `min_confirm_worlds` (the least confirmation worlds a week's pool may hold; 4,000 in the draft), every answer limit, every value of the run and the week that may be
  `null` ([world-contract.md](world-contract.md)) and `pool_lists` are set, and `pool_lists` names at least one pool list.

## 6. Faults

The pay rule raises one of two faults on anything it cannot compute exactly. A HotkeyFault comes from what differs from one hotkey to another (its model losses, the reference it is measured against, its hotkey and entry): on a HotkeyFault the caller drops that entry and computes the week again, without it. A WeekFault comes from what is the same for the whole week (the contract, the week's set of worlds, R0's and the bar's losses, the bases and which gain is of which base, the number of tested entries, the provider list, the uid map): the week pays everything to the base-model miner, with an alert. The two are kept apart by the inputs themselves: `track_base` raises only WeekFaults, on the week's own values, and leaves out an earlier model that cannot be scored without raising anything; `gain_and_se` takes one hotkey's losses and a base and raises only HotkeyFaults, but for a contract or a base our code did not make. Nothing that differs per entry raises a WeekFault, so no entry can send the whole week to the base-model miner.

Every fault carries a `code`, one fixed word per check (`pay.HOTKEY_CODES`, `pay.WEEK_CODES`), so that equal faults on several entries can be counted together whatever their messages say.

Each message is one line of printable text of at most 400 characters, however it was built, and shows at most 64 characters of any value it was given. Inputs are read by their exact type and no method of a caller's value or of its type is ever called, so no input can make the pay rule run code of its own or raise anything but these two faults. With several faults in its inputs, a function raises the same one whatever order the inputs came in: worlds are checked in the order of their case ids, then a world's strata and parts in a fixed order, entries in hotkey order, and the provider list and the uid map one check at a time over every item. Every validator therefore reports the same fault for the same week.

## 7. A week's pay from its files

`invoera/weekpay.py` (`week_result`) puts the steps above together for one settled week. It is a pure function of the week's three files (the close file with the slot list and the subnet owner's coldkey at the closing block, which a week that pays requires, the tested file, and the scores file), the contract, and two private settings: the base-model miner's coldkey and its one named hotkey, and the provider list. It reads no chain, clock or file of its own, so the same files always give the same result.

1. **Entries.** There is one entry per hotkey that holds a slot at the closing block. A hotkey earns nothing that week, under a fixed code, when the first of these applies:
   - its coldkey is the subnet owner's, or the base-model miner's and it is not the miner's named hotkey: `coldkey`, one code for both;
   - it has no tested pack: `no-pack`, or the code of its last pack's refusal or failure;
   - its tested pack has the same digest as another hotkey's tested pack with an earlier receipt, or another identity submitted that digest first in an earlier week: `copy` (the first receipt keeps it), whatever the original's own run, with no run needed;
   - its tested pack was closed because the validator crashed again while running it alone, before any attempt it keeps: `validator-crash`. A pack whose retry after a deadline or memory fault was cut by our crashes is not closed so: its first attempt stands and is scored, as if no retry had been run;
   - an earlier model it is measured against was refused, and that model is the root of its lineage: `champion-refused`;
   - its own losses cannot be paid on: the code of that fault. A tested or earlier model's loss may be NaN, infinite or negative in the scores file; that value is the entry's own (a `model-loss` zero, or that earlier model refused), never a fault of the week. Only R0's and the bar's losses must be finite and at least 0.
2. **One base per paying track.** `track_base` is called once per paying track, with R0's losses, the bar's and those of every earlier model whose run is complete.
3. **Earlier models.** An earlier model is refused for the whole week when its run is incomplete (both attempts faulted) or its losses do not fit on any paying track.
   - A hotkey whose refused model is the root of its lineage earns nothing.
   - A refused model whose own earlier models are still held is dropped from the list, and the hotkey is measured against the rest.
   - A model whose run as an earlier model was closed by a crash of the validator is dropped, never a zero. Its owner earns nothing that week only when the same pack is also the owner's tested pack and that run was closed by a crash too (`validator-crash`, above).
   - The bar is always in the list.
4. **The reference.** On each paying track, every hotkey is measured against each name in its list, and the one that gives the smallest earned fraction counts. Ties go to the earlier name, the bar first. A lucky reference can therefore only lower pay. A refused reference is never replaced by another.
5. **The shares.** `week_pay` runs on those entries. A HotkeyFault gives its hotkey nothing and the week is computed again; a WeekFault fails the week, and every share is unearned.

The result is in the week record's spelling:
- every fraction is exact text "p/q" in lowest terms;
- a track that pays nobody carries a fixed code (`strata-missing`, `strata-thin` or `no-gain`) and the strata concerned;
- faults are grouped by code, one alert line per code with the count.

Neither private setting appears in the result.
