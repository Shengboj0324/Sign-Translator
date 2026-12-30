# Review: RC0 switch from candidate v5 to candidate v6 (FL0.1)

Independent, adversarial review of branch `wrist-composition-research` at `13ed3e6` (commits `75a9eae`, `13ed3e6` on top of the
redeclaring commit `876d6f2`), before merge to main. Written 2026-12-30 23:48 UTC. Nothing was merged or pushed to main.

**Verdict: do not merge yet. One blocking finding (B1, documentation honesty about the release bar), a text fix only.** The code,
the pins, the stored verdict and the tests hold. Once B1 is fixed, merge. The non-blocking findings can follow.

## Summary of what was checked

| Area | Result |
|---|---|
| 1. `rc_translate.py` gate, pins, fallback chain, v5 identity when v6 is off, FL0.1 only in v6 | Holds |
| 2. `candidate_v6.json` and its code pins against `876d6f2`; v4/v5 pins and configs; avatar digest | Holds |
| 3. Stage-B verdict on R2, re-checked against the declared rule | Holds: SHA matches, adopted, every check passes, void false, draws 201–215, 230 clusters |
| 4. Docs and `wrist_drift_ledger_v6.json` | Numbers all match the verdict. **The release-bar claim is incomplete in 6 of 7 places (B1)** |
| 5. Tests with `-W error`; gate mutants | 615 tests, 613 passed, 2 skipped (DM70 environment-gated), 0 failed. 33 gate mutants, 9 survived. 6 tests added here kill 7 of them; the other 2 are equivalent |

## 1. `scripts/rc_translate.py`: the gate and the fallback

**Pins.** `WF_RULE_SHA256 = 8eb6f61f…` is the SHA-256 of `reports/wrist_freeze_rule.md` at HEAD and at `876d6f2`, and it is the
verdict's `declared_rule_sha256`. `WF_VERDICT_SHA256 = 788e7403…` is the SHA-256 of the stored object, fetched here (238,280 bytes).
`RC0_TARGET` is candidate v6 only when both pins are set (and `LC_VERDICT_SHA256` is set), otherwise candidate v5 (then v4).

**`wfreeze_switch`, read line by line.** It is on only if all of these hold, in this order:
- the canonical config hash is `CANDIDATE_V6_CONFIG_SHA256`;
- the config names `WF_VERDICT_KEY` and `WF_VERDICT_KIND`;
- the store is R2;
- the code pins are read as bytes before anything is imported;
- candidate v5 loads and `lmiss_switch` runs;
- both WF pins are set;
- no code pin is missed;
- v5's switch is on;
- the store is read through `.inner` (never the cache);
- there is no `void/` marker;
- the verdict exists and its SHA-256 equals `WF_VERDICT_SHA256`;
- the JSON has kind `wrist-freeze-read-stage-b-verdict`, stage `B` and `declared_rule_sha256 == WF_RULE_SHA256`;
- `void is False`;
- `adopted is True`;
- the decision is `["R+P+L+FL0.1", "R+P+L"]`, in both the verdict and the config;
- the outcome starts with "FL0.1 passes".

No score is read. The order means v5's four verdicts are always read (and returned in `lmiss`) before v6's own checks, so the chain
in the record is complete.

**Live switch (R2, read as `translate` reads it).** `load_switched("rc0", …, store_spec="r2")` at HEAD returned
`rc0-candidate-v6` with `on=True`, `fallback=None`. The chain is:
- stage B `788e7403…` on;
- L-confirm `70e997e4…` on;
- meaning pack `47a4347e…` on;
- T* `2a86ab56…` on;
- timed `09c0d858…` on.

`wfreeze_code_misses() == []`, `lmiss_code_misses() == []`, and `avatar_code_digest() == 5ea19db3…`. This matches
`reports/rc0_candidate_v6_switch.json`.

**Fallback chain.** When the alias names v6 and its switch is off, `load_switched` prints "Falling back to RC0 candidate v5 … FL0.1,
the left-margin freeze, is off" to stderr. It then loads `rc0-candidate-v5` through its alias with `allow_candidate=False`, so v5's
own chain runs: v4 → v3 → v2 → official, each step printed. It records `fallback.to` and `fallback.then` (v5's own fallback). Named by
path, v6 is refused unless `--allow-candidate` is given, and `--require-switch` stops. I ran the case where v5 is off too (L-confirm
verdict removed): the line reads `form: rc0-candidate-v4-test (FALLBACK: candidate v5's switch is off: no L-confirm verdict is
stored)`, both fallback messages are printed, and the state equals a direct v4 run's bit for bit.

**FL0.1 only in v6.** The freeze runs only in the `if lm:` branch under `if "wrist_freeze" in config`. Only candidate v6 carries
that key: `config_errors` refuses `wrist_freeze` without `lexical_miss`, and `wfreeze_base_errors` refuses any other field differing
from the pinned v5. The two killed mutants "FL0.1 never applied" and "FL0.1 applied to v5 too" confirm this. `draw_consensus` is
null in v6, so the consensus branch, which would skip the freeze, is never taken. `wfreeze_compose` refuses unless all three hold:
- the engine's base with no variant is the checked R+P+L state, bit for bit;
- the frames and cores are R+P+L's;
- the frozen-frame count agrees with whether the state changed.

**v5 is byte-identical when v6 is off. Proved two ways.**
- *Static.* `git diff main..HEAD` touches no existing file under `signtranslator/`; outside `rc_translate.py` it changes only new
  files and `scripts/build_model_card.py`. Every change in `rc_translate.py` is one of these:
  - guarded by `"wrist_freeze" in c` or `is_wfreeze(c)`;
  - the `rc0` target;
  - the new alias;
  - `switch_chain` looking for an `lmiss` key, which v5's switch dict does not have.

  The import closure of v5's and v6's plan and compose path is fully covered by the two pin lists, apart from `rc_translate.py`
  itself (the same policy as v5). `lmiss_code_misses() == []` at HEAD, so all 185 files of v5's closure are the bytes of `c5bf8d6`.
- *Dynamic.* In the synthetic t5 world (`tests/test_rc0_candidate_v5.py` fixtures) I ran `--config rc0-candidate-v5` and
  `--config rc0-candidate-v4` on `main` (`f8b858c`) and on `13ed3e6`. The state `.npz` files are byte-identical (file SHA-256 equal),
  and the records are equal except `provenance.commit` and `provenance.code_digest`. On the branch,
  `test_without_the_pins_v6_falls_back_to_v5_visibly` also shows that the fallback state equals a direct v5 run.

## 2. Configuration and pins

- `configs/rc0/candidate_v6.json` and `configs/rc0/candidate_v6_code_pins.json` are unchanged from `876d6f2` to HEAD (`git diff`
  empty). The pins file's SHA-256 is `b2746830…` = `WF_CODE_PINS_SHA256`. Each of the 8 pinned files has the pinned SHA-256 both
  at `876d6f2` (`git show`) and at HEAD.
- v6 differs from v5 only in `name`, `description`, `sources` and `wrist_freeze`. Its `base_candidate.sha256` is `36b40096…` =
  `CANDIDATE_V5_CONFIG_SHA256` = the verdict's `base_timing.candidate_v5_sha256`.
- `git diff --stat main..HEAD -- configs/` shows only the two new v6 files: v1–v5, official and their pins are untouched.
- The avatar digest is `5ea19db370026a16…` (recomputed by `avatar_code_digest()`), unchanged.

## 3. The stage-B verdict, fetched from R2 and re-checked independently

| Item | Value | Against the rule (`8eb6f61f…`) |
|---|---|---|
| SHA-256 | `788e74034ef8d375…` | = `WF_VERDICT_SHA256` |
| kind / stage | `wrist-freeze-read-stage-b-verdict` / `B` | as declared |
| declared rule | `8eb6f61f…`, 2026-12-30 00:40 UTC | = `WF_RULE_SHA256`; the file at HEAD and at `876d6f2` hashes to it |
| code digest | `65fd8aba…` | = `wrist_freeze_read.code_digest()` computed at `876d6f2` (HEAD differs only by the switch commits, which is expected); every stage-B draw's `control.json` carries rule `8eb6f61f…` and code `65fd8aba…`, `smoke: false` |
| void | `false`; no object under `stage-b/void/` or `stage-a/void/` | |
| draws, draws_read | 201–215 (15), both | §3: 201–215, fixed |
| clusters / sentences | 230 / 2,450 (2,000 natural + 450 FLEURS) | §3 |
| stage A | `4d04f895…`: go, draws 221–228, 927 sentences, 48 clusters, same rule and code; point estimates pass §5 (margin −0.0050, specific −0.0003, spotting +0.0002, raw pooled −0.0648 ≤ −0.01716, left −0.1297 ≤ −0.01763) | §5 |
| Primary: margin lower bound > −0.015 | −0.010253 (difference −0.007269 = mean of the 15 per-draw values) | passes; superior (lower bound > 0) false |
| Specific: lower bound > −0.015 | −0.001942 | passes |
| BLEU: lower bound > −0.50 | −0.0396 | passes |
| Spotting: `ci95[0]` > −0.02 | −0.006792 | passes |
| Wrist guard (raw) | holds (arm levels 1.420 / 1.400 / 1.440 inside spans [0.859, 1.546] / [0.910, 1.615] / [0.796, 1.608]) | passes |
| Wrist aim: raw upper bound < −delta | pooled −0.062147 < −0.01716; left −0.124295 < −0.01763 | passes |
| adopted / outcome | `true` / "FL0.1 passes: adopted (non-inferior)" | follows: every check true |

My recomputation from the stored figures gives the same seven checks and `superior = false`. The baseline report-only figures quoted
in the docs also match:
- real 0.627, v5 0.254, v4 0.162, official 0.152;
- v5 − v4 +0.092 [0.081, 0.104];
- share 0.405 [0.365, 0.447];
- BLEU real 0.399, v5 0.211.

## 4. Documentation and the ledger

**Numbers.** Every figure in `docs/MODEL_CARD.md`, `docs/RC0_README_DRAFT.md` and `docs/RC0_DEMO.md` matches the verdict:
- −0.0073 [−0.0103, −0.0044];
- +0.0006 [−0.0019, +0.0032];
- −0.0035, lower bound −0.0068;
- −0.0007 [−0.040, +0.033];
- upper bounds −0.062 and −0.124;
- raw 1.486→1.420, 1.532→1.400, 1.440;
- 3 Hz 1.168→1.117, 1.230→1.128, 1.106;
- span tops 1.546 / 1.615 / 1.608;
- ledger change −0.0661 / −0.1321 / 0, cumulative −0.1387 / −0.2051 / −0.0723.

`reports/wrist_drift_ledger_v6.json` is reproduced byte for byte by `rc0_candidate_v6_check.ledger_with_fl(v5 ledger, stored verdict
bytes)`, and its first five rows equal v5's ledger. There is no AI or agent disclosure in the three docs, and no CI mention.

### B1 (blocking): the release-bar claim is incomplete, and one sentence is wrong

**What the evidence says.** On dm70-fresh-v1-test, RC0 **v5 was already inside** the real-signer span. The verdict's own
`wrist_drift_ledger.dm70_v5_inside_span` is all true: 1.486 / 1.532 / 1.440 against tops 1.546 / 1.615 / 1.608. So "the release
bar's wrist condition is met on that set" holds for v5 as well, and the ledger's `release_bar.met` flipped from false to true
because the measurement set changed (OpenASL to DailyMoth), not because of FL0.1.

FL0.1's change applied to v5's OpenASL levels gives:
- pooled 1.623 − 0.066 = **1.557**, still **above the span top 1.546** (by 0.011);
- left 1.565, inside;
- right 1.549, inside.

**Where the docs stand.** Only `MODEL_CARD.md` section 5 (lines 545–548) discloses both facts. Six other places state "all inside the
real-signer span" or "the release bar's wrist condition is met" without them:

| Place | Text | Problem |
|---|---|---|
| `docs/RC0_README_DRAFT.md` 187–190 ("Speed, length and joins") | "RC0's left-margin freeze **brings** its raw wrist readings inside the real-signer span on DailyMoth news" | **False causal claim**: v5 was already inside on that set |
| `docs/RC0_README_DRAFT.md` 17–20 (top summary) | "raw wrist speed fell … all inside the real-signer span" | Omits that v5 was already inside, and the OpenASL 1.557 |
| `docs/RC0_README_DRAFT.md` 161–163 ("Why RC0 adds the left-margin freeze") | "all inside the real-signer span, so the release bar's wrist condition is met on that set" | Same omission |
| `docs/MODEL_CARD.md` 54–55 (top summary) | "All three readings are inside … so the release bar's wrist condition is met there" | Same omission |
| `docs/MODEL_CARD.md` 73 (component table row) | "**all inside the real-signer span**" | Same omission |
| `docs/MODEL_CARD.md` 599–604 (limitations) | heading "RC0 now inside the span on DailyMoth news"; "Since the left-margin freeze …" | Implies the freeze put RC0 inside; omits v5 already inside and the OpenASL 1.557 |
| `docs/RC0_DEMO.md` 540 | "all inside the real-signer span on that set" | Same omission |

**Fix.** Wherever the in-span claim is made, add one clause (adapt the length to the place):

> On that set RC0 v5 was already inside the span (1.486 / 1.532 / 1.440), so the freeze lowers the wrists there but is not what puts
> them inside; on the OpenASL sentences where RC0 v5 read 1.623 / 1.697 / 1.549, the same change would leave the pooled reading at
> about 1.557, still above the span's top (1.546).

Also:
- In the README's "Speed, length and joins", replace "brings its raw wrist readings inside" with "lowers its raw wrist readings
  (1.486 → 1.420 pooled, 1.532 → 1.400 left; already inside the real-signer span on DailyMoth news before the freeze)".
- In the model card's limitations heading, replace "RC0 now inside the span on DailyMoth news" with "RC0 inside the span on DailyMoth
  news (v5 already was); not shown on OpenASL".

## 5. Tests and mutation testing

**Suites, `-W error`.** I ran these files at HEAD with `-W error`: `test_rc0_candidate_v4`, `test_rc0_candidate_v5`,
`test_rc_translate`, `test_rc_translate_candidate` (v1, v2, v3, v6, v6_review), `test_rc_translate_meaning_guard`,
`test_rc_translate_nmm`, `test_wrist_comp_engine`, `test_wrist_composition` (and `_review`), `test_wrist_freeze_read`,
`test_wrist_freeze_review`, `test_wrist_stage_guard`, `test_dailymoth_training_use`, `test_avatar_v2` and `test_hand_transfer_test`.

Result: 615 tests, 613 passed, 2 skipped (`DM70_MANIFESTS` / `DM70_FRESH_SETS` not set), 0 failed, exit 0. The 6 tests added here
(`tests/test_rc0_v6_switch_review.py`) pass with `-W error`.

**Gate mutants.** I wrote 33 mutants of `scripts/rc_translate.py`. Each was applied as one exact replacement in an isolated worktree,
the v6 suites were run with `-W error -x` (plus v5's suite for the fallback mutants), and the file was restored. 24 were killed by the
existing suites, including the three named in the brief:
- dropping the verdict-SHA check: killed by `test_every_way_the_verdict_can_fail_switches_it_off`;
- inverting `adopted`: killed by `test_switched_on_v6_runs_the_freeze…`;
- skipping v5's switch: killed by `test_v6_is_off_when_v5_is_off`.

The other 21 killed mutants: void flag ignored or loosened; void marker ignored; stage, kind, rule SHA, decision or outcome not
checked; pins-None check dropped; code pins ignored; `rc0` stays v5; the v6 fallback goes straight to the official chain; the
fallback message is not printed; FL0.1 never applied; FL0.1 applied to v5; v6 base errors skipped; base_candidate not checked;
v5's base check applied to v6; the pins file's SHA not checked; `switch_chain` skips `lmiss`; an unswitched v6 runs by path.

**Survivors (9):**

| Mutant | Status | Killed by (added here) |
|---|---|---|
| v6 fallback loads v5 with `allow_candidate=True` (v5 runs **unswitched** when v5's own verdicts fail) | real gap | `test_v6_off_because_v5_is_off_falls_back_through_v5s_own_chain_never_to_v5_unswitched` |
| v6 fallback drops v5's own fallback record (`then=None`) | real gap | same test |
| `wfreeze_compose` without the frames/cores/length check | real gap | `test_the_compose_check_refuses_a_freeze_whose_plan_is_not_r_p_ls` |
| switch reads the cached copy (no `.inner`) | real gap (v5 has this test, v6 had not) | `test_a_cached_copy_of_the_stage_b_verdict_is_never_read` |
| switch does not check the config's canonical hash | defence in depth (the alias checks it first) | `test_the_switch_itself_refuses_a_config_that_is_not_the_pinned_v6` |
| switch does not check the config's verdict key and kind | defence in depth (`load_config` checks it) | `test_the_switch_itself_refuses_a_config_naming_another_verdict` |
| switch does not check the store spec (v5's switch still refuses it, so the old assertion `"only from" in reason` passed either way) | defence in depth | `test_the_switch_refuses_another_store_before_reading_v5s_verdicts` |
| only `WF_VERDICT_SHA256` checked for None, not `WF_RULE_SHA256` | equivalent: with the rule pin None the verdict's `declared_rule_sha256` cannot match, so the switch is off, and `RC0_TARGET` needs both | none |
| `wfreeze_compose` does not compare the config's variant with `WF_VARIANT` | equivalent: `load_config` refuses any other variant (`wfreeze_component_errors`) before compose is reached | none |

With the added tests, the re-run killed 7 of the 9; the 2 that survive are the equivalent ones. Harness and logs (outside the repo):
`/private/tmp/claude-501/s/211360666117/scratchpad/v6rev/mutants.py`, `mutants.log`, `mutants_result.json`, `mutants_result2.json`.

## Non-blocking findings

- **N1. Stored time.** The `rc_translate.py` comment and `MODEL_CARD.md` say the stage-B verdict was stored at 22:21 UTC, but R2's
  `LastModified` for it is **2026-12-30 22:17:30 UTC**. Fix: say 22:17 UTC, or "read and checked 22:21 UTC".
- **N2. Stale docstrings.**
  - `tests/test_rc_translate_candidate_v6.py`'s module docstring still says "Opt-in: `rc0` still names candidate v5".
  - `load_switched`'s docstring stops at candidate v5 (no v6, no v6 → v5 fallback).
  - `switch_chain`'s says "candidate v5's own, then …".
- **N3. Fallback record when v5 is off too.** The outer `fallback` has `to = rc0-candidate-v4…` (the config that ran) but
  `path = configs/rc0/candidate_v5.json`. The printed line and the form label are correct, and `then` records v5 → v4. Fix: set
  `path` to `fb5["path"] if fb5 else CANDIDATE_V5`, or name the outer target `rc0-candidate-v5` and let `then` say where it went.
- **N4. FLEURS wording.** The docs say the read "on 2,000 fresh DailyMoth news sentences + 450 FLEURS sentences" found FL0.1
  non-inferior. The decision was on the 2,000 natural captions only; FLEURS is report-only (rule section 6, the verdict's estimand).
  Fix: "on 2,000 fresh DailyMoth news sentences (450 FLEURS sentences reported beside, deciding nothing)".
- **N5. Ledger's release bar is raw-only, and the projection is not machine-readable.** The release bar's wrist condition (amended
  2026-11-01) is pooled, left and right at both raw and 3 Hz. `wrist_drift_ledger_v6.json` sets `met` from raw only. At 3 Hz the
  levels are also inside here (1.117 / 1.128 / 1.106 against 1.364 / 1.399 / 1.289), so the result does not change. Fix: compute
  `met` from both, or label it raw-only. Also add `v5_on_same_set` (1.486 / 1.532 / 1.440, inside) and `projected_on_v5_set`
  (1.557 / 1.565 / 1.549, pooled outside by 0.011) next to `latest_level`, so the B1 facts travel with the ledger.
- **N6. The gate does not check the verdict's `code_digest` or `base_timing`** (v5's gate checks `LC_CODE_DIGEST`). This is redundant
  given the byte pin: I checked the pinned bytes carry `code_digest 65fd8aba…` (= the digest at `876d6f2`) and
  `base_timing.candidate_v5_sha256 36b40096…`. It is defence in depth only.
- **N7. Seen host.** The verdict's estimand marks dm70-fresh-v1-test as "a SEEN host". The release bar is defined on unseen signers.
  For the wrist reading of generated motion this matters little, but a sentence claiming the bar's wrist condition is "met" should
  name the set and its seen host (most docs already say "on that set").

## Files

- Review tests added: `tests/test_rc0_v6_switch_review.py` (6 tests; they kill the 7 non-equivalent surviving mutants).
- This report: `reports/rc0_v6_switch_review.md`.
