# Independent review: wrist freeze read FL0.1 and candidate v6 (branch `wrist-composition-research`, head `fe02abd`)

Written 2026-12-29 22:40 UTC. Adversarial review **before** the two-stage read is declared. Scope: the rule
(`reports/wrist_freeze_rule.md`, SHA-256 `19b39a8f…`, no declaration line), `scripts/wrist_freeze_read.py`, `runpod/fleet/wrist_freeze.sh`,
the freeze (`signtranslator/generation/wrist_composition.py`, `scripts/wrist_comp/engine.py`, `scripts/wrist_comp/stage_guard.py`),
candidate v6 (`configs/rc0/candidate_v6.json`, `configs/rc0/candidate_v6_code_pins.json`, the `scripts/rc_translate.py` edits), the tests,
the DailyMoth static-guard edit and `reports/wrist_freeze_dry_run.json`; against the held baseline (`fresh-baseline-read` @ `4d926c1`) and the
previous review's B1–B5.

What the reviewer did (Mac, `nice`, one BLAS thread; no pod, no GPU, nothing declared, nothing pushed to main): read every changed line
of the read, the job, the guard, the freeze, the engine and the v6 edits, and the baseline/meaning-pack functions they rebind; reran the
R2 dry run of both stages (counts only, no instrument); listed the read's R2 prefix; composed R+P+L and FL0.1 on 1,200 spent development
captions (OpenASL, draws 217–218, motion only, no instrument) to test the per-draw control on real data; wrote 27 adversarial test functions (93 cases;
`tests/test_wrist_freeze_review.py`, `tests/test_rc_translate_candidate_v6_review.py`); ran 48 source mutants in an isolated worktree and the
author's 32-mutant harness. **No DM70 dev or test caption, state or report was read by any instrument; the dry run read the two sets' texts
for counts exactly as the committed dry run did; nothing of C20, the reserve, rater draws, How2Sign test or c00 was opened.**

## Verdict

**Not ready to declare: two blocking findings (B1, B2), both small fixes.** Everything else the brief asked about holds:

- **Hygiene: holds in the code path.** Stage A's store opens the dev set, its clips' states and reports and this read's prefix, never the
  test set, FLEURS or their states (`stage_guard.allowed` mode A; tested, mutants killed). Stage B's store refuses every key of the
  fresh-set prefix (get, exists, list, states, `DONE.json`) until a stored stage-A verdict says go, and writes only under `stage-b/`; the
  job runs `stage-a-go --declared-sha` before `inputs`; the stage-B verdict refuses a stage-A verdict that is missing, void, no-go, or of
  another rule or code (review tests). One hardening gap (N1). The dry run confirms the gate is closed on R2 today and the read's prefix holds
  **0 keys** (nothing launched).
- **FL0.1 is always composed and read itself:** separate `variant_key`, `copy_source` returns None for it in both stages, the control
  refuses a copy, a missing variant, a state equal to R+P+L's with frozen frames, and a changed state with none. **On real compositions the
  control holds:** 1,200 of 1,200 (OpenASL dev, draws 217 and 218): 34 froze nothing and are bit-identical to R+P+L, every other one differs;
  0 control misses. So the control will not void the read spuriously.
- **Decision rules match the text exactly:** stage A on point estimates with inclusive bars (`>=`, `<=`), go only if all five hold; stage B
  with strict bars (`>`, `<`), one-sided 97.5% (`lower_adjusted` at 0.025 for margin, specific, BLEU; `ci95[0]` for spotting; the upper
  bound via the negated lower for the wrist aim), the project-wide side rule, natural stratum only, the two-way bootstrap over draws and
  **episodes** (`records[i]["video"]`, the DailyMoth episode). Each bar's edge, the clustering and the stratum restriction now have a test.
- **Failures:** a missing draw refuses the verdict (no figure); a control that does not hold is promoted void and the verdict is written
  void and not retried; the draws decision is write-once, from pod 0's smoke only, before any declared draw; stage B's declared plan refuses
  until it is stored. But the decision is near-certain to pick 15 draws (N2) and the 6 h run timeout is short for stage B (B2).
- **Candidate v6: opt-in and safe for v5.** Off until `WF_RULE_SHA256` and `WF_VERDICT_SHA256` are pinned; on only with v5's switch on, the
  pinned v6 file, the freeze's code byte for byte, no void marker, the pinned verdict bytes of the declared rule, adopted, decision and
  outcome; `rc0-candidate-v6` falls back to v5 first with a printed message and a fallback record. `rc0` still names v5; v4/v5 files, v5's
  code pins and canonical hash `36b40096…` and the avatar digest `5ea19db3…` are unchanged (diff empty); every new branch in
  `rc_translate.py` is guarded by `"wrist_freeze" in c` / `is_wfreeze`, the `switch_chain` addition reads a key only v6's switch has, and
  `lmiss_form` returns a record for every sentence, so FL0.1 applies to every v6 sentence. The v4/v5/translate/avatar/baseline suites pass.
- **The DailyMoth guard edit does not weaken the guard:** the seven `EVALUATION_ONLY` modules are exempt only from the "imports
  `signtranslator.data.dailymoth`" static check and stay under the no-training-dataset AST check; `devset.py` and `power_wrist.py` name DM70
  in text only, `stage_guard.py` reads keys only.
- **Dry run reproduces exactly** (below). **Cost fits the cap** (below), with B2 fixed.

## Blocking

### B1. The undeclared rule passes the declared-read gate

`wrist_freeze_read.check_declared` delegates to `tok_rt_read.check_declared`, which refuses only the words `DRAFT` and `NOT YET DECLARED`
in the first 4,000 bytes. The rule's head reads "written for independent review; no declaration line yet", which contains neither, so
**today** `WF_DECLARED=19b39a8f…` makes every job phase run as a declared read: preflight, start markers, draws, the reference (stage B binds
the baseline's `check_declared` to this one) and the verdict, whose `declared_utc` would be `null`. The rule itself says the jobs refuse
until the declaration line exists; the code does not enforce it, and `test_the_rule_passes_check_declared_and_carries_no_declaration_line`
asserts the unsafe state (it will also fail as soon as the declaration line lands).

Evidence: `tests/test_wrist_freeze_review.py::test_check_declared_refuses_a_rule_without_its_declaration_line` (xfail strict, fails today).

**Fix:** in `wrist_freeze_read.check_declared`, after `T.check_declared`, refuse unless `declared_time(rule)` is not None (a
`Declared YYYY-MM-DD HH:MM UTC` line in the first 4,000 bytes); make `verdict` refuse `declared_utc is None`; put `NOT YET DECLARED` back
in the rule's head until the declaring commit; replace the author's test with the review's (drop its xfail mark).

### B2. Stage B's run-draw timeout is below stage B's own estimate

`RUN_TIMEOUT` defaults to 21,600 s (6 h), the fresh baseline's value for its 5,949 reads per draw. Stage B reads **8,399** per draw (the
dry run). At the baseline's measured upper rate, 2.6 s per read, the reads alone take 21,837 s, before the draw's stacked, timed and extra
cache states and the models are loaded. At the slow end of the measured range every stage-B `run-draw` is killed at 6 h, on every pod, every
retry (a failure, not a void: about 6 h × 5 pods ≈ $33 lost per pass). The rule's launch lines do not set `RUN_TIMEOUT`.

**Fix:** default `RUN_TIMEOUT` to at least 36,000 s for stage B (`within` already caps every step at the pod's 30 h budget), and add a test
that the default is at least 1.4 × `STAGE_B_READS_PER_DRAW` × 2.6 s.

## Non-blocking

**N1. `configure()` opens the fresh sets on any stored go.** It calls `stage_a_verdict_go(raw)` without the declared rule or code digest, so
the engine commands run directly (`entries`, `plan`, `run-draw`, `dry-run`) open the test set on a go verdict of another rule or code. The job
path is protected (`stage-a-go --declared-sha`, then the verdict's own check), so this is hardening. Fix: `stage_a_verdict_go(raw,
declared=rule_sha256(), digest=code_digest())` in `configure` (the bundle's rule file is the declared one). Test:
`test_stage_b_store_stays_closed_on_a_go_verdict_of_another_rule_or_code` (xfail strict).

**N2. The 15-draw fallback is near-certain, so "16 draws" is not the default the text implies.** The smoke's seconds run from `SMOKE_T0`
over `index-sha`, `run-draw` and `control`: three Python processes, model loading and the draw's stacked and timed cache states, for about
24 reads. The threshold is 2.41 s per read; 60 s of fixed time on a 1.8 s/read pod already projects above 29.5 h
(`test_a_smoke_with_its_fixed_start_up_time_selects_15_draws`). The decision is still pre-registered, mechanical and stored before any
fresh read, so it biases nothing, but §3, §7 and the embedded baseline (held rule: 16 draws) should say what will happen. Fix: either pin
draws 201–215 now (3 per pod, busiest 18.0–23.6 h; the decision machinery and pods 1–4's wait go away), or decide from the reads alone
(`run-draw` stores the seconds between its first and last read). State the power at 15 draws.

**N3. Pods 1–4 idle up to 2 h on the GPU** waiting for pod 0's decision, and the full 2 h if pod 0's smoke fails (about $9). Goes away with
N2's first option; otherwise stop on pod 0's failure log or shorten `DECISION_WAIT`.

**N4. The read's own suites were thin on the verdict and the freeze path: 13 of 46 applied mutants survived them** (table below). The
important ones: `frozen_margin_frames` judging both wrists and the engine freezing against the margin-0.1 window would both make the control
void the read on real data (paid draws lost); FL0.1 unfiltered would read a form RC0 v6 does not ship; the spotting guard on the upper
percentile and the wrist aim on the lower bound would adopt on the wrong side. The review's tests kill all of them (below).

**N5. `engine.compose_variant`'s freeze branch had no unit test** (only real-data runs and the run-time control). The review adds one on
stand-in planning (`test_the_engine_freezes_against_the_margin_0_sign_window`).

**N6. `candidate_v6_code_pins.json`'s `commit` is `pending-declaring-commit`**, and `wfreeze_code_pins`' docstring says the file "names the
read's declaring commit"; nothing checks it, and a commit cannot carry its own hash. Name the parent commit or drop the claim; rewrite
`WF_CODE_PINS_SHA256` only if a pinned file changes.

**N7. Launch text:** §9 waits for all five stage-B pods before launching the reference (right for the cap); §3/§9's "on the first pod freed"
should say so. Stage A's separate `wfa-smoke` pod and every declared pod's own smoke are both run; the standalone smoke is redundant.

**N8. Context, not a defect:** on the second development set FL0.1's pooled projection stays just above the span (1.550 against 1.546),
left and right inside; adoption alone may not meet the release bar. The ledger row reports it from DM70 test, as the rule says.

## Reproduced

| Check | Committed | Rerun 2026-12-29 (before 22:23 UTC) | |
|---|---|---|---|
| Stage A: dev records / pinned, episodes | 927 / 927, 48 | 927 / 927, 48 | equal |
| Stage A: entries, extra, reads per draw, stored caches, timing misses | 749, 116, 1,854, 8, 0 | same | equal |
| Stage A: hours per draw, L40S-h, $ , busiest pod | 1.57–1.98, 16.2–19.4, 18–21, 3.7–4.6 h | same | equal |
| Stage B: natural 2,000 + FLEURS 450 at pins, clusters | sha ok, 230 / 165 | same | equal |
| Stage B: entries, extra, reads per draw (R+P 2,450, R+P+L 1,049, FL0.1 2,450, official 2,450), caches, timing misses | 1,225, 290, 8,399, 16, 0 | same | equal |
| Stage B: gate | closed | closed | equal |
| Stage B: hours per draw, L40S-h, $, busiest pod (16 draws) | 5.8–7.67, 96.5–126.3, 105–138, 23.8–31.3 h | same | equal |
| R2 keys under `round20/wrist-freeze-read/` | — | 0 | nothing launched |

The only difference is the code digest (`f4070e1a…`), which the committed file leaves out.

**Control on real compositions** (`compose_at` vs `engine.compose_variant` with `{"freeze": {"left": 0.1}}`, pre-filter digests, the
control's own rule): draw 217: 600 captions, 17 with no frozen frame (all 17 identical to R+P+L), 0 misses; draw 218: the same, 17, 0.

## Cost and the cap

Five L40S at $1.09/h = **$5.45/h**, under $6/h, as long as no other project pod runs (the rule says so) and the stage-B reference starts
after the five draw pods end (§9 as written). Per-pod 30 h budget: stage A busiest 3.7–4.6 h; stage B at 16 draws 23.8–31.3 h (over at the
slow end, hence the fallback), at 15 draws 18.0–23.6 h. Totals: stage A 16–19 L40S-h ($18–21); stage B at 15 draws 91–119 L40S-h
($99–129), at 16 draws 97–126 ($105–138); reference 2.5–3.6 h ($3–4); two CPU verdict pods, small. **About $120–155 in all** if stage A
says go; about $20 if it says no-go. B2 must be fixed or a slow pod repeats 6 h passes.

## Mutation run

48 mutants of `scripts/wrist_freeze_read.py`, `scripts/wrist_comp/stage_guard.py`, `signtranslator/generation/wrist_composition.py`,
`scripts/wrist_comp/engine.py` and `scripts/rc_translate.py` (review harness in the session scratchpad, isolated worktree at `fe02abd`; killed = the suites fail). The
author's harness: 32 of 32 killed (reproduced).

| Mutant | The read's and author's suites | With the review's tests |
|---|---|---|
| B: spotting guard on the upper percentile (`ci95[1]`) | survived | killed |
| B: wrist aim on the lower bound | survived | killed |
| B: set-size refusal dropped | survived | killed |
| draws read by other code accepted (`_refusals`) | survived | killed |
| stage B's declared plan without the stored draws decision | survived | killed |
| `stage-a-go` ignores the declared rule and code | survived | killed |
| FL0.1 not finger-filtered | survived | killed |
| draws decision exclusive at its limit (`<`) | survived | killed |
| a declared verdict at another resample count | survived | killed |
| `frozen_margin_frames` judges both wrists (other side not masked) | survived | killed |
| freeze: body validity mask dropped | survived | killed |
| engine: freeze against the margin-0.1 window | survived | killed |
| v6: compose check of the frozen count dropped | survived | killed |
| 33 others: every stage-B and stage-A bar, BLEU, guard, specific, clustering, stratum, comparator, superiority, stage A's verdict rule and code, control (copy, variant, change without frozen frame), store guards of both stages, inputs before go, variant dropped, draws-decision arithmetic, freeze arm/fingers/source frame, v6 pins, void marker, adoption, rule SHA | killed | killed |

**13 of 46 applied mutants survived the existing suites** (two v6 patterns needed more context to be unique; applied in the second run,
killed). **With the review's tests: 48 of 48 killed.** The author's harness (`scripts/wrist_comp/review_mutants.py`): 32 of 32 killed.

## The review's tests

`tests/test_wrist_freeze_review.py` (26 functions, 91 cases, 2 xfail strict for B1 and N1) and `tests/test_rc_translate_candidate_v6_review.py`
(1 function, 2 cases):
stage A's bars inclusive at their edges and decided on raw pooled and left only; stage B's bars strict at their edges; BLEU; the
project-wide guard on a right-wrist rise; episode clustering (four episodes: refused clustered, adopted if each caption were its own
cluster); natural stratum only; stage B against a stage-A verdict of another rule, other code, void or missing; the stage-B store refusing
get, exists, list, states and `DONE.json` before go and writing only under `stage-b/`; the declared-rule gate (B1); the draws decision at
its limit and with a smoke's fixed time; the stage-B plan without the decision; `stage-a-go` against rule and code; draws of other code;
the resample count; FL0.1 finger-filtered; the freeze's count agreeing with its change on 120 clip/tau cases (a still left arm beside a
moving right one included); invalid entries kept zero; the engine's freeze windows; v6's compose check refusing a count and state that
disagree. Run: `~/.venvs/sign-translator/bin/python -m pytest -W error tests/test_wrist_freeze_review.py
tests/test_rc_translate_candidate_v6_review.py`.

## Before declaring

1. Fix B1 and B2 (and preferably N1, N2); turn the two xfail tests into plain tests.
2. Update §3/§7/§9 for N2 and N7; rerun the dry run if the draws change.
3. Declaring commit: the declaration line (time from `date -u`), the new rule SHA-256 as `WF_DECLARED`, the bundle at that commit.

## Re-review of the fixes (head `acf2345`, written 2026-12-29 23:38 UTC)

Scope: `dd77e3a` and `acf2345` (the B1, B2, N1, N2/N3, N6 and N7 fixes) and what they touch. Same conditions as above: Mac, no pod,
nothing declared; mutants run in an isolated worktree at `acf2345`.

| Finding | Fix | Status |
|---|---|---|
| B1 undeclared rule passes the gate | `check_declared` also requires the `Declared … UTC` line in the first 4,000 bytes; both verdicts refuse without it; the rule's head is back to `NOT YET DECLARED` | **closed.** The current rule is refused (by the marker, and the line test refuses it with the marker removed); a copy with the line and no marker passes. Within `bound()` the engine's and the baseline's `check_declared` are this one in both stages, so preflight, the reference and both verdicts are gated. No line in the rule's head matches the declaration pattern by accident. |
| B2 stage-B run timeout | `RUN_TIMEOUT` 36,000 s for stage B (21,600 s for A), set after `STAGE`; `within` still caps at the 30 h budget | **closed** (tested on the job text; mutant to 21,600 killed) |
| N1 store opens on any go | `configure` checks the stage-A verdict against `rule_sha256()` and `code_digest()` | **closed.** The review adds a test of each half alone (right rule with other code, other rule with this code: both stay closed); two mutants that dropped one half survived the author's test and are now killed. |
| N2/N3 near-certain fallback, idle waits | stage B pinned to draws 201–215 (3 per pod); `draws-decision`, the pods' wait and the plan's decision field removed | **closed.** Inside `bound()` stage B's engine sees draws 201–215 and pods of 3. Stale wording only: `stage_guard.py` line 25 still says stage B's draws are "201-216", and the docstrings of `tests/test_wrist_freeze_read.py` still mention "the draws decision" (harmless). |
| N6 pins' commit placeholder | pins carry `kind` and `files` only, checked; `WF_CODE_PINS_SHA256` re-pinned (`b2746830…`); every pinned file's bytes match | **closed.** The review adds a test for a pins file with only its kind changed (mutant "kind not checked" survived, now killed). |
| N7 launch text | standalone stage-A smoke pod dropped; reference after all five draw pods | **closed** |

**Power and cost at 15 draws** (`reports/wrist_composition/power_FL0.1_15draws.json`, 200 replicates): margin guard 0.97 / 0.745 /
0.505 at a within-episode share of 0 / 0.2 / 0.5 (16 draws: 0.975 / 0.775 / 0.49; SE 0.00196 / 0.00284 / 0.0038 against 0.00195 /
0.00285 / 0.00383, so the drop is simulation noise); adoption 0.965 / 0.642 / 0.317 as the rule states. Stage B: 15 × (5.8–7.67) + 6 ×
0.6 = 90.7–118.7 L40S-h, $99–129, plus the reference 2.5–3.6 h (≈ $3–4; the rule's $102–134 includes it); busiest pod 3 × (5.8–7.67) +
0.6 = 18.0–23.6 h, inside 30 h. Five L40S at $5.45/h, under the $6/h cap. In all about $120–155 if stage A says go.

**Dry run rerun on `acf2345`** (R2, counts only): equal to the committed `reports/wrist_freeze_dry_run.json` in every field (stage A
unchanged; stage B 15 draws, 15 stored caches complete, 8,399 reads per draw, 290 extra entries, the gate closed); only the code digest
differs (`f0e4c042…`, left out of the committed file). The read's R2 prefix still holds 0 keys.

**RC0 untouched:** against `main`, `candidate_v1`–`v5.json`, `official.json`, `candidate_v5_code_pins.json` and the avatar code are
unchanged; `CANDIDATE_V5_CONFIG_SHA256` `36b40096…` and `LC_CODE_PINS_SHA256` `00158c53…` as on main; the avatar digest `5ea19db3…`
in every config; `candidate_v6.json` unchanged since the review (`bd657e74…`).

**Mutants:** the author's `scripts/wrist_comp/review_mutants_freeze.py`: **49 of 49 killed**. The review's 7 further mutants of the fixes:
4 killed at once (check_declared reading the module rule instead of the given file, stage B at 14 draws, the 6 h timeout restored, the
verdict's line check dropped); 3 survived (each half of the N1 check alone, the pins' kind check), killed by the tests added now
(`test_stage_b_store_needs_both_this_rule_and_this_code`, `test_the_pins_file_of_another_kind_is_refused`). Targeted suites (the read,
the review, v6, the freeze, engine, guard, DailyMoth guard, v4, v5, the baseline) pass with `-W error`.

**Verdict: ready to declare.** No blocking finding remains. At the declaring commit: replace the `NOT YET DECLARED` status line with
`Declared YYYY-MM-DD HH:MM UTC` (from `date -u`), pass that commit's SHA-256 of the rule as `WF_DECLARED`, freeze the bundle at that
commit, and keep no other project pod running during the read.
