# Left-margin freeze read: rule (two stages)

**Declared 2026-12-30 00:40 UTC** (both stages together; this supersedes the declaration of 2026-12-30 00:19 UTC, see section 0), after two independent reviews of the rule and the code and their fixes (`reports/wrist_freeze_review.md`). Every job is given this file's SHA-256 as `WF_DECLARED` and runs from a bundle frozen at the declaring commit (`make_bundle_at.sh`, launched with `BUNDLE=`, never `POD=`, `GPU_STRICT=1`).

Eval only: nothing trains. Code: `scripts/wrist_freeze_read.py` (the read, both stages), `runpod/fleet/wrist_freeze.sh` (the job),
`scripts/wrist_comp/engine.py` (the variant engine), `scripts/wrist_comp/stage_guard.py` (the two-stage store guard),
`signtranslator/generation/wrist_composition.py` (the freeze); the held fresh baseline (`scripts/fresh_baseline_read.py`,
`runpod/fleet/fresh_baseline.sh`, `reports/fresh_baseline_rule.md` at 4d926c1) is embedded in stage B. Tests:
`tests/test_wrist_freeze_read.py` (both stages end to end on a local store, through each verdict; mutants),
`tests/test_rc_translate_candidate_v6.py`, `tests/test_wrist_composition.py`, `tests/test_wrist_comp_engine.py`,
`tests/test_wrist_stage_guard.py`. Research and evidence: `reports/wrist_composition_research.md`.

## 0. Erratum (2026-12-30): the declaration of 00:19 UTC is superseded

- **What happened.** The read was declared at 2026-12-30 00:19 UTC (a63f7f3, rule SHA-256 `66924a0e…`) and stage A launched from the
  bundle `code-wf-a63f7f3.tgz`. All five stage-A pods stopped in their smoke, at the a10 reproduction check (`smoke-check`), before any
  instrument read anything: the store refused
  `round20/phase-a/cache-w14b-r10/states/c006c7e3ab14d686f635-s11.npz` ("outside what the fresh baseline read may open"), status 2.
- **What was read.** On each pod only `inputs` ran before it: the dev set's pinned file (927 records, counted) and the stored cache indexes.
  No state, clip or report of the fresh sets was read, no instrument ran, no smoke draw was composed; the read's prefix holds only the five
  smoke logs (`stage-a/logs/smoke-20261230T00*.log`, counts and the refusal line only). Stage B never ran.
- **The cause.** The held baseline's refused-word check matches `/c00` (the How2Sign c00 test signer) anywhere in a key. The word-state
  files are named by a hex entry hash, and the entry `black`'s hash starts with `c00` (`c006c7e3ab14d686f635-s*.npz`), in a10's cache and in
  every stacked cache of draws 201–215 and 221–228: every pod of both stages would have stopped. The dry run did not load word states, so it
  did not see it.
- **The fix** (commit `c2f0f8b`): both stages exempt exactly the keys listed as chosen samples in the pinned a10 cache index and in the
  stage's stacked and timed cache indexes whose only refused-word hit is that hash collision (`wrist_freeze_read.c00_collision`,
  `listed_exemptions`); every other key, and any `c00` key not so listed, is refused as before. Tested on a store laid out like R2 (the
  smoke's reads through each stage's guarded store) and by three mutants.
- **Nothing else changed:** the question, the forms, the sets, the draws, the bars, the power and the cost are those declared at 00:19 UTC.
  This file is redeclared at 2026-12-30 00:40 UTC with this section added; the jobs run from a bundle frozen at the redeclaring commit, with this file's
  new SHA-256 as `WF_DECLARED`.

## 1. Question

On fresh DailyMoth captions no instrument has read, is RC0 candidate v5 with the left-margin freeze FL0.1 non-inferior to RC0 v5 on
instrument v1's likelihood margin over each form's own blank, keeping every guard, while lowering the pooled and left raw wrist speed?
If so, FL0.1 joins RC0 as candidate v6 (`configs/rc0/candidate_v6.json`; RC0 v5's pinned files untouched), switched on only by the
stage-B verdict whose SHA-256 is then pinned in code, and the wrist-drift ledger gains FL0.1's row at its DM70-test levels.

## 2. The lever and the forms

**FL0.1** (`wrist_composition.freeze_margin_clip`, `engine.compose_variant(..., {"freeze": {"left": 0.1}})`): in each word clip's
margin-0.1 window, the left (non-dominant) arm chain (`LeftUpperArm`, `LeftForearm`, `LeftHand`) and the left fingers are held at the
pose of the outermost margin frame whose left wrist lies within 0.1 shoulder widths of the left wrist's position at the annotated
sign's first (lead) or last (trail) frame, over every margin frame beyond it. The window, the plan, the frames, the right arm and every
other channel are R+P+L's. The finger filter follows, as on R+P+L.

| Form | Stage A | Stage B | Composition |
|---|---|---|---|
| R+P+L (RC0 v5, the base) | read | read | `meaning_pack_read.compose_at` at T*, margin 0.1, finger filter E |
| FL0.1 | read | read | the same words, plan and frames, `engine.compose_variant` with the freeze, finger filter E |
| R+P (v4), official | no | read (the baseline's) | the baseline's |
| real, blank at the real length | no | once, the baseline's reference | the baseline's |

- **FL0.1 is never a copy.** Its state is reused only under a key holding the variant (`wrist_composition.variant_key`). Each draw's
  control refuses a caption where FL0.1's pre-filter state is R+P+L's although the freeze held a frame, or differs although it held
  none (the record carries both digests and the frozen-frame count).
- **Texts:** every reader's reference and partner are the plan's sentence by sentence (the engine's order checks; the baseline's
  text-aware maps).

## 3. Sets, draws and the store guard

| Stage | Set | Captions | Clusters | Draws | Pods |
|---|---|---:|---:|---|---|
| A | `dm70-fresh-v1-dev` `40af85a6…` | 927 | 48 episodes | 221–228 (8) | 2, 2, 2, 1, 1 |
| B | `dm70-fresh-v1-test` `e637ff87…` (+ FLEURS `95f3e82b…`, report only) | 2,000 (+450) | 230 episodes | 201–215 (15) | 3 each |

- **Stage A's store** (`stage_guard`, mode A) opens the dev set and its clips' states and reports, never the test set or FLEURS.
- **Stage B's store** is the baseline's guard (the dev set refused) and **opens no key of the fresh-set prefix until stage A's stored
  verdict says go** (`wrist_freeze_read.configure`, `allowed`). Stage B's job also runs `stage-a-go` under `WF_DECLARED` first and stops
  (status 4) otherwise, and its verdict refuses unless stage A's verdict is go under the same rule and code.
- **Draws:** stage A's 221–228 hold stored stacked and timed caches; each stage builds an extra cache of the entries those lack, with
  the official recipe. They are disjoint from stage B's 201–215 and from the development reads' 217–220.
- **Stage B reads 15 of the held baseline's 16 draws (201–215), fixed now (review N2).** At 16 draws pod 0 would hold 4 and run
  23.8–31.3 h, past the 30 h per-pod budget at the slow end of the measured rate; at 15 every pod holds 3 (18.0–23.6 h). The margin's
  standard error is held by the 230 episodes, not the draws (section 7). This departs from the baseline rule's 16 draws; its report-only
  section is computed on the same 15. No pod waits on another and nothing depends on a smoke's timing.
- **Timeouts:** stage B's `run-draw` gets 36,000 s by default (8,399 reads at up to 2.6 s each plus loading), stage A's 21,600 s; every
  step is also capped by the pod's 30 h budget.

## 4. Instruments and measures

Instrument v1 (`back-translator-kp2d-uwb-ft-v1`): per-token likelihood of the own caption, of the partner caption (the derangement)
and of the blank at each form's own length; beam-4 hypotheses for BLEU. Recogniser v2: own-word recall and next-caption recall. The six
wrist readings (`keypoint_statistics.wrist_speed`, raw and 3 Hz). Differences FL0.1 − R+P+L, paired per draw and caption, the mean over
draws of the mean over captions; the two-way percentile bootstrap over draws and episodes (`modality_read.resamples`, `twoway`).

## 5. Stage A: go or no-go (`--stage A verdict`)

Point estimates (`difference`) of FL0.1 − R+P+L on the 927 dev captions (intervals, from 10,000 resamples, reported beside them):
- margin ≥ −0.015 nats; sentence-specific margin ≥ −0.015; spotting (own − next) ≥ −0.02;
- raw pooled and left wrist differences ≤ −delta (−0.01716, −0.01763).

**Go** if all five hold; **no-go** otherwise (stage B does not run, the freeze is closed under this rule). FL0.1's dev raw levels
against the real-signer span are reported beside the decision and decide nothing. Nothing is adopted at stage A; its captions never
enter stage B. Void (the engine's `void_reasons`): written, no figure, no-go.

## 6. Stage B: the decision (`--stage B verdict`)

On the 2,000 natural captions, FL0.1 − R+P+L:
- **Primary:** likelihood margin, one-sided 97.5% lower bound (`lower_adjusted` at 0.025) above **−0.015** nats (non-inferiority);
  above 0 is reported as superiority.
- **Guards:** sentence-specific margin, one-sided 97.5% lower bound above −0.015; BLEU (paired corpus BLEU), lower bound above −0.50;
  spotting (own − next recall), the 2.5th percentile of the bootstrap (`ci95[0]`, one-sided 97.5%) above −0.02; the project-wide wrist
  guard (`wrist_guard_history.side_rule`, delta 2.5% of the span's width, raw readings), which a lowering lever fails only by falling
  more than delta below the span's bottom from inside it.
- **Wrist aim (binding):** the one-sided 97.5% upper bounds of the raw pooled and left differences below −delta (−0.01716, −0.01763).
- **Adopted** if the primary, every guard and the wrist aim hold. The verdict carries `adopted`, `superior`, `decision`
  `[R+P+L+FL0.1, R+P+L]`, the checks, the ledger row (FL0.1's DM70-test raw levels, inside or not; the release bar is met only if all
  three are inside) and the baseline's report (report only; void by its own reasons if its reference is).
- **Refused, nothing written:** another rule or code in a draw's control; a draw missing; a set not at its size; stage A not go.
- **Void, written, no figure, not retried:** the engine's `void_reasons` (a control that did not hold, a smoke, another plan, the sets
  out of order, words, lengths or blank likelihoods differing between draws).

## 7. Power (from `reports/wrist_composition_research.md` §5.5)

The baseline's planning model and two-way bootstrap on DM70 test's 230 episodes and **15 draws**, with FL0.1's second-development
figures (`reports/wrist_composition/power_FL0.1_15draws.json`): the margin guard passes with 0.97 / 0.75 / 0.51 at a within-episode share
of 0 / 0.2 / 0.5 (SE 0.0020 / 0.0028 / 0.0038, the same as at 16 draws), the other guards at 0.89 or more; adoption through both stages
about 0.97 / 0.64 / 0.32. The development data put the share near 0. The margin guard is the limit, and no feasible size
moves it.

## 8. Compute (the baseline's measured rates: 1.8–2.6 s per caption-form read, 2,892 cache samples per L40S-hour)

| Stage | Per draw (dry run, `reports/wrist_freeze_dry_run.json`) | Total | Cost at $1.09/h |
|---|---|---|---|
| A (8 draws) | 1,854 reads (R+P+L and FL0.1 on 927 captions) + a 116-entry extra cache: 1.6–2.0 h | 16–19 h with smokes; busiest pod 3.7–4.6 h | about $18–21 |
| B (15 draws) | 8,399 reads (the baseline's 5,949 and FL0.1 on 2,450) + a 290-entry extra cache: 5.8–7.7 h | 91–119 h with smokes, plus the reference 2.5–3.6 h | about $102–134 |

Five L40S at $5.45/h, under the $6/h cap; stage B's busiest pod (3 draws) runs 18.0–23.6 h, inside the 30 h budget.

## 9. Launch (after the declaration only; no other project GPU pod running, total project spend under the $6/h cap)

```
bash make_bundle_at.sh <c> code-wf-<c>.tgz
# stage A
for p in 0 1 2 3 4; do
  BUNDLE=code-wf-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh wfa-p$p "WF_STAGE=A WF_PHASE=draws WF_POD=$p WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh" &
done; wait
BUNDLE=code-wf-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh wfa-verdict "WF_STAGE=A WF_PHASE=verdict WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh"
# stage B, only if stage A's verdict says go (the job checks it again)
BUNDLE=code-wf-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh wfb-p0 "WF_STAGE=B WF_PHASE=draws WF_POD=0 WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh" &
for p in 1 2 3 4; do
  BUNDLE=code-wf-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh wfb-p$p "WF_STAGE=B WF_PHASE=draws WF_POD=$p WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh" &
done; wait   # the reference starts only after all five draw pods have ended (five pods at most, $5.45/h); every pod runs its own smoke first
BUNDLE=code-wf-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh wfb-ref "WF_STAGE=B WF_PHASE=reference WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh"
BUNDLE=code-wf-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh wfb-verdict "WF_STAGE=B WF_PHASE=verdict WF_DECLARED=<sha256> bash runpod/fleet/wrist_freeze.sh"
```

**Keys:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/wrist-freeze-read/stage-a/` and `/stage-b/` (`inputs/`, `caches/`, `draws/`,
`reference/` (B), `smoke/`, `partial/`, `void/`, `logs/`, `verdict.json`).

## 10. Selection history and limits (stated before any read)

- FL0.1 was chosen on a second development set (600 spent OpenASL captions of the L-confirm read, dev draws 217–220) by a rule
  committed before that read finished (`reports/wrist_composition/arm_choice_rule.txt`, 1f81d25); about 20 forms were read earlier on
  one D20 draw (`reports/wrist_composition_research.md` §6). Nothing on the DM70 sets was read.
- DailyMoth is a seen host; the real reference is the stored 224-px extraction (the baseline's caveat).
- Automatic readers only. v1 and recogniser v2 read the generated left hand; neither says whether a still weak hand reads as natural.
- The release bar is judged by the ledger on FL0.1's own DM70-test levels; no development figure supports it there.
