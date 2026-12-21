# W2(b): rule for the finger-filter read on W5's draws

**Declared 2026-12-21 10:52 UTC** by the coordinator under the owner's delegation, after three independent reviews (4b38eaf: no-go, seven fixes; 6be617a: no-go, three fixes; a0cee0a: go). W5's verdict did not exist when this line was written; no W5 draw had been read by any finger filter.

The coordinator declares it under the owner's delegation, after an independent review, by replacing the status line above with the declaration line and its UTC time. The job (`runpod/fleet/w2b_finger_read.sh`) refuses a declared read until `W2B_DECLARED` is this file's SHA-256 and the status line is replaced (`tok_rt_read.check_declared`). It also refuses until W5's verdict is stored.

Evaluation only: nothing trains, and nothing generates. The word draws are W5's stored caches, read as stored.

The local evidence is in `reports/w2b_finger_filter.md`. The code is:
- `scripts/w2b_finger_read.py`;
- `scripts/round15_compose_eval.py --finger-filter-report`;
- `signtranslator/generation/composition_v2.finger_filter_state`;
- the job, `runpod/fleet/w2b_finger_read.sh`.

## 1. What is read

**Two arms, both filters chosen from W2(a)'s two-view confirmation spectrum.** Both are zero-phase Butterworth filters on the 15 finger joints of each hand. The wrist, arms, face, clock and marks are untouched.

| Arm | Filter | Where it comes from |
|---|---|---|
| **E** | 5 Hz, 4th order | The confirmation edge: the first 0.5 Hz bin whose lower bound is at or below 0 |
| **W** | 1.9 Hz, 1st order | The confirmation half-point, as a relative-Wiener fit |

**Pairing.** Each arm is the base form's `core_crossfade@predicted` state, filtered (`core_crossfade@fingers-5-4`, `core_crossfade@fingers-1.9-1`). It is paired with the unfiltered state in the same run, on the same draw and the same sentences.

**Base arm.** This choice is fixed here, before W5's result is known:
- **W5's verdict adopts a variant** (V1, V2 or V3): the base is that variant, with its own options.
- **W5's verdict adopts none, or is void:** the base is the official form, `--core-margin 0.1`.
- **No W5 verdict is stored**, or the stored one doesn't name W5's declared commit `49ce09bc…`: nothing is read.

**Draws: W5's 24 stored draws, 9 to 32.** Each draw is the cache W5's verdict read: `round20/w5-variants/draw{K}-cache/attempt{A}/index.json`, best of 16 by v3d, gains on, official recipe.

**Only the draws are fresh for this question.**
- **The sentences and arms are not new.** Both arms were already read locally, on v1, on these same 240 sentences of a10's stored draw (section 7).
- **What is fresh are the draws.** Both filters' cutoffs were fixed from W2(a)'s two-view data, and the local checks used A5/D20 stored reads (a10's stored draw, rebuilt). None of this read's filters has ever been applied to draws 9–32, or read on them. W5 reads only its own arms, never a finger filter.
- **The difference is within-draw post-processing.** Filtered minus unfiltered is computed inside each draw, so W5's reading of the same draws doesn't bias it.

**Sentences: D20's 240 sentences outside the rater draw.**
- **The set:** `round20/w2b-fingers/inputs/d20-nonrater.json`, sha256 `6aab179407b0f5cf878e1735bd8cfe720b6a95ee7de315b77b8b77d09065cb97`, in D20's order.
- **Its source:** `sentence-set` builds it from D20 (`d311703b…`) minus the 260 signs of `rater-read-1/w14b-n16-predicted/index.json` (`1fec2287…`). It uses signer groups c01, c03 and c05 only.
- **On each pod:** `inputs` rebuilds the set and refuses any byte difference from the pin.
- **Not read:** the rater-draw sentences, C20, the reserve, How2Sign test and c00.
- **Words:** six sentences have no vocabulary word. They read as `blank@predicted` in every form and add zero differences.

**Per draw.** One `round15_compose_eval.py run`:
- on that draw's cache, with W5's list (`--wrist-span-read` included) and the base arm's options;
- with `--finger-filter-report 5,4 --finger-filter-report 1.9,1`;
- then a `--report-only` merge.

## 2. Instruments

- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`, step 9000, `2e3ded3f…`) decides.
- **Recogniser v2** is the spotting guard.
- **BLEU is report only.**

## 3. Control per draw (before the draw counts)

The base form of this run is checked against W5's stored shard of the same draw and arm, sentence by sentence (`control`):
- motion and the @predicted plan exactly;
- the per-clip own-reference likelihood of `core_crossfade@predicted`, `real`, `blank` and `blank@predicted`, each within **1e-3**, with equal token counts. The batch shape differs from W5's 500 sentences; locally, on CPU, the largest difference was 1.5e-4.

Hypotheses and spotting differences are counted and reported. They don't gate.

**A miss voids the read: void; not retried.**
- A void marker is written.
- The failed draw is still promoted to `draws/draw{K}/`: its shard, report, and `control.json` with `reproduced` false.
- The pod stops with status 3, and the other pod stops before its next draw.
- The verdict is written as void, whatever draws are missing. Nothing is adopted, and the read is not retried with this code.

## 4. Rule

Every condition below is read per arm over all 24 draws and 240 sentences. The bootstrap is two-way percentile, 10,000 resamples, seed 0. Each resample takes 24 draws and 240 sentences with replacement, independently (`w5_variant_verdict.twoway_mean`). Each instrument condition is one-sided at **0.025/2**, Bonferroni over the two arms.

Spotting (d) keeps its 95% level, as in W5's rule: "(d) keeps its precedent level, which only makes adoption harder." 

- **(a1) Finger speed, the target.** Dominant-hand mean geodesic finger speed, filtered over unfiltered. The hand is chosen by arm travel on the unfiltered state, which no finger filter changes (`hand_motion_compare`, `speed_raw`). The statistic is the mean over draws of each draw's ratio of sentence sums. **Pass:** its 95% upper bound is at most **0.85**.
- **(a2) Two-view agreement, the target.** Fixed before this rule, from W2(a)'s real single-camera D20 with both views filtered: the filtered lower bound must exceed raw's upper bound.
  - Velocity agreement: raw 0.0147 [0.0107, 0.0186]; E 0.0411 [0.0349, 0.0470]; W 0.0658 [0.0552, 0.0760].
  - Source: `reports/w2b_finger_filter.md` section 2; scratch `evalreal.json`, sha256 `dec08d10…`.
  - Both arms pass. This is a floor, not evidence.
- **(b) Guard 1: likelihood over blank.** Per sentence, own-reference likelihood per token of the filtered form minus that of the unfiltered form. The blank is shared, so this equals the difference in margin over blank. **Pass:** lower bound above **−0.015 nats**.
- **(c) Guard 2: sentence-specific likelihood.** Per sentence, (own minus deranged reference) of the filtered form minus the same for the unfiltered form, using the run's own derangement. **Pass:** lower bound above **−0.015 nats**.
- **(d) Guard 3: spotting.** Recogniser v2's own-word recall, filtered minus unfiltered. **Pass:** 95% lower bound above **−0.02**.

**Adoption.**
- An arm passing (a1), (a2), (b), (c) and (d) is eligible.
- **Both eligible: E**, the smaller change.
- One eligible: that one.
- None: no finger filter.
- Every condition is printed in the verdict, and every figure is reported, including the t interval over draws and BLEU (report only).

**What adoption means.** The adopted filter becomes an option of the base form (`--finger-filter`) for later reads and the main rater read's later arms, if the owner and the board agree. Training targets are never filtered under this rule.

**Refused (no verdict written):**
- a draw's `control.json` naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's own;
- a `--bootstrap` other than the rule's 10,000 on a declared verdict;
- with no void reason, a declared draw that isn't final (its `draws/draw{K}/control.json`);
- a draw folder without exactly one run report and one shard;
- W5's verdict missing or not its declared read's.

**Void (a verdict is written whatever draws are missing, nothing is adopted, the job exits 3; not retried):**
- a draw's control didn't reproduce W5's read, or is a smoke's or another arm's;
- a draw's cache isn't W5's draw, best of 16, gains on;
- the base arm's options aren't the arm's;
- the finger filters aren't exactly E and W;
- the sentences aren't the pinned set in its order;
- timing or recogniser not W5's;
- a shard isn't its report's;
- `real` or `blank` likelihoods differ between draws, which would mean another environment.

## 5. Running it: write-once, first read stands

**Pods.** Two L40S pods (`GPU_STRICT=1 GPU="NVIDIA L40S"`): pod 0 reads draws 9–20 and pod 1 draws 21–32. They start only after W5's pods are gone; two pods cost $2.22/h, inside the $6/h budget.

**Smoke first.** Each pod first runs a smoke, uploaded under `smoke/`. Nothing decides on it.
- It reads none of the 24 draws: it uses a10's stored cache (`d316d544…`) and checks the base form against a10's stored shard (`659b4f00…`).
- It reads only the set's first 5 sentences.
- It adds nothing new: the local CPU read already covered a10's draw on these sentences.
- It needs no W5 verdict.

**Preflight**, on each pod:
- the declared SHA;
- nothing standing outside `smoke/`, `partial/`, `logs/`, `void/`, `started/`, `inputs/`, `plans/` and `draws/`;
- no void of this code;
- no unlogged start marker of the same pod, unless named abandoned with "pod <id>" in the cause;
- a cause after any earlier declared run or void;
- every seen draw of the pod named in `RECOVER_DRAWS`; otherwise it refuses;
- every stored `control.json` under `draws/` and `partial/`, from both pods, written by this code digest in this environment record (Python, torch, transformers, tokenizers, GPU). Any difference refuses before anything is spent, so the two pods can't mix code. `recover-draw` also refuses a stored `control.json` written by other code.

**Start marker.** Each pod writes `started/v1-<digest>-<UTC>p<pod>.json` before its first declared draw. It checks again after writing, so two runs of one pod that started at the same moment both stop.

**Before each draw** a pod stops if any void marker of the read stands. Only a void stops it. A failure of the other pod doesn't, so one transient failure can't stop both pods for good; each pod's own rerun goes through its preflight.

**Per-draw uploads.** Each draw's files go to `draws/draw{K}/` in order (shard, merged report, then `control.json` last as the draw's commit key), write-once. The verdict job uploads `verdict.json` last of all.

**First read stands.**
- **Final draws.** A draw whose `control.json` stands is final and is never read again.
- **Seen draws.** A draw is seen, and never read again, if either:
  - its shard was uploaded under `partial/<run>/draw{K}/` after a failure; or
  - any key stands under `draws/draw{K}/` without its `control.json` (a cut upload).
- **Recovery.** `recover-draw` finishes a seen draw, and runs only after the declared preflight that names it, under the declared rule.
  - It takes the draw's files from that source and from whatever `draws/draw{K}/` already holds. Two copies of one name with different bytes refuse.
  - It merges if needed. It keeps a stored `control.json` as it is, and otherwise runs the control on the shard. It writes `recovered-from.json`.
  - It resumes the upload: keys already stored are skipped if byte-identical and refused if any differs, with `control.json` last.
- **Failures.** A failure uploads the unfinished work to `partial/<run>/` only.

**Recorded in the verdict:** the declared SHA-256 and the rule's declaration time, next to W5's verdict object's stored `LastModified` time, its key and its SHA-256.

**No outcome figures in stdout or the logs.** The runs' and merges' own output stays on the pod.

**Timeouts:** run 1 h 30 min; merge 20 min; control 15 min; uploads 10 min; verdict 1 h. The budget is 7 h per pod.

## 6. Power (local per-sentence SDs from one stored draw; 24 draws, 240 sentences)

**Planning formula:** SE₂₄ = SE₁ · √(ρ + (1 − ρ)/24 + r²/24). ρ (the sentence share) and r (the draw-effect ratio) are unknown for a post-processing difference; the table shows ρ = 0.4, r = 0 and the worst case ρ = 1, r = 1.

| Arm, guard | Local estimate | SE₁ (240) | Power at the local estimate | Power if the true effect is 0 |
|---|---|---|---|---|
| E, over blank | +0.0016 | 0.0030 | 1.00 / 0.999 | 1.00 / 0.996 |
| E, sentence-specific | −0.0019 | 0.0037 | 0.999 / 0.89 | 1.00 / 0.96 |
| W, over blank | +0.0070 | 0.0056 | 1.00 / 0.95 | 0.97 / 0.65 |
| W, sentence-specific | −0.0125 | 0.0070 | **0.045 / 0.03** | 0.85 / 0.44 |

- **E is expected to pass.**
- **W is expected to fail guard (c)** if its local estimate holds.
- A failed W isn't evidence that W harms content (`reports/w2b_finger_filter.md` section 4, the caveat on v1's training data).

## 7. Known when written

- **Every local figure** in `reports/w2b_finger_filter.md`, including v1 on CPU for both arms on these 240 sentences of a10's stored draw, and v1's response over six more cutoffs. That response was seen after both arms were fixed, and no arm moved because of it.
- **W5's results are not known.** Its verdict was not read when this was written; only its stored files' names and structure were listed.

## 8. Compute (estimate; nothing has run on a pod)

**Per draw:** a 240-sentence run reading nine forms on v1 (beam search and likelihood) and spotting three, plus the merge and the control, takes about **20–25 min on one L40S**. This is scaled from a10's 1,740 s for 500 sentences and seven forms.

| Item | Estimate |
|---|---|
| 24 draws | about **8–10 GPU-hours** |
| Two smokes and setup | about 1 GPU-hour |
| Total | about **9–11 L40S-hours, about $10–12** at $1.11/h |
| Wall time | about 4.5–5.5 h on two pods |
| Worst case (budget plus one run past it) | about $21 |
| Verdict | CPU, minutes |

**Commands, after the declaration:**

```
cd ~/.sign-translator-ops
GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh w2b-smoke "W2B_PHASE=draws W2B_POD=0 SMOKE=1 bash runpod/fleet/w2b_finger_read.sh"
for p in 0 1; do
  GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh w2b-p$p "W2B_PHASE=draws W2B_POD=$p W2B_DECLARED=<sha256> bash runpod/fleet/w2b_finger_read.sh" &
done; wait
CPU=8 DISK=50 bash run_job_pod.sh w2b-verdict "W2B_PHASE=verdict W2B_DECLARED=<sha256> bash runpod/fleet/w2b_finger_read.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/w2b-fingers/`.
