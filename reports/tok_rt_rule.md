# Tokenizer round-trip read rule

**Declared 2026-12-21 05:02 UTC** by the coordinator, after five independent reviews of the code and rule (17e71a3: go with fixes; ee8c063: one finding; 280972a: two findings; 2b19a0a: go with six robustness fixes; f5281d6: go). The job refuses a full read unless `TOK_DECLARED` is this file's SHA-256 (`scripts/tok_rt_read.py preflight`). Nothing below had been read when this line was written.

Design: `reports/phase3_coverage_and_tokenizer.md`, section 2.3. Code: `scripts/tok_rt_read.py`, job `runpod/fleet/tok_rt_read.sh`.

## Question

At the deployable predicted timing, how much does d2's round trip cost real monocular signing and stitched real words, on v1? Is the loss in the codebook or in the autoencoder? Is it v1-specific?

Stored reads already answer part of it at true length: real monocular, nearest fill, through d2 loses −0.0168 nats [−0.0260, −0.0079] and −0.262 BLEU [−0.613, +0.077] on v1. This read adds predicted timing, stitched real words without any round trip, the no-quantiser split, the parent and the mirror, and a re-encoding control.

## What is read

- **Clips.** D20's 500 sentences. C20, the reserve and How2Sign test are not read, and neither is c00. The list is `s2_lib`'s pinned D20. Oracle word records come only from the train records of `asllvd-text-v1`, `rit-text-r6` and `wlasl-text-r6` (`parent_controls.check_word_record`). ASL Citizen and STEM Wiki are not read.
- **Tokenizer.** d2, step 5000 (`021ee00a`), no gains. Every form uses nearest-valid fill: each untracked frame of a joint holds its nearest tracked value (`tok_v1` `v0_nearest_fill`).
- **Predicted length.** Each sentence's predicted frames: max(1, round(predicted seconds × 24)), with predicted seconds from the token count (pin −0.083, 0.3691, n 18,289). This is a10's `blank@predicted` length. On D20 it must equal the stored a10 shard's `frames_blank_predicted` on every clip, or the build stops.
- **Instruments.** v1 (`2e3ded3f`, step 9,000) decides. The parent (`f1ff9446`, step 76,000) decides condition 4 (its ΔO direction) and nothing else. The mirror (`1a996cfc`, step 9,000) is report only.

| Code | Form | Length | Role |
|---|---|---|---|
| R1 | `nearest_monocular`: real monocular, nearest fill | true | anchor, stored |
| R2 | `round_trip_monocular`: R1 through d2 | true | control on v1 (path read `0ce7d0d7`), report only |
| R3 | `nearest_monocular_predicted`: R1 time-scaled to the predicted frames (`compositional.time_scale`) | predicted | new |
| R4 | `rt_nearest_monocular_predicted`: R3 through d2 | predicted | new |
| R5 | `noquant_nearest_monocular_predicted`: R3 through d2's encoder and decoder, no quantiser | predicted | new |
| O1 | `d<k>_oracle_nearest_predicted`: parent-controls' oracle words, picks, cut, plan and stitch; each picked clip nearest-filled, no round trip | predicted | new |
| O2 | `d<k>_oracle_rt_nearest_predicted`: each picked clip nearest-filled, then through d2, then the same cut and stitch | predicted | new |
| O3 | `d<k>_oracle_noquant_predicted`: as O2 without the quantiser | predicted | new |
| O4 | `d<k>_oracle_stored`: the stored oracle states (neutral-fill input, through d2) | predicted | control |
| O5, O6 | `d<k>_oracle_nearest_true`, `d<k>_oracle_rt_nearest_true`: O1 and O2 planned to the reference's frames | true | report only |
| C1 | `official_predicted`: a10's official `core_crossfade@predicted`, rebuilt from the W14b cache `d316d544` | predicted | control on v1 (a10 `85388696`) |
| C2 | `official_predicted_recon`: C1 through d2 | predicted | new |
| B | `blank` (true), `blank_predicted` | both | anchor; `blank_predicted` is a control on v1 |
| — | W3's seven anchors (`w3_read.ANCHORS`) | true | controls, as in W3 |

Draws are 1, 2, 3 and 4 of parent-controls (`pick_index`, chance picks, no instrument). A sentence left with no word is its blank at the form's length in every oracle form. It counts with a difference of exactly zero, as in parent-controls.

## Controls before any new form

**Builds**, before any instrument. A miss voids the whole read: status 3, no retry.
- **Oracle, per draw:** every clip's rebuilt picks, corpora and cut windows, its dropped words, its emptiness and its frames must equal the stored composed index's oracle row exactly.
  - On every clip with words, the O4 state rebuilt with the stored recipe must have the stored state's clock and marks: the same timestamps, the same channels and the same validity marks. A difference is a build miss.
  - Its values are compared with the stored state and reported, not gated: whether its bytes are identical, and its largest value difference.
  - The reason: d2's codes can flip between devices. Locally on CPU, draw 2's first five clips matched their stored rows, clocks and marks exactly, and the loader matched `round_tripper`'s to 0.0, yet they differed from the CUDA-built stored states by 0.17 to 0.99.
  - **Declared non-gating ALERT:** if fewer than all clips with words have a rebuilt O4 state byte-identical to the stored one on the L40S, the build prints an ALERT and the verdict carries it as a note. It changes no outcome.
  - The stored O4 states are what each instrument reads, and those reads must reproduce (below).
- **Official composition:** on every clip with words, the planned frames and the wrist speed must equal the stored a10 shard's exactly.
- **Monocular:** the predicted frames must equal a10's on every clip.

**Instruments.** Each instrument's control forms must reproduce their stored reads before any new form is read on it. A miss voids that instrument's read (status 3). The limits: at least 0.98 of hypotheses identical, BLEU within 0.05, and mean own-reference NLL within 0.001, clip by clip, over the NLL columns both reads hold.
- **Every instrument:** W3's anchor controls, unchanged.
- **v1:**
  - R2 against the path read's stored form;
  - `blank_predicted` and C1 against the stored a10 report (NLL taken as minus a10's per-token log-probability);
  - O4 of draws 1 to 4 against parent-controls' stored v1 forms.
- **Parent:** O4 of draws 1 to 4 against parent-controls' stored parent forms.
- **Mirror:** O4 of draws 1 to 3 against parent-controls' stored mirror forms. Draw 4 has no stored mirror read, so it is read and not compared.

## Measures

Every likelihood figure is in nats: the mean over clips of each clip's NLL of its own reference. A difference "A − B" in likelihood is NLL(B) − NLL(A). It is **negative when A makes the reference less likely than B**. In BLEU, "A − B" is corpus BLEU(A) − corpus BLEU(B). The primary metric is the likelihood margin over `blank_predicted`. In every difference below the blank cancels, so it is the difference of margins.

- **ΔR = R4 − R3**: real monocular's round-trip loss at predicted timing.
  - Interval: paired 95% percentile bootstrap over clips (2,000 resamples, seed 0).
- **ΔO = O2 − O1**: stitched real words' round-trip loss at predicted timing.
  - Point: paired within each draw, then averaged over draws 1 to 4.
  - Two intervals:
    - a two-way 95% bootstrap: 2,000 resamples, seed 0; clips and draws resampled together; each resample is the mean over its draws of the mean over its clips;
    - a 95% t interval over the four per-draw values (df 3, t = 3.1824).
  - Where a gate names ΔO's interval, **both intervals must satisfy it**. It is read on their envelope: the lower of the lower bounds and the higher of the upper bounds.
  - BLEU is the same: the per-draw corpus-BLEU differences averaged; the bootstrap recomputes each draw's corpus BLEU on the resampled clips.
- **q = (O3 − O2) / (O1 − O2)** in likelihood, pooled over draws and clips: the share of ΔO that removing the quantiser recovers.
  - Its interval: the same two-way bootstrap as ΔO's (2,000 resamples, seed 0), each resample's pooled ratio. If any resample's denominator is zero, the interval is undefined.
- **C2 − C1**: what re-encoding generated output costs, in likelihood, point estimate, over all 500 clips. The six with no words are the blank in both and differ by zero.

Every gate reads the unrounded values. Figures are rounded only for display. Per-clip NLLs are stored to 5 decimals, as in every earlier read, and are compared as stored.

## Outcome (v1 decides)

**Candidate.** A tokenizer upgrade becomes a phase-3 candidate only if all five hold:
1. ΔO ≤ −0.020 nats with the upper bound of its envelope < 0.
2. ΔR ≤ −0.015 nats with its bootstrap upper bound < 0.
3. ΔO in BLEU ≤ −0.30 with the upper bound of its envelope < 0.
4. The parent's ΔO likelihood point is < 0 (direction agreement). A void, failed or alerted parent read does not meet this.
5. C2 − C1 > 0.5 × ΔR, both points: re-encoding generated output loses less than half of what real monocular loses. Otherwise the loss is generic re-encoding, not content.

**The part to upgrade** is named by q, and only for a candidate. A part is named only if q's point and its whole bootstrap interval lie inside that part's region:
- q ≥ 0.5: the codebook or quantiser;
- q ≤ 0.25: the autoencoder (latent rate or decoder);
- otherwise, including an interval that crosses a boundary or is undefined: not named.

Candidate status allows only the evidence rule's local test: a 200-clip overfit beating d2 on round-trip fidelity and on this read's forms, before any pod.

**Closed for phase 3.** All three hold:
- ΔO's envelope lower bound ≥ −0.010 nats;
- ΔR's bootstrap lower bound ≥ −0.010 nats;
- ΔO's BLEU envelope lower bound ≥ −0.15.

"Closed" is nearly unreachable. At true length, the stored round-trip loss on real monocular is −0.0168 nats with a bootstrap interval of about ±0.009 ([−0.0260, −0.0079]). If predicted timing costs about the same, ΔR's lower bound sits near −0.026, far below −0.010. Closing would need ΔR's point at about −0.001 or above with an interval as wide. The rule keeps the bar anyway. A read that misses both candidate and closed is unresolved, and that is the expected outcome unless the loss is large.

**Unresolved.** Anything else. There is no tokenizer work in phase 3; the result is reported, and the question is revisited only after the rater slot.

Candidate and closed cannot both hold: the first needs ΔO's point at or below −0.020, the second its lower bound at or above −0.010. Bounds on the thresholds count as meeting them: ≤ and ≥ are inclusive, < 0 is strict.

## Voids, failures and alerts

- **v1.** A void, failed or alerted v1 read decides nothing. A merge alert is either fewer than 475 shared clips or blank reading at or above real two-view.
- **Parent.** The parent decides condition 4. A void, failed or alerted parent read is reported as such and fails condition 4; it changes nothing else.
- **Mirror.** Only the mirror is report only. A void, failed or alerted mirror read is reported as such and changes nothing.
- **Reading twice: the first v1 read stands.** A v1 read counts as seen if any of these stand under `round20/tok-rt-read/`:
  - a declared v1 artifact under `partial/`: any v1 form of a new form, v1's `control.json`, `report-v1.json` or `verdict.json`;
  - a v1 start marker under `started/`;
  - a declared job's log under `logs/`.

  Smoke runs, smoke logs (`logs/smoke-<UTC>.log`) and the other instruments' files do not count. Neither do the v1 copies a recovery made, which its run marks with `recovered-from.json`.
  - **Start marker.** Before v1's first new form is read, the job writes the write-once marker `started/v1-<code digest>-<UTC>.json`, holding the code digest, the rule's SHA-256 and the environment record (Python, torch, transformers, tokenizers, GPU).
  - **Logs.** Neither stdout nor the job log carries an outcome figure: no BLEU, NLL, ΔO, ΔR or q, only counts and status. The figures stay in the reports. A job logs to `logs/smoke-<UTC>.log` until the declared rule's preflight passes, and to `logs/<UTC>.log` from then on.
  - **One pod at a time.** A start marker whose run has no `logs/<UTC>.log` may still be running. The preflight refuses it unless that run is named abandoned (`--abandoned-run`, the job's `ABANDONED_RUNS`), with a cause. The marker step refuses if any other marker stands that its preflight did not see, both before and after it writes its own.
  - **Naming a run abandoned.** Before naming a run, the operator verifies that its pod is gone (`runpodctl get pod <id>`, or the API). The operator then records `pod <id>` in the cause. The code refuses a cause without a pod id.
  - **Recovery marker.** `recover --plan` writes the write-once marker `started/recover-<code digest>-<UTC>.json`, the same way the start step does. It refuses while another recovery's marker stands without its run's log, unless that run is named abandoned with a cause.
  - **Code lock after a fault.** A code fault after the start marker may leave no v1 form stored. The code lock still holds: a rerun is still that code in that environment record. The fix is a new declaration under a new prefix (`round20/tok-rt-read-2/`), with the cause recorded. The lock is never relaxed.
  - **A complete first v1 read** (every form, with its passed control, of one code digest, one rule and one environment record) is never read again, with or without a cause. The preflight refuses every rerun. `recover --from partial/<UTC>` (the job's `RECOVER_FROM`) must name the earliest complete run and be run with the code that read it. It merges, checks and decides from those stored v1 forms alone, with no re-read, and writes the final verdict.
  - **The parent and the mirror in a recovery.** Every `partial/` run is scanned, and only an instrument with no artifact of any kind is read fresh. An artifact is any form, control or report, or this code's void marker. Otherwise:
    - its earliest report, if it stands (declared, this code and rule, its control passed, no alert), is reused;
    - an alerted or otherwise not standing earliest report is carried as failed;
    - a void marker or a missed control is carried as void;
    - forms or controls without a report are carried as failed.

    A later recovery reuses the same first reports and never reads again. A recovery that fails uploads only to `partial/<UTC>/`, marked with `recovered-from.json`. Its copies of v1's forms are never a source or a first read, and its copied reports are not the instruments' own.
  - **An incomplete first v1 read** allows a rerun only with a recorded cause (`--rerun-cause`, the job's `RERUN_CAUSE`), written once to `rerun.json` and uploaded with the read. The rerun must use the same code in the same environment record (Python, torch, transformers, tokenizers, GPU) as the first forms, and as every start marker, or the preflight refuses. With no forms stored, a start marker alone still requires its code and environment record. Its v1 must reproduce every stored first v1 form: every per-clip NLL within 1e-4, and corpus BLEU identical to 4 places. Any form beyond that voids the read. Otherwise the stored first forms are the ones used, and the fresh ones are kept beside them.
  - A declared v1 report or verdict under `partial/` without its complete forms refuses any rerun: nothing could reproduce it.
  - **Voids.** After any void marker a rerun also needs a recorded cause, and this code's own void refuses outright.
  - **Finished reads.** The preflight refuses if any key stands under `round20/tok-rt-read/` outside `smoke/`, `partial/`, `logs/`, `void/` and `started/`: a finished or uploaded read is never read again.
  - **Upload order and the commit key.** Every upload, final or partial, goes in one order:
    1. a recovery's `recovered-from.json`;
    2. v1's forms, then v1's control;
    3. the other instruments' forms and controls;
    4. builds;
    5. reports;
    6. `verdict.json` last. It is the commit key: a read is finished only when it stands.

    A cut leaves either incomplete v1 forms, which a rerun with a cause handles, or complete ones, which recovery handles. It never leaves a report without its forms.
  - **An interrupted final upload.** With `verdict.json` absent, a recovery may continue only if every key outside the kept folders is byte-identical to the same file in one partial run of its source. That run is the source run itself, or a recovery's run from that source. The recovery's upload skips identical keys and refuses any that differs. Otherwise nothing finishes under this prefix.
  - **Instruments.** A declared read is exactly v1, the parent and the mirror, in that order (`INSTRUMENTS="v1 parent mirror"`).

## Report only

These decide nothing:
- true-length rows: O6 − O5 and R2 − R1;
- O4 − O2: the neutral decode path versus the round trip;
- R5 − R4 and O3 − O2;
- R3 − R1: predicted against true timing;
- every mirror figure, and every parent figure except its ΔO direction (condition 4);
- each form's BLEU and margin over its own blank;
- the stored a4 figure for the official form at true length.

No outcome is a system score, an M1 read or a selection input. None of it shows human comprehension.

## Cost

One NVIDIA L40S (the stored reads' type; any other is refused), at most $5/h all in.
- **Builds.** They run before the reads, six processes at a time. Measured locally on one CPU thread per process:
  - oracle about 2 s per clip, about 17 min a draw;
  - official composition about 1 s per clip;
  - monocular well under that.
  - So about 20 to 25 min of wall time.
- **Reads.** 38 forms per instrument, three instruments.
  - Read pace is the stored reads': 35 s per form on v1, 55 s on the mirror, plus building the anchor forms.
  - About 40 min per instrument, about 2 h in all.
- **Time.** With setup, the smoke (about 15 min) and the uploads: about 3 h, about $2.60 to $3.90 at $0.86 to $1.11/h. These are estimates, not measured on a pod.
- **Limits.** `BUDGET_SECONDS` is 3 h, checked before every spending step. Every step has its own timeout:
  - reads and builds 1 h each;
  - the control 15 min;
  - merge, check and verdict 10 min each;
  - each upload 10 min;
  - each with a 60 s kill grace.
  - **True worst case:** a read started just under the budget runs 1 h more. Then come the control, or merge and check, the verdict, the uploads and the log. That is about 4.5 to 5 h, about $5.00 to $5.55 at $1.11/h.
  - v1 and the parent read first and finish at about 2.2 h. The mirror, which is report only, is the one the budget would cut; a cut read is reported as failed.
- **Pod.** One pod, deleted after the job.

## Outputs

Write-once, under `round20/tok-rt-read/`:
- the smoke, under `smoke/<UTC>/`;
- the forms, build indexes, reports and verdict of a run that finished;
- the work of a run that failed or was voided, a void or failed build included, under `partial/<UTC>/` only;
- void markers, under `void/`;
- logs, under `logs/`;
- start and recovery markers, under `started/`.

Every form, build index, control, report and verdict carries this rule's SHA-256 (`rule_sha256`). The code digest covers `scripts/*.py`, `signtranslator/`, the job file, `scripts/w5/variant_motion.py` and this rule. Built states stay on the pod's disk and are never uploaded.
