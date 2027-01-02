# Clean retrain stage 2: Mac preparation and pre-tests PT1–PT8

Branch `clean-retrain-s2-prep` (from main 1180cd9). Started 2027-01-01 21:25 UTC. All times UTC. $0: no pod, no training,
no declared rule, nothing written to R2. The bars were committed **before** any pre-test was computed:
`reports/clean_retrain_s2_prep_bars.md`, commit e72a41f (committed and pushed 21:31 UTC).

**Owner decisions (coordinator, 2027-01-01 about 22:35 UTC; confirmed, not pending):**
- **D1:** adequacy, with the gap to RC0 reported.
- **Evidence rule:** compare against not training.
- **D2:** train at risk under CC BY-NC-SA, gaze kept.
- **D3:** no Sem-Lex. **D4:** no PopSign bulk.
- **D5:** fresh OpenASL captions, at most 2 per video.
- **D6:** P1 only after GO.

## Verdict: stage 2 should not proceed as planned

Three hard stops failed, so no pod may run under plan section 5.4:

| PT | Bar | Result |
|---|---|---|
| **PT1** | validity check (d2's accuracy drops by ≥ 0.10 under permuted labels), then T-c′ ≥ d2 − 0.05 | **FAIL (void).** The drop was 0.0847. The comparison itself would pass: −0.0038 |
| PT2 | none (measurement) | copy share 0.347 / 0.298 / 0.311; schedule **epoch-matched** |
| PT3 | T-c′ refitted wrist speed ≤ 1.05 × d2 gained | **PASS, 1.0013** |
| PT4 | 42389ca4 and 1.2824 reproduced; clean model with no Citizen map and no ASL-LEX | **PASS** |
| **PT5** | bar 1: 2,100 ± 21 entries; bar 2: 1,600 captions at ≤ 2 per video; bar 3: cost ≤ $130 | bar 1 PASS (2,100). **Bar 2 FAIL: only 1,223 captions are available.** Bar 3 has no size to judge (PT6 chose none) |
| **PT6** | P(at least GO-ADEQUATE \| C = W) ≥ 0.80 at a size within $130 | **FAIL.** The best is 0.29 on the a0 margin and 0.36 on the OpenASL estimate; the wrist guard G4 limits it |
| PT7 | mix dry run: 0 leak failures, the plan's counts, no val; refusal tests pass | **PASS** |
| PT8 | a limit L ≤ 1.4 with P(N \| C = W) ≥ 0.90 | **PASS, L = 1.4, power 1.00** (so N is a loose guard) |

What each failure means:
- **PT1's failure is in the instrument, not in the tokenizer.** With 2,100 entries, d2's absolute leave-one-out accuracy
  is only 0.0855, against 0.0008 under permuted labels (about 100 times chance). So an absolute drop of 0.10 was
  unreachable. The bar was written before computing and is not changed. The comparison it guards shows no sign of a
  learnability gap:
  - accuracy, T-c′ against d2: 0.0817 against 0.0855;
  - T-c′'s hand codes have lower perplexity and lower bigram entropy than d2's.
- **PT5's failure is the set.** About 14,544 OpenASL captions are still unread, but under D5's cap of 2 per video they
  supply only 1,223, from 633 videos.
- **PT6's failure is structural.**
  - Two independently sampled priors do not share draws. So the paired wrist guard G4 (δ = 2.5% of W5's span) does not
    cancel the draw-level wrist noise, and it passes under C = W with probability only 0.24–0.49, at any size.
  - Condition A also fails on the a0 margin (+0.0166): 0.48 at 1,600 × 16.

Each of these needs a rule-design decision before a stage-2 read can be declared:
- a per-arm wrist condition (each arm inside the span) instead of a paired δ guard;
- a new bar for PT1's validity (relative to chance, not absolute);
- a set (1,223 captions at 2 per video, a cap of 3, or DM70/FLEURS).

## 1. What was built (code and tests)

| File | What |
|---|---|
| `scripts/build_clean_prior_mix.py` | `clean-prior-core-v1` from round10's clean train records, with no val by default (`--val-c04` is the disclosed fallback). Stage 1's six leak checks, plus round3c's evaluation partitions. Write-once. |
| `scripts/train_motion_tokens.py` | `--release-clean` now covers `--stage prior`. It requires the tokenizer's run.json release block on `--tokenizer-manifest-sha256`. It refuses `--text-model`, the plan tokenizer, the plan prior and `--init-text-key`, and an `--init-key` whose run or checkpoint embeds another tokenizer. `--require-listed-tokenizer` (the tokenizer must be in `RELEASE_CLEAN_TOKENIZERS`). `--schedule-steps` sets the cosine length apart from the stop step (it must be ≥ `--steps`). Nothing changes without the flags. |
| `runpod/fleet/clean_prior_s2.sh` | New pod script. `LEG=l11c` runs 20k steps of a 60k schedule at weight 60; `LEG=f12` runs 21k (default) or 60k steps at weight 3, from the l11c step 20000 (`INIT_SHA` required). It pins T-c′, its manifest and the mix. It requires the listed tokenizer; `REQUIRE_LISTED=0` is allowed in a smoke only. `DRY_RUN=1` prints the command. `round5_prior.sh` is untouched. |
| `scripts/clean_s2_refits.py` | r-clean (`vocab`); the stage-2 refit (`stage2`: `fit_model_clean` reads neither the Citizen map nor ASL-LEX); `EMPTY_DENSITY` (`density`). |
| `scripts/clean_s2_pt1.py`, `pt2`, `pt3`, `pt5`, `pt6`, `pt8` | The pre-tests. |
| `signtranslator/eval/copy_share.py` | W2's copy measure (one definition, shared with P(b) and gate M) and the schedule rule. |
| `signtranslator/eval/nonmanual_activity.py` | N's face velocity RMS, blink events per second, and the ratio with its entry bootstrap. |
| `configs/clean_s2/refits_v1.json` | Names the refits (opt-in, not adopted). |
| Tests | `tests/test_clean_s2_prior.py` (builder, trainer refusals, schedule, pod script), `test_clean_s2_refits.py`, `test_clean_s2_copy_share.py`, `test_clean_s2_nonmanual.py`, `test_clean_s2_pt1.py`, `test_clean_s2_pt6.py`. One stage-1 test line was updated for the intended change (the prior stage is no longer refused outright). |

Suites: every new suite, the stage-1/1b, trainer, release-selector, gains, round15_stage2 and RC0 (v4, v5, v6,
rc_translate) suites pass under `-W error`. The reviewer found two pre-existing failures in `tests/test_timed_vocab_read.py`
(the sampling-path pin), identical on main 1180cd9 (stage 1b changed `motion_rvq.py`); not caused here, but main needs
a fix.

RC0 is untouched: no file under `configs/rc0/`, `avatar_render/` or `signtranslator/generation/` changed (avatar digest
5ea19db3 unchanged). T-c′ is **not** added to `RELEASE_CLEAN_TOKENIZERS` (the plan says after review).

## 2. Results

### PT7: clean-prior-core-v1 (PASS)

- Dry run on the real sources: **30,047 train records = the plan's counts**:
  - How2Sign c02: 17,945;
  - ASLLVD: 5,155;
  - RIT: 5,295;
  - ASLLRP plans: 1,652.
- 40.54 h; 0 val records; **0 leak failures**. The checks compared against:
  - 301,974 non-clean state hashes and keys;
  - 10,770 evaluation state hashes;
  - 240 D20-free clips.
- Manifest SHA-256 `6548426986df…` (kept locally; not stored in R2).
- Provenance: `reports/clean_retrain_s2_pt7_mix_provenance.json`.

### PT1: learnability of T-c′'s codes (FAIL: void)

All 10,450 ASLLVD and RIT train clips, 2,100 entries, 10,319 queries (`reports/clean_retrain_s2_pt1.json`).

**Leave-one-out nearest-neighbour entry accuracy (manual parts):**
- T-c′ 0.0817, d2 0.0855: difference −0.0038, against a bar of ≥ −0.05 (would pass);
- with permuted labels, d2 reads 0.0008: a drop of 0.0847, below the required 0.10, so the test is **void = fail**.

**Report only:**
- ASLLVD: T-c′ 0.129 against d2 0.137. RIT: 0.037 against 0.036. All four parts: 0.0575 against 0.0596.
- Stage-1 perplexity, T-c′ / d2:
  - body 260 / 209;
  - left hand 115 / 161;
  - right hand 122 / 223;
  - face 143 / 152.
- Bigram conditional entropy, T-c′ / d2 (nats):
  - body 4.40 / 4.20;
  - left hand 2.88 / 3.03;
  - right hand 3.14 / 3.37;
  - face 2.65 / 3.02.

Correction to the plan: both tokenizers have 8 stages and one token per frame.

### PT2: copying against exposure (no bar)

Setup: 100 hash-pinned clean entries × 16 pre-gain samples per checkpoint, draw 900 (`reports/clean_retrain_s2_pt2.json`).

**Copy share:**
- L11c 20k (94.9 views): 0.347 [0.278, 0.416];
- F12 60k (169.5 views): 0.298 [0.238, 0.363];
- W14b 30k (197.2 views): 0.311 [0.249, 0.376].

**Thresholds (d2):** ASLLVD 0.2562, RIT 0.3910, pooled 0.2944. A deranged-entry control reads about 0.03.

**Slope:** −0.042 per 100 views, upper bound −0.010. The leave-one-checkpoint-out slope without L11c is +0.045, so the fit
is not stable and the schedule is **epoch-matched** (F12 leg 21,000 steps, the default).

**W2 baseline:** W14b copy share 0.311, per-entry SD 0.327. About 31% of plain W14b samples already sit within the
round-trip threshold of a training clip of their own entry, so W2's +0.05 guard compares two arms that both copy a lot.

### PT3: gains and wrist (PASS)

T-c′'s refitted gains (300 c02 train clips):
- body 1.1431, left hand 1.1536, right hand 1.127;
- variation ratios 0.8748, 0.8669, 0.8873.

**Control:** the same code refits d2 on round3c to **exactly** `1437b965…`'s gains (1.1664, 1.2782, 1.2674).

Pooled raw wrist speed on 300 other c02 clips:

| | Speed | Over real |
|---|---:|---:|
| Real | 0.8991 | 1.000 |
| d2 gained | 0.9874 | 1.098 |
| T-c′ refitted | 0.9887 | 1.100 |
| T-c′ without gains | 0.8769 | 0.975 |

**Ratio T-c′ over d2: 1.0013 ≤ 1.05.** The gains are in `configs/clean_s2/refits_v1.json`, not at T-c′'s accepted-gains key.

### PT4: stage-2 model and EMPTY_DENSITY (PASS)

**Control A:** `fit_model(round10)` gives `42389ca48d48…` exactly.

**The clean model `31d7e8fb…`** read only the utterances, pairs, the Sign Bank lexicon and the clean mix. It has no
problems. Against RC0's model:

| | RC0 (`42389ca4`) | Clean |
|---|---:|---:|
| Lexicon keys | 2,164 | 193 |
| Structure token rules | 422 | 390 |

- The lexicon loses 2,014 ASL-LEX-tier keys. Its Sign Bank tiers go from 150 to 193 keys; 148 of the 149 shared keys keep
  their target.
- The timing scalars are identical except `ratio_signs` (8,825 against 8,844) and `trimmed_over_annotated` (2.9375
  against 2.9082).

**Control B:** `EMPTY_DENSITY` reproduces at 1.2824. **Clean value: 1.1818** (408 of 18,289 sentences have an empty
selection, against 325).

Files: `reports/clean_retrain_s2_pt4_stage2.json` and `…_pt4_density.json`. The models are kept locally (ASLLRP terms).

### PT5: r-clean, L re-pointed, S (FAIL, bar 2)

**r-clean:** 2,100 entries (bar 1 PASS). 278 WLASL-only entries are dropped, and the seconds of 457 entries change
(median |Δ| 0.063 s). Both counts match the plan. SHA-256 `770286ea…`.

**S:**
- Pool: 14,544 captions after every earlier read and the L-confirm set are excluded (no clean-mix text collides).
- At ≤ 2 per video: **1,223 captions from 633 videos < 1,600: bar 2 fails.**
- The set is kept locally (SHA-256 `8eb2635c…`) and is never committed.

**On those 1,223 captions (text only, report):**

| | Content coverage, R+P / R+P+L | Meaning guard, complete share | Cache entries | Empty selections |
|---|---|---|---:|---:|
| RC0 with r10 | 54.3% / 62.3% | 0.782 | 983 | 10 |
| Clean with r-clean, L re-pointed | 47.6% / 55.3% | 0.737 (487 of 1,850 critical items missing, against 404) | 821 | 18 |

L changes 528 sentences on the clean side and 545 with r10.

**Stage-2 cost at 821 entries (upper end):**

| Captions × draws | Cost |
|---|---:|
| 1,600 × 16 | $83.05 |
| 1,600 × 24 | $108.16 |
| 1,600 × 32 | $133.26 |
| 2,400 × 24 | $138.39 |

### PT6: variance and P(at least GO-ADEQUATE | C = W) (FAIL)

Sources and their SHA-256s are in `reports/clean_retrain_s2_pt6.json`.

**Components:**
- W5's 24 draws are one arm (W14b, best of 16): σ_e 0.182, σ_g 0.0151.
- a8 − a0 (one sample, D20): margin SD 0.270; prior × caption interaction 0.092.
- a0's own margin over blank: **+0.0166**.
- No stored one-sample OpenASL read exists. The L-confirm read's best-of-16 margin is +0.173, so the one-sample estimate
  is +0.125 (an estimate).

Under C = W, the parity primary P would pass with probability 0.97–1.0, far better than the plan assumed.

**The joint probability fails.** The final rerun (`reports/clean_retrain_s2_pt6_final.json`) uses 821 entries, W2 = 0.75
(independent-arm estimate from PT2's SD, flagged) and N = 1.0 (PT8):

| Size | Joint, a0 margin | Joint, OpenASL estimate |
|---|---:|---:|
| 1,600 × 16 | 0.086 | 0.165 |
| 1,600 × 24 | 0.139 | 0.268 |
| 2,400 × 24 | 0.175 | 0.265 |
| 1,600 × 32 | 0.190 | 0.343 |
| 2,400 × 32 | 0.244 | 0.361 |
| 3,200 × 32 | 0.290 | 0.361 |

**No size reaches 0.80.** G4 (paired wrist) is 0.24–0.49, and A on the a0 margin is 0.48–0.79.

### PT8: guard N (PASS)

Blink is two eyes, each in [0, 1].

**Sibling ratios:**

| Pair | Face velocity RMS | Blink rate |
|---|---|---|
| R16 / W14b (705 D20 entries; gained caches, see deviation 1) | 1.130 [1.111, 1.150] | 1.300 [1.189, 1.426] |
| T-c′ / d2 round trips (2,100 entries) | 0.993 [0.993, 0.994] | 1.009 [1.004, 1.014] |

- **L0 = 1.4** (capped). P(N passes | C = W) at 600 × 16 is **1.00**; the 90th percentile of the worst deviation is 1.040.
- N at 1.4 is loose: sibling generators already differ by 30% in blink rate.

## 3. Deviations from the bar text (all disclosed in the JSONs)

1. **PT8 (i)** uses the gained caches (`cache-r16-r10` and `cache-w14b-r10`). `cache-r16-nogains-r10` has no index.json.
   d2's gains scale only body and hands; on 171 entries the face and blink values are identical.
2. **PT8's power input** averages blink crossings per eye; PT8's own measure counts crossings of the two-eye mean. The
   two correlate 0.92, with a ratio of means of 0.96.
3. **PT1's nearest-neighbour search** runs over every clip, including single-clip entries as queries for the
   permutation control. The accuracy is averaged over the qualifying queries only, as the bar says.
4. **PT6:**
   - G4 uses the L-confirm read's wrist components, not the wrist-freeze read's statistics, which compare forms on shared
     words;
   - the bar lists 2,400 × 24 before 1,600 × 32, although the latter is $1.6 cheaper (both are over $130);
   - W2 enters at 0.75, an estimate.
5. **PT5 bar 3** has no size to judge, because PT6 chose none. The costs are listed for every size.
6. **PT2 and PT8** resample real clips to 24 fps (RIT is 30 fps).

## 4. Forecast and cost, updated

- **Stage-2 cost at 821 measured entries:** $83 at 1,600 × 16 and $108 at 1,600 × 24 (the plan said $60–89 and
  $80–116).
- **The forecast itself is unchanged.** No pre-test measured the prior. But PT6 shows that parity, the primary that
  looked hard, is not the binding constraint under C = W: P would pass with probability 0.97–1.0. What binds is the
  paired wrist guard's draw noise and W's small one-sample margin on D20.
- **The clean vocabulary on fresh OpenASL text** signs 55.3% of content tokens (RC0 62.3%), and the meaning guard's
  completeness is 0.737 (RC0 0.782).

## 5. Independent review

One reviewer, given the code and results only: **VERDICT SOUND, no blockers**. It reproduced every pass/fail from the
JSONs, confirmed the bars file predates all results, and ran 18 mutants, all caught. The non-blocking points, for the
next stage:
- guard N has two implementations: blink per eye in `copy_share.nonmanual`, the two-eye mean in
  `nonmanual_activity`. One must be chosen before a read.
- `run.json` now records `schedule_steps: null` and `require_listed_tokenizer: false` on every run.
- The mix is not yet in R2: run the builder without `--dry-run` before any launch.
- The pod script runs with no val and writes no `best.json` (L11c had val and patience 5).
- The leak checks match on state hash and key only, as stage 1's.
- PT6's σ_e absorbs σ_g (negligible).
- One side-model test uses a bare `SystemExit` match.

Fixed here: the PT6 rerun's note and the push time.

## 6. Timeline and costs

- 21:31 bars written; e72a41f committed and pushed.
- 21:40–01:16 PT1 + PT8, PT2 and PT6 on the Mac (three processes in all, niced, one BLAS thread).
- 01:18–01:40 code, PT7, PT3, PT4, PT5 and the PT6 rerun.
- No pod, $0.
- Scratch: under 50 MB at the end (the states were deleted).
