# Clean retrain stage 2b: Mac preparation, pre-tests PT-L1 to PT-L5, and the audit of earlier v2 reads

Written 2027-01-02 on branch `clean-retrain-s2b` (from main 5a96367, where `clean-retrain-s1c-plan` was merged with
`--no-ff`). Mac only, **$0**: no pod, no training, no declaration. The bars were committed before any stage-2b code or
number (`reports/clean_retrain_s2b_pretest_bars.md`, ec80320); each script was committed before it ran.

The draft rule is `reports/clean_retrain_stage2b_rule.md` (kept as a draft; not declared).

## 1. What was built

| Piece | File | Notes |
|---|---|---|
| The leg rule | `signtranslator/eval/v2_leg_rule.py` | `v2-leg-rule-v1`: the body channel's `LeftThigh`, `LeftShin`, `RightThigh`, `RightShin` marked invalid in v2's own input batch (a copy); `LegRuleRecognizer`; `leg_rule_v2()` wraps `validate_sign_recognizer.load_model` for `sign-recognizer-v2` only and restores it. The list equals the renderer's `LEG_JOINTS` |
| C1/C2 exposure under the rule | `scripts/clean_prior_s2b_exposure.py` | stage 2's wrapper (so `exposure_diagnostic.py` unchanged) inside the context; writes a sidecar with the rule id, module SHA-256, payload SHA-256 and recogniser run |
| C1/C2 checks | `scripts/clean_prior_s2b_checks.py` | stage 2's checks against `reports/clean_retrain_s2b_c1c2_words.json`; refuses (exit 1, setup error) an exposure read without a matching sidecar |
| The read | `scripts/clean_prior_s2b_read.py` | stage 2's read, not edited, configured with stage 2b's values (prefix, rule, C run names, draws 341–364 / 365–380, code files); every phase inside the context; outputs record `leg_rule`; pins require it on every words and sentences output; C's pins add seed 1 on both legs |
| Pod scripts | `runpod/fleet/clean_prior_s2b.sh`, `_chain.sh`, `_read.sh`, `_smoke.sh` | stage 2's with `--seed 1`, the stage-2b names and checks; the read refuses a full run without `S2B_DECLARED`; the smoke fails unless its verdict records the leg rule and every pin passes. Stage 2's scripts are byte-identical to main |
| Thresholds | `reports/clean_retrain_s2b_c1c2_words.json` (`6dbfb019…`) | the 60 words of stage 2, C1 0.7333 (44 words), C2 0.7067 (43 words), from PT-L5's reads |
| Draw check | `reports/clean_retrain_s2b_draw_check.json` | 341–380 unused in 1,107,992 R2 keys (highest draw below 900: 232) and in the repository outside stage 2b's own files |

## 2. Pre-tests

### PT-L1 (code; hard stop): **PASS**

`tests/test_clean_s2b_leg_rule.py`, 29 tests (23 before the G2 change), all pass under `-W error`, none skipped:
1. **Exact rule.** On generator-layout states (every element valid, arbitrary legs, unequal lengths), v2's input differs
   from the unruled input only in the 24 leg unit columns, which equal the neutral value; `frame_valid`, every other
   channel's tensors and the caller's batch are unchanged. The wrapped recogniser equals v2 on the neutralised batch and
   differs from v2 on the raw batch. A layout without all four legs is refused.
2. **Byte-identical non-v2 readings** (the legs set invalid in the state itself, the strongest form): back-translator
   v1's keypoint points, validity and features; W2's copy features; WA's six wrist readings; N's face and blink activity.
   Three seeds. PT-L2 repeated the copy, wrist and N checks on 40 real W14b samples (10 per draw): all byte-identical.
3. **Wiring.** Inside the stage-2b read's words phase (arm C, arm W), its sentences phase (one recogniser for both arms)
   and the exposure wrapper, `load_model("sign-recognizer-v2")` returns the leg-rule recogniser; another recogniser run
   is not wrapped; the loader is restored on exit. A source test confirms that every v2 site (`run_words`,
   `timed_vocab_read.read_subsets`, `exposure_diagnostic.main`) looks the loader up at call time.
4. **Mutants:** 29 of 29 killed (20 before the G2 change) (`reports/clean_retrain_s2b_mutants.json`), after an identity check that the unmutated
   copies pass. They cover the bar's list (wrong or missing element, non-body channel, in-place mutation, a phase or an
   arm without the rule, a non-v2 recogniser wrapped, `frame_valid` changed) and the pins, seeds, draws, sidecar and
   provenance.
5. **Untouched:** the branch only adds files (19 new, 0 modified against 5a96367); stage 2's read, exposure, checks,
   pod scripts and rule are byte-identical to main (tested). RC0 suites pass (candidate v4, v5, v6 switch and review,
   v7), the avatar v3 suite (RC0 closure and avatar pins) and the stage-2 and stage-1c suites.

### PT-L2 (measurement; no bar)

`reports/clean_retrain_s2b_ptl2.json` (rows kept off the repository on scratch, then deleted). W14b one sample per entry,
draws 911–914, 1,213 entries generated per draw (about 41–47 min per draw on one Mac core), 593 captions with v2-label
words in 220 videos, 1,028 W-read entries, no missing readings.

| | Rule off | Rule on |
|---|---:|---:|
| G2 own-word recall | 0.395 | 0.518 |
| σ_e / σ_g / σ_c / video ICC | 0.157 / 0.022 / 0.190 / 0 | 0.152 / 0.027 / 0.199 / 0 |
| W1 top-5 (mean over entries) | 0.588 | 0.793 |
| W1 pooled per-sample variance / per-entry SD | 0.135 / 0.376 | 0.093 / 0.308 |

The rule raises W's own v2 readings a lot (spotting +0.12, word top-5 +0.21): W14b's decoded legs cost it too.

### PT-L3 (power at 24 draws; hard stop, bar ≥ 0.80): **FAIL, 0.524**

`reports/clean_retrain_s2b_ptl3.json`; the table and the diagnosis are in the rule's section 8. In short: G2 = 0.535
at K = 24 under the bar's model (W1 1.00; A · G1 · G3 · WA 0.979 from stage 2). The cause is W's draw-common spotting
variance with one sample per entry (σ_g ≈ 0.027, from only 4 draws), made worse by the bar's deliberately conservative
interaction term (0.199, the arm's caption SD). It is not the leg rule: without the rule the same measurement gives G2
0.647 (bar's model) / 0.844 (no interaction) at K = 24, far below the 0.987 stage 2 declared from best-of-16 inputs on
a different spotting metric.

### PT-L4 (the avatar never sees the rule; hard stop): **PASS**

RC0's renderer (`avatar_render.retarget.retarget_state`, the pinned MakeHuman rig, `drive_legs=False`) and avatar v3
(package present): local rotations, target globals and v3's shape weights are byte-identical for a generator-layout
state with arbitrary moving legs and the same state with the legs invalid (two seeds for RC0, one for v3).

### PT-L5 (the C1/C2 reference under the rule; hard stop): **PASS**

Through the stage-2b exposure wrapper on CPU (`round20/clean-prior-s2b/pretests/ptl5/`, each with its sidecar):

| Run | Free run (rule) | Addendum 4 | recon_full (rule) | Real |
|---|---:|---:|---:|---:|
| L11c 10k (d2 gains) | **0.9167** (55/60) | 0.9167 | 0.9333 | 0.9333 |
| L11c 20k (d2 gains) | **0.8833** (53/60) | 0.8833 | 0.9333 | 0.9333 |
| stopped clean leg 1, 20k (T-c′ refit gains) — report only | 0.85 | 0.85 | 0.9333 | 0.9333 |

- **Item 1:** both L11c reads equal addendum 4 exactly (bar: within one word).
- **Item 2, controls** (`reports/clean_retrain_s2b_ptl5_control.json`): rule off reproduces stage 2's stored reads
  exactly (0.80, 0.7833); addendum 4's re-encode round trip without the reset reads the same, word for word; the
  module's rule-on read equals the wrapper's word for word. Under the rule L11c gains 7 and 6 words and loses none.
- **Item 3:** C1 = 0.8 × 55/60 = 0.7333 (44 of 60), C2 = 0.8 × 53/60 = 0.7067 (43 of 60), pinned.
- **Item 4 (report only):** tokenizer ceilings under the fixed rule: d2 0.9333, T-c′ 0.9333, ratio 1.00.

## 3. Audit: declared reads that used recogniser v2 (report only; nothing re-read; RC0 unchanged)

Source: `reports/declared_reads.json` (23 reads) and each rule and verdict. "V2" in the fingerspelling, hand-transfer and
forearm-v7 rules is the fingerspelling grader, not `sign-recognizer-v2`; those reads and W3, the tokenizer round-trip
read (instruments v1, parent, mirror) and vocabulary gate v2 used no recogniser v2.

**The confound needs arms whose decoded legs differ by generator or tokenizer.** Where both arms compose the same
generator's word samples (W14b, one decoder), the legs come from the same samples and the rule shifts both arms' v2
inputs the same way; a flip then needs a non-linear interaction of the leg columns with the arms' difference. That is
possible but not expected; it is not measured here.

| Read | Outcome | v2's role | Arms differ in generator / tokenizer? | Could the verdict flip under the rule? |
|---|---|---|---|---|
| W5 variant read | failed | spotting guard (d) | no: core margin / squeeze cap on the same W14b caches | **No.** All three variants also failed v1's likelihood non-inferiority, which the rule does not touch (spotting lower bounds −0.054, −0.047, −0.041 also failed) |
| W2(b) finger filter | adopted E | spotting guard | no: a finger filter on the same states; the legs are identical in both arms | **Possible, not measured; report only.** The only past decision that rested on v2 alone: arm W failed only the spotting guard and E was adopted. The leg columns shift v2's first-layer operating point, so a leg × finger interaction could move W's guard; E's own pass is less exposed |
| Stacked read (F + V) | failed | spotting guard | no (same generator; V changes words) | **No.** It failed the wrist floor (not v2) |
| Modality read | stopped | spotting guard | no | no verdict |
| Timed vocabulary (RC0 v2) | adopted | spotting guard (own − next) | no (timing) | unlikely, not measured: spotting passed with a lower bound of about −0.002 against −0.02 (a margin of about 0.018), both arms from the same samples |
| Timing floor and cap (RC0 v3) | adopted | spotting guard | no (timing) | unlikely (same argument) |
| Meaning pack (RC0 v4) | adopted | spotting guard | no (word choice, same generator) | unlikely |
| Lexical-miss read (lever L) | failed | spotting guard | no | **No.** It failed the wrist floor |
| Lexical-miss confirmation (RC0 v5) | adopted | spotting guard | no | unlikely |
| Wrist freeze A / B (RC0 v6) | passed / adopted | spotting guard | no (wrist composition) | unlikely: spotting difference +0.0002 [−0.0038, +0.0046] at stage A |
| Grammar read N1 (v7b) | failed | spotting guard | no (head shake only; legs identical) | **No.** Spotting passed (−0.00007 whole set); N1 failed elsewhere |
| Clean retrain stage 1 | failed | G2: v2 top-5, rt_clean − rt_d2 | **yes: tokenizers T-c vs d2** | **No.** G2's round trips were read "on observed frames, neutral fill elsewhere", so unobserved legs were already neutral (close to the rule); and the read stopped on `channels_words`, not G2 |
| Clean retrain stage 1b | passed | G2, same form | **yes: T-c′ vs d2** | **No** (same masking; G2 passed) |
| **Clean retrain stage 2** | **failed (STOP at C1/C2)** | **C1/C2: free-run top-5 against L11c** | **yes: T-c′ + P0 vs d2 + L11c** | **Yes.** Under the rule the stopped leg 1 reads 0.883 / 0.850 against redesigned bars 0.733 / 0.707 (and 0.883 / 0.850 ≥ stage 2's own 0.64 / 0.6267). The declared STOP stands as recorded; stage 2b re-runs with a fresh seed instead of re-reading it. G2 and W1 never ran |

**Outside the ledger** (plan-section reads of October to December 2026 and generator selections such as round 11's
exposure reads of L11c and its siblings): v2 comparisons across generators exist there and carry the confound; they are
not audited here. RC0's own v2 numbers move under the rule (d2 reconstruction on R300 0.570 → 0.703, stage 1c);
back-translator v1, which decides RC0's reads, is unaffected.

## 4. After PT-L3: the G2 development read (coordinator's decision, 11:2x UTC)

PT-L3's failure rested on a draw-common SD estimated from 4 draws. At the coordinator's decision ("measure first")
a development read was run under a bar committed before any pod (`reports/clean_retrain_s2b_devread_bars.md`, 4b8fabe):
the stopped clean leg 1 (step 20000) against W14b, leg rule on, the read's sampling, 593 spent development captions,
**16 draws (911–926)**, G2 scored as own recall (M1) and own − next-caption recall (M2).

- **Pods:** 4 L40S (a `e5vtf0zhs2kelc`, b `mxuzg8fetbo44x`, c `yu58559kl12rqz`, d `oz4txh341xvfds`), 11:16–14:31 UTC,
  about 11.4 pod-hours, **≈ $12.4**; all outputs verified in R2 (`round20/clean-prior-s2b/devread/draw911–926.json`),
  all pods deleted. Draws 2–4 of each pod ran as parallel processes; the `JOB-DONE 1` exits are deliberate kills of the
  loops' duplicate processes after all four draws were stored (bar file section 7).
- **Checks:** complete, no missing reading, no frame mismatch, leg rule on every output; W's own recall at 911–914
  reproduces PT-L2's CPU reads within 0.0002.
- **Result** (`reports/clean_retrain_s2b_devread.json`): per-draw SD of C − W 0.0348 (M1) and 0.0265 (M2); at the upper
  80% bound, joint at K = 24 is 0.619 (M1) and **0.812 (M2)**; M1 first reaches 0.80 at K = 40 (0.810). M2 is valid
  (next recall 0.11 / 0.10 against own 0.60 / 0.52; caption correlation with M1 0.81 / 0.85; same direction).
- **Decision by the pre-stated rule: G2 = own − next, K = 24.** The draft rule is updated (section 8, with PT-L3's
  failure kept as 8a). K = 24 passes narrowly (0.800 with W2 at 0.9855, 0.808–0.809 at other simulation seeds); K = 32
  gives 0.894 for about $20–23 more with parallel draws. Recommended to the coordinator before declaration.
- The stopped clean leg 1 spots its words better than W14b under the rule (own recall +0.08).
- **Cost model:** one-sample generation on the pods ran 600–1,230 samples per hour per process, 2–4× slower than stage
  2's model; the planned budget is raised to $130 (upper): $78–100 at K = 24 with parallel processes per pod, up to
  $188 if run serially.
- **Review of the G2 change:** GO after fixes, no blockers; fixes applied (rule section 12).

## 5. Independent review

One reviewer, given only the code and the draft rule: **GO after fixes, no blockers**. Its answers and the fixes are in
the rule's section 12. Re-check at 00af25a: **RESOLVED**; its one remaining wording item (the W2(b) and timed-vocabulary
rows of section 3) is applied.
