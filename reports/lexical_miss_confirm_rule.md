# Lexical-miss confirmation read ("L-confirm"): rule

**DRAFT: not yet declared.** Written 2026-12-27 (UTC) for independent review. Nothing has been launched, and no instrument has read any of this rule's sentences. Declaring it means:
- replace this paragraph with a `**Declared YYYY-MM-DD HH:MM UTC**` line (read `date -u` first);
- commit;
- give the job the file's SHA-256 as `LC_DECLARED`.

The job refuses a declared read unless the file passes `lexical_miss_confirm_read.check_declared` (no "draft" in its first 4,000 bytes; the SHA-256 the job is given).

**Disclosure: why this read exists.** The declared lexical-miss read (rule `reports/lexical_miss_rule.md`, declared 2026-12-27 04:05 UTC; verdict `ae79cc64…`) did **not** adopt lever L. Every guard passed except W5's wrist floor:
- R+P's six wrist readings lie outside the real-signer span;
- R+P+L's raw left and 3 Hz left readings were higher than R+P's by a few thousandths (its right and pooled readings were lower).

That floor compares six point means with **zero tolerance and no interval**. A base outside the span therefore fails on any increase, however small and however noisy. That verdict stands: RC0 candidate v4 stays, and nothing here changes it.

This read asks the same question once more, on fresh captions, with the floor replaced by a **non-inferiority guard on wrist speed** (section 5).
- **The redesign was motivated by L's failure.** That is stated here and in the code.
- **The guard's margin is derived without that read's numbers.** It comes only from the declared reads before it: the stacked, timed, T* and meaning pack reads (`scripts/wrist_guard_history.py`, `reports/wrist_guard_history.json`). A test checks that the history never opens the lexical-miss read.
- **Every other guard, threshold, form and procedure is the lexical-miss read's, unchanged.**

**Code:**
- `scripts/lexical_miss_confirm_read.py`: rebinds `scripts/lexical_miss_read.py`, which rebinds the pinned meaning pack read; `bound()` restores every name on exit (tested);
- `runpod/fleet/lexical_miss_confirm.sh`: the lexical-miss job with this read's names (tested line for line);
- `scripts/wrist_guard_history.py`: the history and the hands analysis;
- tests: `tests/test_lexical_miss_confirm_read.py`, including every job step end to end on a local store.

**Lever L is frozen at 7558cbb**, the lexical-miss read's declaring commit:
- `signtranslator/generation/lexical_miss.py` `5c05d8ec…`;
- `concept_map_v2.json` (v2.1, 934 words) `15e91012…`;
- L's imports and R+P's selection, as at 7558cbb: `compositional.py` `d72bf324…`, `vocabulary_expansion.py` `80151c32…`, `meaning_trace.py` `6ac1a7e1…`, `proper_nouns.py` `7b78b57f…`, `meaning_pack.py` `7a2e0db4…`.

Every command (`main`) refuses a changed file before anything else (`check_frozen`; tested).

## 1. The lever, the base, the forms

All three are unchanged from `reports/lexical_miss_rule.md`:
- **sections 1–3:** L with every guard (names, fixed expressions, the passive "done", modal words, ambiguous forms, no modal or negation target);
- **the base:** RC0 candidate v4 at T*, its two verdicts pinned;
- **the forms:** R+P (the base), R+P+L (the decision arm, any official entry), R+P+Lf (fix targets only, report only);
- **the timing check:** with its one dropped condition.

## 2. Sentences: one natural stratum of 2,216 fresh OpenASL captions (fresh captions, not fresh videos)

**Excluded:**
- every video and text the lexical-miss read excluded;
- **the texts of the lexical-miss read's 2,400 sentences** (`91267fa2…`);
- every OpenASL clip of every read's stored set, **the lexical-miss read's included**;
- empty and repeated texts, and texts outside 3–40 tokens.

**Drawn** by SHA-256(`lexical-miss-confirm|` + clip id), **at most 3 per video** (the lexical-miss read's cap), the first **2,216**.

**The size.** 2,216 is every caption the pool's remainder supplies at 3 per video: 16,760 eligible captions, but few videos. 2,400 would need 4 per video (set `c9bbf9f7…`, 740 videos).
- **Joint pass of the existing guards** (`reports/lexical_miss_confirm_power.json` against `_power_cap4.json`; the latter was simulated on the cap-4 dry run's structure, set `c9bbf9f7…`, and its `set_sha256` field reads PENDING because no set was pinned then), at V's spread / 2 × M:
  - 2,216 at 3 per video: **0.949 / 0.806**;
  - 2,400 at 4 per video: 0.936 / 0.811.

  More videos offset fewer sentences.
- **The wrist guard's predicted SE** (section 5) is 3.7% larger at 2,216.

So the per-video cap is kept and the variance analysis does not call for 2,400. This choice is the coordinator's to confirm before declaration.

**Counts** (dry run on R2, 2026-12-27; text only, no instrument; `reports/lexical_miss_confirm_dry_run.json`):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty / repeated | 3 / 2,093 |
| An excluded text | 7,583. A text may sit in several sources: the lexical-miss read's 2,400, plus every earlier source |
| Outside 3–40 tokens | 692 |
| A clip of a read's set (after text exclusion) | 0 |
| **Pool** | **16,760** |

| Stratum | Sentences | Videos | SHA-256 |
|---|---:|---:|---|
| **natural** (`openasl-unread-pool-5`) | **2,216** | 806 (683 with 3 sentences, 44 with 2, 79 with 1) | `f0b43dabe8a27073a27c80e55d7082d12752011c66e7806266e892efb5300d31` |

**Disjointness, proved on R2** (`disjoint`): the natural set shares **0 normalised texts and 0 clips** with each of:
- D20, C20 and the rater draw;
- the stacked read's set and the modality read's set;
- the timed read's two sets;
- the T* read's three sets;
- the meaning pack read's four strata;
- **the lexical-miss read's 2,400** (texts and clips).

`disjoint_all_zero` is true. The lexical-miss read's draws, caches, plan and entry lists are never opened: under its prefix only its set and its verdict are allowed (tested).

**Fresh captions, not fresh videos.**
- **Video overlap:** 801 of the 806 videos also hold captions of earlier read sets, 793 of them of the lexical-miss read's.
- **Near-duplicates:** 19 captions are one token from a read caption (texts of 4 tokens or more), 8 of them from the lexical-miss read's. They are kept and reported: the draw was fixed before they were counted.

**The estimand is framed accordingly:** the effect on fresh captions **from the same video population as the first read** (793 of 806 videos shared; fresh captions only). The verdict's `estimand` says so.

**The changed subset:** the natural sentences whose R+P+L words are not R+P's, **944 of 2,216 (42.6%)**, from 587 videos, text only.

**Limits, stated before any read:**
- captions are translations of ASL, out of How2Sign's domain;
- pretrained text parts may have seen such captions;
- text only;
- up to 3 sentences share a video;
- almost every video was seen by an earlier read (other captions);
- **this is the second read of the same lever: a pass here is a confirmation, read together with the first read's result, not a fresh discovery.**

## 3. Reads and the decision (the lexical-miss read's, except the wrist guard)

**Reads and bounds:** as the lexical-miss read: two-way percentile bootstrap over the 32 draws and the videos, **10,000** resamples, seed 0.

**Primary (P1), the natural set (2,216).** Likelihood margin over blank, R+P+L minus R+P, paired per draw and sentence. The one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset, margin** (the 944 sentences L changes): lower bound above **−0.03 nats**.
- **Changed subset, sentence-specific margin:** lower bound above **−0.03 nats**.
- **Sentence-specific margin** (natural): lower bound above **−0.015 nats**.
- **Spotting** (natural): 95% lower bound above **−0.02**.
- **BLEU** (natural): lower bound above **−0.50**.
- **Wrist non-inferiority** (natural; replaces W5's floor): section 5.

**Preconditions** (text only; refused before reading if any fails), unchanged in rule. Dry run:
- **Coverage:** natural 53.57% → **61.65%** (R+P+Lf 57.23%), 16,822 tokens; changed subset 48.61% → 63.89%; 0 sentences unsigning.
- **Meaning:** completeness 76.76% → 76.88%; 0 regressions on either.
- **Length:** share over 2× official 0.00% → 0.09% (at most +1 point).

**Text-only figures:** signs per sentence 6.79 → 7.40; mean frames 136.9 → 153.0; density 1.1866 → 1.1784 entries per second (W5's slope predicts −0.010).

**Adoption.**
- **The headline's `superiority_claimed` is this read's own:** `primary.superior`, computed from this read's guard set (the wrist guard, not W5's floor).
- **If P1 and every guard pass:** L may join RC0 candidate v4. A configuration that switches it on must cite this verdict **and the lexical-miss read's**, and needs its own review.
- **Otherwise:** RC0 candidate v4 stays.

**Report only:** everything the lexical-miss read reports (superiority, raw own and blank, the changed subset with every guard, irregular-only and concept-only subsets, R+P+Lf, content-word recall with synonym credit, lengths), plus:
- **W5's floor** on the six readings (`wrist_floor_report_only`);
- **the 3 Hz readings** of the wrist guard.

**Refused and void:** as the lexical-miss read, with this read's set (2,216), rule and plan.

## 4. Why the wrist floor is replaced (from earlier data only)

W5's floor compares the arm's and the base's mean readings, a point against a point. It has two consequences:
- **No interval:** sampling noise is never accounted for.
- **No tolerance:** when the base is outside the real-signer span, the arm fails on any rise, however small.

In the earlier declared reads, the base lies above the span on raw left in every read, and on raw pooled in every read but the stacked one. Their comparisons moved the raw readings by −0.069 to +0.026 shoulder widths per second, with two-way bootstrap SEs of 0.0003–0.0072 (`reports/wrist_guard_history.json`). A lever that adds words moves the wrist by small, noisy amounts. A zero-tolerance point rule turns those into a coin flip that a harmless lever can lose.

## 5. The wrist non-inferiority guard (`lexical_miss_confirm_read.wrist_guard`)

**Rule.** For each **raw** reading (pooled, left, right):
- D = R+P+L − R+P per draw and natural sentence; its mean is the mean over draws of the mean over sentences, as W5 averages.
- The two-way bootstrap (draws and videos, 10,000 resamples, seed 0) gives D's one-sided 97.5% bounds.
- The **side away from the real-signer span** must stay within **delta**:
  - if R+P's mean lies **above** the span, the upper bound of D must be **at most +delta**;
  - if it lies **below** the span, the lower bound must be **at least −delta**;
  - if it lies **inside**, the arm's bounds must stay **within delta of the span**: the upper bound of D at most (span top − base) + delta, and the lower bound at least (span bottom − base) − delta. A move that keeps the arm inside the span, or within delta outside it, holds.
- The side is decided by **R+P's mean**, never by the arm's.
- A reading missing in a draw or sentence is left out, never counted as 0.
- The rule is `wrist_guard_history.side_rule`, the same function the history applies.
- The guard passes when all three raw readings hold.
- It is an intersection–union test, so each reading at 2.5% one-sided keeps the guard's level at 2.5% with no multiplicity correction.

**delta = 2.5% of the real-signer span's width** (W5's pinned span, `w5_variant_verdict.SPAN`):

| raw reading | span | width | **delta** |
|---|---|---:|---:|
| pooled | 0.85933–1.54568 | 0.68635 | **0.01716** |
| left | 0.90985–1.61506 | 0.70521 | **0.01763** |
| right | 0.79564–1.60822 | 0.81258 | **0.02031** |

**The 3 Hz readings** are the same motion low-passed. Raw and 3 Hz per-sentence differences correlate 0.82–0.99 (most above 0.93) in the earlier reads' word and timing comparisons. The one exception is the report-only spelled-names arm (0.55–0.81), whose letters change the hand's fast motion. The 3 Hz readings are reported but decide nothing: deciding on both would test the same motion twice.

**Why 2.5% of the span** (all evidence from the four earlier reads, `reports/wrist_guard_history.json`):
1. **Applied to the earlier comparisons at their own n** (the same side-dependent rule, each comparison's own base means recorded in `reports/wrist_guard_history.json`):

   | earlier comparison | pooled | left | right | guard |
   |---|---|---|---|---|
   | timed: **V untimed** (B+F+V − B) | above, +0.026 [+0.019, +0.033]: **refused** | above, +0.026: **refused** | inside, +0.025, upper 0.032 > room 0.029: **refused** | **refused** |
   | stacked: V (B+V − B) | inside, +0.015: holds | above, +0.016, upper 0.022 > 0.018: **refused** | inside: holds | **refused** |
   | meaning pack: S, spelled names (report only) | above, +0.006, upper 0.014: holds | above: holds | inside, +0.018, upper 0.027 ≤ room 0.070: holds | passes |
   | timed: B+F+t (timing only) | above, −0.025: holds | holds | inside, −0.025, lower −0.031 ≥ −0.824: holds | passes |
   | adopted: Vt, M, T* (and its floor and cap parts), P; and C (report only) | holds | holds | holds | **pass** |

   The rule refuses the two wrist rises the project already acted on. Untimed V is the reason V_t's timing exists; the stacked read's V also failed that read's floor. It passes every adopted lever. Under the side-dependent rule, the inside readings (right; pooled in the stacked read) allow a move that keeps the arm near the span.
2. **It is a small change against real signers' variety:** 2.5% of the range between the real signers' mean wrist speeds. By W5's slope (1.236 shoulder widths per second per entry per second), it corresponds to about 0.014 entries per second of density, about 1.2% of RC0's 1.18.
3. **A harmless lever passes it with high probability at this size.**
   - **Model:** the predicted SE of D for 944 changed of 2,216 sentences is sigma_c · √944 / 2,216, with sigma_c the per-changed-sentence spread carried by the earlier comparisons.
   - **Base positions:** taken from the latest earlier read with RC0 v4's words, the meaning pack read's R+P: pooled 1.631 and left 1.702 above the span; right 1.559 inside it, with room +0.069 above and −0.784 below.
   - **Word-changing levers' largest sigma_c** (V untimed, 0.309–0.348): SE 0.0043–0.0048. Per-reading pass probability at truth 0 is **0.955 (left), 0.972 (pooled), 1.000 (right, inside)**.
   - **Largest sigma_c of any comparison** (T*'s timing rule, 0.402–0.457): **0.795 / 0.817 / 1.000**.
   - The three readings are positively correlated, so the guard's pass probability at truth 0 is at least their product: **≥ 0.928** at the word-changing spread and ≥ 0.65 at the timing-rule spread.
4. **Not a fit to the result.** The fraction is a round figure checked against the earlier reads (the criteria above), not tuned. The lexical-miss read's draws are not opened by the history, and its numbers (quoted in the disclosure) played no part in choosing it.

**The power of the whole decision at truth 0** (existing guards, simulated on this set's structure, 1,000 reads × 1,000 resamples: `reports/lexical_miss_confirm_power.json`):
- **joint pass of P1 and both changed-subset guards:** 0.949 at V's spread, **0.806** at 2 × M, 0.644 at 1.5 × V;
- **with the wrist guard:** at least 0.949 + 0.928 − 1 = **0.877** at V's spread (Bonferroni bound), about 0.88 if independent.
- **Level** of the changed-subset guard at −0.03: 0.020–0.021, within simulation error of the nominal 0.025.

## 5a. Commitments (decided by the coordinator, binding once this rule is declared)

1. **No third read of L under this concept map.** If L-confirm does not adopt L, lever L with concept map v2.1 is not read again under any wrist rule. A future read of L needs a materially new lever: a new concept map version, new signs or a new generator, stated as such.
2. **This guard replaces W5's floor project-wide.** From this rule's declaration, every future declared read uses this wrist non-inferiority guard instead of W5's zero-tolerance floor: the same side-dependent rule, delta = 2.5% of the real-signer span's width, raw readings deciding, 3 Hz reported. It applies symmetrically to any lever, not only L. W5's floor is reported beside it. A read that departs from it must say so in its own declared rule.
3. **A cumulative wrist-drift ledger.** `reports/wrist_drift_ledger.json` (`scripts/wrist_guard_history.py ledger`) sums the point changes of every adopted lever per raw reading, from its declared verdict (arm − base on its own sentences, so the sum is an approximation). It records the latest level, its distance outside the real-signer span, and the release bar (every reading inside the span).
   - **Today**, after F, Vt, T* and P: cumulative pooled −0.072, left −0.078, right −0.066. The latest level is pooled 1.631 and left 1.702 (0.085 and 0.087 above the span) and right 1.559 (inside). **The release bar is not met.**
   - **Upkeep:** the ledger is updated at each adoption, and every future verdict reports it. This read's verdict reports it with L's own row and the cumulative figure if L were adopted (`wrist_drift`). Its SHA-256 is a rule constant.

## 6. L's left-hand rise in the first read: data only (`reports/lexical_miss_wrist_hands.json`)

This analysis is report only and decides nothing: the first verdict stands. On the lexical-miss read's stored draws, its 978 changed natural sentences (970 with readings), each sentence's per-draw mean D was regressed on the signs L added, typed by ASL-LEX 2.0 (`SignType.2.0`: two-handed = any type but OneHanded): 870 two-handed, 342 one-handed and 210 other or unknown, with a video-cluster bootstrap (2,000).

| raw reading | per two-handed sign added | per one-handed sign added | sentences adding only two-handed / only one-handed |
|---|---:|---:|---:|
| left | **+0.0246** [+0.0106, +0.0395] | **−0.0269** [−0.0478, −0.0045] | +0.033 / −0.043 |
| right | +0.0097 [−0.0002, +0.0190] | +0.0136 [+0.0002, +0.0274] | −0.023 / −0.020 |
| pooled | +0.0171 [+0.0069, +0.0276] | −0.0067 [−0.0226, +0.0105] | +0.005 / −0.031 |

**Yes: the left-hand rise comes from mapped two-handed signs.** Each two-handed sign L adds raises the (non-dominant) left wrist's speed. A one-handed sign lowers it, because it adds time in which the left hand rests. The 870 two-handed signs outweigh the 342 one-handed ones. This is how ASL signs those words: ASL-LEX types CITY (COMMUNITY), MEETING, VOTE, WORK, SHOW, DIE, INTERNET and FINISH as two-handed, not a defect of the composition. It is one reason a guard with a margin suits a lever that adds signs.

## 7. Draws, caches and compute (estimate; nothing has run)

- **Draws:** 201–232.
- **Caches:** the stacked read's (794 entries) and the timed read's extra (353) are reused and pinned. This read's extra cache holds the **210** entries both lack (no letter), with the official recipe.
- **No instrument selects, reranks or filters any clip.**

| Item | Estimate |
|---|---|
| Extra cache per draw | 210 × 16 = 3,360 samples at 2,892 per L40S-hour: 1.16 h |
| Reads per draw | 3,323 sentence-form reads (R+P 2,216, R+P+L 944, R+P+Lf 163) at 1.8–2.6 s: 1.66–2.40 h |
| Per draw | 2.82–3.56 h |
| 32 draws | 90–114 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 93–117 L40S-hours, about $101–128** at $1.09/h; worst case (1.5×) about $191 |
| Wall time | about 20–25 h on five L40S at **$5.45/h** (7 draws on pods 0–1), within the 30 h per-pod budget (enforced during each cache shard and draw run) and the **$6/h total cap** |
| Verdict | CPU, under 3 h |

**Launch** only after the declaration, and only when no other project pod is running:

```
bash make_bundle_at.sh <c> code-lc-<c>.tgz
BUNDLE=code-lc-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh lc-smoke "LC_PHASE=draws LC_POD=0 SMOKE=1 bash runpod/fleet/lexical_miss_confirm.sh"
for p in 0 1 2 3 4; do
  BUNDLE=code-lc-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh lc-p$p "LC_PHASE=draws LC_POD=$p LC_DECLARED=<sha256> bash runpod/fleet/lexical_miss_confirm.sh" &
done; wait
BUNDLE=code-lc-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh lc-verdict "LC_PHASE=verdict LC_DECLARED=<sha256> bash runpod/fleet/lexical_miss_confirm.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-confirm/`.

## 8. Known when written, and doubts

**Known:**
- the lexical-miss read's verdict (non-adoption; its wrist figures as quoted in the disclosure);
- its stored draws, used only for section 6;
- the earlier reads' wrist readings;
- this read's set and text-only figures;
- the simulated power.

**Not known:** any instrument's read of any sentence of this read's set.

**Doubts:**
- **A second read of a failed lever.** The redesign follows the failure (disclosed). The margin is fixed from earlier data and the same lever is read on new captions, but a reader should weigh both verdicts together.
- **delta is a judgement** (2.5% of the real-signer range), checked against the earlier reads, not derived from comprehension. Only signers can say what wrist speed reads as natural.
- **The real-signer span is How2Sign's signers'** (W5's pin). OpenASL's signing may differ.
- **Every L mapping remains a hypothesis** for a fluent signer (`reports/concept_map_signer_check.md`).
- **Licences:** as `reports/release_licence_audit.md` section 2a.
