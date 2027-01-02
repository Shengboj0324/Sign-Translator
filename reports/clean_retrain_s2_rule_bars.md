# Clean retrain stage 2, rule redesign: pre-test bars, round 2 (written before any round-2 pre-test is computed)

Written 2027-01-02 02:16 UTC on branch `clean-retrain-s2-rule` (from main a7c8f86). Nothing in round 2 was computed before
this file was committed. Round 1's bars (`reports/clean_retrain_s2_prep_bars.md`, e72a41f) and results
(`reports/clean_retrain_s2_prep.md`) stand as recorded: **PT1 void, PT5 bar 2 failed, PT6 failed.**

**Disclosure.** Round 1's numbers are known. The redesign below is a change of rule made after seeing data, at the
coordinator's request (2027-01-02). Each change is stated with its reason. No limit that protects quality (the margins of
P, A, G1, G2, G3, W1, W2 and N, the wrist span, the leak checks) is loosened. Where a round-1 input is replaced, the
replacement is a measurement on the stage-2 form, not a number chosen to pass.

Owner decisions (confirmed 2027-01-01, about 22:35 UTC):
- D1: GO-ADEQUATE is release-eligible, with the gap reported.
- The evidence rule compares against not training.
- D2: at risk under CC BY-NC-SA.
- D3: no Sem-Lex. D4: no PopSign.
- **D5: fresh OpenASL captions, at most 2 per video.**
- D6: P1 only after GO.

Mac only: nice, one BLAS thread, at most 2 heavy processes.

## R1. Changes to the stage-2 rule sketch (plan section 4.4)

1. **G4 (the paired wrist guard) is replaced by a per-arm wrist condition, WA.** C's wrist speed must lie inside W5's
   pinned real-signer span (`w5_variant_verdict.SPAN`) on pooled, left and right, at raw and at 3 Hz. This is the
   release bar's own wrist term (owner 2026-10-31, amended 2026-11-01).
   - **Level:** the mean over draws of the mean over captions (`decompose.both_rates` sums, pooled over steps as
     `keypoint_statistics`).
   - **Interval:** a two-way (draws × videos) bootstrap, 10,000 resamples, seed 0. Its 95% interval must lie inside the
     span.
   - **W's levels** are reported beside C's. If W itself is outside the span, the read is still judged on C, and W's
     position is reported as a property of the form and set.
   - **Why the change:** round 1's PT6 showed that two independently sampled priors share no draw noise, so a paired δ of
     2.5% of the span passes under C = W with probability only 0.24–0.49, at any size. WA asks what the release bar asks:
     is the clean arm's wrist inside the real-signer span. This is stricter on the absolute level and looser on the paired
     difference.
2. **The set S (D5).**
   - **S = every caption the unread OpenASL pool supplies at ≤ 2 per video: 1,223 captions from 633 videos**, in PT5's
     order (SHA-256(`clean-prior-s2|` + clip id)).
   - A cap of 3 per video would contradict D5.
   - DailyMoth dev and test are spent: the wrist-freeze read's stages A and B, where FL0.1 was adopted on DM70 test.
   - FLEURS devtest is held for gate R and is report-only.
   - So the size is fixed at N = 1,223. Only the number of draws K is chosen, from 16, 24 or 32.
3. **W's one-sample margin over blank and W's wrist levels for PT6** come from PT9 (below): a measurement of W's
   stage-2 form on a spent OpenASL development set. Round 1's primary was a0 on D20, which is How2Sign text under the old
   form and r10 vocabulary; the plan itself called it weak evidence (5.2). a0's figure is still reported.
4. **Guard N: one implementation.** `signtranslator/eval/nonmanual_activity.py`, with blink events as up-crossings of 0.5
   by the two-eye mean. The per-eye variant in `copy_share.py` is deleted.

## PT1 (round 2): validity relative to chance (C0; hard stop)

- **The original bar was 0.10 and came out void at 0.0847.** That bar was an absolute drop. With 2,100 entries,
  accuracy by chance is about 0.0008 (the permuted-label control), so an absolute drop of 0.10 would need d2 to name the
  entry of more than 1 clip in 10. That reflects the number of entries, not the measure's validity.
- **New validity check:** d2's manual-part accuracy must be at least **10 ×** its permuted-label accuracy, **and** above
  it by a one-sided exact binomial test at **p < 0.001**, counting d2's correct queries (accuracy × queries) against the
  permuted rate. Both are relative to chance.
- **Comparison bar, unchanged (plan C0):** accuracy(T-c′) ≥ accuracy(d2) − 0.05.
- **Added, a stricter condition** (a tightening, not a loosening): T-c′'s accuracy above chance must be at least 0.5 of
  d2's. That is, acc(T-c′) − perm(T-c′) ≥ 0.5 × (acc(d2) − perm(d2)). The absolute −0.05 alone is a wide margin at
  these accuracies.
- **Rerun:** `scripts/clean_s2_pt1.py`, from encoding to decision. The encodings are deterministic (batch 1, EMA
  weights, CPU).

## PT5 (round 2): S = the 1,223 captions (hard stop)

- **Bar 1:** S is exactly the 1,223 captions that the pool supplies at ≤ 2 per video. Its SHA-256 equals round 1's
  drawn list (`8eb2635c…`); the same code and rule must reproduce it.
- **Bar 2:** at PT6's chosen K, the stage-2 cost (`clean_s2_pt6.stage2_cost`, upper end, cache entries measured on S)
  is ≤ $130.
- **Reported:** coverage, meaning-guard counts and the cache entry count, as in round 1.

## PT9 (new): W's stage-2 form on a spent development set (measurement feeding PT6; hard stop only on its control)

- **Material:** the wrist research's second development set: `scripts/wrist_comp/devset.py` `subset(600)`, 600
  captions of the L-confirm read's spent set, 220 videos. Dev draws 217–220 of stored W14b best-of-16 words
  (`devset.draw_words`).
  - Draws 201–216 and 221–228 stay untouched.
  - Nothing of S, DM70, FLEURS, C20, D20 or How2Sign val or test is read.
- **Control:** RC0 v6's form on this material (the stored R+P+L words and T* frames, FL0.1, finger filter 5 Hz order 4)
  must reproduce the research's recorded raw levels **1.522 / 1.526 / 1.518** (pooled / left / right; three decimals,
  each within ±0.002). Otherwise PT9 fails and PT6 cannot use it.
- **Form W-clean** (the stage-2 read's W arm):
  - **Words:** R+P+L with r-clean (no gate-admitted words; L re-pointed over r-clean), modality on, union fix targets.
  - **Timing:** T* under a clean bundle: r-clean vocabulary, clean stage-2 model `31d7e8fb…`, clean core fractions,
    duration model unchanged.
  - **Composition:** FL0.1, finger filter.
  - **Word states:** the same stored W14b best-of-16 words.
  - **Missing words:** captions with a word absent from a draw's cache are left out and counted.
- **Measures:**
  - raw and 3 Hz wrist levels (pooled, left, right);
  - instrument v1's per-token likelihood of the own caption, the partner caption (`devset.derangement`) and the blank
    at the form's own length: the margin over blank and the sentence-specific margin (own − partner).
  - Both for W-clean and for the control form.
- **One-sample adjustment** (the read uses one sample per entry; the stored words are best of 16 by v3d), from D20's
  stored paired reads a0 (one sample) and a4 n16 (best of 16), same words and seeds:
  - margin: W-clean's minus (a4 − a0), that is, −0.048;
  - wrist: × (a0 / a4)'s stored per-side ratios;
  - disclosed as an adjustment, not a measurement.
- **Reported:** W-clean's estimated one-sample margin, specific margin and wrist levels, each with a two-way (draws ×
  videos) interval.

## PT6 (round 2): P(at least GO-ADEQUATE | C = W) under the redesigned rule (C0; hard stop)

- **Conditions simulated under C = W at N = 1,223 and K ∈ {16, 24, 32}:**
  - **P** (parity, reported);
  - **A:** C's own margin over blank, both lower bounds > 0;
  - **G1:** BLEU;
  - **G2:** spotting;
  - **G3 own:** C's own sentence-specific margin lower bound > 0;
  - **WA:** per-arm wrist, with C's levels centred on W-clean's adjusted PT9 levels;
  - **W1** (binomial);
  - **W2:** 0.75 (round 1's estimate);
  - **N:** 1.0 (PT8).
- **Variance components:**
  - the L-confirm read (OpenASL, 32 draws, video ICC) for the margin and the wrist;
  - the prior × caption interaction from a8 − a0;
  - as round 1, recorded by key and SHA-256.
- **W's margin:** PT9's adjusted estimate is the primary; a0's D20 value is reported.
- **Bar:** P(at least GO-ADEQUATE | C = W) ≥ **0.80** at the smallest K whose stage-2 cost is ≤ $130. None: hard stop.

## PT7 (round 2): the mix in R2

- **Bar:** `build_clean_prior_mix.py` writes `clean-prior-core-v1` to R2 (write-once). The stored bytes' SHA-256 equals
  round 1's dry run, `6548426986df…`, and reads back identically. The provenance is stored beside it.

---

## Round 3 addendum (written 2027-01-02 02:33 UTC, after PT6 round 2 and before computing anything below)

**PT6 round 2 failed its bar** (`reports/clean_retrain_s2_pt6_round2.json`). P(at least GO-ADEQUATE | C = W) at
1,223 captions was:

| Draws | P | Cost |
|---:|---:|---:|
| 16 | 0.677 | $73.56 |
| 24 | 0.725 | $93.91 |
| 32 | 0.737 | $114.27 |

All are below 0.80. Every factor is ≥ 0.93 except W2, which entered at the fixed 0.75 this file set. That failure
stands as recorded.

**What round 3 corrects, and why.**
- **The error.** The 0.75 came from round 1's PT2 note. It modelled W2 as two independent arms, with the *between-entry*
  SD of copy share (0.327). But the plan defines W2 as a **bootstrap over entries of the paired per-entry difference**
  (C's copy share − W's, per entry, on the same entries and references; plan 4.4). Pairing removes the between-entry
  variance that the two arms share. So 0.75 is a mis-modelled input, not a measurement.
- **What does not change.** W2's limit (+0.05 on the upper 95% bound) and every other limit stay as they are.

**PT6 round 3 (hard stop):** round 2's simulation, unchanged except for W2's factor.
- **Source:** PT2's stored per-entry copy shares (`reports/clean_retrain_s2_pt2.json`, 100 entries × 16 samples per
  checkpoint).
- **Sibling pairs:**
  - F12 step 60000 against W14b step 30000;
  - L11c step 20000 against W14b step 30000.
- **For each pair:**
  - d_e = share_X,e − share_W14b,e, centred to mean 0 (C = W);
  - SE = sd(d) / √600 (the W read's entries, plan 4.4);
  - P(W2 | C = W) = Φ(0.05 / SE − 1.96), the normal form of the entry bootstrap's upper bound.
- **The factor used is the smaller of the two pairs' P** (the less related pair, so the conservative one). Round 1's
  independent-arm value is reported beside it.
- **Bar, unchanged:** P(at least GO-ADEQUATE | C = W) ≥ 0.80 at the smallest K ∈ {16, 24, 32} whose stage-2 cost is
  ≤ $130. None: hard stop.
- **Also reported:** the joint with W2 at 0.75, and the K chosen if W2 were 1.
