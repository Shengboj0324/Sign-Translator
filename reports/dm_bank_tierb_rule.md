# DailyMoth news word bank: Tier B keep/drop rule (bank-dev only)

Declared: PENDING. The declaring commit replaces this line with `Declared YYYY-MM-DD HH:MM UTC` (clock read with `date -u`) and, in the
same commit, sets `TIERB_RULE_SHA256` in `scripts/dm_bank_build.py` to this file's SHA-256 as declared. Until both are set, no S2b spotting
runs (`dm_bank_spot.py spot` refuses) and no decision is taken (`decide-tierb` refuses); afterwards both refuse any other bytes of this file.

## 1. What this rule decides

Whether Tier B (recurrence spotting, `signtranslator/generation/dm_bank.py`) may feed the news word bank. If it is dropped, only Tier A
(v3d caption-constrained spotting, `signtranslator/generation/dm_tier_a.py`) feeds the bank. Nothing else is decided here: no read, no
adoption, no other stage's threshold. A fluent-signer audit of the bank stays a precondition of any adoption read, whatever this rule
decides.

## 2. Data

- S2b runs on **bank-dev only**: the 44 training-safe episodes (4,206 clips) of the bank-dev ISO weeks, pinned by
  `dm_bank_source.BANK_DEV_WEEKS_SHA256`. Bank-train is spotted by Tier B only after this rule's verdict keeps Tier B
  (`dm_bank_spot.py spot --split bank-train` refuses without a stored verdict that keeps it).
- No evaluation episode, day or week, no evaluation text and no instrument is read. Guest and interview clips (S1 other-person share
  > 0.1) are left out of positives and negatives.
- **Real words:** lemmas in at least 5 bank-dev captions, spotted with at least 6 and up to 40 positives from at least 3 episodes and 40
  length-matched negatives. Only words **without a v3d label** (`word_bank.entry_label` exact; the pronoun "I" counts as unlabelled)
  enter the verdict: the words Tier A cannot carry.
- **Null sets:** 400 size-matched null pseudo-lemmas per positive-count band that holds bank-dev words (random bank-dev clips from at
  least 3 episodes, sizes cycling through the positive counts of **all** bank-dev words in the band, labelled ones included:
  `dm_bank_spot.real_sizes`), split by keyed hash of their names (`dm_bank.null_half`: hash mod 2, so about half each, not exactly) into
  **fit half A** and **evaluation half B**.

## 3. Per-word statistics (frozen)

`dm_bank.spot` splits each word's (or null set's) positives and negatives by keyed hash into a selection half and a held-out half. The
selection half alone chooses the prototype (best relative-margin window, grown while its margin stays >= 90% of its best, medoid,
refined twice, matches re-cut at the prototype's length). The **held-out half alone** gives the AUC (held-out positives' best-match
distances against held-out negatives', ties half) and the consistency (held-out positives' median distance over held-out negatives').

Positive-count bands: 6-9, 10-14, 15-19, 20-29, 30-39, 40. Per band, from **null half A only** (`dm_bank.fit_thresholds`): AUC floor =
max(0.8, the 95% quantile of half A's AUC); consistency bound = the 5% quantile of half A's consistency. A band with fewer than 20 half-A
sets with both statistics gets no bounds; its words cannot pass.

## 4. The per-word gate (real words and null half B alike)

A word passes when **all** hold (`dm_bank_build.word_gate`):
- its AUC is at least its band's floor and its consistency at most its band's bound;
- support: at least 5 accepted positive instances from at least 3 episodes, counting only instances that pass the physical checks
  (hands tracked on >= 90% of core frames, dominant forearm solved, elbows in the image, core 0.15-1.2 s, not fingerspelling, not a
  held point);
- no leak check here (bank-dev decides nothing but this verdict).

A word or null set without both statistics does not pass.

On bank-train the same gate sees fewer instances per word: the joint assignment (one span per word per clip, disjoint across words,
Tier A first) removes some accepted instances before support is counted. Bank-train yield will therefore be somewhat lower than the
bank-dev pass rate suggests.

## 5. The verdict (`dm_bank.tierb_verdict`)

Per band b: N_b = real words in the band whose spot result has status `spotted`; p0_b = pass rate of the null half-B sets in the band
whose spot result has status `spotted` (that count is the denominator); U_b = the one-sided 95% Clopper-Pearson upper bound of p0_b
(U_b = 1 when the band has real words but no half-B set). E0 = sum over bands of N_b x U_b (the expected number of real words passing by
chance, at the upper bound). R = real words passing.

Scale: with about 200 half-B sets per band and none passing, U_b is about 0.0149; for the roughly 361 unlabelled bank-dev words with at
least 6 positives, E0 is then at least about 5.4, so E0 / R <= 0.2 needs R >= about 27 and the condition R >= 30 binds.

**Tier B is kept only if all four hold:**
1. R >= 30;
2. E0 / R <= 0.2;
3. at most half of the passing words' prototypes sit at the 0.3 s core floor (7 frames at 24 fps);
4. the median held-out AUC of the passing words is >= 0.85.

Otherwise Tier B is dropped and only Tier A feeds the bank.

`dm_bank_build.py decide-tierb` computes it on the stored thresholds and bank-dev results and writes `s3/tierb-decision.json`
write-once, with the rule's SHA-256 and the commit and code digest it ran on; `gate` refuses to run without it, and refuses a decision
taken on other thresholds.

## 6. Reported

- The per-band table: real words, real passing, null-B sets, null-B passing, p0_b, U_b, N_b x U_b (`dm_bank_build.tierb_table`).
- R, E0, E0/R, the floor share, the passing words' median held-out AUC, each check and the verdict.
- Per band, the quantiles of AUC and consistency for half A and for the real words (in the thresholds file).
- Counts only; no clip name, episode or caption.

## 7. Frozen at the declaring commit

Everything that produces the statistics and the verdict is frozen at the declaring commit and is not tuned on any outcome:
- the feature set (`dm_bank.FEATURE_SET` = v2: wrists, wrist velocity, 15 finger flexion angles, mouth);
- the spotter (`SpotParams`: cores 0.3/0.4/0.5/0.7/1.0 s, hop 2, refine 2, medoid share 0.5, accept quantile 0.05, extension share 0.9,
  step 2, at most 1.2 s, split salt);
- positives and negatives (6-40 positives from >= 3 episodes, 40 negatives, guest exclusion 0.1);
- the bands, 400 nulls per band, the A/B split salt, 20 half-A sets per band, the null quantile 0.05, the AUC floor 0.8;
- the physical rules and the support (5 instances, 3 episodes);
- the four verdict thresholds (30, 0.2, one half, 0.85) and the 95% Clopper-Pearson bound.

A change to any of these after the declaration voids this rule's verdict.
