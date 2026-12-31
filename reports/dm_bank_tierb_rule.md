# DailyMoth news word bank: Tier B keep/drop rule (bank-dev only)

Declared: PENDING. The coordinator replaces this line with `Declared YYYY-MM-DD HH:MM UTC` (clock read with `date -u`) in the declaring
commit, after review. Until then no S2b spotting may run.

## 1. What this rule decides

Whether Tier B (recurrence spotting, `signtranslator/generation/dm_bank.py`) may feed the news word bank. If it is dropped, only Tier A
(v3d caption-constrained spotting) feeds the bank. Nothing else is decided here: no read, no adoption, no threshold of any other stage.

## 2. Data

- S2b runs on **bank-dev only**: the 44 training-safe episodes (4,206 clips) of the bank-dev ISO weeks, whose set is pinned by
  `dm_bank_source.BANK_DEV_WEEKS_SHA256`. Bank-train is not spotted by Tier B before this decision, and only if it keeps Tier B
  (`dm_bank_spot.py spot --split bank-train` refuses without a stored decision that keeps it).
- No evaluation episode, day or week, no evaluation text and no instrument is read. Guest and interview clips (S1 other-person share
  > 0.1) are left out of positives and negatives.
- **Real lemmas:** every lemma in at least 5 bank-dev captions (`dm_bank_spot.py lemmas`; 816 on the S0 prefix), spotted with up to 40
  positives from at least 3 episodes and 40 length-matched negatives.
- **Null sets:** 40 size-matched null pseudo-lemmas per positive-count band that holds real lemmas (`dm_bank_spot.null_sets`, `--null 40`):
  random bank-dev clips, at least 3 episodes, sizes cycling through that band's real positive counts.

## 3. Statistics (frozen)

For each real lemma and null set, `dm_bank.spot` splits positives and negatives by keyed hash into a selection half and a held-out half.
The selection half alone chooses the prototype. The **held-out half alone** gives:
- **AUC**: held-out positives' best-match distances against held-out negatives' (Mann-Whitney, ties half);
- **consistency**: the held-out positives' median distance divided by the held-out negatives' median distance.

Positive-count bands: 2-9, 10-19, 20-39, 40. Per band, from the null sets with both statistics (`dm_bank.fit_thresholds`, bank-dev only):
- AUC floor = max(0.8, the null's 95% quantile of AUC);
- consistency bound = the null's 5% quantile of consistency.

A band with fewer than 20 null sets with both statistics gets no bounds and is not used.

A lemma (or null set) **passes** when its AUC is at least its band's floor AND its consistency is at most its band's bound. A real lemma or
null set without both statistics (unscored, too few positives) counts as **not passing** in its band.

## 4. The decision

Pooled over the bands with bounds:
- real pass rate p_real = real lemmas passing / real lemmas;
- null pass rate p_null = null sets passing / null sets.

**Tier B is kept only if p_real > 2 x p_null AND the one-sided 97.5% Wilson lower bound of p_real exceeds p_null.** The Wilson bound
is taken over lemmas, treated as independent trials (z = 1.959964, `dm_bank.wilson_lower`); p_null is used as a point value.
Otherwise Tier B is dropped and only Tier A feeds the bank. No band with bounds, or no real lemma in them, drops Tier B.

The computation is `dm_bank.tierb_decision` on the stored thresholds (`dm_bank_build.py decide-tierb --thresholds-sha256 <sha>`). It
writes `s3/tierb-decision.json` write-once, and `gate` refuses to run without it.

## 5. Reported

- The per-band table: real lemmas, real passing, real pass rate, null sets, null passing, null pass rate, AUC floor, consistency bound
  (`dm_bank_build.tierb_table`).
- The pooled rates, the Wilson lower bound and the decision.
- The quantiles of AUC and consistency for real and null per band (in the thresholds file).
- Counts only; no clip name, episode or caption is reported.

## 6. Frozen at the declaring commit

Everything that produces the statistics and the decision is frozen at the declaring commit and is not tuned on any outcome:
- the feature set (`dm_bank.FEATURE_SET` = v2: wrists, wrist velocity, 15 finger flexion angles, mouth);
- the spotter (`SpotParams`: cores 0.3/0.4/0.5/0.7/1.0 s, hop 2, refine 2, medoid share 0.5, accept quantile 0.05, split salt);
- positives and negatives (`MAX_POSITIVES` 40, `MIN_EPISODES` 3, `NEGATIVES` 40, guest exclusion 0.1);
- the bands, `NULL_PER_BAND` 20, 40 nulls per band, the null quantile 0.05, the AUC floor 0.8;
- the ratio 2 and the Wilson bound.

A change to any of these after the declaration voids this rule's decision.
