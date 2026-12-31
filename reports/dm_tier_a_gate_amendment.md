# Word bank gate rule: amendment for Tier A of the DailyMoth news word bank

Declared: PENDING. The declaring commit replaces this line with `Declared YYYY-MM-DD HH:MM UTC` (clock read with `date -u`) and, in the
same commit, sets `AMENDMENT_SHA256` in `scripts/dm_tier_a.py` to this file's SHA-256 as declared. Until both are set,
`dm_tier_a.py validate` refuses (its `--smoke` excepted, which writes nothing).

## 1. What is amended

Word bank v1's declared gate rule (`reports/word_bank_gate_rule.md`, declared 2026-12-22T19:50:29Z, SHA-256 55c5d772...) stays
**unchanged** in what it decides and with which numbers: the gate is the dev-half row with centre containment >= 0.80, control ratio
<= 0.2 and >= 30 emitted spans, highest recall (ties: higher centre containment, stricter gate, smaller length penalty); the report half,
read once at that gate, voids the bank when centre containment < 0.75 or the control ratio > 0.25.

This amendment changes only the detector and the material the rule is applied to, for Tier A (`signtranslator/generation/dm_tier_a.py`,
`scripts/dm_tier_a.py`):
1. **Truth.** Both annotation tables (ASLLRP continuous at 30000/1001 fps, RIT sentences at 60000/1001), joined by (collection, utterance);
   only utterances whose state is `annotated` are scored (v1 scored the RIT utterances against empty truth).
2. **Grid.** v1's cores plus 3- and 4-frame cores, which step by one frame.
3. **Location margin.** A window's score minus the median score of the same label over windows disjoint from it; no disjoint window
   gives -inf (v1 used the best disjoint competitor, which failed equal repeated peaks). The location-floor axis of the grid is extended
   to 0, 0.5, 1, 2, 3, 5, 8 (and none), since this margin sits on another scale. Up to 2 repeats per placed word are emitted.
4. **Crop.** Every span is cropped to its label's in-context median core; scoring uses the cropped span.
5. **Candidates.** A caption's lemmas (the news bank's lemma rule) with an exact v3d label; scoring counts every emission (repeats
   included) against annotated occurrences one to one.
6. **Halves.** Dev and report halves are split by source session (keyed hash, `SPLIT_SALT`), not by clip.

## 2. What it is

A **corrected re-measurement**, not a fresh test: word bank v1 already read every ASLLRP train and val session, so neither half is unseen
material for the selector's spotting family. The result decides only whether Tier A runs on bank-train (and at which gate); it is not a
precision estimate for any other use. The test signer (Ben) is never read: his manifest records are skipped by partition, and the CSV is
tokenised whole, then his rows are skipped at the join before any field but the source collection is used.

## 3. Reported

The chosen gate and whether it sits at an edge of the grid on any axis (`chosen_at_grid_edge`), the dev table, the report half's
precision at IoU 0.5, centre containment with its Wilson interval, recall, control ratio, the per-collection read, the truth-join state
counts, and the verdict.
