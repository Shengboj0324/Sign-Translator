# Word bank gate rule (Track 2), declared before the report half is read

Declared 2026-12-22T19:50:29Z (`date -u`), by the lead's decision, on branch `worktree-agent-af9a597675c329e85`.
Its SHA-256 is recorded in the commit that follows this file and in the validation report (`rule_sha256`).
State at declaration: the ASLLRP dev sweep (`reports/word_bank_validation_v1.json`) has been read; the report half
has NOT been read at any gate.

## Data

ASLLRP / RIT gloss-timed utterances (DAI 2, research use only), train and val signers only (Cory, Rachel, RIT-P02,
RIT-P03, Jonathan). Ben (test) is never read. Halves by `word_bank_tools.split_half(clip id)`: dev 1,060, report 1,003.
Caption = the corpus English translation; candidates = the composition's word selection with a selector label.

## Quantities (per gate, over a half)

- **Centre containment**: the share of emitted spans that contain the centre of an annotated sign of the same label.
- **Precision@IoU0.5**: the share of emitted spans with IoU >= 0.5 to an annotated sign of the same label.
- **Recall**: correct (IoU >= 0.5) spans / candidate labels the clip actually signs.
- **Own rate**: emitted spans / candidate words, segmenting each clip with its own caption's words.
- **Control rate**: emitted spans / candidate words, segmenting each clip with the next utterance's caption words that
  are not its own (the other-sentence control). **Control ratio** = control rate / own rate.

## Choice (dev half only)

Over the declared grid (`scripts/word_bank.py` `GATE_GRID`: 8 score floors x 7 margin floors x 4 location floors x
2 length penalties = 448 gates), keep the gates with (a) centre containment >= 0.80, (b) control ratio <= 1/5, and
at least 30 emitted spans. Choose the one with the highest recall; ties: higher centre containment, then the stricter
gate (score, margin, location floors), then the smaller length penalty. If none qualifies, no gate is chosen and the
bank is not built.

## Report half (read exactly once, at the chosen gate)

Record precision@IoU0.5, centre containment, recall, own rate, control rate and control ratio, with 95% bootstrap
intervals over clips where defined.

**The bank is VOID** if, on the report half, centre containment < 0.75 or the control ratio > 1/4. A void bank is
not used for anything. Neither threshold is revised after the report half is read.

## What the bank is for

- Spotted spans are **exemplars**, used centre-tolerantly (reranking reference, "continuous words stitched"
  diagnostic); their boundaries are known to be off (dev: predicted spans ran ~2x the annotated length, most IoU
  misses are shifts).
- **Durations are NOT learned from spotted spans.** In-context core durations and inter-sign gaps come from ASLLRP
  gloss timings (train and val signers, Ben never read; `scripts/word_bank.py asllrp-durations`).
- How2Sign two-camera spans are not spotted on two-camera states: they are the one-camera spans of the same clip,
  carried over on the shared clock (the two-camera clip is a slice of the one-camera clip's timestamps).
