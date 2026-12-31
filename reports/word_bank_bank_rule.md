# Word bank amendment rule: per-corpus void at merge (Track 2)

Declared 2026-12-22T20:52:36Z (`date -u`), by the lead after an independent review (GO WITH FIXES), on branch
`worktree-agent-af9a597675c329e85`. It is separate from, and does not change, the gate rule
(`reports/word_bank_gate_rule.md`, SHA-256 55c5d772a576e071905c4a813893f9827c243ef898743f5cdcceb22540d12ac3). Its own
SHA-256 is recorded in the commit that follows this file and is pinned in code
(`word_bank_tools.BANK_RULE_SHA256`); `merge` refuses to run under any other text. Committed before any bank run.

## The declared gate stands

The gate chosen on the ASLLRP dev half under the gate rule (score >= -1, margin >= -0.5, location >= 1, no length
penalty; `round20/word-bank/validation/asllrp-v1.json`, SHA-256 67df7f72...) is used unchanged. The ASLLRP report half
is not read again for anything in this amendment.

**Disclosed caveat.** On the report half the centre containment was 372 / 485 = 0.767, above the void floor of 0.75,
but its Wilson 95% interval is [0.727, 0.802]: **the lower bound is below 0.75.** The bank is not void by the gate rule,
which reads the point value; a reader should treat centre containment near 0.75 as possible. `summarise` now reports
the Wilson interval (`precision_centre_ci95`).

## Per-corpus void at merge (on the bank's own clips)

The bank run segments every clip twice at the gate: with its own caption's words and with the other-sentence
control (the next item's caption words, same corpus, not in its own caption: the construction of the validation's
control). Per spotted corpus, over all of its clips in the bank run:

- own rate = records / candidate words; control rate = control emissions / control candidate words;
- **control ratio** = control rate / own rate.

**How2Sign** (spotted on the one-camera path, c02 / c04 train) and **YouTube-ASL** are judged separately. A corpus
whose control ratio is above **1/4**, or undefined (no own record, no control candidate), is **void**: its records are
excluded from `bank.jsonl`. A void How2Sign excludes both How2Sign paths (the two-camera spans are the one-camera
spans carried over). If both corpora are void, the merge writes `complete: false, void: true` and an empty bank.
The verdict records each corpus's rates, ratio and void state. The threshold is not revised after a bank run.

## Other fixes from the review (no change to the gate)

- Items whose normalised caption (`round20_lib.text_key`) is a How2Sign validation-pool text (`validation_pool` of
  the r10 mix: D20, C20 and the rater draw come from it; read from the manifest only, never the reserve) are dropped
  from the plan and counted; `exemplar_index` also excludes listed caption SHA-256s and counts them.
- Two-camera carry-over also requires the two-camera body channel's `source_sha256` to equal the one-camera state's
  SHA-256 (the triangulation writes it); otherwise refused.
- `EXPECT_CODE_SHA` digests every file of the code tree the job imports (`signtranslator/`, `scripts/`,
  `runpod/fleet/`, `configs/`, `pyproject.toml`), not only the bank's own files.
- Durations: the in-context / isolated comparison is labelled for what it is (an annotated in-context core against
  the isolated corpora's whole trimmed clip); `bank_material` can trim a piece to the span's centre +/- half the
  label's median in-context core from the ASLLRP gloss timings.

## Notes for v2 (no code change now)

Review items 6 and 7 are deferred to a v2 of the bank by the lead's decision; they change nothing in this run.
