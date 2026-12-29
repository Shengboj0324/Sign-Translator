# Erratum: L1 v2 rule, Route B, "there are no validation videos"

Date: 2026-12-29 UTC.

**Concerns:** `reports/fingerspelling_instrument_rule_v2.md` (declared). This erratum does not edit the declared rule;
it records a factual error in it.

## The statement

In the rule's route table, the row "FSboard validation split", Route A column, reads:

> Not readable: it exists only in the defective layout, there are no validation videos, and no competition participant
> is a validation or test person (§1.2)

## What the evidence shows

**The FSboard validation split does have raw videos.**
- **Source:** the complete Kaggle file listing of `googleai/fsboard`, taken 2026-12-25 with every file listed: "DONE
  all 150980 1.452 TB" (`~/.sign-translator-ops/fsboard/files.json` and `list.log`).
- **What it holds:** `daun_v3/video_clips/daun_v3-validation/`, 12,022 files from 15 signers.
- **They match the metadata exactly.** `daun_v3-validation.json` (private R2, SHA `d306aac4…`) lists 12,022
  fingerspelling clips from the same 15 signers. Per signer, the video and metadata counts are equal (from 455 for
  ebdb to 988 for 661f).
- **The test split** has 12,529 videos from 15 signers, also matching its metadata.

**The other two parts of the statement stand:**
- FSboard's *released landmarks* are in the defective layout;
- no competition participant maps to a validation or test person (`identity.json`).

## Consequences

**None for any declared result:**
- L1 v2 and v3 ran Route A;
- Route B was a fallback, never run;
- the statement was used only to explain why Route A could not read the validation split. Route A could not read it
  anyway, because the released landmarks are defective, and reading videos would have needed a new extraction.

**Route B is retired** (`docs/FINGERSPELLING_GRADER_STATUS.md`):
- the 30 FSboard validation and test persons become the population of the avatar v2 hand-redesign adoption test
  (`reports/hand_redesign_declared_test_draft.md`);
- that test reads them through the avatar and at source level, with the frozen v3 reader.
