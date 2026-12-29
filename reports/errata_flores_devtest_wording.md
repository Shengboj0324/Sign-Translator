# Erratum: FLORES devtest wording in two declared rules (recorded 2026-12-28)

**Affected files:**
- `reports/stacked_read_rule.md`, section 3;
- `reports/modality_read_rule.md`, section 2, and the same wording in the docstrings of `scripts/stacked_read.py` and
  `scripts/modality_read.py`.

**The declared rule files are not edited.** Their SHA-256 values are pinned by their reads. This note is the correction.

## What the rules say

- `stacked_read_rule.md`: FLORES devtest "stays unread".
- `modality_read_rule.md`: devtest is "never read by an instrument", and "devtest is held back".

## What is true

- Instrument v2's G4 gate read its cross-domain manifest, `acquisition/2026-10-30-v1/2m-flores-asl/2m-flores-asl-v1/manifest.json`
  (sha256 `cd78068d…`, 1,253 records).
- That manifest holds **639 dev and 614 devtest** clips: every FLORES sentence whose 2M-Flores clip passed the 0.5–20 s and
  hand-coverage filters.
- G4 ran with no `--flores-clips` limit (`runpod/fleet/state_back_translator.sh`, the acceptance call), so it read all 1,253
  records as real, blank and mismatched.
- The stacked rule's own count ("G4 read 1,253 clips") already includes them. Only the devtest sentences were described
  wrongly.

So:
- **614 FLORES devtest texts were read by instrument v2** at acceptance: real 2M-Flores signing and its controls, no
  generated form.
- **398 devtest texts were read by no meaning instrument.** Counted from the manifest's `source_key` and texts; see
  `reports/research/fresh_eval_set_plan.md` §1.3.
- **Instrument v1 has read no devtest text**, and no generated form has been read on any devtest text.
- The fingerspelling grader (L1) read letter landmarks of all FLEURS-ASL clips and of a 2M-Flores selection. That reading
  concerns letters only, not sentence meaning.

## Effect on results

**None.**
- Both reads exclude every FLORES devtest text by text equality, as do every later OpenASL read (T*, meaning pack,
  lexical-miss, L-confirm).
- No set those reads used, and no verdict, changes.

The error is in the description of devtest's freshness only.

## Effect on future use

- Any later set drawn from FLORES devtest must treat the 614 G4 texts as **read by v2**.
- The FLEURS-ASL devtest unseen-signer stratum (`fleurs-devtest-fresh-v1`, report only; coordinator decision 2026-12-28) uses
  only texts outside the G4 manifest. That is 333 texts and 450 clips, by the 3 FLEURS interpreters who signed them: the plan's 332 / 448 plus one sentence (FLORES devtest id 32) whose FLEURS English is a shortened variant.
