# The news word bank audit (precondition of the candidate v7 read)

**For the owner.** One fluent signer (or more) checks the bank words that candidate v7 fills on the development text, before the
read's stage A. The package zip is built by `scripts/dm_bank_audit.py package`. The repository keeps only these blank templates.
The zip, the videos, the filled sheets and the signed consent forms are never committed (`../.gitignore`).

## What is in the zip

| File | What it is |
|---|---|
| `AUDIT_GUIDE.md` | One page for the auditor, explained in ASL |
| `CONSENT_FORM.md` | The auditor's consent form (draft for the review board) |
| `ANSWER_SHEET.md` | The answer sheet, 25 words per page, codes and words filled in |
| `answer_sheet.csv` | The same rows, for entering the answers |
| `videos/W001.mp4` … | One side-by-side video per word, named by code |
| `SOURCES.md` | Where the recordings and the avatar come from (CC BY-NC 4.0 attribution) |

## The decision (fixed before the audit; `reports/dm_v7_read_rule.md`)

- **Question 1 decides.** A word answered **no** or **unsure** is removed from the bank index the read pins. A name or acronym the
  fill could sign is kept only when the audit says **yes**: names that were not audited are removed too.
- **If more than 20% of the audited words are no or unsure, the read does not run.** That share estimates the error rate of the
  bank's unaudited words.
- With more than one auditor, a word is kept only if every auditor answers yes.
- Question 2 (the avatar) is reported and decides nothing.
- The auditor sees no reader output, score or ranking. Codes follow a keyed hash of the word, not its frequency.

## Time and pay

About 100 videos of about 7 seconds each, about 25 seconds per word with the answer: about 45 minutes with breaks, at $35 per hour.
