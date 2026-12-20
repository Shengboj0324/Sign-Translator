# Protocol amendment draft: rater support (W0)

*Draft for the owner and the review board. Written 2026-12-20, before any pilot sheet has come back. Nothing here changes a result already read, and the release bar is not loosened.*

## Why

By 2026-12-20 one pilot rater (R01) has the videos and form. The pilot is designed for 8 raters, the main read for 9, and the negation check needs one Deaf checker. Deaf ASL signers have been hard to find. This draft says how the study runs with the people actually found, and states each change before any answer can influence it.

## 1. Certified hearing raters, reported apart

- **Who:** hearing signers with RID/NIC certification or ASL teaching credentials. The protocol already allows them (`docs/HUMAN_EVALUATION_PROTOCOL.md` §4).
- **How they count:** every result is reported for Deaf raters alone, and separately for all raters.
  - Hearing raters' figures are labelled **best case**. Signing in English word order may be easier for them to follow than for Deaf signers.
- **Release bar:** read on Deaf raters only. A pass that holds only once hearing raters are added is not a pass.
- **Roster:** each rater's status is recorded privately. The sheet carries only the reviewer key, as now.

## 2. A Certified Deaf Interpreter as the negation checker

- **When:** if no Deaf checker can be found by the time the main packets are built, a Certified Deaf Interpreter (CDI) may do the checker's job.
- **Unchanged rules:**
  - The checker sees only real recordings.
  - They watch each clip before reading the English.
  - They cannot be a rater.
  - They must never have seen a generated clip. A person who saw the recruitment post's generated video doesn't qualify.
- **Disclosed:** the checker's qualification is stated beside every negation result.

## 3. The pilot read at the sample found

- **When:** if fewer than 8 pilot raters return sheets by the pilot's cut-off date (set by the owner), the pilot is read with those who did.
- **Reported with each result:**
  - the actual number of raters and groups;
  - its interval;
  - the power at that size, from `scripts/rater_pilot_power.py` with the same seed.
- **Rule for a group with one rater:** it gives no agreement figure. Contrasts are read only where both arms have ratings, and pairs that no rater saw both arms of are flagged as confounded. The scorer already does this.
- **The pilot remains report only.** Its word-format arms never count toward the release bar.
- **Stage 2 before a group is full:** a rater's stage 2 may be released before their group has two raters, only explicitly (`how2sign-stage2 --allow-thin-roster`, decided 2026-12-20); the receipt records it with the roster's counts and the time, and every read still needs two raters per group.

## 4. Self-paced delivery (decided 2026-12-02, recorded here for the board)

- **Videos:** raters view them in a private online folder, shared with their own email only, view-only, with downloading turned off.
- **Answers:** raters return them by email. The owner enters them into the study's sheets.
- **Stage 2:** goes out only after stage 1 has come back.
- **For the board:** this departs from "play the videos, or hand them over only on a device the owner controls". A streamed copy doesn't give the rater the file. Clip length still differs by arm, which the protocol already records.

## 5. What stays fixed

- The release bar, as declared on 2026-10-31 and amended on 2026-11-01.
- The pilot's draw (seed 2040058301), its arms and its packet. The packet was built on 2026-12-03 from commit c914563.
- The rater rules:
  - Pilot raters never rate the main read.
  - The checker is never a rater.
  - Stage 1 is final once stage 2 is released.

## For the board to decide

1. Are certified hearing raters acceptable, reported apart as above?
2. Is a CDI acceptable as the checker, if no Deaf checker is found?
3. Is self-paced remote viewing acceptable, as described in section 4?
4. What cut-off date applies to the pilot?
