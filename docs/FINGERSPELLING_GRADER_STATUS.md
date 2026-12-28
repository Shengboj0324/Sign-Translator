# Fingerspelling letter reader (instrument L1): status

An automatic reader that checks whether the avatar's fingerspelled letters are readable. It is an
instrument only: it never trains, reranks or selects the generator's output. No version grades the
alphabet yet; human Deaf reviewers remain the final judge.

Full records (rules, code, diagnoses) live on the research branches listed below and are merged into
`main` once the running render work finishes. Every declared result is stored write-once in private
R2 and pinned here by SHA-256.

## Versions and declared results

| Version | Rule declared (UTC) | Training data | Result | Why it does not grade |
|---|---|---|---|---|
| v1 | 2026-12-26 08:17 (SHA `9521040a…`) | FSboard released landmarks | In-domain CER 0.065; chance (1.006) on studio video | FSboard's released landmark arrays are corrupted: x, y and z are shifted slices of one row, so only face points and hand joints 0–6 survive |
| v2 | 2026-12-27 02:01 (`74aeb38a…`) | 2023 Kaggle competition landmarks (74,117 sequences, 94 people) | Parity, in-domain (0.140) and no-hand controls pass | Reads letters during ordinary signing (71% of FLEURS sentences without fingerspelling) and from resting hands |
| v3 | 2026-12-27 12:57 (`30012020…`) | v2 data plus ordinary-signing and resting-hand negatives, held letters | 17 of 18 gates pass: false alarms gone, isolated letters 0.894, held letters 0.886 | Silent on dictionary/studio letters (0 of 93): it learned "studio capture means no letters" |
| v3-R | not declared | frozen v3, avatar rendered with a phone-selfie camera | Render-transfer test: 200/200 read, render CER 0.111 (upper 0.154 ≤ 0.25), silent 1% | Gap to the source clips: upper bound 0.1526 > 0.15 (fail by 0.003); the loss is retargeting real hands onto the rig (rig oracle 0.098), not rendering (+0.013) |

Result files (private R2): v1 `training-runs/fingerspelling-l1-v1/runs/l1-v1/validation/validation.json`
(`23cb036f…`); v2 `training-runs/fingerspelling-l1-v2/runs/l1v2-a/validation/validation.json` (`897320ac…`);
v3 `training-runs/fingerspelling-l1-v3/runs/l1v3-a/validation/validation.json` (`df36f7c0…`);
v3-R `training-runs/fingerspelling-l1-v3/render-transfer/rt-v1/result.json` (`61c22297…`).

## Findings worth keeping

- **FSboard landmark release defect**: verified on every present frame; reported to the dataset authors and on Kaggle.
- **Competition landmarks were extracted with the colour channels swapped** (legacy MediaPipe Holistic,
  complexity 1, BGR frames passed as RGB): the hand is found on about half the frames and jitters.
  Our clean extraction still reads better than the competition copy (parity gate passes).
- **Negatives must match the positives' capture style**, or capture style itself becomes the cue (v3).
- **Rendering and re-tracking the avatar cost little** (1.3 points of letter error); transferring real
  hands onto the avatar's rig costs most.

## Next

1. Reduce the retargeting loss on clips outside the test, then rerun the render-transfer test on a
   fresh draw with the same thresholds (thresholds are never loosened after a read).
2. v4: phone-recorded ordinary signs (Kaggle "asl-signs", CC BY 4.0) as style-matched negatives.

## Branches

`worktree-agent-a185d84d3f10cc61c` (v1), `fingerspelling-l1-v2-diagnosis` (v2, diagnosis, erratum),
`fingerspelling-extractor-match-search`, `fingerspelling-l1-v3-design` (v3, silence diagnosis, v3-R).

## Licences

Competition and asl-signs data: CC BY 4.0, kept private (no redistribution of raw data). FSboard:
CC BY 4.0. FLEURS-ASL: CC BY-SA 4.0, evaluation only. ASL Citizen: research licence, instrument use
only. OpenFS (second-opinion reader): non-commercial research licence, evaluation only.
