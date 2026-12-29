# Fingerspelling letter reader (instrument L1): status

An automatic reader that checks whether the avatar's fingerspelled letters are readable. It is an instrument only: it
never trains, reranks or selects the generator's output.

**No version grades the alphabet.** The last route, v3-R, closed without a declaration. Human Deaf reviewers remain
the judge.

Every declared result is stored write-once in private R2 and pinned here by SHA-256. Rules, code and diagnoses are in
`main`.

## Versions and declared results

| Version | Rule declared (UTC) | Training data | Result | Why it does not grade |
|---|---|---|---|---|
| v1 | 2026-12-26 08:17 (SHA `9521040a…`) | FSboard released landmarks | In-domain CER 0.065; chance (1.006) on studio video | FSboard's released landmark arrays are corrupted: x, y and z are shifted slices of one row, so only the face points and hand joints 0–6 survive |
| v2 | 2026-12-27 02:01 (`74aeb38a…`) | 2023 Kaggle competition landmarks (74,117 sequences, 94 people) | Parity, in-domain (0.140) and no-hand controls pass | Reads letters during ordinary signing (71% of FLEURS sentences without fingerspelling) and from resting hands |
| v3 | 2026-12-27 12:57 (`30012020…`) | v2 data plus ordinary-signing and resting-hand negatives, held letters | 17 of 18 gates pass: false alarms gone, isolated letters 0.894, held letters 0.886 | Silent on dictionary and studio letters (0 of 93): it learned "studio capture means no letters" |
| v3-R | not declared; **closed** | frozen v3 reading the avatar through a phone-selfie camera | Renders read well on average, but the render path merges letters | Fewer than 8 letters survive a confirmatory read (below) |

**Result files (private R2):**
- v1: `training-runs/fingerspelling-l1-v1/runs/l1-v1/validation/validation.json` (`23cb036f…`)
- v2: `training-runs/fingerspelling-l1-v2/runs/l1v2-a/validation/validation.json` (`897320ac…`)
- v3: `training-runs/fingerspelling-l1-v3/runs/l1v3-a/validation/validation.json` (`df36f7c0…`)

## v3-R: the frozen v3 reader grading selfie-framed avatar renders

Each read below had its bounds committed before it ran, and ran once. All results are under
`training-runs/fingerspelling-l1-v3/render-transfer/` in private R2. Renders are under
`renders/l1v3r-render-transfer/`.

| Read | Result | Verdict |
|---|---|---|
| Render transfer rt-v1 (`rt-v1/result.json`, `61c22297…`) | 200/200 read; render CER 0.111; gap to the source, upper bound 0.1526 against 0.15 | FAIL by 0.003 |
| Render transfer rt-v2 (`rt-v2/result.json`, `643bbd18…`), a fresh draw with thresholds unchanged and sources restricted to well-tracked clips | render CER 0.099 (upper 0.146); gap 0.090 (upper 0.130; 0.138 at a two-attempt level) | pass (second attempt) |
| GI-R: isolated letters cut from the rt-v2 renders | accuracy 0.812 (lower 0.746, pass); gap to the source 0.162, upper 0.230 against 0.15 | **FAIL**. D, E, O and R excluded |
| Smoothness v1: sources Gaussian-smoothed to the authored step | gap upper 0.483 against 0.10 | FAIL. The width was about one letter at 2.7 letters/s, so it blurred letters together |
| Smoothness v2: sources stretched to the authored rate (the smoothing rule gave sigma 0) | gap upper 0.046 against 0.10 | pass (it tested stretching only) |
| Frozen hold: the authored still holds put into real sources | gap upper 0.036 against 0.10; 1.7% empty | pass |
| GI-R2: fresh persons for letters with few crops | 15 letters kept: A B C F G H I L N S T V W Y Z | — |
| Confirmatory read: every letter of the 200 rt-v1 renders (44 fresh persons, 3,230 crops; graded if ≥ 8 crops, accuracy ≥ 0.70, Wilson lower bound ≥ 0.60, precision ≥ 0.80) | only **B F H I T W** stay graded (6 < 8) | **v3-R closed, not declarable** |

**Why it closed:** the avatar's hand transfer, not the reader. On the render path, other letters turn into N (E 45, M
27, O 15; precision 0.57), A (S 38), L (D 32) and I/Y. That led to the hand-transfer work in
`docs/HAND_TRANSFER_STATUS.md`.

## Findings worth keeping

- **FSboard landmark release defect:** verified on every present frame, and reported to the dataset authors and on
  Kaggle.
- **The competition landmarks were extracted with the colour channels swapped** (legacy MediaPipe Holistic,
  complexity 1, BGR frames passed as RGB). The hand is found on about half the frames and jitters. Our clean
  extraction still reads better than the competition copy (the parity gate passes).
- **Negatives must match the positives' capture style.** Otherwise the capture style itself becomes the cue (v3).
- **Rendering and re-tracking the avatar cost little:** 0.4 to 1.3 points of letter error. **Moving a real hand onto
  the avatar's rig costs most:** it merges handshapes (see `docs/HAND_TRANSFER_STATUS.md`).
- **EEVEE is not bit-deterministic between runs,** but readings are nearly stable: 56 of 60 identical, CER unchanged.

## Next

1. **v4** (designed, not trained): phone-recorded ordinary signs (Kaggle "asl-signs", CC BY 4.0, ingested to private
   R2) as style-matched negatives.
2. **Any future render-based grading** must first show that the hand transfer adds no letter confusion beyond the
   source.

## Route B retired (2026-12-29)

**L1 v2's Route B is retired** (coordinator's decision, 2026-12-29). Route B was the fallback that would have trained
on FSboard's released landmarks and used FSboard's validation split as its untouched in-domain test.

**Why:**
- **Route A worked.** v2 and v3 were trained and validated on the competition data, so Route B was never needed or
  run.
- **Its premise was wrong.** The v2 rule says the validation split has no videos. The complete Kaggle listing shows
  12,022 validation videos (erratum `reports/errata_l1_v2_route_b_videos.md`).
- **The persons are needed elsewhere.** The 30 FSboard validation and test persons (Route A's `heldout_persons`) are
  the population of the avatar v2 hand-redesign adoption test (`reports/hand_redesign_declared_test_draft.md`). That
  test is a transfer read with the frozen v3 reader, including v3's source-level read of the same crops.

**Afterwards these persons are no longer unread.** No later L1 version may use them as an untouched test set. The
FSboard test split was already retired by the v2 rule after L1 v1's read. The L1 v4 design does not use them: it tests
on the Route A test persons, the 0bea G0 videos and held-out asl-signs participants.

## Branches (merged into `main`)

`worktree-agent-a185d84d3f10cc61c` (v1), `fingerspelling-l1-v2-diagnosis` (v2, diagnosis, erratum),
`fingerspelling-extractor-match-search`, `fingerspelling-l1-v3-design` (v3, silence diagnosis, v3-R, hand transfer).

## Licences

- **Competition and asl-signs data:** CC BY 4.0, kept private (no redistribution of raw data).
- **FSboard:** CC BY 4.0.
- **FLEURS-ASL:** CC BY-SA 4.0, evaluation only.
- **ASL Citizen:** research licence, instrument use only.
- **OpenFS (second-opinion reader):** non-commercial research licence, evaluation only.
