# RC0 forearm roll fix: no-harm rule (DRAFT, NOT DECLARED)

Status: **DRAFT, NOT DECLARED.** Written 2027-01-01 by the forearm-twist investigator, who may not declare it. Before
anyone declares it, it needs all of these, and nothing in this file counts as a declaration:

1. an independent adversarial review of this rule (the code review in `reports/rc0_forearm_twist.md` covers the code only);
2. a frozen candidate: commit, RC0 v6 config SHA, renderer entry point and its closure digest (§1);
3. the population chosen in §2;
4. a power simulation on the development read (§5);
5. the coordinator's declaration: a `Declared YYYY-MM-DD HH:MM UTC` line, with the bundle frozen at the declaring commit.

Findings and development numbers: `reports/rc0_forearm_twist.md`.

## 0. What adoption means

**Candidate.** This is RC0 v6 (`configs/rc0/candidate_v6.json`, every field unchanged). The avatar is rendered by
`scripts/render_avatar_roll.py`, which is RC0's `render_avatar.py` unchanged plus `forearm-roll-v1`
(`signtranslator/avatar_roll/forearm_roll.py`).

The fix does one thing. After RC0's collision correction, `lowerarm02` turns about its own bone axis to carry half of
the nearest-equivalent forearm roll, limited to −80°..+87°, instead of RC0's value, which can be the long way round.
Because the fix is a new renderer, RC0's avatar digest `5ea19db3` changes for the candidate, so this is a new RC0
candidate (v7). RC0 v6 and its digest stay pinned.

**Question.** Does the candidate's render read no worse than RC0 v6's render, for every instrument whose input it changes?

**What the fix provably does not change** (shown in `reports/rc0_forearm_twist.md` §3 and tested by
`tests/test_avatar_roll.py`):

- **The generated state.** The fix runs inside the renderer, after the state is saved. So nothing that reads states is
  affected: back-translator v1 (48 FK points), the state-to-text reader, the recognisers, BLEU, the release bar's
  comprehension, negation, wrist span and timing reads, and the wrist guards.
- **Every drawn joint position and bone direction, and every other bone's world rotation.** They stay within 3e-13 mm
  and 1e-9. So the render's acceptance checks (direction errors), mirror checks and collision moves are unchanged.
  The collision record's covered-hand measures on the fixed pose move slightly: 323 → 329 of 36,082 development
  frames have a covered hand vertex.
- **Every frame whose roll the fix leaves alone.** Those frames render pixel-identically, apart from EEVEE first-frame
  noise (1 pixel, 1 level, once in 230 demo frames).

**What it changes:** pixels of the forearm, the wrist, the sleeve cuff and the heel of the hand, on frames whose roll
changes. So the only automatic instrument whose input changes is the **render-transfer letter read**: MediaPipe on the
rendered hands, read by frozen L1 v3. Human raters also see the change.

**Adoption permits one thing only:** RC0 candidate v7 = RC0 v6 + `forearm-roll-v1` becomes RC0. There is nothing else to
switch on.

## 1. Frozen candidate (placeholders filled at freeze)

| Item | Value |
|---|---|
| Commit | `<40-hex>` |
| RC0 v6 config | `configs/rc0/candidate_v6.json` SHA-256 `bd657e74…` (unchanged) |
| Renderer | `scripts/render_avatar_roll.py`; closure digest `<avatar_code_digest with seeds render_avatar_roll.py + avatar_render + avatar_roll>` |
| Fix | `signtranslator/avatar_roll/forearm_roll.py` SHA-256 `<…>`, VERSION `forearm-roll-v1`, range (−80, 87), share 0.5 |
| Render settings | RC0's `RENDER_SETTINGS` and camera, unchanged; `render_options` gain `forearm_roll` |
| Blender | 5.3.0 (hash 02f0899d78e3), EEVEE |

## 2. Population (choose before declaring)

- **Preferred: fresh persons.** These are FSboard validation and test persons (30 persons, list SHA `1675d2e6…`), the
  population of `reports/avatar_v3_declared_test_draft.md` §2. It is blocked on the owner's approval record for the
  fetch.
- **Lighter alternative: rt-v2 gate clips 41–200.** These are the render-transfer gate v2 clips that no avatar v3
  development round read. They were read once by the rt-v2 gate itself, on today's avatar. Reusing them is defensible
  here for two reasons:
  - nothing in the fix was chosen by looking at a letter read. The range is B152's, the share is RC0's and the rest
    roll comes from the rig's geometry;
  - both arms share one rig oracle, because joint positions are identical. The read compares two renders of the same
    skeleton, not two skeletons.
  The declared text must say that these persons are not fresh.
- **Eligibility**, as `avatar_v3_render_transfer.py run`: v2-aligned letter spans with CER ≤ 0.2, margins 3–10 with the
  declared seed, source-window presence ≥ 0.85, and 12 Hz features. If the read has fewer than 16 persons, it does
  not run.

## 3. Procedure

`avatar_v3_render_transfer.py` gains a `test` command, written at freeze from `run` with arms `today,today_roll`.
The command:

1. refuses a dirty tree, a code digest other than §1's, or a clip list other than the declared one;
2. writes a once-only R2 start marker;
3. renders both arms through the pinned selfie camera, **quietly**: one Blender process on the machine, and no other
   agent rendering (the start marker records the process list). A failed render gets one retry. A second failure
   makes the read **INVALID**, and it is reported as invalid.
   - **Reproducibility (A/A), before any letter is read:** 5 clips per arm, drawn by the declared salt, are rendered a
     second time. Every PNG frame must be identical to the first render's, or the read is **INVALID**.
   - Why: in development, two harness runs of the same code read 9 of 508 crops differently (paired −0.012
     [−0.024, −0.004]) with 4 Blender processes rendering at once. A sequential re-render, one process at a time, was
     bit-identical (`reports/rc0_forearm_twist.md` §5);
4. checks the **invariants** in code on every clip, before any letter is read. Any failure makes the read **INVALID**:
   - (a) the two arms' rig oracles (`oracle.npz`) are equal within 1e-6 px;
   - (b) on every frame where the fix left the roll alone (`forearm_roll.sides.*.changed_frames`), the two arms'
     bundles (the posed vertices Blender reads) are bit-identical, and so are their PNG frames under quiet rendering;
   - (c) the forearm roll record is present for every render;
5. extracts landmarks and reads with frozen L1 v3 (decides) and frozen v2 (second reader);
6. applies §4 in code and writes the result once to R2. It is read once and never re-run.

**Arm/hand checks on dev** (mechanical, before declaration, no letters): on the 429 dm70-fresh-v1-dev RC0 v6 states
of the development measurement, and on the ten demo sentences:

- joint positions and bone directions equal to RC0's within 1e-9 source units;
- `lowerarm02` is the only bone whose world rotation differs;
- `hidden_from_front` is unchanged;
- acceptance and mirror pass on every render made.

These hold by construction and are recomputed at the frozen commit. A failure stops the declaration.

## 4. Decision

Every bound is one-sided at 97.5%, on per-person means (Student t), as `hand_transfer_test.decide`. **Adopt only if
N1, N2 and V2 all pass and the invariants hold.**

| Test | Quantity | Passes when |
|---|---|---|
| **N1** | mean per-person letter-accuracy change, today_roll − today (non-inferiority) | lower bound ≥ **−0.02** |
| **N2** | for every letter with ≥ 20 crops: per-person change in that letter's accuracy | no Holm-corrected (family α 0.025) confident harm below **−0.05** |
| **V2** | second reader (frozen v2): per-person accuracy change | upper bound not below **−0.02**. **Missing second-reader readings make the read INVALID** |

No superiority test: the fix is adopted for the arm as drawn, not for letters.

**Report-only:**
- the crops whose reading differs between arms;
- the render − oracle gap of each arm;
- changed frames per clip;
- per-letter confusions.

## 5. Power and development numbers

**Development read:** rt-v2 gate clips 1–40, 16 development persons, 508 crops; not an adoption read.

| Arm | Accuracy |
|---|---|
| today | 0.815 |
| today_roll | 0.819 |

- today_roll − today: **+0.004 [−0.005, +0.011]**; 8 crops read differently.
- The same code rendered in two runs: −0.012 [−0.024, −0.004]; 9 crops differ. That is why §3 requires quiet
  rendering.
- Under the development effect, N1 passes on these 16 persons: its lower bound is −0.005 against a margin of −0.02.
- **The power simulation for the declared population is still to be run, before declaration.** It must use the A/A
  noise measured under quiet rendering, not the noisy development runs.

## 6. If the population stays blocked

If neither population of §2 can be used, the read cannot run, and the fix stays opt-in. RC0 v6 keeps the defect. It is
disclosed in the model card's avatar limitations, with the affected-frame rate from `reports/rc0_forearm_twist.md`.
