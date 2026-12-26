# Fingerspelling: the authored manual alphabet

Status: week 1 of `docs/research/fingerspelling_plan.md` (Rank 1, keyframes). Built on the Mac, no training, no GPU.
**Not reviewed by a fluent or Deaf signer. Nobody outside the project should see it as ASL until that review is done.**

## What it is

`signtranslator/generation/fingerspelling.py` spells any string of the letters A–Z on the avatar. It replaces the
prior's letters. The letter check (R2 `round20/vocab-gate/gate.json`) refused those because 20 of the 26 copy their
two ASLLVD training clips.

- **The alphabet is data.** `LETTERS` gives, for every letter:
  - four fingers' MCP, PIP and DIP flexion and abduction (degrees);
  - the thumb's angles, or a contact rule that places its tip (for example "between index and middle");
  - the palm orientation;
  - a movement for J and Z;
  - the description it follows and what a reviewer should doubt.
- **It is licence-clean.** Every handshape was written from public text descriptions of the American manual alphabet:
  the Wikipedia article's letter descriptions, Gallaudet's and Lifeprint's written notes, and Padden and Gunsauls
  (2003). No image, video or clip was copied or used. ASLLVD, WLASL and other research-only data were not used to make
  it.
- **It uses the avatar's own hand.**
  - Points are built by forward kinematics on the MakeHuman rig's rest hand: knuckle positions and bone lengths, which a
    test measures again.
  - The state is solved from those points by the project's landmark IK, as for real clips.
  - The retarget copies bone directions exactly. On the rig, the drawn finger and thumb directions match the authored
    ones to under 1° (a test; 0.0° in the word renders' `verification.json`).
- **Joint limits are declared.** The rig declares none, so the limits are close to normal anatomical ranges:
  - fingers: MCP −25 to 90, PIP −5 to 110, DIP −10 to 90, abduction ±25;
  - thumb: as declared in `THUMB_LIMITS`;
  - wrist: at most 85° between forearm and hand;
  - forearm roll: at most 150° from the palm-forward spelling posture. The largest are J's palm turn (118°) and G
    (115°).

  Every letter is inside them, and a test checks every sampled frame of words covering every letter and kind of join.
- **Fingers "together"** (U, H, B) turn toward the middle finger until each fingertip is two finger radii from its
  neighbour. The angles are computed from the rig's knuckle spacing (`TOGETHER`: index −6.8°, ring +3.2°, little
  +6.8°).
- **Contacts and self-intersection.**
  - A thumb that touches a finger is placed by a small deterministic IK at pad-to-pad distance.
  - Self-intersection is checked with the hand graph's sphere proxy (`collision_rate`): 5.5 mm core spheres on every
    bone, plus the palm surface measured from the rig mesh.
  - All 26 letters are clear.
- **Timing is the meaning pack's table.**
  - It uses `vocabulary_expansion.LETTER_TIMING` (Wheatland et al., "normal" style): 0.54, 0.48 and 0.41 s per letter
    for words of 3, 4 and 5 or more letters.
  - Holds are 0.09 s. The first letter gets +0.10 s and the last +0.20 s; these two extras are declared choices.
  - J takes 0.30 s of movement and Z 0.42 s.
  - Measured core rates: BOB 2.06 letters/s, BOOK 2.18, SMITH 2.45, a 7-letter word 2.44, JAZZ 1.35 (two Zs).
- **Transitions** are minimum-jerk in joint space, with per-finger phase offsets.
  - Interpolating angles directly puts the thumb through a finger in about 430 of the 650 letter pairs.
  - So each join tries a fixed list in order: direct; fingers lifted halfway; thumb swung out of the palm halfway;
    both; then thumb-first and fingers-first timings. It keeps the first that clears the proxy. This is Baowidan's
    (2021) thumb-delay and finger-flip fix, generalised.
  - 189 pairs still graze the proxy (median 2.4 mm into a 5.5 mm core).
  - BOB, ZOE and BOOK are clear. SMITH's core has 10% of frames grazing.
  - Every word's record lists each join's choice and overlap.
- **The spelled word is one entry.**
  - `spell(word)` returns:
    - the state: rest approach, letters, return to rest, at 24 fps, in RC0's channel layout and two-view swing-IK
      convention;
    - the core window (`lo`/`hi`, from the first letter's hold to the last);
    - a record.
  - The left arm, body and non-manual channels are held still. They come from a declared neutral, or from a template
    state's medians (`template=`, for example the neighbouring word).
  - `compositional.concatenate` accepts it.
  - The left arm's rest is RC0's measured rest, moved 7 cm forward. At RC0's own rest, the rig's belly swallows the
    hand and the renderer's collision correction moves the arm, which fails its acceptance.
- **The planner hook is opt-in.**
  - `spelled_material(rows, authored_spelling=True)` turns the selection's spelled rows (the meaning pack's S) into
    `fs:WORD` entries.
  - `cores_with_spelling` gives their windows to `round20_lib.cached_material`.
  - `AUTHORED_SPELLING_DEFAULT` is False. No RC0 configuration calls the hook, and `rc_translate.py` is unchanged.

## Renders

`scripts/fingerspelling_render.py`, stored write-once in R2 with an `INDEX.json`, every object re-read:

- `renders/fingerspelling-authored-v2/` holds the current spec, after the independent review's fixes.
- `renders/fingerspelling-authored-v1/` holds the first spec and is kept unchanged.

Each prefix holds:

- `stills/`:
  - the 26 letters as static poses, rendered with `render_avatar.py`'s retarget, collision correction, skinning, EEVEE
    settings and camera at 1536 px;
  - hand close-ups in `crops/` and `alphabet_sheet.png`;
  - the motion filter is not run (26 unrelated poses, one per frame).
- `words/BOB`, `words/ZOE`, `words/JAZZ`:
  - each rendered by `render_avatar.py` itself, unchanged (filter, correction, verification, video);
  - `letters_strip.png` shows the hand at the middle of every hold.

No video is in git.

## How to review it (for a fluent or Deaf signer)

1. Open `stills/alphabet_sheet.png`. Each tile is the avatar's right (dominant) hand, seen from the front as a viewer
   sees it. For each letter, say whether it reads at once, reads with effort, or is wrong. If it is wrong, say what is
   wrong: which finger, thumb position, palm direction or height.
2. Watch the three word videos (`words/*/render/avatar.mp4`). Say whether each word reads, whether the speed is
   comfortable, whether J and Z move correctly, and whether the double Z in JAZZ is marked as a double letter.
3. Look especially at the contrasts the avatar must keep apart: A, S, T, M, N and E (thumb placement); U, V and R
   (spread and crossing); G, H, P and Q (palm and pointing); I and J; K and P.
4. Write answers per letter. A fix is a change to that letter's numbers in `LETTERS`: the code and tests stay as
   they are.

## Known doubts, per letter

The same notes are in each letter's `doubt` field.

| Letter | Doubt |
|---|---|
| A | Thumb tip at the index's middle knuckle; some signers rest it lower. Barely visible from the front. **A/T confusion:** from the front the two differ only by where the thumb shows: outside the index for A, between index and middle for T. |
| B | Where the thumb tip lies on the palm (toward the ring finger's base here). |
| C | How open the C is (thumb-to-index gap about 4–5 cm). |
| D | Whether the ring and little fingers touch the thumb or only rest beside the middle finger. |
| E | Closed E (fingertips on the thumb) was chosen. The open E is also common. |
| F | How far the three straight fingers spread. |
| G | The thumb's last bone is within 5° of parallel to the index, about 2 cm above it; palm toward the signer or down. |
| H | Palm toward the signer or down: both are described. Toward the signer and a little down here. |
| I | Thumb across the fingers (as in S) was chosen. Some draw it beside the index. |
| J | Size and depth of the hook, and how far the palm turns (120° here). |
| K | Angle of the middle finger and where the thumb touches it. **K/R/U confusion:** all three raise the index and middle. K is told apart by the middle finger angled forward and the thumb visible between the two; R by the wrap; U by the straight fingers side by side. From the front, K's forward middle finger is foreshortened. |
| L | None known. |
| M, N | The rig's short fingers and long thumb hide the tucked thumb more than a real hand does. M and N look close to S from the front. |
| O | Roundness; palm to the side or forward. |
| P | How far the hand points down; the wrist is flexed about 42°. |
| Q | Palm toward the signer or down; the wrist is flexed about 75°, close to the declared limit. |
| R | The middle finger wraps over the back of the index, fingertips about 14 mm apart. The state has no finger roll, so the fingers cross without twisting. |
| S | None known, but it must stay distinct from A (thumb beside) and from T, M and N (thumb under). |
| T | The thumb tip shows in front of the knuckles, between the index and middle fingers. It is a narrow pale strip from the front, and a reader may still take T for A or S (see A). |
| U, V | U's fingers touch side by side; V spreads them (index +14°, middle −12°), so the fingertips are 2.7 times further apart than in U. |
| W, Y | None known. |
| X | Palm forward or to the side; thumb across or beside. |
| Z | Drawn as the signer would write it, so the viewer sees a mirror image. Some sources say the opposite. |

## General doubts

- **Hand proportions.** The MakeHuman hand has short fingers (index 2.5, 2.3 and 2.0 cm per bone) and a long thumb, so
  fists and tucked thumbs look less tight than on a person.
- **No finger roll.** Swing IK carries bone directions, not twist about the bone, so finger roll and the thumb's
  rotation in opposition are not controlled.
- **Speed is not validated.** 2.0–2.4 letters/s is Wheatland's "normal" style. Native signers spell at 5–8
  letters/s. Only Deaf readers can settle the rate.
- **The palm turns slightly toward the midline** (about 10°), and the wrist drifts 6 mm per letter toward the dominant
  side, capped at 4 cm. Double letters slide 3.5 cm outward with a 1.2 cm dip. All of these are declared choices.

## Week 2 needs

- **Instrument L1.** A letter recogniser trained on FSboard (CC BY 4.0) needs the owner's Kaggle sign-in. It would read
  these renders through MediaPipe and replace the copy test for authored letters.
- **A fluent or Deaf reviewer** for the 26 handshapes, the J and Z paths, double letters and the rate.
- **Internal checks with private data:**
  - classify the 26 poses with the existing ASLLVD centroids (`vocabulary_expansion.letter_centroids`);
  - measure forearm stability against ASLLRP `fs-` spans;
  - run MediaPipe Hands on the stills.
- **Wiring into a candidate.** Put `spelled_material` into an RC0 candidate's composition behind a flag, and render the
  smoke set: 10 names and 10 pseudo-words.
