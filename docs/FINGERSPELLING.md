# Fingerspelling: the authored manual alphabet

Status: week 1 of `docs/research/fingerspelling_plan.md` (Rank 1, keyframes), now at **v3** (see "v3" below). Built on
the Mac, no training, no GPU. **Not reviewed by a fluent or Deaf signer, v3 included. Nobody outside the project should
see it as ASL until that review is done.**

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

- `renders/fingerspelling-authored-v3/` holds the current spec (v3, below).
- `renders/fingerspelling-authored-v2/` holds v2, after the independent review's fixes. Its INDEX says
  `spec_version` `fingerspelling-authored-v1` (the string was not bumped); it is identified by spec SHA-256
  `bc32e25d…` and reproduced by `--spec v2`.
- `renders/fingerspelling-authored-v1/` holds the first spec and is kept unchanged.

Each prefix holds:

- `stills/`:
  - the 26 letters as static poses, rendered with `render_avatar.py`'s retarget, collision correction, skinning, EEVEE
    settings and camera at 1536 px;
  - hand close-ups in `crops/` and `alphabet_sheet.png`;
  - the motion filter is not run (26 unrelated poses, one per frame).
- `words/BOB`, `words/ZOE`, `words/JAZZ` (v3 adds `MARY`, `JOHN`, `TOM`, `ALEX`, `LIZZY` and the single letters `J`
  and `Z`):
  - each rendered by `render_avatar.py` itself, unchanged (filter, correction, verification, video);
  - `letters_strip.png` shows the hand at the middle of every hold;
  - v3: `movement_strip.png` shows J, Z and ZZ at six frames along the movement, in one fixed box per movement.
- v3 `stills/movement_sheet.png`: J, Z and ZZ at points along their paths (fixed box per unit). A still of J or Z at
  its start shows only I or a pointing hand; read J and Z from the videos and these sheets, never from the start
  still.

No video is in git.

## v3 (2026-12-27): re-check against written references

**Why.** An evaluation-only reader (OpenFS, `docs/third_party/OPENFS.md`) misread some v2 stills and words: Z (all
checkpoints), M (both Chicago checkpoints), J (a still of a movement letter), L as "ll", X as t, Q as g, T as s; ZOE and
JAZZ failed. **The reader was only a pointer to where to look.** No handshape was tuned to make a reader accept it.
Every v3 change below is justified by written descriptions of the manual alphabet, and only clear disagreements were
changed. **No reader was run on v3** (the later readings stay independent), and **no Deaf or fluent signer has
reviewed v3**. A different declared instrument and Deaf reviewers judge it later.

**Reproducibility.** `fingerspelling.use_spec("v2")` restores v2 exactly: `spec_sha256()` is `bc32e25d…` (the v2
INDEX), and the v2 alphabet and JAZZ states re-save byte-identical to the v2 renders' `state_sha256`. v3's own spec
SHA-256 is in its INDEX. `scripts/fingerspelling_render.py --spec v2|v3` renders either.

### References

Lifeprint's per-letter pages (`pages-signs/<letter>/<letter>.htm`) are images and video only; their text was not
usable, so Lifeprint is cited where it has text.

| Id | Source | URL |
|---|---|---|
| R1 | Helen Keller National Center, "ASL handshapes described" (text descriptions for DeafBlind learners) | https://www.helenkeller.org/asl-handshapes-described/ |
| R2 | Signing Savvy, "Signs that are close… but not the same: alphabet" | https://www.signingsavvy.com/article/366/Signs+That+Are+Close...+But+Not+the+Same+-+Alphabet |
| R3 | Signing Savvy, "Common fingerspelling mistakes new signers make" | https://www.signingsavvy.com/article/251/gift |
| R4 | Lifeprint (ASLU, B. Vicars), "Z" | https://www.lifeprint.com/asl101/pages-signs/z/z.htm |
| R5 | Lifeprint, "ZZ (the double letter z)" | https://www.lifeprint.com/asl101/pages-signs/z/zz.htm |
| R6 | Lifeprint, fingerspelling tips (J, P/Q wrist, palm, double letters) | https://www.lifeprint.com/asl101/fingerspelling/fingerspelling2.htm |
| R7 | Lifeprint, "Handshapes" (M, N, T as fluent signers form them) | https://www.lifeprint.com/asl101/pages-layout/handshapes.htm |
| R8 | Lifeprint, "M" | https://www.lifeprint.com/asl101/pages-signs/m/m.htm |
| R9 | Lifeprint, "Double letters in ASL fingerspelling" | https://www.lifeprint.com/asl101/topics/fingerspelling-double-letters.htm |
| R10 | Wikipedia, "American manual alphabet" | https://en.wikipedia.org/wiki/American_manual_alphabet |
| R11 | Ava, letter pages Z, J, Q, X | https://www.ava.me/asl/letter-z (and `letter-j`, `letter-q`, `letter-x`) |
| R12 | Start ASL, fingerspelling lesson | https://startasl.com/?p=127400 |
| R13 | asl.land, "Finger Spelling 101" chart | https://asl.land/deaf/fschart.php |

### Per letter

Severity: how far v2 was from the references, and how much a viewer is likely to be misled. "Rig" marks what the
MakeHuman hand (short fingers, long thumb, planar fingers with no roll) cannot show.

| Letter | What the references specify | What v2 did | Mismatch | Severity | v3 |
|---|---|---|---|---|---|
| **T** | Fist; the thumb **under the index finger**, its tip **protruding between index and middle** (R1); "T has it under the index finger" (R2); "thumb under only your first finger" (R12). | Thumb tip 41 mm in front of the palm plane: across the front of the index and middle, with the index's bent finger behind it. From the front that is S with the thumb higher. | Yes: the thumb lay over the index, not under it. | High | Index curled (MCP 55, PIP 100, DIP 30, 4° toward the thumb); thumb tip up out of the index–middle gap at the index's knuckle, level with the bent index (tip 28 mm in front of the palm plane; S's is 46). Rig: the index cannot roll over the thumb, so it curls beside it. |
| **M** | Thumb under index, middle and ring; tip **protrudes between ring and little** (R1); three fingers draped over the thumb (R8); fluent signers do not wrap as tightly as charts (R7, R3). | Tip under the fingers, 19 mm in front of the palm plane; only 2 of 9 points along the thumb's last bone visible from the front. | Yes: the tip did not protrude. | Moderate | Tip forward 7.8 mm to the folded fingers' front, between ring and little (`protrude:ring+pinky`). Fingers kept (looser draping collides on the rig). Rig: the finger gap is about 4 mm, so only a sliver shows. |
| **N** | As M with two fingers; tip between middle and ring (R1, R12). | As M. | Yes, as M. | Moderate | Tip forward 9.4 mm between middle and ring (`protrude:middle+ring`). |
| **X** | Index **base joint extended**, middle and end joints partly bent; other fingers and thumb in a fist (R1); fist, index hooked, palm to the side (R11). | Index MCP flexed 15°, PIP 95°, DIP 55°; palm three-quarter (31° toward the midline). | Yes for the base joint (small). Palm: references differ (R11 side; others silent). | Low–moderate | Index MCP 0°, PIP 90°, DIP 45°. Palm unchanged (doubt). |
| **Z** | Index traces a Z in the air (R4, R10, R2); as the signer would see it (R12: "the way you would see it"; R10: left-handed signing mirrors it, "therefore unreversed for the viewer"); fist, **index upright, palm out** (R11); "number 1 handshape" (R12). No source gives a size or speed. | 1-handshape tilted 41° toward the viewer (palm 41° down); signer's-view Z, 6 × 5.5 cm in 0.42 s. The path began 3.6 cm from where the letter formed, so the wrist jumped 3.6 cm in one frame at every Z. | Orientation: yes. Direction: no. Size and speed: no reference. Jump: a motion bug, not a reference matter. | Moderate (orientation); high (jump) | Upright, palm out (`forward`). The path now starts where the letter formed (`MOVEMENT_FROM_LETTER`). Size, speed and direction unchanged. |
| **ZZ** | A double Z is **one Z traced with a V, forward-2 or bent-V** handshape; "any other way it would actually be non-standard" (R5); "sign the motion for the letter Z with the 2 or V hand shape" (R13). | Two Zs with a slide and dip (JAZZ, PIZZA). | Yes. | High (JAZZ) | New unit `ZZ`: V handshape, palm out, one Z (`units("JAZZ") == ["J", "A", "ZZ"]`). The slot length still follows the written word length. |
| **J** | I handshape; the little finger traces a J (R10, R11, R12); turn the forearm, "as if screwing in a light bulb", not a big wrist twist; right-handers draw a normal J (R6). | I; the pinky goes down, then toward the midline and up; the forearm turns 120°, palm ends toward the signer. | No. | — | Unchanged. A still can only show its start (I); v3 adds movement stills and single-letter videos. |
| **L** | Index extended, other fingers curled, thumb extended outward, flat with the palm (R1). | Index straight; thumb 80° out, 5° off the palm plane. | No. A reader writing "ll" for a static clip is not a handshape matter. | — | Unchanged. |
| **Q** | G handshape turned down (R10, R2: "palm and fingers face down"); "palm facing the ground", index and thumb parallel (R11); index and thumb "pointing to the floor" (R12); "bend my wrist a small bit forward on p and q so that my palm is somewhat parallel to the ground" (R6). | Index 47° below horizontal, pointing forward and down; palm 53° from straight down (mostly toward the signer); wrist flexed about 75°. | Partial. With a straight index the references' "pointing to the floor" and "palm down" cannot both hold; v2 sits between them. The wrist bend is larger than R6's "small bit". | Moderate | **Unchanged** (no clear single target). For the reviewer: how far down Q points, and whether the arm (not the wrist) should carry it. |
| A, S, E | A: thumb against the side of the index (R1, R2). S: thumb pad across the front of index and middle (R1, R2). E: fingers bent, thumb across under the tips (R1; closed E, R3). | As described. | No. | — | Unchanged. |
| G, H, K, P | G/H palm toward the body, pointing to the side (R3, R2); K palm out, P the same shape with the wrist dropped (R2, R3). | As described. | No. | — | Unchanged. |
| C, O | Signing Savvy: face forward, "not angled as in many books" (R3). Lifeprint: palm "at 10 o'clock" for C, D, K (R6). | Palm 61° toward the midline (Lifeprint's 10 o'clock). | References differ. | Low | Unchanged (doubt). |

### Presentation, measured on v3

- **Location.** The wrist is 26 cm in front of the right shoulder joint and 5 cm below it, so the hand sits in front of
  the shoulder. R10: "just below the dominant shoulder". R3: "right of center of the chest, about 6–8 inches from the
  body". Ours matches R10 and is a little more lateral than R3. Unchanged.
- **Camera and hand size.** `render_avatar.py`'s fixed full-body camera is project-wide. In the 768² word videos the
  hand is about 70 px tall (about 9% of the frame), far smaller than in phone-selfie data such as FSboard. This matters
  to any reader built on hand crops. Not changed here; the stills use 1536 px and close-ups.
- **Occlusion.** Nothing covers the spelling hand. The non-dominant hand rests at belly height (`LEFT_REST`), out of
  the path. The OpenFS first look found that dropping it changed nothing.
- **Palm toward the viewer.** The forward letters face the viewer, turned 10° toward the midline (R6: "pointing your
  palm at the person you are spelling to is clear"). Q's wrist flexion (about 75°) and P's (about 42°) are larger than
  R6's "small bit"; reported above.
- **Rate.** 2.0–2.5 letters/s for words without J or Z (Wheatland's "normal" table); ZOE 1.6 and JAZZ 1.9 (v2: 1.35)
  with their movements. This is slow against fluent spelling: 5–8 letters/s
  (Quinto-Pozos, as cited by Wheatland et al.), and R6's example of 0.3 s per letter (3.3/s). Unchanged on purpose:
  only Deaf readers can settle the rate (meaning-pack rule §1.5).
- **J and Z paths.** J: 0.30 s; 3.5 cm down, 3.8 cm across, forearm turned 120°. Z: 0.42 s; 6 × 5.5 cm; each stroke
  0.14 s with a stop at the corners; the wrist peaks at about 42 mm per frame (1 m/s). No written source gives a size
  or speed, so these are unchanged and flagged for the reviewer. Z is drawn small relative to the full-body frame.
- **The Z jump (fixed).** v2's Z path started 3.6 cm from the letter's position, so the wrist jumped 3.6 cm between
  two frames at the start of every Z (ZOE frames 11–12). In v3 every movement starts where its letter formed (a test).
- **Stills of J and Z.** A start still is I or a pointing hand by necessity. v3 adds `stills/movement_sheet.png`, word
  movement strips and single-letter J and Z videos.
- **Double letters.** These are unchanged: a 3.5 cm outward slide with a 1.2 cm dip. R6 gives "about two inches", R9
  "about one letter-width (1–2 cm)" and a 2 cm bounce. R13 says fist letters (M, N, S, T) are usually repeated or
  bounced rather than slid; R9 warns that "most of the time is not always". This is low severity and left for the
  reviewer.

### Transitions after v3

- Over all 650 letter pairs, 188 still graze the self-intersection proxy (v2: 189). The median depth is 2.8 mm (v2:
  2.4) and the maximum 7.3 mm (v2: 6.8).
- SMITH's core grazes on 18% of frames (v2: 10%), because I→T now grazes 3.2 mm, as S→M and M→I already did. The
  test ceiling for SMITH was raised from 0.15 to 0.20, with this reason.
- BOB, ZOE and BOOK stay clear.

### v3 renders

- **R2 location:** `renders/fingerspelling-authored-v3/`. It holds 844 files (703 MB), with an `INDEX.json`, and every
  object was re-read with no mismatch.
- **Spec and code:** `spec_version` is `fingerspelling-authored-v3` and `spec_sha256` is `c56bebb7…`. The code is commit
  `573554e`, clean.
- **Stills:** the 26 letters and the movement sheet.
- **Words:** BOB, ZOE, JAZZ, MARY, JOHN, TOM, ALEX and LIZZY, plus single-letter J and Z. Every one passed
  `render_avatar.py`'s acceptance, and every re-render was deterministic.
- **Core collision rates:**
  - BOB, ZOE and Z: 0;
  - J: 0;
  - JAZZ: 0.02;
  - JOHN: 0.04;
  - MARY: 0.05;
  - TOM: 0.06;
  - LIZZY: 0.06;
  - ALEX: 0.07.

No reader (OpenFS or any other) was run on these renders.

### Tests added in v3 (`tests/test_fingerspelling.py`)

- **v2 reproducible:** the spec SHA, the v2 letters and the restored state after `use_spec`.
- **Double Z:** one V-traced Z; slot length from the written word length.
- **Movement stills:** they lie on the path.
- **No jump into a movement:** the wrist is continuous at every movement start. v2's jump is kept under `use_spec("v2")`.
- **Thumb seen from the front** (rig capsules): S across the front; A beside the index; T's whole last bone in the
  index–middle slot; M's and N's tips showing, the bone behind them covered.
- **Confusable groups measured on the rig** (world frame, one wrist):
  - M, N, S, T, A and E: thumb tips at least 15 mm apart;
  - U, V, R and K: at least 20 mm apart at some point;
  - G, Q, H and P: at least 9 cm apart.
- **Per-frame joint limits:** the existing every-frame test now also covers LIZZY and XTMNZZJ.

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
| M, N | v3: the thumb tip is brought forward to protrude between ring and little (M) or middle and ring (N). The rig's finger gap is about 4 mm, so only a sliver shows; M and N stay close to S from the front. The fingers keep the charts' tight fold; fluent signers drape them more loosely (Lifeprint, Signing Savvy). |
| O | Roundness; palm to the side or forward. |
| P | How far the hand points down; the wrist is flexed about 42°. |
| Q | Palm toward the signer or down; the wrist is flexed about 75°, close to the declared limit. |
| R | The middle finger wraps over the back of the index, fingertips about 14 mm apart. The state has no finger roll, so the fingers cross without twisting. |
| S | None known, but it must stay distinct from A (thumb beside) and from T, M and N (thumb under). |
| T | v3: the thumb tip comes up out of the gap between index and middle, at the curled index's knuckle and level with it; the thumb no longer lies across the front (that was S-like in v2). The index cannot roll over the thumb on this rig, so it curls beside it. |
| U, V | U's fingers touch side by side; V spreads them (index +14°, middle −12°), so the fingertips are 2.7 times further apart than in U. |
| W, Y | None known. |
| X | v3: the index's base joint is straight. Palm forward or to the side (three-quarter here); thumb across or beside. |
| Z | Drawn as the signer would write it, so the viewer sees a mirror image (Start ASL, Wikipedia). v3: upright, palm out; the path starts where the letter formed. Size (6 × 5.5 cm) and speed (0.42 s) have no written reference. |
| ZZ | v3: one Z traced with V (Lifeprint ZZ). Lifeprint also allows forward-2 and bent-V; which one reads best is for the reviewer. |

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
