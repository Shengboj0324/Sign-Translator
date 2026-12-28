# Instrument L1 v3-R: the frozen v3 reader as a grader of selfie-framed avatar renders (rule draft)

**Status: DRAFT, NOT DECLARABLE for authored letters** (2026-12-28).
- **The confirmatory read** (`reports/fingerspelling_v3r_confirm.md`, pre-registered at 62344ea) left **6** graded
  letters: **B F H I T W**. Its stop condition is fewer than 8.
- **Per the stop rule,** v3-R is not declared for authored letters, and the work stops here.
- Written 2026-12-27.
- **Basis:** `reports/fingerspelling_l1_v3_silence_diagnosis.md` and the coordinator's decision (same day) to grade
  through a phone-selfie camera.
- **No retraining:** v3-R is v3's checkpoint, unchanged.

**Headline.** The render-transfer gate passed on its **second attempt**.
- **rt-v1** (any spelling-hand presence ≥ 0.5) failed RT-gap: upper bound 0.1526 against 0.15.
- **rt-v2** passed after the source population was **restricted** to well-tracked clips (presence ≥ 85%). That choice
  was made on diagnostic persons only.
- **At a two-attempt level** (Bonferroni, the 98.75% bootstrap bound), rt-v2's gap upper bound is **0.138**: still
  within 0.15. Information only; the declared bound stays 0.15 at 97.5%.
- **GI-R FAILED its pre-registered gap bound** (upper bound 0.230 against 0.15; no bound moved).
  - The render path loses real D, E, O and R.
  - These four are **excluded**.
- **GI-R2** (fresh persons) settled the letters with few GI-R crops. By its pre-registered rule, J, K, M, P, Q, U and X
  are also **NO GRADE**.
- **v3-R grades 15 letters: A B C F G H I L N S T V W Y Z** (§0, §2.2b).
- **smoothness-v1 FAILED** (§2.2b), and the reason is understood: its smoothing width was about one letter at 2.7
  letters/s.
- **smoothness-v2 passed** (gap upper bound 0.046 against 0.10), but its sigma rule gave 0, so it tested stretching
  only (§2.2b).
- **The frozen-hold control passed** (gap upper bound 0.036 against 0.10; 1.7% empty). It tested perfectly still
  authored-length holds.
- **Declaration waits on independent re-review.**

**Declaration.** The rule is declared by:
1. changing the status line to `Status: DECLARED <date -u>`;
2. filling the code pin below with `python scripts/fingerspelling_v3r_grade.py code-digest`.

The `grade` command refuses unless:
- the rule is declared and its SHA equals `--declared-sha`;
- the code digest equals the pin;
- the camera, Blender version and EEVEE settings equal their pins below;
- the v3 checkpoint's SHA equals its pin.

Code digest: `<filled at declaration>` (draft value 2026-12-28: `095cb7953e1b351e1dfa5298d74b757e19740c81b0829ccad35f838c486ba66e`)

Render pins (checked by `grade`):
- camera_sha256: `c4743e429f2dc0b19d63f4f233011c3c6475c059fab3cbd94b826914a62af285`
- blender_version: `Blender 5.3.0 | build hash: 02f0899d78e3`
- eevee_settings_sha256: `73d60a3169d87228a11c0547fa6713aab450258319d110536b9a60836f6cc3d4`

## 0. Scope: what v3-R grades, and what it cannot

**v3-R grades one thing:** authored fingerspelling of the avatar, **rendered through the phone-selfie grading camera**
(`reports/fingerspelling_selfie_camera.json`), re-extracted with the clean extractor, and read whole as a known span.

**What a v3-R grade says:** a reader trained on real phone-selfie signers reads these letters off the avatar's hand,
filmed the way those signers were filmed.

**Letters graded: 15. These are A B C F G H I L N S T V W Y Z.** The list is final, written in
`reports/fingerspelling_v3r_graded_letters.json` before any authored render was read.
- **D, E, O and R:** "NO GRADE (render path, GI-R)".
  - GI-R showed that the render path loses them on real hands. It failed its gap bound, and a caveat is not enough.
  - This list was fixed from GI-R alone.
- **J, K, M, P, Q, U and X:** "NO GRADE (render-path evidence insufficient)".
  - Their pooled GI-R + GI-R2 render accuracy was below 0.70, or they had fewer than 8 crops (§2.2b).
- **Report-only:**
  - all 11 ungraded letters;
  - every word containing one of them;
  - every control whose verdict needs one of them to read as itself.
- **Still graded:** controls that another pose must **not** read as them.

**What it cannot claim:**
- **It cannot grade full-body or studio-framed renders.**
  - v3 read **0 of 93** cross-domain citation letters (GX).
  - It was silent on FLEURS and 2M-Flores, and read G5 at CER 0.71.
  - The diagnosis traces this to a capture-domain shortcut, and the full-body renders have GX's landmark profile.
- **It says nothing about understanding inside running signing,** natural-speed spelling, or other signers' framing.
  Those stay with the human raters.
- **The grading camera is not how a viewer sees the avatar.** A pass means the handshapes read under the reader's own
  capture conditions. It does not mean they read in the product's full-body view.

## 1. Pins (filled at declaration)

| What | Pin |
|---|---|
| Reader | `training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt`, SHA-256 `6ff25828430c2ed9b0162fbaeee4127f9c063406eda2455631b38a1d69b3bd84` (v3 declared at d7e6e41; rule SHA `30012020…`; code digest `87044e09…`) |
| Grading camera | `reports/fingerspelling_selfie_camera.json`; the camera object's SHA-256 is `c4743e42…` (`fingerspelling_v3r_grade.camera_sha256`): 720×1280 portrait, perspective with a 50.3° horizontal field of view, 5.3 dm from the face, the spelling hand where FSboard's right-hand training clips have it (centroid at 0.32, 0.62 of the frame), face width 0.242 of the frame width |
| Render path | `scripts/render_avatar.py` (fill, filter, retarget, collision correction; EEVEE), with the camera entry `camera.selfie`. Bundles without the entry render exactly as before (tested) |
| Extractor | `scripts/legacy_holistic_v3.py`, clean (no colour swap), rotation auto, 30 fps |
| Features and reading | v2's features with the 12 Hz low-pass; greedy CTC read of the whole span (`fingerspelling_l1_v3.read_features`) |

## 2. Gates

### 2.1 Fresh: the render-transfer gate (RT)

The thresholds were committed before any gate clip was rendered: `reports/fingerspelling_render_transfer_gate.md`,
commit 50f3fb4. The camera was fixed on 8 separate calibration clips before the gate render (commit e372bea).

**Clips:** 200 Route A training clips from 44 persons, chosen by a fixed hash rule.

**Path for each clip:**
1. Its real spelling hand drives the avatar's right hand on the authored spelling placement.
2. The production render path renders it through the grading camera.
3. The clean extractor re-extracts it.
4. Frozen v3 reads it.

**Three readings** separate the losses:
- **L0:** the source landmarks;
- **L1:** the rig's projected hand joints (retargeting loss);
- **L2:** the render (render and extraction loss).

| Code | Measure | Bound | Result |
|---|---|---|---|
| RT-n | clips read | ≥ 180 of 200 | **200 of 200: pass** |
| RT-abs | L2 CER, 97.5% upper bound of a bootstrap over persons | ≤ 0.25 | **0.111 (upper bound 0.154): pass** |
| RT-gap | paired L2 − L0, 97.5% upper bound | ≤ 0.15 | **0.111 (upper bound 0.1526): FAIL by 0.003** |
| RT-silence | empty L2 readings | ≤ 5% | **1%: pass** |

**RT read** (`reports/fingerspelling_render_transfer_result.json`; 2026-12-28 00:06 UTC, once, with the committed
thresholds):
- **v3: RT fails on the gap** (RT-gap upper bound 0.1526 against 0.15). The other three RT gates pass.
- **The loss is retargeting, not reading:**

  | Reading | v3 CER | Upper bound of the gap to L0 |
  |---|---|---|
  | L0, source | 0.0006 | — |
  | L1, rig oracle | 0.098 | 0.135 |
  | L2, render | 0.111 | 0.153 |

  The render and extraction add only 0.013 on top of the rig oracle.
- **The per-joint hand-shape error** is the same against the oracle and against the render: 0.215 and 0.214 hand
  units.
- **v2, report:** L1 0.072, L2 0.078.

**Consequence: v3-R was not declarable on the rt-v1 result.** The thresholds are not moved after the read. Remedies,
each needing a **fresh RT draw** (a new salt), because these 200 clips have now been read:
- reduce the retargeting loss: the 40% interpolated source frames, rig finger limits, hand proportions;
- or redefine RT so that it isolates the reader on the render, for example by a rig-oracle-to-render gap only.

Either is the coordinator's decision.

**rt-v2 read** (`reports/fingerspelling_render_transfer_result_v2.json`; R2
`training-runs/fingerspelling-l1-v3/render-transfer/rt-v2/result.json`, SHA-256 `643bbd18…`; 2026-12-28 04:31 UTC,
once):

| Code | Result | Bound | Verdict |
|---|---|---|---|
| RT-n | 200 of 200 read, 0 failed | ≥ 180 | pass |
| RT-abs | render CER 0.099, upper bound 0.146 | ≤ 0.25 | pass |
| RT-gap | gap 0.090, upper bound 0.130 | ≤ 0.15 | **pass** |
| RT-silence | 1% | ≤ 5% | pass |

**All four RT gates pass on rt-v2:**
- **Clips:** 200, from 28 persons.
- **The three readings:**
  - L0 (source) 0.009;
  - L1 (rig oracle) 0.095;
  - L2 (render) 0.099.
- **The render and extraction add 0.004** over the rig oracle. The loss is still the avatar's hand transfer (proportions
  and IK), not the reader.
- **Hand-shape error:** 0.200 against the render and 0.201 against the oracle, in hand units.
- **v2, report:** L2 0.076, gap upper bound 0.101.

**rt-v1's failure stays disclosed alongside.**

**rt-v2: a fresh draw, thresholds byte-identical** (`GATE` is the same line at 50f3fb4 and at HEAD;
`reports/fingerspelling_render_transfer_gate_v2.md`, commit be608b2).
- **Scope choice, disclosed:** rt-v2 draws only source clips whose spelling hand is present on at least 85% of frames.
  - The gate therefore measures **reader transfer on well-tracked sources**. It no longer charges the source's
    tracking gaps to the reader. Those gaps are the swapped capture style's missing frames, which must be invented
    before the avatar can show them, and graded renders have none.
  - **The choice was made on the 14 diagnostic persons only** (`reports/fingerspelling_render_transfer_diag.json`). They
    are disjoint from rt-v1's 44 persons and from rt-v2's 28.
  - No rt-v2 clip informed it.

### 2.2 Carried over from v3's declared read

The source is `validation.json` SHA-256 `df36f7c0…`. Each gate passed there. They are recorded, **not re-read**.

| Gate | Result |
|---|---|
| G1 (in-domain, letters only) | person-level t upper bound 0.201 (mean 0.151) |
| G2 | 24 letters graded |
| G0 (extractor transfer, clean FSboard video) | ours 0.037 vs the competition copy 0.101 |
| G3a, G3a′, G3c, G3e | passed as recorded |
| G3b′ held letters | correct share 0.886; 0.99 letters per clip |
| G3f, G3g′ | passed as recorded |
| G4, G4b | passed as recorded |
| GI (isolated in-domain letters) | 0.894 accuracy; person lower bound ≥ 0.80 |
| GF-rest, GF-lex, GF-lex-visible, style pair | false alarms of 0.005 or fewer letters per item |

### 2.2b Supplementary reads on the rt-v2 material

The bounds were pre-registered in `reports/fingerspelling_v3r_supplementary.md` (2badfac) before either read, and each
read ran once.

**GI-R: isolated letters cut from the rt-v2 renders.** Result: `reports/fingerspelling_v3r_gi_r.json` (2035c4b).

| Measure | Result | Bound | Verdict |
|---|---|---|---|
| crops read | 197 (28 persons; 3 skipped as v2 misreads) | ≥ 150 | pass |
| render-crop accuracy, person-t lower bound | 0.746 (mean 0.812) | ≥ 0.70 | pass |
| paired gap (source crops 0.975 − render crops 0.812) | 0.162, upper bound 0.230 | ≤ 0.15 | **FAIL** |

**Where the render loses letters** (diagnostic, `reports/fingerspelling_v3r_gi_r_rows.json`): 35 letters read on the
source but not on the render.
- **E:** 9 of 18 lost, read as N, O or M.
- **R:** 5 of 13 lost; 4 read as U, so the crossed fingers do not survive the rig.
- **O:** 4 of 9 lost.
- **D:** 4 of 6 lost.
- **The rest:** one or two each.

**Consequence: GI-R FAILED; no bound moved.** D, E, O and R are **excluded** from graded verdicts (the reviewer's
decision; §0). A NOT READABLE verdict on them could not be pinned on the authored handshape.

**GI-R per letter for the 22 letters kept after GI-R:** `reports/fingerspelling_v3r_gi_r_kept_letters.json`. Small counts are
part of the record.

| Letter | Crops | Source correct | Render correct | Render accuracy |
|---|---|---|---|---|
| A | 15 | 14 | 15 | 1.00 |
| B | 7 | 6 | 6 | 0.86 |
| C | 11 | 11 | 9 | 0.82 |
| F | 3 | 3 | 3 | 1.00 |
| G | 7 | 7 | 7 | 1.00 |
| H | 4 | 4 | 3 | 0.75 |
| I | 9 | 8 | 7 | 0.78 |
| J | 2 | 2 | 2 | 1.00 |
| K | 3 | 3 | 2 | 0.67 |
| L | 13 | 13 | 13 | 1.00 |
| M | 7 | 7 | 6 | 0.86 |
| N | 13 | 13 | 12 | 0.92 |
| P | 5 | 5 | 4 | 0.80 |
| Q | 0 | 0 | 0 | — |
| S | 14 | 14 | 12 | 0.86 |
| T | 16 | 16 | 15 | 0.94 |
| U | 3 | 2 | 3 | 1.00 |
| V | 2 | 2 | 2 | 1.00 |
| W | 7 | 7 | 7 | 1.00 |
| X | 2 | 2 | 0 | 0.00 |
| Y | 5 | 4 | 5 | 1.00 |
| Z | 3 | 3 | 3 | 1.00 |
| **22 kept, pooled** | 151 | 146 | 136 | 0.901 |

**GI-R2: fresh crops for the low-evidence letters.**
- **Pre-registration:** `reports/fingerspelling_v3r_gaps.md` (1393025). Selection 0da34de; result
  `reports/fingerspelling_v3r_gi_r2.json` (eead860), write-once in R2.
- **Targets:** the 15 kept letters with fewer than 8 GI-R crops.
- **Persons:** the 8 Route A train persons never used in v3-R (of 94). They had 70 eligible clips containing a target
  letter.
- **Crops:** 158, made exactly as in GI-R (2 skipped for a missing hand).
- **Rule:** a letter is graded if its pooled render accuracy is at least 0.70 on at least 8 crops.

| Letter | GI-R crops (render correct) | GI-R2 crops (source / render correct) | Pooled render accuracy | Verdict |
|---|---|---|---|---|
| A | 15 (15) | not targeted | 1.00 on 15 | graded |
| B | 7 (6) | 12 (11 / 11) | 0.89 on 19 | graded |
| C | 11 (9) | not targeted | 0.82 on 11 | graded |
| F | 3 (3) | 12 (11 / 11) | 0.93 on 15 | graded |
| G | 7 (7) | 7 (6 / 6) | 0.93 on 14 | graded |
| H | 4 (3) | 12 (9 / 9) | 0.75 on 16 | graded |
| I | 9 (7) | not targeted | 0.78 on 9 | graded |
| J | 2 (2) | 7 (6 / 4) | 0.67 on 9 | NO GRADE |
| K | 3 (2) | 18 (14 / 8) | 0.48 on 21 | NO GRADE |
| L | 13 (13) | not targeted | 1.00 on 13 | graded |
| M | 7 (6) | 22 (19 / 13) | 0.66 on 29 | NO GRADE |
| N | 13 (12) | not targeted | 0.92 on 13 | graded |
| P | 5 (4) | 9 (4 / 2) | 0.43 on 14 | NO GRADE |
| Q | 0 (0) | 0 (0 / 0) | — | NO GRADE |
| S | 14 (12) | not targeted | 0.86 on 14 | graded |
| T | 16 (15) | not targeted | 0.94 on 16 | graded |
| U | 3 (3) | 13 (10 / 6) | 0.56 on 16 | NO GRADE |
| V | 2 (2) | 8 (5 / 6) | 0.80 on 10 | graded |
| W | 7 (7) | 10 (10 / 9) | 0.94 on 17 | graded |
| X | 2 (0) | 3 (3 / 0) | 0.00 on 5 | NO GRADE |
| Y | 5 (5) | 20 (19 / 15) | 0.80 on 25 | graded |
| Z | 3 (3) | 5 (4 / 4) | 0.88 on 8 | graded |

**Reading the table:**
- **Q and X cannot reach 8 crops.** The data hold no fresh Q at all and only 3 fresh X. Separately, X read 0 of 5 on the
  render.
- **K, M, P and U** read worse on the render than on the source, the way D, E, O and R did.
- **P** also reads poorly on the fresh persons' **source** crops (4 of 9). Its NO GRADE is partly the reader on these
  persons, not only the render path. The rule uses render accuracy as registered.
- **V** rests on 2 persons, and **Z** on 2 persons with 8 crops: graded by the rule on thin person coverage.

**Smoothness control: FAIL.** The sigma was fixed by its rule at a476122: 5.0 frames, matching the authored per-frame
shape-step of 0.022. Result: `reports/fingerspelling_v3r_smoothness.json`.

| Measure | Result | Bound | Verdict |
|---|---|---|---|
| paired gap (smoothed render CER 0.504 − rt-v2 render CER 0.100), 60 clips, 19 persons | 0.404, upper bound 0.483 | ≤ 0.10 | **FAIL** |
| empty smoothed readings | 5.0% | ≤ 5% | pass |

**Diagnostic** (`reports/fingerspelling_v3r_smoothness_diag.json`; not a gate, and no bound moved): the same 60
clips' source landmarks were smoothed with no render.

| Source smoothing | CER |
|---|---|
| sigma 0 | 0.009 |
| sigma 1 | 0.009 |
| sigma 2 | 0.020 |
| sigma 5 | **0.298** |

- **The smoothing alone causes most of the failure.** The clips run at a median of 2.7 letters per second. A sigma of 5
  frames is about one letter period wide, so it blurs neighbouring letters together.
- **The sigma rule picked that width because authored spelling is slower.** Authored letters last 0.41–0.54 s with
  exact holds, so the rule matched a per-frame step that is low partly for that reason. The control therefore mixed
  smoothness with blurring of content.
- **What the control does and does not show:**
  - The reader is **not shown** to read smooth hand motion. That stays **open**.
  - The reader **is** robust to smoothing up to sigma 2 on source landmarks.
  - smoothness-v2 (below) separates the two.

**Smoothness control v2: PASS, but it tested stretching only.**
- **Pre-registered** in `reports/fingerspelling_v3r_smoothness_v2.md` (694aa07). The sigma was fixed by its rule before
  any render (8dd6a5e). The result is `reports/fingerspelling_v3r_smoothness_v2.json`, also write-once in R2.
- **Sources:** each clip's v2-aligned spelled span was stretched to the authored rate, 2.18 letters/s. The sources ran at
  a median 3.61 letters/s, so the median stretch was 1.65 (range 1.04–4.0).
- **The sigma rule gave 0.** The stretched sources' median jerk ratio (1.24) is already below the authored 1.54: authored
  transitions are sharper than real ones. So arm B is arm A, and nothing was smoothed.
- **Run log:** the first run crashed on a path bug after all 60 renders and before the model read any feature. The read
  was resumed once with the renders reused (fix: a4b2ce3).

| Measure | Result | Bound | Verdict |
|---|---|---|---|
| B (= A, stretched) render CER − rt-v2 render CER, 60 clips, 19 persons | 0.029, upper bound 0.046 (0.048 at the two-attempt level) | ≤ 0.10 | pass |
| empty readings of B | 0% | ≤ 5% | pass |

**Information:**
- stretched render CER 0.128 against 0.100;
- rig oracle 0.120;
- B − A is 0 by construction.

**What stays untested:** the one smoothness difference the statistics do find is **stillness during holds**.
- Authored holds are perfectly still: hold step 0.000, against 0.077 for the sources.
- No Gaussian width reproduces that: sigma 8 only reaches 0.042.
- **The frozen-hold control below closes this.**

**Frozen-hold control: PASS.**
- **Pre-registration:** `reports/fingerspelling_v3r_gaps.md` (1393025). Result `reports/fingerspelling_v3r_frozen_hold.json`,
  write-once in R2.
- **Sources:** the 60 smoothness-v2 stretched sources.
- **Freezing:** each letter's v2-aligned hold became its middle frame, held exactly still for the authored hold
  duration (0.09 s, plus 0.10 for a word's first letter, plus 0.20 for its last). J and Z were not frozen. The median
  was 14 holds per clip.
- **Comparison:** paired against the same clips' stretched, unfrozen readings.

| Measure | Result | Bound | Verdict |
|---|---|---|---|
| frozen CER 0.154 − unfrozen CER 0.128, 60 clips, 19 persons | 0.025, upper bound 0.036 | ≤ 0.10 | pass |
| empty frozen readings | 1.7% | ≤ 5% | pass |

### 2.2c Confirmatory read on rt-v1's renders: fewer than 8 letters remain, so the work stops

- **Pre-registration:** `reports/fingerspelling_v3r_confirm.md` (62344ea). Result `reports/fingerspelling_v3r_confirm.json`,
  write-once in R2.
- **Material:** every letter token of the 200 rt-v1 gate renders, from 44 persons never crop-read. Nothing new was
  rendered.
- **Crops:** 3,230. 1,515 were skipped because the source window had the hand on fewer than 85% of frames, and 7 for a
  missing hand.
- **Accuracy:** source crops read 0.916, render crops 0.739.
- **Rule:** at least 8 crops, accuracy at least 0.70, Wilson lower bound at least 0.60, and precision at least 0.80
  over all crops.

| Letter | Crops | Persons | Render accuracy | Wilson lower | Precision (labelled) | Most often emitted for | Verdict |
|---|---|---|---|---|---|---|---|
| A | 247 | 38 | 0.91 | 0.86 | 0.78 (289) | S×38, E×6, T×6 | NO GRADE |
| B | 47 | 19 | 0.83 | 0.70 | 0.95 (41) | C×1, R×1 | stays graded |
| C | 91 | 28 | 0.74 | 0.64 | 0.79 (85) | E×10, R×3, B×1 | NO GRADE |
| F | 82 | 35 | 0.98 | 0.92 | 0.91 (88) | N×3, E×2, O×2 | stays graded |
| G | 75 | 26 | 0.89 | 0.80 | 0.74 (90) | L×5, D×4, N×2 | NO GRADE |
| H | 121 | 31 | 0.88 | 0.81 | 0.86 (123) | R×5, T×3, E×2 | stays graded |
| I | 259 | 41 | 0.85 | 0.80 | 0.87 (253) | Y×16, O×5, A×2 | stays graded |
| L | 145 | 36 | 0.85 | 0.78 | 0.75 (163) | D×32, K×2, O×2 | NO GRADE |
| N | 191 | 40 | 0.86 | 0.80 | 0.57 (289) | E×45, M×27, O×15 | NO GRADE |
| S | 221 | 39 | 0.67 | 0.60 | 0.96 (153) | E×3, A×1, I×1 | NO GRADE |
| T | 273 | 41 | 0.86 | 0.81 | 0.87 (270) | I×6, D×5, N×5 | stays graded |
| V | 39 | 21 | 0.87 | 0.73 | 0.76 (45) | E×3, U×3, W×3 | NO GRADE |
| W | 53 | 26 | 0.79 | 0.67 | 0.95 (44) | C×1, T×1 | stays graded |
| Y | 81 | 30 | 0.70 | 0.60 | 0.78 (73) | I×11, A×2, J×1 | NO GRADE |
| Z | 2 | 2 | 1.00 | 0.34 | 0.13 (15) | D×8, X×3, T×2 | NO GRADE |

**Why the letters fail:** most fail on **specificity**. The render path turns other letters into them:
- N for E (45), M (27) and O (15);
- A for S (38);
- L for D (32);
- I and Y for each other;
- G for L and D;
- Z for D.

S fails on accuracy, because it reads as A. The GI-R and GI-R2 subset was chosen on the failed gate's own data, and on
fresh crops it does not hold up.

### 2.3 Failed and out of scope (disclosed)

| Set | v3 result | Why it is out of v3-R's scope |
|---|---|---|
| GX: ASLLVD and WLASL citation letters (full-body studio) | 0 of 93; every reading empty | Full-body studio capture: the scope excludes it |
| FLEURS (studio interpreters), 2M-Flores | silent (term CER 0.98 and 0.99; no emissions) | Studio capture and running signing |
| G5 (ASLLRP spans) | CER 0.71 | Studio capture at about 10 letters/s |

## 3. Grading procedure (pre-registered: `reports/fingerspelling_v3r_grading_spec.json`, SHA-256 `1834a7df…`, spec version 3, inside the code digest)

**Command:** `scripts/fingerspelling_v3r_grade.py grade --phase dev|final --declared-sha SHA`.

**Items** (81):
- the 26 letters, each its own word: lead-in, hold, return. 15 are graded; the other 11 are report-only (§0).
- 46 words:
  - **The first 24** were registered in version 1: MAN, NAME, SEAT, TASTE, EAST, RIVER, SURE, VERY, KEVIN, QUEEN,
    GIG, HUGH, PACK, PUNK, JAZZ, JOHN, ZOE, JUMP, ZIP, LIZZY, BOB, MARY, TOM, ALEX.
  - **12 were added with the exclusion,** before any authored read, so that the graded words still cover the kept
    confusable sets M/N, A/S/T, U/V, K/V, H/U, G/Q and J/Z: SAM, STAN, MATT, NINA, IVAN, KATY, HULK, QUIZ, JILL, LUCY,
    PAUL, ANITA.
  - **10 were added with GI-R2's final list** (spec version 3, before any authored read). They use graded letters
    only: BILLY, CHAN, SALLY, FAITH, STACY, LISA, SHAWN, ZACH, WILLY, VIC.
  - **Graded:** the 16 words made only of graded letters: GIG, LIZZY, STAN, NINA, IVAN, ANITA, BILLY, CHAN, SALLY,
    FAITH, STACY, LISA, SHAWN, ZACH, WILLY, VIC.
  - **Report-only:** the other 30.
- discrimination controls (below).

**Render variants:** k = 5 per item and phase. Each variant draws:
- the letter-slot time scale, 0.9–1.25;
- the lead-in and return length, 0.30–0.50 s;
- a camera offset of ±0.06 dm sideways and vertically, and ±0.2 dm in distance (calibration rendered 4.1–5.3 dm).

The values are written in the spec.
- **DEV** (seed 20261228) is for development and is repeatable: each run writes a new timestamped result.
- **FINAL** (seed 20261229) is a separate variant set, read **once** per authored-alphabet version:
  - a once-only marker `…/grades/<alphabet spec>/final/started.json` is written **before any FINAL render**;
  - the result is write-once.

**Verdicts, applied mechanically by `verdicts()`:**
- **Letter:**
  - **READABLE** when at least 4 of 5 readings are exactly that one letter;
  - **NO GRADE (out of domain)** when more than 1 of 5 readings is empty;
  - **NOT READABLE** otherwise.
  - An empty reading is never counted as a handshape failure.
- **Words:**
  - the exact-match share and CER;
  - the corpus CER with a 97.5% bound from a bootstrap over variants;
  - empty readings are excluded as no-grade.
- **Ungraded letters:** D, E, O and R get "NO GRADE (render path, GI-R)". J, K, M, P, Q, U and X get "NO GRADE
  (render-path evidence insufficient)". What the rule would have said is reported only.
- **Void:** the whole grade is void when empty readings exceed **10%**, either of the graded letter and word readings
  or of all letter and word readings.

**Discrimination controls (pre-registered bounds):**
- **Near-miss:** for each pair (M/N, A/S, A/T, A/E, S/T, S/E, T/E, U/V, U/R, V/R, K/V, G/Q, H/U, P/K), in both
  directions, X's render may read exactly as Y on at most 1 of 5.
  - A direction is **report-only when X is ungraded** (for example R→U, M→N): X's render would first have to read as
    itself.
  - Directions **into** an ungraded letter stay graded (for example V→R, N→M, A→E).
- **Ungraded false alarms:** a graded letter's render may read as any ungraded letter on at most 1 of 5.
- **Orientation flips** (H as U, U as H, P as K, K as P, G as Q, Q as G): the letter's handshape in the other
  letter's orientation may read as the handshape's letter on at most 1 of 5.
- **Frozen J and Z** (the handshape without its stroke): may read as J or Z on at most 1 of 5.
- **Lead-in and return only** (the rest handshape at the spelling placement): silent on at least 4 of 5.
- **Precision:** per graded emitted letter, over the 15 graded letters' items, at least 0.80 where the letter was
  emitted at least 5 times. Precision over all 26 items is reported only.
- **Flips and frozen J/Z stay graded.** Each tests that a pose must **not** read as a letter.

**Scope in code:**
- **`grade`** refuses any render whose bundle lacks the pinned selfie camera, whose camera differs, or whose extracted
  frame is not 720×1280 (`check_selfie`).
- **The render-transfer `read`** refuses frames that are not the camera's (`selfie_scope_check`).

**What a verdict means:** RT passing is the reader's error floor (render CER 0.099).
- A NOT READABLE verdict on one of the 15 graded letters points at the authored handshape.
- The 11 other letters are not graded (§0).
- A READABLE letter reads in the reader's own domain only (§0).

## 4. Disclosures

**Render nondeterminism and parallel rendering** (2026-12-28).
- **EEVEE is not bit-deterministic.** Two serial renders of the same bundle differ in about 5% of pixels, by up to 31
  levels.
- **The reading is nearly stable.** The first 60 rt-v2 clips were re-rendered and read again
  (`reports/fingerspelling_v3r_render_repeat.json`):
  - 56 of 60 readings were identical;
  - the CER between the two runs' readings was 0.005;
  - the corpus CER was unchanged (0.0997 both times).
- **Parallel rendering** goes through `scripts/render_pool.py` (`--workers`, default 4; inside the code digest).
  - The state, retargeting and bundle are bit-identical whatever the worker count. The test compares bundle hashes for
    1 and 4 workers.
  - Results are assembled in the jobs' order, and grade readings are taken in the spec's order.
  - Measured on the repeat: about 25 s per clip of wall time with 4 workers, against about 45 s serially. Peak per
    worker was 1.2 GB, plus 0.9 GB for its Blender or extractor child; all project processes peaked at 9.9 GB.


**About the RT clips and their readings:**
- **The RT clips are training clips.** v3 learned them (L0 is near 0). RT measures the avatar path's loss, not
  generalisation to new people. G1 and GI carry that.
- **The RT source speed is the competition's own** (about 5–7 letters/s), faster than the authored scope. It is the
  hard case for the motion filter.
- **About 40% of the source's spelling-hand frames are missing** (swapped style). They are interpolated before
  retargeting, which can invent in-between shapes. That loss is in L1 and L2 alike.

**About the camera:**
- **The avatar's authored spelling placement is more lateral and lower than FSboard signers' hands.** The wrist is about
  1.9 face widths lateral and 2.0 below the nose, against 1.3 and 1.75. The camera keeps the hand at FSboard's position
  and accepts a face slightly smaller than FSboard's median (0.242 against 0.274 of the frame width; FSboard's p10 is
  0.226).
- **The camera was calibrated on 8 training clips** separate from the gate. No gate set (GX, FLEURS, G5, renders)
  informed it.
