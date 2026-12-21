# A rule-based non-manual marker layer: negation, wh- and yes/no questions (2026-12-21)

Report only. The layer is off by default everywhere, nothing trains, and no rule is declared. Work ran on the Mac only (CPU, `nice`, one BLAS thread, at most 2 processes of this work at a time, each under 4 GB). R2 was read, and written only by write-once uploads under new keys (measurements and renders); nothing was overwritten or deleted. No pod ran.

**Code:** `signtranslator/grammar/nmm_layer.py` (the layer), `scripts/measure_nmm_kinematics.py` (the measurement), `scripts/nmm_renders.py` (before/after renders), `--nmm` in `scripts/round15_compose_eval.py` and `scripts/rc_translate.py` (with `--explicit-face-baseline`), `--face-baseline-file` in `scripts/render_avatar.py` (with `fixed_medians` in `avatar_render/retarget.face_weights`), `nmm` in `scripts/round20_compare.py`'s pairing lists. **Tests:** `tests/test_nmm_layer.py`, `tests/test_nmm_compose_eval.py`, `tests/test_rc_translate_nmm.py`, `tests/test_measure_nmm_kinematics.py`. **Measurement:** `reports/nmm_kinematics.json`. **Previews:** `docs/figures/nmm/`.

## Answer in short

- The current system has no sentence grammar on the face or head. This layer adds three markers after composition, from the English, by fixed rules:
  - **negation:** a side-to-side headshake with lowered brows over the negated predicate;
  - **wh-questions:** furrowed brows over the question;
  - **yes/no questions:** raised brows and a slight forward head tilt over the question.
- **Every kinematic parameter is measured on real How2Sign train signing of signer groups c02 and c04 only** (12,746 clips, 1,585 recording sessions), on the channels the avatar draws. The first measurement read validation signers' clips; it is withdrawn (section 1a).

  | Parameter | Layer value (v2) | 95% interval | Source |
  |---|---|---|---|
  | Headshake peak-to-peak yaw | **12.06°** | 11.71–12.49 | 1,564 headshakes in 1,204 negated sentences |
  | Headshake frequency | **1.20 Hz** | 1.20–1.26 | same |
  | Headshake onset vs the negated sign | **−0.09 s** | −0.21 to +0.01 | proxy (control null −0.44 s, −0.60 to −0.27) |
  | Headshake length (first to last extremum), minimum | **0.75 s** (25th pct.; median 0.96) | median 0.92–0.96 | same |
  | Brow, negation (in headshake, minus controls' in headshake), browDown L/R | **+0.0041 / +0.0046** | 0.0008–0.0068 / 0.0020–0.0066 | 1,172 vs 1,218 sentences |
  | Brow, wh, browDown L/R | **+0.0070 / +0.0053** | 0.0023–0.0205 / 0.0021–0.0113 | 287 sentences |
  | Brow, yes/no, browOuterUp L/R, browInnerUp | **+0.038 / +0.060, +0.015** | 0.014–0.078 / 0.023–0.103, 0.004–0.041 | 300 sentences |
  | Head pitch, yes/no | **−1.51°** (chin down) | −1.92 to −0.68 | 300 sentences |

- **The headshake is measurable but weakly tied to negation.** Negated sentences shake more often than controls (33.2% against 14.5%; per-clip AUC 0.593), and their shakes are slightly wider. But the shake's shape is not specific to negation: control sentences' headshakes run 10.9° at 1.14 Hz, against negated sentences' 12.1° at 1.20 Hz. The layer draws a typical How2Sign head oscillation where the English negates; it does not draw a negation-specific gesture.
- **The brows barely move.** How2Sign's MediaPipe brow readings move little, and English-triggered sentences mix marked and unmarked ones, so the median brow displacement is small. Negation's brows are now measured against control sentences' own headshakes, because a turning head alone moves MediaPipe's brow readings. That subtraction takes 8–13% off the furrow and about a third off the outer-brow drop. A stronger brow is a rater-arm question (section 6), not a default.
- **The automatic instruments cannot judge this layer.** Instrument v1 reads 48 arm and hand points and no face or head: its input is byte-identical with and without the layer (tested). No v1 sanity read was run. Only Deaf raters can say whether the markers read as grammar.
- **Triggers:**
  - The golden table has 51 sentences. Its false-alarm and miss rates are 0 for every marker, by construction, because the table is enforced.
  - On the independent review's 44 probe sentences, which are not a tuning target:
    - negation: 0 false alarms in 20 and 0 misses in 24;
    - wh: 1 false alarm in 38 ("You know what I mean?") and 0 misses in 6;
    - yes/no: 0 false alarms in 33 and 2 misses in 11 ("You know what I mean?", and "is it ok" written without a "?").
- **Renders:** six non-rater sentences, before and after, are re-rendered under `round20/nmm/v2/` (section 7). Both renders of a pair use the same baseline file and share one settings hash.

## 1a. Data-hygiene breach in the first measurement (found by the independent review of 972292f)

**What happened.** The first measurement (commit 8a22418, `round20/nmm/measurement/`) read How2Sign's realigned **train** CSV and excluded only fold component c00. The project's validation signers are fold components c01, c03 and c05 (`round20_lib.COMPONENTS`), and their rows sit inside that train CSV: 3,669 of its 31,165 rows (c01 1,315, c03 1,861, c05 493). D20, C20, the reserve and the rater draw are all drawn from those signers. The CSV partition therefore did not keep evaluation clips out, and the report's claim that it did ("D20 … are all drawn from val, so none is read") was wrong.

**What was read.** Of the 14,819 clips the first measurement chose, **1,834 were validation-signer clips**, counted by the review:
- 254 of D20's 500;
- 513 of C20's;
- 151 of the 260 rater-draw sentences;
- 1,067 others, a superset of the reserve.

Their head and face channels (yaw, pitch, five brow coefficients) and their English text entered the medians that set v1's parameters.

**What was not read.** No model output, score, BLEU, likelihood, rater sheet or outcome of any of these sets was read or computed: the measurement reads real recorded motion only. Instrument v1 ignores the face and head entirely, so v1 could not have been fitted to what was read. The layer is rule-based and nothing was trained. Still, these clips' motion statistics set parameters that would be judged on the same signers' sentences, so the parameters were contaminated, and they are withdrawn.

**What was done.**
- The measurement now takes signer groups **c02 and c04 only**, enforced by component (`MEASURED_COMPONENTS`, `check_rows`, with `round20_lib.COMPONENTS` and c00 named as forbidden). `tests/test_measure_nmm_kinematics.py` fails if any c00, c01, c03 or c05 clip reaches a state read; it runs the real fold plan through `main` with a store that records every key asked for.
- The measurement was re-run (12,924 clips chosen: c02 12,748, c04 176; 12,746 measured) and the parameters were re-derived (version `nmm-layer-v2`). They moved little (onset −0.05 → −0.09 s, yes/no pitch −1.39° → −1.51°, brows by a few thousandths), because c02 dominated both runs.
- The new measurement is at `round20/nmm/measurement-v2/`, written once: `nmm_kinematics.json` (sha256 `374babd4…`, the same file as `reports/nmm_kinematics.json`), `nmm_clips.jsonl` (`a94a7ac9…`) and `nmm_layer_at_measurement.py` (`245c3348…`, the trigger rules used to class the sentences).
- **The old files are kept, not overwritten or deleted.** `round20/nmm/measurement/nmm_clips.jsonl` (sha256 `ca835ab5…`) holds evaluation-derived rows (per-clip measurements and the English of D20, C20, rater-draw and reserve sentences) and **must not be used**. The same applies to `nmm_kinematics.json` (`f8fce396…`) beside it.
- The renders of the first version (`round20/nmm/s1`–`s6`) were drawn with the withdrawn parameters. They are superseded by `round20/nmm/v2/`.

## 1. Data and measurement (v2)

**Data used.** How2Sign's realigned **train** CSV (`how2sign_realigned_train.csv`, sha256 `67a8f4fb…`, 31,165 rows), **signer groups c02 and c04 only**: 27,204 rows (c02 26,806, c04 398). States: `derived/how2sign-video-estimate-v1`, the MediaPipe face blendshapes and `head_rotation` the renderer draws.

**Data not used.** c00, the held-out signer. c01, c03 and c05, the validation signers, whose rows include every D20, C20, reserve and rater-draw sentence. How2Sign val and test. The script refuses any row of another component before any state is read, and C20's and the reserve's lists were not opened.

**Classes,** by the layer's own English rules (`nmm_layer.english_scopes`, the v2 rules of section 2), sentences with exactly one marker type:

| Class | Rows (c02, c04) | Measured |
|---|---|---|
| negation | 3,645 | 3,548 (brows), 3,626 chosen |
| wh | 297 | 287 |
| yes/no | 352 | 300 |
| control (no marker, no `?`) | 22,809 | 8,502 (up to 6 per session) |

**Sample,** fixed before any state was read: every session holding a wh or yes/no sentence, then sessions in SHA-256 order until all negated sentences were in; in each chosen session every marker sentence and up to 6 control sentences in SHA-256 order. 12,924 clips; 178 unreadable or too short, counted and dropped.

**Headshakes.** The project's detector (`grammar_motion.nmm.oscillation_spans`, after Neidle et al. 2009): yaw of the head's forward axis smoothed at 8 Hz, at least 3 extrema, successive extrema at least 6° apart, half-cycles 0.1–0.6 s. For each detected headshake: peak-to-peak (median difference of successive extrema), frequency (1 / (2 × median half-cycle)), first-to-last-extremum duration, onset. Intervals are cluster bootstraps over sessions, 2,000 draws.

| | Negated sentences | Control sentences |
|---|---|---|
| Sentences with a headshake | **33.2%** | 14.5% |
| Headshakes per second, AUC negated vs control | **0.593** | |
| Peak-to-peak, median [95%] | **12.06° [11.71, 12.49]** | 10.95° [10.66, 11.16] |
| Peak-to-peak, 5/25/50/75/95th pct. | 7.1 / 9.1 / 12.1 / 17.8 / 30.8° | 6.9 / 8.7 / 10.9 / 14.6 / 22.5° |
| Frequency, median [95%] | **1.20 Hz [1.20, 1.26]** | 1.14 Hz [1.14, 1.14] |
| Frequency, 25/50/75th pct. | 1.04 / 1.20 / 1.50 Hz | 1.00 / 1.14 / 1.33 Hz |
| Duration, 25/50/75th pct. | 0.75 / 0.96 / 1.20 s | 0.79 / 0.96 / 1.13 s |

**The shake is not negation-specific.** Negated sentences shake more often and a little wider, which weakly validates the detector (AUC 0.593, as the round-6 grammar measure found, 0.598). But control headshakes have nearly the same shape (10.9° at 1.14 Hz), and many are general head movement. The layer takes the negated sentences' own shakes, so it draws what How2Sign signers' heads do in negated sentences. That is not shown to be a negation marker a Deaf viewer reads.

**Onset proxy.** How2Sign has no sign timing. The negated sign's time is taken as the trigger's position in the English, times the clip's duration; the onset is the start of the headshake nearest it, minus that time.
- Negated sentences: **−0.09 s [−0.21, +0.01]** (5th–95th pct. −4.7 to +5.8 s).
- The same proxy on control headshakes against a token drawn by hash: −0.44 s [−0.60, −0.27].

The intervals don't overlap, so by the rule fixed before the run the layer uses −0.09 s. That is *consistent with* a shake starting with the negated sign; it does not show it. The proxy is weak: ASL order differs from English, interpreters lag, and the spread is seconds wide.

**Brows and pitch.** For each marker sentence, a coefficient's clip median minus its session's control baseline (the median of the session's other control clips' medians; sessions with fewer than 2 controls dropped). Questions are read over the whole clip. **Negation** is read inside the sentence's own headshakes, **minus the same reading inside control sentences' headshakes**: a turning head alone moves MediaPipe's brow readings, as the controls show (browOuterUpRight −0.012 inside control shakes).

| Coefficient | Negation in shake | Control in shake | **Negation, the difference (drawn)** | wh | yes/no |
|---|---|---|---|---|---|
| browDownLeft | +0.0047 | +0.0006 | **+0.0041 [0.0008, 0.0068]** | +0.0070 [0.0023, 0.0205] | −0.0042 [−0.0067, −0.0021] |
| browDownRight | +0.0050 | +0.0004 | **+0.0046 [0.0020, 0.0066]** | +0.0053 [0.0021, 0.0113] | −0.0024 [−0.0041, −0.0014] |
| browInnerUp | −0.0018 | −0.0000 | **−0.0018 [−0.0030, −0.0010]** | −0.0038 [−0.0088, −0.0016] | +0.0145 [0.0035, 0.0407] |
| browOuterUpLeft | −0.0161 | −0.0041 | **−0.0120 [−0.0197, −0.0056]** | −0.0238 [−0.0354, −0.0101] | +0.0378 [0.0144, 0.0780] |
| browOuterUpRight | −0.0336 | −0.0119 | **−0.0217 [−0.0335, −0.0096]** | −0.0466 [−0.0621, −0.0217] | +0.0599 [0.0227, 0.1026] |
| Head pitch (clip) | −0.66° [−0.84, −0.49] | | | −0.26° [−1.53, +0.58] | **−1.51° [−1.92, −0.68]** |

- The directions are the literature's: negation and wh lower the brows (down rises, raise falls), yes/no raises them and tilts the head down and forward.
- All 15 brow intervals exclude 0, so all 15 are drawn.
- AUC against control: wh furrow 0.608, yes/no raise 0.604, negation furrow (whole clip) 0.520.

**Why the brows are small.** The distributions are skewed. wh browDownLeft runs −0.004 / +0.007 / **+0.103** at the 25th/50th/75th percentiles; yes/no browOuterUpRight runs −0.070 / +0.060 / **+0.251**. English questions in How2Sign's instructional monologue are often rhetorical or signed without the marker, and MediaPipe reads brows weakly. The median is the declared value; the upper quartile is a rater-arm candidate.

**Jitter reference** (head yaw after the renderer's own head filter, Savitzky–Golay 5/2, |second difference| in °/frame²): median clip p95 0.68, median clip maximum 1.29, **median maximum inside real headshakes 1.76** (25th pct. 1.25).

## 2. Design

**Where it runs.** Last, after composition and every round-20 option (low-pass, finger filter, arm scale, left-arm hold), on the finished clock. It changes only the `face` brow coefficients and `head_rotation`, on their valid frames. The clock, every other channel, validity, observation and confidence are kept; a sentence with no marker returns the input state object itself.

**English → scope** (`english_scopes`). Tokens are exactly `compositional.normalise`'s (tested), so they line up with the selection's rows.

- **Negation triggers:** not, never, no, none, nothing, nobody, cannot, their contracted forms (*nobody's*, *nothing's*), and any token ending in n't (can't, won't, don't, isn't, ...).
  - **Scope:** from the trigger to the end of its clause (Neidle et al.: the headshake spreads over the c-command domain; without manual NOT it must cover the VP). A clause ends:
    - at `, ; : . ? !` followed by a space;
    - before *but, because, although, though, while, whereas, unless, until, since, so, if*;
    - before *and/or* followed by a subject pronoun.

    Punctuation glued to a letter separates nothing ("it?s" is How2Sign's encoding of an apostrophe; "3,000"). A second trigger at or inside a scope joins it ("I don't have nothing").
- **Idioms (`IDIOMS`), no negation:** *not only*, *no problem(s)*, *no worries*, *never mind*, *no doubt*, and *can't wait* when followed by its clause's end or *to* ("I can't wait!", "I can't wait to see you"). Before anything else, *can't wait* negates ("I can't wait for the bus any longer").
- **Questions:** a sentence whose final punctuation holds a `?` ("Is it OK?!", "Is it OK!?").
  - **Suggestions (`SUGGESTIONS`):** a question opening with *why don't you* or *why don't we* gets no marker at all ("Why don't you sit down?").
  - **Negative and tag questions:** in a question, an n't auxiliary that opens its clause before a subject asks rather than negates: "Isn't it nice?", "Don't you like it?", "Doesn't that feel refreshing?", "You like it, don't you?". **Choice: these get the yes/no brows and no headshake.** A negative polar or tag question expects agreement and negates no predicate, so a headshake would add a negation the English does not assert. Where a real negation and a question overlap ("Can you not do that?", "I'm not sure, are you?"), both are drawn, and the yes/no brows win over negation's (`BROW_PRIORITY`).
- **wh:** a question that holds a wh-word (contracted forms included: what's, where's) and does not open with an auxiliary after discourse openers. "Do you know where it is?" and "Don't you know where it is?" are yes/no. Scope: the whole question.
- **yes/no:** any other question ("Okay?" included). Scope: the whole question, except that a final clause opening with an auxiliary after an earlier clause is a tag or afterthought question and is the scope alone. In "I'm not sure, are you?", the negation covers *not sure* and the brows cover *are you*.
- **Topic: not drawn.** English has no defensible surface trigger: ASL topics come from fronting and left dislocation that English rarely shows, and "as for" is too rare to matter.

**Scope → plan words** (`plan_scopes`). The plan words are aligned in order with the selection's kept rows (a mismatch raises). A marker covers every plan word whose tokens meet its scope. The negated verb is often the only word left: in "I don't like coffee" the trigger *don't* is dropped by the selection and the shake covers *like coffee*. A negation with no kept word in its scope takes the nearest kept word after the trigger in its sentence, else before; a question with no kept word is not drawn. Both cases are recorded.

**Words → frames** (`frame_markers`). The composition's frame plan (`lead`, `cores`, `gaps`, `trail`; `composition_v2.frame_labels`) gives each word's core frames, under any shown order (`/shuffled`). A marker spans its first covered core's first frame to its last covered core's last frame. A plan that does not describe the state's frames raises.

**Drawing** (`draw`, `apply_drawn`):

- **Brows:** each marker's measured deltas (raw coefficient units), with raised-cosine ramps of 0.2 s before and after the span (the anticipatory brow, Schlenker & Lamberton; a literature value, not measured). Where markers overlap, later markers are drawn over earlier ones: negation, then wh, then yes/no. So "Can you not do that?" gets the shake with raised brows.
- **Headshake:** yaw = 6.03° × envelope × sin(2π · 1.20 Hz · (t − start)), quarter-cycle raised-cosine ramps at both ends, so the first extremum already has the full amplitude. It starts 0.09 s before the first covered core and runs to the span's end. It lasts at least 0.75 s plus a half cycle (1.17 s), lengthened forward and then backward inside the clip.
- **Yes/no tilt:** pitch −1.51° under the brow envelope.
- **Head rotations** are left-multiplied in the camera frame (yaw about its vertical axis, pitch about its horizontal axis); a test checks that the project's own angle reader returns exactly the added yaw and pitch.

**The renderer's face baseline.** `render_avatar.py` subtracts each coefficient's clip median by default. That erases any marker covering over half the clip, and a question covers all of it. `nmm_layer.brow_baseline` gives the composed face's brow medians before the layer, and `render_avatar.py --face-baseline-file FILE` uses them for those coefficients (off by default; when on, the file's SHA-256 joins the render options and so the settings hash). Frames outside the markers then render exactly as before (tested).

**The head calming and the fixed frame are respected.** The added motion is 1.2 Hz, far below the renderer's 6 Hz shake band.
- The renderer's Savitzky–Golay head filter keeps all of its range (1.000).
- Its high-frequency share is 0.07%.
- The renderer's own shake measure (`rotation_jitter_degrees`, RMS distance from the 6 Hz low-pass) rises by 0.028° on a still head. This is the envelope's quarter-cycle edges, not noise, and it is under half of the 0.070° that real heads show as the avatar draws them (`reports/avatar_render_fixes.json`). Half-cycle ramps would cut it to 0.007°, but they shorten the first extremum in a short sentence.
- Its peak frame-to-frame acceleration, after the renderer's head filter, is **1.08–1.38°/frame²**, depending on the window's length and placement (1.08–1.37 over 200 placements here). That is under the real median of 1.76 inside headshakes. It is not under their 25th percentile (1.25) everywhere.

Nothing touches the camera or the frame.

**Options.**

- `round15_compose_eval.py run --nmm` (round-20 group; `ROUND20_DEFAULTS["nmm"] = False`). **With the option off, the export index's settings hold no `nmm` key (`export_settings`), so a default export is byte-identical to main's.** With it on, drawn on the main forms, `@predicted` and the reordered `/shuffled` (its words keep their markers wherever they are shown); the other controls (mismatched words, a re-chained shuffle) carry no markers, because their words are not their sentence's in order. The settings record `round20.nmm` (version and every parameter) only when on. It is refused with `--vocabulary-extra-file`, whose extra words follow the selection. `round20_compare.py` counts `nmm` as a pairing and generation setting, so a report with the layer is never paired with one without it unless the difference is declared.
- **`rc_translate.py translate --nmm`** (on main since 8ca5a78; wired 2026-12-21; off by default):
  - **Where:** `apply_nmm(state, frame_plan, text, plan["selection"], plan["entries"])` runs once after composition, so it covers both the single-draw and the `draw_consensus` branch, and before the state is saved.
  - **Baseline file:** a sentence with brow markers gets `<state>.face_baseline.json` (written once; checked for overwrite before anything is written), recorded as `face_baseline_file` (path, SHA-256, medians). `render()` passes it as `--face-baseline-file`. The full settings hash that the render must report is recomputed with that file's hash, through `render_avatar.render_options_for`, the same function `render_avatar.py`'s `main` uses.
  - **`--explicit-face-baseline` (for a rater arm with the layer off):** when the layer wrote no file, it writes one from the state's own brow medians and renders with it.
    - That draws exactly the default (tested).
    - For a sentence the layer marks, the layer-off state *is* the layer's input face. So both arms' files are byte-identical, and both renders share one full settings hash (tested).
    - The render's `verification.json` and settings carry no trace of the arm.
    - The rc record does say which arm ran (`nmm`, the warning, `output_recipe`): provenance needs it. Raters get the video only.
  - **Refused:** with `--from-state`, which has no text.
  - **Record:** `nmm` holds the version, the parameters' SHA-256, the markers, the peak yaw and pitch, and how many head frames and brow values were written. `output_recipe` holds the configuration's hash and the layer's settings, with `output_recipe_sha256` beside it. The layer also adds a warning that the state is not the official export's. Without `--nmm`, none of these fields exist.
  - **The word-generation recipe (`generation_recipe`) is deliberately unchanged.** It names the local word cache's folder, and the words do not depend on the layer, so adding it there would only split the cache.
  - **Pins:** `render_avatar.py` and `retarget.py` changed, so the avatar code digest moved from `ef63c87a…` to `5ea19db3…` in `configs/rc0/official.json` and the three W5 candidates. `OFFICIAL_CONFIG_SHA256` moved from `a33d5515…` to `96aecc9e…`; nothing else in the official configuration changed. The import closure (`AVATAR_IMPORTS`) and the settings core (`f66db03e…`) are unchanged. The v2 fixes touch neither renderer file, so these pins stand.
  - **Verify:** `rc_translate.py verify --count 20` gives 20/20 on words, frames and SHA-256.

## 3. What the automatic instruments can and cannot say

- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`, every BLEU and likelihood read) reads `data.keypoints2d.from_state`: shoulders, elbows, wrists and 21 points per hand, by forward kinematics of the body and hand channels. **Faces are left out by design** ("2D face landmarks and blendshapes have no common space"), and the head is not among the 48 points. With the layer on, its input is byte-identical (`test_v1_input_is_unchanged`). So v1 can say nothing about the layer, and BLEU and likelihood can't move. No v1 sanity read was run on the 50 sentences: it would read identical inputs.
- **The sign recognisers (v2 spotting, v3d)** train by default on `body,left_hand,right_hand,head_rotation,face` (`train_sign_recognizer.py`), with the face dropped at random 20% of the time so the hands carry the decision. They can move a little. They are word spotters trained on isolated signs, though, and a sentence-level marker is not what they score. A change there is not evidence either way.
- **The grammar detectors** (`grammar_motion.nmm`) will find the drawn markers, because the layer was built from their measurements. That is circular, so it is not evidence.
- **What would be evidence:** blind recovery by Deaf raters (section 6). The release bar already requires negation to be recovered, with false alarms reported.

## 4. Known limits

- English order: the markers scope English-order signing, the only order the composition makes. The predicate the shake spans is the English predicate.
- The brows are at the median of English-triggered sentences and barely move on the avatar. The avatar's yes/no raise is about 0.04–0.06 of a full brow-up pose unit.
- How2Sign is interpreted instructional monologue; its questions are often rhetorical. ASLLRP's annotated non-manuals (DAI 2) could replace the onset proxy with real sign-aligned onsets.
- The headshake is one fixed waveform at one amplitude. Real shakes vary (7–30° peak to peak, 5th–95th pct.), and negation strength isn't modelled.
- Rhetorical questions, conditionals, topics, role shift and mouth morphemes are not drawn.
- "Why don't you …?" and "Why don't we …?" are read as suggestions and get no marker at all, not even wh brows. This is a deliberate choice for Deaf raters to judge.

## 5. Tests

**Test files** (all under `-W error`):
- `tests/test_nmm_layer.py`: 131;
- `tests/test_nmm_compose_eval.py`: 3;
- `tests/test_rc_translate_nmm.py`: 10;
- `tests/test_measure_nmm_kinematics.py`: 6.

**What they cover:**

- **Data hygiene:** the measurement refuses every c00, c01, c03 and c05 row. A run of `main` on the real fold plan, with a store that records each key it is asked for, reads c02 and c04 states only. The committed summary names its components.
- **Trigger parsing and scope:** a golden table of 51 sentences, each covered by a marker:
  - negation, clause ends, wh and yes/no;
  - idioms, suggestions, negative and tag questions;
  - "?!" and "!?", contracted negation words, joined triggers;
  - How2Sign's "it?s", digits, and non-triggers such as *know* and *nothingness*.

  Every trigger spelling is tested (13, curly apostrophe included), and the tokens equal `normalise`'s.
- **False alarms and misses:** zero on the golden table (enforced). On the review's 44 probe sentences, with labels fixed before the corrected rules' output was read:

  | Marker | False alarms | Misses |
  |---|---|---|
  | negation | 0 / 20 | 0 / 24 |
  | wh | 1 / 38 | 0 / 6 |
  | yes/no | 0 / 33 | 2 / 11 |

  The test holds these numbers, so a change to them is seen.
- **Scope to words and frames:** plan words, the nearest-word fallback, refusal of misaligned words, frame spans under the plan and under a shuffled order, refusal of a plan that does not describe the state.
- **Untouched:** the clock and every channel but face and head are the same objects; marks are the same objects; only brow coefficients move; values outside the markers' windows are bit-exact; invalid face and head frames stay invalid and zero, and the record counts only valid frames written.
- **Drawing rules:**
  - overlapping shakes one whole cycle apart merge rather than add;
  - the question's brows win over negation's;
  - brows ramp in before the span's first frame and stay full through its last frame's length;
  - brows are clipped to [0, 1];
  - the baseline median is the renderer's own (clipped).
- **Default unchanged:**
  - `ROUND20_DEFAULTS["nmm"]` is False, no settings record is written when off, and the default export index has no `nmm` key;
  - `render_round20` returns the composed state object itself without the option or without text;
  - `rc_translate` without `--nmm` writes no new record field and reproduces the official export bit for bit;
  - the renderer's `face_weights` with an empty fixed baseline is identical.
- **Kinematics within the measured real range:** the parameters equal `kinematics_from_measurement(reports/nmm_kinematics.json)`; the project's detector finds exactly one headshake in the drawn motion, with peak-to-peak and frequency inside the real negated sentences' interquartile range; brows and tilt equal the measured displacement; the angle reader returns the added yaw and pitch.
- **End to end:** a D20-fixture composition run with `--nmm` gives every form the same likelihood, hypotheses, plans and frames as without it (the hands are untouched); its settings differ only by `round20.nmm`; `round20_compare` refuses to pair the two unless the difference is declared.
- **No jitter:** on a still head and on a jittered one, the renderer's 6 Hz shake measure rises by at most 0.03° and under half of real heads' 0.070°. The high-frequency share stays under 1%. The peak acceleration is below the real median inside headshakes. The renderer's head filter keeps at least 95% of the shake.
- **Rater-arm rendering:** a state rendered with its own baseline file draws exactly the default. Arm A (`--explicit-face-baseline`) and arm B (`--nmm`) of one sentence get byte-identical baseline files and one settings hash. The renderer's pinned option list (`test_avatar_fixes.py`) names `--face-baseline-file`.
- **Mutants:**
  - 33 source mutants of the triggers and scope are killed by the golden tables;
  - 8 drawing mutants (the review's L3, L4, L5, L8, L9, L12, L13, L18) are killed by the drawing checks.

  Re-running the review's own mutation script on this code: all 25 of its mutants (L1–L18, I1–I7) are killed, where 11 survived before.
- **Suite:** the full suite under `-W error`, on the code committed with this version: **8,495 passed, 1 skipped, 0 failed** (44 min). `rc_translate.py verify --count 20` gives 20/20 on words, frames and SHA-256.

## 6. How Deaf raters would judge it: a proposed rater arm

Proposed only; the owner and the review board decide. It changes nothing in the release bar or the declared rater design.

- **Question:** does the layer make negation and question type recoverable from the avatar, without false alarms?
- **Arms,** same sentences and same composed manual signing, rendered at predicted timing:
  - A: the layer off;
  - B: the layer at the measured medians (this report);
  - C: the layer with brows at the marker sentences' upper quartile (wh browDown about +0.10, yes/no browOuterUp about +0.25), the headshake unchanged.

  A against B isolates the layer; B against C asks whether the brows are too weak to see. Every arm is rendered with a baseline file. A gets its own medians (`rc_translate.py --explicit-face-baseline`), which draws exactly the default, and that file is byte-identical to B's and C's (tested). So the arms share one settings hash, nothing in the render tells them apart, and they differ only in their states.
- **Sentences:** non-rater D20 sentences and new everyday sentences, balanced: one third negated, one third questions (half wh, half yes/no), one third plain declaratives as false-alarm controls. Fixed before any render.
- **Task, answered blind** before any options are shown (the main sheet's order rule):
  1. Is this a statement, a yes/no question or a wh-question?
  2. Is it negated?
  3. Optionally, a naturalness rating of the face and head (1–5).
- **Design:** each rater sees each sentence in one arm only (Latin square across raters), so no rater sees the same manual signing twice.
- **Reads, report only:**
  - negation recall and false-alarm rate per arm (Wilson intervals; the release bar's own definitions);
  - sentence-type accuracy against chance (1/3);
  - B − A and C − B, paired by sentence, two-way cluster bootstrap over sentences and raters.
- **Size:** about 36 sentences × 3 arms, 8 raters, 2 per group, the pilot's structure. At 12 sentences per arm per rater, ±10 points on a recall difference needs about 300 paired ratings, which this gives.
- **Who:** Deaf raters, as the release bar requires; hearing interpreters' results are reported apart, if the protocol amendment allows them at all.

## 7. Renders (v2)

Six sentences, none from How2Sign test, C20, the reserve or the rater draw. Four are new; two are RC0 demo rows, `new-2` (new) and `d20-6` (a D20 val non-rater row). The composed states are the ones from the first version (`rc_translate.py translate --no-render`, official configuration); the composition did not change. Each pair is then:
- the v2 layer applied;
- rendered before and after at 768 px, Blender headless, `nice`, one at a time;
- **both renders taking the same `--face-baseline-file`**, the before state's own brow medians, which are the layer's input. So the before render draws exactly the default, and the pair shares one full settings hash.

| id | Sentence | Source | Marker: words (frames) | Frames | Peak added yaw / pitch | Settings hash (both) | `INDEX.json` sha256 |
|---|---|---|---|---|---|---|---|
| s1 | I don't like coffee. | new | negation: like, coffee (0–32) | 33 | 6.03° / 0.00° | `baaf24a3…` | `18ec35ef…` |
| s2 | She never eats meat. | new | negation: never, eat, meat (10–32) | 33 | 6.03° / 0.00° | `db33a245…` | `e02555b9…` |
| s3 | Where can I buy a train ticket? | RC0 `new-2` | wh: where, can, buy, train, ticket (0–59) | 60 | 0.00° / 0.00° | `60729c45…` | `ccaa5bc4…` |
| s4 | So what are the things that plants really needs? | RC0 `d20-6` (D20 val, c01, non-rater) | wh: what, thing, that, really (0–77) | 78 | 0.00° / 0.00° | `5e657c2e…` | `e3d1b84b…` |
| s5 | Do you like music? | new | yes/no: like, music (0–32) | 33 | 0.00° / 1.51° | `3deb2f18…` | `68600685…` |
| s6 | Is it raining today? | new | yes/no: rain, today (0–32) | 33 | 0.00° / 1.51° | `0ebb305c…` | `b7af572e…` |

- **Sources checked:**
  - None of the six normalised texts is in the rater draw's 260 (checked against `rater-read-1`'s index, sha `1fec2287…`).
  - s3 and s4 are byte-identical to RC0's stored `new-2` and `d20-6` states (sha256 `219ed4a4…`, `f0d8af01…`).
  - s4 is a D20 sentence of a validation signer. It is used only as a render, never in a measurement.
- **Acceptance:** all 12 renders passed the renderer's acceptance.
- **What shows.** The headshake is plain: in `docs/figures/nmm/s1-head.png` and `s2-head.png` (top: before, bottom: after, at the shake's extremes) the head turns about 6° each way. The yes/no tilt (1.5°) is slight. The brows can barely be seen, which is the section 1 finding drawn.
- **Short sentences:** these sentences last 1.4–3.3 s at predicted timing, so a 1.17 s headshake covers most of a short one. s2's shake was lengthened backward from *never* to fit the clip.

**R2, write-once:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/nmm/v2/<id>/`. Each holds:
- `before/` and `after/`: the full render folders (video, PNG frames, bundle, verification, logs);
- both states, the rc record, and `nmm.json` (the layer's record);
- `brow_baseline.json` and `head_compare.png`;
- an `INDEX.json` of bytes and SHA-256.

**Superseded:** the first version's renders (`round20/nmm/s1`–`s6`) used the withdrawn parameters. They are kept, not deleted.

**Kept locally:** the six before/after head sheets in `docs/figures/nmm/` (v2).

**Measurement on R2:** `round20/nmm/measurement-v2/` (section 1a). The first measurement at `round20/nmm/measurement/` must not be used.
