# Fingerspelling names and rare words: root cause, data, methods, plan

Status: research and plan only, 2026-12-26 02:30 UTC. Nothing here has trained, run on a pod or been declared. The
measurements are in `reports/fingerspelling_letter_audit.json`, produced by `scripts/fingerspelling_letter_audit.py`
from private R2 objects (the script's docstring lists the keys). Neither file holds any clip, state, gloss text or
spelled word, only per-letter tallies and distances.

**Why this matters.** On How2Sign c02/c04 train text, RC0's meaning guard counts 1,060 names lost outright and 2,211
more uncertain (`reports/meaning_pack_rule.md` §1.3, meaning-pack branch). The model card says plainly that RC0 does
not fingerspell. The vocabulary already holds all 26 ASLLVD letters, but the declared letter check (R2
`round20/vocab-gate/gate.json`) passes only 6: b, g, h, m, p and q.

## 1. Root cause, measured

### 1.1 Letter data in every source we hold

| Source (held in R2) | Letter material | Per letter | Signers | Timing | Licence |
|---|---|---|---|---|---|
| ASLLVD citation letters (`asllvd-text-v1`) | 72 clips: 50 train, 9 val, 13 test | **2 train clips** (1 for I and N); val covers only D–M; test covers A–N | 4 in all, **2 for N–Z** | Isolated, citation form | ASLLRP terms: research use only, no redistribution |
| Generator training set r14b (train) | 50 ASLLVD letters + 2 Sem-Lex (b, x) | 2 | as above | — | mixed |
| WLASL v0.3 | 21 letter glosses | 1 clip each; c, l, x, y, z have none | 1 per clip | Isolated | C-UDA 1.0, computational use only |
| ASL Citizen | **0** letter glosses | 0 | — | — | Microsoft Research licence, recognition only |
| PopSign v1 (250 game signs) | **0** letters | 0 | — | — | CC BY 4.0 |
| Sem-Lex (r14b) | 2 train + 1 val single-letter labels | ≤ 1 | — | Isolated | Sem-Lex terms |
| ASLLRP continuous (`gloss-manifest-v1`) | `fs-` words: **729 train**, 155 val, 267 test; 3,144 train letter tokens | a 373 … q 1, z 3, v 13, w 16, x 17 | 4 | **Word span only**, no letter boundaries | ASLLRP terms: research only, no redistribution |
| 2M-Flores-ASL (`2m-flores-asl-v1`) | 236 hyphen-spelled words in 112 of 1,253 sentences; 1,268 letter tokens | q 2, z 6, x 6, j 7 | essentially 1 | Sentence-level gloss, no span timing | **CC BY-SA 4.0** |
| How2Sign, YouTube-ASL, OpenASL | No fingerspelling marks (English captions only) | — | — | — | How2Sign BY-NC; OpenASL BY-NC-ND |
| ASL STEM Wiki (held, instruments only) | No fingerspelling column in the `videos.csv` we hold | — | — | — | Microsoft Research licence |

The generator learned each letter from about **2 clips in 177,946 training records (0.028%)**, from 2–4 signers.
Its text side never pairs a letter sequence with continuous fingerspelling motion: How2Sign and YouTube-ASL captions
do not mark what was spelled.

### 1.2 The gate, decomposed

`scripts/fingerspelling_letter_audit.py` first reproduces the stored verdict exactly (`reproduced_stored_verdict:
true`), then decomposes it.

- **All 20 failures come from the copy test, and no letter fails the handshape test.** Every letter has at least
  0.5 of its samples classified as itself (24 of 26 have at least 0.8). With the copy test removed, all 26 letters
  pass.
- **The samples sit on the training clips.**
  - The copy threshold is 0.686: the 10th percentile of the 24 within-letter distances between real train clips.
  - For the failing letters, the median distance from a sample to its nearest train clip is about 0.35–0.69.
  - In all 20 failing letters, at least 0.81 of the samples are nearest a clip of their own letter.
  - **F collapses to one clip:** its 16 samples are a median 0.13 apart, while its two real clips are 1.39 apart.
  - A, E, K, N, T and W are 0.94 copies or more.
- **Passing depends mostly on how far apart the two training clips are, not on generation quality.**
  - The threshold is global, so a letter whose two clips are far apart leaves room for samples between them.
  - The median within-letter train distance is 1.12 for passing letters and 0.91 for failing ones.
  - **Q passes** because its two clips are 2.78 apart, the largest gap of all. Its samples are 1.23 from any clip, and
    only 0.56 of them are nearest a Q clip.
  - **M passes** on exactly 0.5 handshape share.
- **The result is not a threshold artefact.** At the 0.05, 0.10 (declared), 0.25 and 0.50 copy quantiles, 10, 6, 3
  and 1 letters pass. No reasonable threshold reaches the 20 needed.
- **The instrument is weak in itself.**
  - Held-out accuracy is 6 of 9 clips (0.667), on 9 letters only: D read as R, H as P, I as J.
  - Leave-one-clip-out accuracy on the 48 paired train clips is also 0.667.
  - The feature is the right hand's 15 finger-joint rotations, averaged over the core. It has no wrist orientation and
    no movement.
  - So H/P, G/Q, I/J, U/V and X/Z cannot be told apart. U and V's centroids are 0.43 apart, closer than 90% of
    same-letter real pairs.

**Root cause.** The cause is data starvation, and the instrument confirms it.
- Two citation clips per letter, from 2–4 signers, is too little for a 177k-record prior to learn a letter as a
  distribution. It memorises the clips, which is the gate's "retrieval by another route".
- None of our training text conditions on continuous letter sequences.
- A better recipe or threshold cannot fix this. The letters need either much more letter data (Section 2) or a route
  that does not learn letters from 2 clips (Section 3).

## 2. Fingerspelling data that exists

Facts come from official pages and papers, read on 2026-12-25 and 26. "Not stated" means the official page gives no
licence; it is never assumed.

| Dataset | Size | Capture | Annotation | Licence (as stated) | Access | Held? |
|---|---|---|---|---|---|---|
| **FSboard** (Georg et al., arXiv 2407.15806, CVPR 2025) | ~151k phrases, 3.2M characters, 266 h, 147 Deaf signers; signer-disjoint splits; ~1.45 TB | Pixel 4A selfie video, plus MediaPipe Holistic landmarks | Phrase text (names, addresses, URLs…); no per-letter timing | **CC BY 4.0**, with responsible-use requests (blur faces, no re-identification) | **Kaggle sign-in** (`kaggle.com/datasets/googleai/fsboard`) | No |
| Google ASL Fingerspelling (Kaggle competition, 2023) | >3M characters, >100 Deaf signers | MediaPipe landmarks only | Phrase text | Reported as CC BY (version not confirmed); rules page not readable without sign-in | **Kaggle sign-in + rules acceptance** | No |
| ChicagoFSWild / ChicagoFSWild+ (arXiv 1810.11438, 1908.10546) | 7,304 / 55,232 sequences; 160 / 260 signers | In-the-wild online video (frames + URLs) | Letter sequence, no timing | **Not stated** | Direct download, 14 GB / 82 GB | No |
| FLEURS-ASL (Tanzer, arXiv 2408.07065) | 1,749 sentences, 2,845 fingerspelled terms, 5 interpreters | Studio video | Fingerspelled phrases per sentence, no timing | **CC BY-SA 4.0** | **Kaggle sign-in** | No (blocked on sign-in) |
| 2M-Flores-ASL | 1,253 sentences, 5.1 h; 236 spelled words | Studio, 60 fps | Hyphen-spelled gloss | **CC BY-SA 4.0** | Hugging Face | **Yes**, states extracted |
| ASLLRP DAI 2 (continuous + ASLLVD) | 1,159 `fs-` words in our manifest; 72 letter clips | Studio, multi-view | Word spans | **Research and education only; no redistribution** | DAI site | **Yes** |
| OpenFS FSNeo (Cha et al., arXiv 2602.22949, CVPR 2026) | 8,175 synthetic sequences (1,635 neologisms) | Diffusion-generated hand poses | Letter sequence; also frame-level pseudo-labels for ChicagoFSWild(+) | **OpenFS Non-Commercial Research License** | Google Drive | No |
| Kaggle "ASL Alphabet" images | 87k images, 1 person, static | Photos | Letter class | GPL-2 | Kaggle | No |
| Sign Language MNIST | 24 static letters (no J/Z), 28×28 | Photos | Letter | CC0 | Kaggle | No |
| Wheatland et al. 2016 mocap | 1 signer: alphabet, pairs, words | Gloves + markers | Hold/transition timing | Not released | — | No (timing table used) |
| Point-light fingerspelling (Leannah et al., PLOS ONE 2022) | 27 clips, 1 Deaf signer | Vicon | Comprehension data, 108 Deaf viewers | Article CC BY 4.0; stimulus licence not stated | FigShare / OSF | No |

**Not found:** a released 3D or mocap ASL fingerspelling dataset under a licence that allows a public release. 3D-LEX,
SignAvatars and DexAvatar hold no usable fingerspelling: 3D-LEX has no alphabet listed; SignAvatars has no letter
labels and plans BY-NC-SA; DexAvatar's abstract mentions no fingerspelling or data release.

**FSboard is the one large source with a permissive licence.** It is signer-disjoint and CC BY 4.0, and it needs only
a Kaggle account.

**Licence fit for a public release.**
- Data we may learn from and ship: FSboard (CC BY 4.0), 2M-Flores and FLEURS-ASL (CC BY-SA 4.0: share-alike may reach
  derived weights; needs a legal reading), and the manual alphabet itself.
- Instrument or comparison only, never shipped: ASLLRP, WLASL, ASL Citizen and OpenFS.

## 3. Methods, ranked for us

Each method is judged on quality, data, licence, cost and how we would test it. Section 4 gives the shared test.

### Rank 1: (b) handshape keyframes and transitions on our avatar rig

**What it is:**
- 26 canonical handshapes, authored in our own state format (right hand, 15 joints, 6-D rotations), plus palm
  orientation (wrist and forearm) per letter, from the ASL manual alphabet.
- Movement letters are scripted: J traces from I, Z from X, and double letters slide outward.
- Transitions:
  - Minimum-jerk per joint (`composition_space.minimum_jerk_bridge`), with per-finger phase offsets.
  - A thumb-delay or finger-flip fix for thumb–finger collisions (Baowidan 2021, doi 10.1007/s10590-021-09273-1;
    DePaul's 676 letter-pair transitions).
  - Collision checks with the hand graph's `collision_rate`.
- Wrist path: a small drift toward the dominant side over the word, with the hand held near the shoulder.
- Timing: the declared Wheatland table, already in `vocabulary_expansion.LETTER_TIMING`. Hold 0.08–0.10 s at normal
  speed; first and last letters held longer.

**How it is used:** a spelled word enters RC0 as one lexical unit and joins its neighbours by `core_crossfade`, as S
already plans.

**Expected quality.**
- **Correct handshapes by construction.** The risk moves to the rig's finger fidelity (finger acceptance is 10° in
  `render_avatar.py`) and to readability at speed.
- Evidence that this works:
  - DePaul's keyframed Paula avatar reports error-free letter transitions after collision fixes.
  - Ebling et al. 2015 (ACL W15-5103) found 90% comprehension of avatar fingerspelling, against 100% for a human.
- It will look mechanical next to a native signer: no letter deletion or coarticulation at speed.

**Data:** none needed to build. Optional refinement: per-letter median poses fitted from FSboard hold frames (CC BY 4.0).

**Licence:** clean. Handshapes are authored from the public manual alphabet. ASLLVD centroids are used only to check
internally and never ship.

**Cost:** about 5–7 Mac days, no GPU.

**Main risks:**
- Authoring errors. They are caught by the instrument in Section 4, and later by a fluent signer.
- The I/J, U/V and H/P contrasts depend on orientation and movement, which this method controls explicitly.

### Rank 2: (d1) a frame-wise letter-conditioned generator trained on FSboard

The OpenFS recipe (arXiv 2602.22949, CVPR 2026) is a transformer diffusion over hand-pose frames. Frame-wise letter
conditioning beat word-level conditioning.

- **Our variant:**
  - Lift FSboard's MediaPipe hands to our 15-joint state with the existing landmark-to-state path.
  - Align letters to frames: OpenFS-style pseudo-labels, or our instrument's attention.
  - Train a small letter-to-hand-motion model.
  - Or, cheaper, a residual on top of Rank 1's keyframes. That is the `transition_model.TransitionNet` pattern: an
    untrained model *is* the keyframe join.
- **Expected quality:** more natural coarticulation and native-like speed.
- **Risks:**
  - Monocular-lift noise on fingers.
  - No per-letter timing in FSboard.
  - The memorisation question returns, but with 147 signers and 3.2M characters, not 2 clips.
- **Data:** FSboard landmarks (Kaggle sign-in).
- **Licence:** CC BY 4.0, so the weights are releasable with attribution.
- **Cost:** 2–3 weeks; GPU about 10–30 h at ≤ $2/h (estimate).

Rank 2 comes after Rank 1 is measured, as its residual.

### Rank 3: (a) a dedicated fingerspelling generator inside the W14b tokenizer/prior

This means training letter sequences into the existing prior (d2 tokens, 24 fps). It needs the same FSboard data as
Rank 2, but goes through a tokenizer that was never fitted on rapid finger changes. d2 was audited on lexical motion,
and fingerspelling changes handshape every ~0.1 s. It costs more and is riskier than Rank 2 for the same data. Use it
only if Rank 2 shows that the prior is needed.

### Rank 4: (c) retrieval of real fingerspelled words

Store and stitch real `fs-` spans: 729 ASLLRP train words, 236 from 2M-Flores.

- **Coverage:** names outside the stored list need letter-level segmentation, which none of our sources annotate.
- **Licence:** ASLLRP forbids redistribution, so output that replays its clips cannot ship. 2M-Flores (BY-SA) is
  usable but covers 236 words from essentially one signer.
- **Use:** a research baseline and an upper reference for the read, not a release path.

### Also considered

- **Pre-rendered 676 letter-pair transitions (DePaul):** this is Rank 1's transition table, made offline.
- **Synthetic training data for the instrument (FSNeo):** rejected for the grader. An instrument trained on synthetic
  poses is less independent of generated output.
- **Thomas 2024 MediaPipe letter stitching (arXiv 2408.09311):** this is retrieval, with no evaluation.

No 2023–2026 sign-production paper found evaluates fingerspelling with Deaf viewers. Leannah et al. 2022 (point-light
displays, 108 Deaf viewers; pseudo-names much harder) is the closest analogue for our avatar.

## 4. How to test: a letter-recognition instrument not trained on our outputs

**Instrument L1, proposed.**
- **Model:** a landmark sequence-to-letters recogniser.
  - The Kaggle first-place architecture: Squeezeformer encoder and transformer decoder; code Apache-2.0, no weights
    published.
  - Trained on **FSboard train signers only** (CC BY 4.0).
  - It never sees our renders, synthetic poses, ASLLRP or ASLLVD.
- **Input:** MediaPipe Holistic landmarks extracted from video, the same extractor for real and rendered video.
  Rendered avatar video goes through the identical pipeline, so the instrument sees wrist orientation and movement,
  which the current hand-local feature lacks.
- **Second opinion:** OpenFS public weights, if the owner accepts its non-commercial licence for evaluation only.
  OpenFS was co-trained on synthetic poses, so it never decides alone.

**Validation, before it grades anything (instrument skepticism).**
1. **In domain:** letter error rate on FSboard test signers (held out); per-letter recall.
2. **Cross domain:** spelled spans in 2M-Flores (exact text known from the gloss), and ASLLRP `fs-` spans (research
   use, internal). Word accuracy and letter error rate. This is real signers in a studio, a different domain from
   phone selfies.
3. **Controls:**
   - Blank or held hand: must read as near-random.
   - Letters shuffled in time.
   - Real clips time-stretched to 2.4 letters/s, our rate: checks that slow real spelling still reads.
4. **Per-letter reliability:** a letter is graded only where the instrument's real recall is ≥ a declared floor.
   Expect weak recall on q, z and x, which are rare in every source.

**Read design (sketch, to be declared before any run).**
- **Words:**
  1. A pinned list of names drawn from the meaning guard's gazetteer hits on c02/c04 train captions.
  2. Pseudo-words of matched length, so a lexicon cannot guess them.
  3. All 26 letters in isolation, plus the double letters.
- **Forms:**
  - K: Rank 1 keyframes.
  - P: the prior's letters, RC0+S as on the meaning-pack branch.
  - R: real FSboard test-signer clips of the same strings where they exist, plus 2M-Flores spans.
  - B: blank.
  - All rendered through the same Blender settings and then MediaPipe.
- **Rates:** 2.4 letters/s (the current plan); 3.5 and 4.5 reported.
- **Primary measure:** letter error rate of K, against the real-video reference R and the blank B, with a word-level
  bootstrap CI.
- **Pass (proposal):**
  - K's letter error rate lower bound is within a declared margin of R.
  - K beats P.
  - Every letter that has instrument reliability is recognised in ≥ 0.5 of its isolated renders.
- **This replaces the copy test for K.** K is not generated by the prior, so "copies of training clips" does not apply.
  Changing the letter rule is an owner decision (Section 5).

**Human check, later:** Deaf raters, Leannah-style, transcribing pseudo-names and real names at 2–3 rates. Only a Deaf
reader can settle the rate (meaning-pack rule §1.5).

## 5. Recommendation and build plan

**Build Rank 1 (keyframes) now, measure it with instrument L1, and keep Rank 2 as its residual refinement once FSboard
is in hand.** Rank 1 needs no GPU and no new licence, and it is deterministic and linguistically controllable. It
replaces the letter route that the data cannot support.

### Week 1, Mac only (nice, 1 BLAS thread, ≤ 3 processes)

1. **Days 1–2, the alphabet spec.**
   - `signtranslator/generation/fingerspelling.py` holds, for each of the 26 letters: per-finger MCP/PIP/DIP flexion,
     abduction and thumb pose, mapped to the 15-joint 6-D rotations; palm orientation; a movement script for J, Z and
     double letters.
   - Unit tests:
     - Forward kinematics gives no self-intersection, measured with the hand graph's `collision_rate`.
     - Joint limits are respected (`project_joint_limits`).
     - The 26 letters differ pairwise.
   - **Internal check only:** classify the 26 authored poses with the existing ASLLVD centroids (`letter_centroids`).
     Expect at least 21 of 26 to classify correctly, allowing for the 5 ambiguous pairs. A miss outside those pairs is
     an authoring bug.
2. **Day 3, stills.**
   - Render 26 Blender stills (EEVEE, `render_avatar.py`'s settings) and save them to R2 `renders/fingerspelling-k0/`
     with `INDEX.json`.
   - Run MediaPipe Hands on them and check each still's hand is detected.
3. **Days 4–5, transitions and timing.**
   - Minimum-jerk joins with per-finger phase offsets and the thumb-delay or finger-flip fixes.
   - `LETTER_TIMING` holds; first and last letters held longer.
   - Wrist drift, and forearm stability measured against real ASLLRP `fs-` spans: wrist speed while spelling (internal).
4. **Days 6–7, composition.** A spelled word becomes one unit in `meaning_pack`'s S path, joined by `core_crossfade`.
   Render a smoke set: 10 names, 10 pseudo-words, at 2.4 letters/s.

### Week 2, needs the owner's Kaggle sign-in for FSboard

5. **Download** FSboard landmarks to a private R2 prefix. Never put them in a public path.
6. **Train L1 on a pod** (estimate under $40 at ≤ $2/h) and run validation steps 1–4.
7. **Declare the read** in Section 4 after review, then run it.
8. **Only then**, if K passes, propose the letter-rule change and an RC0 candidate with S switched on. If K fails on
   specific letters, refine them from FSboard hold-frame fits (Rank 2's data, no generator yet).

### What needs the owner

- **Kaggle sign-in** for FSboard (CC BY 4.0) and FLEURS-ASL (CC BY-SA 4.0). Neither is downloadable without an account.
  The Google ASL Fingerspelling competition also needs rules acceptance; FSboard supersedes it.
- **A letter-rule decision.** Keyframed letters are judged by instrument L1 and later by Deaf readers, not by the
  prior's copy test.
- **Licences:**
  - Whether OpenFS's Non-Commercial Research License may be used for evaluation only (a Google Drive download).
  - Whether CC BY-SA (2M-Flores, FLEURS-ASL) training reaches released weights.
  - ChicagoFSWild states no licence: ask TTIC before any use.
- **A fluent or Deaf reviewer** for the 26 authored handshapes and for the spelling rate. This is the release bar's
  human layer.

## 6. Open points

- FSboard's landmark-only download size, and whether the landmarks can be fetched without the 1.45 TB of video:
  unconfirmed.
- The weights for the FSboard baseline, the Kaggle first place and Lea et al. 2026 (arXiv 2604.07606) are not public,
  as far as found.
- Quinto-Pozos (native rates of 5–8 letters/s) and Huenerfauth 2009 (4.1 letters/s, hard to understand) are known
  through Wheatland et al.'s citations, not from the originals.
