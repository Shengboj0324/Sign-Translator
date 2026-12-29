# Clean retrain and vocabulary plan: a releasable generator by May 2027

Written 2026-12-29 (UTC). This is research and a plan only, done on the Mac with no GPU and no training. R2 was used for listings and small JSON reads (manifests, gloss lists, sentence sets); no motion state, instrument output, draw, C20, reserve, rater draw or test partition was opened. Licence texts were checked on their primary pages without signing in or accepting terms; section 2 lists where that wasn't possible.

**New files (branch `clean-retrain-plan`)**
- `scripts/clean_retrain_vocab.py`: report-only vocabulary study. It reuses `vocab_miss_inventory.py`'s pinned inputs, selection and categories.
- `reports/clean_retrain_vocab.json`: its output, with input SHAs.
- This plan.

Every coverage number below comes from that JSON unless another source is cited.

---

## 0. Summary

1. **What a clean build loses today.** A clean build removes WLASL- and Sem-Lex-supported entries. On the meaning pack's natural set (800 captions, 6,212 content tokens):

   | Selection | Signed today | Signed in a clean build | Change |
   |---|---:|---:|---:|
   | RC0 v4 (R+P) | 53.1% | **46.8%** | −6.3 pts |
   | R+P plus lever L | 61.6% | **54.7%** | −6.9 pts |

   - Most of the loss is the 278 WLASL-only r10 entries ("sign" 25 tokens, "children" 12, "student" 11, "today", "health", "police" …) and the 17 gate-admitted entries, which are all Sem-Lex-only.
   - The changed stratum and How2Sign c02/c04 train captions behave the same way: −6.0/−6.3 and −4.7/−5.1 points.

2. **Clean data can roughly win that back.** Every clean or permission-held source we already hold together reaches **+5.8 points** of natural content tokens. A further 0.9 points needs no data, only a better entry choice ("children" → the clean CHILD entry), and 0.9 points of names have an ASLLRP name sign. The ceiling is then **≈ 62.3%**, about today's R+P+L (61.6%).
   - **The ceiling is vocabulary reach, not signing quality.** Each new word still has to pass a gate.
   - Without 3D-LEX (one take per sign, the weakest rung) the ceiling is ≈ 60.6%.

3. **The "≈20% of dropped words that need a retrain" is mostly not reachable with clean data.** Those are inventory categories (i) gate-refused plus (iii) lexical-only: 611 tokens on natural, 21.0% of the 2,916 R+P drops.
   - **Clean sources:** 174 (28%).
   - **Already in the clean vocabulary:** 38 (6%), a selection fix with no data.
   - **Only Sem-Lex, WLASL, ASL Citizen or ASL Signbank hold them:** 399 (65%). Sem-Lex alone holds 342.

   The largest single coverage lever is therefore a *licence decision*, not data. Admitting the CC BY-NC-SA sources, which would make the weights BY-NC-SA, adds up to **13.4 points** (Sem-Lex) on natural. That is owner action O5 (section 7).

4. **The data a clean build loses is mostly sentence data, not words.** The clean core is How2Sign c02/c04 33.9 h, ASLLVD 2.5 h, RIT 2.7 h and ASLLRP plans 1.9 h: **41.0 h, 30,391 records**, against W14b's 202.7 h (audit §3).
   - Composition never uses the sentence prior; it generates word by word.
   - The decisive unknown is whether the *tokenizer* and the *word samples* suffer without YouTube-ASL's 151 h. That has never been ablated (audit §3). The plan tests it first and cheaply: stage C1 costs about $8, before any expensive read.

5. **The selector.** v3d (ASL Citizen labels, 90% non-releasable clips) is replaced by one of three candidates, all compared on the *same samples* in one declared read:
   - (R) the already-built release-clean recogniser `rc1`, retrained on the clean tokenizer's copies;
   - (E) a training-free exemplar selector, which takes the sample nearest the entry's own real ASLLVD/RIT clips;
   - (P) the prior's PMI rerank, which exists today.

   The rule is the audit's §4.2 non-inferiority rule, extended to three arms.

6. **Cost.** Recommended path about **350 L40S-hours, ≈ $330–420** at $1.09/h. Minimum path ≈ $130–170. At most 5 L40S at once ($5.45/h ≤ $6 cap). Wall clock: Jan 5 – Mar 21 for the build and decision reads. The release-decision read finishes before the main rater read, so raters judge the weights that ship.

7. **Hard dependencies that only the owner can clear** (section 7):
   - **ASLLRP written scope** (O1). Without ASLLRP there are no clean words at all, so this is the critical path.
   - A lawyer's view on NC-SA, C-UDA and YouTube (O2).
   - The PopSign bulk download (O3).
   - The weights licence target (O5).

---

## 1. What each shipped model was trained on (from the repo's records)

All rows come from `reports/release_licence_audit.md` §1–3, which read each `run.json`, scanned each mix record by record and checked the SHA pins. They are restated, not re-derived.

| Model (pin) | Training data | Non-releasable share |
|---|---|---|
| Tokenizer **d2** step 5000 (021ee00a…) ← s8 step 34000 | `round3c-mixed-v1` (004bf659…): YouTube-ASL 99,918 clips **151.2 of 190.3 h**, How2Sign 18,289 (33.9 h, weight 2), ASLLVD 5,156, ASLLRP plans 1,652 | 79% of hours |
| Prior **W14b** step 30000 (0a689471…) ← F12 ← L11c; byte-level text encoder from scratch | `round14b-mixed-v1` (710a3941…), 157,458 records: YouTube-ASL 151.2 of 202.7 h, Sem-Lex 26,698, WLASL 1,045, How2Sign 18,289, RIT 5,295, ASLLVD 5,155, ASLLRP plans 1,652. Weights ASLLVD/RIT/WLASL 3, Sem-Lex 2 | ≈ 80% of hours; every warm start carries YouTube |
| Selector **v3d** step 12000 (0c6c10e2…) | ASL Citizen 39,253, Sem-Lex 17,562, WLASL 2,297, ASLLVD 2,447, RIT 3,924; label space = 2,731 ASL Citizen glosses; half its views are d2 copies | 90.3% of clips |
| Vocabulary **r10** (2,378 entries) | Train records of ASLLVD, RIT and WLASL. By support: ASLLVD+RIT 1,072; ASLLVD 433; ASLLVD+RIT+WLASL 396; **WLASL only 278**; ASLLVD+WLASL 144; RIT 47; RIT+WLASL 8 (`clean_retrain_vocab.json` → `vocabulary.r10_by_support`, matches audit) | 278 entries |
| r14b generator entries (6,150) | **3,772 are Sem-Lex-only** and 94 WLASL-only (`r14b_by_support`). Gate v1 admitted 17 extra entries into RC0 v4; **all 17 are Sem-Lex-only** (`admitted_by_support`) | — |
| Stage-2 timing model 42389ca4 | ASLLRP plus the ASL Citizen gloss map plus ASL-LEX | refit (CPU) |
| Gaze channels in the How2Sign states | MPIIFaceGaze calibration, CC BY-NC-SA | lawyer, or drop the channels |

**Clean in the build today** (audit): the length predictor (How2Sign), selection and composition code, the locus constants, the avatar (CC0) and the gains data (refit per tokenizer).

**Instruments** (v1 back-translator, v2 recogniser, parent, mirror) are not shipped. Two biases matter for the decision read:
- v1's parent was trained on UWB YouTube-ASL keypoints, so it is likely to *favour* the YouTube-trained official arm;
- v2 shares ASLLVD signers with any clean selector.

Both are declared in section 5.

---

## 2. Candidate data, with licences

`L` = verified on the primary page (URL), `R` = as recorded in this repo, `U` = unverified. "Held" = already in private R2 (listings in section 2.2).

### 2.1 Licence table

| Source | Licence (status) | Commercial / derivatives / SA | Trained weights | Held in R2? | Verdict for a CC BY-NC weights release |
|---|---|---|---|---|---|
| **How2Sign** | CC BY-NC 4.0 (L: how2sign.github.io) | NC / yes / no | allowed under NC | yes (`how2sign-public/`, `how2sign-raw/`, two-view states) | **Clean core** (c02/c04 train only) |
| **ASLLRP / DAI 2 / ASLLVD / RIT / Sign Bank** | BU "DAI terms" (L: bu.edu/asllrp/dai-terms.html): no commercial use or redistribution without permission | — | Neidle's written YES (2026-10-23) for NC weights trained *in part* on ASLLRP; attribution review required; **scope for this generator, the entry list and name signs not yet asked** (model card §3) | yes (`asllrp-dai2-v1/`: ASLLVD citation 172 GB, RIT citation 20.7 GB, continuous 6.8 GB, RIT sentences 1.2 GB; derived manifests) | **Clean core, conditional on O1** |
| **PopSign ASL v1.0** | CC BY 4.0 (L: signdata.cc.gatech.edu/view/datasets/popsign_v1_0/) | yes / yes / no | silent (permitted) | **no**: one sample (`popsign-v1/`, "zebra"); bulk 1.1 TB (200,686 videos, 47 signers, 250 signs) | **Clean**; download is O3 |
| **Kaggle asl-signs 2023** (ISLR) | rules: CC BY 4.0 for any purpose; rule 7.B forbids passing raw data to non-participants (L via Kaggle's public API) | yes / yes / no | silent; weights are not raw data | **yes**: `asl-signs-2023-v1/raw/` 94,477 landmark files (56.4 GB), 21 participants, 250 signs (owner accepted the rules) | **Clean** for weights; never redistribute the files |
| **3D-LEX v1.0 (ASL)** | CC BY 4.0 (L: arXiv 2409.01901; OSF g7u9c) | yes / yes / no | permitted | **yes** (`3d-lex-v1.0-asl/`, 11.8 GB; canonical states v4, 612 objects): 611 of 1,000 signs pass skeleton validation; one take per sign; 2 performer groups in our manifest; `phase_exit_approved: false` | **Clean**, low weight (one take) |
| **ASL-LEX 2.0** | CC BY 4.0 for the data on the download page and OSF zpha4; the site footer says CC BY-NC; **videos © ASL-LEX.org** (L) | data yes | — | CSVs only (`asl-lex-2.0/`) | **Metadata only** (concept map, phonology). No motion source |
| **FSboard** | CC BY 4.0 (L: Kaggle googleai/fsboard) | yes / yes / no | silent; asks for no deepfakes of signers | yes (`fsboard-v1/` 134.5 GB landmarks; hold-out) | **Clean** for fingerspelling (grader and letters); not lexical |
| **Studio Galt sign-language mocap archive** | CC0-1.0 (L: GitHub; HF StudioGaltMocap/sign-language-mocap-archive) | yes / yes / no | unrestricted | **no** (catalog CSV ≈ 2.7k rows; FBX/glTF) | **Clean licence, unknown quality**: the maker states he is hearing, with incomplete ASL; audit status unclear. Only after a Deaf review (O4) |
| **2M-Flores-ASL** | CC BY-SA 4.0 (L: HF card) | yes / yes / **SA** | adaptations must be BY-SA; **cannot combine with How2Sign's NC** in one weight set | yes (326 GB; states extract-v2) | **Evaluation only** (as today) |
| **FLEURS-ASL** | CC BY-SA 4.0 (L) | SA | as above | yes (`fleurs-asl-v1/`) | **Evaluation only** |
| **Sem-Lex** | CC BY-NC-SA 4.0 (L: the publisher's form) | NC / yes / **SA** | NC-SA weights possible | yes (HF mirror; the publisher never sent it) | **Tier B**: only if the weights are BY-NC-SA (O5) and provenance is confirmed (O6) |
| **ASL Signbank** (aslsignbank.com) | CC BY-NC-SA 4.0 (L) | NC / yes / SA | NC-SA | ECV gloss list only | **Tier B**; the concept map's ECV rows are already flagged (audit §2a) |
| **SignAvatars** | non-commercial research only (form); no LICENSE file; built on How2Sign (L) | NC / U / U | U | yes (28.3 GB) | **Not in a build** (instrument and research only) |
| **WLASL** | C-UDA 1.0 plus the site's "no commercial use"; C-UDA §5.5 treats trained models as unrestricted "Results" (L) | NC | possibly allowed | yes (6,381 states) | **Tier B, lawyer question**: videos belong to third-party sites |
| **YouTube-ASL / SL-25** | ID lists CC BY 4.0 (R: authors' reply 10-29; L: repo code Apache-2.0); videos under YouTube's ToS | — | the authors said weights may be released with attribution, but no raw video or feature sets | yes | **Tier B, lawyer question** (ToS / DMCA §1201, audit) |
| **ASL Citizen**, **ASL STEM Wiki** | Microsoft Research licence: NC, no distribution of data or modifications (L) | — | silent; Microsoft did not answer (ipla@ route unconfirmed) | yes | **No** |
| **OpenASL** | CC BY-NC-ND 4.0 (L) | ND | no | TSV only | **No** |
| **NVIDIA ASL 1000 / Signs** | NVIDIA data licence: purpose-limited, no distribution, no open-source licensing, revocable (L) | — | — | no | **No** |
| **MS-ASL** | U (no licence on its pages; YouTube-sourced) | U | U | zip only | **No** until verified |
| **ChicagoFSWild(+)** | no licence stated (L) | — | — | no | **No** |
| **MediaPipe Tasks models** (state extraction) | U (audit: untraced) | — | — | — | check before release (code-path dependency) |
| **Sapiens-1B** keypoints | CC BY-NC 4.0 (R) | NC | NC | — | fine for an NC release (credit) |

**Licence arithmetic.**
- How2Sign is NC, so the weights are at most **CC BY-NC**.
- Any BY-SA source (2M-Flores, FLEURS) cannot be mixed in, because BY-SA adaptations must stay BY-SA and NC is not a BY-SA-compatible licence.
- BY-NC-SA sources (Sem-Lex, Signbank, possibly SignAvatars and MPIIFaceGaze) *can* be mixed in if the weights become **CC BY-NC-SA**. That is a real option to put to the lawyer, not a default.

### 2.2 R2 holdings checked (listings only, 2026-12-29)

- `acquisition/2026-10-17-v1/` holds:
  - 3d-lex-v1.0-asl, asl-citizen-v1, asl-fingerspelling-2023-v1, asl-lex-2.0, asl-signbank (ECV only), asl-signs-2023-v1 (94,575 objects), asllrp-dai2-v1;
  - fleurs-asl-v1, fsboard-v1 / holdout / devvideo / g0video, gaze-mpiifacegaze, how2sign-public, how2sign-raw;
  - ms-asl-v1 (zip), openhands-v1-poses, **popsign-v1 (4 objects: one sample)**, sem-lex-mirror-v1, wlasl-v0.3, youtube-asl-v1, youtube-asl-uwb-keypoints-v1, cokely-afs-parallel-corpus, sapa-main, cmu-panoptic.
- `acquisition/2026-10-30-v1/` holds 2m-flores-asl, asl-stem-wiki, openasl-v1 (metadata), signavatars, smplx-v1.1 and youtube-sl-25.
- Derived states exist for ASLLVD signs (`derived/asllrp-dai2-v1/asllvd-sign-videos/`), RIT citation (v2), ASLLRP continuous utterances, 3D-LEX canonical v1–v4, WLASL and 2M-Flores. No PopSign states exist. asl-signs has a landmark cache (`cache-v1/`) but no states in our convention.

---

## 3. Vocabulary: what each clean source adds

### 3.1 Method

`scripts/clean_retrain_vocab.py` rebuilds RC0 v4's selection (R+P) and R+P+L exactly as `vocab_miss_inventory.py` does, from the same pinned inputs. It checks them against the stored `entries.json` on all 1,631 sentences. Then, for every content token:

1. **Is it signed by a clean entry?** A clean entry is an r10 entry with at least one ASLLVD or RIT train clip; there are 2,100.
2. **If not, the ladder.** Each token goes to the first rung that holds one of its lemma forms (the inventory's `lemma_forms`):
   - **(0)** a form already in the clean vocabulary (selection, gate or modality drop; no data needed);
   - **(1)** any label or `/`-alternate of an ASLLVD/RIT clip we hold. "BUSY/BUSINESS" gives *business*; the text manifest kept only the first alternate and dropped 583 compound, name and classifier labels. This rung includes val/test-only glosses, which need a documented re-partition;
   - **(2)** ASLLRP continuous-signing tokens with at least 2 occurrences: 15,041 tokens, 1,352 glosses in `signbank-v1/utterances.json`;
   - **(3)** the rest of the ASLLRP Sign Bank lexicon;
   - **(4)** PopSign / asl-signs (250);
   - **(5)** 3D-LEX (the 611 validated);
   - otherwise, which research-only list holds it (Sem-Lex, WLASL, ASL Citizen, Signbank ECV, ASL-LEX), or none.
3. **Names** go to "ASLLRP name sign held" (`ns-` glosses: America, Texas, Gallaudet, Washington, Philadelphia …) or to fingerspelling.

**Caveat.** Matching is by English label, so homonyms and one-sign-many-words make every number an **upper bound on reach**. Only a gate can say whether a generated sign is recognisable.

**New forms each source adds beyond the 2,100 clean entries:**

| Source | New forms |
|---|---:|
| ASLLVD/RIT labels and alternates | 119 |
| Continuous tokens (≥ 2) | 183 |
| Sign Bank lexicon | 462 |
| PopSign/asl-signs | 84 |
| 3D-LEX | 138 |

### 3.2 Results (share of all content tokens)

| | natural (800; 6,212) | changed (831; 7,125) | How2Sign c02/c04 train (17,938; 141,901) |
|---|---:|---:|---:|
| Signed today, R+P / R+P+L | 53.1 / 61.6 | 56.7 / 63.9 | 63.7 / 68.4 |
| **Signed in a clean build**, R+P / R+P+L | **46.8 / 54.7** | **50.7 / 57.6** | **59.0 / 63.3** |
| (0) in the clean vocabulary, no data | +0.9 | +0.8 | +1.1 |
| (1) ASLLVD/RIT labels and alternates | +1.6 | +1.6 | +1.7 |
| (2) ASLLRP continuous tokens ≥ 2 | +1.5 | +1.6 | +1.1 |
| (3) ASLLRP Sign Bank lexicon (rest) | +0.7 | +0.6 | +0.9 |
| (4) PopSign / asl-signs 250 | +0.3 | +0.3 | +0.6 |
| (5) 3D-LEX 611 | +1.7 | +2.1 | +2.3 |
| Names with an ASLLRP name sign | +0.9 | +0.8 | +0.1 |
| **Clean ceiling** (sum) | **62.3** | **65.4** | **71.1** |
| Names left to fingerspelling | 11.8 | 10.8 | 2.1 |
| Held only by research-only / NC-SA lists | 14.8 (Sem-Lex in 13.4) | 13.4 (11.8) | 15.2 (14.2) |
| No source at all (case, however, website, numbers …) | 11.0 | 10.4 | 11.5 |

**Words each rung reaches (natural, by tokens):**

| Rung | Top words |
|---|---|
| (0) | child 15 (selected as WLASL "children" today) |
| (1) | share 22, involve 14, topic 6, business 5, level, close, interest, technology |
| (2) | sign 20, different 16, mean 12, student 11, bill 9, role 6 |
| (3) | call 14, staff 6, specific 4 |
| (4) | police 9, pen, pool, chair |
| (5) | event 11, sure 8, today 7, health 7, month 7, parent 6, teacher 5 |
| Research-only only | need 19, interpreter 17, access 14, video 18, issue, own, thank, officer |

### 3.3 The "retrain" categories against clean data (natural; inventory categories with lever L)

| Inventory category | Tokens | (0) no data | Clean rungs (1)–(5) | Research-only lists only | None |
|---|---:|---:|---:|---:|---:|
| (i) gate-refused generator entry | 296 | 3 | 138 (3D-LEX 66, ASLLVD/RIT alternates 40, continuous 19, lexicon 10, PopSign 3) | 155 | 0 |
| (iii) lexical-only gloss | 315 | 35 | 36 | 244 | 0 |
| **(i)+(iii)** | **611 (21.0% of drops)** | **38** | **174** | **399** | 0 |
| (ii) never-gated generator entry | 541 | 2 | 50 | 319 | 0 |
| (vi) unavailable | 675 | 0 | 0 | 0 | 675 |

- In the clean build, (i) and (ii) no longer exist as generator entries: they were Sem-Lex/WLASL entries.
- Lever L's targets survive almost entirely: 493 of 529 L-closed tokens still map to a clean entry.

### 3.4 Quality of the clean sources

| Source | Signers | 3D / framing | Clips per sign | Main risk |
|---|---|---|---|---|
| How2Sign c02/c04 | 3 (signers 5, 8, 4) | two-camera triangulated states; full upper body, studio | sentences, no glosses | few signers; no words |
| ASLLVD | 4 train (val 1, test 1) | one camera (cam1); hands about 54 px, 1.5–2× smaller than D20 (W1 §5) | median ≈ 2–3 | small hands, single view |
| RIT citation | 10 train | one camera; 280 utterances have a side view | ≈ 5 | — |
| ASLLRP continuous | about 4 | one camera, in-sentence (coarticulated, shorter) | 2–20 tokens | spans annotated, but reduced forms |
| asl-signs (held) / PopSign | 21 / 47 | **phone selfie**; legacy Holistic landmarks with the known colour-swap bug (hands found about 50–70% of frames; `asl_signs_2023_characterisation.json` presence median 0.70), image-normalised xyz, elbows often out of frame, clips median 0.7 s | ≈ 380 | needs the Holistic → world adapter (the Sem-Lex path). **Its regressors must be retrained on How2Sign c02/c04 only before they enter a clean build** (verify regressor v2 `0953cd2c…`'s data). Body channels must be part-masked |
| 3D-LEX | 2 performer groups (paper: 4 signers) | marker mocap plus gloves | **1 take** | memorisation: the fingerspelling lesson (letters learned from about 2 clips fail copy tests) |
| Studio Galt | unknown | Xsens plus gloves | 1–2 | not Deaf-validated |

**Reading.** Rungs (1)–(3) are the strongest: ASLLRP clips of signers already in the mix, with linguist-annotated labels. Rung (4) brings many signers but poor framing and a 250-word child vocabulary. Rung (5) is the largest by reach (+1.7) but the weakest by evidence, so in the main build it serves as reference material (gate and exemplar) rather than training data (section 4.2).

---

## 4. The clean retrain design

### 4.1 Data mixes (one builder, `--release-clean` refusal everywhere)

| Mix | Contents | Train hours (records) | Role |
|---|---|---|---|
| **clean-core-v1** | How2Sign two-view c02/c04 train; ASLLVD `asllvd-text-v1` train; RIT `rit-text-r6` train; ASLLRP plans `asllrp-dai2-plan-v2` train. All from round10's own records (ccfd10b8…), so states and splits are unchanged | **41.0 h (30,391)** (audit §3) | Tokenizer T-c; prior P0 |
| **clean-plus-v1** | clean-core plus: (1) **alternate-label records**: extra text records pointing at the same ASLLVD/RIT train states (0 h new motion); (2) **ASLLRP continuous segments** cut from the stored utterance states at the annotated spans (train utterances only; ≥ 2 tokens per gloss); (3) **asl-signs** (adapter, part-masked body, weight ≤ 1) if gate A0 passes; (4) **How2Sign c02/c04 mono states** for the 8,915 clips whose sessions failed the two-view gate (about 16.6 h, UNVERIFIED: the data-ceiling draft) | about 41 + 20–25 (asl-signs, estimated from quartiles; UNVERIFIED) + ≈ 16.6 | Prior P1 |
| Excluded everywhere | YouTube-ASL, Sem-Lex, WLASL, ASL Citizen, STEM Wiki, SignAvatars, 2M-Flores, FLEURS, OpenASL; How2Sign c00/c01/c03/c05/test/heldout_official; every val/test partition except documented val-only-gloss moves (rung 1) | — | — |

**Fix in the builder:** the mix `license` field must name How2Sign (audit's metadata gap).

**Gaze:** drop `left_gaze`/`right_gaze` from T-c and the priors unless O2 clears MPIIFaceGaze's share-alike. The avatar then uses a rule-based gaze.

### 4.2 Models to retrain

| Block | Recipe | Clean replacement | L40S h |
|---|---|---|---|
| **Tokenizer** | `train_motion_tokens.py --architecture rvq`, s8 recipe 39k steps, then the d2 fine-tune 15k steps (`--corpus-weight how2sign=2`, conform to How2Sign); gains refit with `fit_tokenizer_gains.py` (CPU) | **T-c** on clean-core; T-c+ (with asl-signs hands and face) only if A0 passes | 4.7 + 0.8 + checks 1.5 ≈ **7** |
| **Prior** | W14b's recipe from scratch: history dropout 0.5, part-valid loss, ASLLVD/RIT weight 3; byte-level text encoder (the round-4 text-encoder pilot was rejected, so keep it). A 60k-step run as F12 (9.2 h), then a 30k continuation as W14b (4.4 h) | **P0** (clean-core) and **P1** (clean-plus) in parallel | 2 × ≈ 14 ≈ **28** |
| **Vocabulary** | `training_vocabulary` over the clean isolated corpora plus the alternate and continuous corpora | **r-clean**: 2,100 plus the gated new entries | 0 |
| **Selector** | see 4.3 | R / E / P | **5–6** |
| **Gate** | `vocab_gate.py` G0–G4 rebuilt on the clean selector's labels. G2's v2 is an ASL Citizen-trained instrument, so in the clean gate G2 becomes report-only and the admitted list never depends on it | gate-clean | 2 × ≈ 5 ≈ **10** |
| **Stage-2 timing** | `round15_stage2_fit.fit_model` without `citizen_map` and ASL-LEX; re-pin every `42389ca4` use | refit | 0 (CPU) |
| **Concept map** | rebuild from ASL-LEX 2.0 (CC BY reading) plus ASLLRP alternates only; drop the Signbank-ECV rows unless O2/O5 allow them | concept map v3-clean | 0 |

### 4.3 Replacing v3d

All three candidates read the **same 16 samples per entry**. `round20_word_cache.py --alt-recognizer-run` already writes two caches from one generation; extend it to N choosers.

- **R: `rc1` recipe** (built and tested: `train_sign_recognizer.py --release-clean`, `recognizer_corpora.RELEASE_LABELLED_CORPORA`).
  - Trained on ASLLVD+RIT train, with entry labels plus the alternate labels.
  - Optionally plus asl-signs for its 250 labels (more signers per label; flagged as a selfie domain).
  - Real clips plus **T-c-decoded copies** at p 0.5. Add T-c to `RELEASE_CLEAN_TOKENIZERS` only after gate T.
- **E: exemplar selector** (new, training-free; about 150 lines plus tests).
  - Score = negative mean DTW distance, over hand and arm features, from a sample to the entry's real train clips.
  - Copy guard: refuse a sample whose nearest-clip distance falls below the 5th percentile of the clips' own leave-one-out distances, so the selector cannot pick memorised copies.
  - Covers every entry with ≥ 1 clip, which is more than R's label coverage.
- **P: prior PMI rerank** (`rerank.word_pmi`, exists).
- **None (a0)** is the floor: 1.943 against 2.328 for best-of-16 on D20 (audit).

`train_text_motion_retrieval.py` (a TMR-style model) could be a fourth arm trained on clean pairs. It is held back unless R and E both fail, because it adds a training run and a new instrument.

### 4.4 Code to write (Mac; each off by default, tested, independently reviewed)

1. `scripts/build_clean_mix.py`:
   - builds clean-core and clean-plus from round10 records plus the new corpora;
   - refuses any corpus outside an extended `RELEASABLE_CORPORA`;
   - writes `license` per corpus, How2Sign included.
2. `scripts/build_asllrp_alternates.py` (rung 1) and `scripts/build_asllrp_continuous_segments.py` (rung 2: span cut from stored utterance states; train utterances only; refuses test).
3. A `--release-clean` flag on `train_motion_tokens.py`, both stages:
   - refuses non-releasable corpora and non-clean `--init-key` / `--tokenizer-key`;
   - writes a `data.release` block, as the recogniser does.
4. `signtranslator/generation/exemplar_selector.py` (E) and N-chooser support in `round20_word_cache.py`.
5. Clean gate mode in `vocab_gate.py`: entry labels, G2 report-only.
6. Stage-2 refit pin swap; concept map v3-clean.
7. `build_model_card.py`:
   - a release provenance block per corpus;
   - Neidle's per-dataset citations;
   - How2Sign, PopSign/asl-signs, 3D-LEX and FSboard CC BY credits;
   - the Sapiens NC notice.
8. asl-signs adapter: retrain the Holistic → world regressors on How2Sign c02/c04 only, then run the Sem-Lex declared gate (v2-paired, lower bound > −0.05) as gate **A0**.

---

## 5. Evaluation gates (to be declared, each with its SHA, before its read)

The style is the project's: fixed thresholds, paired designs, two-way bootstrap plus a t interval, once-only and write-once results, and an independent review before declaring.

| Gate | When | Pass condition (draft) | Fail means |
|---|---|---|---|
| **A0 adapter** | before asl-signs enters P1 | the Sem-Lex gate-v2 design: v2 paired top-5 (adapter against our extraction on the same clips) lower bound > −0.05; hand presence after the adapter ≥ 0.6 | P1 trains without asl-signs |
| **T tokenizer** | after T-c | (a) round trip of real two-view D20-free: v1 likelihood margin ≥ d2's − 0.024 nats and BLEU ≥ d2's − 0.50 (d2 today: +0.188 nats, 4.124 BLEU on D20); (b) ASLLRP domain check: blink ratio within [0.8, 1.25] (the round-1 How2Sign-only tokenizer failed at 1.91×); (c) recognisability: v2 top-5 on round-tripped ASLLVD/RIT val within −0.05 of d2's | **Stop** (about $8 spent): YouTube's hours matter for the codes. Options: T-c+ with asl-signs, longer s8, or the owner's tier-B decision |
| **P prior** | after P0/P1, before reads | (a) entry recognisability: v2 top-5 median of the 16 samples ≥ 0.9 × W14b's on the clean entries (W14b official median 0.961); (b) **copy check**: share of samples whose nearest train clip is closer than the clip's own leave-one-out nearest ≤ W14b's + 0.05 (a memorisation guard, since the data is 5× smaller with few signers); (c) wrist speed of generated words inside the real-signer span (the L-confirm side rule) | the prior variant is dropped |
| **S selector** | caches of the clean prior on D20-free (240, `d20-free.json` 44bdb083…), 16 fresh draws | audit §4.2: precondition (top-5 ≥ 0.50 on own gate clips) for R; then each arm against **P** (the prior's own PMI, the only arm available in any clean build). Pass when the margin lower bound ≥ −0.024 nats and BLEU ≥ −0.50, plus the v2 spotting guard and the wrist side rule. Pick the best passing arm by point estimate, declared order R > E > P on ties | ship P |
| **V clean gate** | gate-clean over r-clean plus new entries | G1–G4 thresholds of `vocabulary_expansion.GATE`, re-derived from the clean prior's official entries (10th/90th percentiles), G2 report-only | entry not admitted |
| **D dev read** | D20-free, 8 draws per arm | P0 against P1 against the official (stored W5 draws restricted to D20-free if the pins allow, else fresh); report-only, chooses P0 or P1 | — |
| **R release decision** | the **fresh held-out set** (the companion plan `reports/research/fresh_eval_set_plan.md`; D20 is spent as a dev set), once, 16 draws | the clean system (clean tokenizer, prior, selector, gated vocabulary, refit stage-2, L on concept map v3-clean) against the official RC (v4 or v5): non-inferiority on the v1 margin at predicted timing (−0.024 nats, two-way and t), BLEU (−0.50), the v2 spotting guard (−0.02), the wrist side rule (δ = 2.5% of span). Content-word coverage reported. **Declared biases:** v1's parent is YouTube-trained, so the read is conservative against the clean arm; v2 shares ASLLVD signers | the public release ships code, evaluation and avatar demos without weights (target A minus weights), and the clean weights stay internal |
| **M memorisation / identity** | before publishing | (a) the copy check on 1,000 fresh word samples; (b) a signer-identification probe: a classifier trained on real clips must not name the training signer from generated words above its rate on held-out real clips + 0.05 | do not publish the weights |

Rater link: if gate R passes before 03-21, the main rater read (road plan phase 5) uses the clean build, so the human result describes the shipped weights. Otherwise the rater read keeps the official RC, and the model card says the public weights are unrated.

---

## 6. Cost and timeline

L40S at $1.09/h. At most 5 pods at once, $5.45/h, under the $6 cap. Rates come from the stored logs (audit §3):
- s8 39k steps 4.65 h; d2 15k steps 0.78 h; F12 60k steps 9.2 h; W14b 30k steps 4.4 h;
- caches 2,892 samples/h per L40S;
- composition 0.35 h per arm-draw on 240 sentences, 0.72 h on 500.

| Stage | Work | L40S h | $ |
|---|---|---:|---:|
| C0 | Mac: builders, refits, adapter regressors (CPU), tests, reviews | 0 | 0 (CPU pod for segments and copies about $2) |
| C1 | T-c (s8c + d2c), gains, gate T; T-c copies for R (CPU) | 7 | 8 |
| C2 | P0 and P1 (2 × 14 h), smoke runs | 29 | 32 |
| C3 | R training (4 h); gate-clean × 2 (10 h) | 14 | 15 |
| C4 | Gate S: 16 draws × 472 entries × 16 samples ÷ 2,892 ≈ 42 h of caches, plus 4 arms × 16 × 0.35 h ≈ 22 h | 64 | 70 |
| C5 | Gate D: 2 clean arms × 8 draws × (2.6 + 0.35) h | 47 | 51 |
| C6 | Gate R on the fresh set: 2 arms × 16 draws × about 5.7 h (≈ 900 entries × 16 ÷ 2,892 + 0.72); size depends on the fresh set | 182 | 199 |
| C7 | Gate M, model card, packaging | 3 | 3 |
| **Recommended total** | | **≈ 346** | **≈ $380** (range $330–420 with reruns of one smoke or one draw) |
| Minimum path | T-c, P0 only, R only with precondition, gate S at 8 draws, gate R at 8 draws on D20-free (no fresh set) | ≈ 125–155 | ≈ $135–170 |

The audit's $80–140 covered training and one selector read. This estimate is larger mainly because of the release-decision read on a fresh set (C6), which a public weights release should not skip.

**Timeline**, fitted to "Road to May 2027":

| Dates (UTC) | Work | Decision at end |
|---|---|---|
| 12-29 → 01-04 | C0 code plus reviews; owner actions O1–O5 sent or decided | O1 answered? (critical path) |
| 01-05 → 01-11 | C1 tokenizer, gate T; A0 adapter gate (CPU plus 1 pod) | Stop if T fails |
| 01-12 → 01-18 | C2 P0/P1; gate P; R training; gate-clean | — |
| 01-19 → 02-01 | C4 gate S; C5 gate D | selector and prior chosen |
| 02-02 → 02-28 | port adopted levers (L, P, T*, W5 cap, NMM layer: code and rules, re-pinned to the clean build); concept map v3-clean; one spare retrain slot if gate P or S needs a fix | clean RC candidate frozen by 02-28 |
| 03-01 → 03-21 | C6 release-decision read (fresh set, once); C7 gate M; send the attribution text to ASLLRP for review (Neidle's condition) | clean weights go/no-go; the rater read uses the clean build if go |
| 03-22 → 04-18 | main rater read (road phase 5); model card, licences, notices | — |
| 04-19 → 05-01 | test partition once (road phase 6); release | public release |

Running the pods for C1–C6 takes about 4–5 days of wall clock in total. The schedule is set by the reviews, the declarations and the owner's answers, not by GPU time.

---

## 7. Owner actions (things I cannot do)

| # | Action | Why | Blocks |
|---|---|---|---|
| **O1** | Ask Carol Neidle (ASLLRP) for **written scope**: NC release of *this* generator's weights trained on DAI 2 (ASLLVD, RIT, continuous); shipping the entry list derived from Sign Bank labels, including alternates and `ns-` name signs; continuous-signing segments as training data; and the attribution text for her review | Neidle's YES covered an earlier planner build; the model card says this generator was not asked; the audit says the entry list needs scope | **Everything**: there are no clean words without ASLLRP |
| **O2** | Lawyer questions: (a) BY-NC-SA weights admitting Sem-Lex, Signbank and SignAvatars; (b) WLASL under C-UDA §5.5 ("Results"); (c) YouTube-ASL (authors' OK against ToS/§1201); (d) MPIIFaceGaze share-alike in the gaze channels; (e) the Kaggle asl-signs no-redistribution rule against weights; (f) ASL-LEX footer NC against the download page's BY; (g) MediaPipe Tasks model licences | tier-B sources (up to +13.4 points from Sem-Lex alone) | P1 scope, gaze, concept map |
| **O3** | Approve the **PopSign v1** bulk download (CC BY 4.0, no stated gate, 1.1 TB of video, 47 signers), extracted on pods with our pipeline, which is better than the buggy Kaggle landmarks | doubles signers for 250 words; our own extraction fixes the colour-swap and hand-presence problem | optional rung 4 upgrade |
| **O4** | Approve fetching the **Studio Galt CC0** catalog (and later the motions) for a **Deaf reviewer's check** before any use | CC0 with about 2.2k signs, but made by a hearing, non-native signer and not audited | optional |
| **O5** | Choose the weights licence target: **CC BY-NC 4.0** (clean core, the default here) or **CC BY-NC-SA 4.0** (admits the NC-SA sources if O2 agrees) | decides tier B | P1 scope |
| **O6** | If O5 = NC-SA: get Sem-Lex's publisher to confirm the data (we hold an unofficial HF mirror; the authors never replied) | provenance | Sem-Lex use |

Any email for O1 or O6 needs the owner's approval before it is sent, and I have drafted none.

---

## 8. Risks

1. **Quality drop from losing YouTube-ASL** (79% of tokenizer hours). It is unmeasured.
   - Mitigation: gate T is the first, $8 step.
   - The a1 oracle helps: real clean-corpus clips composed read 2.219 against 2.328 for generated words on D20, so the word level is not the bottleneck.
2. **Few signers** (about 3 How2Sign, 4 ASLLVD, 10 RIT, 4 continuous) bring memorisation and signer identifiability. Gate P(b) and gate M guard this.
3. **The selector gain shrinks** (v3d's best-of-16: +0.048 nats, +0.385 BLEU over one sample). Gate S keeps the best clean arm; E covers more entries than R.
4. **The 3D-LEX and PopSign domain** (mocap and selfie) can teach unnatural or cut-off arms. Use part-masks and low weights. Both stay out of the tokenizer unless gate T+ passes.
5. **The ASLLRP permission** is the single point of failure (O1).
6. **Instrument bias:** v1's parent is YouTube-trained, so gate R is conservative against the clean build, and a fail may be partly instrument. That is disclosed, and it is not a reason to relax a threshold.
7. **Time:** the clean build competes with the official track for the same reviewers and the $6/h budget. If gate R cannot run before 03-21, the release ships without weights (target A minus weights), as the model card already says.
8. **Coverage is not comprehension:** v1 recovers a signed content word in 13.6% of draws (lever L report). +5.8 points of reach is an upper bound, and only raters can judge signs.
9. **Label matching** by English form over-counts reach: homonyms, and the concept map's borderline mappings (`concept_map_signer_check.md`).

---

## 9. Reproduction

```
# pinned inputs as vocab_miss_inventory.py (FILES), plus, from R2 acquisition/2026-10-17-v1/:
#   derived/asllrp-dai2-v1/asllvd-sign-manifest-v1/manifest.json -> asllvd_sign.json
#   derived/asllrp-dai2-v1/rit-sign-manifest-v2/manifest.json   -> rit_sign.json
#   derived/signbank-v1/utterances.json                         -> utterances.json
#   asl-signs-2023-v1/raw/sign_to_prediction_index_map.json     -> aslsigns_map.json
#   derived/3d-lex-corpus-manifest-v2/manifest.json             -> 3dlex_manifest.json
# cache dir: the meaning pack read's set-*.json and entries.json (no draw shards)
python scripts/clean_retrain_vocab.py --cache-dir C --data-dir D --output-file reports/clean_retrain_vocab.json
```

- The run took 36 s on the Mac (one BLAS thread, `nice`).
- The extra inputs' SHA-256s are recorded in the JSON (`extra_inputs`).
- The pinned inputs are checked by `vocab_miss_inventory.read_files`.
- The sentence sets are checked by `load_sets`, and the selection by `check_selection`.
