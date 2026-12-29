# Commissioned sign recordings: plan (A7)

Written 2026-12-29 (UTC). The owner approved pursuing A7 (relayed 2026-12-29). This is a plan only: nothing has been recruited, built or spent.

The plan rests on these files:
- `reports/research/data_needs_and_sources.md` (sections 1.3–1.5);
- `reports/research/commissioned_sign_list.csv`, written by `scripts/commissioned_sign_list.py` from the pinned inputs of `data_needs_curve.py`.

## 0. Summary

**What.** Record **982 priority signs (P1)** from **8–16 Deaf signers each**, framed like a studio, with consent that covers releasing a CC BY-NC-SA 4.0 model. An optional extension adds **497 more (P2)**.
- P1 is the set the clean coverage target needs: the 70% sets of the natural captions and the How2Sign captions.
- Today's clean data (ASLLVD + RIT) has fewer than 8 signers for every sign on the list, and no clip at all for 450 of them.

**Why.** Vocabulary gate v1 says a generated sign passes about 87% of the time with 8 studio-framed signers and about 95% with 16. It passes about 21% with 1 signer and about 70% with 4.

**Projected expected gate-passing share of non-name content words** (studio fit; same assumptions as the data-needs report):

| Scenario | Natural set | How2Sign captions |
|---|---:|---:|
| Clean data today | 37.3% | 42.9% |
| + 8 new signers on P1 | **67.2%** | **71.6%** |
| + 16 new signers on P1 | **70.6%** | 75.0% |
| + 16 new signers on P1 + P2 | **76.9%** | 79.4% |

These projections come from an across-entry fit, not a measurement. The pilot's own extraction and a gate on the first recorded signs replace them (section 7).

**Cost at $35/h** (section 5):

| Option | Cost |
|---|---:|
| 8 signers × P1 | ≈ $2.75k |
| **16 signers × P1 (recommended)** | **≈ $4.4k** |
| 16 signers × (P1 + P2) | ≈ $5.7k |

Compute and storage are under $50.

**When.** About 7 weeks from the go to data in the store. The first 8 signers can feed a clean prior before the March release-decision read (section 8).

---

## 1. Target sign list (`reports/research/commissioned_sign_list.csv`)

Each row gives:
- the priority (P1/P2) and the English lemma;
- token counts on the natural set and on How2Sign train captions;
- the clean signers held (distinct ASLLVD/RIT train performers for a matching entry);
- the takes needed to reach 8 and 16 signers;
- the reference sources that hold an English-matching sign;
- a linguist flag.

**Rules.**
- **P1:** the lemma is among the ideal curve's top-N for 70% coverage on the natural set (889) or on How2Sign captions (607). Both rankings come from How2Sign frequency.
- **P2:** the same for 80% (1,145 / 1,098), and not already P1.
- A lemma is kept only if fewer than 8 clean signers hold it. Names are excluded; they are fingerspelled.
- **Flagged (92 rows):** digits and discourse adverbs ("however", "probably", "basically", "1", "100" …). ASL often renders these without a lexical sign. The linguist confirms or drops each one. They are excluded from the counts below.

| | Signs | No clean clip | No reference sign in any list | Takes to reach 8 | Takes to reach 16 |
|---|---:|---:|---:|---:|---:|
| **P1 (unflagged)** | **982** | 450 | 69 | 5,587 | 13,443 |
| P2 (unflagged) | 497 | 326 | 109 | 3,310 | 7,286 |

**Top of the list:** get, want, make, use, people, say, now, work, then, here, more, take, know, need … Even the most frequent words have only 2–7 clean signers today, because ASLLVD has 4 train signers and RIT 10.

**Before recording, a Deaf ASL linguist turns each English lemma into a recording prompt (gloss, citation form, variant).** This takes about 1 minute per row.
- One English word can be several signs: *run* (a race), *run* (a program), *run* (water). The linguist splits it, or picks the sense that dominates the captions; the caption examples go in the prompt sheet.
- A matching sign from ASLLRP Sign Bank, ASL Signbank or Sem-Lex can be shown as the **prompt** video. ASL Signbank (CC BY-NC-SA) allows re-use. Sem-Lex videos may be shown but never shipped.
- Signers record **their own** form. A "my sign differs" checkbox records the variant. That keeps regional variation visible instead of forcing a single form.
- Rows with no reference (69 in P1, e.g. website, ensure, discussion, section) get a text prompt plus an example English sentence.

---

## 2. Recording protocol

**Signers.**
- 8–16 Deaf adults who are fluent ASL users, with native and early signers preferred.
- Mixed in gender, age, ethnicity and region.
- At least 2 left-hand-dominant signers.
- Each signer records the whole P1 list (and P2 if chosen), so every sign gets every signer. This is simpler than filling gaps, and it gives every sign the full count of distinct signers.

**Framing (studio-style, upper body).**
- Landscape 1920×1080. The camera is at chest height, 1.5–2 m away, and level.
- The frame runs from about 10 cm above the head to the hips. Both elbows stay in frame when the arms are spread to shoulder width.
- The signer is centred and seated or standing (record which), the same for the whole session.
- This is the framing that passed the gate (ASLLVD/RIT, How2Sign). The phone-selfie framing of PopSign and Sem-Lex did not.

**Device.**
- A phone (2019 or newer) or a 1080p webcam on a tripod or stand. No hand-held recording.
- 1080p at **60 fps where the device allows**, else 30 fps. Fast handshape changes blur at 30 fps.
- Exposure and focus locked (the app requests this). No beauty filters or background effects.
- **Optional second view:** a second phone at about 45° to the dominant side, started from the same app session. Our best states are two-view triangulated (How2Sign c02/c04), so a second view is worth it wherever a signer has one.

**Lighting and scene.**
- Even front light (a window in front, or two lamps at ±45°). No back light, and no strong shadows on the hands.
- A plain background that contrasts with skin and clothing.
- Solid, dark or contrasting long-sleeved top. No rings, watches or bracelets. Hair clear of the face.

**Takes.**
- One take per prompt: a neutral start (hands resting), the sign, then back to neutral.
- Facial grammar as the signer would naturally use it in citation form.
- About 6–10 s per take including the prompt. Re-record on demand.
- Sessions of 45–60 minutes with breaks every 15 minutes. At most 2 sessions a day per signer (fatigue lowers quality).

**Per-take metadata:** pseudonymous signer id; session; device model; resolution; fps; view; prompt id; variant checkbox; time; app version.

---

## 3. Consent form changes

The existing rater and reviewer consent covers rating only. A new recording consent is needed, written in English with an ASL video version, and reviewed by a lawyer (A8). It should state:

1. **Purpose.** The videos train computer models that generate ASL motion for an avatar (English to ASL).
2. **What becomes public.** Trained model weights and the avatar animations they produce. They are released publicly under **CC BY-NC-SA 4.0** (non-commercial, share-alike), with a model card that credits contributors. The weights are released with the project's code on GitHub; the owner has said no commercial use, ever.
3. **What stays private.** The raw videos and anything that shows the signer: frames, face, voice if recorded. They are kept in private storage and never published or shared.
   - Pose and landmark files derived from the videos are also kept private by default.
   - The form gives a separate, optional checkbox if the project ever wants to share de-identified pose data.
4. **What a model can and cannot do.**
   - A model learns signing patterns and may reflect a signer's style.
   - The project tests that generated signing cannot be used to identify contributors (a signer-identification check before release) and will not release weights that fail it.
   - No one can promise that re-identification is impossible.
5. **No biometric use.** Videos are not used to build any system that identifies people.
6. **Withdrawal.**
   - A signer may withdraw at any time before a model release; their videos are deleted and excluded from later training.
   - After a release, weights already published cannot be recalled. Their data is excluded from any later model.
   - Pay is not affected by withdrawal.
7. **Credit.** Named or anonymous, the signer's choice.
8. **Pay:** $35/h for recording time, onboarding included (section 5).
9. **Eligibility.** 18 or older. Self-reported, optional demographics (hearing status, age of ASL acquisition, region, dominant hand) are used only to report the data's diversity.
10. **Contact and storage.** The project owner is the contact. Data is stored in the US (Cloudflare R2), and the retention period is stated.

---

## 4. Tooling: a self-recording web page

A small, static page plus a tiny upload service. It is built on the Mac, with tests, and is about 1 week of work. Nothing is built yet.

**Invite link.**
- Each signer gets a link with a single-use, revocable token.
- The page shows the consent (text and ASL video) and records agreement before any recording.

**Setup check.**
- A live preview with a framing overlay (head box, elbow lines).
- An on-device MediaPipe pose check before the first take: head, shoulders, elbows and both hands visible, plus a light-level check.
- The page refuses to start until framing passes.

**Recording loop.**
- Prompt: English word, gloss, reference video, example sentence.
- Then: 1 s countdown → record (MediaRecorder, the highest resolution and fps the camera offers) → auto-stop on returning to rest, or a tap → instant replay → keep or redo.
- Takes queue locally (IndexedDB) and upload in the background, so a dropped connection loses nothing.

**Upload.**
- The upload service (a Cloudflare Worker) issues a **presigned PUT** per take into a private R2 prefix, `acquisition/commissioned-v1/raw/<signer>/<session>/<prompt>.webm|mp4`.
- It checks the token and the size. Write-once keys. No public read.
- Each upload also writes a JSON record (the metadata above).

**Progress.** Per-signer progress, and time logged for pay.

**Second view.** A second device joins the session by QR code and records in sync. Takes share an id; alignment is done afterwards by a clap or flash at session start.

**Privacy.** No analytics or third-party scripts. Tokens are scoped to one signer. The owner holds R2 and Worker credentials; nothing secret is shipped in the page.

---

## 5. Pay, throughput and cost

**Throughput.**
- Assumed 300 kept takes per hour (about 12 s each, including retakes). The pilot measures the real rate, and the plan is re-costed from it.
- One P1 pass: 982 takes ≈ 3.3 h, plus 0.5 h onboarding and setup, plus about 0.7 h of breaks and retakes margin ≈ **4.5 paid hours per signer**.
- P2 adds about 2.3 h.

| Item | Hours | Cost at $35/h |
|---|---:|---:|
| Pilot: 2 signers × 100 prompts (+ onboarding) | 2 × 1 | $70 |
| Linguist prompt sheet: 1,571 rows × about 1 min, plus flagged-row decisions | ≈ 28 | $980 |
| Signers, 8 × P1 | 8 × 4.5 | $1,260 |
| Signers, 16 × P1 | 16 × 4.5 | **$2,520** |
| P2 extension, 16 signers | 16 × 2.3 | $1,290 |
| Deaf QC review: 10% random sample plus every auto-flagged take, at about 10 s each, plus adjudication | ≈ 12 (8 signers) / 24 (16) | $420 / $840 |
| Compute: pose extraction of about 16k short clips on 1 CPU pod (about 30 clips/min), about 9 h at ≈ $1.3/h | — | ≈ $12–20 |
| R2 storage: about 150–300 GB (one or two views) | — | ≈ $2–5 / month |
| Upload service (Cloudflare Workers free tier) | — | ≈ $0 |
| **Total, 8 × P1** | | **≈ $2.75k** |
| **Total, 16 × P1 (recommended)** | | **≈ $4.4k** |
| **Total, 16 × (P1 + P2)** | | **≈ $5.7k** |

Add about 10% contingency for retakes or replacements. The $35/h rate applies to signers; the owner may set a different rate for the linguist and QC roles.

---

## 6. Quality checks

**Automatic, per take** (on upload and again at extraction). Failures are flagged for re-record, never silently dropped.
- Resolution ≥ 1080p and fps ≥ 30 (≥ 50 if declared 60).
- Duration after trim between 0.4 and 4 s.
- Framing in ≥ 95% of frames: face, both shoulders and both elbows detected.
- Hands detected in ≥ 90% of frames between onset and offset. Sem-Lex's poor hand tracking is what failed the gate.
- Luminance and blur within bounds, and no clipped highlights on the hands.
- No duplicate takes (perceptual hash).

**Per sign, across signers.**
- Pose-space DTW agreement: an outlier against the other signers is sent to the linguist. It may be a variant (keep, with a variant tag) or the wrong sign (re-record).
- v2 recogniser top-5 is reported only, because it is an ASL Citizen-trained instrument.

**Human.** A Deaf reviewer checks a 10% random sample plus every flagged take for the right sign and a clean citation form. Agreement with the linguist is reported.

**Pilot gate** (2 signers × 100 prompts, before full recruitment), run through our own extraction (`extract_video_corpus.py`, the generator convention):
- hand presence ≥ 0.9;
- elbow visibility ≥ 0.95;
- the median wrist path inside the real-signer span;
- the measured throughput.

If it fails, fix the protocol or app and repeat the pilot.

**First data gate.** After 8 signers, retrain the clean prior with the new corpus (the clean plan's P1 recipe). Gate the recorded P1 entries with the clean gate (G1 report-only where it depends on ASL Citizen labels; G4 draw agreement; the new exemplar selector). The **measured** pass rate replaces this plan's projection and decides whether to record signers 9–16.

---

## 7. Risks

- **Gate validity.** G1 depends on ASL Citizen labels, so a clean gate must lean on draw agreement, the exemplar distance to the new real clips, and raters. The data's value is measured by the release read (gate R), not by G1.
- **Signer identifiability.** With 8–16 signers × about 1,000 signs, every signer is heavily represented. Gate M's signer-identification probe is mandatory before release, and so is the consent clause above.
- **Recruitment.** 16 Deaf signers in about 4 weeks is the main schedule risk. Reuse the rater recruitment kit (`reviewer_package/recruitment/`) and its contacts.
- **Home recording variance.** Lighting and framing drift. The setup check and per-take checks catch most of it. Offer a short video call for setup.
- **English-to-sign mapping.** Label polysemy limits what a sign covers (the same caveat as the reach numbers). The linguist's sense choice should be checked against the actual caption uses.

---

## 8. Timeline (from the owner's go; dates assume a go on 2027-01-04)

| Week | Work | Gate or decision |
|---|---|---|
| 1 (01-04 → 01-10) | Linguist: P1 prompt sheet. Consent draft goes to the lawyer (A8). Build the app and Worker, with tests. Start recruitment | Consent approved? |
| 2 (01-11 → 01-17) | Pilot: 2 signers × 100 prompts; extraction; QC | **Pilot gate** |
| 3–4 (01-18 → 01-31) | Signers 1–8 record P1 (about 5 sessions each); rolling QC and extraction on a CPU pod | — |
| 5 (02-01 → 02-07) | Corpus manifest (`commissioned-v1`); clean prior retrain with it (clean plan C2-style, about 14 L40S h, ≈ $15); clean gate on the recorded entries | **First data gate**: go for signers 9–16? |
| 5–7 (02-01 → 02-21) | Signers 9–16 record P1; P2 if chosen | — |
| 8 (02-22 → 02-28) | Final manifest; the clean RC candidate freezes with the new vocabulary | Fits the clean plan's 02-28 freeze and the 03-01 → 03-21 release-decision read |

**Owner actions:**
- go and budget (8 or 16 signers; P2 or not);
- the linguist and QC reviewer, and their rate;
- the consent review (A8);
- the R2 and Worker credentials for the upload service;
- approval of the recruitment message.
