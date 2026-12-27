# L1 v3 gate GX: selection rule, fixed before any GX data is opened

**Written:** 2026-12-27 06:05 UTC, from metadata manifests only. No GX video or landmark has been opened, and no L1
version has read these clips. Counts are in `reports/fingerspelling_l1_v3_gx_selection.json`, which also holds the
two manifests' SHA-256.

**ASLLVD citation letters** (ASLLRP terms: research use only, no redistribution):
- **Clips:** every record of the ASLLVD sign manifest whose gloss label is exactly one letter A–Z and whose camera is 1
  (all of them are), in every partition.
- **Window:** the annotated frames widened by 15 frames on each side, clamped to the video.
- **Count:** **72 clips, 4 signers.** Per letter: 4 for d, f, g, h, k, l and m; 3 for a, b, c, e, i and j; 2 for the
  rest.

**WLASL v0.3 letter glosses** (C-UDA 1.0, computational use only):
- **Clips:** every record whose gloss label is exactly one letter a–z, whole video.
- **Count:** **21 clips, 1 signer.** There is no c, l, x, y or z.

**Total:** 93 clips, covering 26 letters.

**Extraction:** our clean extractor (legacy Holistic 0.10.14, complexity 1, video mode, display rotation auto, correct
RGB), at most 30 fps, one clip per read.

**Measures:**
- top-1: the letters-only reading equals the clip's letter;
- the share of clips where exactly one letter is emitted;
- the per-letter table (report).

**Gate (v3 rule):**
- Top-1 Wilson lower bound ≥ 0.60. That needs at least 66 of 93 correct.
- Exactly one letter on ≥ 85% of clips.

## Amendment, 2026-12-27 06:18 UTC (before any GX video was opened)

**What changed:** the ASLLVD window.
- **Why:** the held ASLLVD videos (`asllrp-dai2-v1/asllvd-citation/asllvd-sign-videos__batch_signs_v*.zip`) are
  ASLLRP's published **per-sign clips**, not full session videos. This was found from the zips' member names only
  (`<sign id>.mov`), and the manifest's `continuous.seconds`: for example 1.93 s for 16 annotated frames.
  - So "annotated frames widened by 15 frames" cannot be cut: the clip's offset in the session is not recorded.
  - The clip already carries ASLLRP's own margins before and after the sign.
- **New window:** the whole published sign clip, read as one clip.
- **Unchanged:** clips, counts, letters, extraction, measures and bounds.
