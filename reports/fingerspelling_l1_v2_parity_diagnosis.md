# L1 v2 parity diagnosis: our extractor against the competition's copies, on v2's input features

**Status:** data only, no model reading, before any training. 2026-12-27.

**Script:** `scripts/fingerspelling_l1_v2_parity.py --config configs/fingerspelling/l1_v2_draft.json`.

**Figures:** `reports/fingerspelling_l1_v2_parity_features.json`. Quantiles over clips are [p10, p50, p90].

**Question (the coordinator's item 4):** the raw per-joint landmark comparison (median 0.144 hand units, p90 0.41) is
report only. Is the gap small on v2's **actual input features** (`features_v2`: face-referenced, wrist-relative,
divided by wrist to index MCP), so that G0 will likely pass? Or is it structural?

## Material

- **Person:** the parity person `fsboard:0ba8` (competition participant 241), excluded from training.
- **Our side:** the 281 dev videos through our extractor, cut to the annotation window.
- **Their side:** 241's competition sequence with the same phrase (unique within 241).
- **Pairing:**
  - 243 candidate pairs.
  - 83 not the same clip: the copy is under half our length, i.e. another cut or take.
  - 160 same-clip pairs.
  - **109** aligned: ≥ 30 frames with the hand in both at the best offset.
- **Alignment:** the best integer frame offset (|k| ≤ 60) on hand-shape features: [2, 7, 17] frames. A banded DTW (±6
  frames) is reported as the residual under free per-frame timing.

## Decomposition

| Component | Measure | Ours | Competition copy | Reading |
|---|---|---|---|---|
| Canonical decisions | Same spelling-hand slot / same mirror | 95% / 100% of pairs | | Hand swaps are rare (5%) |
| **Detection** | Share of frames with the spelling hand | **0.90** [0.84, 0.95] | **0.55** [0.23, 0.86] | **The largest difference.** The copy misses the hand on about 40% of frames where ours finds it. Detection disagrees on **43%** [12%, 77%] of aligned frames. (FSboard's release against ours: 0.83 against 0.90.) |
| Hand-shape feature gap at the best offset | L2 over the 42 hand features per frame | | | **0.61** [0.29, 1.27] |
| Yardsticks (our clip) | Frame-to-frame change / change over 10 frames (letter scale) | 0.18 / **1.37** | | The gap is about 45% of the letter scale and about 3.4× a frame step |
| Timing | Same, after a banded DTW | | | 0.37 [0.25, 0.43]: free per-frame timing removes about 40% of the gap |
| Lag | Cross-correlation of hand speed | | | Lag 0 [−3, 3] frames. Speed correlation only 0.30 [0.13, 0.58] |
| Smoothing or noise | High-frequency share (> 5 Hz) of the hand-speed spectrum | 0.31 | **0.39** | The copy is **noisier** (more jitter), not smoother |
| Anchoring | Per-joint error, wrist-relative, against centroid-centred | ~0.13 / 0.076 | | Anchoring on the wrist about doubles the per-joint error: the copy's wrist point differs most and drags every joint |
| Similarity | Residual after a per-frame similarity fit (scale and rotation) | | | **0.038** [0.025, 0.105] per joint: about the agreement of FSboard's release with ours (0.02–0.04) |
| Speed | Error on fast vs slow frames (split at our median hand speed) | | | 0.62 vs 0.61: no motion-blur effect |
| Wrist position | Face-relative wrist feature gap | | | 0.14 [0.08, 0.45] face widths |
| Per joint | Median, hand units, wrist-relative | | | 0.06 (thumb CMC) to 0.16 (index tip). Fingertips and the index chain are worst |

## Verdict

**The feature-space gap is not small, and it is structural rather than random.**
- **Not small:** at the best offset it is about 45% of the letter-to-letter scale.
- **Structural:** it comes from three identifiable sources, not from a handshape disagreement.
- **The handshapes themselves agree:** after a per-frame similarity fit the residual (0.038 per joint) matches the
  release-to-ours agreement.

**The three sources:**
1. **Detection sparsity.** The competition copies hold the hand on 55% of frames against our 90%.
   - A model trained on Route A sees far more hand-free frames inside letters than it will meet in our extraction.
   - G3a, G3f and the no-hand negatives are designed for the opposite direction.
2. **Per-frame jitter in the copies.** More high-frequency energy, low speed correlation. Free per-frame timing (DTW)
   removes about 40% of the gap.
3. **Wrist anchoring.** Wrist-relative coordinates pass the wrist point's disagreement to every joint. Centring on the
   joint centroid halves the per-frame difference; a per-frame similarity fit removes the rest.

**What this predicts for G0** (a prediction, not a measurement):
- Our extraction is **denser and steadier** than the training data, so the transfer runs from noisier and sparser to
  cleaner and denser. That direction is often benign for CTC readers, but it is untested.
- **G0 could pass or fail.** It is the right test. The rule does not change.

**Options, for the coordinator's decision, before any declaration.** None is adopted here.
- **(a) Detection density.**
  - No training-side fix applies: the training source is already the sparser side.
  - Thinning our extraction at read time would change the instrument, so it is not an option.
  - So density is left to G0 to judge.
- **(b) Feature change:** centre hand shape on the joint centroid (or the palm: joints 0, 5, 9, 13, 17), and optionally
  normalise per-frame in-plane rotation.
  - This would shrink the anchoring part.
  - But rotation carries letter information (H/U, P/K, G/Q), so rotation normalisation is not recommended.
  - Centroid centring is neutral for letters.
- **(c) Leave v2 as is** and let G0 decide. Route C (§7 of the rule) remains the fallback.

**One fact to keep in view:** the competition copies' low hand presence is not FSboard's release.
- On the same signer, FSboard's release detected 0.83 against our 0.90.
- So the competition landmarks come from a different, weaker extraction run, consistent with the raw comparison.
