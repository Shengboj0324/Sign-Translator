# Clean retrain stage 2, PT10: W14b's one-sample margin, measured (bar, written before computing)

Written 2027-01-02 02:59 UTC on branch `clean-retrain-s2-rule` (at 2a05ad9), before any PT10 computation. This follows
the coordinator's instruction of 2027-01-02: **measure** W14b's one-sample margin instead of choosing between the
additive (+0.0905) and proportional (about +0.036) estimates of the draft rule's section 8a.

## What is measured

- **Material:** PT9's material, `scripts/wrist_comp/devset.py` `subset(600)`: 600 captions of the L-confirm read's
  spent OpenASL set, 220 videos. Nothing of S, DM70, FLEURS, C20, D20 or How2Sign val or test is read.
- **Form:** the stage-2 read's W arm, exactly as the draft rule (section 2) defines it.
  - R+P+L over r-clean, with L re-pointed and no admitted words.
  - T* under the clean bundle (stage-2 model `31d7e8fb…`, clean fractions), with `EMPTY_DENSITY` **1.1818**. This is
    the rule's value, set through the same helper the read script uses; PT9 had 1.2824.
  - FL0.1, finger filter 5 Hz order 4.
- **Sampling (the stage-2 read's own):** W14b step 30000 (`0a689471…`) with d2's accepted gains (`1437b965…`) and the
  generator's post-processing.
  - **One sample per entry per draw**, generated exactly as `round20_word_cache` generates a sample: at the entry's
    r-clean typical seconds, guidance 1.5, temperatures body and hands 1.1, face 1.0, resampled to 24 fps.
  - Seed `round20_lib.draw_seed(entry, d)`, the draw's sample-0 seed.
  - **Draws 911–914** (4 draws, as PT9). They are in no declared, planned or stored range; this is checked against
    the repository and R2 before generating.
  - Every caption containing an entry uses that entry's single sample of the draw.
  - Mac CPU.
- **Control (hard stop if it fails):** the same generation code regenerates 5 stored W14b samples: the first 5 entries
  of `stacked-read/caches/draw217/index.json` in index order, each at its stored chosen-16 seed and seconds.
  - A sample reproduces if the relative L2 difference of its decoded body and hand channel values, against the stored
    state, is ≤ 1e-3.
  - At least 4 of 5 must reproduce. A stored sample came from a GPU; a flipped code on CPU can legitimately change
    one word.
  - If the control fails, PT10 is void, and so is the decision below.
- **Readings:** instrument v1's per-token likelihood of the own caption, the partner caption (`devset.derangement`) and
  the blank at the form's own length; raw and 3 Hz wrist sums.
  - **Margin** = own − blank. **Specific** = own − partner.
  - Level = the mean over draws of the mean over captions. Two-way (draws × videos) 95% interval.
  - Also reported: per-caption SD, draw SD, and captions left out (empty selection).

## How it is used (fixed now)

1. **The measured one-sample margin replaces both estimates** (additive and proportional) in the power simulation.
   The measured one-sample specific margin and wrist levels replace PT9's adjusted ones. No adjustment is applied.
   - The spreads (σ_c, icc, σ_g, σ_e, side correlations) stay the OpenASL L-confirm read's, as in PT6 rounds 2–3.
   - W2's factor stays round 3's (1.00, paired), and N stays 1.00.
   - `scripts/clean_s2_pt6.py` `run_round2` is used with these means, with 4,000 simulated reads, seed 0, and 1,223
     captions simulated as 611 videos × 2.
2. **Reported:**
   - **P(at least GO-ADEQUATE | C = W)** at K = 16, 24 and 32 draws;
   - **P(A passes | C = W − 0.025)**: C's own margin set to the measured W margin minus 0.025 nats, the plan's
     forecast median, at each K;
   - P(parity) under C = W.
3. **Decision:**
   - **Stage 2 proceeds at K = 16 only if** P(at least GO-ADEQUATE | C = W) ≥ **0.80** at 1,223 captions × 16 draws.
   - Otherwise, the smallest K ∈ {24, 32} whose P ≥ 0.80 and whose stage-2 cost (upper end, 821 entries) is ≤ $130 is
     stated, and the rule moves to that K.
   - Captions cannot rise: 1,223 is every caption D5 allows.
   - **If neither K reaches 0.80: STOP.**
   - P(A | C = W − 0.025) is reported in every case and does not decide. The owner reads it beside the decision.
