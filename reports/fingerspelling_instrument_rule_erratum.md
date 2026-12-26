# Erratum to the L1 v1 rule (`reports/fingerspelling_instrument_rule.md`, declared 2026-12-26 08:17 UTC)

**Status:** written 2026-12-26 20:45 UTC. The declared rule file is **not** edited, because its SHA-256 is the
`validate` key. This erratum sits beside it.

**Evidence:**
- `reports/fingerspelling_l1_v2_diagnosis.md` §1–§2, branch `fingerspelling-l1-v2-diagnosis`.
  - Diagnosis commits: aa54969 (tools) and 4aede49 (report and results).
  - The coordinator confirmed the defect independently on `cache-v1/daun_v3/train` shard 00000: maximum difference
    0.0.

## The defect

FSboard's released landmarks (Kaggle `googleai/fsboard`, `*/landmarks/*.arrow-*`) store each frame's `x_<part>`,
`y_<part>` and `z_<part>` as three overlapping windows of one interleaved row F = [x0, y0, z0, x1, y1, z1, …]:
- x = F[0:n], y = F[1:n+1], z = F[2:n+2];
- n = 25 values for the pose and 21 for each hand.

**Where it holds:** on 100% of present frames of all 180 train cache files (24.0M pose frames, 21.6M hand frames).
It holds on 0% of G5 and of our own extractions.

**What survives:**

| Part | True points that survive | Released "point" j that is a true point |
|---|---|---|
| Pose | 0–8 only (nose, eyes, ears) | j = 3k |
| Hand | joints 0–6 (wrist, thumb 1–4, index MCP and PIP), plus x and y of joint 7 | j = 3k (true joint k) |

Every other released point mixes coordinates of different landmarks. No shoulder, elbow, arm wrist, or middle, ring or
pinky finger is in the release.

**Confirmed on video:**
- Legacy Holistic 0.10.14 on 281 dev-signer videos (`daun_v3:0ba8`), display rotation applied, cut into the same
  windows, reproduces the release: median |difference| 0.0029.
- L1 v1 reads:

  | Input | CER |
  |---|---|
  | Released | 0.117 |
  | Our true-layout extraction | 0.925 |
  | Our extraction cut into the release layout | 0.043 |

## Claims voided (measured on the released layout)

| Where | Claim | Status and correction |
|---|---|---|
| Rule §1, "canonical frame" | Spelling arm = pose chain nearest the hand; mirror decided by that arm's shoulder | The procedure is sound. On FSboard, though, pose points 11–16 are mixtures of eye and ear values, so every FSboard arm and mirror decision was arbitrary. |
| Rule §1, "Units" | FSboard normalised by shoulder width and by hand size (wrist to middle MCP) | On FSboard, "shoulder width" was a distance between face-value mixtures, and "hand size" (released point 9) was wrist to **thumb IP**. Void. |
| Rule §2.1 | "Pose has 25 points; hands have 21" | 25 and 21 values per list, but only 9 pose points and 7 hand joints exist. |
| Rule §2.1 and §5(d); `reports/fsboard_dry_run.json` `hand_pixels` | "The spelling hand spans a median **509 px** from wrist to middle-finger MCP (p10 342, p90 653)" | Void: 509 px is wrist to thumb IP. The true wrist to middle-MCP size is **684 px** (p10 573, p90 868). That is one signer, 281 dev clips, from our extraction. A multi-signer figure needs Route A data. |
| Rule §5(d); `reports/fingerspelling_render_degraded.json` | Degraded renders scaled to a 509 px hand (reached 352 px on BOB) | The target is void. A degrade read must be redone with a corrected target before it counts. The clean–degraded detection figures (100%, 100%, 98.9%) stand as figures about renders. |
| Rule §2.3, "Side labels" | FSboard's "right" slot sits on chain 11-13-15, renders on 12-14-16; 1,472/1,474 clips unmirrored, 2 mirrored ("left-handed signing"); 263 "slot-label flips" | Void (counts in `fsboard_dry_run.json` `canonical_decisions`). Corrected: the released right slot is our right slot on the unmirrored, display-rotated video (281 clips). |
| Rule §2.3, "Image-plane shape" | Thumb tip toward the midline in 1,449/1,449 FSboard train clips | Void. On FSboard, "thumb tip" (point 4) was (y1, z1, x2), and "fingers up" was judged on point 9 (the thumb IP). |
| Rule §2.3, "z sign" | 3D chirality left-handed in all 171 FSboard clips; "the two Holistic builds' hand z signs differ"; "the odd one is FSboard's build" | **Void.** Chirality used joints 5, 17 and the fingertips, which are mixtures in the release. No build difference in z was shown. G5's own reading (508 of 509 right-handed with our extractor) stands as a fact about G5. |
| Rule §2.3, last line | "L1 therefore reads x and y only" | The stated reason is void. 2D may still be right, but that needs re-examination on correctly laid-out data. |
| Rule §7, "Unknown Holistic build" | "The z sign differs" | Void, as above. Measured instead: on joints 0–6 the released and our builds agree to 0.02–0.04 hand units, and our detection is higher (0.90 against 0.83 of aligned frames). |
| Rule §3 G1–G4 figures in `runs/l1-v1/validation/validation.json` | In-domain CER 0.065, per-letter reliability, controls | Valid only as figures of v1 **on the released layout**. They say nothing about any video through our extractor. |
| Rule §3 G5 | CER 1.006 | Valid as a reading. It is explained by the layout, not by the domain. |
| Rule §5(e) | Extractor check "not run yet" | Run on 281 dev clips: gap +0.808, **failed**. Stored write-once at `training-runs/fingerspelling-l1-v1/runs/l1-v1/prerequisites/extractor-check.json` (its `written_utc` field says 20:40Z; the actual write was 20:24 UTC). |
| `fingerspelling_features.py` docstring and `HAND_Z_SIGN` | FSboard's shoulder 12 lies image-right of 11 ("selfie-mirrored"); FSboard's chirality opposite to renders; `HAND_Z_SIGN = {"fsboard": -1, ...}` | Void. The constant is unused by the 2D instrument and must not be used. |
| `fsboard.py` docstring | "Pose holds 25 points per frame … hands 21" | Values per list, as above. The reader is correct about the file format, which is FSboard's own. |
| `docs/research/fingerspelling_plan.md` §3 Rank 1 note and Rank 2 | "Per-letter median poses fitted from FSboard hold frames"; "lift FSboard's MediaPipe hands" for a generator | Impossible on the release: there is no middle, ring or pinky. Needs correctly laid-out landmarks (Route A). |

## Added 2026-12-26 23:20 UTC: signer identity across studies

| Where | Claim | Status and correction |
|---|---|---|
| Rule §1 and §7; `fsboard.py` `signer_key` | "The two studies are separate collections, so their 4-hex-digit ids are not assumed to name the same people" | **Wrong.** FSboard's metadata JSON files hold **147 distinct signer ids** across `daun_v3` train/validation/test and `dmk_v3` train. That is exactly the paper's 147 signers, so an id names one person in both studies. 49 ids sign in both studies' train splits. |
| Rule §1, dev ("hashed 8% of train signers") | dev signers are unseen by training | **Violated for 6 of 12 dev keys.** Daun dev ids 0ba8, 711d and e4fa sign in `dmk_v3` train under a train key, and dmk dev ids 1d72, 51f5 and 917d sign in `daun_v3` train. v1's checkpoint choice and the dev probes therefore partly used signers it trained on, so dev CERs are optimistic. |
| 5(e) extractor check | "dev-signer videos" | The videos' signer, `daun_v3:0ba8`, is also `dmk_v3:0ba8`, a v1 **training** signer. The check remains a valid parity measure (the same clips through two extractors), but it is not an unseen-signer measure. |
| Test (G1–G4) | Signer-disjoint from training | **Holds.** No FSboard validation or test id occurs in `dmk_v3` train or `daun_v3` train (0 overlap). |

**v2 consequence:** signer keys must be the global id (no study prefix), and v2's dev split must be hashed on the person.

## What still stands

- **FSboard facts that the layout does not touch:** splits, signer disjointness, prompts and character counts, clip
  lengths, timestamps and frame rates, image sizes, and hand-presence counts (the NaN pattern).
- **G5:** the set itself, its builder and its counts.
- **Renders:** the render extractions and their detection figures.
- **Rendered-side code:** the synthetic-scene tests of the 2D features.

## Scope check (2026-12-26)

A `git grep` for FSboard and for the voided quantities (509, chirality, z sign, thumb midline, hand pixels) finds no use
of FSboard's released layout outside L1:
- **L1 code:** `fsboard.py`, `fingerspelling_features.py`, `fingerspelling_l1.py`, `fingerspelling_landmarks.py`,
  `runpod/fleet/fingerspelling_l1.sh`.
- **Rule and reports:** the L1 rule; `fsboard_dry_run.json`; `fingerspelling_render_degraded.json` (the 509 target).
- **Plan:** the fingerspelling plan (forward-looking only).

**Other mentions are citations or install notes:** `docs/FINGERSPELLING.md`, the source-acquisition guides and
`pyproject.toml`. The authored alphabet (`fingerspelling.py`) never read FSboard.
