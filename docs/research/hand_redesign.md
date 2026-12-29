# Avatar hand redesign: research, root causes, designs, test plan

Status: research, design and a development prototype, 2026-12-29 UTC. Three development rounds, about 25 variants.
Development data only. Nothing here was declared, read a held-out person, rendered, or spent GPU money. RC0 v4's pinned files
(`configs/rc0/candidate_v4_code_pins.json`) and the avatar code closure (digest `5ea19db3…`) are untouched. All new
code sits outside `signtranslator/avatar_render/` and is off by default.

**Purpose.** This is ready to build when the Deaf reviewers' handshape feedback arrives
(branch `reviewer-handshape-check-v1`). Their answers pick between the designs below. They also say which letters and
handshapes matter most, which this document cannot.

**Starting point** (`docs/HAND_TRANSFER_STATUS.md`, `reports/hand_transfer_diagnosis.md`):
- The retarget copies every finger bone's direction exactly.
- The handshape merges come from the rig's rigid palm: a fixed thumb base (CMC), a flat knuckle line, and short
  proximal bones.
- V4, a palm-offset compensation applied after the retarget, raised letter accuracy from 0.767 to 0.805 in the
  declared test. It was not adopted: T1's lower bound was +0.0135 against +0.02.
- V4 hurt T (−0.089) and O (−0.092), and P on development data. It added L confusions: L precision fell to 0.72.
- V4 cut collision frames from 52% to 39%.

---

## 1. New measurements (this work)

### 1.1 Where the accuracy goes: the state, the palm guess, the rig

`scripts/hand_redesign_dev.py` reads the **target hand** a state describes (stage TGT), with the frozen v3 reader, on
the same development crops as the diagnosis. TGT is built from:
- the palm-offset model's palm points;
- the state's own bone directions;
- MediaPipe's median bone proportions.

TGT is what any rig would show if it realised the state exactly. TGT1 is the same with the source's **true** palm
points, and TGT2 uses the palm model fitted on all bone directions (§5.3).

| Non-fit development persons (60) | Letter accuracy |
|---|---|
| S0, source landmarks | 0.935 |
| TGT1: true palm + state directions + median proportions | 0.884 |
| TGT2: palm model v2 (§5.3) | 0.871 |
| TGT: V4's palm model | 0.865 |
| V4, today's rig with compensation | 0.834 |
| S3, today's rig | 0.781 |

So the loss splits in three:
- **the palm guess:** the state carries no palm points, and V4's linear model predicts the thumb base's sideways
  position poorly (held-out R² 0.19). That is the A/S cue, so **TGT reads A at only 0.67**;
- **the rig realising the hand;**
- **a residual from person-specific proportions.**

A rig change cannot recover the first part.
- A better palm model recovers some of it (TGT2), and the true palm more (TGT1).
- What remains is mostly the thumb's opposition (A/S) and person-specific lengths (Y/I), which phonology (D3) or the
  reviewers can decide (§5.3–5.4).

### 1.2 Rig audit: the joints sit in the wrong places

The audit compares the MakeHuman default rig's right hand (bone heads) with the mesh skinned to it and with
MediaPipe's median proportions (`reports/hand_transfer_bone_ratios.json`, the 14 fit persons). Units are wrist →
middle-MCP lengths. Palm positions use the swing IK's palm frame (x along 17 → 5, y towards 9).

| Item | Rig (bone heads) | Mesh | MediaPipe median | Reading |
|---|---|---|---|---|
| Thumb CMC (point 1), palm position | (0.305, 0.279, 0.143) | — | (0.304, 0.111, 0.189) | the rig's thumb base sits **0.17 too far towards the fingers** and less palmar |
| Thumb metacarpal / proximal / distal | 0.274 / 0.373 / 0.207 (fixed oracle tip) | distal to mesh tip 0.285 | 0.390 / 0.289 / 0.245 | the rig's thumb **MCP pivot is about 0.12 too close to the wrist**. Total thumb length is about right (rig 0.93, MediaPipe 0.92). |
| Index proximal / middle / distal | 0.261 / 0.235 / 0.207 | distal 0.279 (finger 0.775) | 0.413 / 0.259 / 0.216 (finger 0.889) | the **MCP pivot is too far out** (at the finger web, not the knuckle). The mesh finger is about 13% shorter than MediaPipe's. |
| Middle | 0.330 / 0.259 / 0.207 | finger 0.884 | 0.452 / 0.306 / 0.239 (0.997) | as index, 11% short |
| Ring | 0.292 / 0.246 / 0.207 | finger 0.832 | 0.415 / 0.307 / 0.235 (0.957) | as index, 13% short |
| Little | 0.223 / 0.147 / 0.207 | finger 0.601 | 0.333 / 0.227 / 0.191 (0.751) | the **shortest finger is 20% short**. This bears on Y ↔ I. |
| Knuckles 5 / 13 / 17 | (0.495, 0.911, −0.01) / (0.040, 0.953, −0.02) / (−0.164, 0.911, −0.01) | — | (0.582, 0.855, 0.04) / (0.124, 0.919, 0.01) / (−0.127, 0.855, 0.04) | MediaPipe's palm is wider on the index side and cupped (5 and 17 palmar of 13). The rig's knuckle line is flat. |

- **Mesh extents** come from the vertices whose dominant skin weight is each finger bone, measured along the bone.
- **The rig's oracle fingertip** is a fixed 0.2 dm along the last bone. That is shorter than the mesh tip by about
  0.07–0.08.
- **Anatomy agrees with MediaPipe, not the rig.** With typical adult sizes (index proximal phalanx about 40 mm,
  wrist crease to middle knuckle about 90 mm), the proximal phalanx is roughly 0.4–0.5 of the wrist → middle-MCP
  length. The MCP joint sits under the knuckle, roughly 1–2 cm proximal to the finger web. PIANO/NIMBLE bone
  statistics (§2.1) should replace these round figures when D2 is built.

### 1.3 The rig's joint axes do not follow real finger flexion

The transferred directions were expressed as a 2-DoF swing (flexion `a` about the bone's x, sideways `b` about its z)
on the rig's own bone axes. On a development clip the PIP joints carry a steady sideways component: **median b ≈
−0.3 rad**, outside a ±0.2 rad hinge on **57–72% of frames**. Real fingers flex about oblique axes (flexed fingers
converge towards the thenar, the scaphoid "cascade"). The rig's bone x axes do not follow those axes.

**Consequence:** joint limits written on the rig's axes fight correct poses.
- On a 153-crop development smoke test such limits cost 0.06–0.08 accuracy.
- Limits are usable only after the joint axes are calibrated from data (D2, step 3). They are off in the prototype.

---

## 2. Literature (verified sources)

The IDs were checked on the arXiv abstract page, the DOI or the publisher's page. Where a detail came from a search
snippet rather than the paper itself, the entry says so; check those details before relying on them.

### 2.1 Articulated hand models and real hand kinematics

| Source | Relevance here |
|---|---|
| **MANO**, Romero, Tzionas & Black, "Embodied Hands", SIGGRAPH Asia 2017 (TOG 36). arXiv **2201.02610** | 15 ball joints plus the root, with a PCA pose space (6 components cover about 81% of variance). Shape betas move joints through a regressor, so bone lengths change with shape. From the released kinematic tree (to check): the thumb's first joint hangs from the root and the metacarpals are rigid parts of it. **MANO has the same rigid-palm limitation as our rig**, and a small PCA prior would smear fingerspelling detail. |
| **NIMBLE**, Li et al., SIGGRAPH 2022 (TOG 41(4) art. 120). arXiv **2202.04533**, DOI 10.1145/3528223.3530079 | Non-rigid hand with 20 bone meshes, muscles and skin. A source of anatomically correct bone proportions and joint centres for a rebuilt rig. |
| **PIANO**, Li et al., IJCAI 2021. arXiv **2106.10893** | Parametric hand **bone** model from MRI (200 scans, 35 subjects). Metacarpal and CMC geometry, and bone-length statistics. |
| **Wang, Matcuk & Barbič**, "Hand Modeling and Simulation Using Stabilized MRI", SIGGRAPH 2019 (TOG 38(4) art. 115). DOI **10.1145/3306346.3322983** | Bone meshes in 12 poses. A data-driven skeleton rig in which the thumb and metacarpals really move between poses. |
| **Stillfried et al.**, "MRI-Based Skeletal Hand Movement Model", Springer STAR 95, 2014. DOI **10.1007/978-3-319-03017-3_3** | Kinematic model fitted to about 50 postures, with explicit CMC joints (released for OpenSim). |
| **McDonald et al.** (DePaul ASL group), "An improved articulated model of the human hand", The Visual Computer 17(3), 2001. DOI **10.1007/s003710100104** | **The closest prior art.** An ASL-specific hand: a saddle-shaped thumb base, a hinge at the thumb MCP, and, per a search snippet, ring and little metacarpals that move a little while index and middle stay fixed. |
| **Lee & Kunii**, "Model-based analysis of hand posture", IEEE CG&A 15(5), 1995. DOI **10.1109/38.403831** | Anatomically constrained hand model, tested on ASL letter handshapes. |
| **Cocchiarella et al.**, CMBBE 19(6), 2016. DOI **10.1080/10255842.2015.1055733** | Splitting the metacarpals into four segments "greatly influenced" MCP angles. A rigid palm pushes spurious rotation into the ring and little MCPs. Our rig shows the same effect. |
| **El-Shennawy et al.**, "3-D kinematic analysis of the 2nd–5th CMC joints", J Hand Surg Am 26(6), 2001. DOI **10.1053/jhsu.2001.28761** | CMC flexion about 11°, 7°, 20° and 27° for metacarpals 2–5 (snippet figures; check). The 5th depends on the 4th. These set the arch limits in the prototype. |
| **Kang et al.**, palm DoF and thumb opposability, 2026. arXiv **2604.22283** (preprint) | Palm DoF mostly moves the ring and little finger bases. It raises how much of the thumb's workspace overlaps the fingers' (relevant to O, E and D). |
| **Spurr et al.**, "Weakly supervised 3D hand pose estimation via biomechanical constraints", ECCV 2020. arXiv **2003.09282** | Soft, differentiable limits on bone lengths, palm structure and joint angles. These are the form our limit penalties take once the axes are calibrated. |
| **HALO**, Karunratanakul et al., 3DV 2021. arXiv **2109.11399** | A hand surface driven from keypoints, with keypoints converted to a canonical rest frame. Our input is also keypoints. |
| **Wheatland et al.**, "State of the art in hand and finger modeling and animation", CGF 34(2), 2015. DOI **10.1111/cgf.12595** | Survey of hand rigs, skinning, CMC structure and synthesis. |

### 2.2 Thumb CMC and opposition

| Source | Relevance here |
|---|---|
| **Hollister et al.**, "The axes of rotation of the thumb carpometacarpal joint", J Orthop Res 10(3), 1992. DOI **10.1002/jor.1100100319** | Two fixed axes that do not intersect: flexion/extension in the trapezium, abduction/adduction in the first metacarpal. **The model for a 2-DoF CMC.** |
| **Chang & Pollard**, IEEE TBME 55(7), 2008. DOI **10.1109/TBME.2008.919854** | Subject-specific two-axis CMC fitted from surface markers: axes 4.6 mm apart at 87° skew. Active ranges quoted in a secondary source (check): about 76° flexion/extension, 43° abduction/adduction, 23° pronation. |
| **Crisco et al.**, J Biomech Eng 137(10), 2015. DOI **10.1115/1.4031117** | Envelope of CMC motion in 44 subjects. It disagrees with Chang & Pollard on axis angle and offset: the two-axis form holds, but its parameters vary by method and person. |
| **Santos & Valero-Cuevas**, IEEE TBME 53(2), 2006. DOI **10.1109/TBME.2005.862537** | Thumb kinematic (DH) parameters are multimodal across people. **There is no single correct thumb**, so fit it to data, and check it with tests. |
| **Cooney & Chao**, JBJS Am 59(1), 1977. DOI **10.2106/00004623-197759010-00004** | Classic thumb biomechanics. The trapeziometacarpal kinesiology paper is Cooney et al. 1981, JBJS 63-A (DOI unverified). |
| **Kapandji**, Ann Chir Main 5(1), 1986. DOI **10.1016/s0753-9053(86)80053-9** | A 10-point opposition scale, based on which spots on the hand the thumb tip reaches. **Usable as a rig reachability unit test.** |
| **Delorme, Filhol & Braffort**, "Thumb modelling for the generation of sign language", GW 2011, LNCS 7206. DOI **10.1007/978-3-642-34182-3_14** | A kinematic thumb for signing avatars, evaluated on 22 static handshapes. |

### 2.3 Retargeting with positions and contacts

| Source | Relevance here |
|---|---|
| **DexPilot**, Handa et al., ICRA 2020. arXiv **1910.03135** | **Key method.** Retargets by matching thumb → finger and finger → finger vectors in task space, not joint angles. When two points are within ε, the cost switches to pull them to near-contact, or to push two fingers apart. The prototype's contact switch copies this. |
| **AnyTeleop / dex-retargeting**, Qin et al., RSS 2023. arXiv **2307.04577**; code github.com/dexsuite/dex-retargeting | Vector, position and DexPilot optimisers on top of a URDF. It accepts MediaPipe keypoints directly. An alternative solver for D1. |
| **DexMV**, Qin et al., ECCV 2022. arXiv **2108.05877** | Position-based retargeting variant. |
| **Villegas et al.**, "Contact-aware retargeting of skinned motion", ICCV 2021. arXiv **2109.07431** | Keeps self-contacts and avoids interpenetration across skeletons of different proportions. This is exactly what changing the hand's proportions requires. |
| **TUCH**, Müller et al., CVPR 2021. arXiv **2104.03176** | Self-contact as a pose constraint (whole body). |
| **InterHand2.6M**, Moon et al., ECCV 2020. arXiv **2008.09309** | Models trained on single hands fail at contact. |

### 2.4 Sign-language avatars and their hands

| Source | Relevance here |
|---|---|
| **SGNify**, Forte et al., CVPR 2023. arXiv **2304.10482** | Linguistic priors in reconstruction: hand symmetry (Battison) and a constant handshape per sign (one reference pose per sign, held or slerped between a start and end handshape). Expert signers recognised 86.2% of its signs against 90.9% from video. **The model for D3.** |
| **SignAvatars**, Yu et al., ECCV 2024. arXiv **2310.20436** | 3D sign motion with MANO hands, conditioned on HamNoSys. |
| **Neural Sign Actors**, Baltatzis et al., CVPR 2024. arXiv **2312.02702** | Diffusion with an anatomically informed graph on SMPL-X. |
| **SOKE (Signs as Tokens)**, Zuo et al., ICCV 2025. arXiv **2411.17799** | A separate tokeniser for each hand. |
| **DexAvatar**, Kundu et al., WACV 2026. arXiv **2512.21054** | Learned hand priors for reconstructing signing. |
| **Elliott, Glauert, Kennaway et al.**, UAIS 6(4), 2008. DOI **10.1007/s10209-007-0102-z** | The HamNoSys/SiGML avatar pipeline (JASigning): handshapes come from notation, not from motion capture. |
| **Kennaway**, "Synthetic animation of deaf signing gestures", GW 2001, LNCS 2298 | Synthesises handshapes from HamNoSys. |
| **Wolfe, McDonald & Schnepp**, "Avatar to depict sign language: building from reusable hand animation", SLTAT 2011 | Paula (DePaul): a library of reusable, artist-built handshapes. |
| **DePaul, "Toward the effective animation of ASL"**, WSCG 2001 | M, N and T tuck the thumb under one or more fingers, and naive interpolation drives the thumb through the index finger. 22 handshapes cover the 26 letters. |
| **Baowidan**, "Improving realism in automated fingerspelling of ASL", Machine Translation 2021. DOI **10.1007/s10590-021-09273-1** | Per-finger collision avoidance in fingerspelling transitions (metadata only; full text not read). |
| **Nunnari et al., AVASAG**, AT4SSL 2021 | A motion-capture DGS avatar. |

### 2.5 Handshape phonology and fingerspelling recognition

| Source | Relevance here |
|---|---|
| **Brentari**, *A Prosodic Model of Sign Language Phonology*, MIT Press 1998 | Selected fingers and joints are inherent features. Aperture belongs to timing units, so an aperture change has two targets. |
| **Sandler**, *Phonological Representation of the Sign*, Foris 1989 | Hand Tier model: finger position depends on the selected fingers. |
| **Battison**, *Lexical Borrowing in ASL*, 1978 | Symmetry and dominance conditions. |
| **Liddell & Johnson**, "ASL: the phonological base", Sign Language Studies 64, 1989. DOI **10.1353/sls.1989.0027** | Segmental model, with handshape as a feature bundle. |
| **Eccarius & Brentari**, "Handshape coding made easier", SLL 11(1), 2008 | Practical codes for selected fingers, joints and thumb. **The coding D3 would use.** |
| **Ann**, *Frequency of Occurrence and Ease of Articulation of Sign Language Handshapes*, Gallaudet UP 2006 | Ease of articulation from anatomy. The ring finger is the least independent. |
| **ASL-LEX 2.0**, Sehyr et al., JDSDE 26(2), 2021. DOI **10.1093/deafed/enaa038** | Brentari-based phonological coding of 2,723 signs. A ready inventory of handshape targets. |
| **WLASL-LEX**, Tavella et al., ACL 2022. arXiv **2203.06096**; **Sem-Lex**, Kezar et al., ASSETS 2023. arXiv **2310.00196** | Phonological features (handshape, selected fingers) can be recognised from skeletons. |
| **Yin, Regier & Klein**, ACL 2024. arXiv **2406.04024** | ASL handshapes reflect communicative efficiency; the effort of producing each handshape is quantified. |
| **Kim, Livescu & Shakhnarovich**, SLT 2012. DOI **10.1109/SLT.2012.6424208** | Fingerspelling recognised with thumb position (opposed or not) as an explicit feature. Feature models beat letter models. **This supports a thumb-feature grader beside the letter reader.** |
| **Shi et al.**, ChicagoFSWild, SLT 2018. arXiv **1810.11438**; ICCV 2019. arXiv **1908.10546** | Fingerspelling in the wild. |
| **FSboard**, Georg et al., CVPR 2025. arXiv **2407.15806** | Large phone fingerspelling set. A MediaPipe-landmark baseline reaches 11.1% CER. |
| **MediaPipe Hands**, Zhang et al., 2020. arXiv **2006.10214**; **HaMeR**, Pavlakos et al., CVPR 2024. arXiv **2312.05251**; **Minimal-Hand**, Zhou et al., CVPR 2020. arXiv **2003.09572** | Landmark source. A MANO-output cross-check. Learned IK from 3D joints, including shape. |

No source was found that reports the exact A/S/T/M/N/E confusion set: treat it as known practice. Not found or
unverified: a "NeuralHand" paper, a "learning joint limits" paper, and the exact title of a Paula thumb paper.

### 2.6 What the literature implies for us

1. **Model the thumb base as two non-intersecting hinges with tunable axes, plus a small roll coupled to opposition**
   (Hollister; Chang & Pollard; Crisco). Fit the axes to data, because people differ (Santos & Valero-Cuevas). The
   roll turns the thumb pad towards the fingers. It moves no landmark, so a landmark objective cannot set it; it must
   be coupled in the rig (or authored).
2. **Give the ring and little metacarpals flexion** of about 0–20° and 0–27°, with the little finger's coupled to the
   ring's. Keep index and middle rigid (El-Shennawy; McDonald 2001). A rigid palm pushes arch motion into wrong MCP
   angles (Cocchiarella). We see the same.
3. **Place the joints where the bones articulate**, from PIANO/NIMBLE-like proportions or MediaPipe's medians. Our
   MCP pivots sit at the finger web.
4. **Retarget positions and relations, not only directions, when proportions differ** (DexPilot, dex-retargeting,
   Villegas). A contact switch pulls tips onto the thumb (O, E, D, F) and keeps others apart.
5. **Respect thumb ordering for tucked letters.** T puts the thumb between index and middle, N under two fingers and
   M under three. Interpolation pushes the thumb through the fingers (DePaul; Baowidan).
6. **Phonology gives the targets:** selected fingers, aperture, thumb opposed or not, contact. SGNify shows such
   priors help signers understand reconstructed signs. JASigning and Paula build handshapes this way.
7. **Grade features as well as letters** (Kim 2012; Sem-Lex). A thumb-placement and aperture grader says which
   feature broke when two letters merge.

---

## 3. Root-cause plan per remaining merge

The evidence column gives the development stage that removes, or fails to remove, each merge (§5; non-fit persons).

| Merge | What differs in the real handshapes | Why the rig merges them | Rig change that addresses it | Evidence (development) |
|---|---|---|---|---|
| **S → A, T → A** (V4 hurt T) | S: thumb across the curled fingers. A: thumb beside the index. T: thumb tip between index and middle. | The thumb hangs from a base whose metacarpal is too short (MCP pivot about 0.12 too proximal), so an aimed thumb sits beside the fist. V4 aims it with the rig's own bone lengths, which costs T. | Thumb MCP pivot moved out (thumb proportions). Two-hinge CMC motion at the rig's own CMC location; **not** a relocated CMC (that breaks A). An ordering constraint for T. | S → A: today 24, V4 2, APmf2 1. T: 0.88, 0.84, 0.88. **A: 0.96, 0.94, 0.72 (open; see A/S below).** |
| **E, M, O → N** | E: tips curled onto a thumb flexed under them. M/N: thumb under three or two fingers. O: tips meet the thumb tip in a round aperture. | The thumb, as above. The finger MCP pivots sit at the web, so curled fingers sit too high and are too short to reach a thumb under them. | Thumb plus finger joint placement. | E → N: 23, 1, 0. M precision: 0.52, 0.82, 0.86. |
| **E → O** (largest remaining, 32 under V4; V4 hurt O) | E: tips rest on the thumb, aperture closed and flat. O: tips meet the thumb tip, aperture round. | With short proximal phalanges the curled tips land at the thumb's tip, not along it. | **Finger joint placement** (the decisive change). A contact target was not needed: the contact switch did not help on either rig. | E → O: 83, 32, **11**. O precision: 0.66, 0.80, 0.88. |
| **D → L** (V4 added L confusions) | D: index up; middle, ring and little tips on the thumb in a circle. L: thumb out at 90°, the others closed. | The flat palm and short fingers stop the closed fingers reaching the thumb, so the thumb reads as extended. V4 pushes the thumb lower and outwards. | Finger joint placement plus thumb placement. The ring/little arch. | D: 0.31, 0.31, 0.68. D → L: 17, 26, 6. L precision: 0.85, 0.79, 0.93. |
| **P (K pointing down), K** | The thumb tip touches the middle finger's middle phalanx. | The thumb's MCP pivot and length are wrong, so the tip misses. | Thumb proportions, plus a thumb → middle-PIP contact relation if still needed. | P: 0.73, 0.68, 0.73. K: 0.85, 0.76, 0.82. Only 22 and 33 crops, so unresolved. |
| **Y ↔ I** | Y: thumb out, little finger up. I: thumb across the curled fingers, little finger up. | The target hand itself reads Y at 0.59 (TGT2): median proportions do not carry a person's little-finger and thumb lengths. | Not a rig problem first. It needs person-independent cues: D3's thumb feature (unopposed and extended for Y), or reviewer-tuned proportions. | Y: 0.67, 0.64, 0.59. TGT2: 0.59. |
| **R → U** | Crossed versus parallel index and middle. | The flat knuckle line. MCP abduction on uncalibrated axes. Longer fingers make the cross harder to see. | Calibrated MCP axes (D2 step 3). An index-knuckle arch in D1's fit did not help (round 3: R → U 44 against 41). | R: 0.79, 0.85, 0.76. **Joint placement worsens R** (R → U 29, 19, 41). Open. |
| **A ↔ S** (new with any thumb that reaches its target) | as above | A thumb that reaches the target thumb reproduces the target's A error. The target's thumb base, even the true one, plus median thumb lengths, reads A at 0.75–0.84. | A phonological thumb feature (opposed or unopposed), D3. A weaker thumb pull did not help (APmf2w A 0.74). | A: TGT1 0.84, TGT2 0.75, APmf2 0.72, V4 0.94. Today's thumb with longer fingers: 0.59 (APff2), so it is the thumb-to-fist geometry. |

**Common root.** Two rig defects sit under almost every merge:
- **joint placement:** finger MCP pivots at the web, and the thumb MCP pivot too proximal;
- **the flat palm.**

Rotation-only fixes on today's rig (V4, D1) trade them off letter by letter. That is why V4 helped S, E, M and N but
hurt T, O, P and L, and why D1 lands at V4's level.

**A/S (and Y/I) is a separate problem.** It sits in what the state and median proportions do not carry:
- how the thumb sits against this person's fist;
- the person's own lengths.

No rig change measured here fixes it.

## 4. Candidate designs, ranked

### D2 (ranked first): rebuild the hand rig (joint placement, thumb base motion, palm arch), driven by D1

**What.** A new avatar version, a candidate after RC0, never edited into RC0's pinned avatar, with a re-rigged hand.
1. **Joint pivots moved to where the bones articulate.** Finger MCP pivots go from the finger web to the knuckle; PIP
   and DIP are spaced in MediaPipe's proportions; the thumb MCP moves out by about 0.12 (stages APm/APmf2, and the
   round-3 split in §5.4). Skin weights are redone near each moved joint: Blender heat weights per finger, then a
   weight transfer from today's mesh away from the joints. Corrective shape keys at the thenar and knuckles if needed.
2. **The thumb CMC stays where the rig has it, but moves as a joint should:** two hinges with offset, non-perpendicular
   axes, plus a roll coupled to opposition (Hollister; Chang & Pollard). **Do not relocate it to MediaPipe's median
   point 1:** that collapses A into S (APc, AP; §5.2). MediaPipe's point 1 is a surface landmark that moves with the
   handshape, not a fixed joint centre.
3. **Joint axes calibrated from data.** Fit each finger joint's flexion axis to the fit persons' landmarks (the oblique
   PIP axes of §1.3). Then add soft limits (Spurr-style) on those axes, and a Kapandji reachability unit test.
4. **Ring and little metacarpal flexion bones** (0–20°, 0–27°, coupled). An index-knuckle arch did not help R in round
   3 (§5.4), so leave the index metacarpal rigid, as anatomy says.
5. **Mesh length: open.** The rig's mesh fingers are 11–20% shorter than MediaPipe's medians. Round 1's previews with
   MediaPipe lengths (APm) and with joints redistributed inside today's mesh lengths (APr, 0.820) differ little. So
   lengthen the mesh (MakeHuman's finger-length modifiers) only if Deaf reviewers say the fingers look short.

**Driving it.** D1's fitter (thumb placement and arch towards the state's target hand) with palm model v2. On the
rebuilt joints that is stage APmf2.

**Expected effect** (development rig oracle, §5.3): APmf2 reads 0.852 non-fit and 0.814 fit, against 0.781 and
0.724 today, and V4's 0.834 and 0.786.

| Group | Gain over today: per-person mean (t lower bound) | Gain over V4: per-person mean (t lower bound) |
|---|---|---|
| Non-fit | +0.083 (+0.062) | +0.034 (+0.011) |
| Fit | +0.089 (+0.047) | +0.028 (+0.003) |

The pooled crop accuracy over V4 is +0.018 non-fit.
- **It removes most of what V4 left or caused:**
  - E → O: 83 today, 32 under V4, 11 here;
  - D → L: 17, 26, 6;
  - L precision: 0.85, 0.79, 0.93;
  - O precision: 0.66, 0.80, 0.88;
  - T: 0.88, 0.84, 0.88.
- **It does not fix A (0.72) or Y.** A is the A/S thumb-opposition decision (§5.3, point 5). It needs D3's thumb
  feature or reviewer input.
- **Under the adoption test's own decision rule** (`decide`, applied to development persons as a forecast only):
  - against today, APmf2 passes T1 and T2 but **fails T3: confident harm on A** (−0.24 per person);
  - against V4, T1 fails on non-fit persons (lower bound +0.011 against +0.02) and T3 fails on A.
- **As specified, D2 would not be adopted until A is fixed.** That makes D3's thumb feature part of the D2 build, not
  an optional extra.
- **These are upper bounds for re-rigging:** they assume the mesh deforms at the new pivots, which skinning must
  deliver. Expect the development-to-declared shrinkage seen with V4 (§6).

**Risks.**
- **Skinning artefacts** at moved pivots: candy-wrapper twisting at the thumb base, knuckle collapse. **Today's skin
  weights switch from metacarpal to finger at the web:** finger-dominated vertices start only about 0.03 before each
  MCP bone head. Moving the pivot without re-weighting would bend the mesh in the old place, so the weights must be
  redone.
- **The oracle may stop predicting the render.** The rig oracle tracked the render closely for today's rig
  (render-transfer 0.095 against 0.099). For a re-rigged mesh that must be measured again (render-transfer check
  before any declared test).
- **Changing the avatar invalidates every render comparison made so far,** so a new avatar version is needed.
- **Generated signing's hand–face and hand–body contacts shift** a little.

**Effort.** About 1.5–2 weeks of Mac time:
- Blender re-rig and weights: 3–5 days;
- axis calibration and limits: 2 days;
- render-transfer check and the dev read: 2 days;
- tests and a new closure digest: 1 day.

**Cost:** $0.

### D1 (ranked second): position and relation IK on today's rig (prototype built)

**What.** `signtranslator/hand_transfer/anatomical.py`, opt-in. It solves the hand's joint angles on today's rig
(rotation only, so the current renderer draws it). Terms:
- thumb placement at the state's target hand;
- knuckle arch through ring and little metacarpal flexion;
- DexPilot-style thumb → fingertip relations with a contact switch;
- a pull towards the direction copy;
- soft limits (off until D2's axes exist).

**Expected effect.** V4's level on today's rig: A1 0.831 against V4's 0.834 non-fit. That is measured, and the same
holds with palm model v2 (A1v2) and with the contact switch (A1c 0.835). Fitted even to the true source positions,
today's rig reaches only 0.826 (A1o). Its value is:
- as the solver that drives D2 (APmf2);
- as the place where phonological and contact constraints from D3 or reviewer feedback plug in;
- as a renderable alternative to V4 that is easier to extend.

**Risks.**
- **It cannot beat the rig's proportions.** The oracle upper bound A1o, fitted to the true source positions, shows the
  ceiling.
- **Frame-by-frame solving can jitter.** The pull towards the (filtered) direction copy damps it; a temporal term is
  easy to add.
- **The thumb's axial roll is not set** (§2.6 point 1).

**Effort.** Done as a prototype: both hands, a render wrapper (`scripts/render_avatar_hand.py`) and tests. Production
work (a temporal term, thumb roll, left-hand checks on rendered output) takes 2–3 days.

### D3 (ranked third): phonology-guided handshape targets

**What.**
- A handshape inventory for ASL: the fingerspelling handshapes plus ASL-LEX's Brentari-coded handshapes.
- Each handshape coded by selected fingers, joint configuration, aperture, thumb (opposed or unopposed, position) and
  contacts (Eccarius & Brentari). Each gets a target pose authored and checked by Deaf reviewers on the rebuilt rig.
- At render time, a classifier on the state's hand, or the gloss/lexicon when known, gives a handshape posterior. Where
  it is confident, the hand is blended towards the target pose's constraints: contacts, thumb side and ordering,
  aperture. D1's fitter carries them as extra terms. It is held through the sign, with aperture changes as
  two-target slerps (SGNify; JASigning; Paula).

**Expected effect.**
- **It decides what geometry alone cannot.** The development rounds leave A ↔ S (thumb opposed or not) and Y ↔ I
  (thumb extended or across) unresolved by any rig: even the target hand reads A at 0.75 and Y at 0.59 (§5.3).
- A thumb-opposition feature from the state's own thumb directions, or from the lexicon, would set the thumb target
  for those letters on the D2 rig.
- Where the classifier is right it also secures E/O, D/L, T/A and P/K. Elsewhere nothing changes.

**Risks.**
- **Confident misclassification gives a crisp wrong handshape**, which is worse than a blurry right one.
- **It reduces natural variation and coarticulation.**
- **It needs Deaf-authored poses.**
- **It ties the avatar to an inventory,** which may not cover classifier constructions or regional variants.

**Effort.** 2–3 weeks, plus reviewer time. It depends on D2 (targets must be authored on the final rig).

### Ranking summary

| Rank | Design | Development evidence (non-fit, rig oracle) | Fixes | Renders today | Effort | Main risk |
|---|---|---|---|---|---|---|
| 1 | D2 rebuild the hand rig (joint placement, two-hinge CMC at the rig's location), driven by D1 | 0.852 against today's 0.781 and V4's 0.834 | E → O, D → L, L/O/M precision, T | no: new avatar version | 1.5–2 weeks | skinning; the oracle-to-render link must be re-measured; A and R open |
| 2 | D1 position/relation IK on today's rig | 0.831, equal to V4 | thumb and arch placement; renderable now | **yes** (`render_avatar_hand.py --hand-redesign d1`) | done (prototype); 2–3 days to production | capped by today's rig (oracle fit 0.826) |
| 3 | D3 phonology targets | not built; A/S and Y/I are where it is needed | A ↔ S, Y ↔ I, named pairs where classified | after D2 | thumb feature: days; inventory: 2–3 weeks plus reviewers | confident misclassification |

**Recommended build order** (when the reviewers' answers arrive):
1. **D2's joint placement and two-hinge CMC on a new avatar version, driven by D1** (APmf2). Run a render-transfer
   check on development persons first.
2. **D3's thumb-opposition feature only,** for A/S and Y/I, as one extra term in D1's fit. It is the smallest piece of
   D3 the data says is needed. D2 alone fails the no-harm rule on A in the development forecast.
3. **The declared test** (§6), with about 30 fresh persons, then the Deaf-rater comparison (§7).
4. **The full D3 inventory,** only if the reviewers name handshapes beyond the alphabet.

**How reviewer feedback maps onto the designs:**

| Feedback | Action |
|---|---|
| "The hand looks wrong" (fingers short, thumb too high) | D2, including the optional finger-length step |
| Specific letter pairs unreadable, the hand otherwise acceptable | D2 joints and thumb first, then D3 for the named pairs |
| V4 preferred over today | keep V4 as a stopgap while D2 is built |
| V4 not preferred | drop V4; D2 alone |

---

## 5. Prototype and development numbers

### 5.1 What was built (opt-in, off by default, outside the avatar package)

| File | What |
|---|---|
| `signtranslator/hand_transfer/anatomical.py` | `HandSkeleton` (the rig's hand, or a D2 preview with relocated joints: `cmc=`, `proportions="mediapipe" / "mediapipe-fingers" / "redistributed"`, `tip="mesh"`). `HandFitter`: batched Levenberg–Marquardt over 2-DoF swing angles per bone, starting exactly from the direction copy; terms for thumb placement, knuckle arch (ring/little, optionally index), finger positions/shape, DexPilot thumb relations with a contact switch, priors, and soft limits (off, §1.3). `state_target_hand` (TGT). `fit_motion`: renderable output on today's rig, points only for previews. |
| `signtranslator/hand_transfer/palm_model_v2.py` | Palm-offset model on all 15 bone directions: quadratic ridge (stored) and kNN (compared). |
| `scripts/hand_redesign_dev.py` | `run`: the diagnosis harness (same crops, same frozen v3 reader, fit/non-fit split) plus the stages below. `fit2`: palm model v2, fit persons only. `summary`: tables plus the adoption decision (`hand_transfer_test.decide`, unchanged) as a development forecast. |
| `scripts/render_avatar_hand.py` | `--hand-redesign {off,d1}`: D1 on today's rig for both hands, wrapping `retarget_state` in its own process (as the V4 wrapper does). Off leaves the rig bundle byte-identical (tested). |
| `tests/test_hand_anatomical.py` | 13 tests: FK equals the rig's FK, both hands; the direction copy is exact at the start; NaN or empty terms give identity; a reachable thumb is reached; rebuilt proportions and CMC; mesh lengths; the contact switch; palm model v2 invariance and round trip; explicit offsets and mirroring; the render wrapper. |

**Material.** The diagnosis harness's 300 clips:
- **non-fit:** rt-v1 and rt-v2 gate clips, 60 persons, 2,891 letter crops. Nothing was fitted on them.
- **fit:** 14 diagnostic persons, 12 with crops, 1,198 crops. The palm models and bone ratios were fitted on them.

Each design is read on the rig oracle (the posed joints placed at the source's wrist and size), not rendered.
Results:
- **per crop, private R2:** `training-runs/hand-transfer/redesign-dev-v1/` (`INDEX.json`).
  - `hand_redesign_dev.json`, SHA `845e9b15…`
  - `_r2`, SHA `8800e03c…`
  - `_r3`, SHA `e5aa72c8…`
- **in the repo, no per-crop rows:** `reports/hand_redesign_dev{,_r2,_r3}_summary.json` and
  `reports/hand_redesign_palm_model_v2.json`.

**Rounds and variants:** three development rounds, about 25 stage variants. That is a forking path; everything here
is development evidence only.

**Second reader.** Frozen v2 cannot read isolated-letter crops: here it reads the source at 0.05. They are dropped,
and V2 is not measured. **Correction (2026-12-29 10:50 UTC):** an earlier version blamed a feature mismatch. The cause
is that v2 was never trained on isolated or held letters (v3 added them). The adoption test's own path (12 Hz) shows
the same thing: there v2 read today's and the fix's crops at 0.029 and 0.025, so its V2 check was vacuous (progress
log).

### 5.2 Round 1: D1 on today's rig, and D2 previews driven by the direction copy

Letter accuracy (frozen v3, isolated-letter crops):

| Stage | What | Non-fit (60) | Fit (12) |
|---|---|---|---|
| S0 | source landmarks | 0.935 | 0.918 |
| S3 | today's rig | 0.781 | 0.724 |
| V4 | today's rig + V4 compensation | 0.834 | 0.786 |
| TGT | the state's target hand (V4 palm model) | 0.865 | 0.836 |
| **A1** | **D1 on today's rig** (thumb + ring/little arch) | 0.831 | 0.785 |
| A1c | A1 + thumb relations with contact switch | 0.835 | 0.804 |
| APc | D2 preview: thumb CMC moved to MediaPipe's median only | 0.792 | 0.765 |
| APm | D2 preview: joints at MediaPipe proportions only (rig CMC), direction copy | 0.831 | 0.780 |
| AP | D2 preview: CMC moved + proportions, direction copy | 0.831 | 0.800 |
| APr | as AP, joints redistributed inside today's mesh lengths | 0.820 | 0.795 |
| APmf | APm + the A1 fit | 0.847 | 0.815 |
| A2 / A2c | AP + the A1 / A1c fit | 0.834 / 0.836 | 0.799 / 0.816 |
| A1o / A2o | oracle: today's / rebuilt rig fitted to the SOURCE positions | 0.826 / 0.869 | 0.799 / 0.843 |

**Findings:**
1. **D1 on today's rig equals V4** (0.831 against 0.834). Even fitted to the true source positions, today's rig
   reaches only 0.826 (A1o). **Today's rig is the ceiling**, and no rotation-only fix gets far past V4.
2. **The contact switch moves letters around:**
   - it helps D (0.31 → 0.51) and L precision (0.80 → 0.92);
   - it hurts A (0.93 → 0.83) and E → O (33 → 39).
3. **Moving the thumb CMC to MediaPipe's median position hurts** (APc 0.792): A collapses to 0.60, read as S.
   MediaPipe's point 1 moves with the handshape, so a fixed relocated base is wrong for A. **D2 keeps the rig's CMC
   location** and changes how the thumb moves there.
4. **Joint placement (proportions) is the lever.** APm and the rebuilt-and-fitted variants fix:
   - E: 0.47 → 0.72–0.87;
   - D: 0.31 → 0.56–0.72;
   - O precision: 0.66 → 0.78–0.89;
   - M precision: 0.52 → 0.72–0.94.

   These are exactly the merges no rotation-only fix removed.
5. **Rebuilt rigs with a target-fitted thumb lose A** (0.54–0.68, read as S) and **R** (more R → U).

### 5.3 Round 2: confounds, the palm model, oracle palm

| Stage | What | Non-fit | Fit |
|---|---|---|---|
| S3m | today's joints, fingertips at the mesh ends (the oracle uses 0.2 dm) | 0.761 | 0.705 |
| TGT1 | target hand with the source's TRUE palm points | 0.884 | 0.859 |
| TGT2 | target hand with palm model v2 | 0.871 | 0.847 |
| A1v2 | D1 on today's rig towards TGT2 (renderable) | 0.831 | 0.790 |
| APmf2 | proportions + fit towards TGT2 | **0.852** | **0.814** |
| APmf1 | proportions + fit towards TGT1 (oracle palm) | 0.853 | 0.821 |
| A2v2 | CMC moved + proportions + fit towards TGT2 | 0.834 | 0.800 |

**Findings:**
1. **Fingertip length is not the confound:** S3m is no better than S3. The previews gain through where the joints
   are, not through longer oracle tips.
2. **Palm model v2** (`fit2`: all 15 bone directions, quadratic ridge, α = 100, chosen on the held-out half of the
   fit persons) raises held-out R² from 0.395 to 0.644, and the thumb base's x from 0.19 to 0.37. TGT2 reads A at
   0.75 against 0.67 (true palm 0.84).
3. **On today's rig the palm model makes no difference** (A1v2 = A1), so today's rig is again the limit.
4. **APmf2 is the best deployable-in-principle preview:**
   - +0.071 non-fit and +0.090 fit over today;
   - +0.034 and +0.028 over V4;
   - about as good as the true palm (APmf1), so the palm guess is no longer what limits it.
5. **A stays the open problem.** APmf2 reads A at 0.72 (V4: 0.94); even the true palm gives 0.74. V4 keeps A
   because today's short-metacarpal thumb cannot reach the target thumb; a thumb that can reach it reproduces the
   target's A error (TGT1 A 0.84 against the source's 0.98). This is the A/S thumb-opposition distinction, a phonological
   feature (thumb opposed or not), and the strongest argument for D3's thumb feature.

Per-letter accuracy and precision, non-fit (full tables in the summary files):

| Letter (n) | S0 | S3 | V4 | A1 | TGT2 | APm | APmf2 |
|---|---|---|---|---|---|---|---|
| A (232) | 0.98 | 0.96 | 0.94 | 0.93 | 0.75 | 0.92 | 0.72 |
| E (382) | 0.94 | 0.47 | 0.78 | 0.77 | 0.87 | 0.72 | 0.87 |
| S (184) | 0.93 | 0.79 | 0.91 | 0.91 | 0.92 | 0.83 | 0.92 |
| T (227) | 0.94 | 0.88 | 0.84 | 0.83 | 0.91 | 0.89 | 0.88 |
| O (251) | 0.92 | 0.82 | 0.84 | 0.84 | 0.88 | 0.84 | 0.84 |
| D (97) | 0.94 | 0.31 | 0.31 | 0.31 | 0.89 | 0.56 | 0.68 |
| P (22) | 0.86 | 0.73 | 0.68 | 0.68 | 0.77 | 0.82 | 0.73 |
| K (33) | 0.91 | 0.85 | 0.76 | 0.76 | 0.85 | 0.88 | 0.82 |
| Y (66) | 0.85 | 0.67 | 0.64 | 0.67 | 0.59 | 0.67 | 0.59 |
| R (209) | 0.95 | 0.79 | 0.85 | 0.84 | 0.84 | 0.75 | 0.76 |
| precision L | 0.99 | 0.85 | 0.79 | 0.80 | 0.98 | 0.90 | 0.93 |
| precision O | 0.95 | 0.66 | 0.80 | 0.80 | 0.84 | 0.78 | 0.88 |
| precision M | 0.97 | 0.52 | 0.82 | 0.84 | 0.90 | 0.72 | 0.86 |
| E → O / D → L | 3 / 0 | 83 / 17 | 32 / 26 | 33 / 26 | 16 / 0 | 42 / 10 | 11 / 6 |

**Against the merges V4 left or caused:**
- **T:** APmf2 0.88 against V4's 0.84 (today 0.88). The V4 loss is gone.
- **O:** precision 0.88 against 0.80; accuracy is level.
- **L:** precision 0.93 against 0.79, and D → L 6 against 26.
- **E → O:** 11 against 32.
- **P:** 0.73 against 0.68 (22 crops, so too few to tell).
- **Y → I:** not fixed (0.59). TGT2 itself reads Y at only 0.59, so this is the target hand, not the rig: the little
  finger and thumb proportions are person-specific.

### 5.4 Round 3: which joints, the index arch, the thumb pull

| Stage | What | Non-fit | Fit | A (non-fit) | R → U |
|---|---|---|---|---|---|
| APmf2 | all joints at MediaPipe proportions (rig CMC) + fit to TGT2 | **0.852** | **0.814** | 0.72 | 41 |
| APff2 | finger joints only (today's thumb) + fit | 0.837 | 0.816 | 0.59 | 49 |
| APff2i | APff2 + the index knuckle in the arch | 0.838 | 0.816 | 0.60 | 49 |
| APmf2i | APmf2 + the index knuckle in the arch | 0.852 | 0.811 | 0.73 | 44 |
| APmf2w | APmf2 with a weaker thumb pull (0.3) | 0.853 | 0.811 | 0.74 | 42 |

1. **The thumb's joints belong in D2.** Keeping today's thumb loses 0.015 non-fit and makes A worse (0.59).
2. **The index-knuckle arch does not fix R → U,** so R needs the calibrated MCP axes (D2 step 3) or D3.
3. **The thumb pull's weight barely matters.**
4. **A depends on the thumb-to-fist geometry, not on the thumb alone.** Today's thumb with today's fingers keeps A
   (A1 0.93); today's thumb with longer fingers loses it (APff2 0.59). Median proportions get that geometry wrong for
   A, so the fix must come from the handshape (D3's thumb feature) or from reviewers, not from more rig tuning.

### 5.5 Conclusions

- **Today's rig is the ceiling for any rotation-only fix:**
  - D1 = V4 = about 0.83 non-fit;
  - the oracle fit reaches only 0.826.
- **Joint placement (D2) is the only lever that moved past it:** 0.852 non-fit and 0.814 fit (rig oracle). It
  removes the merges V4 left or caused: E → O, D → L, the L and O precision, T.
- **Open: A ↔ S and Y ↔ I**, and R with longer fingers. These are thumb-opposition and person-proportion questions:
  D3 and the reviewers.
- **These are rig-oracle numbers.** D2 has to be built (re-rigged and re-skinned) and render-checked before any of
  this counts.

---

## 6. How each design would be tested: DRAFT declared-test rule template

**This is a template, not a rule.** Nothing below is declared. A rule is written only after the design is frozen and
a fresh population exists.

**The tracked-person pool is exhausted for fingerspelling transfer.** The adoption test read the 11 Route A test
persons, 7 Route A dev persons, competition participant 47 and FSboard fa10. The 60 rt-v1/rt-v2 persons and the 14 fit
persons are development data. e2ca has no clip eligible under the current rule. **A new test therefore needs new
people.** Candidates:

| Population | Gives | Status and caveats |
|---|---|---|
| **FSboard validation/test signers** not mapped to the competition data | phone-selfie fingerspelling, same style as the reader's training data, so letter crops work unchanged | Never used in any transfer read. To verify: whether v1/v2's Route B in-domain reads used their videos (source-level reads, as for the Route A test persons). Needs a video fetch and our own extraction, as for the hold-out (FSboard's released landmarks are corrupted). CC BY 4.0. FSboard clips carry rest margins: the eligibility rule needs a trimmed-window variant, fixed before the draw. |
| **New recordings** (paid Deaf signers, consented) | fingerspelling and handshapes on demand, including T, O, P, K, E, D, L, Y and I | Needs the consent form and an ethics check. Costs rater/signer fees. The cleanest population. |
| **DailyMoth** (news in ASL; contains fingerspelling) | continuous signing with fingerspelled names | Licence and terms check first. Download only through the approved home-route rules and with the owner's OK for a new dataset. Letter spans are unlabelled, so it needs alignment (frozen v2) and a CER-based eligibility rule as in rt-v2. |
| **PopSign test signers** (mirror branch `popsign-v1-mirror`) | 250 isolated game signs, many persons, phone video | **Contains no fingerspelled letters,** so letter reading cannot use it. It suits a **handshape-level** test (TGT-versus-rig handshape-feature agreement, or a sign recogniser) for D2's effect on ordinary signing. CC BY 4.0. |

**Rule template** (reusing `scripts/hand_transfer_test.py` unchanged where possible: `draw`, `run`, `decide`,
`t_bounds`, `harm_p`, `holm`):

```
# Hand redesign <Dn> ADOPTION test: rule (DRAFT; not declared)
Code digest: `<hand_transfer_test.code_digest() over CODE_FILES + the new design's files>`
Draw SHA-256: `<reports/hand_redesign_test_draw.json>`
Avatar: `<new avatar version id and its closure digest>` (D2), or `5ea19db3…` (D1 on today's rig)

0. Question: is the frozen design better than today, with no confident harm, on people no part of the
   hand-transfer or redesign work has read? Adoption PERMITS only the blinded Deaf-rater comparison (§7);
   the default changes only if that also passes.
1. Frozen design: files + SHA-256; options; for D2 the rig asset hash and skin-weight file hash.
   Prerequisite (D2): a render-transfer calibration on DEVELOPMENT persons showing the re-rigged render
   tracks its oracle (letter-accuracy gap render - oracle within 0.02, as RT showed for today's rig).
2. Data: <population>; one source per person; per person 20 clips ranked by SHA-256 of
   "hand-redesign-<Dn>-v1:" + video + ":" + clip; eligibility fixed before the draw (hand present >= 0.85 of
   the letter window, >= 3 letters, length rule or trimmed-window rule); persons with < 10 eligible clips
   dropped; target 30 persons, the test runs only with >= 24 (power: §6 note).
3. Procedure: once-only start marker; render both arms through the pinned selfie camera; clean re-extraction;
   crops at v2-aligned letter spans (CER <= 0.2, margins 3-10, seed 20261231); read source, today, design with
   frozen v3 (decides); the second reader must be one that reads isolated letters (frozen v2 reads them at
   ~3%: see the progress log); write the result
   once to R2.
4. Decision (decide(), unchanged): T1 per-person accuracy gain t lower bound >= +0.02; T2 per-person
   thumb-merge rate difference upper bound <= -0.35 x today's mean rate; T3 Holm confident harm (>= 20 crops,
   change < -0.05) -> fail; V2 second reader upper bound not below -0.02. Adopt only if all pass.
5. Report-only: T4 precision of A N O M L I and the gap to the source; NEW: T5 the named pairs E/O, D/L,
   T/A, P/K, Y/I per-person confusion rates with bounds; anatomy (thumb length, calibrated-axis limit
   violations, collisions); generated-signing thumb displacement on a fresh 100-word RC0 v4 sample, both hands.
6. Disclosure: development rounds used, the dev numbers that chose the design, power, what read the persons.
```

**Power note for the template.** It uses the adoption test's own spread: per-person SD of the gain about 0.037,
SE 0.0087 with 18 persons. With 18 persons, T1 passes when the observed mean gain is at least about +0.038.

| Expected declared gain over today | Probability T1 passes, 18 persons | Persons for 80% |
|---|---|---|
| +0.032 (V4's declared gain) | ~23% | ~76 |
| +0.042 (a development gain of +0.07 shrunk by V4's dev → declared ratio, 0.6) | ~66% | ~24 |
| +0.05 | ~91% | ~14 |

- **V4's development gain shrank** from +0.053 (non-fit, rig oracle) to +0.032 declared (rendered, new persons).
- **D2's previews are rig-oracle numbers on a mesh that does not exist yet.** Expect at least the same shrinkage.
- **A D2 test should therefore draw about 30 persons, not 18** (computed with a normal approximation to the
  Student-t decision). That makes the population (above) the binding constraint.

## 7. Deaf-rater comparison: the deciding evidence

**A passed machine test permits only a rater comparison.** The reader is a landmark recogniser trained on phone
selfies of real hands. It never sees the avatar's mesh as people do. Thumb roll, skin folds and the look of a
re-rigged hand are invisible to it.

The template for the comparison is the reviewer handshape check (branch `reviewer-handshape-check-v1`):
- blinded A/B of today against the design;
- 26 letters, names, and RC0 v4 signs;
- self-paced;
- with a no-worse bound and a preference bound fixed before anyone rates.

**For D2 it should add:**
1. the letters V4 hurt (T, O, P) and the L family (D, L, G);
2. an open question on whether the hand looks natural (finger length, thumb position);
3. per-handshape ratings for ordinary signs, not only letters.

**The default changes only if both the machine test and the rater comparison pass.**

**For avatar v2 specifically** (built 2026-12-29; see the progress log):
- **Arms:** today (v1) against v2 with the frozen hand fit. Add V4 as a third arm only if the reviewers' first
  handshape check preferred it.
- **Items:** the 26 letters and the names of the handshape check, the RC0 v4 signs, and the letters V4 hurt (T, O, P)
  and v2 still struggles with (Y, R, K).
- **Questions:** does the hand look like a real hand at rest and in a fist (knuckle position, finger length), and does
  the thumb look natural across the palm (the thenar skin stretch the mesh check measures)?
- **The re-skinned mesh is what raters see.** The development mesh check and the render-transfer check (progress log)
  come first, so raters do not judge an artefact.

---

## Progress log (D2 + D3 thumb build; owner-approved 2026-12-29)

### 2026-12-29 07:55 UTC: step 0, licence check: PASS

**What the renderer loads.** `scripts/render_avatar.py` (`RENDER_ASSETS`) loads only five intake folders under
`Sign Translator Stage Documentation/evidence/w1-w2-2026-09-26/source-intake/`. Each has an `intake.json` with
per-file SHA-256s. Nothing else is loaded: no HDRI, no `.blend`, no other textures.

| Folder | Files used | Source and licence |
|---|---|---|
| `makehuman` | `base.obj`, `default.mhskel`, `default_weights.mhw` | MakeHuman repo, commit `a8bc2d54`. LICENSE.md §C: the assets ("The base mesh and proxies", "Targets and modifiers", "Textures", "Clothes", "Poses and expressions") "have been released under CC0 1.0 Universal". LICENSE.ASSETS.md is the CC0 1.0 legal text. |
| `makehuman-eyes`, `makehuman-face` | eye mesh, material and texture; face pose units | same commit, same licence files |
| `makehuman-mouth` | teeth, tongue (meshes, materials, textures) | MakeHuman system asset pack `makehuman_system_assets_cc0.zip` (SHA `b542127a…`), whose pack page lists the assets as CC0 |
| `makehuman-system-assets` | hair `short01`, top `male_casualsuit02`, brows `eyebrow002`, lashes `eyelashes01`, skin `young_caucasian_male` and its texture | the same CC0 pack. Each text asset's header: "This asset was explicitly released as CC0 in september 2020". The intake already excludes SMPL-X, MANO and any non-CC0 asset. |

**What CC0 allows.** The waiver covers "the right to reproduce, adapt, distribute" for "any purpose whatsoever"
(CC0 §1–2). **A re-rigged, re-weighted and re-proportioned derivative may be modified and redistributed.**

**Conditions we keep:**
- No MakeHuman program code. MakeHuman's own source is AGPL, and we use none: the re-rig is our own scripts plus
  Blender as a tool.
- No trademark use (CC0 §4a).
- Provenance recorded: the derived assets carry the source hashes.
- The derived assets go outside the intake folders, so RC0's asset hashes are untouched.

### 2026-12-29 08:15 UTC: steps 1–2, rig rebuilt and re-skinned (avatar v2 hand rig); first independent review fixed

**Where the code is.** `signtranslator/avatar_v2/` (`hand_rig.py`, `axes.py`, `thumb_targets.py`) and
`scripts/avatar_v2_build.py`. The rig is rebuilt from the pinned CC0 assets on every load (about 0.1 s). The load
fails unless the result matches `reports/avatar_v2_hand_rig.json`: config SHA, rest frames and weights rounded to
1e-9, and the axes, palm-model, ratio and thumb-model file SHAs.

**Mesh unchanged.** Same vertices, faces and UVs, so no mesh lengthening was needed.

**Joints:**
- **Finger MCP pivots** move 0.055–0.103 (old palm units) back along each metacarpal, so that each finger's length
  (new MCP → mesh fingertip) over the new wrist → middle-MCP length equals MediaPipe's median.
- **Independent confirmation:** the knuckle distances from the wrist then match MediaPipe without being fitted
  (index 1.034 / 1.037, ring 0.939 / 0.937, little 0.871 / 0.876). The mesh already had human proportions; the joints
  were misplaced.
- **PIP and DIP** sit at MediaPipe's segment lengths along the finger. Each is recentred onto the finger's mesh
  cross-section (the plane bisecting the joint, a Gaussian-weighted centroid, iterated to convergence).
- **Thumb:** the CMC is kept. MCP and IP are re-spaced the same way (MCP moved out by about 0.1).
- **Result,** right and left hands, palm frame: every chain bone within 0.01 of MediaPipe's medians.

**Hinge axes** (`configs/avatar_v2/hand_axes_v1.json`; fit persons only, 13 with clips; median-filtered landmarks):
- Each axis is an unsigned leading-eigenvector estimate of `parent × child` over clearly bent frames.
- Finger axes tilt 9–34° from the palm's x, growing towards the little finger (the flexion cascade).
- Thumb hinges use 7,339 and 12,301 frames.
- These axes become the v2 hinge bones' rest x. MCPs keep the rig's own axes (they have 2 DoF).
- Ranges: 2nd–98th percentile. MediaPipe depth noise still allows PIP flexion up to about 150°, so the limits catch
  gross violations only.

**Skin:**
- Each vertex keeps its total weight on a finger chain (metacarpal plus three phalanges; the thumb's three). That
  total is redistributed along the new joints with the original blend profile, a smooth step of half-width 0.12 palm
  units, measured on the original weights.
- Weights on every other bone are unchanged.
- The result is a partition of unity. 2,828 vertices change.

**D3 thumb targets** (`configs/avatar_v2/thumb_relations_v1.json`):
- A quadratic ridge from all 15 bone directions to thumb tip − index PIP, tip − middle PIP, tip − index MCP and
  IP − index PIP (palm frame). Held-out-person R² 0.82, against 0.64 for palm positions.
- The fitter pulls the rig's thumb to those offsets from the rig's own fingers (`FitOptions.w_thumb_rel`).

**Render path:** `scripts/render_avatar_v2.py --avatar v2 --hand-fit {off,d1,d3}`.
- It swaps in the v2 rig for that process. Every rig consumer is built for it.
- `render_avatar.py` and `signtranslator/avatar_render/` are unchanged.
- The avatar code digest is `5ea19db3…`; RC0 v4's 177 pins are unchanged (tested).

**Tests** (`tests/test_avatar_v2.py`, `tests/test_avatar_v2_fitting.py`):
- reproducibility and record;
- mesh and other bones unchanged;
- proportions on both hands; signed calibrated axes;
- each joint deep inside its finger's cross-section hull;
- a 70° fist deforming no worse than today's rig;
- weight smoothness across edges;
- recovery of known hinge axes, including near-z thumb axes;
- joint-angle reading; left/right limit symmetry;
- the relational thumb term; the relations mask; mirroring;
- RC0 isolation.

**Independent review #1** (fresh reviewer given only the code and the diff). Findings and fixes:

| # | Finding | Fix |
|---|---|---|
| 1 | Anatomical limits flipped sign on a left hand | measure in the right-hand convention |
| 2 | The calibration's "+x" filter biased the thumb axes, which are near z | unsigned eigenvector estimator; the thumb now uses 14× more frames |
| 3 | Untested paths; an unsigned axis test | 6 new tests; signed assertion |
| 4 | Exact-bit hash check was fragile and partial | rounded hashes; all input files checked; RuntimeError |
| 5 | Thumb model could be loaded as a palm model | `kind` kept and checked; pairs checked |
| 6 | Limits too wide | median filter, 2/98 percentiles, documented |
| 7–9 | Degenerate cases (negative shift, zero segments, empty calibration) | guarded |
| nits | various | fixed or documented |

One nit remains: the v2 stages read oracle fingertips at the mesh ends, while S0, S3 and V4 use the 0.2 dm oracle
tip. On today's rig, putting the tips at the mesh ends did not help (S3m 0.761 against 0.781), so this does not
favour v2.

### 2026-12-29 10:15 UTC: development results of the v2 rig + D3 thumb; mesh study; review #2

**Readability.** Rig oracle, frozen v3, the same crops as §5: 60 non-fit / 12 fit persons. Summaries:
`reports/hand_redesign_dev_r4_summary.json` and `_r5_summary.json`. Per crop: R2
`training-runs/hand-transfer/redesign-dev-v1/`.

| Stage | What | Non-fit | Fit |
|---|---|---|---|
| S0 | source | 0.935 | 0.918 |
| S3 | today | 0.781 | 0.724 |
| V4 | today + V4 | 0.834 | 0.786 |
| V2D | v2 rig, direction copy | 0.835 | 0.785 |
| V2F | v2 + D1 fit (palm v2 thumb placement) | 0.862 | 0.833 |
| V2Tm | v2 + D3 relational thumb, relations' finger points free | 0.883 | 0.847 |
| **V2T** | v2 + D3, finger points fixed (only the thumb moves) | **0.884** | **0.841** |
| V2Tc | V2T + every angle capped at 0.8 rad from the direction copy | 0.880 | 0.836 |
| **V2Tcl** | V2Tc + soft limits on the thumb's calibrated MCP/IP | **0.876** | **0.820** |
| V2TL / V2FL | all calibrated limits | 0.865 / 0.853 | 0.811 / 0.814 |

**The D3 relational thumb fixes A, which every earlier placement lost.** Non-fit, per letter:

| Letter | Today | V4 | V2F | V2T |
|---|---|---|---|---|
| A | 0.96 | 0.94 | 0.79 | 0.94 |
| E | 0.47 | 0.78 | — | 0.90 |
| D | 0.31 | 0.31 | — | 0.80 |
| T | 0.88 | 0.84 | — | 0.93 |

- Precision rises: O from 0.66 (today) and 0.80 (V4) to 0.92; L from 0.85 and 0.79 to 0.96.
- E→O falls from 83 (today) and 32 (V4) to 5; D→L from 17 and 26 to 1.
- **Still open:** Y (0.68), R→U (29) and K (33 crops).
- **Adoption decision as a development forecast** (`decide`, unchanged), V2T against today, non-fit: per-person gain
  +0.113 (lower bound +0.094), T2 pass, **no confident harm on any letter** (worst K −0.017, A −0.012). Against V4:
  +0.064 (lower bound +0.042).
- **Joint limits on every calibrated joint hurt** (V2TL). MediaPipe's own depth noise is in their ranges.

**Mesh** (`scripts/avatar_v2_mesh_check.py`, 30 generated words + 30 development clips, right hand, no render):
- **The re-skinned v2 deforms like today's rig** (v2 plain: worst edge stretch median 3.20, p90 3.99, against today's
  3.27 and 4.02).
- **The D3 fit drives the thumb into poses the thumb-web skin over-stretches** (p90 6.35; 47 of 60 states over 4×).
  Two causes found and fixed:
  1. the relations moved the fingers towards the thumb; their finger points are now held fixed;
  2. there was no thumb range; a cap of 0.8 rad from the direction copy plus soft limits on the thumb's calibrated
     hinges were added (`d3cl`: p90 4.80, 25 states, about V4's 4.96 and 20).
- **Thumb-web weight smoothing** (3 Jacobi steps over the 402 web vertices, now part of the v2 build) brings d3cl's
  worst-stretch median from 4.06 to 3.34, p90 from 5.14 to 3.64 (below today's 4.02), and states over 4× from 11 to 1
  of 20. Flipped triangles fall from 0.40% to 0.24%. Weights do not move joints, so readability is unchanged.

**Frozen candidate:**
- the v2 rig (build record `reports/avatar_v2_hand_rig.json`, weights SHA `642a9544…` rounded);
- the hand fit `d3cl` (`scripts/render_avatar_v2.py --avatar v2 --hand-fit d3cl`): non-fit 0.876, fit 0.820, against
  V4's 0.834 and 0.786.

**Independent review #2** (fresh reviewer, code and diff only). Findings and fixes:

| Finding | Fix |
|---|---|
| Render-transfer resume not tied to the fit | per-fit directories; `render_info.json` checked on resume |
| Draft rule named the wrong render path | selfie-camera workers named |
| Prerequisite was unpaired and noise-dominated | paired oracle on identical crops; person-bootstrap gap difference |
| v2 renders unrecorded | code SHAs; a sidecar written in `finally` |
| The fit could run on a v1 rig | rig-identity guard |
| Only one hand's fit was recorded | record per side |
| Thumb model's hash was wrong | fixed and refitted (same parameters) |
| The build record could be silently overwritten | refused without `--force` |
| Mesh metrics | flips added; true polygon edges; one shared face selection |
| Draft facts | FSboard train = 117 signers; about 1,800 renders; up to 900 fetches; participant 47's evidence; `sensitiveContent` excluded; alignment on the full source |

The stage names changed meaning: r4's `V2T` is r5's `V2Tm`.

### 2026-12-29 10:50 UTC: render-transfer prerequisite FAILS on development data; second reader; FSboard decisions

**Render-transfer check** (`scripts/avatar_v2_render_transfer.py run --clips 40 --fit d3cl`; 40 rt-v2 development
clips, 508 paired crops, 16 persons; selfie camera; clean re-extraction; frozen v3; the oracle read on identical
crops):

| Arm | Render | Rig oracle | Oracle − render (95% person-bootstrap) |
|---|---|---|---|
| source | 0.951 | — | — |
| today | 0.825 | 0.787 | −0.037 [−0.060, −0.010] |
| v2 + d3cl | 0.854 | 0.902 | +0.047 [+0.017, +0.094] |

- **The difference of gaps is +0.085 [+0.039, +0.143]: the ±0.04 prerequisite FAILS.**
- On renders v2 gains about +0.03 over today (per-person lower bound −0.037).
- **What survives rendering:** D (0.41 → 0.88), E (0.63 → 0.82), and fewer R → U (15 → 7).
- **What is lost on the mesh:** O reads as E (10 of 37; oracle 2), A 0.88, T 0.86, N 0.92.
- Today's render reads *better* than its oracle, probably because the oracle's 0.2 dm fingertips are shorter than the
  mesh's.

**Decisions (coordinator):** v2 is not ready. Development work continues on the render gap: first separate plain v2
from the fit, then the O aperture. The prerequisite is unchanged. The FSboard fetch ask is held.

**Second reader.** Frozen v2 reads isolated-letter crops at about 3% on every path, including the declared
adoption-v1 test, whose V2 check was therefore vacuous (`docs/HAND_TRANSFER_STATUS.md`). Candidates evaluated on these
development crops (`scripts/second_reader_eval.py`):
- OpenFS (evaluation only, non-commercial terms accepted by the owner);
- v2's full-clip CER.

The isolated OpenFS environment was rebuilt from private R2. Code and weights match the documented SHAs. Three
read-path-only shims were needed (`omegaconf.ListConfig`, empty `pandas` and `sklearn`). It reproduces the stored 0ba8
sanity readings 40 of 40.

**FSboard (coordinator's decisions):**
- all 30 validation and test persons are used;
- L1 Route B is retired (`docs/FINGERSPELLING_GRADER_STATUS.md`);
- an erratum covers the v2 rule's "no validation videos" (`reports/errata_l1_v2_route_b_videos.md`);
- the drawn-clips-only fetch is prepared but not run (`scripts/fsboard_valtest_fetch.py`; 1,200 videos, 9.22 GB; list
  SHA `1675d2e6`).

### 2026-12-29 11:30 UTC: render-level iterations (capped at four by the coordinator); second reader chosen

Render-transfer check on the same 40 rt-v2 development clips (508 paired crops, 16 persons). Today's arm: render
0.825, oracle 0.787.

| # | v2 arm | Render | Rig oracle | Difference of gaps (95% CI) | O / A / D on renders |
|---|---|---|---|---|---|
| 1 | d3cl (D3 thumb, arch, cap, thumb limits) | 0.854 | 0.902 | +0.085 [+0.039, +0.143] | 0.62 / 0.88 / 0.88 |
| 2 | plain (rig only, direction copy) | **0.876** | 0.864 | **+0.026 [−0.000, +0.048]** | **0.95** / 0.76 / 0.71 |
| 3 | d3f (d3cl + 0.12 skin floor) | 0.854 | 0.904 | +0.087 [+0.043, +0.141] | 0.65 / 0.88 / 0.88 |
| 4 | d3s (relations 0.3, 0.4 rad cap, thumb limits, no arch) | see below | | | |

**Findings:**
- **The rebuilt rig itself transfers to the mesh.** Plain v2's render tracks its oracle within the bound except at
  the interval's upper end, 0.048 against 0.04.
- **The D3 fit's oracle gains do not reach the mesh.** O is read as E 9–10 times out of 37. A skin floor at the
  measured pad radii does not change this, so the cause is not fingertip interpenetration.
- **The working explanation:** the relational thumb target cannot tell O's open, round thumb placement from E's tucked
  one on the mesh, and pushes O towards E. The thumb's look on the mesh (pad orientation, the roll this landmark
  objective cannot set) is the open question.
- **Coordinator's rule:** stop after variant 4. If the prerequisite still fails, freeze plain v2 (rig only).

**Second reader** (`scripts/second_reader_eval.py`, the same crops and clips):

| Candidate | Reads source isolated crops / clips | Today | d3cl |
|---|---|---|---|
| frozen v2, isolated crops | ~3% | — | — |
| OpenFS `recognizer_fsboard`, isolated crops | 1.4% (25% on the first decoded letter) | — | — |
| OpenFS `recognizer` (Chicago) | not measured: our export left out the pose its preprocessing checks, so every hand was dropped | — | — |
| **frozen v2, full-clip CER** | **0.002 CER (39 clips)** | 0.046 | 0.060 |

- OpenFS hallucinates whole phrases from short crops.
- **Chosen and approved:** v2 full-clip CER on whole renders. V2 fails when the per-person CER change's t lower bound
  exceeds +0.02. It is disclosed that v2 is also the aligner.

### 2026-12-29 12:10 UTC: variant 4, frozen candidate, final mesh check, fresh prerequisite pre-registered

**Variant 4, d3s:** render 0.860, oracle 0.894, difference of gaps +0.071 [+0.030, +0.125]: FAIL.

**Frozen candidate (coordinator's stopping rule): plain v2** (`render_avatar_v2.py --avatar v2 --hand-fit off`).
- On renders it is the best arm: 0.876 against today's 0.825; per-person gain +0.036 (lower bound +0.006).
- O 0.95, E 0.82; D 0.71 (today 0.41); A 0.76 (today 0.95, A → S): the open item.
- Its prerequisite on the iteration set: +0.026 [−0.000, +0.048]. Not passed.
- Summary of all four variants: `reports/avatar_v2_render_transfer_summary.json`; per-crop rows in R2
  `training-runs/hand-transfer/redesign-dev-v1/render-transfer/`.

**Final mesh check** (`reports/avatar_v2_mesh_check.json`: 30 generated words + 30 development clips, final skin with
thumb-web smoothing):

| Arm | Worst-edge median | p90 | States > 4× | Flipped triangles |
|---|---|---|---|---|
| today | 3.27 | 4.02 | 7 | 0.41% |
| V4 | 3.66 | 4.96 | 20 | 0.38% |
| **plain v2** | **3.10** | **3.70** | **3** | **0.34%** |
| v2 d3s | 3.09 | 3.52 | 1 | 0.29% |

**The rebuilt and re-skinned hand deforms better than today's.** After review #3, every arm uses one face set
(chosen from today's weights); the numbers are identical.

**Fresh prerequisite (coordinator's decision):** one pre-registered run of plain v2 on 40 clips no hand-transfer or
redesign run has used (rt-v2 gate entries 100–199, new salt). Bound and pairing unchanged; no tuning afterwards. Files:
`reports/avatar_v2_render_prereq_fresh.md` and `reports/avatar_v2_render_prereq_fresh_draw.json`, committed before
any render.

**Demo renders:** private R2 `renders/hand-redesign-v2/` (INDEX.json). Three generated RC0 v4 words (children, later,
guitar) and three development clips, each in four arms (today, V4, v2 plain, v2 d3s). Each item has a 2×2 grid video,
a right-hand close-up sheet, and mesh and anatomy checks.

### 2026-12-29 14:50 UTC: the pre-registered fresh prerequisite run: FAIL (valid). Plain v2 stays a research candidate

**The run:**
- Pre-registered in `reports/avatar_v2_render_prereq_fresh.md` (commit `1fedf85`); run once;
- R2 once-marker and result `training-runs/hand-transfer/redesign-dev-v1/render-prereq-fresh/result.json`, SHA
  `df74b869…`. Summary: `reports/avatar_v2_render_prereq_fresh_result_summary.json`;
- 40 fresh rt-v2 clips, 489 paired crops, 15 persons;
- no render failed; clean tree at `1fedf85`; draw `813f1c20…`.

| Arm | Render | Rig oracle | Oracle − render |
|---|---|---|---|
| source | 0.959 | — | — |
| today | 0.816 | 0.789 | −0.027 [−0.063, +0.013] |
| plain v2 | 0.865 | 0.855 | −0.010 [−0.049, +0.022] |

**Difference of gaps:** +0.016, 95% interval **[−0.033, +0.061]**. **FAIL:** the upper end is over +0.04. The mean is
inside the bound and smaller than on the iteration set (+0.026), but 15 persons do not make an interval narrow enough
to show the bound. Nothing is tuned (pre-registered).

**On renders, plain v2 is again ahead of today:** per-person gain +0.052 (lower bound +0.014), and `decide`'s T3
declares no harm.

| Letter (crops) | Today | Plain v2 |
|---|---|---|
| E (63) | 0.62 | 0.78 |
| D (15) | 0.40 | 0.67 |
| O (47) | 0.79 | 0.89 |
| M (19) | 0.63 | 0.74 |
| W (18) | 0.83 | 1.00 |
| **A (34)** | **0.97** | **0.79** (A → S) |

**What follows (pre-registered, coordinator's decision):**
- **Plain v2 stays a research candidate.** It is not declarable now, and the FSboard download ask is not renewed.
- **The hand work moves to the Deaf-rater handshape check's evidence first** (branch `reviewer-handshape-check-v1`).
  For the raters, v2 would be shown beside today and V4 only once the coordinator decides.
- **Two lessons for any later attempt** (not acted on here):
  1. the prerequisite's precision is limited by the number of persons. About 15–16 persons give an interval width
     of about ±0.047, so the ±0.04 bound needs about 25 or more persons at the observed spread;
  2. today's and v2's oracles use different fingertip definitions (disclosed). An oracle with identical tip
     conventions would measure the mesh alone.
