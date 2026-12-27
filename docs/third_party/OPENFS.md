# OpenFS: second-opinion fingerspelling reader (evaluation only)

**Status: EVALUATION ONLY. Non-commercial research licence. Internal use only.**
OpenFS is an instrument. It reads renders and real clips. It never trains anything. It never reranks, selects or
filters generated output. It is never part of a released model. No OpenFS code or weights are stored in this
repository. The weights live in private R2 only.

## What it is

- **Paper.** Junuk Cha, Jihyeon Kim and Han-Mu Park, "OpenFS: Multi-Hand-Capable Fingerspelling Recognition with
  Implicit Signing-Hand Detection and Frame-Wise Letter-Conditioned Synthesis", CVPR 2026, arXiv
  [2602.22949](https://arxiv.org/abs/2602.22949).
- **Code.** <https://github.com/AIRC-KETI/OpenFS>, read at commit `0d6fa3fa9b5aeaf99171e8c77e89531a22a6fd27`. The
  arXiv abstract links this repository. `github.com/JunukCha/OpenFS` holds only a README.
- **Model.** A pose-to-text encoder–decoder transformer with 8.8 M parameters. Its input is 2-D MediaPipe hand
  keypoints (21 joints per hand). It decodes greedily. It reads both hands and infers which one is signing.

## Licence

The licence is the **OpenFS Non-Commercial Research License**, copyright 2026 AIRC-KETI and the OpenFS authors. See
`LICENSE` at that commit (sha256 `da9d2ec0037b23138eb41cc49b5aa9354e1b01d8cee3d6d447d779f3a3ed1431`); a copy is in R2. In short:

- The source code and released checkpoints may be used, reproduced, modified and distributed only for
  non-commercial research and education.
- Commercial use needs prior written permission from the copyright holders.
- Copies must keep the notice, the licence and attribution.
- The checkpoints may have been trained on third-party datasets (ChicagoFSWild, ChicagoFSWild+ and FSboard). The
  licence grants no rights to those datasets. Users must comply with the datasets' own terms.

The owner accepted this licence on 2026-12-27 for internal evaluation.

## Checkpoints

The checkpoints come from public Google Drive IDs in `scripts/download/download_ckpts.sh`. They were fetched with
`gdown` on 2026-12-27 UTC, with no sign-in or click-through. They are stored privately in R2 under
`models/third-party/openfs/`, which also holds `README.md` (provenance), `LICENSE` and a `git archive` of the commit.

| checkpoint | Drive ID | trained on | depends on ChicagoFSWild |
|---|---|---|---|
| `recognizer` | `1Ox2sIOtDsafn1TcVg6LQlt7m-gq9xVuq` | ChicagoFSWild + ChicagoFSWild+ train (`Chicago_train_merged.npz`); selected on Chicago dev | **yes** |
| `recognizer_plus` | `1J_Jds8p1vvJwEWQ9KePB_RmUmG-akQ_d` | the above, plus synthetic poses for `words_alpha` words from OpenFS's generator (itself trained on Chicago) | **yes** |
| `recognizer_fsboard` | `1ucc7mcoagNygnwhT9PJNxbfev7GY10qe` | FSboard train (`daun_v3` train + `dmk_v3` train, CC BY 4.0); selected on FSboard validation | no |

Full zip sha256:

- `recognizer.zip`: `b7a562e147d5956f6f810a809bc7c04121c9e20a2bdaf658a5a36513a97e2b71`
- `recognizer_plus.zip`: `4a5cab1a4d357de17add7110e8bc663e86228a6b13faed6d86a9bc0169308837`
- `recognizer_fsboard.zip`: `c5b4f332d85202da4def0ce1cb8fe08a79268a030a3a1079306765a7873588e6`

ChicagoFSWild's terms are still pending with TTIC. Until they clear, readings from `recognizer` and
`recognizer_plus` are internal only.

Each zip holds `best_model.pth` and the run's `.hydra/` config. The `.pth` is a plain state dict, and the wrapper loads
it with `torch.load(..., weights_only=True)`. We did not download OpenFS's training data, test data, frame classifiers
or generators. None of them is needed to read.

## Preprocessing (OpenFS's own)

OpenFS's preprocessing is MediaPipe Holistic. The settings are `model_complexity=2`, `refine_face_landmarks=True`,
`min_detection_confidence=0.5`, `min_tracking_confidence=0.5`, `static_image_mode=False` and
`enable_segmentation=False`, run on every frame. Each hand's 21 landmarks are kept as pixel u, v plus MediaPipe z.

- **FSboard (`preprocessing_fsboard.py`, used by `recognizer_fsboard`).** Frames are decoded with OpenCV and
  rotated by `CAP_PROP_ORIENTATION_META`. Every detected hand on every frame is kept.
- **Chicago (`preprocessing.py`, single-person branch, used by `recognizer` and `recognizer_plus`).** A hand is kept
  only on frames that have a pose and where that side's wrist is above its elbow.

The reader then applies the dataset transform. It drops z (all three checkpoints are `representation: 2d`,
`input_dim: 42`). Each hand is centred per frame and each axis is scaled to [-0.5, 0.5]. Right-hand frames and
left-hand frames are concatenated, with a hand-type code and per-hand frame indices. Decoding uses `max_len` 64 for
FSboard (OpenFS's FSboard test setting) and 32 for Chicago.

The extraction is verified against OpenFS's own code. On a 0ba8 clip, the wrapper's extraction equals OpenFS's
`preprocessing_fsboard.process()` exactly: the same 112 right-hand frames, maximum absolute difference 0.0.

**Deviations from OpenFS's setup:**

1. **MediaPipe version.** OpenFS pins `mediapipe==0.10.9`, which PyPI no longer serves. The oldest version PyPI
   offers is 0.10.15, so the venv uses that. Every keypoint file records its version. As an indirect check,
   `recognizer_fsboard` reads 39 of 40 of its own training clips exactly with 0.10.15 keypoints (see below). A real
   version mismatch would most likely show up there.
2. **YOLO person detection.** OpenFS's Chicago preprocessing first runs YOLO11 to decide whether a clip has several
   people. We do not run it, so every clip is treated as single-person (true for our renders and for FSboard).
3. **Frame source.** Chicago clips were JPEG frame folders. We decode video frames directly.
4. **Device.** The reader runs on CPU (OpenFS's test script assumes CUDA). It decodes one clip per batch, with the
   same greedy decode.
5. **Pose model download.** MediaPipe downloads `pose_landmark_heavy.tflite` on first use; in our venv its sha256 is
   `59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe`.

## Setup (isolated; nothing goes into `~/.venvs/sign-translator`)

```bash
S=/path/outside/the/repo
git clone https://github.com/AIRC-KETI/OpenFS.git $S/OpenFS && git -C $S/OpenFS checkout 0d6fa3fa9b5a
uv venv --python 3.10 $S/openfs-venv
uv pip install --python $S/openfs-venv/bin/python torch==2.6.0 torchvision==0.21.0 mediapipe==0.10.15 \
    numpy==1.23.5 hydra-core pandas parmap tqdm openpyxl scikit-learn==1.5.2
# weights: models/third-party/openfs/recognizer*.zip from private R2, unzipped into $S/ckpt/
export OPENFS_VENV=$S/openfs-venv OPENFS_SRC=$S/OpenFS OPENFS_CKPT=$S/ckpt
python scripts/openfs_read.py extract --jobs 3 --out-dir K clip1.mp4 still.png ...
python scripts/openfs_read.py read --keypoints-dir K --checkpoint recognizer_fsboard --output-file R.jsonl --refs refs.json
```

`scripts/openfs_read.py` is a thin wrapper. It re-runs itself inside the venv (`python -I`, `nice`, one thread),
imports OpenFS from `OPENFS_SRC` and writes JSONL. Every row has an `instrument` field that marks it eval-only.

## Sanity check: FSboard signer 0ba8 (diagnostic only)

The sample is 40 of 0ba8's 281 clips from `acquisition/2026-10-17-v1/fsboard-v1-devvideo/`, drawn with seed
20261226: 20 phrases without digits (names) and 20 with digits (numbers and addresses). References are FSboard's
`phrase` field. No other FSboard signer was used. The phrase metadata was filtered to 0ba8's clips and the rest
discarded.

**Caveat:** 0ba8's clips come from FSboard's train split (`daun_v3-train`), so `recognizer_fsboard` trained on these
exact clips. Its score therefore checks that our pipeline matches OpenFS's. It says nothing about how well the model
generalises. The Chicago checkpoints never saw FSboard, so their scores are unseen-signer, cross-dataset reads.

| checkpoint | pooled CER (characters in the checkpoint's vocabulary) | letters-only CER, 20 name phrases | exact |
|---|---|---|---|
| `recognizer_fsboard` | **0.2%** (one digit wrong: `89 james jacob` read as `79 james jacob`) | 0.0% | 39/40 |
| `recognizer` (Chicago) | not meaningful: no digits in its vocabulary | **13.9%** | 5/20 names |
| `recognizer_plus` (Chicago + synthetic) | not meaningful | **10.7%** | 4/20 names |

For comparison, the paper reports 93.7% letter accuracy for `recognizer_fsboard` on FSboard test (S11).

## First look at our authored renders (report only; NOT a declared grading)

The inputs are `renders/fingerspelling-authored-v2/` (INDEX `spec_version` `fingerspelling-authored-v1`; every file's
sha256 was checked against the INDEX). They are the three word videos (768², 24 fps) and the 26 alphabet stills.
Each still is read as a 16-frame static clip. The handshapes are still unreviewed (INDEX `review_status`). Nothing
here is a declared rule, threshold or verdict.

**Words**

| word | `recognizer_fsboard` | `recognizer` | `recognizer_plus` |
|---|---|---|---|
| BOB | `bob` | `bob` | `bob` |
| ZOE | `1004/` | `os` | `zoome` |
| JAZZ | `joya l` | `jad` | `iad` |

**Letters (stills)**

- `recognizer`: 21/26 exact. The misses are J→`i`, L→`ll`, M→`n`, X→`t` and Z→`p`.
- `recognizer_plus`: 21/26 exact. The misses are J→`i`, M→`s`, Q→`g`, T→`s` and Z→`d`.
- J and Z are movement letters, so a still cannot show them. Reading J as `i` is the expected result for J's start
  shape. M is missed by both checkpoints.
- `recognizer_fsboard` cannot read stills. It produces whole FSboard-style phrases, for example B→`the plug does not
  fit the socket`. Only L is exact. FSboard has no single-letter clips, so a static clip is far outside its training
  data. Dropping the resting left hand (`--only-hand right`, a diagnostic) changes nothing.

**Interpretation (first look only).** BOB reads correctly on all three checkpoints. Z is weak across the board: it
fails as a still, and ZOE and JAZZ are misread by every checkpoint. This is a pointer for the reviewer, not a result.

R2 copies of every reading and keypoint file are in `models/third-party/openfs/readings-2026-12-27/`.

## Runtime (~1,000 short clips)

- **Extraction (MediaPipe Holistic, complexity 2) dominates.** One process on the Mac CPU reads about 13 frames/s on
  FSboard phone video (3264×1836): 8,380 frames in 640 s. It reads about 15 frames/s on 768² renders. With 3
  processes, the 40 FSboard clips took 3 min 50 s of wall time.
- **Reading is cheap.** It takes about 0.02 s per clip on one CPU thread (median 0.023 s), plus about 1 s to load the
  model.
- **Estimate for 1,000 render-like clips of about 80 frames.** That is about 80 k frames, or about 90 CPU-minutes of
  extraction. With 4 processes on the Mac, that is about 25 min wall time. Reading adds under a minute.
- **A GPU does not help.** The pip MediaPipe Holistic solution runs on CPU, and the recogniser is already fast on CPU.
  A cloud run only pays off through more CPU cores (for example, 16 vCPUs would take about 6–8 min), which is not
  worth a pod at this size.
