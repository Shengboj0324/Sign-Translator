"""OpenFS second-opinion fingerspelling reader. EVALUATION ONLY: an instrument, never part of a model.

OpenFS (Cha, Kim and Park, CVPR 2026, arXiv 2602.22949; code https://github.com/AIRC-KETI/OpenFS) is under the **OpenFS
Non-Commercial Research License** (docs/third_party/OPENFS.md). The owner accepted it on 2026-12-27 for internal evaluation only.
House rules for this reader: its readings are never training data, never a training or reranking signal, never used to select
or filter generated output, and no OpenFS code or weight is ever part of a released model or of this repository. This file holds
no OpenFS code: it runs OpenFS's own code from an external checkout inside an isolated venv, through a subprocess.

Two steps, both with OpenFS's own code and settings:

``extract``: MediaPipe Holistic over every frame, exactly as OpenFS's ``preprocessing_fsboard.process`` (``model_complexity=2``,
``refine_face_landmarks=True``, detection and tracking 0.5, video mode, frames rotated by ``CAP_PROP_ORIENTATION_META``, hand
landmarks as pixel u, v plus MediaPipe z). Per frame it also keeps the pose elbow and wrist heights that OpenFS's Chicago
preprocessing (``preprocessing.py``, single-person branch) uses to keep a hand only while its wrist is above its elbow. A still
image (``.png``/``.jpg``) is read as a clip of ``--still-frames`` copies of itself. OpenFS's release pins ``mediapipe==0.10.9``,
which PyPI no longer serves; the venv records the version it ran (``mediapipe_version`` in every keypoint file).

``read``: per keypoint file, OpenFS's ``MediaPipeDataset`` (no augmentation), its collate function and its recogniser's greedy
``generate`` on CPU, batch 1. ``recognizer_fsboard`` reads the FSboard-preprocessed hands with ``max_len`` 64 (OpenFS's FSboard
test setting); ``recognizer`` and ``recognizer_plus`` read the Chicago-preprocessed hands (wrist-above-elbow filter) with
``max_len`` 32. With ``--refs`` (JSON: clip stem -> reference text) each row also gets character error rates.
``--only-hand right|left`` is a diagnostic that departs from OpenFS's preprocessing: it drops the other hand before reading
(rows record ``hands``).

    python scripts/openfs_read.py extract --out-dir K [--jobs 3] [--still-frames 16] MEDIA...
    python scripts/openfs_read.py read --keypoints-dir K --checkpoint recognizer_fsboard --output-file R.jsonl [--refs refs.json]
        [--only-hand right|left]

Locations come from the environment (or flags): ``OPENFS_VENV`` (venv root), ``OPENFS_SRC`` (OpenFS checkout),
``OPENFS_CKPT`` (directory holding ``recognizer/``, ``recognizer_plus/``, ``recognizer_fsboard/``). Jobs run under ``nice`` with
one BLAS/OpenMP thread each.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

INSTRUMENT = 'openfs (AIRC-KETI/OpenFS 0d6fa3f, non-commercial research licence): EVAL-ONLY second opinion, never training/selection'
CHECKPOINTS = {
    # name: (preprocessing, decode max_len, character list of the checkpoint's decode config)
    'recognizer': ('chicago', 32, "$abcdefghijklmnopqrstuvwxyz .&'@"),
    'recognizer_plus': ('chicago', 32, "$abcdefghijklmnopqrstuvwxyz .&'@"),
    'recognizer_fsboard': ('fsboard', 64, "{ !#$%&'()*+,-./0123456789:;=?@[_abcdefghijklmnopqrstuvwxyz~"),
}
VIDEO = ('.mp4', '.mov', '.m4v', '.avi', '.mkv')
STILL = ('.png', '.jpg', '.jpeg')
THREAD_ENV = {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                               'NUMEXPR_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS')}


# ----------------------------------------------------------------------------------------------------------------- shared helpers

def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp, ref):
    """Edit distance over reference length (None for an empty reference)."""
    return None if not ref else levenshtein(hyp, ref) / len(ref)


def letters(text):
    return ''.join(c for c in text.lower() if 'a' <= c <= 'z')


def score(reading, ref, chars):
    in_vocab = ''.join(c for c in ref.lower() if c in chars[1:])
    return {'ref': ref, 'ref_in_vocab': in_vocab, 'cer_in_vocab': cer(reading, in_vocab),
            'ref_letters': letters(ref), 'cer_letters': cer(letters(reading), letters(ref)),
            'exact_letters': letters(reading) == letters(ref)}


# ------------------------------------------------------------------------------------------------------------------ outer (repo)

def paths(args):
    venv = Path(args.venv or os.environ.get('OPENFS_VENV', ''))
    src = Path(args.openfs_src or os.environ.get('OPENFS_SRC', ''))
    python = venv / 'bin' / 'python'
    if not python.is_file():
        sys.exit('no OpenFS venv: set OPENFS_VENV or --venv (see docs/third_party/OPENFS.md)')
    if not (src / 'lib' / 'models' / 'recognizer.py').is_file():
        sys.exit('no OpenFS checkout: set OPENFS_SRC or --openfs-src (see docs/third_party/OPENFS.md)')
    return python, src


def spawn(python, src, inner_args):
    env = {**os.environ, **THREAD_ENV, 'OPENFS_SRC': str(src)}
    return subprocess.Popen([str(python), '-I', str(Path(__file__).resolve()), '--inner', *inner_args],
                            env=env, preexec_fn=lambda: os.nice(10))


def outer(args):
    python, src = paths(args)
    if args.command == 'extract':
        media = [str(Path(m).resolve()) for m in args.media]
        bad = [m for m in media if not m.lower().endswith(VIDEO + STILL) or not Path(m).is_file()]
        if bad:
            sys.exit(f'not a readable video or still: {bad[:3]}')
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        jobs = max(1, min(args.jobs, 6, len(media)))
        procs = [spawn(python, src, ['extract', '--out-dir', str(Path(args.out_dir).resolve()),
                                     '--still-frames', str(args.still_frames), *media[k::jobs]]) for k in range(jobs)]
        codes = [p.wait() for p in procs]
        sys.exit(max(codes))
    if args.command == 'read':
        ckpt = Path(args.ckpt_root or os.environ.get('OPENFS_CKPT', '')) / args.checkpoint / 'best_model.pth'
        if not ckpt.is_file():
            sys.exit('no checkpoint: set OPENFS_CKPT or --ckpt-root (see docs/third_party/OPENFS.md)')
        inner_args = ['read', '--keypoints-dir', str(Path(args.keypoints_dir).resolve()), '--checkpoint', args.checkpoint,
                      '--ckpt-file', str(ckpt.resolve()), '--output-file', str(Path(args.output_file).resolve())]
        if args.refs:
            inner_args += ['--refs', str(Path(args.refs).resolve())]
        if args.only_hand:
            inner_args += ['--only-hand', args.only_hand]
        sys.exit(spawn(python, src, inner_args).wait())


# -------------------------------------------------------------------------------------------------------- inner (isolated venv)

def frames_of(path, still_frames):
    """OpenFS preprocessing_fsboard: raw frames, rotated by the container's orientation metadata."""
    import cv2
    if path.lower().endswith(STILL):
        frame = cv2.imread(path)
        for _ in range(still_frames):
            yield frame.copy()
        return
    cap = cv2.VideoCapture(path)
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        yield frame
    cap.release()


def extract_one(path, out_dir, still_frames):
    import cv2
    import mediapipe as mp
    import numpy as np
    stem = Path(path).stem
    target = Path(out_dir) / f'{stem}.npz'
    if target.exists():
        return
    started = time.time()
    hands = {'right': ([], []), 'left': ([], [])}
    pose_y = []  # per frame: elbow_R, wrist_R, elbow_L, wrist_L (normalised y), NaN without a pose
    n = 0
    with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5, static_image_mode=False,
                                        model_complexity=2, enable_segmentation=False, refine_face_landmarks=True) as holistic:
        for frame_idx, frame in enumerate(frames_of(path, still_frames)):
            img_h, img_w = frame.shape[:2]
            frame.flags.writeable = False
            results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for side, lms in (('right', results.right_hand_landmarks), ('left', results.left_hand_landmarks)):
                if lms is not None:
                    pose = np.array([[lm.x, lm.y, lm.z] for lm in lms.landmark])
                    uv = pose[:, :2]
                    uv[:, 0] *= img_w
                    uv[:, 1] *= img_h
                    hands[side][0].append(np.concatenate([uv, pose[:, 2:]], axis=-1))
                    hands[side][1].append(frame_idx)
            if results.pose_landmarks is not None:
                lm = results.pose_landmarks.landmark
                pose_y.append([lm[14].y, lm[16].y, lm[13].y, lm[15].y])
            else:
                pose_y.append([np.nan] * 4)
            n += 1
    arrays = {}
    for side, (poses, idx) in hands.items():
        arrays[f'{side}_hand_poses'] = np.array(poses, dtype=np.float32).reshape(-1, 21, 3)
        arrays[f'{side}_frame_indices'] = np.array(idx, dtype=np.int16)
    tmp = target.with_suffix('.tmp.npz')
    np.savez(tmp, **arrays, pose_elbow_wrist_y=np.array(pose_y, dtype=np.float64).reshape(-1, 4), frames=n,
             source=str(path), still=path.lower().endswith(STILL), mediapipe_version=mp.__version__,
             seconds=time.time() - started)
    tmp.rename(target)
    print(f'extracted {stem}: {n} frames, right {len(hands["right"][1])}, left {len(hands["left"][1])}, '
          f'{time.time() - started:.1f} s', flush=True)


def select(kp, preprocessing):
    """Hands as OpenFS's preprocessing for this checkpoint would keep them."""
    import numpy as np
    right, left = kp['right_hand_poses'], kp['left_hand_poses']
    if preprocessing == 'fsboard':
        return right, left
    # Chicago single-person branch: a hand only on frames with a pose whose wrist is above its elbow (image y grows down).
    y = kp['pose_elbow_wrist_y']
    keep_r = np.array([y[i, 0] > y[i, 1] for i in kp['right_frame_indices']], dtype=bool).reshape(-1)
    keep_l = np.array([y[i, 2] > y[i, 3] for i in kp['left_frame_indices']], dtype=bool).reshape(-1)
    return right[keep_r], left[keep_l]


def read_all(args):
    import numpy as np
    import tempfile
    import torch
    sys.path.insert(0, os.environ['OPENFS_SRC'])
    from lib.datasets.fingerspelling import MediaPipeDataset
    from lib.models.recognizer import EncoderDecoderTransformer
    from lib.utils.dataloader import paired_collate_recog_fn
    from lib.utils.text_ctc_utils import get_autoreg_vocab, invert_to_chars
    torch.set_num_threads(1)
    preprocessing, max_len, chars = CHECKPOINTS[args.checkpoint]
    vocab_map, inv_vocab_map, char_list = get_autoreg_vocab(chars)
    model = EncoderDecoderTransformer(char_size=len(char_list) + 1, encoder_out_dim=len(char_list), input_dim=42, max_len=1024,
                                      d_model=256, nhead=8, num_layers=3, dim_feedforward=2048, dropout=0.1, activation='gelu',
                                      conventional_positional_encoding=False)
    model.load_state_dict(torch.load(args.ckpt_file, map_location='cpu', weights_only=True))
    model.eval()
    refs = json.loads(Path(args.refs).read_text()) if args.refs else {}
    files = sorted(Path(args.keypoints_dir).glob('*.npz'))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            if f.name.endswith('.tmp.npz'):
                continue
            kp = np.load(f, allow_pickle=False)
            right, left = select(kp, preprocessing)
            if args.only_hand == 'right':
                left = left[:0]
            elif args.only_hand == 'left':
                right = right[:0]
            row = {'clip': f.stem, 'checkpoint': args.checkpoint, 'preprocessing': preprocessing,
                   'mediapipe_version': str(kp['mediapipe_version']), 'frames': int(kp['frames']),
                   'right_frames': len(right), 'left_frames': len(left), 'hands': args.only_hand or 'both',
                   'instrument': INSTRUMENT}
            started = time.time()
            if len(right) == 0 and len(left) == 0:
                row['reading'] = ''
                row['note'] = 'no hand kept'
            else:
                one = Path(tmp) / 'one.npz'
                def obj(x):  # a one-element object array, as OpenFS's make_npz_fsboard stores each field
                    a = np.empty(1, dtype=object)
                    a[0] = x
                    return a
                np.savez(one, vidnames=obj(f.stem), right_hand_poses=obj({0: right}), left_hand_poses=obj({0: left}),
                         right_frame_indices=obj(np.arange(len(right))), left_frame_indices=obj(np.arange(len(left))),
                         words=obj('a'))  # the word only builds target ids, which generation never reads
                dataset = MediaPipeDataset(str(one), vocab_map, representation='2d', return_video_name=True,
                                           do_augm=False, do_reverse=False)
                batch = paired_collate_recog_fn([dataset[0]])
                with torch.no_grad():
                    out = model.generate(batch['poses'].float(), batch['rlh_seg'], batch['frame_idx'], max_len=max_len,
                                         bos_token_id=len(char_list), eos_token_id=0)
                row['reading'] = ''.join(invert_to_chars(out['output_ids'][0:1, 1:-1].cpu(), inv_vocab_map))
            row['read_seconds'] = round(time.time() - started, 3)
            row['extract_seconds'] = round(float(kp['seconds']), 2)
            if f.stem in refs:
                row.update(score(row['reading'], refs[f.stem], chars))
            rows.append(row)
            print(f"{f.stem}\t{row['reading']!r}" + (f"\tref {refs[f.stem]!r}" if f.stem in refs else ''), flush=True)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(''.join(json.dumps(r) + '\n' for r in rows))


def inner(argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--out-dir', required=True)
    e.add_argument('--still-frames', type=int, default=16)
    e.add_argument('media', nargs='+')
    r = sub.add_parser('read')
    for flag in ('--keypoints-dir', '--checkpoint', '--ckpt-file', '--output-file'):
        r.add_argument(flag, required=True)
    r.add_argument('--refs')
    r.add_argument('--only-hand', choices=('right', 'left'))
    args = p.parse_args(argv)
    if args.command == 'extract':
        for m in args.media:
            extract_one(m, args.out_dir, args.still_frames)
    else:
        read_all(args)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--inner']:
        return inner(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--venv')
    p.add_argument('--openfs-src')
    sub = p.add_subparsers(dest='command', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--out-dir', required=True)
    e.add_argument('--jobs', type=int, default=1)
    e.add_argument('--still-frames', type=int, default=16)
    e.add_argument('media', nargs='+')
    r = sub.add_parser('read')
    r.add_argument('--keypoints-dir', required=True)
    r.add_argument('--checkpoint', required=True, choices=sorted(CHECKPOINTS))
    r.add_argument('--ckpt-root')
    r.add_argument('--output-file', required=True)
    r.add_argument('--refs')
    r.add_argument('--only-hand', choices=('right', 'left'), help='diagnostic: drop the other hand (not OpenFS preprocessing)')
    return outer(p.parse_args(argv))


if __name__ == '__main__':
    main()
