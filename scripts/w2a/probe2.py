import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from pathlib import Path
import numpy as np
from signtranslator.data_engineering.video_landmarks import extract_clip, verify_models, assign_hands, L_SHOULDER, R_SHOULDER
models = verify_models(Path(os.path.expanduser("~/.sign-translator-ops/models")))
for v in sys.argv[1:]:
    t0 = time.time()
    clip = extract_clip(Path(W2 + f"vid/probe/{v}.mp4"), models, roi=True, hand_scale=.9)
    dt = time.time() - t0
    size = np.array(clip.image_size, float)
    px = clip.pose_image * size
    sh = np.linalg.norm(px[:, L_SHOULDER] - px[:, R_SHOULDER], axis=1)[clip.pose_found]
    a = assign_hands(clip)
    print(v, f"{dt:.1f}s", len(clip.times), "pose", clip.pose_found.mean().round(3), "shoulder px median", np.median(sh).round(1),
          "hands found slots", clip.hands_found.mean(0).round(3), "assigned L/R", a["Left"][1].mean().round(3), a["Right"][1].mean().round(3), flush=True)
