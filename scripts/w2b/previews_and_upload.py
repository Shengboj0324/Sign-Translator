# W2(b): small side-by-side previews (before | E | W) of the renders, kept locally, and a write-once upload of the full renders
# (avatar.mp4, verification.json, the rendered state) plus an INDEX.json to R2 under round20/noise/. Refuses any existing key.
import os, sys, json, glob, hashlib, subprocess
WT = os.path.expanduser("~/src/Sign-Translator/.claude/worktrees/agent-a5345fdb811ea148c")
sys.path[:0] = [WT, WT + "/scripts"]
import boto3

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/renders/"
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/noise/"
COMMIT = sys.argv[1]
UPLOAD = "--upload" in sys.argv
KINDS = ("before", "edge", "after")
LABEL = dict(before="official", edge="E 5Hz o4", after="W 1.9Hz o1")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


clips = sorted(int(os.path.basename(p)[:3]) for p in glob.glob(D + "*-meta.json"))
os.makedirs(D + "previews", exist_ok=True)
index = dict(kind="w2b-finger-filter-renders", commit=COMMIT, report="reports/w2b_finger_filter.md",
             note="non-rater D20 sentences, official form rebuilt (scripts/w2b/gen_rebuild.py); before = official state, "
                  "edge = composition_v2.finger_filter_state(5, order=4), after = finger_filter_state(1.9, order=1); "
                  "rendered by scripts/render_avatar.py unchanged", clips=[])
files = []
for c in clips:
    meta = json.load(open(D + f"{c:03d}-meta.json"))
    row = dict(meta, renders={})
    for k in KINDS:
        v = json.load(open(D + f"{c:03d}-{k}/verification.json"))
        mp4 = D + f"{c:03d}-{k}/avatar.mp4"
        assert sha(mp4) == v["video_sha256"], (c, k)
        row["renders"][k] = dict(video_sha256=v["video_sha256"], render_settings_sha256=v["render_settings_sha256"],
                                 frames=v["frames"], finger_speed_drawn={s: v["motion"]["articulation_after"][s]["finger_speed_rad_s"]["raw"] for s in ("L", "R")},
                                 keys=dict(video=f"{PREFIX}{c:03d}-{k}/avatar.mp4", verification=f"{PREFIX}{c:03d}-{k}/verification.json",
                                           state=f"{PREFIX}states/{c:03d}-{k}.npz"))
        files += [(mp4, row["renders"][k]["keys"]["video"]), (D + f"{c:03d}-{k}/verification.json", row["renders"][k]["keys"]["verification"]),
                  (D + f"states/{c:03d}-{k}.npz", row["renders"][k]["keys"]["state"])]
    # preview: three panels side by side, 256 px each, labelled
    out = D + f"previews/{c:03d}-before-edge-after.mp4"
    if not os.path.exists(out):
        ins = sum([["-i", D + f"{c:03d}-{k}/avatar.mp4"] for k in KINDS], [])
        filt = ";".join(f"[{i}:v]scale=256:-2[v{i}]" for i in range(3)) + ";[v0][v1][v2]hstack=inputs=3[v]"
        subprocess.run(["nice", "-n", "10", "ffmpeg", "-loglevel", "error", *ins, "-filter_complex", filt, "-map", "[v]",
                        "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", out], check=True)
    row["preview_local"] = out
    index["clips"].append(row)
settings = {r["renders"][k]["render_settings_sha256"] for r in index["clips"] for k in KINDS}
index["render_settings_sha256"] = sorted(settings)
open(D + "INDEX.json", "w").write(json.dumps(index, indent=1))
print(json.dumps(dict(clips=clips, settings=sorted(settings), files=len(files)), indent=1))
if UPLOAD:
    assert len(settings) == 1, "renders from different code: re-render first"
    c = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"]); b = os.environ["R2_BUCKET"]
    files.append((D + "INDEX.json", PREFIX + "INDEX.json"))
    for _, key in files:
        try:
            c.head_object(Bucket=b, Key=key)
            raise SystemExit(f"{key} exists: write-once, refused")
        except c.exceptions.ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                raise
    for path, key in files:
        c.upload_file(path, b, key)
        h = c.head_object(Bucket=b, Key=key)
        assert h["ContentLength"] == os.path.getsize(path), key
        print("put", key, h["ContentLength"])
