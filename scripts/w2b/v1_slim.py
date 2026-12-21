# Download instrument v1's checkpoint (best.json of back-translator-kp2d-uwb-ft-v1) to scratch by streaming, hash it, and keep
# only what load_translator uses for this kind (kind, config, EMA weights) in a slim file, loaded with mmap so the process stays
# under 4 GB. The full download is deleted afterwards.
import os, sys, json, hashlib
WT = os.path.expanduser("~/src/Sign-Translator/.claude/worktrees/agent-a5345fdb811ea148c")
sys.path[:0] = [WT, WT + "/scripts"]
import boto3, torch

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/v1/"
os.makedirs(D, exist_ok=True)
c = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"])
b = os.environ["R2_BUCKET"]
best = json.loads(c.get_object(Bucket=b, Key="training-runs/back-translator-kp2d-uwb-ft-v1/best.json")["Body"].read())
key = best["checkpoint_key"]
full = D + "full.pt"
h = hashlib.sha256()
with open(full, "wb") as f:
    body = c.get_object(Bucket=b, Key=key)["Body"]
    for chunk in iter(lambda: body.read(1 << 24), b""):
        f.write(chunk); h.update(chunk)
sha = h.hexdigest()
saved = torch.load(full, map_location="cpu", weights_only=False, mmap=True)
assert saved.get("kind") == "keypoints_to_text_t5", saved.get("kind")
weights = saved.get("ema") or saved["model"]
slim = dict(kind=saved["kind"], config=saved["config"], ema={k: v.clone() for k, v in weights.items()},
            source=dict(key=key, sha256=sha, step=best.get("step"), used="ema" if saved.get("ema") else "model"))
torch.save(slim, D + "v1_slim.pt")
del saved, weights
os.remove(full)
json.dump(slim["source"], open(D + "source.json", "w"))
print(json.dumps(slim["source"]))
