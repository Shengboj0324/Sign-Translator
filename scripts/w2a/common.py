# W2(a) shared helpers: R2 client, zip members by ranged reads, D20 list and member maps. Read-only on R2.
import os, sys, io, json, zipfile, hashlib
REPO = os.path.expanduser("~/src/Sign-Translator")
sys.path[:0] = [REPO, REPO + "/scripts"]
import os
W1 = os.environ.get("W2A_W1_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w1/data/h2s/")  # W1 audit scratch (How2Sign clip index)
W2 = os.environ.get("W2A_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/")  # working folder; features also in R2 round20/w2a-two-view/
H = "acquisition/2026-10-17-v1/how2sign-public/"
ZIPS = {"front": H + "train_rgb_front_clips.zip", "side": H + "train_rgb_side_clips.zip"}
FRONT_STATES = "acquisition/2026-10-17-v1/derived/how2sign-video-estimate-v1/states/"

def s3():
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"])

def bucket():
    return os.environ["R2_BUCKET"]

def d20():
    recs = json.load(open(W1 + "d20.json"))["records"]
    for r in recs:   # never c00, never test: D20 is How2Sign train partition, groups c01/c03/c05
        assert r["signer_component"] in ("c01", "c03", "c05"), r
    return recs

def members():
    out = {}
    for v in ("front", "side"):
        m = json.load(open(W1 + f"train_{v}_manifest.json"))
        assert m["key"] == ZIPS[v]
        out[v] = {os.path.basename(x["name"])[:-4]: x for x in m["members"]}
    return out

def open_zip(view):
    from extract_video_states import StoreRangeFile
    c = s3()
    return zipfile.ZipFile(io.BufferedReader(StoreRangeFile(c, bucket(), ZIPS[view]), 1 << 20))
