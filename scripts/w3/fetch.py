# W3 fetch: read-only R2 reads into the local scratch folder. Never writes to R2. Never unpickles anything.
# Usage: fetch.py smplx | sa [N] | states [N]
import os, sys, io, json, zipfile, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, REPO + "/scripts"]
from extract_video_states import StoreRangeFile
import boto3

W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
W1 = "/private/tmp/claude-501/s/211360666117/scratchpad/w1/data/h2s/"
A30 = "acquisition/2026-10-30-v1/"
SMPLX_ZIP, SMPLX_ZIP_SIZE = A30 + "smplx-v1.1/files/models_smplx_v1_1.zip", 870108517
SA_ZIP, SA_ZIP_SIZE = A30 + "signavatars/files/asl-language-default/how2sign_pkls_default_shape.zip", 14851588777
SA_INNER = "how2sign_pkls_cropTrue_shapeFalse"
MONO = "acquisition/2026-10-17-v1/derived/how2sign-video-estimate-v1/"
REPORTS = MONO + "reports/"
MONO_REPORTS = {f"{REPORTS}train_rgb_front_clips-shard-{i:03d}-of-008.json": sha for i, sha in enumerate((
    "c4b5c02d8244ad61e61da231385318f07a73f738452f806d2ce3c2150d02fda7", "8caf0176fcf6318f4aa623658016676a89112bdc7d8c0c083a366e9885f135a8",
    "710e68880f745848a60efda1e2d3b217e9c64f64626ed03fbf62a75883b8a824", "2222b896371a3d1f0949671c241ba0d9d667dbda34ea80acd71bb13df14018de",
    "b4f8e34a4e98b4a4676df8ad693defe9a6e991fde20231f5308bcf28c20d784c", "6f2cd81d87be0386709ffe2ec73d566f932891a39bce01396a79e6c47baa697f",
    "a675fd716b2bc1fb3b398e25863c5851afaa25eca1f73025e256d4f3ee7cf407", "26361e9311dfce0ec5c6d2197c3f0c3e02a04e43da34c6f7e97d8a5fe8036804"))}   # scripts/path_read.py

_local = threading.local()
def s3():
    if not hasattr(_local, "c"):
        _local.c = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"])
    return _local.c
B = os.environ["R2_BUCKET"]

def d20():
    recs = json.load(open(W1 + "d20.json"))["records"]
    for r in recs:
        assert r["signer_component"] in ("c01", "c03", "c05"), r     # never c00
        assert r["sign"].endswith("-rgb_front") and "/" not in r["sign"] and ".." not in r["sign"]
    assert len(recs) == 500
    return recs

def get(key):
    return s3().get_object(Bucket=B, Key=key)["Body"].read()

def zip_of(key, size):
    f = StoreRangeFile(s3(), B, key)
    assert f.size == size, (key, f.size)
    return zipfile.ZipFile(io.BufferedReader(f, 1 << 20))

def smplx():
    z = zip_of(SMPLX_ZIP, SMPLX_ZIP_SIZE)
    for name in ("SMPLX_NEUTRAL.npz", "SMPLX_MALE.npz", "SMPLX_FEMALE.npz"):
        dst = W + "smplx/" + name
        if os.path.exists(dst):
            continue
        raw = z.read("models/smplx/" + name)
        open(dst, "wb").write(raw)
        print(name, len(raw), hashlib.sha256(raw).hexdigest(), flush=True)

def sa(n):
    recs = d20()[:n]
    out = W + "raw/sa/"
    shas = json.load(open(out + "index.json")) if os.path.exists(out + "index.json") else {}
    todo = [r["sign"] for r in recs if r["sign"] not in shas]
    chunks = [todo[i::4] for i in range(4)]
    lock = threading.Lock()
    def work(signs):
        z = zip_of(SA_ZIP, SA_ZIP_SIZE)
        for s in signs:
            try:
                info = z.getinfo(f"{SA_INNER}/{s}.pkl")
            except KeyError:
                with lock: shas[s] = None
                continue
            assert info.file_size < 64 << 20
            raw = z.read(info)
            open(out + s + ".pkl.bin", "wb").write(raw)
            with lock: shas[s] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, chunks))
    json.dump(shas, open(out + "index.json", "w"), indent=0, sort_keys=True)
    print("sa", len(shas), sum(v is None for v in shas.values()), "missing", flush=True)

def states(n):
    recs = d20()[:n]
    wanted = {r["sign"] for r in recs}
    rows = {}
    for key, sha in sorted(MONO_REPORTS.items()):
        raw = get(key)
        assert hashlib.sha256(raw).hexdigest() == sha, key
        for row in json.loads(raw)["results"]:
            s = row.get("sample_id")
            if s in wanted:
                here = (row.get("state_key"), row.get("state_sha256"))
                assert rows.setdefault(s, here) == here
    idx = {}
    jobs = []
    for r in recs:
        s = r["sign"]
        mk, msha = rows[s]
        assert mk == f"{MONO}states/{s}.npz", mk
        jobs.append(("mono", s, mk, msha))
        jobs.append(("tv", s, r["state_key"], r["state_sha256"]))
    def work(j):
        kind, s, key, sha = j
        dst = W + f"raw/{kind}/{s}.npz"
        if not (os.path.exists(dst) and hashlib.sha256(open(dst, "rb").read()).hexdigest() == sha):
            raw = get(key)
            assert hashlib.sha256(raw).hexdigest() == sha, key
            open(dst, "wb").write(raw)
        return kind, s, key, sha
    with ThreadPoolExecutor(4) as ex:
        for kind, s, key, sha in ex.map(work, jobs):
            idx.setdefault(s, {})[kind] = dict(key=key, sha256=sha)
    json.dump(idx, open(W + "raw/states_index.json", "w"), indent=0, sort_keys=True)
    print("states", len(idx), flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    dict(smplx=lambda: smplx(), sa=lambda: sa(n), states=lambda: states(n))[mode]()
