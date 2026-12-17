"""Probe: load SCV1 weight from the uploaded repo copy, encode one GOP, time it.
Read-only on the source repo; writes nothing there."""
import sys, time, json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
sys.path.insert(0, str(ROOT))
from scalable.runtime import configure, sha256
configure()
import torch
from scalable.model import load_model

torch.set_num_threads(4)
card = json.loads((ROOT / "weights/model_card.json").read_text(encoding="utf-8"))
wpath = ROOT / "weights/scv1_common16_6bit_epoch15.pt"
h = sha256(wpath)
print("checkpoint sha256:", h, "match:", h == card["sha256"], flush=True)

t0 = time.time()
model, saved = load_model(wpath, "cpu")
model.eval()
print("load seconds:", round(time.time()-t0, 2), "step:", saved.get("step"), flush=True)

# synthetic GOP [1,4,3,256,256]
torch.manual_seed(0)
video = torch.rand(1, 4, 3, 256, 256)
with torch.no_grad():
    t0 = time.time()
    base, enh, aux = model.encode_features(video)
    enc_s = time.time()-t0
    t0 = time.time()
    out0 = model.decode_features(base, enh, 0)
    dec_s = time.time()-t0
    out5 = model.decode_features(base, enh, 5)
    out8 = model.decode_features(base, enh, 8)

def stats(x):
    return dict(shape=list(x.shape), min=float(x.min()), max=float(x.max()),
                mean=round(float(x.mean()),5), std=round(float(x.std()),5),
                unique_approx=len(torch.unique(x)))

print("base:", stats(base), flush=True)
print("enh :", stats(enh), flush=True)
print("encode_s:", round(enc_s,3), "decode_s:", round(dec_s,3), flush=True)
# quant levels should be from -1..1 step 2/63 -> 64 levels
print("base unique vals:", sorted(torch.unique(base).tolist())[:5], "...", sorted(torch.unique(base).tolist())[-5:], flush=True)
res = dict(sha256=h, sha_match=(h==card["sha256"]), step=saved.get("step"),
           base=stats(base), enh=stats(enh), encode_s=enc_s, decode_s=dec_s)
(Path(__file__).resolve().parents[1] / "results" / "probe.json").write_text(
    json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("OK", flush=True)
