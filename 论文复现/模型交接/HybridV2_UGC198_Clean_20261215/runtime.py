"""Minimal support for training and validation, extracted from the original experiment tree."""
import hashlib, os, json, math, time
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("UGC_OUT",str(HERE/"runs"))).resolve()
PARENT=HERE/"data"
V2=HERE/"weights/parent"
CLEAN=HERE/"weights/clean"
GOP_FRAMES=4
torch.set_num_threads(2)
cv2.setNumThreads(1)

def progress(items,label):
    for i,value in enumerate(items,1):
        print(f"{label} {i}/{len(items)}",flush=True)
        yield value

def read(path):
    return json.loads(path.read_text("utf-8-sig"))

def load_runtime():
    import lpips
    return None,lpips.LPIPS(net="alex",verbose=False).to("cuda").eval().requires_grad_(False)

@contextmanager
def exclusive(file, wait=False):
    import msvcrt
    with file.open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        yield

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
def rgb720(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (720, 1280):
        rgb = cv2.resize(rgb, (1280, 720), interpolation=cv2.INTER_CUBIC)
    return rgb

def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
def video_gops(path, count, *, frame_limit=None):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_limit is not None:
            frames = frame_limit
        if not capture.isOpened() or frames < GOP_FRAMES * count:
            raise ValueError(f"Cannot read {count} complete GOPs from {path}")
        starts = np.linspace(0, frames // GOP_FRAMES - 1, count, dtype=int) * GOP_FRAMES
        position = 0
        for start in starts:
            while position < start:
                if not capture.grab():
                    raise ValueError(f"Failed to seek {path.name} at {position}")
                position += 1
            group = []
            for _ in range(GOP_FRAMES):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Failed to decode {path.name} at {position}")
                group.append(frame)
                position += 1
            yield int(start), group
    finally:
        capture.release()
def read_clips(paths, info, count, label):
    for path in t.progress(paths, label):
        available = info[path.name]["decoded"]
        for frame, frames in t.video_gops(path, min(count, available // t.GOP_FRAMES),
                                          frame_limit=available):
            yield path.name, frame, frames
def target(frames,device):
    x=np.stack([rgb720(f) for f in frames])
    return torch.from_numpy(x).to(device).permute(0,3,1,2).float()/255.

def metric_db(mse):
    return -10*math.log10(max(1e-12,mse))

def calib(session,encode,decode,paths,info,n,device):
    losses={k:[] for k in session.levels}
    black=[]
    for i,(_,_,frames) in enumerate(read_clips(paths,info,n,"Dev calibration")):
        x=target(frames,device)
        black.append(x.square().mean().item())
        a,b=encode(frames,x)
        prepared=session.prepare(a,b)
        for k in session.levels:
            ps=session.send(prepared,i,k,0)
            y,_,level=session.receive(ps,i)
            pred=decode([t.to(device) for t in y],level)
            losses[k].append((pred-x).square().mean().item())
    return {k:metric_db(np.mean(v)) for k,v in losses.items()},metric_db(np.mean(black))

def summary(rows):
    rates=[v["kbps"] for v in rows]
    valid=[v for v in rows if v["decoded"]]
    return dict(gops=len(rows),decoded=len(valid),freeze=sum(v["status"]=="freeze" for v in rows),
        black=sum(v["status"]=="black" for v in rows),actual_loss=sum(v["drops"] for v in rows)/sum(v["packets"] for v in rows),
        mean_kbps=float(np.mean(rates)),peak_kbps=max(rates),over_1000=sum(v>1000 for v in rates),
        all_psnr=metric_db(np.mean([v["mse"] for v in rows])),all_lpips=float(np.mean([v["lpips"] for v in rows])),
        decoded_psnr=metric_db(np.mean([v["mse"] for v in valid])) if valid else None,
        decoded_lpips=float(np.mean([v["lpips"] for v in valid])) if valid else None,
        lpips_ge_06=sum(v["lpips"]>=.6 for v in rows))

t=SimpleNamespace(progress=progress,video_gops=video_gops,GOP_FRAMES=4,write_json=write_json)
prefix=SimpleNamespace(read=read,large=SimpleNamespace(atomic_save=atomic_save))
grid=SimpleNamespace(cycle=SimpleNamespace(exclusive=exclusive),read_clips=read_clips)
