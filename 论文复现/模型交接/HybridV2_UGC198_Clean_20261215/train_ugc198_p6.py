"""Hybrid V2 720p / P6. Each phase visits all complete source GOPs once.
No network, training, or writes without --run. Resume at video boundaries.
"""
import argparse
import base64
from collections import Counter
import copy
import json
import math
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import fetch_ugc_robustness as cloud
import ugc_credential
from evaluate_p6_tiers import video_bytes, Protected, run, p, h
from train_hybrid_receiver_v2 import Codec

ROOT = h.ROOT / "ugc198_hybrid_v2_p6_r1"
V2_SHA = "7bbb8dad6a8c913cc6d2b4bc45edb11d3efb8fa78dcb89b6315995ff98a836f3"
SEED = 20261214
MODES = ("clean", "random5", "random10", "burst3")
RATE = dict(clean=0., random3=.03, random5=.05, random10=.10, random15=.15, burst3=0., burst5=0.)
read, write, save = h.prefix.read, h.t.write_json, h.prefix.large.atomic_save


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def manifest():
    old = read(h.PARENT/"sources.json")
    prior = {r["name"]: r for r in old}
    rows = {}
    for entry in json.loads(cloud.MANIFEST.read_text("utf-8-sig")):
        name = Path(entry["name"]).name
        if not name.endswith(".mkv") or name in rows or ":" in name:
            raise ValueError(name)
        md5 = base64.b64decode(entry["md5Hash"], validate=True).hex()
        if name in prior and md5 != prior[name]["md5"]:
            raise ValueError("Split hash changed: "+name)
        rows[name] = dict(name=name, size=int(entry["size"]), md5=md5,
                          split=prior.get(name, {}).get("split", "train"))
    if (not prior.keys() <= rows.keys() or len(prior) != 104 or
            Counter(r["split"] for r in rows.values()) != dict(train=198, dev=8, test=24)
            or len({r["md5"] for r in rows.values()}) != 230):
        raise ValueError("Unexpected UGC manifest or split")
    holds = {key:[cloud.CACHE / r["cache"] / r["name"] for r in old if r["split"] == key]
             for key in ("dev", "test")}
    local = {}
    for f in cloud.CACHE.parent.rglob("*.mkv"):
        if f.name in rows and f.is_file() and f.stat().st_size == rows[f.name]["size"]:
            local[f.name] = f
    train = [n for n in rows if rows[n]["split"] == "train"]
    random.Random(SEED).shuffle(train)
    train.sort(key=lambda n:n not in local)
    missing = [n for n in train if n not in local]
    print(f"Train {len(train)} (local {len(train)-len(missing)}, cloud {len(missing)}, "
          f"{sum(rows[n]['size'] for n in missing)/cloud.GIB:.2f} GiB/phase); dev 8; test 24")
    print(f"Free {shutil.disk_usage(ROOT.anchor).free/cloud.GIB:.1f} GiB; output {ROOT}")
    return rows, holds, train, local


def verify(path, row):
    if path.stat().st_size != row["size"] or cloud.file_digest(path).hex() != row["md5"]:
        raise ValueError("Source MD5/size mismatch: "+path.name)


class Cache:
    def __init__(self, folder, rows, local):
        self.folder, self.rows, self.local = folder, rows, local
        self.client, self.remote = None, None
        folder.mkdir(exist_ok=True)
        if folder.resolve() != folder.absolute():
            raise ValueError("Refuse redirected staging directory")

    def owned(self, name):
        if self.rows[name]["split"] != "train" or Path(name).name != name:
            raise ValueError(name)
        path = self.folder/name
        for f in (path, path.with_suffix(".mkv.part")):
            if f.resolve() != f.absolute() or (f.exists() and f.stat().st_nlink > 1):
                raise ValueError("Refuse linked staging file")
        return path

    def clean(self, name):
        path = self.owned(name)
        if path.is_file():
            verify(path, self.rows[name])
            path.unlink()

    def get(self, name):
        row = self.rows[name]
        path = self.owned(name)
        if shutil.disk_usage(self.folder).free < 2*cloud.GIB:
            raise RuntimeError("Less than 2 GiB free on D")
        if path.exists():
            verify(path, row)
            return path
        if name in self.local:
            verify(self.local[name], row)
            return self.local[name]
        if shutil.disk_usage(self.folder).free < row["size"] + 10*cloud.GIB:
            raise RuntimeError("Insufficient space on D: need video size + 10 GiB free")
        for delay in (0, 8, 25, 60):
            time.sleep(delay)
            try:
                if self.client is None:
                    self.client = cloud.Baidu(ugc_credential.get_token())
                if self.remote is None:
                    self.remote = self.client.files(cloud.REMOTE, set(self.rows)-set(self.local))
                item = self.remote[name]
                if int(item["size"]) != row["size"]:
                    raise ValueError("Remote size mismatch")
                cloud.fetch_clip(self.client, int(item["fs_id"]), path, row["size"], bytes.fromhex(row["md5"]))
                return path
            except Exception as err:
                # Never echo a signed URL or access token in an exception.
                print("Cloud:", type(err).__name__, getattr(err,"code",""), name, flush=True)
                self.remote = None
        raise RuntimeError("Check Baidu access / .part and run the same command to resume: "+name)


def sequential(path, meta=None):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError("Cannot open "+path.name)
        nominal = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        frames, count = [], 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
            count += 1
            if len(frames) == 4:
                yield frames, nominal
                frames = []
        if meta is not None:
            meta.update(decoded_frames=count, tail_frames=count%4)
        if count < 4:
            raise ValueError("No complete GOP in "+path.name)
        if count != nominal:
            print(f"  {path.name}: decoded {count} / header {nominal} frames, tail {count%4}")
    finally:
        video.release()


class Link:
    """Same P6 wire bytes and RS decoder as loopback. In-memory erasure simulation."""
    def __init__(self, session, curve, black, first=0):
        self.s = session
        self.ctrl = Protected(session, curve, black)
        self.ctrl.last = first-1
        self.history = []

    def step(self, prepared, i, mode, uniforms, rng, cap=1000, evaluation=False):
        self.ctrl.budget = video_bytes(cap)
        k,m = self.ctrl.choose(prepared)
        packets = self.s.send(prepared, i, k, m)
        n = len(packets)
        mask = uniforms[:n] < RATE[mode]
        if mode.startswith("burst") and (not evaluation or i%3 == 1):
            length = int(mode[-1])
            start = int(rng.integers(n-length+1))
            mask[start:start+length] = True
        received = [pkt for pkt, lost in zip(packets, mask, strict=True) if not lost]
        levels, lost, _ = self.s.receive(received, i)
        self.history = ([lost]+self.history)[:3]
        fb = p.feedback(i, self.history, levels is not None, p.wire(received))
        self.ctrl.update(None if mode != "clean" and i%17 == 8 else fb, i+1)
        rate = (p.wire(packets)+p.FEEDBACK.size+p.IP)*.048+p.AUDIO
        if rate > cap+1e-6:
            raise ValueError("P6 budget exceeded")
        return levels, dict(k=k, m=m, packets=n, drops=int(mask.sum()), kbps=rate,
                            decoded=levels is not None)


def update(model, opt, metric, x, compact, received, index):
    # Exact received symbols in forward. Straight-through only for delivered values.
    levels = [z.to(x.device) for z in received]
    if compact[0].requires_grad:
        levels = [z+(a-a.detach())*(z!=0) for z,a in zip(levels,compact,strict=True)]
    # Codec.decode normally freezes the core. Allow gradients through its receiver here.
    original = model.core.decode(levels)
    y = model.head(original, levels, model.core.dc, slice(None))
    j = index%4
    d = metric(y[j:j+1],x[j:j+1],normalize=True).mean()
    loss = (F.mse_loss(y,x)+.1*F.l1_loss(y,x)+.045*(d+1.5*F.relu(d-.55))
            +.03*F.l1_loss(y[1:]-y[:-1],x[1:]-x[:-1]))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.item()


def fit_video(path, phase, index, model, opt, ema, metric, session, curve, black):
    link = Link(session, curve, black)
    rng = np.random.default_rng([SEED,index,int(phase=="loss")])
    model.train()
    stats = Counter()
    total = 0.
    start = time.monotonic()
    meta = {}
    for i,(frames,nominal) in enumerate(sequential(path,meta)):
        x = run.target(frames,"cuda")
        if rng.random() < .5:
            x = x.flip(3)
        if phase == "clean":
            mode,cap = "clean",1000
        else:
            mode = str(rng.choice(["clean","random3","random5","random10","random15","burst3","burst5"],
                                  p=[.2,.1,.25,.17,.08,.15,.05]))
            cap = int(rng.choice([600,750,1000],p=[.15,.15,.70]))
        compact = model.encode(x)
        received, row = link.step(session.prepare(*compact),i,mode,rng.random(32),rng,cap)
        stats[mode] += 1
        stats["gops"] += 1
        stats["packets"] += row["packets"]
        stats["drops"] += row["drops"]
        stats["tier_"+str(row["k"])] += 1
        if received is None:
            stats["unrecoverable"] += 1
            continue
        total += update(model,opt,metric,x,compact,received,i+index)
        stats["updates"] += 1
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters(),strict=True):
                if b.requires_grad:
                    a.lerp_(b,.005)
        if i%50 == 0 or i+1 == nominal//4:
            print(f"  GOP {i+1}/{nominal//4}  loss {total/stats['updates']:.5f}  "
                  f"{(i+1)/(time.monotonic()-start):.1f} GOP/s",flush=True)
    if not stats["updates"]:
        raise ValueError("No usable GOPs: "+path.name)
    return dict(name=path.name, nominal=nominal, mean_loss=total/stats["updates"], **meta, **stats)


@torch.no_grad()
def evaluate(model, metric, paths, info, count, session, curve, black, label, seed):
    model.eval()
    rows = {m:[] for m in MODES}
    prev, prev_start = None, -4
    for i,(name,start,frames) in enumerate(h.grid.read_clips(paths,info,count,label)):
        if prev != name:
            links = {m:Link(session,curve,black,i) for m in MODES}
            last = {}
        x = run.target(frames,"cuda")
        prep = session.prepare(*model.encode(x))
        rng = np.random.default_rng([seed,i,17])
        uniforms = rng.random(32)
        for mode in MODES:
            levels,row = links[mode].step(prep,i,mode,uniforms,rng,evaluation=True)
            if levels is not None:
                y = model.decode([z.cuda() for z in levels])
                last[mode] = y[-1:].clone()
                status = "decoded"
            elif mode in last and start == prev_start+4:
                y = last[mode].expand_as(x)
                status = "freeze"
            else:
                y,status = torch.zeros_like(x),"black"
            mse = (y-x).square().mean().item()
            lpips = float(metric(y,x,normalize=True).mean())
            if not math.isfinite(mse+lpips):
                raise ValueError("Nonfinite evaluation")
            rows[mode].append(dict(file=name,start=start,status=status,mse=mse,lpips=lpips,**row))
        prev,prev_start = name,start
    if any(len(rr) != len(paths)*count for rr in rows.values()):
        raise ValueError("Incomplete evaluation")
    summary = {m:run.summary(rr) for m,rr in rows.items()}
    for m,v in summary.items():
        print(f"{label} {m} PSNR {v['all_psnr']:.3f}  LPIPS {v['all_lpips']:.5f}  "
              f"decoded {v['decoded']}/{v['gops']}  {v['mean_kbps']:.1f} kbps")
    return dict(summary=summary,rows=rows,seed=seed)


def score(phase, summary):
    weights = (.75,.1,.05,.1) if phase=="clean" else (.2,.4,.2,.2)
    return sum(w*(summary[m]["all_psnr"]-25*summary[m]["all_lpips"])
               for m,w in zip(MODES,weights,strict=True))


def optimizer(model, phase):
    model.core.sender.requires_grad_(phase=="clean")
    model.core.receiver.requires_grad_(True)
    groups = [dict(params=model.core.receiver.parameters(),lr=1e-5),
              dict(params=model.head.parameters(),lr=2e-5)]
    if phase == "clean":
        groups.append(dict(params=model.core.sender.parameters(),lr=5e-6))
    return torch.optim.AdamW(groups)


@torch.no_grad()
def calibrate(model,session,dev,info):
    model.eval()
    return run.calib(session,lambda frames,x:model.encode(x),lambda levels,k:model.decode(levels),
                     dev,info,2,"cuda")


def phase_run(phase, rows, holds, order, local, info, metric):
    out = ROOT/phase
    out.mkdir(exist_ok=True)
    parent = run.V2/"best.pt" if phase=="clean" else ROOT/"clean"/"best.pt"
    if phase == "loss" and not (ROOT/"clean"/"summary.json").exists():
        raise RuntimeError("Finish clean first with --phase clean --run")
    sha = h.digest(parent)
    expected = V2_SHA if phase=="clean" else read(ROOT/"clean"/"summary.json")["sha256"]
    if sha != expected:
        raise ValueError("Parent checkpoint changed")
    done = out/"summary.json"
    if done.exists():
        if h.digest(out/"best.pt") != read(done)["sha256"] or read(done)["parent"] != sha:
            raise ValueError("Completed run hash mismatch")
        print("Already complete",out)
        return
    model = Codec()
    model.load_state_dict(load(parent)["model"],strict=True)
    model.cuda()
    opt = optimizer(model,phase)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    session = p.Session(3,sha)
    cache = Cache(out/"stage",rows,local)
    last = out/"last.pt"
    history = []
    if last.exists():
        state = load(last)
        history = state["history"]
        if state["parent"] != sha or [r["name"] for r in history] != order[:len(history)]:
            raise ValueError("Resume plan mismatch")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        curve,black = state["curve"],state["black"]
        for item in history:
            if item["staged"]:
                cache.clean(item["name"])
        del state
    else:
        curve,black = calibrate(model,session,holds["dev"],info)
        curve = {k:float(v) for k,v in curve.items()}
        black = float(black)
        baseline = evaluate(model,metric,holds["dev"],info,8,session,curve,black,"Dev baseline",137)
        write(out/"dev_parent.json",baseline)
    print(f"{phase}: resume at {len(history)}/{len(order)} videos",flush=True)
    for idx in range(len(history),len(order)):
        name = order[idx]
        print(f"[{phase}] {idx+1}/{len(order)} {name}",flush=True)
        path = cache.get(name)
        stats = fit_video(path,phase,idx,model,opt,ema,metric,session,curve,black)
        stats["staged"] = path.parent == cache.folder
        history.append(stats)
        save(dict(parent=sha,model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                  history=history,curve=curve,black=black),last)
        if load(last)["history"][-1] != stats:
            raise RuntimeError("Checkpoint readback failed")
        write(out/"progress.json",history)
        if stats["staged"]:
            cache.clean(name)
        print(f"  saved {idx+1}/{len(order)}, cumulative {sum(v['gops'] for v in history)} GOPs",flush=True)
    write(out/"progress.json",history)
    ref = read(out/"dev_parent.json")["summary"]
    candidates = {}
    # Both candidates have seen every training source. The reference is reported separately.
    for label,net in (("last",model),("ema",ema)):
        trial = evaluate(net,metric,holds["dev"],info,8,session,curve,black,"Dev "+label,137)
        write(out/f"dev_{label}.json",trial)
        ss = trial["summary"]
        clean_safe = (ss["clean"]["all_psnr"] >= ref["clean"]["all_psnr"]-.15 and
                      ss["clean"]["all_lpips"] <= ref["clean"]["all_lpips"]+.002)
        candidates[label] = (clean_safe,score(phase,ss))
    chosen = max(candidates,key=candidates.get)
    best = model if chosen=="last" else ema
    save(dict(format="hybrid_e8_receiver_v2",phase=phase,profile="spatial",feature_bits=6,
              epoch=1,parent_sha256=sha,selected=chosen,dev_score=candidates[chosen][1],
              model=best.state_dict(),train_videos=len(history)),out/"best.pt")
    fingerprint = h.digest(out/"best.pt")
    session = p.Session(3,fingerprint)
    curve,black = calibrate(best,session,holds["dev"],info)
    test = evaluate(best,metric,holds["test"],info,12,session,curve,black,"Test "+phase,42)
    write(out/"test.json",dict(checkpoint=fingerprint,dev_curve=curve,black=black,**test))
    report = dict(phase=phase,parent=sha,sha256=fingerprint,selected=chosen,dev_candidates=candidates,
                  parent_dev_score=score(phase,ref),clean_guard_passed=candidates[chosen][0],
                  improved_dev_score=candidates[chosen][1]>score(phase,ref),
                  train_videos=len(history),train_gops=sum(v["gops"] for v in history),
                  updates=sum(v["updates"] for v in history),unrecoverable=sum(v.get("unrecoverable",0) for v in history),
                  test=test["summary"],scope="720p original cadence, 24fps normalized P6 incl. 64 kbps audio reserve. In-memory packet loss, no live link. 24 previously evaluated test sources, 12 samples each.")
    write(done,report)
    print("Complete",out,"selected",chosen,"clean guard",report["clean_guard_passed"],
          "improved dev score",report["improved_dev_score"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["clean","loss","both"],default="clean")
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    rows,holds,order,local = manifest()
    if h.digest(run.V2/"best.pt") != V2_SHA:
        raise ValueError("V2 fingerprint mismatch")
    if not args.run:
        print("Plan only. Use --phase clean --run, then --phase loss --run, or --phase both --run")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    torch.manual_seed(SEED)
    ROOT.mkdir(parents=True,exist_ok=True)
    with h.grid.cycle.exclusive(ROOT/"run.lock"):
        plan = ROOT/"plan.json"
        if plan.exists():
            previous = read(plan)
            if (previous["rows"] != rows or sorted(previous["order"]) != sorted(order)
                    or previous["seed"] != SEED):
                raise ValueError("Dataset changed since initial run")
            order = previous["order"]
        else:
            write(plan,dict(rows=rows,order=order,seed=SEED,parent=V2_SHA,
                            phases=["clean: sender,receiver,head","loss: receiver,head"],
                            script=h.digest(Path(__file__))))
        for f in h.t.progress(holds["dev"]+holds["test"],"Verify dev/test"):
            verify(f,rows[f.name])
        info = read(h.PARENT/"source_info.json")
        _,metric = h.load_runtime()
        for phase in (["clean","loss"] if args.phase=="both" else [args.phase]):
            phase_run(phase,rows,holds,order,local,info,metric)


if __name__=="__main__":
    main()
