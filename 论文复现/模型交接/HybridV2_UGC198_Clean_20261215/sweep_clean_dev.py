"""Choose a Hybrid V2 interpolation on held-out dev only. No optimizer steps."""
import argparse
from pathlib import Path
import torch
import train_ugc198_p6 as t

CLEAN_SHA="c8faad8f79afb0198ae1a1c612ca2c16565a13cfd8ef28f1bd290c92598344f0"
ALPHAS=(0.,.125,.25,.375,.5,.625,.75,.875,1.)

def interpolate(old, new, alpha):
    if not 0 <= alpha <= 1 or old.keys()!=new.keys():
        raise ValueError("Incompatible keys or interpolation coefficient")
    result={}
    for name, x in old.items():
        y=new[name]
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError(name)
        if name.startswith(("core.sender.","core.receiver.","head.")) and x.is_floating_point():
            result[name]=x if alpha==0 else y if alpha==1 else torch.lerp(x,y,alpha)
        elif torch.equal(x,y):
            result[name]=x
        else:
            raise ValueError("Unexpected changed buffer: "+name)
    return result

def choose(results):
    base=results[0.]
    def eligible(r):
        return (r["clean"]["all_psnr"] >= base["clean"]["all_psnr"]-.15
            and r["clean"]["all_lpips"] <= base["clean"]["all_lpips"]+.002
            and r["random5"]["all_psnr"] >= base["random5"]["all_psnr"]-.15
            and r["random5"]["all_lpips"] < base["random5"]["all_lpips"]
            and all(r[m]["decoded"]>=base[m]["decoded"] and r[m]["over_1000"]==0 for m in t.MODES))
    valid=[a for a in results if a>0 and eligible(results[a])]
    return min(valid,key=lambda a:(results[a]["random5"]["all_lpips"],-results[a]["clean"]["all_psnr"])) if valid else 0.

@torch.no_grad()
def diagnose(out, model, dev, info, metric, a, b):
    """Separate fixed projection, prefilter, quantization and receiver on paired dev GOPs."""
    import math
    import torch.nn.functional as F
    from hybrid_gop import HW
    table={}
    def record(label,y):
        mse=float((y-x).square().mean())
        d=float(metric(y,x,normalize=True).mean())
        if not math.isfinite(mse+d):
            raise ValueError(label)
        motion=float(((y[1:]-y[:-1])-(x[1:]-x[:-1])).abs().mean())
        table.setdefault(label,[]).append(dict(file=name,start=start,mse=mse,lpips=d,temporal_l1=motion))
    for label,ck in (("parent",a),("clean",b)):
        model.load_state_dict(ck["model"],strict=True)
        core=model.core
        try:
            for name,start,frames in t.h.grid.read_clips(dev,info,8,"Stage audit "+label):
                x=t.run.target(frames,"cuda")
                if label=="parent":
                    small=F.interpolate(x,HW,mode="bilinear",align_corners=False,antialias=True)
                    record("resize",F.interpolate(small,x.shape[-2:],mode="bicubic",align_corners=False).clamp(0,1))
                    core.refine=False
                    record("fixed_float",core.decode(core.encode(x)))
                core.refine=True
                levels=core.encode(x)
                quant=[t.p.values(t.p.codes(z)).to(x.device) for z in levels]
                core.refine=False
                record(label+"_sender_float",core.decode(levels))
                record(label+"_quantized",core.decode(quant))
                core.refine=True
                pre=core.decode(quant)
                post=model.head(pre,quant,core.dc,slice(None))
                record(label+"_core",pre)
                for pct in (25,50,75):
                    record(label+f"_head_mix_{pct}",torch.lerp(pre,post,pct/100))
                record(label+"_full",post)
        finally:
            core.refine=True
    summary={}
    for key,rows in table.items():
        if len(rows)!=64:
            raise ValueError("Incomplete audit")
        summary[key]=dict(psnr=-10*math.log10(max(1e-12,sum(r["mse"] for r in rows)/64)),
                          lpips=sum(r["lpips"] for r in rows)/64,
                          temporal_l1=sum(r["temporal_l1"] for r in rows)/64)
        print(key,summary[key],flush=True)
    t.write(out/"diagnosis.json",dict(summary=summary,rows=table,scope="64 dev GOPs, no erasure, all channels; float paths still include companding and clamping."))

@torch.no_grad()
def search(out, old_path, clean_path):
    if t.h.digest(old_path)!=t.V2_SHA or t.h.digest(clean_path)!=CLEAN_SHA:
        raise ValueError("Wrong parent or Clean checkpoint")
    a,b=t.load(old_path),t.load(clean_path)
    model=t.Codec().cuda().eval()
    model.load_state_dict(a["model"],strict=True)
    sources=t.read(t.h.PARENT/"sources.json")
    dev=[t.cloud.CACHE/r["cache"]/r["name"] for r in sources if r["split"]=="dev"]
    if len(dev)!=8:
        raise ValueError("Expected eight dev videos")
    for f in dev:
        t.verify(f,next(r for r in sources if r["name"]==f.name))
    info=t.read(t.h.PARENT/"source_info.json")
    _,metric=t.h.load_runtime()
    session=t.p.Session(3,t.V2_SHA)
    curve,black=t.calibrate(model,session,dev,info)
    diagnose(out,model,dev,info,metric,a,b)
    results={}
    for i,alpha in enumerate(ALPHAS):
        model.load_state_dict(interpolate(a["model"],b["model"],alpha),strict=True)
        dev_report=t.evaluate(model,metric,dev,info,8,session,curve,black,f"Dev {i+1}/9 alpha={alpha:g}",137)
        t.write(out/f"dev_{i:02d}.json",dev_report)
        results[alpha]=dev_report["summary"]
    alpha=choose(results)
    ck=dict(a,model=interpolate(a["model"],b["model"],alpha),alpha=alpha,
            phase="dev_interpolation",parents=[t.V2_SHA,CLEAN_SHA])
    for key in ("epoch","dev_score","parent_sha256"):
        ck.pop(key,None)
    t.save(ck,out/"candidate.pt")
    t.write(out/"summary.json",dict(selected_alpha=alpha,results=results,sha256=t.h.digest(out/"candidate.pt"),
        decision="dev candidate" if alpha else "keep parent",seed=137,test_evaluated=False))
    print("Selected clean share",alpha,"(0 = keep original V2). Dev only.",out,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if not args.run:
        print("Plan only: stage audit +",ALPHAS,"8 dev videos x 8 GOPs x 4 conditions. No training.")
    else:
        from datetime import datetime
        if not torch.cuda.is_available():
            parser.error("CUDA required")
        t.ROOT.mkdir(parents=True,exist_ok=True)
        with t.h.grid.cycle.exclusive(t.ROOT/"run.lock"):
            out=t.ROOT/("blend_dev_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
            out.mkdir()
            search(out,t.run.V2/"best.pt",getattr(t.h,"CLEAN",t.ROOT/"clean")/"best.pt")
