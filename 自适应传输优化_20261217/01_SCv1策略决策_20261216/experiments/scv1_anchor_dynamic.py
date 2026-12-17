"""Gemini round-4 priority D + C: same-caliber no-loss anchor + dynamic RS switching.

D: no-loss base-only (groups=0) vs base+5 PSNR on the SAME GOPs/caliber (letterbox mask).
C: R_dec for RS(n,6) with n in {6,7,8,9,10} across loss rates, equal 21-slot budget.
Plus: equal-split repack overhead accounting (Gemini round-3 zero-cost idea).
Lightweight: operates on code blocks (no UDP), reuses RS module.
"""
import sys, json, math, os
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3] / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalable.runtime import configure
configure()
from scalable.model import load_model
from scalable.packets import codes, packetize, HEADER, IP_UDP_BYTES
import rs_fec
import cv2

torch.set_num_threads(4)
BASE_N = 6; ENH_PER_GROUP = 3; GROUPS = 5; NEUTRAL_CODE = 32
CODE_PER_PKT = (1200 - HEADER.size - IP_UDP_BYTES) * 8 // 6  # 1508


def read_gop(path, start):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS)
    idxs = [int(math.floor((start+t)*fps/24+1e-6)) for t in range(4)]
    frs=[]
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,fr=cap.read()
        if not ok: cap.release(); return None
        frs.append(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB))
    cap.release(); return frs

def preprocess(frs):
    out=np.zeros((4,256,256,3),np.float32); mask=np.zeros((4,256,256),bool)
    for t,fr in enumerate(frs):
        h,w=fr.shape[:2]; s=min(256/w,256/h); nw,nh=int(round(w*s)),int(round(h*s))
        rs=cv2.resize(fr,(nw,nh),interpolation=cv2.INTER_AREA); x0,y0=(256-nw)//2,(256-nh)//2
        out[t,y0:y0+nh,x0:x0+nw]=rs.astype(np.float32)/255.0; mask[t,y0:y0+nh,x0:x0+nw]=True
    return out,mask

def psnr(a,b,mask):
    d=(a-b)[mask]; mse=float(np.mean(d*d)); return 99.0 if mse<=1e-12 else 10*math.log10(1/mse)

def c2v(a): return -1.0+torch.from_numpy(np.asarray(a)).float()*(2.0/63)

def blocks_of(flat, n):
    L=math.ceil(len(flat)/n); out=[]
    for i in range(n):
        b=np.zeros(L,np.uint8); seg=flat[i*L:(i+1)*L]; b[:len(seg)]=seg; out.append(b)
    return out,L

def decode_psnr(mdl, base_codes, enh_codes, groups, gt, mask):
    bv=c2v(base_codes).reshape(1,1,32,16,16)
    ev=c2v(enh_codes).reshape(1,3,32,16,16)
    with torch.no_grad(): out=mdl.decode_features(bv,ev,groups)
    rec=out[0][0].numpy().transpose(0,2,3,1)
    return psnr(rec,gt,mask)

def main():
    video_dir = Path(os.environ.get("PING_VIDEO_DIR", "assets"))
    videos=[('sample', video_dir / 'sample.mp4'),
            ('Johnny', video_dir / 'Johnny.y4m'),
            ('FourPeople', video_dir / 'FourPeople.y4m')]
    mdl,_=load_model(REPO/'weights/scv1_common16_6bit_epoch15.pt','cpu'); mdl.eval()
    gops=[]
    for name,path in videos:
        for gi in range(8):
            fr=read_gop(path,gi*4)
            if fr is None: break
            rgb,mask=preprocess(fr); x=torch.from_numpy(rgb).permute(0,3,1,2).unsqueeze(0).float()
            with torch.no_grad(): base,enh,_=mdl.encode_features(x)
            gops.append(dict(name=name,bc=codes(base),ec=codes(enh),gt=x[0].numpy().transpose(0,2,3,1),mask=mask))
    print('GOPs',len(gops),flush=True)

    # ---------- D: same-caliber no-loss anchor ----------
    anchor={'base_only':[], 'base_plus5':[]}
    for g in gops:
        ec5=g['ec'][:5*(3*32*16*16)]
        anchor['base_only'].append(decode_psnr(mdl,g['bc'],np.full(len(g['ec']),NEUTRAL_CODE,np.uint8),0,g['gt'],g['mask']))
        anchor['base_plus5'].append(decode_psnr(mdl,g['bc'],ec5,5,g['gt'],g['mask']))
    d_summary={k:dict(mean=round(float(np.mean(v)),3),std=round(float(np.std(v)),3),n=len(v)) for k,v in anchor.items()}
    print('D anchor',d_summary,flush=True)

    # ---------- C: dynamic RS(n,6) R_dec across loss ----------
    base_total=len(gops[0]['bc']); blen=math.ceil(base_total/BASE_N)
    c_rows=[]
    for loss in [0.0,0.05,0.10,0.20,0.30]:
        for n in [6,7,8,9,10]:
            m=n-6
            dec=0; tot=0
            for si in range(40):
                rng=np.random.default_rng(si*7+int(loss*100))
                for g in gops[:12]:  # subset for speed
                    lost=rng.random(n)<loss
                    blocks,L=blocks_of(g['bc'],BASE_N)
                    if m==0:
                        ok=bool((~lost[:6]).all()); got=blocks if ok else None
                    else:
                        allb,_=rs_fec.encode(blocks,m)
                        present=[not x for x in lost[:n]]
                        got=rs_fec.decode(allb,present,BASE_N,L)
                    tot+=1; dec+= 1 if got is not None else 0
            c_rows.append(dict(loss=loss,rs_n=n,parity=m,R_dec=round(dec/tot,4),n=tot))
        print('C loss',loss,'done',flush=True)

    # ---------- overhead: equal-split repack ----------
    orig=[1172]*5+[530]; total=sum(orig)
    split=[total//6]*6; rem=total%6
    for i in range(rem): split[i]+=1
    overhead=dict(orig_payload_sizes=orig,orig_total=total,
        eq_split_sizes=split,eq_total=sum(split),
        orig_parity_eaches=1172,eq_parity_eaches=max(split),
        bytes_saved_per_gop=2*(1172-max(split)),
        note='equal-split lets 2 RS parity packets shrink from 1172B to max(split)B, saving bytes per GOP; theoretical, not wire-measured')

    out=dict(D_anchor=d_summary,C_dynamic_rs=c_rows,overhead=overhead,
        caliber='letterbox-masked 256x256 RGB[0,1], 3 videos x8 GOP, same weights step172560; NO LPIPS (no AlexNet)',
        caveat='code-block-level, not real UDP bytes for C; D is real model decode no-loss')
    (Path(__file__).resolve().parents[1] / 'results' / 'anchor_dynamic_rs.json').write_text(
        json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('WROTE anchor_dynamic_rs.json',flush=True)

if __name__=='__main__': main()
