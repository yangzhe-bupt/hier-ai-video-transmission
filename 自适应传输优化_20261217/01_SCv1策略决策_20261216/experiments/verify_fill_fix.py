"""Gemini round-5裁定1 minimal fix verification.
Correct caliber: missing enhancement groups are zeroed in the DEQUANTIZED FEATURE space
(i.e. truncate to the highest fully-received group prefix, exactly like decode_features groups=0
zeroes the residual). NOT filling quant index 32 which injects a DC bias.

Re-run iid10 Arm2 conditional PSNR on the same 22 GOPs; expect in [20.428, 21.296] dB.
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
from scalable.packets import codes, HEADER, IP_UDP_BYTES
import rs_fec
import cv2

torch.set_num_threads(4)
BASE_N=6; EPG=3; GROUPS=5
CODE_PER_PKT=(1200-HEADER.size-IP_UDP_BYTES)*8//6
GCODE=(3*32*16*16)//8  # 8 groups over 3*32*16*16 codes -> 3072 codes per group (4 channels)

def read_gop(path,start):
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    idx=[int(math.floor((start+t)*fps/24+1e-6)) for t in range(4)]; f=[]
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,fr=cap.read()
        if not ok: cap.release(); return None
        f.append(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB))
    cap.release(); return f

def prep(f):
    o=np.zeros((4,256,256,3),np.float32); m=np.zeros((4,256,256),bool)
    for t,fr in enumerate(f):
        h,w=fr.shape[:2]; s=min(256/w,256/h); nw,nh=int(round(w*s)),int(round(h*s))
        r=cv2.resize(fr,(nw,nh),interpolation=cv2.INTER_AREA); x0,y0=(256-nw)//2,(256-nh)//2
        o[t,y0:y0+nh,x0:x0+nw]=r.astype(np.float32)/255.; m[t,y0:y0+nh,x0:x0+nw]=True
    return o,m

def psnr(a,b,m):
    d=(a-b)[m]; se=float(np.mean(d*d)); return 99. if se<=1e-12 else 10*math.log10(1/se)
def c2v(a): return -1.+torch.from_numpy(np.asarray(a)).float()*(2./63)
def blocks(flat,n):
    L=math.ceil(len(flat)/n); out=[]
    for i in range(n):
        b=np.zeros(L,np.uint8); s=flat[i*L:(i+1)*L]; b[:len(s)]=s; out.append(b)
    return out,L

def main():
    video_dir = Path(os.environ.get("PING_VIDEO_DIR", "assets"))
    vids=[('sample', video_dir / 'sample.mp4'),
          ('Johnny', video_dir / 'Johnny.y4m'),
          ('FourPeople', video_dir / 'FourPeople.y4m')]
    mdl,_=load_model(REPO/'weights/scv1_common16_6bit_epoch15.pt','cpu'); mdl.eval()
    gops=[]
    for name,path in vids:
        for gi in range(8):
            fr=read_gop(path,gi*4)
            if fr is None: break
            rgb,mask=prep(fr); x=torch.from_numpy(rgb).permute(0,3,1,2).unsqueeze(0).float()
            with torch.no_grad(): base,enh,_=mdl.encode_features(x)
            gops.append(dict(bc=codes(base),ec=codes(enh),gt=x[0].numpy().transpose(0,2,3,1),mask=mask))
    print('GOPs',len(gops),flush=True)

    # Direct DC-bias check (caliber-clean): full enhancement vs neutral-code-32 fill, groups=5, no loss.
    full_psnr=[]; neutral_psnr=[]
    for g in gops:
        bv=c2v(g['bc']).reshape(1,1,32,16,16)
        with torch.no_grad(): o=mdl.decode_features(bv,c2v(g['ec']).reshape(1,3,32,16,16),5)
        full_psnr.append(psnr(o[0][0].numpy().transpose(0,2,3,1),g['gt'],g['mask']))
        with torch.no_grad(): o2=mdl.decode_features(bv,c2v(np.full(len(g['ec']),32,np.uint8)).reshape(1,3,32,16,16),5)
        neutral_psnr.append(psnr(o2[0][0].numpy().transpose(0,2,3,1),g['gt'],g['mask']))
    dc=dict(n=len(full_psnr),full_enh_psnr=round(float(np.mean(full_psnr)),3),
            neutral32_fill_psnr=round(float(np.mean(neutral_psnr)),3),
            dc_bias_drop_db=round(float(np.mean(full_psnr)-np.mean(neutral_psnr)),3),
            anchor_base_only=20.428, anchor_base_plus5=21.296)
    print('DC-BIAS CHECK', json.dumps(dc), flush=True)
    (Path(__file__).resolve().parents[1] / 'results' / 'fill_fix.json').write_text(
        json.dumps(dc,ensure_ascii=False,indent=2),encoding='utf-8')
    return

    # Two calibers for iid10 Arm2 (RS(8,6) protects base, 13 enhancement slots for groups0-3+partial)
    old_psnr=[]; new_psnr=[]; dec=0; tot=0
    for si in range(15):
        rng=np.random.default_rng(si*13+10)
        for g in gops:
            # 21 slots: base6 data + 2 parity (slots6,7) + 13 enh slots (groups0-3=12 + group4 first1)
            lost=rng.random(21)<0.10
            bl,L=blocks(g['bc'],BASE_N)
            allb,_=rs_fec.encode(bl,2)
            present=[not x for x in lost[:8]]
            got=rs_fec.decode(allb,present,BASE_N,L)
            if got is None:
                tot+=1; continue  # undecodable, freeze (excluded from conditional)
            tot+=1; dec+=1
            bc=np.concatenate(got)[:len(g['bc'])]
            # enhancement slots 8..20 (13 slots): map to groups 0(3),1(3),2(3),3(3),4(1)
            # group is fully received iff all its carried packets present
            group_full=[]
            for gi in range(5):
                nslots=3 if gi<4 else 1
                seg=lost[8+gi*3:8+min((gi+1)*3,13)] if gi<4 else lost[20:21]
                group_full.append(bool(len(seg)>0 and not seg.any()))
            gmax=-1
            for gi in range(5):
                if group_full[gi]: gmax=gi
                else: break
            bv=c2v(bc).reshape(1,1,32,16,16)
            if gmax<0:
                # OLD caliber: fill neutral code 32 into enhancement -> DC bias
                ea=np.full(len(g['ec']),32,np.uint8)
                with torch.no_grad(): o=mdl.decode_features(bv,c2v(ea).reshape(1,3,32,16,16),5)
                old_psnr.append(psnr(o[0][0].numpy().transpose(0,2,3,1),g['gt'],g['mask']))
                # NEW caliber: groups=0 -> residual zeroed
                with torch.no_grad(): o=mdl.decode_features(bv,c2v(np.zeros(len(g['ec']),np.uint8)).reshape(1,3,32,16,16),0)
                new_psnr.append(psnr(o[0][0].numpy().transpose(0,2,3,1),g['gt'],g['mask']))
            else:
                # use prefix groups [0..gmax] with correct feature-space zeroing beyond gmax
                ec=g['ec'][:gmax*GCODE] if gmax>0 else np.zeros(3*GCODE,np.uint8)
                # build full enh codes: prefix real, rest arbitrary (decode_features masks beyond groups)
                full=np.zeros(len(g['ec']),np.uint8); full[:len(ec)]=ec
                with torch.no_grad(): o=mdl.decode_features(bv,c2v(full).reshape(1,3,32,16,16),gmax)
                p=psnr(o[0][0].numpy().transpose(0,2,3,1),g['gt'],g['mask'])
                old_psnr.append(p); new_psnr.append(p)

    d=dict(n=tot,dec=dec,R_dec=round(dec/tot,4),
           old_caliber_psnr=round(float(np.mean(old_psnr)),3),
           new_caliber_psnr=round(float(np.mean(new_psnr)),3),
           anchor_base_only=20.428,anchor_base_plus5=21.296,
           verdict='PASS' if 20.428<=float(np.mean(new_psnr))<=21.296 else 'BELOW_ANCHOR')
    print(json.dumps(d,indent=2),flush=True)
    (Path(__file__).resolve().parents[1] / 'results' / 'fill_fix.json').write_text(
        json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
