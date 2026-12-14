"""Prepare a small, immutable 24fps GOP cache from completed UGC video files."""
import csv
import hashlib
import importlib
import math
from pathlib import Path
import random
import re
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from .runtime import ROOT, dump, sha256

EXTENSIONS={'.mp4','.mkv','.mov','.webm','.avi','.y4m','.m4v'}


def identity(path):
    # Keep same-named copies and obvious resolution variants in ONE partition.
    # Distinct excerpts whose filenames hide source identity still need manual review.
    return re.sub(r'(?:360|480|720|1080|2160)[pP]', '', path.stem).lower()


def metadata(path):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():raise ValueError('Cannot open video')
        fps=cap.get(cv2.CAP_PROP_FPS); frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok,image=cap.read()
        if not ok or not math.isfinite(fps) or fps<=0 or frames<4:raise ValueError('Invalid metadata/first frame')
        height,width=image.shape[:2]
        return dict(path=str(path.resolve()),identity=identity(path),fps=fps,frames=frames,
                    width=width,height=height,size_bytes=path.stat().st_size,
                    mtime_ns=path.stat().st_mtime_ns,duration_seconds=frames/fps)
    finally:cap.release()


def read_gop(cap, fps, start, target_fps=24):
    indices=[int(math.floor((start+t)*fps/target_fps+1e-6)) for t in range(4)]
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,indices[0]):raise ValueError('Frame seek failed')
    frames=[];previous=None;position=indices[0]
    for index in indices:
        if index<position and previous is not None:
            frames.append(previous.copy());continue
        while position<index:
            if not cap.grab():raise ValueError('Source ended during resampling')
            position+=1
        ok,frame=cap.read()
        if not ok:raise ValueError('Frame decode failed; source may be incomplete')
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if stamp>0 and abs(stamp-index/fps)>.2:
            raise ValueError('Timestamp differs from FPS sampling: normalize VFR video before use')
        previous=frame;position=index+1;frames.append(frame)
    return frames,indices


def prepare(root, output, max_videos=20, gops_per_video=16, seed=42, allow_small=False, previous_manifest=None, resume_cache=False, skip_bad_sources=False):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output.exists() and (not resume_cache or (output/'manifest.json').exists()):raise FileExistsError('Cache exists; reuse its manifest or select a new cache directory')
    paths=sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS),key=str)
    unique={}
    for path in paths:unique.setdefault(identity(path),path)
    candidates=list(unique.values());random.Random(seed).shuffle(candidates)
    if len(candidates)<max_videos and not allow_small:
        raise ValueError(f'Only {len(candidates)} completed source videos; wait until at least {max_videos} are extracted. .downloading files are ignored.')
    selected=candidates[:max_videos]
    if len(selected)<3:raise ValueError('Need at least three independent source videos')
    info=[];rejected=[]
    for path in selected:
        try:info.append(metadata(path))
        except Exception as error:rejected.append(dict(path=str(path),error=str(error)))
    if rejected and not skip_bad_sources:raise ValueError(f'Invalid selected sources: {rejected}')
    previous=__import__('json').loads(Path(previous_manifest).read_text(encoding='utf-8')) if previous_manifest else None
    old_ids={v['identity'] for videos in previous['sources'].values() for v in videos} if previous else set()
    if previous:
        if not old_ids.issubset({v['identity'] for v in info}):raise ValueError('Expanded selection must include every previous source')
        fresh=[v for v in info if v['identity'] not in old_ids]
        nval=ntest=max(1,int(len(fresh)*.1));ntrain=len(fresh)-nval-ntest
        if ntrain<1:raise ValueError('Need more new sources to expand the split')
        partitions={k:list(previous['sources'][k]) for k in ('train','validation','test')}
        partitions['train']+=fresh[:ntrain];partitions['validation']+=fresh[ntrain:ntrain+nval];partitions['test']+=fresh[ntrain+nval:]
    else:
        n=len(info);nval=max(1,int(n*.2));ntest=max(1,int(n*.2));ntrain=n-nval-ntest
        partitions={'train':info[:ntrain],'validation':info[ntrain:ntrain+nval],'test':info[ntrain+nval:]}
    source=ROOT/'vendor/source'
    sys.path[:0]=[str(source/'tools'),str(source/'step')]
    preprocess=importlib.import_module('57_full_frame_preprocessing').frames_to_full_gop
    output.mkdir(parents=True,exist_ok=resume_cache)
    cv2.setNumThreads(1)
    rows=list(previous['rows']) if previous else []
    for split,videos in partitions.items():
        for video in videos:
            if video['identity'] in old_ids:
                print(f'[prepare] reuse {split}: {Path(video["path"]).name}',flush=True)
                continue
            path=Path(video['path']);cap=cv2.VideoCapture(str(path))
            try:
                target_frames=int(video['duration_seconds']*24)
                starts=list(range(0,target_frames-3,4))
                if not starts:raise ValueError(f'Insufficient 24fps duration: {path}')
                starts=[starts[i] for i in np.linspace(0,len(starts)-1,min(gops_per_video,len(starts)),dtype=int)]
                for start in starts:
                    name=hashlib.sha256(f'{video["identity"]}:{start}'.encode()).hexdigest()[:20]+'.pt'
                    destination=output/split/name;destination.parent.mkdir(exist_ok=True)
                    if resume_cache and destination.exists():
                        sample=torch.load(destination,map_location='cpu',weights_only=True)
                        if sample['source']!=video['path'] or sample['target_start']!=start or sample['video'].shape!=(4,3,256,256):raise ValueError('Existing cache mismatch')
                        indices=sample['source_indices']
                    else:
                        frames,indices=read_gop(cap,video['fps'],start)
                        x,valid,geometry=preprocess(frames,256)
                        torch.save(dict(video=(x[0]*255).round().to(torch.uint8),valid_mask=valid[0],
                                        source=video['path'],source_indices=indices,target_start=start,
                                        geometry=geometry),destination)
                    rows.append(dict(split=split,cache=str(destination),source=video['path'],
                                     source_identity=video['identity'],target_start=start,source_indices=indices))
                if path.stat().st_size!=video['size_bytes'] or path.stat().st_mtime_ns!=video['mtime_ns']:
                    raise ValueError(f'Source changed while reading; wait for extraction: {path}')
                print(f'[prepare] {split}: {path.name}; cached {len(starts)} GOP',flush=True)
            except (ValueError,cv2.error) as error:
                if not skip_bad_sources:raise ValueError(f'{path}: {error}') from error
                rejected.append(dict(path=str(path),identity=video['identity'],split=split,error=str(error)))
                rows=[row for row in rows if row['source_identity']!=video['identity']]
                print(f'[prepare rejected] {path.name}: {error}',flush=True)
            finally:cap.release()
    rejected_ids={v.get('identity',identity(Path(v['path']))) for v in rejected}
    partitions={key:[v for v in videos if v['identity'] not in rejected_ids] for key,videos in partitions.items()}
    manifest=dict(format='ugc_gop_cache_v1',root=str(root),fps=24,canvas=256,gop_frames=4,
                  seed=seed,sources=partitions,rows=rows,
                  split_warning='Filename/source-identity grouping; review hidden overlapping excerpts manually.',
                  resampling='CFR source metadata sampling to 24fps; timestamp discrepancy guard; no lossy transcoding',
                  mode='expanded dataset fine-tuning' if previous else 'small pilot dataset, not a full dataset benchmark',
                  parent_manifest=str(previous_manifest) if previous else None,
                  parent_manifest_sha256=sha256(previous_manifest) if previous else None)
    manifest['rejected_sources']=rejected
    split_ids=[{v['identity'] for v in videos} for videos in partitions.values()]
    assert all(not(a&b) for i,a in enumerate(split_ids) for b in split_ids[i+1:])
    dump(output/'manifest.json',manifest)
    print(f'MANIFEST={output/"manifest.json"}',flush=True)
    return manifest


class CachedGops(Dataset):
    def __init__(self,manifest,split):
        self.rows=[r for r in manifest['rows'] if r['split']==split]
        if not self.rows:raise ValueError(f'Empty {split} split')

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        sample=torch.load(row['cache'],map_location='cpu',weights_only=True)
        return dict(video=sample['video'].float()/255,valid_mask=sample['valid_mask'],
                    source=row['source'],target_start=row['target_start'])
