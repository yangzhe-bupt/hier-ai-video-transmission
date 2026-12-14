import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data._utils.collate import default_collate
from .runtime import ROOT, dump, sha256
from .data import CachedGops
from .model import ScalableCodec, VARIANT, MODES, PRETRAINED_SHA256, load_model
from .packets import audit_rate, packetize, receive, HEADER
from .sampling import EpochBatches


def configure_torch(seed=42):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def ensure_device(device):
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python. Use training_1mbps/env/Scripts/python.exe.')


def learning_rate_factor(step,total,floor,anchor_step=0,anchor_factor=1.):
    """Cosine continuation from a saved rate; extending must not jump upward."""
    position=max(0.,min(1.,(step-1-anchor_step)/max(1,total-1-anchor_step)))
    return floor+(anchor_factor-floor)*.5*(1+math.cos(math.pi*position))


def masked_mse(output,target,mask):
    mask=mask.expand_as(target)
    return (output.float()-target.float()).square().masked_fill(~mask,0).sum()/mask.sum()


def distortion_terms(output,target,mask,edge_weight=0.,temporal_weight=0.):
    mse=masked_mse(output,target,mask)
    edge=mse.new_zeros(());temporal=mse.new_zeros(())
    if edge_weight:
        y,x=output.float(),target.float()
        edge=(masked_mse(y[...,1:,:]-y[...,:-1,:],x[...,1:,:]-x[...,:-1,:],mask[...,1:,:]&mask[...,:-1,:])+
              masked_mse(y[...,:,1:]-y[...,:,:-1],x[...,:,1:]-x[...,:,:-1],mask[...,:,1:]&mask[...,:,:-1]))*.5
    if temporal_weight:
        time_mask=mask.expand(-1,target.shape[1],-1,-1,-1)
        temporal=masked_mse(output[:,1:].float()-output[:,:-1].float(),target[:,1:]-target[:,:-1],time_mask[:,1:]&time_mask[:,:-1])
    return mse,edge,temporal


def training_objective(model,x,mask,args,rng,groups,quality=None):
    """Share the encoder graph across base, target and an extra prefix."""
    if args.progressive_joint:
        extra=8 if rng.random()<.5 else rng.choice((1,2,3,4,6,7))
        modes=(0,5,extra);weights=(.2,.7,.1)
        base,enhancement,encoder_aux=model.encode_features(x)
        total=x.new_zeros((),dtype=torch.float32);decoder_aux=total
        target_terms=None;perceptual=total;mode_mses={}
        for mode,weight in zip(modes,weights):
            y,aux=model.decode_features(base,enhancement,mode)
            mse,edge,temporal=distortion_terms(y,x,mask,args.edge_weight,args.temporal_weight)
            total=total+weight*(mse+args.edge_weight*edge+args.temporal_weight*temporal)
            decoder_aux=decoder_aux+weight*aux.float()
            mode_mses[str(mode)]=mse.detach().item()
            if mode==5:
                target_terms=(mse,edge,temporal)
                if quality is not None:
                    coordinates=mask[0,0,0].nonzero()
                    top,left=coordinates.min(0).values;bottom,right=coordinates.max(0).values+1
                    ref=x[0,:,:,top:bottom,left:right]
                    pred=y[0,:,:,top:bottom,left:right].float().clamp(0,1)
                    # Frozen LPIPS still propagates gradients to the reconstruction.
                    perceptual=quality(pred,ref,normalize=True).mean()
                    total=total+args.perceptual_weight*perceptual
        aux=(encoder_aux.float()+decoder_aux)*.5
        return total+args.aux_weight*aux,*target_terms,aux,perceptual,mode_mses
    y,aux=model(x,groups)
    mse,edge,temporal=distortion_terms(y,x,mask,args.edge_weight,args.temporal_weight)
    loss=mse+args.edge_weight*edge+args.temporal_weight*temporal+args.aux_weight*aux.float()
    return loss,mse,edge,temporal,aux,mse.new_zeros(()),{str(groups):mse.detach().item()}


def checkpoint(path,model,optimizer,scaler,step,best,args,manifest_hash,selection_state=None):
    value=dict(format='scalable_training_v1',variant=VARIANT,quantization_bits=6,
               model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
               step=step,best_validation_target_mse=best,arguments=vars(args),
               manifest_sha256=manifest_hash,pretrained_sha256=PRETRAINED_SHA256,selection=selection_state,
               torch_rng_state=torch.get_rng_state(),
               cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               rates={str(k):audit_rate(k) for k in MODES},
               interface=dict(base=[1,1,32,16,16],enhancement=[1,3,32,16,16],
                              channels_per_group=4,groups=8,target_prefix=5,magic='SCV1'))
    temporary=path.with_suffix('.tmp');torch.save(value,temporary);temporary.replace(path)


def make_lpips(device):
    import lpips
    return lpips.LPIPS(net='alex').to(device).eval().requires_grad_(False)


@torch.no_grad()
def evaluate(model,dataset,device,quality=None,output=None,limit=0):
    import cv2
    was_training=model.training;model.eval()
    totals={k:dict(sse=0.,pixels=0,lpips_sum=0.,lpips_frames=0) for k in MODES}
    rows=[];writers={}
    try:
        if output:
            output=Path(output);output.mkdir(parents=True,exist_ok=True)
            for k in ('source',*MODES):
                writer=cv2.VideoWriter(str(output/f'sampled_gops_{k}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(256,256))
                if not writer.isOpened():raise RuntimeError('Cannot create preview video')
                writers[k]=writer
        for index in range(min(len(dataset),limit or len(dataset))):
            batch=dataset[index];x=batch['video'].unsqueeze(0).to(device)
            mask=batch['valid_mask'].unsqueeze(0).to(device)
            base,enhancement,_=model.encode_features(x)
            for groups in MODES:
                y,_=model.decode_features(base,enhancement,groups)
                expanded=mask.expand_as(x);sse=(y-x).square().masked_fill(~expanded,0).sum().item()
                pixels=int(expanded.sum().item());mse=sse/pixels
                totals[groups]['sse']+=sse;totals[groups]['pixels']+=pixels
                row=dict(gop=index,source=batch['source'],target_start=batch['target_start'],groups=groups,
                         mse=mse,psnr_db=-10*math.log10(max(mse,1e-12)))
                if quality is not None:
                    coordinates=mask[0,0,0].nonzero();top,left=coordinates.min(0).values;bottom,right=coordinates.max(0).values+1
                    ref=x[0,:,:,top:bottom,left:right];pred=y[0,:,:,top:bottom,left:right].clamp(0,1)
                    score=quality(pred,ref,normalize=True).mean().item()
                    row['lpips']=score;totals[groups]['lpips_sum']+=score*x.shape[1];totals[groups]['lpips_frames']+=x.shape[1]
                rows.append(row)
                if writers:
                    for frame in y[0]:
                        image=(frame.permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype(np.uint8)
                        writers[groups].write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            if writers:
                for frame in x[0]:
                    image=(frame.permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
                    writers['source'].write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    finally:
        for writer in writers.values():writer.release()
        model.train(was_training)
    metrics={}
    for k,t in totals.items():
        mse=t['sse']/t['pixels']
        metrics[str(k)]=dict(mse=mse,psnr_db=-10*math.log10(max(mse,1e-12)),
                             lpips=t['lpips_sum']/t['lpips_frames'] if t['lpips_frames'] else None,
                             rate=audit_rate(k),gops=len(rows)//len(MODES))
    if output:
        dump(output/'metrics.json',metrics);dump(output/'per_gop.json',rows)
        dump(output/'preview_scope.json',dict(scope='Concatenated sampled GOPs from possibly different videos, NOT a continuous source-video reconstruction',fps=24))
    return metrics


def train(args):
    ensure_device(args.device);configure_torch(args.seed)
    manifest_path=Path(args.manifest);manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest_hash=sha256(manifest_path)
    training=CachedGops(manifest,'train');validation=CachedGops(manifest,'validation')
    epochs=getattr(args,'epochs',0)
    defaults=dict(qat_mode='noise',horizontal_flip=False,edge_weight=0.,temporal_weight=0.,lr_schedule='constant',lr_floor=.1,
                  progressive_joint=False,perceptual_weight=0.,base_psnr_guard_db=-1.,selection_mode='mse',target_psnr_guard_db=.1)
    for key,value in defaults.items():
        if not hasattr(args,key):setattr(args,key,value)
    if not hasattr(args,'lr_anchor_step'):args.lr_anchor_step=0
    if not hasattr(args,'lr_anchor_factor'):args.lr_anchor_factor=1.
    extending=False
    sampler=EpochBatches(len(training),args.batch_size,args.seed) if epochs else None
    if sampler:
        args.steps=epochs*sampler.steps_per_epoch
    output=Path(args.output)
    if args.resume:
        if not output.is_dir() or Path(args.resume).resolve().parent!=output.resolve():
            raise ValueError('--resume must point into the same existing output directory')
        model,saved=load_model(args.resume,args.device)
        if saved['manifest_sha256']!=manifest_hash:raise ValueError('Cannot resume on a different split/cache')
        for key in ('seed','batch_size','freeze_steps','head_lr','finetune_lr','backbone_lr','aux_weight','amp'):
            if saved['arguments'][key]!=getattr(args,key):raise ValueError(f'Resume configuration mismatch: {key}')
        previous_epochs=saved['arguments'].get('epochs',0)
        if previous_epochs!=epochs:
            if not getattr(args,'extend_epochs',False) or previous_epochs<1 or epochs<=previous_epochs:
                raise ValueError('Changing the epoch target requires an explicit increase with --extend-epochs')
            extending=True
        for key,value in defaults.items():
            if saved['arguments'].get(key,value)!=getattr(args,key):raise ValueError(f'Resume training configuration mismatch: {key}')
        start=saved['step'];best=saved['best_validation_target_mse']
    else:
        output.mkdir(parents=True,exist_ok=False)
        model=load_model(args.init_from,args.device)[0] if getattr(args,'init_from',None) else ScalableCodec().to(args.device)
        saved=None;start=0;best=float('inf')
    model.quantization_mode=args.qat_mode
    selection_state=saved.get('selection') if saved else None
    if args.perceptual_weight and (not args.progressive_joint or args.batch_size!=1):
        raise ValueError('Perceptual fine-tuning requires joint prefixes and batch size 1')
    if args.steps<=start:raise ValueError('--steps must exceed the last completed step')
    backbone=list(model.backbone.parameters())
    adapters=[p for name,p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer=torch.optim.Adam([dict(params=adapters,lr=args.head_lr),dict(params=backbone,lr=args.backbone_lr)])
    amp=args.amp and args.device=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    quality=None
    if args.perceptual_weight or args.selection_mode=='balanced':
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if args.device=='cuda' else []):
            quality=make_lpips(args.device)
    if saved:
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        if extending:
            base_lr=args.head_lr if start<=args.freeze_steps else args.finetune_lr
            args.lr_anchor_step=start
            args.lr_anchor_factor=optimizer.param_groups[0]['lr']/base_lr
            if args.lr_schedule=='cosine' and not args.lr_floor<=args.lr_anchor_factor<=1.000001:
                raise ValueError('Saved learning rate lies outside the allowed cosine schedule')
        torch.set_rng_state(saved['torch_rng_state'])
        if args.device=='cuda' and saved['cuda_rng_states']:torch.cuda.set_rng_state_all(saved['cuda_rng_states'])
    rates={str(k):audit_rate(k) for k in MODES}
    if rates['5']['estimated_total_mbps']>1:raise ValueError('Target profile exceeds reserved 1Mbps design budget')
    dump(output/'config.json',dict(arguments=vars(args),manifest_sha256=manifest_hash,variant=VARIANT,
                                 rates=rates,torch=torch.__version__,cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
                                 initialization_checkpoint=getattr(args,'init_from',None),
                                 initialization_sha256=sha256(args.init_from) if getattr(args,'init_from',None) else PRETRAINED_SHA256,
                                 controls='Rate controls are reserves, not measured LAN endpoint bytes',
                                 sampling='shuffled without replacement per epoch' if sampler else 'random with replacement per step',
                                 steps_per_epoch=sampler.steps_per_epoch if sampler else None,
                                 test_split_used_for_training_or_model_selection=False))
    last=start;started=time.perf_counter();model.train()
    log_path=output/'training.jsonl'
    if sampler and saved and log_path.exists():
        # A hard stop may leave log rows beyond the last saved checkpoint.
        # Keep those rows for diagnosis but replay them from checkpoint state.
        original=log_path.read_text(encoding='utf-8')
        kept=[]
        for line in original.splitlines():
            try:entry=json.loads(line)
            except json.JSONDecodeError:continue
            if entry['step']<=start:kept.append(line)
        restored=''.join(line+'\n' for line in kept)
        if restored!=original:
            (output/f'training_orphaned_after_{start}_{time.time_ns()}.jsonl').write_text(original,encoding='utf-8')
            log_path.write_text(restored,encoding='utf-8')
    log=log_path.open('a',encoding='utf-8')
    try:
        if not saved:
            initial=evaluate(model,validation,args.device,quality if args.selection_mode=='balanced' else None,limit=args.validation_limit)
            best=initial['5']['mse'];dump(output/'initial_validation.json',initial)
            if args.selection_mode=='balanced':selection_state=dict(mode='balanced',best_score=1.,weights=[.65,.25,.10])
            checkpoint(output/'best.pt',model,optimizer,scaler,0,best,args,manifest_hash,selection_state)
            if sampler:checkpoint(output/'last.pt',model,optimizer,scaler,0,best,args,manifest_hash,selection_state)
        initial_metrics=json.loads((output/'initial_validation.json').read_text(encoding='utf-8'))
        base_mse_limit=initial_metrics['0']['mse']*10**(args.base_psnr_guard_db/10) if args.base_psnr_guard_db>=0 else float('inf')
        for step in range(start+1,args.steps+1):
            tick=time.perf_counter()
            frozen=step<=args.freeze_steps;model.freeze_backbone(frozen)
            lr_factor=learning_rate_factor(step,args.steps,args.lr_floor,args.lr_anchor_step,args.lr_anchor_factor) if args.lr_schedule=='cosine' else 1.
            optimizer.param_groups[0]['lr']=(args.head_lr if frozen else args.finetune_lr)*lr_factor
            optimizer.param_groups[1]['lr']=args.backbone_lr*lr_factor
            rng=random.Random(args.seed*1000003+step)
            groups=rng.choices(MODES,weights=(.2,.6,.2))[0]
            epoch,indices,epoch_end=sampler.at(step) if sampler else (None,[rng.randrange(len(training)) for _ in range(args.batch_size)],False)
            batch=default_collate([training[index] for index in indices])
            x=batch['video'].to(args.device);mask=batch['valid_mask'].to(args.device)
            flipped=args.horizontal_flip and rng.random()<.5
            if flipped:x=x.flip(-1);mask=mask.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=amp):
                loss,mse,edge,temporal,aux,perceptual,mode_mses=training_objective(model,x,mask,args,rng,groups,quality)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at step {step}')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            finite_gradients=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
            scale_before=scaler.get_scale()
            if not finite_gradients:
                if not amp:raise FloatingPointError(f'Nonfinite unscaled gradients at step {step}')
                # unscale_ already recorded the inf/NaN. GradScaler.step skips
                # this update; update() reduces the scale. Never clip bad grads.
                scaler.step(optimizer);scaler.update();grad_norm=None
                print(f'[AMP overflow] skipped update at attempt {step}; scale {scale_before} -> {scaler.get_scale()}',flush=True)
            else:
                grad_norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                scaler.step(optimizer);scaler.update()
            last=step
            row=dict(step=step,groups=5 if args.progressive_joint else groups,backbone_frozen=frozen,loss=loss.item(),mse=mse.item(),
                     aux=aux.item(),gradient_norm=float(grad_norm) if grad_norm is not None else None,
                     optimizer_update_applied=finite_gradients,amp_scale=scaler.get_scale(),
                     edge_loss=edge.item(),temporal_loss=temporal.item(),horizontal_flip=flipped,
                     perceptual_loss=perceptual.item(),prefix_mses=mode_mses,
                     learning_rates=[g['lr'] for g in optimizer.param_groups],
                     seconds=time.perf_counter()-tick,
                     peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else 0)
            if sampler:
                row.update(epoch=epoch,epochs=epochs,epoch_end=epoch_end,indices=indices,
                           sources=batch['source'],target_starts=batch['target_start'].tolist())
            log.write(json.dumps(row)+'\n');log.flush()
            if step%10==0 or step==args.steps:
                dump(output/'progress.json',dict(state='training',**row,elapsed_seconds=time.perf_counter()-started))
                print(f'[train] {step}/{args.steps} groups={row["groups"]} mse={mse.item():.6f} frozen={frozen} gpu={row["peak_gpu_mib"]:.0f}MiB',flush=True)
            if step%args.eval_every==0 or step==args.steps or epoch_end:
                metrics=evaluate(model,validation,args.device,quality if args.selection_mode=='balanced' else None,limit=args.validation_limit)
                dump(output/f'validation_{step:06d}.json',metrics)
                base_guard_passed=metrics['0']['mse']<=base_mse_limit
                target_guard_passed=metrics['5']['psnr_db']>=initial_metrics['5']['psnr_db']-args.target_psnr_guard_db
                score=None
                if args.selection_mode=='balanced':
                    score=(.65*metrics['5']['mse']/initial_metrics['5']['mse']+
                           .25*metrics['5']['lpips']/initial_metrics['5']['lpips']+
                           .10*metrics['0']['mse']/initial_metrics['0']['mse'])
                    improved=score<selection_state['best_score'] and base_guard_passed and target_guard_passed
                    if improved:selection_state['best_score']=score
                else:improved=metrics['5']['mse']<best and base_guard_passed
                if improved:best=metrics['5']['mse']
                checkpoint(output/'last.pt',model,optimizer,scaler,step,best,args,manifest_hash,selection_state)
                if improved:checkpoint(output/'best.pt',model,optimizer,scaler,step,best,args,manifest_hash,selection_state)
                dump(output/'model_selection_status.json',dict(step=step,target_mse=metrics['5']['mse'],
                     base_mse=metrics['0']['mse'],base_psnr_guard_db=args.base_psnr_guard_db,
                     base_guard_passed=base_guard_passed,target_guard_passed=target_guard_passed,
                     selection_mode=args.selection_mode,score=score,selection_state=selection_state,best_updated=improved))
                print(f'[validation] step={step} target_PSNR={metrics["5"]["psnr_db"]:.3f}dB best_mse={best:.6f}',flush=True)
                if epoch_end:print(f'[epoch] {epoch}/{epochs} complete; every cached training GOP visited once',flush=True)
        dump(output/'progress.json',dict(state='completed',step=last,elapsed_seconds=time.perf_counter()-started,
                                       best_validation_target_mse=best))
    except BaseException as error:
        checkpoint(output/'last.pt',model,optimizer,scaler,last,best,args,manifest_hash,selection_state)
        dump(output/'progress.json',dict(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                                        step=last,error=str(error),error_type=type(error).__name__))
        raise
    finally:log.close()


def check(args):
    ensure_device(args.device);configure_torch()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    model=ScalableCodec().to(args.device)
    if args.manifest:
        manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        x=CachedGops(manifest,'train')[0]['video'].unsqueeze(0).to(args.device)
    else:x=torch.rand(1,4,3,256,256,device=args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    gradients={}
    for frozen in (True,False):
        model.train();model.freeze_backbone(frozen);optimizer.zero_grad(set_to_none=True)
        y,aux=model(x,5);loss=(y-x).square().mean()+.01*aux
        loss.backward()
        names=('base_analysis','base_synthesis','enhancement_analysis','enhancement_synthesis')
        if not frozen:names+=('backbone',)
        for name in names:
            values=[p.grad for p in getattr(model,name).parameters() if p.grad is not None]
            if not values or not all(torch.isfinite(g).all() for g in values) or not any(torch.count_nonzero(g) for g in values):
                raise AssertionError(f'Invalid gradients: frozen={frozen}, module={name}')
        gradients[str(frozen)]='finite, nonzero adapter gradients; backbone '+('frozen' if frozen else 'trainable')
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    model.eval();checks=[]
    with torch.no_grad():
        base,enhancement,_=model.encode_features(x)
        assert base.shape==(1,1,32,16,16) and enhancement.shape==(1,3,32,16,16)
        for groups in MODES:
            packets=packetize(base,enhancement,groups,gop=7)
            c,r,masks=receive(packets,groups,gop=7)
            assert not masks[0].any()
            assert all(not masks[g].any() for g in range(1,groups+1))
            assert all(masks[g].all() for g in range(groups+1,9))
            expected=enhancement.clone();expected[:,:,groups*4:]=0
            torch.testing.assert_close(c.to(args.device),base,rtol=0,atol=1e-6)
            torch.testing.assert_close(r.to(args.device),expected,rtol=0,atol=1e-6)
            direct,_=model.decode_features(base,enhancement,groups)
            transported,_=model.decode_features(c.to(args.device),r.to(args.device),groups)
            torch.testing.assert_close(direct,transported,rtol=1e-4,atol=2e-5)
            assert direct.shape==x.shape and torch.isfinite(direct).all()
            checks.append(dict(groups=groups,rate=audit_rate(groups),
                               feature_max_abs_diff=(c.to(args.device)-base).abs().max().item(),
                               image_max_abs_diff=(direct-transported).abs().max().item(),allclose=True))
        packet_list=packetize(base,enhancement,5,gop=7)
        _,_,masks=receive(packet_list[1:],5,gop=7)
        assert int(masks[0].sum())==HEADER.unpack(packet_list[0][:HEADER.size])[6]
        bad=bytearray(packet_list[0]);bad[-1]^=1
        try:receive([bytes(bad)],5,gop=7)
        except ValueError:pass
        else:raise AssertionError('CRC corruption accepted')
        path=output/'roundtrip.pt'
        torch.save(dict(variant=VARIANT,model=model.state_dict()),path)
        reloaded,_=load_model(path,args.device);reloaded.eval()
        torch.testing.assert_close(reloaded(x,5)[0],model(x,5)[0],rtol=0,atol=0)
    result=dict(status='passed',device=args.device,torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
                parameters=sum(p.numel() for p in model.parameters()),gradient_checks=gradients,
                modes=checks,missing_base_detected=True,crc_corruption_rejected=True,
                checkpoint_reload_exact=True,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else 0,
                scope='Two optimizer steps and interface checks; not a trained quality result')
    dump(output/'checks.json',result);print(json.dumps(result,indent=2),flush=True)
