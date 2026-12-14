"""Real SCV1 UDP loopback with TCP control/audio, trained six-bit target profile."""
from scalable.runtime import configure,ROOT,dump,sha256
configure()
import argparse,csv,importlib,json,math,socket,struct,subprocess,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from scalable.model import load_model
from scalable.packets import packetize,receive,HEADER,SHAPES
from scalable.engine import configure_torch,make_lpips
import imageio_ffmpeg

FFMPEG=imageio_ffmpeg.get_ffmpeg_exe()


class Control:
    def __init__(self,sock):self.sock=sock;self.sent=0;self.received=0
    def read(self,n):
        parts=[]
        while n:
            data=self.sock.recv(n)
            if not data:raise ConnectionError('Control connection closed before completion')
            parts.append(data);n-=len(data);self.received+=len(data)
        return b''.join(parts)
    def write(self,data):self.sock.sendall(data);self.sent+=len(data)
    def send(self,value):
        data=json.dumps(value,separators=(',',':')).encode();self.write(struct.pack('!I',len(data))+data)
    def recv(self):return json.loads(self.read(struct.unpack('!I',self.read(4))[0]))


class Writer:
    def __init__(self,path):
        self.log=path.with_suffix('.ffmpeg.log').open('wb')
        self.proc=subprocess.Popen([FFMPEG,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','256x256','-r','24','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','16',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=self.log,stdout=subprocess.DEVNULL)
        self.frames=0
    def write(self,frames):
        rgb=(frames.detach().cpu().permute(0,2,3,1).clamp(0,1).numpy()*255).round().astype(np.uint8)
        self.proc.stdin.write(rgb.tobytes());self.frames+=len(rgb)
    def close(self):
        self.proc.stdin.close();code=self.proc.wait(timeout=120);self.log.close()
        if code:raise RuntimeError('Video encoding failed; check ffmpeg log')


def run_ffmpeg(args,log):
    with log.open('wb') as stream:subprocess.run([FFMPEG,'-hide_banner','-loglevel','error','-y',*args],stderr=stream,stdout=subprocess.DEVNULL,check=True)


def receiver(a):
    output=a.output;configure_torch()
    model,saved=load_model(a.checkpoint,'cuda');model.eval()
    tcp=socket.socket();tcp.bind(('127.0.0.1',0));tcp.listen(1)
    udp=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);udp.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
    udp.bind(('127.0.0.1',0));udp.settimeout(2)
    dump(output/'ready.json',dict(control_port=tcp.getsockname()[1],data_port=udp.getsockname()[1],checkpoint_sha256=sha256(a.checkpoint)))
    conn,_=tcp.accept();conn.settimeout(180);control=Control(conn)
    config=control.recv();assert config['checkpoint_sha256']==sha256(a.checkpoint)
    control.send(dict(status='ready'))
    writer=Writer(output/'received_video_silent.mp4')
    events=(output/'receiver_packets.csv').open('w',newline='',encoding='utf-8');csvout=csv.writer(events)
    csvout.writerow(['gop','group','offset','udp_bytes','arrival_monotonic'])
    count=0;raw_packets=0;wire=0;first_missing=0;started=time.perf_counter();has_audio=False
    while True:
        message=control.recv();kind=message['kind']
        if kind=='gop':
            index=message['index'];nframes=message['frames']
            piece=(1200-HEADER.size-28)*8//6
            expected={(g,offset) for g in range(6) for offset in range(0,math.prod(SHAPES[g]),piece)}
            packets={};attempt=0
            while True:
                try:
                    while set(packets)!=expected:
                        packet,_=udp.recvfrom(65535)
                        fields=HEADER.unpack(packet[:HEADER.size]);gop,group,offset=fields[2],fields[3],fields[5]
                        if gop!=index:raise ValueError('Unexpected GOP in UDP datagram')
                        key=(group,offset)
                        if key not in expected:raise ValueError('Unexpected group/offset')
                        packets[key]=packet;raw_packets+=1;wire+=len(packet)+28
                        csvout.writerow([index,group,offset,len(packet),time.perf_counter()])
                    break
                except socket.timeout:
                    missing=sorted(expected-set(packets))
                    if attempt==0:first_missing+=len(missing)
                    attempt+=1
                    if attempt>3:raise TimeoutError(f'GOP {index}: missing packets after retries')
                    control.send(dict(status='retry',missing=missing))
            c,r,masks=receive(list(packets.values()),5,index)
            if any(masks[g].any() for g in range(6)):raise AssertionError('Incomplete received feature')
            with torch.no_grad():y,_=model.decode_features(c.to('cuda'),r.to('cuda'),5)
            if index==0:np.save(output/'first_received.npy',y.cpu().numpy())
            writer.write(y[0,:nframes]);count+=1
            control.send(dict(status='ok',gop=index))
            if count%60==0:dump(output/'receive_progress.json',dict(gops=count,frames=writer.frames))
        elif kind=='audio':
            size=message['bytes']
            with (output/'received_audio.m4a').open('wb') as stream:
                remaining=size
                while remaining:
                    data=control.read(min(65536,remaining));stream.write(data);remaining-=len(data)
            has_audio=True;control.send(dict(status='audio_received',bytes=size))
        elif kind=='finish':break
        else:raise ValueError('Invalid control event')
    writer.close();events.close()
    if has_audio:
        run_ffmpeg(['-i',str(output/'received_video_silent.mp4'),'-i',str(output/'received_audio.m4a'),
                    '-c','copy','-t',str(writer.frames/24),'-movflags','+faststart',str(output/'received_video_with_audio.mp4')],output/'mux.log')
    report=dict(status='completed',frames=writer.frames,gops=count,unique_expected_packets=count*21,received_datagrams=raw_packets,
                received_video_ipv4_udp_bytes=wire,first_attempt_missing_packets=first_missing,
                observed_initial_missing_fraction=first_missing/(count*21),unrecovered_packets=0,
                control_and_audio_tcp_received_app_bytes=control.received,control_tcp_sent_app_bytes=control.sent,
                wall_seconds=time.perf_counter()-started,audio_received=has_audio)
    dump(output/'receiver_result.json',report);control.send(dict(status='completed',frames=writer.frames))
    conn.close();tcp.close();udp.close()


def sender(a):
    output=a.output;configure_torch()
    ready=json.loads((output/'ready.json').read_text());model,saved=load_model(a.checkpoint,'cuda');model.eval()
    source=ROOT/'vendor/source';sys.path[:0]=[str(source/'tools'),str(source/'step')]
    preprocess=importlib.import_module('57_full_frame_preprocessing').frames_to_full_gop
    cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS)
    if abs(fps-24)>.01:raise ValueError('This demo requires a prepared 24fps source')
    goal=min(int(a.seconds*24),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    conn=socket.create_connection(('127.0.0.1',ready['control_port']),timeout=180);control=Control(conn)
    control.send(dict(checkpoint_sha256=sha256(a.checkpoint),groups=5,fps=24,frames=goal));assert control.recv()['status']=='ready'
    udp=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    writer=Writer(output/'source_preprocessed.mp4')
    events=(output/'sender_packets.csv').open('w',newline='',encoding='utf-8');csvout=csv.writer(events)
    csvout.writerow(['gop','group','offset','udp_bytes','retry','send_monotonic'])
    wire=0;packets_sent=0;retries=0;index=0;frames_read=0;next_send=time.perf_counter();started=next_send
    def send_packet(packet,retry):
        nonlocal wire,packets_sent,next_send
        delay=next_send-time.perf_counter()
        if delay>0:time.sleep(delay)
        udp.sendto(packet,('127.0.0.1',ready['data_port']))
        now=time.perf_counter();next_send=max(next_send,now)+(len(packet)+28)*8/1_000_000
        fields=HEADER.unpack(packet[:HEADER.size]);csvout.writerow([index,fields[3],fields[5],len(packet),retry,now])
        wire+=len(packet)+28;packets_sent+=1
    while frames_read<goal:
        frames=[]
        for _ in range(min(4,goal-frames_read)):
            ok,frame=cap.read()
            if not ok:raise RuntimeError('Video ended before declared frame count')
            frames.append(frame)
        valid=len(frames);frames_read+=valid
        while len(frames)<4:frames.append(frames[-1].copy())
        x,mask,geometry=preprocess(frames,256);x=x.to('cuda')
        with torch.no_grad():
            base,enh,_=model.encode_features(x)
            if index==0:
                direct,_=model.decode_features(base,enh,5);np.save(output/'first_direct.npy',direct.cpu().numpy())
        packets=packetize(base,enh,5,index)
        lookup={(HEADER.unpack(p[:HEADER.size])[3],HEADER.unpack(p[:HEADER.size])[5]):p for p in packets}
        control.send(dict(kind='gop',index=index,frames=valid))
        for packet in packets:send_packet(packet,False)
        while True:
            reply=control.recv()
            if reply['status']=='ok':break
            if reply['status']!='retry':raise ValueError(reply)
            retries+=len(reply['missing'])
            for key in reply['missing']:send_packet(lookup[tuple(key)],True)
        writer.write(x[0,:valid]);index+=1
        if index%60==0:
            dump(output/'send_progress.json',dict(gops=index,frames=frames_read,total_frames=goal))
            print(f'[UDP] {frames_read}/{goal} frames, {index} GOPs, retransmitted {retries}',flush=True)
    cap.release();writer.close();events.close()
    audio=output/'sender_audio.m4a'
    run_ffmpeg(['-i',str(a.video),'-t',str(goal/24),'-vn','-c:a','aac','-b:a','48k',str(audio)],output/'audio_extract.log')
    control.send(dict(kind='audio',bytes=audio.stat().st_size))
    with audio.open('rb') as stream:
        while block:=stream.read(65536):control.write(block)
    assert control.recv()['status']=='audio_received'
    control.send(dict(kind='finish'));assert control.recv()['status']=='completed'
    dump(output/'sender_result.json',dict(status='completed',source=str(a.video),checkpoint=str(a.checkpoint),
         checkpoint_sha256=sha256(a.checkpoint),training_step=saved['step'],frames=goal,gops=index,
         sent_video_ipv4_udp_bytes=wire,sent_video_datagrams=packets_sent,retransmitted_packets=retries,
         video_media_rate_mbps=wire*8/(goal/24)/1e6,video_pacing_ceiling_bps=1_000_000,
         audio_tcp_payload_bytes=audio.stat().st_size,control_and_audio_tcp_sent_app_bytes=control.sent,
         feedback_tcp_received_app_bytes=control.received,wall_seconds=time.perf_counter()-started,geometry=geometry,
         scope='Real localhost UDP video and TCP control/audio. Video pacing only; audio is a separate reliable channel. No imposed loss, delay or radio SNR.'))
    conn.close();udp.close()


def score_and_compare(output):
    configure_torch();quality=make_lpips('cuda')
    ref=cv2.VideoCapture(str(output/'source_preprocessed.mp4'));rec=cv2.VideoCapture(str(output/'received_video_silent.mp4'))
    sse=0.;pixels=0;lpips=[];frames=0
    geometry=json.loads((output/'sender_result.json').read_text())['geometry']
    top,_,left,_=geometry['padding_tblr'];h,w=geometry['resized_hw']
    with torch.no_grad():
        while True:
            ok,x=ref.read();valid,y=rec.read()
            if not ok and not valid:break
            if not ok or not valid:raise AssertionError('Input/output frame count mismatch')
            x=cv2.cvtColor(x[top:top+h,left:left+w],cv2.COLOR_BGR2RGB)
            y=cv2.cvtColor(y[top:top+h,left:left+w],cv2.COLOR_BGR2RGB)
            error=x.astype(np.float32)/255-y.astype(np.float32)/255;sse+=float((error*error).sum());pixels+=error.size
            if frames%4==0:
                tensors=[torch.from_numpy(v).permute(2,0,1).unsqueeze(0).float().to('cuda')/255 for v in (x,y)]
                lpips.append(quality(tensors[1],tensors[0],normalize=True).item())
            frames+=1
    ref.release();rec.release()
    diff=float(np.max(np.abs(np.load(output/'first_direct.npy')-np.load(output/'first_received.npy'))))
    assert diff<2e-5
    dump(output/'quality_report.json',dict(frames=frames,psnr_db=-10*math.log10(sse/pixels),lpips=float(np.mean(lpips)),
         lpips_sampled_frames=len(lpips),lpips_sampling='Every fourth displayed frame',valid_roi_hw=[h,w],
         first_gop_direct_vs_udp_max_abs_diff=diff,
         scope='Metrics of CRF16 display-encoded reference/reconstruction, not the uncompressed model tensors; not the training held-out benchmark.'))
    run_ffmpeg(['-i',str(output/'source_preprocessed.mp4'),'-i',str(output/'received_video_with_audio.mp4'),
         '-filter_complex','[0:v][1:v]hstack=inputs=2[v]','-map','[v]','-map','1:a:0','-c:v','libx264',
         '-preset','veryfast','-crf','16','-c:a','copy','-movflags','+faststart',str(output/'comparison_source_left_received_right.mp4')],output/'comparison.log')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--role',choices=('all','send','receive'),default='all')
    p.add_argument('--video',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=180)
    a=p.parse_args()
    for path in (a.video,a.checkpoint,a.output):
        if path.resolve().drive.upper()!='D:':p.error('Experiment paths must remain on D:')
    if a.role=='receive':receiver(a);return
    if a.role=='send':sender(a);return
    a.output.mkdir(parents=True,exist_ok=False)
    base=[sys.executable,'-X','utf8','-B','-u',str(Path(__file__).resolve()),'--video',str(a.video),'--checkpoint',str(a.checkpoint),'--output',str(a.output),'--seconds',str(a.seconds)]
    rxlog=(a.output/'receiver.log').open('wb')
    rx=subprocess.Popen([*base,'--role','receive'],stdout=rxlog,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+120
        while not (a.output/'ready.json').exists():
            if rx.poll() is not None:raise RuntimeError('Receiver startup failed; see receiver.log')
            if time.monotonic()>deadline:raise TimeoutError('Receiver startup timeout')
            time.sleep(.2)
        subprocess.run([*base,'--role','send'],check=True)
        if rx.wait(timeout=120):raise RuntimeError('Receiver failed; see receiver.log')
    finally:
        if rx.poll() is None:rx.terminate();rx.wait(timeout=30)
        rxlog.close()
    score_and_compare(a.output)
    summary={name:json.loads((a.output/f'{name}.json').read_text()) for name in ('sender_result','receiver_result','quality_report')}
    dump(a.output/'demo_result.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
