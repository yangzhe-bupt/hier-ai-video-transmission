"""CPU-only loading and lossless SCV1 interface check; not a quality benchmark."""
from scalable.runtime import configure,ROOT,dump,sha256
configure()
import json
import torch
from scalable.model import load_model
from scalable.packets import packetize,receive,audit_rate

torch.set_num_threads(2)
torch.manual_seed(42)
path=ROOT/'weights/scv1_common16_6bit_epoch15.pt'
card=json.loads((ROOT/'weights/model_card.json').read_text(encoding='utf-8'))
assert sha256(path)==card['sha256']
model,saved=load_model(path,'cpu');model.eval()
with torch.no_grad():
    video=torch.rand(1,4,3,256,256)
    base,enhancement,_=model.encode_features(video)
    checks=[]
    for groups in (0,5,8):
        packets=packetize(base,enhancement,groups,gop=7)
        c,r,masks=receive(packets,groups,gop=7)
        direct,_=model.decode_features(base,enhancement,groups)
        recovered,_=model.decode_features(c,r,groups)
        torch.testing.assert_close(recovered,direct,rtol=1e-4,atol=2e-5)
        assert all(not masks[g].any() for g in range(groups+1))
        checks.append(dict(groups=groups,packets=len(packets),max_image_abs_diff=float((direct-recovered).abs().max()),rate=audit_rate(groups)))
result=dict(status='passed',device='cpu',training_step=saved['step'],checkpoint_sha256=sha256(path),checks=checks,
            scope='Synthetic input checks loading and packet roundtrip only; no image quality claim')
dump(ROOT/'results/load_check.json',result)
print(json.dumps(result,indent=2))
