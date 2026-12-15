import torch
import sweep_clean_dev as s
import train_ugc198_p6 as t
def check():
    x=torch.linspace(0,1,4*3*720*1280).reshape(4,3,720,1280)
    model=t.Codec().eval()
    old,new=[t.load(path/"best.pt")["model"] for path in (t.run.V2,t.h.CLEAN)]
    assert t.h.digest(t.run.V2/"best.pt")==t.V2_SHA and t.h.digest(t.h.CLEAN/"best.pt")==s.CLEAN_SHA
    for alpha in s.ALPHAS:
        weights=s.interpolate(old,new,alpha)
        model.load_state_dict(weights,strict=True)
        if alpha in (0,.5,1):
            session=t.p.Session(3,s.CLEAN_SHA if alpha==1 else t.V2_SHA)
            raw=model.encode(x)
            prep=session.prepare(*raw)
            link=t.Link(session,{k:20+k/12 for k in session.levels},9.)
            rng=t.np.random.default_rng(42)
            levels,row=link.step(prep,0,"clean",rng.random(32),rng)
            pred=model.decode(levels)
            assert row["k"]==32 and pred.shape==x.shape and torch.isfinite(pred).all()
            assert all(torch.equal(t.p.values(t.p.codes(z)),q) for z,q in zip(raw,levels))
            print(alpha,row["kbps"],float(pred.mean()))
    report=t.read(t.h.HERE/"results/dev_parent.json")["summary"]
    assert s.choose({0.:report,1.:report})==0
    print("CPU P6 smoke OK")
if __name__=="__main__":
    with torch.no_grad():
        check()