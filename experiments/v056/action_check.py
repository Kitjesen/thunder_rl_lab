from pathlib import Path
import torch,json,numpy as np,sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'lab/source/thunder_lab3/training'))
from wheel_guard import StopHead
tag=(D/'active.txt').read_text().strip()
root,=list((D/'lab/logs').glob('**/*_'+tag))
archive=D.parent/'v051/audit_loadhold'
assert json.loads((archive/'cases.json').read_text())['models'][0]=='original'
f=archive/'study_io.npy'
a=torch.from_numpy(np.load(f)[:,:128].copy()).reshape(-1,556)
h=a[:,:540]
raw=a[:,540:]
q=h.view(-1,10,54)
motion=q[:,-1,6:9].abs().amax(1)>0
still=(q[:,:,6:9].abs().amax((1,2))<1e-5)&((q[:,:,9]-q[:,-1:,9]).abs().amax(1)<.0005)
assert motion.any() and still.any()
report=dict(source=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),motion=int(motion.sum()),still=int(still.sum()),models={})
print(report)
with torch.no_grad():
 for i in (0,1,31,61,91,121,150):
    p=root/f'model_{i}.pt'
    if not p.exists():continue
    head=StopHead().eval()
    head.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['stop_head_state'])
    out=head(h,raw)
    assert torch.isfinite(out).all() and torch.equal(out[motion,12:],raw[motion,12:])
    assert torch.equal(out[still,:12],raw[still,:12])
    assert (out[:,:12]-raw[:,:12]).abs().max()<.05001
    if not i:fixed=out
    x=(out-fixed)[still,12:].abs()
    assert not i or x.max()>0
    w=head.net[-1].weight.norm(dim=1)
    if i>=31:assert (w>0).all()
    signals=head.net(q[:,-1].clamp(-5.,5.)).tanh()
    assert ((signals[:,0]*.06+.35)>0).all()
    report['models'][str(i)]=dict(mean_stop_action_delta_vs_m0=x.mean().item(),max_wheel_motion_delta=0,max_leg_hold_delta=0,output_row_norms=w.tolist(),brake_gain_range=[.35+.06*signals[:,0].min().item(),.35+.06*signals[:,0].max().item()])
    print(i,'mean parking change',x.mean().item(),'learned output norms',w.tolist())
(D/(tag+'.actions.json')).write_text(json.dumps(report,indent=2))
