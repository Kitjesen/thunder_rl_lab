import sys,os
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'v051'))
from run_courses import defaults
e=defaults()
e.update(MODELS='m0,d05,d15,d30,d60,d90,d120,f15,leg25',HEIGHTS='32,40,46,52',NEWPOSES='1',STEPS='1500',
    NEWPOSE_EVAL_LEVEL='9',BENCH=str(D/'turning'),V055_MANIFEST=str(D.parent/'v055/checks/v055_wheel_1221_224944/models.json'),SCENE55='shake',REPS='2')
os.environ.update(e)
"""Use the unmodified v0.4.5 Play simulation for every candidate."""
import os,sys,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'v051'))
import bench_switch as sim
import torch
manifest=json.loads(Path(os.environ['V055_MANIFEST']).read_text(encoding='utf8'))
def checkpoints(names):
    for name in names:
        item=manifest['base' if name=='base' else 'm0']
        p=Path(item['path'])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
        yield p
sim.checkpoints=checkpoints
sys.path.insert(0,str(D.parent/'v055/lab/source/thunder_lab3/training'))
from wheel_guard import StopPolicy,StopHead
base_loader=sim.load_actor
def load_full(f,dev):
    name=next(order)
    base=base_loader(f,dev)
    if f.name=='model_3251.pt':return base
    ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['policy_variant']=='v055_stop_ppo'
    head=StopHead()
    head.load_state_dict(ck['stop_head_state'],strict=True)
    assert all(torch.isfinite(t).all() for t in head.state_dict().values())
    sim.log('STOP_BRANCH',f.name,float(head.net[-1].weight.norm()))
    pi=StopPolicy(base,head.to(dev)).eval()
    if name=='m0':return pi
    def wrapped(h):
        a=pi(h)
        q=h[:,-54:]
        danger=(q[:,:2].norm(dim=1,keepdim=True)>.45)|(q[:,3:5].norm(dim=1,keepdim=True)>.34)
        ramp=((q[:,9:10]-.24)/.08).clamp(0,1)*(~danger).float()
        dq=q[:,22:34]
        amt=(int(name[1:]) if name[0]=="d" else int(name[-2:]))*.01
        if name.startswith('leg'):adj=-amt*(a[:,:12]-q[:,38:50])
        elif name.startswith('f'):adj=amt*dq
        else:adj=-amt*dq
        out=torch.cat([a[:,:12]+ramp*adj.clamp(-.05,.05),a[:,12:]],dim=1)
        return out
    return wrapped
sim.load_actor=load_full

order=iter(os.environ['MODELS'].split(','))
def angles(k,H,rep):
    cmd=torch.zeros((len(H),3),device=H.device)
    s=torch.where(rep%2==0,1.,-1.)
    if 100<=k<350:cmd[:,2]=.8*s
    if 450<=k<700:cmd[:,1]=.4*s
    target=H
    if 800<=k<1200:
        other=torch.where(H<.41,.52,.32)
        target=H+(other-H)*min(1.,(k-800)/150,(1200-k)/150)
    return cmd,target
sim.schedule=angles
sim.publish=lambda *a:None
if __name__=='__main__':sim.run()
