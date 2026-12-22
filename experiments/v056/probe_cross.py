"""Use the unmodified v0.4.5 Play simulation for every candidate."""
import os,sys,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'v051'))
import bench_switch as sim
import torch
manifest=json.loads(Path(os.environ['V056_MANIFEST']).read_text(encoding='utf8'))
def checkpoints(names):
    for name in names:
        item=manifest[name]
        p=Path(item['path'])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
        yield p
sim.checkpoints=checkpoints
sys.path.insert(0,str(D/'lab/source/thunder_lab3/training'))
from wheel_guard import StopPolicy,StopHead
base_loader=sim.load_actor
jobs_original=sim.build_cases
def paired(sets,reps,motion):
    jobs=jobs_original(sets,reps,motion)
    assert len(jobs)==48
    return jobs+jobs
sim.build_cases=paired
def load_full(f,dev):
    base=base_loader(f,dev)
    if f.name=='model_3251.pt':return base
    ck=torch.load(f,map_location='cpu',weights_only=False)
    if ck['policy_variant']=='v055_stop_ppo':
        import importlib.util
        spec=importlib.util.spec_from_file_location('guard55',D.parent/'v055/lab/source/thunder_lab3/training/wheel_guard.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        head=mod.StopHead()
        head.load_state_dict(ck['stop_head_state'],strict=True)
        sim.log('STOP_BRANCH','ref55',float(head.net[-1].weight.norm()))
        return mod.StopPolicy(base,head.to(dev)).eval()
    assert ck['policy_variant']=='v056_stop_ppo'
    head=StopHead()
    head.load_state_dict(ck['stop_head_state'],strict=True)
    assert all(torch.isfinite(t).all() for t in head.state_dict().values())
    sim.log('STOP_BRANCH',f.name,float(head.net[-1].weight.norm()))
    return StopPolicy(base,head.to(dev)).eval()
sim.load_actor=load_full
# Long stop also required on slope where the default mixed programme would take precedence.
if os.environ['SCENE56'] in ('grade','park','ice'):
    def hold(k,H,rep):
        cmd=torch.zeros((len(H),3),device=H.device)
        if 250<=k<500:cmd[:,0]=torch.where(torch.arange(len(H),device=H.device)%96<48,1.,-1.)
        return cmd,H
    sim.schedule=hold
publish=sim.publish
def show(step,tag,steps,select,labels,pose,metrics,n):
    # The old viewer prefixes generic evaluation runs with m3251. Use its neutral audit title.
    labels=[l.replace('ref55','v0.5.5 m0') if l.startswith('ref55') else ('v0.4.5 ' if l.startswith('m3251 ') else 'v0.5.6 ')+l.replace('m0 ·','m0（未训练） ·') for l in labels]
    labels=[l.replace(' · ',' 正向复核 · ') for l in labels]
    publish(step,'audit_shake_v056_'+os.environ['SCENE56'],steps,select,labels,pose,metrics,n)
sim.publish=show
if __name__=='__main__':sim.run()
