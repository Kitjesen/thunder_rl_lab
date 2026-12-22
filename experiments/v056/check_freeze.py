from pathlib import Path
import torch,json,sys,hashlib,os
D=Path(__file__).resolve().parent
tag=(D/'active.txt').read_text().strip()
root,=list((D/'lab/logs').glob('**/*_'+tag))
base=D.parent/'v050_eval/model_3251.pt'
assert hashlib.sha256(base.read_bytes()).hexdigest()=='3ac16b80400bedf58cc64854cdfdc6688b727573735a6c5ffff3f57a78fcf1e2'
ref=torch.load(base,map_location='cpu',weights_only=False)['model_state_dict']
sys.path.insert(0,str(D/'lab/source/thunder_lab3/training'))
from wheel_guard import StopHead
out={}
for i in [0,1,31,61,91,121,150]:
    f=root/f'model_{i}.pt'
    if not f.exists() and '--all' not in sys.argv:continue
    ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['completed_updates']==i and ck['policy_variant']=='v056_stop_ppo'
    model=ck['model_state_dict']
    assert set(model)==set(ref)
    for k,v in model.items():
        assert torch.isfinite(v).all()
        if not k.startswith('critic.'):assert torch.equal(v,ref[k]),k
    head=StopHead()
    head.load_state_dict(ck['stop_head_state'],strict=True)
    assert all(torch.isfinite(t).all() for t in head.state_dict().values())
    if i==0:
        initial=ck['stop_head_state']
        assert head.net[-1].weight.abs().max()==0 and head.net[-1].bias.abs().max()==0
    delta=max(float((v-initial[k]).abs().max()) for k,v in head.state_dict().items())
    optim=ck['optimizer_state_dict']
    group=optim['param_groups'][-1]
    assert abs(group['lr']-.00010)<1e-10
    steps=[int(optim['state'][j]['step']) for j in group['params']] if i else [0]
    assert set(steps)=={i*20} and (i==0 or delta>0)
    print('m'+str(i),'base equal; stop Adam steps',steps[0],'max weight difference vs m0',delta,flush=True)
    out[str(i)]=dict(adam_steps=steps[0],max_delta=delta,base_actor_unchanged=True,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),transitions=i*1024*24)
assert '1' in out
p=D/(tag+'.freeze.json')
tmp=p.with_suffix('.tmp'+str(os.getpid()))
tmp.write_text(json.dumps(out,indent=2))
tmp.replace(p)
