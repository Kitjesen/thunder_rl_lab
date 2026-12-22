import os,sys,json,time,subprocess
from pathlib import Path
import numpy as np
from gate import defaults,trial,write,load
D=Path(__file__).resolve().parent
tag=(D/'active.txt').read_text().strip()
root=D/'checks'/tag
dest=root/'paired_stop'
names=['base','ref55','m0','m31','m91','m150']
def launch():
    while True:
        st=load(root/'status.json')
        if '异常' in st['status']:raise RuntimeError(st['status'])
        if '初筛结束' in st['status']:break
        if time.time()-(root/'status.json').stat().st_mtime>1800:raise RuntimeError('stalled')
        time.sleep(10)
    assert not dest.exists()
    env=defaults()
    env.update(MODELS=','.join(names),STEPS='6000',LONGSTOP='1',HEIGHTS='8,12,24,32,40,52',REPS='2',FRESH='550021',
       NEWPOSE_EVAL_LEVEL='9',BENCH=str(dest),V056_MANIFEST=str(root/'models.json'),SCENE56='park')
    print('Starting independent direction check',flush=True)
    subprocess.run([sys.executable,'-u',str(D/'probe_cross.py')],cwd=D.parent/'v051',env=env,check=True)
    summarize()
def summarize():
    c=load(dest/'cases.json')
    assert c['models']==names and len(c['jobs'])==96 and c['T']==6000
    assert len(load(dest/'terminations.json'))==0
    groups=[]
    # First and second half within each model share initial conditions and have opposite commands.
    a=np.concatenate([np.load(p)['data'] for p in sorted(dest.glob('block_*.npz'))]).reshape(6000,len(names),96,41)
    assert np.isfinite(a).all()
    assert np.allclose(a[250:500,:,:48,10],1.) and np.allclose(a[250:500,:,48:,10],-1.)
    assert np.allclose(a[0,:,:48,25:29],a[0,:,48:,25:29],atol=1e-5)
    for i,name in enumerate(names):
        stats=[trial(a[:,i,j],'park') for j in range(96)]
        for j,x in enumerate(stats):
            x['vx_tail_mm_s']=float(1000*a[-1500:,i,j,4].mean())
            x['direction']='forward' if j<48 else 'reverse'
        groups.append(stats)
        for sub in [stats[:48],stats[48:],stats]:
            print(name,len(sub),'pass',sum(x.get('miss10',1)==0 for x in sub),
                'fail',sum(x['failed'] for x in sub),'timeout',sum(x.get('timeout',1) for x in sub),
                'mean peak',round(np.mean([x['peak_cm'] for x in sub if 'peak_cm' in x]),3),
                'vx mm/s',round(np.mean([x['vx_tail_mm_s'] for x in sub]),4),flush=True)
    write(dest/'metrics.json',groups)
if __name__=='__main__':
    if '--summarize' in sys.argv:summarize()
    else:launch()
