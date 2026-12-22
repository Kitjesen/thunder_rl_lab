"""Offline paired regression screen. No deployment, promotion, or training."""
from pathlib import Path
import os,sys,time,json,csv,subprocess,traceback,hashlib
import numpy as np
D=Path(__file__).resolve().parent
A=D.parent/'v051'
sys.path.insert(0,str(A))
from run_courses import defaults
BASE=D.parent/'v050_eval/model_3251.pt'
SAVED=[0,1,31,61,91,121,150]
NAMES=['base','ref55']+[f'm{i}' for i in SAVED]
SCENES={
    'park':dict(STEPS='6000',LONGSTOP='1'),
    'move':dict(STEPS='3750'),
    'delay':dict(STEPS='1250',STRESS='1',RX='2',TX='2',NOISE='0'),
    'push':dict(STEPS='2000',SWITCH='0',PUSH='1'),
    'ice':dict(STEPS='6000',LONGSTOP='1',NEWPOSE_EVAL_FRICTION='0.12'),
    'grade':dict(STEPS='6000',LONGSTOP='1',GRADE='5',NEWPOSE_EVAL_TERRAIN='crossfall',HEIGHTS='22,32,36,40,46,50')}
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def write(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def trial(x,scene):
    # Keep every trial in the denominator. Invalid runs never receive a passing score.
    stats={'failed':int(not np.isfinite(x).all() or x[:,7:9].any() or (x[:,13]<.5).any() or (x[:,14]>1e-5).any() or abs(x[:,:2]).max()>=39)}
    if stats['failed']:return stats
    mean=lambda a:float(np.mean(a))
    stats.update(height_mm=1000*mean(abs(x[:,2]-x[:,9])),tilt_rad=float(2*np.arcsin(np.clip(np.hypot(x[:,25],x[:,26]).max(),0,1))),
        watts=mean(x[:,36]),slip=float(x[:,37].sum()/max(1,x[:,38].sum())),leg_acc=mean(x[:,3]))
    if scene in ('park','grade','ice'):
        assert np.allclose(abs(x[250:500,10]),1) and not x[500:,10:13].any()
        y=x[500:]
        valid=(np.hypot(y[:,4],y[:,5])<.05)&(abs(y[:,6])<.12)
        hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,10).all(-1))
        stats.update(timeout=1,miss10=1)
        if hits.size:
            i=int(hits[0])
            peak=float(100*np.linalg.norm(y[i:,:2]-y[i,:2],axis=1).max())
            stats.update(timeout=int(i+10>250),miss10=int(i+10>250 or peak>10),peak_cm=peak,
                         brake_cm=float(100*np.linalg.norm(y[i,:2]-x[499,:2])),confirm_s=(i+10)/50)
        z=x[-1500:,2]
        stats['jitter_1_8_mm']=float(1000*np.sqrt(2*np.sum(abs(np.fft.rfft(z-z.mean())[30:240])**2))/len(z))
        stats['hold_leg_acc']=mean(x[-1500:,3])
    elif scene in ('move','delay'):
        for col,label in enumerate(['long','side','yaw']):
            for sign,name in ((1,'pos'),(-1,'neg')):
                selected=x[:,col+10]*sign>.05
                if selected.any():stats[label+'_'+name]=mean(abs(x[selected,col+4]-x[selected,col+10]))
        turn=abs(x[:,12])>.1
        assert turn.any()
        stats['turn_watts']=mean(x[turn,36])
        stats['turn_slip']=float(x[turn,37].sum()/max(1,x[turn,38].sum()))
        if scene=='move':
            stats['low_mm']=1000*mean(abs(x[3000:3100,2]-.08))
            stats['high_mm']=1000*mean(abs(x[3225:3350,2]-.52))
    elif scene=='push':
        stats['push_cm']=float(100*np.linalg.norm(x[-1,:2]-x[999,:2]))
    return stats

def score(folder,scene):
    c=load(folder/'cases.json')
    assert c['T']%250==0
    n=len(c['jobs'])
    data=np.empty((c['T'],len(c['models'])*n,41),np.float32)
    for k in range(250,c['T']+1,250):
        with np.load(folder/f'block_{k:05}.npz') as f:
            data[k-250:k]=f['data']
    if scene=='grade':
        assert abs(load(folder/'physics.json')['grade'][0][2]-5)<.1
    if scene=='ice':
        assert min(abs(z-.12) for z in load(folder/'physics.json')['mu'])<.001
    stats=[[trial(data[:,mi*n+j],scene) for j in range(n)] for mi in range(len(c['models']))]
    write(folder/'metrics.json',stats)
    comparisons=[]
    for key,st in zip(c['models'][1:],stats[1:]):
        for group in sorted({(r[0],r[1]) for r in c['jobs']}):
            ids=[i for i,r in enumerate(c['jobs']) if tuple(r[:2])==group]
            for metric in sorted(set().union(*(stats[0][i].keys() | st[i].keys() for i in ids))):
                pairs=[(stats[0][i][metric],st[i][metric]) for i in ids if metric in stats[0][i] and metric in st[i]]
                if not pairs:continue
                b,v=np.mean(pairs,axis=0)
                comparisons.append(dict(scene=scene,model=key,load=group[0],height=group[1],metric=metric,paired=len(pairs),base=float(b),value=float(v),
                    worse_pairs=sum(a2>a1 for a1,a2 in pairs),better_pairs=sum(a2<a1 for a1,a2 in pairs)))
    assert comparisons
    with (folder/'compare.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=comparisons[0]);w.writeheader();w.writerows(comparisons)
    return {k:dict(flagged=sum(r['worse_pairs']>0 for r in comparisons if r['model']==k),
                   failed=sum(x['failed'] for x in v),cases=n,
                   missed10=sum(x.get('miss10',1) for x in v) if scene in ('park','grade','ice') else None)
            for k,v in zip(c['models'],stats)}

def main(tag):
    assert tag.startswith('v056_wheel_') and tag.isidentifier()
    folder,=list((D/'lab/logs').glob('**/*_'+tag))
    out=D/'checks'/tag
    out.mkdir(exist_ok=True,parents=True)
    def status(msg):
        print(time.ctime(),msg,flush=True)
        write(out/'status.json',dict(run=tag,status=msg,baseline='v0.4.5 m3251',promotion=False,results=results))
    results={}
    try:
        status('等待本轮结束，保留基准')
        while True:
            p=D/(tag+'.log')
            err=(D/(tag+'.err')).read_text(encoding='utf8',errors='replace')
            if 'Traceback (most recent call last)' in err:raise RuntimeError('Training error, check stderr')
            if (folder/'model_150.pt').is_file() and 'Learning iteration 150/150' in p.read_text(encoding='utf8',errors='replace'):
                time.sleep(18)
                break
            if time.time()-p.stat().st_mtime>600:raise RuntimeError('Training log stalled')
            time.sleep(15)
        subprocess.run([sys.executable,str(D/'check_freeze.py'),'--all'],cwd=D,check=True)
        ref=load(D.parent/'v055/checks/v055_wheel_1221_224944/models.json')['m0']
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
        files=[BASE,Path(ref['path'])]+[folder/f'model_{k}.pt' for k in SAVED]
        digests=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
        assert digests[0]=='3ac16b80400bedf58cc64854cdfdc6688b727573735a6c5ffff3f57a78fcf1e2'
        write(out/'models.json',{k:dict(path=str(f),sha256=h) for k,f,h in zip(NAMES,files,digests)})
        for scene in ('park','delay','move','push','ice','grade'):
            settings=SCENES[scene]
            status('同条件复测 '+scene)
            dest=out/scene
            if not (dest/'terminations.json').exists():
                if dest.exists():raise RuntimeError('Incomplete test directory '+str(dest))
                e=defaults()
                e.update(MODELS=','.join(NAMES),HEIGHTS='8,12,24,32,36,40,46,52',NEWPOSES='1',
                    NEWPOSE_EVAL_LEVEL='9',BENCH=str(dest),V056_MANIFEST=str(out/'models.json'),SCENE56=scene,REPS='2')
                e.update(settings)
                with (out/(scene+'.log')).open('w',encoding='utf8') as f:
                    subprocess.run([sys.executable,'-u',str(D/'probe.py')],cwd=A,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
            assert load(dest/'cases.json')['models']==NAMES
            assert 'DONE ' in (out/(scene+'.log')).read_text(encoding='utf8',errors='replace')
            results[scene]=score(dest,scene)
        status('核对六组原始数据')
        subprocess.run([sys.executable,str(D/'verify_report.py'),'--verify'],cwd=D,check=True)
        status('初筛结束，差异需复核。九类地形等完整复测通过前不替换基准')
    except Exception:
        status('异常终止，禁止替换基准')
        raise
if __name__=='__main__':main(sys.argv[1])
