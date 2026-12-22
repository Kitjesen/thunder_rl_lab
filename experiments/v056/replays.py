"""Generate compact viewer files from immutable 50 Hz traces, never interpolated frames."""
from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent
P=D.parent/'v051'
Z=D/'checks'/(D/'active.txt').read_text().strip()
OUT=P/'viewer_data'
OUT.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf8'))
titles=dict(grade='5° 坡道停车',park='平地长停',ice='低摩擦停车',move='运动与升降',delay='双向延迟 40 ms',push='外力恢复')
def analyze(x):
    # brake, peak, now, confirmation seconds, z excursion, angular acceleration, power, slip, contact count, yaw, failure, hold age
    T,N,_=x.shape
    res=np.full((T,N,12),-1.,np.float32)
    bad=np.maximum.accumulate((x[:,:,7:9]!=0).any(2)|(x[:,:,13]<.5)|(x[:,:,14]>1.e-5)|(np.abs(x[:,:,:2])>=39).any(2),axis=0)
    res[:,:,10]=bad
    res[:,:,5]=x[:,:,3]
    res[:,:,6]=x[:,:,36]
    res[:,:,7]=np.where(x[:,:,38]>0,x[:,:,37]/x[:,:,38].clip(1),-1)
    res[:,:,8]=x[:,:,38]
    res[:,:,9]=x[:,:,6]
    still=np.max(abs(x[:,:,10:13]),axis=-1)<1e-5
    stable=still & (np.hypot(x[:,:,4],x[:,:,5])<.05)&(abs(x[:,:,6])<.12)
    w=np.lib.stride_tricks.sliding_window_view(x[:,:,2],50,axis=0)
    res[49:,:,4]=np.ptp(w,axis=-1)*1000
    for j in range(N):
        xy=x[:,j,:2]
        changes=np.diff(np.r_[0,still[:,j],0].astype(int))
        for lo,hi in zip(np.where(changes==1)[0],np.where(changes==-1)[0]):
            if lo==0 or hi-lo<10:continue
            a=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(stable[lo:hi,j],10).all(-1))
            if not len(a):continue
            h=lo+a[0]
            b=h+9
            q=100*np.linalg.norm(xy[h:hi]-xy[h],axis=1)
            res[b:hi,j,0]=100*np.linalg.norm(xy[h]-xy[lo-1])
            res[b:hi,j,1]=np.maximum.accumulate(q)[9:]
            res[b:hi,j,2]=q[9:]
            res[b:hi,j,3]=(b-lo+1)*.02
            res[b:hi,j,11]=np.arange(9,hi-h)*.02
    assert np.isfinite(res).all()
    return res
def build(name,d,old=False):
    c=load(d/'cases.json')
    if old:
        with np.load(P/f'play_{name}.npz') as f:
            meta=json.loads(str(f['meta']))
            steps=f['steps']
            ids=meta['ids']
            poses=f['poses']
            stats=f['stats']
    else:
        ids=c['indices']
        steps=np.arange(1,c['T']+1)
    runs=[];coords=[];fracs=[]
    for f in sorted(d.glob('block_*.npz')):
        with np.load(f) as block:
            x=block['data']
            runs.append(x[:,ids])
            if not old:
                coords.append(block['pose'])
                fracs.extend((np.max(abs(x[:,:,10:13]),axis=-1)<1e-5).mean(1))
    x=np.concatenate(runs)
    n=len(ids)
    assert len(x)==c['T'] and steps.min()>=1 and steps.max()<=len(x)
    extra=analyze(x)
    if not old:
        key=name[3:]
        if key in ['park','grade','ice']:
            metrics=load(d/'metrics.json')
            for j,ix in enumerate(ids):
                m=metrics[ix//len(c['jobs'])][ix%len(c['jobs'])]
                if 'peak_cm' in m:
                    assert abs(extra[-1,j,1]-m['peak_cm'])<.005
                    assert abs(extra[-1,j,0]-m['brake_cm'])<.005
        poses=np.zeros((len(x),n,35),np.float32)
        poses[:,:,:23]=np.concatenate(coords)
        assert np.allclose(poses[:,:,:2],x[:,:,:2],atol=1.e-4)
        poses[:,:,2]=poses[:,:,27]=x[:,:,2]
        poses[:,:,23:27]=x[:,:,9:13]
        poses[:,:,29]=np.max(abs(x[:,:,10:13]),axis=2)<1.e-5
        poses[:,:,30]=poses[:,:,34]=steps[:,None]
        poses[:,:,31:33]=x[:,:,4:6]
        anchor=np.zeros((n,2))
        for k in range(len(x)):
            anchor=np.where(poses[k,:,29:30]>0,anchor,x[k,:,:2])
            poses[k,:,28]=np.linalg.norm(x[k,:,:2]-anchor,axis=1)
        stats=np.column_stack([np.zeros((len(x),2)),fracs])
        version='v0.5.'+name[2]
        labels=[l.replace('ref55','v0.5.5 m0') if l.startswith('ref55') else ('v0.4.5 ' if l.startswith('m3251 ') else version+' ')+l.replace('m0 ·','m0（未训练） ·') for l in c['labels']]
        meta=dict(tag='audit_shake_v0'+name[1:3]+'_'+key,envs=len(c['jobs'])*len(c['models']),title=version+' · '+titles[key],mode='eval',ids=ids,labels=labels,switching=c['switching'],total=len(x),dt=.02,default=next(j for j,l in enumerate(labels) if '32 cm' in l),run=Z.name)
    else:
        assert np.allclose(poses[:,:,27],x[steps-1,:,2],atol=1e-4)
    target=OUT/(name+'.npz')
    with target.with_suffix('.tmp').open('wb') as f:
        values={} if old else dict(steps=steps,poses=poses,stats=stats)
        np.savez(f,extra=extra[steps-1],meta=json.dumps(meta),**values)
    target.with_suffix('.tmp').replace(target)
    print(name,len(x),n,'ok',flush=True)
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        v=D.parent/('v0'+n)
        Z=v/'checks'/(v/'active.txt').read_text().strip()
        for k in titles:
            if (Z/k/'metrics.json').exists():build('v'+n+k,Z/k)
