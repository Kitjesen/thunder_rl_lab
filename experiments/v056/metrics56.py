import numpy as np
def band(x,l=3,r=12):
    x=x.astype(float)
    n=len(x)
    t=np.arange(n,dtype=float)-(n-1)/2
    x=x-x.mean(0)-t[:,None]*(t@x)/(t@t)
    win=np.hanning(n)
    a=abs(np.fft.rfft(win[:,None]*x,axis=0))**2*2/(n*(win@win))
    f=np.fft.rfftfreq(n,.02)
    return np.sqrt(a[(f>=l)&(f<=r)].sum(0))
from pathlib import Path
import csv,json
D=Path(__file__).resolve().parent
windows=[('直行',125,245,4),('转向',775,895,6),('横移',1075,1195,5),('原地至46',1752,1838,0),('原地回落或回升',1952,2038,0),('原地降至8',2902,2998,0),('原地升至52',3102,3224,0),('原地回目标',3352,3474,0)]
def measure(z):
    c=json.loads((z/'move/cases.json').read_text())
    n=len(c['jobs'])
    x=np.concatenate([np.load(f)['data'] for f in sorted((z/'move').glob('block_*.npz'))])
    assert x.shape==(3750,n*len(c['models']),41)
    bad=x[:,:,7:9].any((0,2)) | (x[:,:,13]<.5).any(0) | (x[:,:,14]>1.e-5).any(0)
    rows=[]
    for label,a,b,i in windows:
        y=x[a:b]
        if i==0:assert not y[:,:,10:13].any()
        else:assert np.max(np.ptp(y[:,:,9],0))<1e-6
        dz=1000*(y[:,:,2]-y[:,:,9])
        vals=dict(mm=band(dz),mm12=band(dz,12.01,25),pp=np.ptp(dz,0),error=abs(dz).mean(0),acc=y[:,:,3].mean(0),power=y[:,:,36].mean(0),tilt=np.hypot(band(y[:,:,23]),band(y[:,:,24]))*57.29578,contact=y[:,:,38].mean(0),slip=y[:,:,37].sum(0)/y[:,:,38].sum(0).clip(1),track=abs(y[:,:,i]-y[:,:,i+6]).mean(0) if i else np.hypot(y[:,:,4],y[:,:,5]).mean(0))
        for j in range(x.shape[1]):
            load,h,rep,*_=c['jobs'][j%n]
            if (label=='横移' and h<24) or (label in ('原地至46','原地回落或回升') and h==46) or (label=='原地回目标' and h==52) or (label=='原地降至8' and h==8):continue
            row=dict(model=c['models'][j//n],load=load,h=h,rep=rep,phase=label,failed=int(bad[j]))
            row.update({k:float(v[j]) if not bad[j] else None for k,v in vals.items()})
            rows.append(row)
    return rows
def save(rows,path):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        d=D.parent/name
        z=d/'checks'/(d/'active.txt').read_text().strip()
        rows=measure(z)
        save(rows,D/(name+'_vibration.csv'))
        for l,*_ in windows:
            print(l,[[round(np.mean([r[key] for r in rows if r['model']==m and r['phase']==l and r['h']>=32 and not r['failed']]).item(),4) for key in ('mm','error','acc')] for m in dict.fromkeys(r['model'] for r in rows)])
