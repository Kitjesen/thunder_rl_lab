from metrics56 import save,band
import json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
out=[]
for v in ['v055','v056']:
    d=D.parent/v
    z=d/'checks'/(d/'active.txt').read_text().strip()/'move'
    c=json.loads((z/'cases.json').read_text())
    x=np.concatenate([np.load(f)['data'] for f in sorted(z.glob('block_*.npz'))])
    n=len(c['jobs'])
    for k,name in enumerate(c['models']):
        for j,(l,h,r,*_) in enumerate(c['jobs']):
            a=x[:,k*n+j]
            assert not a[:,7:9].any() and not a[3100:3350,10:13].any()
            e=1000*(a[:,2]-a[:,9])
            first=e[3225:3250];late=e[3250:3350];turn=e[775:895]
            row=dict(version=v,model=name,load=l,start_cm=h,rep=r,early_pp_mm=np.ptp(first),late_pp_mm=np.ptp(late),start_error_mm=first[0],overshoot_mm=max(0,e[3225:3350].max()),late_error_mm=abs(late).mean(),turn_pp_mm=np.ptp(turn),turn_contact=a[775:895,38].mean(),turn_hz=np.fft.rfftfreq(len(turn),.02)[1+abs(np.fft.rfft(turn-turn.mean()))[1:].argmax()],turn_few_contacts=(a[775:895,38]<=2).mean(),side_pp_mm=np.ptp(e[1075:1195]) if h>=24 else None)
            out.append(row)
    for m in ['base','ref55','m0','m31','m91','m150']:
        y=[r for r in out if r['model']==m and r['version']==v and r['start_cm']>=32]
        if y:print(v,m,*[round(float(np.mean([r[k] for r in y])),3) for k in list(row)[5:]])
    del x
save(out,D/'output/原地升降收尾与转向.csv')
