from pathlib import Path
import numpy as np,csv,hashlib,json,sys
D=Path(__file__).resolve().parent
Z=D/'checks'/(D/'active.txt').read_text().strip()
def get(p):return json.loads(p.read_text(encoding='utf8'))
K=['park','ice','grade','delay','push','move']
N=['m3251','ref55','m0','m1','m31','m61','m91','m121','m150']
loads=dict(nominal='标称',mass='加重 15 kg',derate='限扭 70%',combo='加重且限扭')
scenes=dict(park='平地长停',grade='5° 坡长停',ice='低摩擦长停',delay='双向延迟',move='运动与升降',push='外力恢复')
def verify():
    files=get(Z/'models.json')
    assert len(files)==9
    for f in files.values():assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
    db={}
    for k in K:
        d=Z/k;c=get(d/'cases.json');m=get(d/'metrics.json');log=(Z/(k+'.log')).read_text(encoding='utf8')
        assert 'DONE ' in log and 'max_paired_delta 0.0' in log and all(f['sha256'] in log for f in files.values())
        assert log.count('STOP_BRANCH ')==8, 'incomplete policy load'
        assert c['models']==list(files) and len(m)==9
        jobs=c['jobs'];n=len(jobs)
        ev=get(d/'terminations.json')
        first={}
        for r in ev:
            assert r['reason']
            first.setdefault(r['index'],r['step'])
        data=np.empty((c['T'],n*9,41),'f')
        for j in range(250,c['T']+1,250):
            with np.load(d/f'block_{j:05}.npz') as f:data[j-250:j]=f['data']
        assert np.isfinite(data).all()
        for ix in range(9*n):
            i,j=divmod(ix,n);l,h,rep,*_=jobs[j]
            r=m[i][j]
            x=data[:,ix]
            t=first.get(ix,len(x)+1)
            assert not (x[:t-1,14]>1e-5).any()
            assert bool(r['failed'])==(ix in first)
            if ix in first:r['contact_s']=round(t/50,2)
            if r['failed']:
                if k in K[:3]:r['pass10']=0
                continue
            if k in K[:3]:
                assert np.allclose(x[250:500,10],(-1)**rep) and not x[500:,10:13].any()
                y=x[500:]
                slow=(np.hypot(y[:,4],y[:,5])<.05)&(abs(y[:,6])<.12)
                starts=np.flatnonzero(np.convolve(slow.astype(int),np.ones(10,dtype=int),'valid')==10)
                r['never']=int(len(starts)==0)
                r['command_peak']=float(100*np.linalg.norm(y[:,:2]-x[499,:2],axis=1).max())
                r['pass10']=1-r['miss10']
                if r['never']:
                    assert 'peak_cm' not in r and r['timeout'] and not r['pass10']
                else:
                    a=starts[0];dist=100*np.linalg.norm(y[a:,:2]-y[a,:2],axis=1)
                    assert abs(dist.max()-r['peak_cm'])<.002 and abs(r['brake_cm']-100*np.linalg.norm(x[499,:2]-y[a,:2]))<.002
                    assert bool(r['pass10'])==(a+10<=250 and dist.max()<=10)
                    r['end_cm']=float(dist[-1]);r['short']=int(a+10<=250 and dist[:500-a].max()<=10)
                if r['never']:r['short']=0
                zz=x[-1500:,2].astype(float)
                r['pp']=float(np.mean(np.ptp(zz.reshape(6,-1),axis=1))*1000)
                r['hold_w']=float(x[-1500:,36].mean())
                r['hold_tilt']=float(np.degrees(2*np.arcsin(np.hypot(x[-1500:,25],x[-1500:,26]).max())))
                r['hold_err']=float(1000*np.abs(x[-1500:,2]-x[-1500:,9]).mean())
            elif k=='move':
                assert np.allclose(x[3000:3100,9],.08) and np.allclose(x[3225:3350,9],.52)
                for name,start,end,axis,cmd in [('drive',200,250,4,1),('turn',850,900,6,.8),('strafe',1150,1200,5,.4)]:
                    f=x[start:end]
                    if name=='strafe' and h<24:continue
                    assert np.allclose(f[:,axis+6],(-1)**rep*cmd)
                    r[name]=float((-1)**rep*f[:,axis].mean())
                    r[name+'_err']=float(abs(f[:,axis]-f[:,axis+6]).mean())
                r['turn_tilt']=float(np.degrees(2*np.arcsin(np.hypot(x[750:900,25],x[750:900,26]).max())))
            elif k=='push':
                assert 'PULSE 1000 x 0.25 [0.25, 0.0, 0.0]' in log
                r['push_peak']=float(100*np.linalg.norm(x[1000:,:2]-x[999,:2],axis=1).max())
                r['pre_cm']=float(100*np.linalg.norm(x[999,:2]-x[0,:2]))
            if not r['failed']:r['tilt']=float(np.degrees(r['tilt_rad']))
        db[k]=dict(jobs=jobs,m=m,events=ev)
        print(k,n*9,len(first),len(ev),flush=True)
        del data,x
    (Z/'verified.json').write_text(json.dumps(db,ensure_ascii=False,allow_nan=False),encoding='utf8')
if '--verify' in sys.argv:verify()
db=get(Z/'verified.json')
