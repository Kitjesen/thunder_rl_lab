from pathlib import Path
import numpy as np,csv,json
from metrics56 import save
D=Path(__file__).resolve().parent
z=D/'checks'/(D/'active.txt').read_text().strip()
get=lambda f:json.loads(f.read_text(encoding='utf8'))
mnames=list(get(z/'models.json'))
loads={'nominal':'标称','mass':'加重15kg','derate':'限扭70%','combo':'加重限扭'}
def full(m):
    return {'base':'v0.4.5 m3251','ref55':'v0.5.5 m0'}.get(m,'v0.5.6 '+m)
def avg(x):return round(float(np.mean(x)),5) if x else ''
db=get(z/'verified.json')
sh=list(csv.DictReader((D/'output/原地升降收尾与转向.csv').open(encoding='utf-8-sig')))
rows=[]
for mi,m in enumerate(mnames):
 for l in ['全部',*loads]:
    row={'模型':full(m),'负载':loads.get(l,l)}
    for k,title in [('park','平地'),('ice','低摩擦'),('grade','5度侧坡'),('delay','双向延迟'),('push','外力恢复'),('move','运动和原地升降')]:
        s=db[k]
        pairs=[(j,v) for j,v in zip(s['jobs'],s['m'][mi]) if l in ('全部',j[0])]
        row[title+'异常轨迹']=sum(v['failed'] for j,v in pairs)
        if k in ['park','ice','grade']:
            row[title+'通过数']=sum(v['pass10'] for j,v in pairs)
            row[title+'应测数']=len(pairs)
            row[title+'超时或未停稳']=sum(v.get('timeout',1) for j,v in pairs)
            good=[(j,v) for j,v in pairs if 'peak_cm' in v]
            row[title+'有偏移记录数']=len(good)
            if good:
                j,v=max(good,key=lambda p:p[1]['peak_cm'])
                row[title+'最差偏移cm']=round(v['peak_cm'],3)
                row[title+'最差工况']=loads[j[0]]+str(j[1])+'cm 姿态'+str(j[2]+1)
                for name,col in [('守位平均峰值cm','peak_cm'),('平均制动cm','brake_cm')]:
                    row[title+name]=avg([v[col] for j,v in good])
        elif k=='delay':
            row['异常高度cm']=' '.join(str(h) for h in sorted(set(j[1] for j,v in pairs if v['failed'])))
        elif k=='push':row['受扰最大偏移均值cm']=avg([v['push_peak'] for j,v in pairs if not v['failed']])
        else:
            for col,name in [('low_mm','8cm误差mm'),('high_mm','52cm误差mm'),('drive_err','前后误差m/s'),('strafe_err','横移误差m/s'),('turn_err','转速误差rad/s'),('tilt','最大倾角均值度'),('turn_watts','转向功率W'),('turn_slip','转向滑移m/s')]:
                row[name]=avg([v[col] for j,v in pairs if col in v])
    part=[r for r in sh if r['model']==m and r['version']=='v056' and int(r['start_cm'])>=32 and l in ('全部',r['load'])]
    for col,name in [('turn_pp_mm','转向起伏mm'),('side_pp_mm','横移起伏mm'),('early_pp_mm','到顶前半秒起伏mm'),('late_pp_mm','随后2秒起伏mm')]:
        row[name]=avg([float(r[col]) for r in part])
    rows.append(row)
    if l=='全部':print(m,*[row[k] for k in ['平地通过数','低摩擦通过数','5度侧坡通过数','5度侧坡超时或未停稳','双向延迟异常轨迹','异常高度cm','横移误差m/s','转速误差rad/s','转向起伏mm','横移起伏mm','到顶前半秒起伏mm','随后2秒起伏mm']])
save(rows,D/'output/各模型速查.csv')
if (z/'paired_stop/metrics.json').exists():
    c=get(z/'paired_stop/cases.json')
    stats=get(z/'paired_stop/metrics.json')
    rec=[]
    for m,M in zip(c['models'],stats):
        for k,(j,r) in enumerate(zip(c['jobs'],M)):
            rec.append({'模型':full(m),'初始姿态':j[2]+1,'方向':'前进' if k<48 else '倒退','高度cm':j[1],'负载':loads[j[0]],'守位通过':1-r.get('miss10',1),'超时':r.get('timeout',1),'异常':r['failed'],'守位峰值cm':r.get('peak_cm'),'刹车距离cm':r.get('brake_cm'),'末段前向速度mm/s':r.get('vx_tail_mm_s')})
    save(rec,D/'output/双向同姿态复核.csv')
