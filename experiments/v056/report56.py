from pathlib import Path
import json,sys
A=Path(__file__).resolve().parent
D=A
version='v0.5.'+sys.argv[1][-1]
sys.path.insert(0,str(D.parent/'v053/clip_review/pdfdeps'))
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium
from statistics import mean
for alias,file in [('r','msyh.ttc'),('b','msyhbd.ttc')]:
 pm.registerFont(TTFont(alias,'C:/Windows/Fonts/'+file,subfontIndex=0))
W,H=A4
path=D/f'output/pdf/Thunder_V5_{version}_六项目标与停车.pdf'
path.parent.mkdir(exist_ok=True,parents=True)
c=canvas.Canvas(str(path),pagesize=A4)
c.setTitle(f'Thunder V5 | {version} 训练结果一页报告')
c.setAuthor('Thunder V5')
ink='#112F43';muted='#4D6676';teal='#066F63';red='#A63D26';line='#DDE7EA';soft='#F2F6F7'
def box(x,y,w,h,col,r=0):
 c.setFillColor(HexColor(col));c.roundRect(x,H-y-h,w,h,r,stroke=0,fill=1)
def text(x,y,t,sz=10,col=ink,font='r',align='left',width=None):
 t=str(t)
 while width and pm.stringWidth(t,font,sz)>width:sz-=.1
 assert sz>=8.0,(t,sz)
 c.setFont(font,sz);c.setFillColor(HexColor(col))
 getattr(c,dict(left='drawString',right='drawRightString',mid='drawCentredString')[align])(x,H-y,t)
def section(y,num,t,detail=''):
 text(31,y,num,11,teal,'b');text(56,y,t,14,ink,'b')
 if detail:text(W-31,y,detail,9,muted,align='right')
def rule(y):box(31,y,W-62,.65,line)
import numpy as np,csv
from metrics56 import measure,save,windows
ver=sys.argv[1]
root=D.parent/('v0'+ver)
Z=root/'checks'/(root/'active.txt').read_text().strip()
db=json.loads((Z/'verified.json').read_text())
keys=list(json.loads((Z/'models.json').read_text()))
names=['v0.4.5 m3251' if k=='base' else 'v0.5.5 m0' if k=='ref55' else 'v0.5.'+ver[-1]+' '+k for k in keys]
assert 'base'==keys[0]
vib=measure(Z)
save(vib,D/('v0'+ver+'_vibration.csv'))
loads={'nominal':'标称','mass':'加重15kg','derate':'限扭70%','combo':'加重限扭'}
orders=['全部',*loads]
def samples(scene,m,col,load='全部'):
    if scene in db:
        d=db[scene]
        return {(l,h,r):v.get(col) for (l,h,r,*_),v in zip(d['jobs'],d['m'][m]) if load in ('全部',l) and (col!='strafe_err' or h>=24)}
    return {(v['load'],v['h'],v['rep']):v[col] for v in vib if v['phase']==scene and v['model']==keys[m] and v['h']>=32 and load in ('全部',v['load'])}
def avg(scene,m,col,load='全部'):
    vals=[r for r in samples(scene,m,col,load).values() if r is not None]
    if not vals:return float('nan')
    return sum(vals) if col in ['pass10','failed','timeout','never'] else mean(vals)
spec=[('move','low_mm','升降 · 8 cm 稳态误差 mm'),('move','high_mm','升降 · 52 cm 稳态误差 mm'),('move','drive_err','前后速度误差 m/s'),('move','strafe_err','横移误差 m/s'),('move','turn_err','转速误差 rad/s'),('move','tilt','各轨迹最大倾角 °'),('move','turn_slip','转向纵向滑移 m/s'),('move','turn_watts','转向机械功率 W'),('move','slip','全程纵向滑移 m/s'),('move','watts','全程机械功率 W'),('move','turn_tilt','转向最大倾角 °'),('push','push_peak','受扰后峰值偏移 cm'),('push','push_cm','受扰后末帧偏移 cm'),('delay','failed','延迟测试失败数'),('park','hold_err','停车后高度误差 mm'),('park','pp','停车末段5秒平均峰峰值 mm'),('park','hold_leg_acc','停车腿部角加速度 rad/s²')]
for sc,cn in [('park','平地'),('ice','低摩擦'),('grade','5°侧坡')]:
    spec.extend((sc,k,cn+' · '+label) for k,label in [('pass10','守位通过数'),('peak_cm','停稳后最大偏移 cm'),('brake_cm','刹车距离 cm'),('timeout','未在5秒内停稳数'),('command_peak','发零指令后最大偏移 cm'),('hold_tilt','停车最大倾角 °')])
for sc,*_ in windows:
    spec.extend((sc,k,sc+' · '+label) for k,label in [('mm','3至12Hz上下振动有效值 mm'),('pp','高度残差峰峰值 mm'),('error','高度绝对误差 mm'),('acc','腿部角加速度 rad/s²'),('tilt','姿态振动 ° 近似'),('contact','平均承重轮数'),('power','机械功率 W')])
def caseid(k):return f'{loads[k[0]]} {k[1]}cm 姿态{k[2]+1}'
def note(c,delta,base):
    if c=='contact':return '参考'
    if abs(delta)<=max(abs(base)*.01,1e-8) and c not in ('pass10','failed','timeout'):return '基本持平'
    if delta==0:return '持平'
    return '改善' if (delta>0)==(c=='pass10') else '退化'
out=D/'output';out.mkdir(exist_ok=True)
detail=[]
for sc,col,title in spec:
 for group in orders:
    sets=[samples(sc,m,col,group) for m in range(len(keys))]
    for m,v in enumerate(sets):
        for j in ([0,1,2] if ver=='56' else [0,1]):
            if m<=j:continue
            both=[k for k in v if v[k]!=None and sets[j][k]!=None]
            if both:
                op=sum if col in ('pass10','failed','timeout') else mean
                a=op(sets[j][k] for k in both);b=op(v[k] for k in both)
                worst=(min if col=='pass10' else max)(both,key=lambda k:v[k])
                worse=sum((v[k]-sets[j][k])*(-1 if col=='pass10' else 1)>1e-7 for k in both)
                status=note(col,b-a,a) if len(both)==len(v) else '部分配对'
                if status=='改善' and col=='pass10' and b<len(v):status='有改善但未达标'
                row=[len(both),round(a,6),round(b,6),round(b-a,6),status,worse,caseid(worst),round(v[worst],6)]
            else:row=[0,'','','','数据不足','','','']
            detail.append(dict(zip(['对照','模型','指标','工况','应测','有效配对','对照值','实测','变化','备注','数值变差数','最差样本之一','该样本值'],[names[j],names[m],title,loads.get(group,group),len(v),*row])))
save(detail,out/('v0.5.'+ver[-1]+'_分负载对照.csv'))
def metric(s,k,i):return avg(s,i,k)
def vals(s,k):return [metric(s,k,i) for i in range(len(keys))]
def counts(s,k):return [int(v) for v in vals(s,k)]
def f(v,n=2):return f'{v:.{n}f}'
def print_summary():
 print(keys)
 for sc,col in [('park','pass10'),('ice','pass10'),('grade','pass10'),('delay','failed'),('park','peak_cm'),('push','push_peak'),('move','turn_err'),('move','strafe_err'),('move','turn_watts'),('转向','mm'),('横移','mm'),('原地至46','mm'),('原地升至52','mm')]:
    print(sc,col,*[f(x,4) for x in vals(sc,col)])
print_summary()
headline="停车守位未提高，转向与升降仍有明显起伏"
subline="m150 平地守位 36/64，和上轮 m0 相同。受扰偏移增加，低摩擦少通过 1 次。保留 m3251 基准。"
annotations=['基本持平','基本持平','改善约 3%','坡上未达标','滑移略增','基本持平','转向略降','至 46 略变差','退化约 10%','多失败 1 次']
diagnosis=[
 '转向时，m150 平均每秒起伏约 4 次，峰峰值 12.08 mm，上轮 m0 为 12.11 mm。约 60% 的帧至多两轮承重。',
 '原地升到 52 cm 时先低 14.04 mm，随后最高超出 4.21 mm。前半秒峰峰值 18.12 mm，随后两秒 0.61 mm。',
 'm31 延迟触地 2/64，m91 低摩擦通过 16/64。m150 加重且限扭时低摩擦 0/16。延迟触地均在 8 cm 加重时。',
 '另测 6 档高度，m150 前进、倒退后各通过 24/48。按起始姿态分却是 4/48 和 44/48，需排查姿态敏感性。']
old=ver=='55'
ids=[0,1,len(keys)-1] if old else [0,1,2,len(keys)-1]
def table(y,headers,lines,ht=20,first=196,last=90):
    span=(W-62-first-last)/(len(headers)-2)
    for j,row in enumerate([headers]+lines):
        yy=y+j*ht
        if j==0 or j%2==0:box(31,yy,W-62,ht,ink if not j else soft)
        for i,t in enumerate(row):
            x=(38 if i==0 else W-31-last*.5 if i==len(row)-1 else 31+first+span*(i-.5))
            sz=9.3 if j else 9.1
            col='#FFFFFF' if not j else (red if i==len(row)-1 and any(w in t for w in ('退化','未达','失败','警惕','变差','不足')) else teal if i==len(row)-1 else ink)
            text(x,yy+ht*.69,t,sz,col,'b' if not j or i==len(row)-1 else 'r','left' if not i else 'mid',first-9 if not i else last-5 if i==len(row)-1 else span-4)
def one(label,sc,col,n,annotation):
 return [label,*[f(metric(sc,col,i),n) for i in ids],annotation]
def two(label,sc,a,b,n,annotation):
 return [label,*[f(metric(sc,a,i),n)+' / '+f(metric(sc,b,i),n) for i in ids],annotation]
def pair(label,sc1,sc2,col,n,annotation):
 return [label,*[f(metric(sc1,col,i),n)+' / '+f(metric(sc2,col,i),n) for i in ids],annotation]
box(0,0,W,94,ink)
text(31,26,'THUNDER  /  V5     +     '+version+'     /     本机闭环复测',9.6,'#8EE5CF','b')
text(W-31,26,'150 轮   ·   1,024 个并行训练环境',9.5,'#DEF0ED','r','right')
text(31,57,'停车改善来自训练前的 m0，末轮丢失守位能力' if old else headline,18.4,'#FFFFFF','b',width=530)
text(31,79,'m0 只加入固定轮速反馈。训练后 m150 平地守位 0/64，移除偏置的独立复核恢复到 51/96。' if old else subline,10.1,'#E0ECF1',width=531)
section(118,'01','六项能力','均值  /  误差、偏移与振动越小越好')
header=['测量项目','m3251','m0','m150','m0 对基准'] if old else ['测量项目','m3251','上轮 m0','本轮 m0','本轮 m150','末轮对上轮 m0']
notes=['基本持平','基本持平','基本持平','坡上未达标','基本持平','全程滑移变差','转向仍抖','升高略变差','改善','未改善'] if old else annotations
rows=[
 two('1   8 / 52 cm 到位误差  mm','move','low_mm','high_mm',2,notes[0]),
 two('2   前后 / 横移误差  m/s','move','drive_err','strafe_err',4,notes[1]),
 one('     转速误差  rad/s','move','turn_err',4,notes[2]),
 one('3   运动最大倾角均值  °','move','tilt',2,notes[3]),
 ['4   转向滑移 m/s / 功率 W',*[f(metric('move','turn_slip',i),4)+' / '+f(metric('move','turn_watts',i),1) for i in ids],notes[4]],
 one('     全程纵向滑移  m/s','move','slip',4,notes[5]),
 pair('5   转向 / 横移振动  mm','转向','横移','mm',3,notes[6]),
 pair('     原地至 46 / 8 升 52 cm 振动','原地至46','原地升至52','mm',3,notes[7]),
 one('6   受扰后最大偏移  cm','push','push_peak',2,notes[8]),
 one('     双向各 40 ms 延迟失败 / 64','delay','failed',0,notes[9])]
table(130,header,rows,20.2,157 if old else 151,86 if old else 80)
text(31,366,'基准为 v0.4.5 m3251。'+('本页 m0、m150 均属 v0.5.5。' if old else '上轮为 v0.5.5，本轮为 v0.5.6。')+'两端高度按到位段计算。横移仅测 24 cm 及以上。',9.1,muted,width=534)
text(31,382,'受扰为水平速度突增 0.25 m/s。滑移、机械功率和振动是间接指标，未测实际磨损、电机温升或声噪。',9.1,muted,width=534)
section(411,'02','停车后能否守在 10 cm 内','先刹停，再单独量守位')
table(423,['平地通过数','总计 / 64','标称','加重','限扭','加重限扭','最差偏移'],[
 [names[i],str(int(metric('park','pass10',i)))+'/64',*[str(int(avg('park',i,'pass10',g)))+'/16' for g in loads],f(max(v for v in samples('park',i,'peak_cm').values() if v!=None),1)+' cm'] for i in ids],18,115,81)
ref=1 if old else ids[-1]
def joined(sc,col,n=0):return ' / '.join(f(avg(sc,i,col),n) for i in ids)
text(31,531,'按上表顺序，低摩擦通过 '+joined('ice','pass10')+' 次（各 64 次），5° 侧坡通过 '+joined('grade','pass10')+' 次（各 48 次）。',9.6,ink,width=531)
text(31,549,'平地平均刹车距离 '+joined('park','brake_cm',1)+' cm，停稳后平均最大偏移 '+joined('park','peak_cm',1)+' cm。',9.6,ink,width=531)
worst=samples('park',ref,'peak_cm')
w=max((k for k in worst if worst[k]!=None),key=worst.get)
text(31,567,names[ref]+' 平地最差为 '+caseid(w)+'，停稳后偏移 '+f(worst[w],2)+' cm。加重为 +15 kg，限扭至 70%。',9.6,red,'b',width=532)
text(31,585,'以 ±1 m/s 行驶后发零指令，再观察 110 秒。5 秒内连续 0.2 秒低于速度阈值，从该段首帧算最大偏移。',9.1,muted,width=531)
section(613,'03','抖动出现在哪里','固定高度运动与原地升降分开测')
box(31,626,W-62,95,soft,6)
for j,t in enumerate(([
 'm0 转向时上下峰峰值 12.14 mm，直行 3.19 mm。转向主频约 4.2 Hz，46 cm 时平均峰峰值 14.73 mm。',
 '转向时平均 2.63 个轮子承重，直行 3.94 个。轮子交替受力与起伏同步，尚不能归结为单一原因。',
 '上一轮只训练停车轮速，腿部策略冻结。升降越快，原有防振奖励越弱，无法靠多训几轮解决。',
 '下一轮去掉停车偏置，给转向、横移和原地升降分别学习腿部修正，同时复核速度、功率和失衡。'] if old else diagnosis)):
 text(42,646+j*20,t,9.6,ink if j<3 else teal,'b' if j in (0,3) else 'r',width=509)
text(31,745,'振动取起始高度 32–52 cm 的轨迹，扣除目标高度与线性趋势，计算 3–12 Hz 有效值，单位 mm。',9.1,muted,width=532)
text(31,762,'峰峰值是最高点到最低点的差。承重按接触力超过 10 N 计。两种姿态各对应一个方向，未覆盖全部地形。',9.1,muted,width=532)
text(31,779,'守位速度阈值为水平 0.05 m/s、转动 0.12 rad/s。小差异仅为本批观测，详见分负载对照表。' if old else '守位阈值为 0.05 m/s、0.12 rad/s。m3251 平地上批 2/64，本批 0/64。仅比较同批结果。',9.1,muted,width=532)
rule(796)
text(31,818,'仅本机仿真    /    未替换基准    /    未操作真机',9.3,teal,'b')
text(W-31,818,version+'     •     1 / 1',9.3,muted,'b','right')
c.showPage();c.save()
pdf=pdfium.PdfDocument(str(path))
assert len(pdf)==1
pg=pdf[0]
pic=pg.render(scale=1.4).to_pil()
pic.save(path.with_suffix('.png'))
print(path,path.stat().st_size,pg.get_size())
