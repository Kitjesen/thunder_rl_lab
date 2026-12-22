from pathlib import Path
import json,sys,time,hashlib,subprocess
D=Path(__file__).resolve().parent
tag=(D/'active.txt').read_text().strip()
Z=D/'checks'/tag
def run(*args):
    subprocess.run([sys.executable,'-X','utf8','-u',*args],check=True,cwd=D)
def read(p):return json.loads(p.read_text(encoding="utf-8"))
done=set()
while True:
    state=read(Z/'status.json')
    if '异常' in state['status']:raise ValueError(state['status'])
    for k in state['results']:
        if k in done:continue
        import replays
        replays.build('v56'+k,Z/k)
        done.add(k)
    if (Z/'verified.json').is_file() and len(done)==6:break
    if time.time()-(Z/'status.json').stat().st_mtime>4500:raise TimeoutError
    time.sleep(15)
run('metrics56.py','v056')
files=[*(Z.glob('*/*.npz')),*(p for p in Z.rglob("*.json") if p.name not in ("status.json","evidence.json")),*(Z.glob("*.log")),*(D.glob("*.py")),*(D.glob(tag+'*.json'))]
src=read(D/(tag+'.source.json'))
for k,v in src.items():
    assert hashlib.sha256((D/k).read_bytes()).hexdigest()==v,k
(Z/'evidence.json').write_text(json.dumps({str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=1))
print('verified',len(files),'files, baseline unchanged')
