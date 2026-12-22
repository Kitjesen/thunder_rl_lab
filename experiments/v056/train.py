from pathlib import Path
import sys, json, time, os, hashlib, runpy
import gymnasium as gym
root=Path(__file__).resolve().parent
project=root/'lab'
os.chdir(project)
launch=project/'scripts/rsl_rl/launch.py'
sys.path.insert(0,str(launch.parent))
ckpt=root.parent/'v050_eval/model_3251.pt'
assert hashlib.sha256(ckpt.read_bytes()).hexdigest()=='3ac16b80400bedf58cc64854cdfdc6688b727573735a6c5ffff3f57a78fcf1e2'
names=json.loads((root/'joints.json').read_text())
budget=int(os.getenv('UPDATES','150'))
num=int(os.getenv('NUM_ENVS','1024'))
tag=os.environ.get('EXP','v056_wheel')
assert budget==150 and num==1024
feed=root.parent/'v051/state.json'
def send(**kw):
    tmp=feed.parent/('state-%d.tmp'%os.getpid())
    tmp.write_text(json.dumps(dict(tag=tag,stamp=time.time(),envs=num,total=budget,**kw),allow_nan=False),encoding='utf8')
    try:tmp.replace(feed)
    except PermissionError:pass
old=gym.make
def make(task,*a,**kw):
    env=old(task,*a,**kw)
    if task!='Thunder-BodyHeight-v0':return env
    import torch
    from thunder_lab3.tasks.thunder.mdp.privileged import tensor
    sim=env.unwrapped
    import inspect
    anchor=sim.parking_anchor
    assert project in Path(inspect.getfile(type(anchor))).resolve().parents
    assert hasattr(anchor,'phase') and abs(sim.step_dt-.02)<1.e-6
    print('v0.5.6 verified reward source',inspect.getfile(type(anchor)),flush=True)
    step=sim.step
    robot=sim.scene['robot']
    idx=[robot.joint_names.index(n) for n in names]
    # Fixed, spatially spaced training environments. Most in the flat band.
    ids=torch.tensor([0,num//24,num//10,num//6,num//5,num//4,num//2,num*3//4],device=sim.device)
    live_stats=None
    try:
        from live_stats import LiveStats
        live_stats=LiveStats(sim,robot,ids)
    except Exception as e:
        print('Optional panel metrics unavailable',repr(e),flush=True)
    n=0
    warned=False
    def observe(*a,**kw):
        nonlocal n,warned,live_stats
        result=step(*a,**kw)
        n+=1
        try:
            data=robot.data
            cmds=sim.command_manager
            h=cmds.get_command('body_height')
            v=cmds.get_command('base_velocity')
            t=sim._bodyheight_ground_tracker
            anchor=sim.parking_anchor
            pos=tensor(data.root_pos_w)[ids]
            poses=torch.cat([pos,tensor(data.root_quat_w)[ids],tensor(data.joint_pos)[ids][:,idx],h[ids],v[ids],t.relative_height[ids,None],anchor.distance[ids,None],anchor.active[ids,None],anchor.ticks[ids,None],tensor(data.root_lin_vel_b)[ids],sim.episode_length_buf[ids,None]],1)
            active=anchor.active.float()
            stats=torch.stack([active.sum(),(anchor.distance*active).sum()/active.sum().clamp_min(1), (v.abs().amax(-1)<1e-5).float().mean()])
            goal=None
            if live_stats is not None:
                try:goal=live_stats.collect(data,poses,anchor,sim.step_dt)
                except Exception as e:
                    print('Optional panel metrics disabled',repr(e),flush=True)
                    live_stats=None
            send(mode='train',goal=goal,step=n,dt=sim.step_dt,ids=ids.tolist(),poses=poses.cpu().tolist(),stats=stats.cpu().tolist(),phases=anchor.phase[ids].cpu().tolist())
            if n%240==0 or n==1:print('LIVE step',n,'phases',[(anchor.phase==j).sum().item() for j in range(4)],'active / anchor_mean_m / zero_fraction',stats.tolist(),flush=True)
        except Exception as e:
            if not warned: print('Viewer error',repr(e),flush=True);warned=True
        return result
    sim.step=observe
    return env
gym.make=make
sys.argv=[str(launch),'train','--go2-root',str(root.parent/'go2_rl_lab'),'--task','Thunder-BodyHeight-v0','--num-envs',str(num),'--updates',str(budget),'--run-name',tag,'--seed','42','--device','cuda:0','--checkpoint',str(ckpt),'--warmstart','--prior-updates','9503','--execute']
send(mode='starting')
try:
    runpy.run_path(str(launch),run_name='__main__')
except SystemExit as e:
    if e.code not in [None,0]:send(mode='error')
    else:
        last=json.loads(feed.read_text())
        last.update(mode='done',stamp=time.time())
        feed.write_text(json.dumps(last))
    raise
except BaseException:
    send(mode='error')
    raise
