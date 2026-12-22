from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).parent/'lab/source/thunder_lab3/tasks/bodyheight/mdp'))
from parking_v053 import Buffers, update
s=Buffers()
s.allocate(3,'cpu')
s.scale=.09
def sim(x=0,v=0,cmd=True,roll=0,yaw=0):
    def val(*a):return torch.tensor([a]*3,dtype=torch.float32)
    return update(s,val(x,0),torch.full((3,),cmd),val(v,0,0),val(roll,0,yaw),val(0,0,-1),10)
sim(cmd=False)
assert (s.phase==0).all()
for i in range(31):p=sim(.002*i,.1)
assert (s.phase==1).all() and (p>0).all() and not s.locked.any()
for i in range(9):sim(.07+.0001*i)
assert not s.active.any()
sim(.071)
assert s.active.all() and torch.allclose(s.xy[:,0],torch.full((3,),.07))
assert torch.allclose(sim(.16),torch.full((3,),.5),atol=.0001)
assert not sim(.20,roll=2.).any() and (s.phase==3).all()
for i in range(10):sim(.21)
assert s.active.all() and (s.distance>.139).all()
s.clear([1])
assert s.locked.tolist()==[True,False,True]
sim(cmd=False)
assert not s.locked.any()
for i in range(12):sim(yaw=.15)
assert not s.active.any()
sim(v=.51)
assert (s.phase==3).all()
print('PASS: drive, braking, timeout cost, first-frame lock, recovery, drift, command change, yaw, impulse, selective reset')
