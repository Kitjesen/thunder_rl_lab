"""Optional display-only measurements for eight sampled training environments."""
from collections import deque
import torch
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS,WHEEL_BODIES,tensor
from thunder_lab3.tasks.bodyheight.mdp.rewards import _contact_force_norm
from isaaclab.utils.math import quat_apply_inverse

class LiveStats:
    def __init__(self,env,robot,ids):
        self.ids=ids
        self.j=[robot.joint_names.index(k) for k in JOINTS]
        self.b=[robot.body_names.index(k) for k in WHEEL_BODIES]
        self.c=env.scene.sensors['contact_forces']
        self.ci=[self.c.body_names.index(k) for k in WHEEL_BODIES]
        self.sign=torch.tensor([1.,-1.,1.,-1.],device=env.device)
        self.history=deque(maxlen=50)
        self.prev=None
        self.peak=torch.zeros(len(ids),device=env.device)

    @torch.no_grad()
    def collect(self,data,poses,anchor,dt):
        ids=self.ids
        dq=tensor(data.joint_vel)[ids][:,self.j]
        tau=tensor(data.applied_torque)[ids][:,self.j]
        wheel=tensor(data.body_lin_vel_w)[ids][:,self.b]
        q=poses[:,None,3:7].expand(-1,4,4)
        hub=quat_apply_inverse(q.reshape(-1,4),wheel.reshape(-1,3)).reshape(-1,4,3)
        on=(_contact_force_norm(self.c.data,self.ci)[ids]>10)
        slip=(dq[:,12:]*self.sign*.1-hub[:,:,0]).abs()
        n=on.sum(1)
        episode=poses[:,34]
        self.history.append(poses[:,27].clone())
        z=torch.stack(list(self.history))
        vals=torch.full((len(ids),12),-1.,device=poses.device)
        if len(self.history)==50:
            vals[:,4]=torch.where(episode>=50,(z.amax(0)-z.amin(0))*1000,-1.)
        if self.prev is not None:
            vals[:,5]=torch.where(episode>1,((dq[:,:12]-self.prev)/dt).square().mean(1).sqrt(),-1.)
        self.prev=dq[:,:12].clone()
        vals[:,6]=(dq*tau).abs().sum(1)
        vals[:,7]=torch.where(n>0,(slip*on).sum(1)/n.clamp_min(1),-1.)
        vals[:,8]=n
        vals[:,9]=tensor(data.root_ang_vel_b)[ids,2]
        vals[:,10]=0
        self.peak=torch.where(anchor.locked[ids],torch.maximum(self.peak,poses[:,28]*100),0.)
        vals[:,1]=torch.where(anchor.locked[ids],self.peak,-1.)
        vals[:,2]=torch.where(anchor.locked[ids],poses[:,28]*100,-1.)
        return vals.cpu().tolist()
