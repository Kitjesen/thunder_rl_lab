"""50 Hz training-side state only. Position is not passed to the actor."""
import torch

def update(s, pos, zero, vel, ang, gravity, frames):
    vxy=vel[:,:2]
    speed2=vxy.square().sum(1)
    tilt2=gravity[:,:2].square().sum(1)
    rate2=ang[:,:2].square().sum(1)
    impulse=s.have_prev & zero & ((vxy-s.prev_v).square().sum(1)>.32**2)
    danger=(tilt2>.34**2) | (rate2>1.8**2) | impulse
    stable=(tilt2<.23**2) & (rate2<1.0**2)
    s.rest.copy_(torch.where(danger,10,torch.where(stable,(s.rest-1).clamp_min(0),s.rest)))
    recovery=s.rest>0
    s.have_prev.fill_(True)
    s.prev_v.copy_(vxy)
    slow=zero & ~recovery & (speed2<.05**2) & (ang[:,2].abs()<.12)
    keep=zero & s.locked
    start=slow & ~keep & (s.ticks==0)
    s.xy.copy_(torch.where(start[:,None],pos,s.xy))
    s.ticks.copy_(torch.where(keep,frames,torch.where(slow,s.ticks+1,0)))
    s.locked.copy_(keep | (s.ticks>=frames))
    s.active.copy_(s.locked & ~recovery)
    s.age.copy_(torch.where(zero,s.age+1,0))
    s.distance.copy_(torch.where(s.locked,torch.linalg.vector_norm(pos-s.xy,dim=1),0.))
    # drive=0, brake=1, hold=2, recovery=3
    s.phase.copy_(torch.where(recovery,3,torch.where(s.active,2,zero.long())))
    # Small capped delay cost to prevent policies from bypassing the anchor by never settling.
    delay=((s.age-frames).float()/float(25*frames)).clamp(0.,1.)
    d2=s.distance.square()
    return torch.where(s.active,d2/(d2+s.scale**2),torch.where(s.phase==1,.15*delay,0.))

class Buffers:
    def allocate(self,n,device):
        self.xy=torch.zeros(n,2,device=device)
        self.prev_v=torch.zeros_like(self.xy)
        self.distance=torch.zeros(n,device=device)
        self.ticks=torch.zeros(n,dtype=torch.long,device=device)
        self.phase=torch.zeros_like(self.ticks)
        self.age=torch.zeros_like(self.ticks)
        self.rest=torch.zeros_like(self.ticks)
        self.locked=torch.zeros(n,dtype=torch.bool,device=device)
        self.active=torch.zeros_like(self.locked)
        self.have_prev=torch.zeros_like(self.locked)

    def clear(self,idx):
        for x in (self.xy,self.prev_v,self.distance,self.ticks,self.phase,self.age,self.rest,self.locked,self.active,self.have_prev):
            x[idx]=0
