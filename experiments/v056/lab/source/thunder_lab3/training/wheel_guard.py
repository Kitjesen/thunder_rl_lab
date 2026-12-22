"""Thunder v0.5.6. The same differentiable parking policy is used for rollouts, PPO likelihood and frozen evaluation."""
import torch
from torch import nn

class StopHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(54,64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("sign",torch.tensor([[1.,-1.,1.,-1.]]))

    def forward(self,h,a):
        seq=h.reshape(-1,10,54)
        q=seq[:,-1]
        steady=(seq[:,:,6:9].abs().amax(-1)<1e-5)&((seq[:,:,9]-q[:,9:10]).abs()<.0005)
        count=steady.float().flip(1).cumprod(1).sum(1,keepdim=True)
        gate=((count-2.)/8.).clamp(0.,1.)
        # No weight labels, terrain ID, world position or perfect velocity in this branch.
        # Fall back to original policy for obvious imbalance.
        danger=(q[:,:2].norm(dim=1,keepdim=True)>.45)|(q[:,3:5].norm(dim=1,keepdim=True)>.34)
        gate=gate*(~danger).float()
        v=(seq[:,-2:,34:38].mean(1)*self.sign).mean(1,keepdim=True)*20.
        w=a[:,12:16]
        common=(w*self.sign).mean(1,keepdim=True)
        z=self.net(q.clamp(-5.,5.)).tanh()
        # No additive offset. Trainable damping cannot drive a stationary wheel group.
        gain=.35+.06*z[:,:1]
        diff=w-common*self.sign
        braked=(diff-gain*v*self.sign).clamp(-1.,1.)
        # Differentiate fixed-height lateral / yaw motions from stationary height transitions.
        dh=(q[:,9:10]-seq[:,-2,9:10]).abs()
        still=q[:,6:9].abs().amax(1,keepdim=True)<1.e-5
        lift=still & (dh>1.e-5)
        turn=(q[:,8:9].abs()>.1) & (dh<1.e-5)
        side=(q[:,7:8].abs()>.05) & (dh<1.e-5) & (~turn)
        ramp=((q[:,9:10]-.24)/.08).clamp(0.,1.)*(~danger).float()
        damp=(turn.float()*(.30+.12*z[:,1:2])+side.float()*(.05+.04*z[:,2:3])
              +lift.float()*(0.+.08*z[:,3:4]))
        legs=a[:,:12]-ramp*(damp*q[:,22:34]).clamp(-.05,.05)
        return torch.cat((legs,w+gate*(braked-w)),dim=1)

class StopPolicy(nn.Module):
    def __init__(self,base,head):
        super().__init__()
        self.base=base
        self.head=head
    def forward(self,h):
        return self.head(h,self.base(h))

class WheelGuard:
    def __init__(self,alg):
        p=alg.policy
        p.teacher_encoder.requires_grad_(False)
        p.actor.requires_grad_(False)
        p.std.requires_grad_(False)
        self.head=StopHead().to(p.std.device)
        self.a=alg
        alg.optimizer.add_param_group(dict(params=list(self.head.parameters()),lr=0.00010))
        raw_act=p.act
        raw_infer=p.act_inference
        # Sample and score the modified Gaussian, never change actions after PPO logs them.
        def act(obs,is_teacher,**kwargs):
            with torch.no_grad():
                frame=p.single_obs_normalizer(obs["single_obs"])
                if is_teacher:
                    z=p.teacher_encoder(p.critic_obs_normalizer(p.get_critic_obs(obs)))
                else:
                    z,_=p.student_moe_encoder(p.actor_obs_normalizer(p.get_actor_obs(obs)))
                a=p.actor(torch.cat((z,frame),dim=-1))
            mu=self.head(p.get_actor_obs(obs),a)
            p.distribution=torch.distributions.Normal(mu,p.std.expand_as(mu))
            return p.distribution.sample()
        def infer(obs):
            return self.head(p.get_actor_obs(obs),raw_infer(obs))
        p.act=act
        p.act_inference=infer
        print('v056 PPO: m3251 fixed actor + trainable StopHead, value function trainable, student LR zero',flush=True)
    def capture(self):
        assert all(g['lr']==0. for g in self.a.optimizer_stu_enc.param_groups)
        self.before=self.head.net[-1].weight.detach().clone()
    def fit(self,step):
        a=self.a
        change=(self.head.net[-1].weight.detach()-self.before).abs().amax()
        assert torch.isfinite(change) and change>0
        if step==1 or step%10==0:
            h=a.storage.observations['policy'].reshape(-1,10,54)
            steady=(h[:,:,6:9].abs().amax((1,2))<1e-5)&((h[:,:,9]-h[:,-1:,9]).abs().amax(1)<.0005)
            n=int(steady.sum().item())
            opt=a.optimizer.state[self.head.net[-1].weight]
            print('STOP_PPO',step,'steady_samples',n,'adam_step',int(opt['step'].item()),'update_max',float(change),'head_norm',self.head.net[-1].weight.detach().norm().item(),'lr',a.optimizer.param_groups[-1]['lr'],flush=True)
