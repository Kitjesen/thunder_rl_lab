import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'lab/source/thunder_lab3/training'))
from wheel_guard import StopHead
torch.manual_seed(104)
net=StopHead()
h=torch.zeros(11,10,54)
h[:,:,5]=-1.
h[:,:,9]=.32
h[:,-1,22:34]=.05
h[0,-1,6]=1.
h[1,-1,9]=.34
h[2,-1,0]=.5
h[3,-1,3]=.4
h[4,-2:,34:38]=net.sign*.01
h[5,-1,7]=.4
h[6,-1,8]=.8
h[7,:,9]=.12
h[7,-1,8]=.8
h[8,-1,3]=.4
h[8,-1,7]=.4
h[9,-1,9]=.36
h[9,-1,6]=.6
a=torch.randn(11,16)*.15
a[4,12:]=net.sign*.8
a[10,12:]=net.sign*.5
for b in [0.,-2.,2.]:
    with torch.no_grad():net.net[-1].bias.fill_(b)
    z=net(h,a)
    idx=[0,2,3,7,8,9]
    assert torch.equal(z[idx],a[idx])
    assert torch.allclose(z[10,12:],torch.zeros(4),atol=1e-6)
    assert torch.equal(z[[1,5,6],12:],a[[1,5,6],12:])
    assert torch.equal(z[[4,10],:12],a[[4,10],:12])
    assert (z[:,:12]-a[:,:12]).abs().max()<.050001
    if b==0:
        assert torch.allclose(z[4,12:],-net.sign[0]*.07,atol=1e-6)
        (z[4,12]+z[[1,5,6],0].sum()).backward()
        assert (net.net[-1].weight.grad.abs().sum(1)>0).all()
print('PASS unchanged straight, low, danger, no additive brake drive, four gradients and limits')
