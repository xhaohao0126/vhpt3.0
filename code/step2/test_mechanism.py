import torch
from mechanism import anchor, bands, replace_low, train


def test_exchange():
    g = torch.Generator().manual_seed(19)
    m,a = torch.randn(2,3,200,100,generator=g,dtype=torch.float64)
    z = replace_low(m,a,16)
    fft = lambda x: torch.fft.rfft(x,dim=1)
    torch.testing.assert_close(fft(z)[:,:17],fft(a)[:,:17])
    torch.testing.assert_close(fft(z)[:,17:],fft(m)[:,17:])
    torch.testing.assert_close(z+replace_low(a,m,16),m+a)
    torch.testing.assert_close(bands(z).sum(1),z.square().mean((1,2)))


def test_dc_invariance():
    x = torch.randn(2,1,200,100,generator=torch.Generator().manual_seed(43),dtype=torch.float64)
    op = train.DifferentiableFBP(normalize_output=False).double()
    torch.testing.assert_close(op(x),op(x+x.mean(2,keepdim=True)),atol=1e-10,rtol=1e-10)


def test_spectral_action():
    class Operator:
        p = torch.tensor([[0.,.8,0.],[.3,0.,0.],[0.,0.,0.]])
        def adj(self,x):
            return x @ self.p
        def forward(self,x):
            return x @ self.p.T

    m = torch.tensor([[2.,-3.,4.]])
    a = torch.tensor([[-1.,2.,3.]])
    z = anchor(Operator(),m,a,16)
    expected = a+(m-a)*torch.tensor([1-.8**2,1-.3**2,1.])**16
    torch.testing.assert_close(z,expected)
