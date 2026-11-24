import numpy as np,mlx.core as mx,mlx.nn as nn
from cathar_heretic import inkling as I
r=np.random.default_rng(0);f=lambda *s:mx.array(r.standard_normal(s).astype('f4'))
class Sw(nn.Module):  # dense stand-in for SwitchLinear: x [..,k,1,in], idx [..,k]
    def __init__(s,W):super().__init__();s.W=W
    def __call__(s,x,idx,sorted_indices=False):return mx.einsum('...i,...oi->...o',x.squeeze(-2),s.W[idx])[...,None,:]
def close(a,b):assert float(mx.abs(a-b).max())<1e-3,float(mx.abs(a-b).max())
def test_dial():
    W,A,B,x=f(6,5),f(2,5),f(6,2),f(3,5);l=nn.Linear(5,6,bias=False);l.weight=W;d=I.Dial(l,A,B)
    I.dial(0);assert mx.array_equal(d(x),l(x))
    I.dial(.7);close(d(x),x@(W+.7*B@A).T);I.dial(0)
def test_expert():
    E,k,i,o=4,2,5,6;W,A,B=f(E,o,i),f(E,1,i),f(E,o,1);x=f(3,k,1,i);idx=mx.array(r.integers(0,E,(3,k)));b=Sw(W);d=I.ExpertDial(b,A,B)
    I.dial(0);assert mx.array_equal(d(x,idx),b(x,idx))
    I.dial(.5);close(d(x,idx),Sw(W+.5*B@A)(x,idx));I.dial(0)
def test_embed():
    e=nn.Embedding(9,4);A,B=f(9,1),f(4,1);d=I.EmbedDial(e,A,B);ids=mx.array([[1,3,3,8]])
    I.dial(0);assert mx.array_equal(d(ids),e(ids))
    I.dial(1.);close(d(ids),(e.weight+A@B.T)[ids]);I.dial(0)
