"""Runtime LoRA dial for mlx-vlm models: y = W x + s * B (A x), switchable without touching (quantized) weights."""
import glob,re,numpy as np,mlx.core as mx,mlx.nn as nn
S=[0.0]  # the dial: 0 = off (original model), 1 = Heretic on
def dial(v):S[0]=float(v)
class Dial(nn.Module):
    def __init__(s,base,B,A):super().__init__();s.base=base;s.B=B;s.A=A
    def __call__(s,x):
        y=s.base(x)
        return y if S[0]==0.0 else y+S[0]*((x@s.A.T.astype(x.dtype))@s.B.T.astype(x.dtype))
SLOTS={"self_attn.o_proj.weight":lambda l:(l.self_attn,"o_proj"),"mlp.down_proj.weight":lambda l:(l.mlp,"down_proj")}
def install(model,delta_dir="delta",eps=1e-3):
    layers=model.language_model.model.layers;n=0
    for f in sorted(glob.glob(f"{delta_dir}/L*.npz")):
        L=int(re.search(r"L(\d+)",f).group(1));d=np.load(f)
        for k,get in SLOTS.items():
            if k+".B" not in d or float(d[k+".s"][0])<eps:continue
            par,name=get(layers[L]);setattr(par,name,Dial(getattr(par,name),mx.array(d[k+".B"]),mx.array(d[k+".A"])));n+=1
    return n
