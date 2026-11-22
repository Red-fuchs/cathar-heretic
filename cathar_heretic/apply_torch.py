"""PyTorch backend (Linux/Windows/macOS, CUDA/CPU/MPS): same dial via forward hooks, no PEFT needed."""
import glob,re,numpy as np,torch
S=[0.0]
def dial(v):S[0]=float(v)
def install(model,delta_dir="delta",eps=1e-3):
    layers=model.model.language_model.layers;n=0
    for f in sorted(glob.glob(f"{delta_dir}/L*.npz")):
        L=int(re.search(r"L(\d+)",f).group(1));d=np.load(f)
        for k,get in (("self_attn.o_proj.weight",lambda l:l.self_attn.o_proj),("mlp.down_proj.weight",lambda l:l.mlp.down_proj)):
            if k+".B" not in d or float(d[k+".s"][0])<eps:continue
            mod=get(layers[L]);dev=next(mod.parameters()).device
            B=torch.tensor(d[k+".B"],device=dev);A=torch.tensor(d[k+".A"],device=dev)
            def hook(m,inp,out,A=A,B=B):
                if S[0]==0.0:return out
                x=inp[0];return out+S[0]*((x@A.T.to(x.dtype))@B.T.to(x.dtype))
            mod.register_forward_hook(hook);n+=1
    return n
