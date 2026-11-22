"""Extract the Heretic weight delta (heretic model - original) as low-rank factors, tensor by tensor via HTTP range requests."""
import json,re,sys,os,numpy as np
from . import hf
def index(repo):
    import urllib.request
    with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json",timeout=60) as r:return json.load(r)["weight_map"]
def main(orig,heretic,out="delta",rank=3,mods=("self_attn.o_proj.weight","mlp.down_proj.weight")):
    wo,wb=index(orig),index(heretic);H={}
    def hdr(r,s):
        if (r,s) not in H:H[(r,s)]=hf.header(r,s)
        return H[(r,s)]
    Ls=sorted({int(m.group(1)) for k in wo if (m:=re.match(r"model\.language_model\.layers\.(\d+)\.",k))});os.makedirs(out,exist_ok=True)
    for L in Ls:
        p=f"model.language_model.layers.{L}.";o={}
        for k in mods:
            n=p+k
            if n not in wo:continue
            mo,ro=hf.get(orig,wo[n],hdr(orig,wo[n]),n);_,rb=hf.get(heretic,wb[n],hdr(heretic,wb[n]),n)
            d=(hf.bf16(rb)-hf.bf16(ro)).reshape(mo["shape"]);U,s,Vt=np.linalg.svd(d,full_matrices=False)
            o[k+".B"]=(U[:,:rank]*s[:rank]).astype("float32");o[k+".A"]=Vt[:rank].astype("float32");o[k+".s"]=s[:8]
        np.savez(f"{out}/L{L:02d}.npz",**o);print("layer",L,flush=True)
if __name__=="__main__":main(*sys.argv[1:3],*(sys.argv[3:4] or []))
