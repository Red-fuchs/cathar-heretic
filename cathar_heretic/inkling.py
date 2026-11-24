"""Runtime dial for Inkling-2-Mini (mlx-lm) from the Atomic abliteration LoRA (GGUF, rank 1): o_proj, routed down_proj (per expert), input embedding.
y = base(x) + s*B(Ax); s=0 is the untouched original path."""
import struct,numpy as np,mlx.core as mx,mlx.nn as nn
S=[0.0]
def dial(v):S[0]=float(v)
def read_gguf(path):
    "-> {name: np.float32 array in numpy (reversed ggml) order}; F32 only"
    f=open(path,'rb').read();p=[4];assert f[:4]==b'GGUF'
    def u(c):
        v=struct.unpack_from('<'+c,f,p[0])[0];p[0]+=struct.calcsize(c);return v
    def st():n=u('Q');v=f[p[0]:p[0]+n].decode();p[0]+=n;return v
    def val(t):
        if t==8:return st()
        if t==9:
            et=u('I');n=u('Q');return [val(et) for _ in range(n)]
        return u({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}[t])
    u('I');nt=u('Q');nk=u('Q');kv={}
    for _ in range(nk):k=st();kv[k]=val(u('I'))
    ts=[]
    for _ in range(nt):
        n=st();d=[u('Q') for _ in range(u('I'))];t=u('I');o=u('Q');assert t==0,(n,t);ts.append((n,d[::-1],o))
    al=kv.get('general.alignment',32);base=(p[0]+al-1)//al*al
    out={n:np.frombuffer(f,'<f4',int(np.prod(sh)),base+o).reshape(sh) for n,sh,o in ts}
    return out,kv
class Dial(nn.Module):
    def __init__(s,base,A,B):super().__init__();s.base=base;s.A=A;s.B=B  # A [r,in], B [out,r]
    def __call__(s,x):
        y=s.base(x)
        return y if S[0]==0.0 else y+S[0]*((x@s.A.T.astype(x.dtype))@s.B.T.astype(x.dtype))
class ExpertDial(nn.Module):
    "wraps SwitchLinear; A [E,r,in], B [E,out,r]; adds the delta of the gathered experts per token"
    def __init__(s,base,A,B):super().__init__();s.base=base;s.A=A;s.B=B
    def __call__(s,x,idx,sorted_indices=False):
        y=s.base(x,idx,sorted_indices=sorted_indices)
        if S[0]==0.0:return y
        t=mx.einsum('...i,...ri->...r',x.squeeze(-2),s.A[idx].astype(x.dtype))
        d=mx.einsum('...r,...or->...o',t,s.B[idx].astype(x.dtype))
        return y+S[0]*d[...,None,:]
class EmbedDial(nn.Module):
    "A [vocab,r], B [hidden,r]: delta row = A[tok] @ B.T"
    def __init__(s,base,A,B):super().__init__();s.base=base;s.A=A;s.B=B
    def __call__(s,ids):
        y=s.base(ids)
        return y if S[0]==0.0 else y+S[0]*(s.A[ids].astype(y.dtype)@s.B.T.astype(y.dtype))
def install(model,lora,experts=True,embed=True,attn=True):
    "wrap slots in place; returns number of wrapped modules"
    w,kv=read_gguf(lora);assert kv.get('adapter.lora_alpha',1.0)==w['blk.0.attn_output.weight.lora_a'].shape[0],"scale alpha/r != 1"
    lm=model.model.language_model;n=0;g=lambda k:mx.array(w[k])
    for i,l in enumerate(lm.layers):
        if attn:l.self_attn.o_proj=Dial(l.self_attn.o_proj,g(f'blk.{i}.attn_output.weight.lora_a'),g(f'blk.{i}.attn_output.weight.lora_b'));n+=1
        if experts:l.mlp.experts.down_proj=ExpertDial(l.mlp.experts.down_proj,g(f'blk.{i}.ffn_down_exps.weight.lora_a'),g(f'blk.{i}.ffn_down_exps.weight.lora_b'));n+=1
    if embed:lm.embed_tokens=EmbedDial(lm.embed_tokens,g('token_embd.weight.lora_a'),g('token_embd.weight.lora_b'));n+=1
    return n
