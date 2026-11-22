"""Portable (no curl) HTTP range reads of safetensors tensors on Hugging Face."""
import json,struct,time,urllib.request,numpy as np
RATE=4_000_000  # bytes/s cap, be polite to the user's link
def rng(repo,shard,a,b):
    req=urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{shard}",headers={"Range":f"bytes={a}-{b}","User-Agent":"cathar-heretic"})
    out=bytearray()
    with urllib.request.urlopen(req,timeout=120) as r:
        while (c:=r.read(1<<20)):
            out+=c;time.sleep(len(c)/RATE)
    return bytes(out)
def header(repo,shard):
    n=struct.unpack("<Q",rng(repo,shard,0,7))[0]
    return n+8,json.loads(rng(repo,shard,8,8+n-1))
def get(repo,shard,hdr,name,limit=None):
    off,h=hdr;m=h[name];a,b=m["data_offsets"]
    if limit:b=min(b,a+limit)
    return m,rng(repo,shard,off+a,off+b-1)
def bf16(raw):return (np.frombuffer(raw,dtype=np.uint16).astype(np.uint32)<<16).view(np.float32)
