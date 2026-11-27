"""Regenerate the Gemma-4-E4B delta: heretic o_proj minus original o_proj, SVD, keep rank R.
Reads only the o_proj tensors via HTTP range requests (~1 GB total). Needs: pip install -e .
usage: python examples/e4b_extract.py OUT.npz [--rank 4]"""
import argparse, re
import numpy as np
from cathar_heretic import hf

ORIG, HERETIC, F = "google/gemma-4-E4B-it", "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic", "model.safetensors"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--rank", type=int, default=4); a = ap.parse_args()
ho, hh = hf.header(ORIG, F), hf.header(HERETIC, F)
ks = sorted([k for k in ho[1] if k.endswith("self_attn.o_proj.weight") and "language_model" in k],
            key=lambda k: int(re.search(r"layers\.(\d+)", k).group(1)))
out = {}
for k in ks:
    L = int(re.search(r"layers\.(\d+)", k).group(1))
    m, x = hf.get(ORIG, F, ho, k); _, y = hf.get(HERETIC, F, hh, k)
    d = (hf.bf16(y) - hf.bf16(x)).reshape(m["shape"])
    U, s, Vt = np.linalg.svd(d, full_matrices=False)
    out[f"L{L}.B"] = (U[:, :a.rank] * s[:a.rank]).astype("float32")
    out[f"L{L}.A"] = Vt[:a.rank].astype("float32")
    out[f"L{L}.s"] = s[:8]
    print(L, np.round(s[:4], 4), "rank-1 energy", round(float(s[0] ** 2 / (s ** 2).sum()), 3), flush=True)
np.savez(a.out, **out)
