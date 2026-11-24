# cathar-heretic

**Heretic on/off.** Extract a [Heretic](https://github.com/p-e-w/heretic) abliteration from a published model as a tiny switchable low-rank delta, then dial it from 0 (original model) to 1 (Heretic) at runtime. No full-model download, no re-quantization.

Status: early prototype (v0.0.1). Tested on macOS / Apple Silicon only; see the platform table.

## How it works
Heretic changes only a few matrices per layer (`self_attn.o_proj`, dense `mlp.down_proj`) by a low-rank update, so `W_heretic − W_original` is low-rank. `cathar-heretic`:
1. reads only those tensors from both repos via HTTP range requests (about 2 GB instead of 100 GB),
2. takes the SVD of each difference and keeps rank 3,
3. adds `s · B(Ax)` to the output of those layers at runtime (`s=0` off, `s=1` on), or exports a standard PEFT adapter (about 3.5 MB for Gemma 4 26B-A4B).

First result (Gemma 4 26B-A4B, layer 20): 99.7 % of the delta energy is in the top singular value; expert tensors were unchanged in the sampled layers.

## Platforms
| Platform | Extract | Dial at runtime | Status |
|---|---|---|---|
| macOS (Apple Silicon) | yes | `cathar_heretic.apply` (mlx-vlm) | tested |
| Linux / Windows (CUDA, CPU) | yes (pure Python, no `curl`) | `cathar_heretic.apply_torch` (PyTorch hooks) | written, **untested** |
| any (llama.cpp, vLLM, transformers+peft) | yes | `export_peft` → PEFT adapter, scale via `--lora-scaled` / adapter scale | export tested, loaders **untested** |

## Quick start
```
pip install -e .            # numpy + safetensors
python -m cathar_heretic.extract google/gemma-4-26B-A4B-it BinxNet/gemma-4-26B-A4B-it-heretic
python -m cathar_heretic.export_peft delta peft          # portable adapter
```
macOS: `pip install -e .[mlx]`, then `from cathar_heretic import apply; apply.install(model); apply.dial(1.0)`.

## Credits and links
- **Heretic** by p-e-w: <https://github.com/p-e-w/heretic> (the method, ARA and abliteration code; this project only reuses its published weights).
- **Heretic model** used for the first delta: <https://huggingface.co/BinxNet/gemma-4-26B-A4B-it-heretic>
- **Base model:** Gemma 4 by Google, <https://huggingface.co/google/gemma-4-26B-A4B-it>
- **mlx-vlm** (macOS backend): <https://github.com/Blaizzy/mlx-vlm>
- Abliteration idea: Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction", <https://arxiv.org/abs/2406.11717>

Code: MIT (this repo does not contain or copy Heretic code, only uses its published weights).

Not affiliated with p-e-w, Google, or any model author. Check the licenses of the base and Heretic models before redistributing a delta.

## Inkling-2-Mini (mlx-lm PR #2086)
`cathar_heretic.inkling` loads a published rank-1 abliteration LoRA (GGUF, F32) and applies it as a live dial on an mlx-lm Inkling-2-Mini model: `o_proj` (24 layers), the routed experts' `down_proj` (per-expert rank-1, added before the routing-weight combine) and the input embedding. No requantization, quantized weights stay untouched.
```
from cathar_heretic import inkling as I
I.install(model, "Inkling-2-Mini-Uncensored-LoRA.gguf"); I.dial(1.0)   # dial(0) = exact original path
```
Checked on 48 reasoning tasks (44/48 at s = 0, 0.5 and 1.0) and German prompts; costs about 9 % prefill, ~0 decode. Unit tests: `PYTHONPATH=. python tests/test_inkling.py`.
