# cathar-heretic

**Heretic on/off.** A Heretic abliteration of a model, stored as a tiny switchable low-rank delta (LoRA) that you dial from 0 (original) to 1 (Heretic). Ready-made adapter for **Gemma-4 E4B** (rank 4 on `o_proj`, 3.4 MB), export to PEFT and MLX layouts, pure Python (numpy + safetensors).

| Gemma-4 E4B, s | 0 | 0.5 | 1 |
|---|---|---|---|
| refusals / 100 (keyword heuristic) | 97 | 10 | 3 |
| German NLL | 5.033 | 5.030 | 5.035 |

Refusals = keyword heuristic on the first 40 tokens, one greedy run on 100 prompts, MLX 4-bit only; NLL on 30 German paragraphs. Small eval, E4B only, and it does not measure answer quality: see [docs/results.md](docs/results.md).

## Quickstart
```
pip install -e .
python -m cathar_heretic export adapters/gemma-4-E4B/delta_o_proj_r4.npz out --format both --scale 1.0
```
Or use the ready files in `adapters/gemma-4-E4B/{peft,mlx}`.

## Docs
[how it works](docs/how-it-works.md) | [results](docs/results.md) | [compatibility](docs/compat.md) | [licence notes](docs/LICENSE-NOTES.md) | [responsible use, regenerate, credits](docs/responsible-use.md)
Engines: [MLX](docs/engines/mlx.md) (tested) | [transformers+PEFT](docs/engines/transformers-peft.md) (not tested) | [llama.cpp](docs/engines/llama-cpp.md) (not tested) | [vLLM](docs/engines/vllm.md) (not tested) | [Ollama](docs/engines/ollama.md) (not supported) | [LM Studio](docs/engines/lm-studio.md) (not supported). CI only checks the exporter on synthetic tensors.

Code: MIT. Adapter files: Apache-2.0 (see NOTICE). This removes refusals of a model; read [responsible use](docs/responsible-use.md).

## Older prototype: Gemma 4 26B-A4B
`python -m cathar_heretic.extract ...` and `python -m cathar_heretic.export_peft ...` (macOS tested, other platforms untested).

## Inkling-2-Mini (mlx-lm PR #2086)
`cathar_heretic.inkling` loads a published rank-1 abliteration LoRA (GGUF, F32) and applies it as a live dial on an mlx-lm Inkling-2-Mini model: `o_proj` (24 layers), the routed experts' `down_proj` (per-expert rank-1, added before the routing-weight combine) and the input embedding. No requantization, quantized weights stay untouched.
```
from cathar_heretic import inkling as I
I.install(model, "Inkling-2-Mini-Uncensored-LoRA.gguf"); I.dial(1.0)   # dial(0) = exact original path
```
Checked on 48 reasoning tasks (44/48 at s = 0, 0.5 and 1.0) and German prompts; costs about 9 % prefill, ~0 decode. Unit tests: `PYTHONPATH=. python tests/test_inkling.py`.
