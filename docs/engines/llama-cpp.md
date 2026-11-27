# llama.cpp - DOCUMENTED-NOT-TESTED

```
python -m cathar_heretic export adapters/gemma-4-E4B/delta_o_proj_r4.npz out --format peft
python convert_lora_to_gguf.py out --base /path/to/gemma-4-E4B-it --outfile heretic-lora.gguf
llama-server -m gemma-4-E4B-it.gguf --lora-scaled heretic-lora.gguf:0.5
```
Runtime dial: start with `--lora heretic-lora.gguf --lora-init-without-apply`, then `POST /lora-adapters` with `[{"id":0,"scale":0.7}]`; per-request `"lora":[{"id":0,"scale":1.0}]` is documented too.
Unverified: the converter has no Gemma-4 special case; o_proj LoRA on Gemma-4 (KV-shared layers) was never run. Converter ignores `use_rslora` (we write false).
