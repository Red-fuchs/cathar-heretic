# vLLM - DOCUMENTED-NOT-TESTED

Gemma4ForCausalLM is marked LoRA-capable in vLLM source. No per-request scale is documented, so bake the strength:
```
python -m cathar_heretic export adapters/gemma-4-E4B/delta_o_proj_r4.npz out --format peft --scale 1.0
vllm serve google/gemma-4-E4B-it --enable-lora --max-lora-rank 4 --lora-modules heretic=out
```
Different strength = export another directory with `--scale 0.5` (writes `lora_alpha = 0.5 * 4`) and register it as a second module. Linux/CUDA only in practice.
