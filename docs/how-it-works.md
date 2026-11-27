# How it works

1. Heretic (abliteration) edits a few weight matrices of a model. For Gemma-4 E4B, the llmfan46 release changes only `self_attn.o_proj`, in layers 18, 19 and 21-35 (17 matrices; layers 0-17, 20, 36-41 are identical to the original).
2. `delta = W_heretic - W_original` per matrix. A truncated SVD keeps rank 4. The top singular value alone holds 94-98 % of the energy.
3. `delta = B @ A` with A `[4, in]`, B `[out, 4]`. In-dim is 2048 (sliding layers) or 4096 (full-attention layers 23, 29, 35); out-dim is 2560.
4. At run time `y = W x + s * B (A x)`. `s = 0` is the original model, `s = 1` is Heretic. Because the base weights are untouched, quantized base models keep working.

`cathar_heretic.export` writes the delta as a standard LoRA (PEFT or MLX layout). Scale semantics: PEFT scaling is `lora_alpha / r`, so `--scale S` writes `lora_alpha = S * r`; the tensors are never rescaled. MLX stores `scale` in `adapter_config.json`.

Files: `adapters/gemma-4-E4B/{peft,mlx}` (scale 1), `delta_o_proj_r4.npz` (source delta).
