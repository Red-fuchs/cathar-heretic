# MLX (macOS, Apple Silicon) - TESTED

```
pip install -e .[mlx]
python -m cathar_heretic export adapters/gemma-4-E4B/delta_o_proj_r4.npz out --format mlx
```
Layout: `adapters.safetensors` with keys `language_model.model.layers.N.self_attn.o_proj.lora_{a,b}` (a `[in,4]`, b `[4,out]`), `adapter_config.json` with `scale`.

- `mlx_lm.load` fails on some E4B checkpoints (extra k_proj/v_proj weights of KV-shared layers). Use `mlx_vlm.load`.
- Wrap each listed `o_proj` as `y = base(x) + scale * ((x @ lora_a) @ lora_b)` and set `scale` per request for the dial. See `examples/e4b_verify_mlx.py`.
- Use a chat template with thinking off (`enable_thinking=False`).
