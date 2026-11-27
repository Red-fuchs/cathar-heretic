# Responsible use

This delta removes refusals from a model. That is dual-use: it enables uncensored creative and research work and also harmful output. You are responsible for what you generate and deploy. Check local law, platform terms and the Apache-2.0 / Gemma terms. Do not expose an un-refusing model to the public or to minors. No safety guarantee is made, and the refusal numbers here are a heuristic, not a safety evaluation.

## Regenerate the delta yourself
```
pip install -e .
python examples/e4b_extract.py delta.npz --rank 4      # downloads ~1 GB of o_proj tensors via range requests
python -m cathar_heretic export delta.npz out --format both
```

## Credits
- Heretic by p-e-w: https://github.com/p-e-w/heretic (method; no code copied)
- Heretic E4B release: https://huggingface.co/llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic
- Gemma 4 by Google DeepMind: https://huggingface.co/google/gemma-4-E4B-it
- BinxNet's 26B-A4B Heretic release was used for the first (26B) prototype in this repo's history: https://huggingface.co/BinxNet/gemma-4-26B-A4B-it-heretic
- mlx-vlm: https://github.com/Blaizzy/mlx-vlm
Not affiliated with any of them.
