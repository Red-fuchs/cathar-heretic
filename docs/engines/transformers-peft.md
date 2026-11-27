# transformers + PEFT - DOCUMENTED-NOT-TESTED

```
pip install transformers peft safetensors
python -m cathar_heretic export adapters/gemma-4-E4B/delta_o_proj_r4.npz out --format peft
```
```python
from transformers import AutoModelForMultimodalLM   # Gemma-4 per model card; text-only class unverified
from peft import PeftModel
m = AutoModelForMultimodalLM.from_pretrained("google/gemma-4-E4B-it")
m = PeftModel.from_pretrained(m, "out")
# dial: PEFT scaling = lora_alpha / r
for mod in m.modules():
    if hasattr(mod, "set_scale"): mod.set_scale("default", 0.5)
# or bake in:  m = m.merge_and_unload()
```
Keys are `base_model.model.model.language_model.layers.N.self_attn.o_proj.lora_{A,B}.weight`. If your class uses a different module prefix, pass `--prefix`.
Unverified: `layers_to_transform` may also match `o_proj` in vision/audio towers (zero-initialised, harmless but wasteful).
