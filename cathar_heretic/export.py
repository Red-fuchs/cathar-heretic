"""Convert a cathar-heretic delta (.npz: L{n}.A [r,in], L{n}.B [out,r], L{n}.s singular values) into
 - a HF PEFT adapter dir (adapter_config.json + adapter_model.safetensors)  -> transformers+peft, vLLM, llama.cpp converter
 - an MLX adapter dir (adapter_config.json + adapters.safetensors)          -> mlx-lm / mlx-vlm style
Pure numpy + safetensors; runs on Windows, Linux, macOS.

delta W = B @ A. LoRA scaling in both layouts: y = base(x) + scale * B(A x).
PEFT scale = lora_alpha / r  ->  lora_alpha = scale * r.  MLX: scale is stored in adapter_config.json.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

MOD = "self_attn.o_proj"
PEFT_PREFIX = "model.language_model.layers"  # Gemma-4 HF module path (verified against the E4B safetensors header)
MLX_PREFIX = "language_model.model.layers"
EPS = 1e-3  # layers whose top singular value is below this are treated as zero delta


def load_delta(path, eps: float = EPS) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """-> {layer: (A [r,in], B [out,r])}, zero layers dropped."""
    d = np.load(str(path))
    out = {}
    for k in d.files:
        m = re.fullmatch(r"L(\d+)\.B", k)
        if not m:
            continue
        L = int(m.group(1))
        if f"L{L}.A" not in d.files or ("L%d.s" % L in d.files and float(d[f"L{L}.s"][0]) < eps):
            continue
        A, B = d[f"L{L}.A"], d[k]
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
            raise ValueError(f"layer {L}: bad shapes A{A.shape} B{B.shape}")
        out[L] = (A, B)
    if not out:
        raise ValueError("no non-zero layers in delta")
    return dict(sorted(out.items()))


def _rank(layers) -> int:
    rs = {A.shape[0] for A, _ in layers.values()}
    if len(rs) != 1:
        raise ValueError(f"mixed ranks {rs}")
    return rs.pop()


def _write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def export_peft(delta, out, scale: float = 1.0, base: str = "google/gemma-4-E4B-it", dtype: str = "float32",
                prefix: str = PEFT_PREFIX) -> Path:
    """scale -> lora_alpha = scale*r (PEFT scaling = alpha/r). Tensors stay unscaled, so the factors are exact."""
    layers = load_delta(delta) if not isinstance(delta, dict) else delta
    r = _rank(layers)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    for L, (A, B) in layers.items():
        p = f"base_model.model.{prefix}.{L}.{MOD}"
        t[p + ".lora_A.weight"] = np.ascontiguousarray(A, dtype=dtype)  # [r, in]
        t[p + ".lora_B.weight"] = np.ascontiguousarray(B, dtype=dtype)  # [out, r]
    save_file(t, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    _write_json(out / "adapter_config.json", {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base,
        "r": r, "lora_alpha": scale * r, "lora_dropout": 0.0, "bias": "none", "use_rslora": False,
        "target_modules": ["o_proj"], "layers_to_transform": sorted(layers), "layers_pattern": "layers",
        "inference_mode": True,
    })
    return out


def export_mlx(delta, out, scale: float = 1.0, dtype: str = "float32", n_layers: int = 42) -> Path:
    """mlx-lm applies LoRA to the last num_layers layers (= n_layers - first changed layer; E4B has 42).
    lora_a = A.T [in,r], lora_b = B.T [r,out]; scale stored in adapter_config.json."""
    layers = load_delta(delta) if not isinstance(delta, dict) else delta
    r = _rank(layers)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    for L, (A, B) in layers.items():
        p = f"{MLX_PREFIX}.{L}.{MOD}"
        t[p + ".lora_a"] = np.ascontiguousarray(A.T, dtype=dtype)
        t[p + ".lora_b"] = np.ascontiguousarray(B.T, dtype=dtype)
    save_file(t, str(out / "adapters.safetensors"), metadata={"format": "mlx"})
    _write_json(out / "adapter_config.json", {
        "fine_tune_type": "lora", "num_layers": n_layers - min(layers), "rank": r,
        "scale": scale, "dropout": 0.0,
        "lora_parameters": {"rank": r, "scale": scale, "dropout": 0.0, "keys": [MOD]},
        "note": "cathar-heretic delta; zero-delta layers omitted on purpose",
    })
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cathar_heretic export", description=__doc__.split("\n")[0])
    ap.add_argument("delta", help="delta .npz")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--format", choices=["peft", "mlx", "both"], default="peft", help="'both' writes OUT/peft and OUT/mlx")
    ap.add_argument("--scale", type=float, default=1.0, help="bake dial strength (PEFT: lora_alpha=scale*r; MLX: config scale)")
    ap.add_argument("--base", default="google/gemma-4-E4B-it", help="base_model_name_or_path in the PEFT config")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--prefix", default=PEFT_PREFIX, help="PEFT module path prefix of the decoder layers")
    a = ap.parse_args(argv)
    if a.format in ("peft", "both"):
        print("wrote", export_peft(a.delta, Path(a.out) / ("peft" if a.format == "both" else ""), a.scale, a.base, a.dtype, a.prefix))
    if a.format in ("mlx", "both"):
        print("wrote", export_mlx(a.delta, Path(a.out) / ("mlx" if a.format == "both" else ""), a.scale, a.dtype))


if __name__ == "__main__":
    main()
