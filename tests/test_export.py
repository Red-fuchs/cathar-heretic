import json
from pathlib import Path
import numpy as np
import pytest
from safetensors.numpy import load_file
from safetensors import safe_open
from cathar_heretic import export as ex

SHAPES = json.loads((Path(__file__).parent / "fixtures" / "gemma4_e4b_o_proj_shapes.json").read_text())
CHANGED = [18, 19] + list(range(21, 36))  # E4B delta layers


@pytest.fixture(scope="module")
def npz(tmp_path_factory):
    rng = np.random.default_rng(0)
    d = {}
    for L in range(42):
        out, inn = SHAPES[f"model.language_model.layers.{L}.self_attn.o_proj.weight"]
        on = L in CHANGED
        d[f"L{L}.A"] = rng.standard_normal((4, inn)).astype("float32") * on
        d[f"L{L}.B"] = rng.standard_normal((out, 4)).astype("float32") * on
        d[f"L{L}.s"] = np.array([2.0 if on else 0.0] + [0.1] * 7, dtype="float32")
    p = tmp_path_factory.mktemp("d") / "delta.npz"
    np.savez(p, **d)
    return p, d


def test_peft_keys_shapes_roundtrip(npz, tmp_path):
    p, d = npz
    ex.export_peft(p, tmp_path)
    t = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert len(t) == 2 * len(CHANGED)
    for L in CHANGED:
        base = f"base_model.model.model.language_model.layers.{L}.self_attn.o_proj"
        assert f"model.language_model.layers.{L}.self_attn.o_proj.weight" in SHAPES
        out, inn = SHAPES[f"model.language_model.layers.{L}.self_attn.o_proj.weight"]
        A, B = t[base + ".lora_A.weight"], t[base + ".lora_B.weight"]
        assert A.shape == (4, inn) and B.shape == (out, 4)
        np.testing.assert_array_equal(B @ A, d[f"L{L}.B"] @ d[f"L{L}.A"])
    assert 23 in CHANGED and SHAPES["model.language_model.layers.23.self_attn.o_proj.weight"][1] == 4096


@pytest.mark.parametrize("scale", [1.0, 0.5, 2.0])
def test_peft_scale_semantics(npz, tmp_path, scale):
    ex.export_peft(npz[0], tmp_path, scale=scale)
    c = json.loads((tmp_path / "adapter_config.json").read_text())
    assert c["r"] == 4 and c["lora_alpha"] / c["r"] == scale  # PEFT scaling = alpha/r
    assert c["target_modules"] == ["o_proj"] and c["layers_to_transform"] == CHANGED
    assert c["peft_type"] == "LORA" and not c["use_rslora"]


def test_mlx_layout(npz, tmp_path):
    p, d = npz
    ex.export_mlx(p, tmp_path, scale=0.5)
    t = load_file(str(tmp_path / "adapters.safetensors"))
    with safe_open(str(tmp_path / "adapters.safetensors"), "np") as f:
        assert f.metadata() == {"format": "mlx"}
    c = json.loads((tmp_path / "adapter_config.json").read_text())
    assert c["scale"] == 0.5 and c["lora_parameters"]["scale"] == 0.5 and c["num_layers"] == 42 - 18
    for L in CHANGED:
        k = f"language_model.model.layers.{L}.self_attn.o_proj"
        a, b = t[k + ".lora_a"], t[k + ".lora_b"]
        assert a.shape == (d[f"L{L}.A"].shape[1], 4) and b.shape == (4, d[f"L{L}.B"].shape[0])
        np.testing.assert_array_equal(a @ b, (d[f"L{L}.B"] @ d[f"L{L}.A"]).T)  # y = (x@a)@b


def test_zero_layers_dropped(npz):
    assert sorted(ex.load_delta(npz[0])) == CHANGED


def test_cli_both(npz, tmp_path):
    ex.main([str(npz[0]), str(tmp_path), "--format", "both", "--scale", "0.7"])
    assert (tmp_path / "peft" / "adapter_model.safetensors").exists()
    assert (tmp_path / "mlx" / "adapters.safetensors").exists()
    assert json.loads((tmp_path / "peft" / "adapter_config.json").read_text())["lora_alpha"] == pytest.approx(2.8)


def test_bad_delta(tmp_path):
    p = tmp_path / "z.npz"
    np.savez(p, **{"L0.A": np.zeros((4, 8), "float32"), "L0.B": np.zeros((8, 4), "float32"), "L0.s": np.zeros(8, "float32")})
    with pytest.raises(ValueError):
        ex.load_delta(p)


def test_peft_smoke_real_adapter():
    """Load the exported adapter with peft on a tiny random Gemma-4 (CPU). Needs peft+transformers with Gemma-4."""
    pytest.importorskip("peft")
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Gemma4TextConfig"):
        pytest.skip("transformers without Gemma-4 support")
    pytest.skip("tiny-random Gemma-4 smoke not implemented: no local peft+transformers environment was available")
