# Compatibility

TESTED = run by the author. DOCUMENTED-NOT-TESTED = commands follow upstream docs, never run here. NOT SUPPORTED = no known path.

| Engine | macOS | Linux | Windows | Status | Who tested |
|---|---|---|---|---|---|
| mlx-vlm (adapter via LoRA wrapper) | yes | n/a | n/a | TESTED (examples/e4b_verify_mlx.py logic, Apple Silicon) | author |
| transformers + PEFT | - | - | - | DOCUMENTED-NOT-TESTED (tiny-random smoke test is skipped: no env had peft with Gemma-4) | nobody |
| llama.cpp (GGUF LoRA) | - | - | - | DOCUMENTED-NOT-TESTED | nobody |
| vLLM | n/a | - | n/a | DOCUMENTED-NOT-TESTED, no runtime dial | nobody |
| Ollama | - | - | - | NOT SUPPORTED (no verified Gemma-4 LoRA path) | nobody |
| LM Studio | - | - | - | NOT SUPPORTED / unverified | nobody |

Exporter (`cathar_heretic.export`): unit-tested with synthetic tensors of the real shapes (pytest, 8 pass / 1 skip on macOS). The GitHub Actions workflow ran the exporter unit tests on ubuntu, windows and macos with Python 3.10, 3.11 and 3.12 (9 jobs, all green). This covers only the exporter's file handling and tensor layout, not loading the adapter in a Windows or Linux inference engine.
Exporter output matches the byte content of the previously verified MLX adapter.
