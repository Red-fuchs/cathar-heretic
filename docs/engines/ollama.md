# Ollama - NOT SUPPORTED (as far as verified)

Current Modelfile docs show no `ADAPTER` entry (checked 2026-11-27; the parser may still accept it - unverified). Open upstream PRs for PEFT adapters exist. No verified Gemma-4 LoRA path and no scale dial. Workaround: use llama.cpp, or merge via PEFT and convert the merged model yourself (untested).
