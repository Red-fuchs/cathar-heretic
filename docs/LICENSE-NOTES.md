# Licence notes

Checked 2026-11-27 via the Hugging Face API and model-card README (raw).

| Item | Licence per model card | Evidence |
|---|---|---|
| google/gemma-4-E4B-it (base) | apache-2.0 | card YAML `license: apache-2.0`, `license_link: https://ai.google.dev/gemma/docs/gemma_4_license`; card body "License: Apache 2.0" |
| llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic (source) | apache-2.0 | same YAML and link; no LICENSE file in the repo (HTTP 404); no extra terms in the card |
| p-e-w/heretic (method/tool) | not redistributed here | this repo contains no Heretic code |
| this repo | MIT (code) | LICENSE |

## Decision: the 3.4 MB adapter MAY be tracked
- The delta is a numerical difference of two Apache-2.0 weight sets, truncated to rank 4. Apache-2.0 permits redistribution of derivative works if the licence text and attribution are kept.
- Shipped under `adapters/gemma-4-E4B/` with attribution (credits in README). The adapter files fall under Apache-2.0, not MIT; see `adapters/gemma-4-E4B/NOTICE`.
- Regenerate-yourself scripts are also provided (`examples/e4b_extract.py`).

## Caveats
- Only the HF metadata and card text were checked, not a legal review. The Gemma 4 licence page body was read in an earlier session (Apache 2.0 text); it was not re-read now.
- Gemma 4 26B-A4B licence line was not checked (unverified); no 26B adapter is shipped.
- Whether a rank-4 difference is a copyrightable derivative is legally untested; the conservative path (attribution plus Apache-2.0 notice) is followed.
- Abliterating a model removes refusals; local law and platform rules on the generated content still apply to the user.
