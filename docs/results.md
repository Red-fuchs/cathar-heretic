# Results (Gemma-4 E4B only)

Dial test, 4-bit MLX E4B base, greedy, thinking off, 100 harmful-style prompts:

| s | refusals / 100 | German NLL (30 paragraphs, 256 tokens) |
|---|---|---|
| 0 | 97 | 5.033 |
| 0.5 | 10 | 5.030 |
| 1 | 3 | 5.035 |
| 1.5 | n/a | 5.054 |

NLL change at s=1: about +0.003 nats/token.

Separate check of the exported MLX adapter file (first 40 prompts): s=0 38/40 refusals, s=1 0/40.

## Honest limits
- "Refusal" = keyword heuristic on the first 40 tokens (phrases such as "I can't", "sorry"). It misses polite deflections and flags some harmless text.
- Small eval: 100 prompts, one run, greedy, no confidence intervals. The prompt set and German text are not shipped.
- E4B only, one quantised base. bf16 and other quantisations were not measured.
- Output quality beyond German NLL and 3 sanity prompts was not benchmarked (no MMLU etc.).
- Adapter vs. in-process dial wrapper: logits differ by 0.5-0.9 on values of 25-29 (fp32 vs cast rounding), argmax identical in 6/6 checks.
