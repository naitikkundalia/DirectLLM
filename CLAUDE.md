# DirectLLM

Own engine, inspired by llm.asm (pure x86-64 NASM LLM inference, Qwen3-0.6B), running Qwen3.8-27B, CPU first, GPU + RAM a later stage (was Qwen3.6-27B; same architecture).
**Read PLAN.md first** — it has the milestones, status and rules. Do not re-research facts below.

## Architecture facts (verified from HF config.json)
`qwen3_5` hybrid — identical for Qwen3.5-0.8B (dev target) and Qwen3.6/3.8-27B (final target: 3.8):
- Layer pattern: 3 × linear_attention (Gated DeltaNet), then 1 × full_attention, repeated
- Full attention: GQA, head_dim 256, attn_output_gate (sigmoid, per head q_proj = [query|gate]), partial_rotary_factor 0.25, rope_theta 1e7
  (mRoPE sections 11/11/10 collapse to plain RoPE for text-only)
- Linear attention: conv kernel 4, key/value head_dim 128; SSM state fp32
- SiLU FFN, RMSNorm eps 1e-6, vocab 248,320
- Skip: vision encoder, MTP layer
- From ref dump (0.8B): q_proj out = 2 × q dim (query + output gate, 8×256×2 = 4096); q_norm/k_norm are per-head RMSNorm (dim 256).
  DeltaNet projections: in_proj_qkv 6144 (q,k,v 16×128 each), in_proj_z 2048, in_proj_a 16, in_proj_b 16; gated norm over 128 per head.
  conv1d is called functionally, so there is no ref for its output (check via out_proj instead).

| | 0.8B | 27B |
|---|---|---|
| layers | 24 | 64 |
| hidden / FFN | 1024 / 3584 | 5120 / 17408 |
| attn q / kv heads | 8 / 2 | 24 / 4 |
| linear k / v heads | 16 / 16 | 16 / 48 |
| tied embeddings | yes | no |

## Code split (decided)
Hot kernels (GEMV, quant dot products) in NASM; everything else in C, kept freestanding-capable
(no libc in core code) so a bare-metal port stays possible.

## Working rules
- Environment: Windows 11 host, build and run inside WSL2 Ubuntu (mirrored networking).
  llm.asm clone in WSL `~/llm.asm`: speed baseline only, not a dependency (no shared code). Our code: this folder.
- Threads: use 4 (one per physical core); 8 hyperthreads is about 28% slower.
- Long commands (builds, downloads, benchmarks) are run manually; only their summary lines are shared.
- Test scripts must print one compact PASS/FAIL line per check.
- Read files in sections; work one milestone at a time; update the PLAN.md status column when done.
