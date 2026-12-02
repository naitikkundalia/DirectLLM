# DirectLLM — Plan

Goal: inspired by [llm.asm](https://github.com/alesha-pro/llm.asm) (pure x86-64 NASM, Qwen3-0.6B only), write our own engine
to run **Qwen3.8-27B** (switched from Qwen3.6-27B on 2026-11-28: identical architecture) on this laptop, CPU first (GPU + RAM a later stage), as fast as the hardware allows.

## Hardware (this machine)
- i7-1165G7, 4C/8T, AVX2 + FMA + F16C (AVX-512 also present)
- 15.8 GB RAM, about 50 GB/s usable bandwidth → 27B IQ4_XS (14.6 GB) ceiling is about 3 tok/s
- Intel Iris Xe only (no CUDA)
- Windows 11 → develop in WSL2 (Ubuntu); optional bare-metal port at the end

## Key fact: develop on a small model
Qwen3.8-27B (and Qwen3.6-27B) use `model_type: qwen3_5`, the **same architecture as Qwen3.5-0.8B**.
Qwen3.6 vs 3.8 config.json (HF, 2026-11-28): all 34 text_config fields identical (layer pattern, heads, dims, rope, vocab), both untied → no engine change. Only tokenizer/chat template could differ → `make test5`-style check in M7.
Everything is built and verified on 0.8B, then scaled up. The 27B is only the final run.

| Model | Size | Role | Reference |
|---|---|---|---|
| Qwen3.5-0.8B | about 0.9 GB Q8 | all development | HF transformers on CPU (true logits) |
| Qwen3.5-4B / 9B | about 4–9 GB | scaling + quant kernels | llama.cpp |
| Qwen3.8-27B IQ4_XS | about 14.6 GB | final run | llama.cpp (`make test6` top-1 check) |

## Memory budget for 27B (text-only, vision encoder dropped)
**Decision (2026-11-28): no weights below 4-bit class** (quality/expertise drops fast under ~4 bits). Q3 is out.
- 27B Q4_K_M (~4.85 bits/weight): about 16.7 GB (15.5 GiB) → does NOT fit 15.8 GiB RAM, even bare metal.
- 27B **IQ4_XS** (4.25 bits/weight, 4-bit class, quality close to Q4_K_S): about 14.6 GB (13.6 GiB) → **target**.
  Fits bare metal (~15.3 GiB usable) with ~1.5 GiB for KV + state. Under WSL (13 GiB visible) it does not fully fit:
  runs from page cache + disk = slow but fine for short correctness tests (M7).
- KV cache (16 full-attention layers × 4 KV heads × dim 256): about 64 KB/token → 8K ctx about 512 MB
- DeltaNet state (48 layers × 48 heads × 128×128 fp32): about 150 MB, fixed
- Vision encoder (M11, photo apps) adds roughly 0.5–1 GB → tight; check then.
- M7 model choice: 3.8 directly (same work and size as 3.6). Fallback to 3.6 only if no 3.8 IQ4_XS GGUF exists or
  llama.cpp cannot load 3.8 yet. Disk allows one 27B at a time.
- Disk: GGUF 14.6 GB + a copied .dlm would not fit D: (22 GB free) → M7 must make the .dlm point into the GGUF
  (no tensor copy) or load GGUF directly.
- Measure, don't assume: compare IQ4_XS vs Q3_K_M with llama.cpp `llama-perplexity --kl-divergence` (base logits from a
  bigger quant streamed from SSD) before final M7 sign-off.

## Milestones (one at a time)
| # | Milestone | Done when | Status |
|---|---|---|---|
| 0 | Clone llm.asm, build in WSL2, run Qwen3-0.6B | output matches README | **done** — tests pass; decode 39.6 tok/s @ t=4 (about 24 GB/s effective) vs 28.6 @ t=8 → use 4 threads |
| 1 | Python ref script: per-layer outputs of Qwen3.5-0.8B → `ref/*.bin` | refs saved | **done** — `tools/make_ref.py` (57 tensors, deep dumps of L0 + L3, 64 greedy tokens), `tools/compare.py` for checks |
| 2 | Converter GGUF → `.dlm` format (`src/dlm_format.h`), with hybrid-layer config fields | 0.8B converts | **done** — 24/24 checks PASS vs HF (see M2 log) |
| 3 | Full attention changes: output gate, partial RoPE (0.25, θ=1e7), head_dim 256 | full-attn layers match ref | **done** — `make test3`: exact 20/20 (tol 1e-2) + q8 6/6 layer outputs (tol 3e-2) |
| 4 | **Gated DeltaNet** layer (conv1d k=4, L2-norm q/k, gated delta-rule state update) | all 24 layers match; 64 greedy tokens = HF | **done** — `make test4`: exact 52/52 tensors, 64/64 greedy = HF in exact and q8 modes; 13.7 tok/s on 1 thread |
| 5 | Tokenizer for 248K vocab + chat template | 0.8B chat works end to end | **done** — 44/44 encode = HF, template = HF (167 ids); `build/chat` coherent 1024-tok reply, 10.9 tok/s @ ctx 1K |
| 6 | Q4_K / Q3_K AVX2 kernels | 4B/9B match llama.cpp; speed measured | **done** — `make test6`: 0.8B Q4_K_M/Q3_K_M, 4B, 9B Q4_K_M all PASS vs llama.cpp (top-1); decode 94% of llama.cpp on 4B and 9B (idle machine) |
| 7 | 27B run: **Qwen3.8-27B IQ4_XS** (new IQ4_XS kernel), .dlm without tensor copy, 64-bit offsets | `make test6` PASS vs llama.cpp; tokenizer/template = HF | **done** — `make test7`: tokenizer 44/44 + template = HF (non-thinking), IQ4_XS kern PASS, top-1 21/21 vs llama.cpp, greedy identical; 0.05 tok/s under WSL (13 GB < 14.5 GB file) |
| 8 | (optional) bare-metal port: UEFI app from USB (see M8 plan) | laptop boot self-test PASS (27B from USB stick E:; QEMU `make test8` optional) | **done** — 27B boots from USB E:, selftest ALL PASS (checksum, tokenizer, greedy 8/8 bit-exact), decode 1.50 tok/s; chat works |
| 8b | Long-context quality check (see M8 log "Quality concern"): 500+ positions vs llama.cpp (0.8B hosted, then 27B chat ids) | top-1 agrees over long text, cause of 27B rambling known (engine vs quant/no-thinking) | **in progress** — tools built + smoke PASS; 27B CHAT.IDS captured (2.3K tok greedy, coherent); waiting on `make test8b` (0.8B) and `make test8b IDS=` (27B) |
| 8c | Small-model speed: same model hosted (Windows 11 / WSL2) vs bare metal (UEFI), same laptop (see M8c plan) | one table: prompt + decode tok/s for 0.8B Q8_0 (and 4B Q4_K_M if re-downloaded), 4 threads, same prompt, greedy; real numbers only | todo |
| 8d | Job mode on bare metal: process `\DLM\JOBS\IN` → `OUT` unattended, power off (see Run modes) | a folder of text jobs from Windows done overnight on 27B, results read back in Windows | todo |
| 9 | LAN chat + coding server: OpenAI-compatible API, batched prefill, PIN/keys + TLS (see M9 plan) | phone/laptop on same Wi-Fi chats; a coding agent works against it (WSL, then bare metal) | todo |
| 10 | Coder model (Qwen3-Coder-30B-A3B MoE at Q4 via SSD expert cache) (see M10 plan) | coder model matches llama.cpp; coding-agent task demo | todo |

Go/no-go: milestone 4 (**GO**). Performance verdict vs llama.cpp: milestone 6.
M8 approach decided (UEFI app, see "M8 plan" below): removes the old risk of loading 13 GB via GRUB modules or our own NVMe driver.

## Decision: hot kernels in NASM, glue in C
- NASM: GEMV, quant dot products (Q8_0 / Q4_K / Q3_K), other measured hot loops.
- C (freestanding-capable, no libc dependency in core): layer loop, DeltaNet/attention orchestration,
  sampling, tokenizer, weight loading. Debug with printf against Python refs.
- Why: same speed (glue is ~1% of runtime), about half the tokens, far easier debugging.
- Optional later: port the glue to NASM for a "100% assembly" build once everything passes.

## Working rules
1. One milestone at a time; update the Status column above when it is done.
2. Test scripts print one compact line per check (e.g. `layer 7: max diff 3e-4 PASS`).

## Setup needed (WSL2 Ubuntu)
`nasm binutils make python3 pip` · `pip install torch --index-url https://download.pytorch.org/whl/cpu transformers safetensors gguf` · build llama.cpp (CPU)

## Milestone log
### M1 — reference dump (2026-11-28) — 100% done
- Run: `python3 tools/make_ref.py` in WSL venv (latest transformers, fp32, 4 threads; fla/causal_conv1d absent → PyTorch reference paths, intended).
- Prompt "The capital of France is" → ids [760, 6511, 314, 9338, 369]; next token 11751 " Paris".
- Checks: final_norm→lm_head reproduces logits (diff 0) PASS; 24/24 layer outputs PASS; 57 tensors in `ref/`.
- Greedy 64: " Paris.\nThe capital of France is Paris.\n..." (repetitive, expected for 0.8B greedy).
- Known gaps (add only if M4 debugging needs them): conv1d output and DeltaNet recurrent state not dumped
  (conv called functionally → needs monkeypatch); deep dumps only L0/L3 (`--deep` to add); 5-token prompt
  doesn't stress long-prefill chunked path (`--prompt` to lengthen).

### M2 — GGUF → .dlm converter (2026-11-28) — 100% done
- Format: `src/dlm_format.h` (256 B header with per-layer type array, 64 B tensor table entries, u64 offsets,
  64 B aligned; tensor bytes copied unchanged from GGUF; tokenizer blob for M5).
- GGUF made with `~/llama.cpp/convert_hf_to_gguf.py <HF snapshot> --outtype q8_0` → `~/models/qwen3.5-0.8b-q8_0.gguf`;
  `tools/convert_gguf.py` → `~/models/qwen3.5-0.8b-q8_0.dlm` (772 MiB, 284 tensors, 1.3 s).
- `tools/check_convert.py <dlm> <HF snapshot>`: 24/24 PASS (17 config fields, every tensor kind; Q8_0 max_rel 4e-3).
- **Value semantics the engine must use** (llama.cpp's, verified):
  all RMSNorm weights except `lin_norm` are stored as `1+w` → plain `x*w`; `lin_norm` (gated norm) = raw w;
  `lin_ssm_a` = `-exp(A_log)`; conv1d ne=[4, 6144]; dt_bias raw.
- **Fused tensors**: `LIN_QKVZ` rows = [q | k | v | z] (one GEMV, 8192 rows on 0.8B); `LIN_BA` rows = [beta | alpha].
- Dropped: MTP block (GGUF `blk.24`, `nextn_predict_layers=1`), vision is not in the text GGUF. No BOS token (bos=none), eos=248046.
- **Risk for M4/M7**: when n_k_heads != n_v_heads (27B: 16 vs 48), llama.cpp reorders v-heads grouped→tiled in
  v, z, beta, alpha, dt_bias, A and out_proj columns (`~/llama.cpp/conversion/qwen.py` `_reorder_v_heads`).
  Not testable on 0.8B (16/16) → verify on 4B/9B in M6.

### M3 — full attention (2026-11-28) — 100% done
- Code: `src/engine.c/.h` (freestanding core: loader, RMSNorm, gated GQA attn + KV cache, partial NEOX RoPE, SwiGLU),
  `src/gemv_q8.asm` (Q8_0 ggml-block x Q8_0 activations, AVX2, 1 thread), `src/fmath.c` (libc-free exp/log/sincos),
  `src/test_m3.c` (hosted). Build in WSL: `make && make test3` (`MODE=exact` = fp32 activations, slow C path).
- Needed `sudo apt install libc6-dev` in WSL (hosted test only). WSL default distro is docker-desktop → use `wsl -d Ubuntu`.
- Verified semantics (llama.cpp qwen35.cpp): q_proj per head = [query 256 | gate 256]; gate = **sigmoid**; scale 1/sqrt(256);
  RoPE NEOX on first 64 dims, inv_freq = theta^(-2i/64).
- Results vs HF (feed ref L{l-1}.out → layer l, 5 tokens): L3/7/11/15/19/23 out rel diff 4.5e-3..1.3e-2 PASS; L3 deep dumps PASS
  except `o_proj` 3.3e-2 in Q8-activation mode — it is activation-quant noise (exact mode: 7.8e-3, 20/20 PASS).
- `make test3` runs both: exact mode checks all tensors at tol 1e-2 (logic); q8 mode checks only L*.out at 3e-2 (fast path).
- Watch in M4: Q8 o_proj error (cos 0.99969 vs exact 0.99991). If greedy tokens drift from HF, first suspect →
  keep o_proj input in higher precision. Long-context attention untested (5-token ref) → check in M5 with a long prompt.
- Not yet: embedding lookup, lm_head, multithreading (M6), layer 0-style full layers needing embed input (none in qwen3_5).

### M4 — Gated DeltaNet + full forward (2026-11-28) — 100% done, go/no-go = GO
- Code (`src/engine.c`): `layer_linear_attn`, `embed_token`, `engine_forward` (embed → 24 layers → final norm →
  lm_head, tied); recurrent state `dlm_rs` (conv [K-1][C] + ssm [n_v][v_dim][k_dim] fp32 per linear layer);
  FFN factored into `ffn()`. Test: `src/test_m4.c`; `make test4` runs both modes, 64 greedy tokens each.
- Semantics (llama.cpp qwen35.cpp + ggml-cpu gated_delta_net): qkvz GEMV → causal depthwise conv over q|k|v
  (last tap = current token, no bias) → SiLU → L2-norm q,k (x/sqrt(sum x^2 + eps)) → per v-head:
  M *= exp(softplus(alpha + dt_bias) * A); d = (v - M k) * sigmoid(beta); M += d k^T; o = M q / sqrt(k_dim)
  → RMSNorm(o) * w * SiLU(z) → out_proj. k-head for v-head hv = hv % n_k (tiled order, matches the GGUF reorder).
- Results: exact mode 52/52 tensors (tol 1e-2; L0 deep 7/7); e2e logits rel diff 1.8e-2 exact / 2.5e-2 q8
  (tol 3e-2, because Q8 weight error accumulates over 24 layers); greedy 64/64 identical to HF in both modes.
  Decode 13.7 tok/s on 1 thread (scalar C DeltaNet, 248K×1024 lm_head included). M3's o_proj worry did not matter.
- Known q8-mode intermediate noise (not bugs): L0 mlp.gate/up 3–4e-2, L3 o_proj 3.3e-2.
- Not yet: prefill is token by token (no chunked path); DeltaNet loops are scalar C (vectorize/thread in M6 if
  profiling says so); long-context check still pending (M5); n_k != n_v head mapping untested until 4B/9B (M6).

### M5 — tokenizer + chat (2026-11-28) — 100% done
- Code: `src/tokenizer.c/.h` (freestanding byte-level BPE from the .dlm blob; pair-hash merges; Qwen3.5 regex hand-coded:
  see the comment above `pretok_match` in tokenizer.c),
  `src/unicode_tab.h` (from `tools/gen_unicode.py`), `src/chat.c` (REPL, temp 0.7/top_p 0.8/top_k 20 default, `-t 0` greedy),
  `src/test_m5.c` + `tools/make_tok_ref.py` → `ref/tok/`.
- Results: tok_init 0.08 s, 13.7 MB; 44/44 strings identical to HF (multilingual, emoji ZWJ, code, whitespace, specials, 7.7 KB template);
  decode round trip 44/44; chat_format_turn == HF apply_chat_template; chat REPL: fluent 1024-token story, prefill 11.1 / decode 10.9 tok/s @ ctx ~1K, 1 thread.
- Long context (167-token chat prompt, pending since M3): exact mode 48/48 greedy = HF, last logits rel 2.9e-2, argmax
  differs at 2/167 prompt positions (HF margin <= 0.032) → logic correct. q8 mode: rel 5.4e-2, 6/167 differ (all margin <= 0.229,
  0 confident) → first reply token flips (HF margin 0.229): Q8 *activation* noise. Watch in M6/M7: if 27B quality suffers,
  keep activations in higher precision (e.g. Q8_K-style per-256 blocks, or fp16) for sensitive GEMVs.
- Choices / gaps: NFC normalizer not implemented (input assumed NFC); non-thinking template only (empty think block);
  multi-turn keeps one continuous state, so old turns keep their empty think block (HF re-render drops it; recurrent state can't rewind);
  33 specials = HF's 26 + 7 GGUF-only audio/tts tokens (treated as special, like llama.cpp).

### M6 — K-quant kernels + threads (2026-11-28) — 100% done
- Code: `src/gemv_qk.asm` (Q3_K/Q4_K/Q5_K/Q6_K x Q8_K, AVX2, ggml layouts; offsets/mins folded in via bsums),
  `engine.c`: `dlm_dequant` (scalar ggml-ref dequant, all types: exact mode, embeddings, kernel ref), `dlm_quantize_q8_K`
  (= ggml quantize_row_q8_K_ref), `dlm_parallel` hook (GEMV rows + DeltaNet heads split by thread), optional split
  kinds `DLM_LIN_Z`=31 / `DLM_LIN_A`=33 (converter stores qkv|z, beta|alpha apart when quant types differ).
  `src/pool.c` hosted spin pool; `chat -j N` (default 4); `src/test_m6.c` (kern / gen / bench), `tools/dequant_ref.py`, `tools/cmp_gen.py`.
- Q8_0 0.8B: decode 12.7 tok/s @1 thread -> 25.0 @4 (greedy unchanged).
- llama.cpp built (`llama-quantize llama-simple llama-bench`); 0.8B requantized from q8_0 (`--allow-requantize`).
- `make test6` (both 0.8B files): dequant vs gguf-py bit-exact (Q3_K/Q4_K/Q5_K/Q6_K), kernels vs C on same Q8_K
  activations rel <= 4e-7, greedy 32 tokens identical to llama-simple.
- Speed (decode, t=4): Q4_K_M 34.1 vs llama.cpp 41.9 tok/s (81%); Q3_K_M 24.5 vs 35.5 (69%).
  Fixed: 4-byte stores + wide reload of scales (store-forward stall) -> scales built in registers; Q3/Q6 scale pairs via vpshufb.
  Kernel GB/s 1 thread / 4 threads (full tensors): Q4_K 15.7/28.4, Q5_K 14.9/29.6, Q6_K 13.0/29.5, Q3_K 8.2/19.1 (small 1024-wide rows).
  Remaining gap: Q3_K scalar scale unpack; serial glue (attention, conv, norms, activation quant) — profile on 4B.
- No `perf` in WSL: profile with gprof (`build/pg.sh`). Bash quoting through `wsl -- bash -lc` is fragile: put scripts in build/*.sh.
- 4B Q4_K_M (unsloth GGUF, n_k 16 / n_v 32): free-running greedy flips at token 3 ("A" vs "The") — llama.cpp's own margin
  there is 0.059 (near-tie; our logits within 0.1-0.3 everywhere) → head mapping hv % n_k confirmed correct.
- `make test6` now: kern, then llama.cpp's greedy text fed to both engines token by token (`tools/llama_top.c` on libllama,
  `test_m6 top`), `tools/cmp_top.py`: top-1 must agree wherever llama.cpp margin >= 0.3 (near-ties listed). Free-run greedy = info.
  Results: 0.8B Q4_K_M 37/37, Q3_K_M 37/37, 4B 36/37 (1 tie, m=0.059), max top-logit diff 0.34. test4/test5 vs HF still PASS.
- Speed work: weight prefetch (`PFD` 1024 B ahead, 3 lines/block) → 4B single-thread 2.93 -> 3.65 tok/s (llama.cpp 3.76);
  `f_expf` now inline single-precision (Cephes) instead of double exp. 4B t=4 seen 7.26 vs llama.cpp 8.3-9.0 (~85%).
  Laptop throttles heavily (llama.cpp itself 9.0 -> 6.3 between runs): compare only with `tools/bench6.sh <name>` (alternating).
- 4B single-thread profile: kernels 83% (Q4_K 46, Q6_K 19, Q5_K 18), dn_heads 11%, rest < 5%.
- WSL memory limit set to 14 GB (`.wslconfig`); WSL sees 13 GB.
- Static row split lost badly when a core was throttled/preempted -> dynamic chunks (atomic counter, ~64 per matrix;
  DeltaNet one head per grab). 4B Q4_K_M, `tools/bench6.sh` 4 alternating rounds: ours 8.02/6.76/6.26/7.07 vs
  llama.cpp 7.53/6.81/7.94/7.57 -> avg 7.03 vs 7.46 tok/s = **94%**. Correctness unchanged (test4 HF, test6 0.8B/4B PASS).
- 9B Q4_K_M (unsloth GGUF): kern PASS; top-1 37/37 agree, 0 near-ties, max top-logit diff 0.369 PASS.
  bench6 3 rounds: ours 4.01/3.27/3.78 vs llama.cpp 4.50/3.90/4.13 → avg 3.69 vs 4.18 tok/s = **88%**.
- **Clean bench (idle machine, VS Code closed), 5 alternating rounds:** 4B ours 11.27/8.79/7.69/7.86/7.80 vs llama.cpp
  10.47/8.43/9.26/8.98/9.20 → avg 8.68 vs 9.27 = **94%**; 9B ours 3.99/4.26/4.32/4.27/3.71 vs 4.54/4.20/4.48/4.57/4.04
  → avg 4.11 vs 4.37 = **94%**. (Numbers above taken while coding are superseded.)
  Pattern: on 4B we lead in rounds 1-2 then settle ~85% once hot → suspect our pool spinning at 100% between jobs
  (more heat, lower clocks). Cheap later fix: pause/yield smarter or sleep on a futex during serial glue.
- Performance verdict (M6): ~94% of llama.cpp on 4B/9B decode (idle machine), same numerics. Remaining gap = serial glue
  (attention, conv, norms, activation quant) + Q4_K/Q5_K per-thread compute; revisit with MTP/batched work (M9).
- Carry to M7: IQ4_XS kernel (Q3 ruled out, see memory budget); .dlm must reference GGUF tensors (disk);
  4B/9B files can be deleted after M7 starts if disk is short (0.8B files are the fast regression set).


### M7 — IQ4_XS + 27B (2026-11-28) — 100% done
- Code: `gemv_iq4_xs` in `src/gemv_qk.asm` (136 B blocks; nibble -> int8 via vpshufb table, vpsign/vpabs for
  vpmaddubsw, 6-bit scales via pdep); IQ4_XS in `dlm_dequant`/`dlm_row_bytes`; `DLM_IS_Q8K()` in engine.h.
- No-copy .dlm: `convert_gguf.py --ref` writes header + table + tokenizer + absolute GGUF path (`DLM_FLAG_EXT_WEIGHTS`=4,
  `off_wpath` replaces header pad; `file_size` = GGUF size, checked at bind). Fused qkv|z, beta|alpha kept fused only if
  adjacent in the GGUF, else split kinds 31/33. Engine: `engine_init` + `engine_bind_weights`; host `src/load.c`
  `dlm_load()` (used by chat, test_m6; MAP_POPULATE only <= 4 GiB). Offsets were already u64 everywhere.
- 0.8B IQ4_XS (llama-quantize from q8_0; mix IQ4_XS/Q5_K/Q6_K), `.dlm` 8.6 MiB: test6 kern PASS (dequant bit-exact vs
  gguf-py, kernel vs C 6.8e-8), top-1 37/37, greedy text identical. Regressions: test6 Q4_K_M (copy) PASS, test4 PASS.
- `make test7`: `test_m5 ... tok` (tokenizer + template only, no weights) vs `ref/tok27`, then test6.sh on 27B (NGEN7=16).
- 27B file: unsloth `UD-IQ4_XS` REJECTED (mixes IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/Q2_K/IQ4_NL: unsupported + below 4-bit).
  Use Lucebox `Qwen3.8-27B-IQ4_XS-fast-GGUF/Qwen3.8-27B-IQ4_XS-pure.gguf` (14.53 GB): header check = F32 x360 + IQ4_XS x506 only
  (`build/ggufhdr.py` counts types from the first 40 MB, range request). 4B/9B deleted. Download with aria2c in ~/models.
- 3.8 template: default = thinking ON + effort xhigh (adds "Reasoning effort is set to xhigh..." before the system
  text, ends `<think>
`; effort medium adds no text, low adds a short line). With enable_thinking=False it equals our
  `chat_format_turn` exactly -> `make_tok_ref.py --no-think`; ref/tok27 = 167 ids PASS. Thinking mode not implemented
  (impractical at CPU speed; add effort low/medium option later if wanted). GGUF bos=248044 (unused by template).
  HF tokenizer download hangs on network checks -> run with HF_HUB_OFFLINE=1 once cached.
- 27B results (`make test7`, Lucebox pure, WSL 13 GB): IQ4_XS dequant bit-exact vs gguf-py, kernel vs C 1.0e-7;
  top-1 21/21 agree vs llama.cpp (max top-logit diff 0.152); free-run greedy identical (16 tok); 0.05 tok/s because
  the 14.5 GB file does not fit WSL RAM (page-cache thrash, llama.cpp same) -> real speed needs bare metal (M8).
- Skipped: IQ4_XS vs Q3_K_M KL check (Q3 ruled out by the 4-bit rule; needs a bigger reference quant that disk cannot hold).

### M8 plan — bare metal as a UEFI application (decided 2026-11-28)
- One `BOOTX64.EFI` (PE32+) run by the laptop firmware from a FAT32 USB stick. No GRUB, no OS, nothing written to the SSD.
- Firmware boot services do the hard parts (do not call ExitBootServices):
  file read = EFI_SIMPLE_FILE_SYSTEM / EFI_FILE_PROTOCOL (weights split into < 4 GB chunks, FAT32 limit);
  RAM = AllocatePages (~13 GB for 27B; 15.8 GB total, check the memory map); screen/keyboard = ConOut / ConIn (chat);
  4 cores = EFI_MP_SERVICES_PROTOCOL StartupAllAPs (replaces `pool.c`); timing = rdtsc calibrated with Stall().
- Ours to write: AVX enable on every core (CR4.OSXSAVE + XCR0 via xsetbv), UEFI glue replacing mmap/pool/printf,
  PE32+ build (gcc/clang + objcopy or `-target x86_64-unknown-windows`, or gnu-efi). Engine core is already freestanding.
- Testing:
  1. QEMU + OVMF in WSL (`-serial stdio`, KVM if available else TCG with AVX2), 0.8B model → `make test8` greps PASS/FAIL. All debugging here.
  2. Built-in self-test at boot: weight checksum, greedy tokens vs reference ids baked from the hosted build, decode tok/s,
     printed as one PASS/FAIL line each; user photographs/copies the screen and pastes it afterwards.
  3. Real laptop: user follows a printable checklist (make it at M8 with exact commands + this laptop's BIOS keys).
- Real-boot safety: save the BitLocker recovery key BEFORE disabling Secure Boot (Windows may ask for it);
  re-enable Secure Boot after. Signing the .efi to keep Secure Boot on = possible later, not planned.

### M8 log (2026-11-29) — 100% done
- Code: `src/efi/` (efi_main.c, cpu.asm, uefi.h), `src/selftest.h`, `src/mkselftest.c`; Makefile `efi`, `test8`, `usb8`;
  `tools/test8.sh` (QEMU+OVMF, USB image), `build/m8usb.sh` (build + 27B SELFTEST.BIN + copy to E:), `M8_LAPTOP.md` checklist.
- Build: clang -target x86_64-unknown-windows + lld-link (PE32+), NASM win64; asm prototypes `ASMABI` = sysv_abi.
  mkselftest links a clang-built core (same flags) so greedy ids/logits compare exactly with the UEFI build.
- Memory: weights in <=256 MiB 2 MiB-aligned chunks, own page tables map them contiguously at PML4 slot 254
  (no 13.6 GiB contiguous RAM needed); files read into identity (physical) addresses. CTX 4096, halved while RAM short.
- Threads: StartupThisAP non-blocking, one per physical core, spin pool (as pool.c). Watchdog disabled.
- Decision: 27B only, straight to the laptop (skip QEMU). Boot stick: FAT32, 16 GB, USB 2.
  NTFS is not readable by UEFI.
- Laptop result (photos): 16053 MiB free (largest 2M-aligned region 14086 MiB), ctx 4096 (720 MiB state);
  load 13861 MiB / 5 files in 893 s (16 MB/s, USB 2 stick); 8 logical cpus -> 3 APs + BSP = 4 threads;
  checksum 7.6 GB/s PASS; greedy 8/8, logit diff 0; prompt 1.57 / decode 1.50 tok/s (self-test), chat 0.92-0.97 tok/s
  (~500 ctx; suspect heat: APs spin 100% even while waiting for keys).
- Quality concern: rambling story, broken python, "No wait that is not correct". Not yet known if engine or model:
  27B only checked to 21 positions vs llama.cpp (0.8B: 64 vs HF, 1024-tok chat coherent). Suspects: (1) the GGUF is
  *pure* IQ4_XS incl. token_embd + output head (normal mixes keep output Q6_K); (2) non-thinking mode; (3) engine bug
  at longer positions. Next check (cheap, decisive): app saves chat token ids + our top-1 per step to \DLM\CHAT.IDS;
  in WSL llama.cpp evaluates the same ids in one batch (prefill = one weight pass, minutes not hours) and
  tools/cmp_top.py compares top-1 per position. Agree -> model/quant, not us. Also: idle APs should hlt/mwait, not spin.

### M8b log (2026-11-29) — in progress
- UEFI chat logs `\DLM\CHAT.IDS` (rewritten after each reply): one `pos N in ID` line per fed token, plus our top-2
  where logits were computed (last prompt token + every reply token); `/reset` writes `reset` (new segment).
  `kprintf` split into `vfmt`; `uefi.h` file protocol gained Delete/Write/Flush + MODE_WRITE/CREATE.
- `tools/llama_top.c`: `"@file"` text input, n_ctx sized to the text; `ids <CHAT.IDS>` mode = batched 512-token
  ubatches, all logits, one context per segment. `test_m6 top`: `@file`, up to 4096 tokens.
- `tools/cmp_top.py`: matches by (segment, pos), `--ranges` = agreement + max logit diff per 0-127/128-511/512-1023/...
- `make test8b` = 0.8B Q8_0 hosted: (a) chat prompt (python CSV task) + llama.cpp greedy reply, (b) 8 KB of PLAN.md;
  `make test8b IDS=<CHAT.IDS>` = 27B chat log vs llama.cpp (f32 KV both sides). Smoke (2 segments, 0.8B) PASS.
- `build/m8b_usb.sh` copies only the new BOOTX64.EFI to E:.
- Laptop CHAT.IDS (M8b build, 2026-11-29): 1 segment, 2357 tokens, 2 turns (L-pyramid python; Flask+SQLite login API
  + curl), `/greedy` (fed token = our top-1 at all 2260 logit positions). Output coherent and correct to the end;
  65 positions with margin < 0.5. Earlier rambling run was temp 0.7 → likely sampling, not engine drift; confirm with
  `make test8b IDS=/mnt/e/DLM/CHAT.IDS`.

### M8c plan — small-model speed, hosted vs bare metal (added 2026-12-02)
- Why: the 27B (14.6 GB) does not fit WSL's 13 GB, so hosted 27B speed (0.05 tok/s) is a disk number, not a
  fair comparison. A model that fits in RAM on both sides shows what bare metal itself gains or loses.
- Models: 0.8B Q8_0 (on disk, `.dlm` with weights inside, 772 MiB → loads from USB in ~1 min). Optional 4B Q4_K_M
  (re-download ~2.7 GB; check GGUF header first).
- Hosted (Windows 11 → WSL2 Ubuntu): `test_m6 bench` decode + `build/chat` prompt/decode tok/s, `-j 4`, idle machine,
  3 rounds, report median. Bare metal: same `.dlm` as `\DLM\MODEL.DLM` + its own SELFTEST.BIN (`mkselftest`, same prompt),
  boot self-test speed line + one `/greedy` chat turn with the same prompt; read the `[prompt … | reply …]` line.
- Same prompt and greedy on both sides, so token ids must match too (also a correctness check: compare CHAT.IDS).
- Native Windows build (no WSL) is not supported today (`pool.c` uses pthreads; Makefile is gcc/ELF). Only if wanted.
- Record every run as measured, failures included; numbers go in docs/ with the raw lines.

### M9 plan — chat and coding over the home network (decided 2026-11-28)
- Goal: other devices on the same network chat with the model, and coding tools on *their* laptops use it as their LLM
  (agent client runs on their machine and edits their files; our server only generates text, never touches files).
- API: OpenAI-compatible `POST /v1/chat/completions` (streaming SSE, tool calls via the Qwen chat template), `GET /v1/models`.
  Any OpenAI-compatible client/coding agent can point at `http://<laptop-ip>:<port>/v1`. Plus a tiny built-in chat web page.
- **Batched prefill is required** (part of M9): today prefill is token by token (~decode speed), so a 4K-token coding prompt
  on 27B would take ~20 min. Matrix x matrix (many tokens per weight read) is compute-bound: 27B = 27 G MACs/token,
  4 cores int8 AVX2 peak ~450 G MAC/s → ~16 tok/s ceiling, realistic ~8-12 tok/s (corrected 2026-11-28; small models far faster).
  Also: prompt-prefix reuse between requests (agents resend the same history) via saved KV + DeltaNet state snapshots.
- Network on bare metal: our own Intel Wi-Fi driver is out of scope (iwlwifi-sized). Use the firmware's network stack
  (EFI_TCP4 / HTTP protocols): (A) UEFI Wi-Fi if this laptop's firmware has it, else (B) USB-Ethernet adapter to the router
  (Wi-Fi clients reach it through the router). Check with the UEFI shell during M8.
- Security (no OS = no shell/files to attack; worst case = our program crashes, reboot):
  per-user API keys (pairing PIN shown on screen to issue one), lockout after failed tries; TLS via BearSSL
  (freestanding, no malloc) with self-signed cert; one endpoint, strict size limits, minimal parser fuzzed in WSL first;
  never written to SSD (USB read-only); LAN only — never port-forward on the router; re-enable Secure Boot after sessions.
- Capacity: one generation at a time (requests queue); context limited by RAM (27B: weights ~13 GB, KV ~64 KB/token →
  ~16K context realistic on 15.8 GB).
- Steps: M9a server in WSL (Linux sockets, TLS, keys, web page, fuzz tests, batched prefill) → M9b port to UEFI TCP in QEMU
  → M9c real laptop, printable checklist.

### M10 plan — coder model
- Checked HF configs (2026-11-28):
  - Qwen3.8-27B: `qwen3_5`, identical config to Qwen3.6-27B → **now the M7 target** (no M10 work needed for it).
  - Qwen3-Coder-30B-A3B-Instruct: `qwen3_moe`, 48 layers, hidden 2048, 128 experts, 8 active/token. All layers plain
    full attention (no DeltaNet, Qwen3-style like llm.asm's 0.6B) + MoE FFN. Only ~3B params read per token → several x
    faster than 27B dense. **RAM is the blocker**: ~30.5B params total, Q4_K_M about 18.6 GB, Q3_K_M about 14.7 GB
    (does not fit 15.8 GB with KV); below Q4 ruled out → needs the SSD expert cache below. Needs: MoE router + expert GEMVs, Qwen3 attention variant.
- Expert caching idea (2026-11-28), MoE only (dense 27B has no experts): per token only 8/128 experts per layer are used
  (~1.5 GB read at Q4). Experts on SSD, hot experts cached in RAM (LRU; routing is skewed) → Q4 fits 16 GB RAM;
  speed depends on cache hit rate (NVMe ~3 GB/s). Under Linux = mmap/page cache; bare metal = UEFI BlockIO.
- Re-check at M10 which coder models exist then and their `model_type`.
  Same `qwen3_5` hybrid architecture → convert + `make test6`-style check vs llama.cpp, nearly no new engine code.
  Different architecture (e.g. MoE coder: few active params, much faster on CPU) → add the missing layer type
  (MoE router + experts) with the same ref/test method as M3/M4.
- Done when: matches llama.cpp top-1, and a coding agent on another laptop completes a small real task through the M9 API.

### Speed levers beyond M6 (noted 2026-11-28)
Decode is memory-bandwidth bound (every weight read once per token), so tok/s is about bandwidth / model bytes.
- Bare metal (M8): no DRAM bandwidth gain; frees ~2-3 GB RAM (Windows + WSL) and removes background/throttle noise,
  maybe huge pages (fewer TLB misses). Expect ~5-15% speed, mainly steadier numbers and more RAM headroom.
- **MTP speculative decoding** (biggest lever): Qwen3.5/3.6/3.8 ship an MTP block (dropped in M2). Draft 1-2 tokens, verify
  them in one weight pass → ~1.5-2x decode when drafts are accepted. Needs batched (multi-token) forward = same work as
  M9 batched prefill. Candidate milestone after M7.
- Check RAM is dual-channel (single-channel halves bandwidth): Windows Task Manager → Performance → Memory, or CPU-Z.
- Smaller quant = fewer bytes/token, but floor is 4-bit class (decision above); MoE models read far fewer bytes.

### Run modes — how DirectLLM is used day to day (noted 2026-12-02)
Four ways to run it, same engine and model files in all of them. Pick per job.
1. **Background on Windows (WSL2).** Process local files while you keep working: WSL reads Windows folders directly
   (`/mnt/c/...`). Easiest, no reboot. Limits: WSL sees ~13 GB, so 27B runs from disk (0.05 tok/s) → use 0.8B–9B
   here; shares CPU with your work (set threads/priority low).
2. **Overnight job on bare metal ("job mode", new).** Boot the stick, the app processes a job folder, writes results,
   powers off; next morning boot Windows and pick up the results. Full RAM + all cores for 27B, no OS noise.
   Constraints: UEFI reads only FAT32 → the SSD (NTFS + BitLocker) is not readable, and we never write to it, so jobs
   travel on the stick: `\DLM\JOBS\IN\*` (task text + inputs) → `\DLM\JOBS\OUT\*` (results + log), `DONE` marker.
   Needs a bigger stick (27B = 14.5 GB fills the current 15.6 GB one) or a second FAT32 stick/partition for jobs; files
   < 4 GB each (FAT32). Windows side: a small script copies a folder to IN, and results back from OUT.
   Engine work: batch loop over IN (no keyboard), per-job time/token limits, crash-safe OUT writes (write temp, then
   rename), power off when done. Fits after M8c; batched prefill (M9) makes long inputs practical.
3. **AI server on the network (M9).** A spare PC (or this laptop when not in use) boots the stick and serves the
   OpenAI-compatible API on the LAN; phones, laptops and coding tools use it. Always-on, nothing installed.
4. **Storage + AI box (Linux host).** A home/office NAS running Linux with the hosted build: files live there
   (SMB share), the model tags, describes, OCRs and indexes them in the background, and answers questions over them.
   Disks, file systems and sharing come free from Linux; bare metal stays a pure inference box (decision above).
   File help = the model proposes (names, tags, folders, summaries) into a sidecar index; it never moves or deletes
   files on its own.

### Application ideas (after M10, noted 2026-11-28)
Prerequisite for anything with photos: **M11 vision encoder** — Qwen3.5/3.8 are multimodal; the vision tower was dropped
in M2 and would be added the same way as M3/M4 (ref dump → layer checks). Text-search over a library also needs an
embedding model (small). Storage apps (NAS) should run on a normal Linux host (disk drivers, file systems, SMB come free);
bare metal stays a pure inference box. Photo cost on 27B: ~500 image tokens at ~8-12 tok/s ≈ 1 min/photo → a 10K backlog
≈ 1 week once, then new photos (few/day) are cheap → 27B for everything is feasible. Smaller models (4B/9B) = faster
backlog, weaker on fine detail, OCR, rare objects. Choice per user; can re-tag later with 27B.
1. Private photo library: captions, tags, search by sentence ("dog on beach 2023"), OCR of receipts/documents, duplicates.
   Faces: use a dedicated small face-embedding model (LLMs are poor at identity matching).
2. Document assistant: ask questions over your own PDFs/notes/emails (embeddings + retrieval + 27B answer).
3. LAN coding assistant (M9/M10).
4. Smart-home control by plain language (tool calls into Home Assistant).
5. Camera event descriptions ("person at the door with a parcel") from motion snapshots — small vision model for latency.
6. Offline family tutor / chat — no account, no cloud, nothing leaves the house.

### Later stage: GPU + RAM (2026-12-02: project is not CPU-only; this laptop has no usable GPU)
- GPU offload: 27B does not fit a small GPU; would speed prompt reading most, decode little; needs CUDA/Vulkan + an OS.
  MoE variant: attention/router on GPU, experts in RAM. Start when GPU hardware is available. Without an OS this needs our
  own GPU driver (open-docs GPUs such as AMD/Intel are far more practical than NVIDIA); hosted (Linux) first.
