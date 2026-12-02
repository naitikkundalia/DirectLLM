# M8 bare-metal run: Qwen3.8-27B IQ4_XS booted from USB (UEFI, no OS)

Hardware: Intel Core i7-1165G7 laptop (4 cores / 8 threads, AVX2), 16 GB RAM, Secure Boot off,
model and self-test on a FAT32 USB 2 stick. All runs on 2026-11-29.

## Latest run: chat with token logging (M8b build)

The UEFI app was rebuilt (M8b) to log every token id fed to the model, plus its own top-2 logits wherever it
computed them, to `\DLM\CHAT.IDS` on the stick. This is the final session from that build.

*Screens are re-rendered from the real text (the chat from the decoded `CHAT.IDS`, the other screens from photos of the
laptop display), not camera photos. The log has no timing, so the per-reply speed line is not shown here.*

![Turn 1 on the UEFI console](img/m8-chat-1.png)

![Turn 2 on the UEFI console (first 62 lines of the reply)](img/m8-chat-2.png)

| Turn | Prompt | Result |
|---|---|---|
| 1 | "L shape pyramid with * upto N rows. in python" | Correct left-aligned and centered versions, with example output |
| 2 | "lets create python code to create login api and than curl request to send a username and password…" (SQLite, register endpoint, seed `admin` / `admin123`) | Complete Flask API (parameterized queries, hashed passwords, 400/401/409 codes, health check) plus 6 curl tests with expected responses. The code reads correctly; it has not been run. |

- 2,357 tokens in context (of 4,096); 2,260 positions with logits.
- `/greedy` mode: at every one of the 2,260 positions, the next token fed equals our top-1.
- Output stayed coherent and correct across the whole 2.3K-token context, which answers the quality concern from
  the earlier run below.
- 65 positions had a top-1/top-2 margin below 0.5. Those are the first ones to check against llama.cpp
  (`make test8b IDS=<path to CHAT.IDS>`, see the Makefile).
- The log records tokens, not timing, so this run adds no new speed numbers.

## Boot and self-test (typed out from photos of the screen)

![UEFI boot and self-test](img/m8-boot.png)

```
DirectLLM M8 (UEFI app)
cpu: AVX2 enabled, tsc 2.80 GHz
memory: 16053 MiB free (16024 MiB in 6 2M-aligned regions, largest 14086 MiB), weights need 13862 MiB
memory: context 4096 tokens (720 MiB state)
load: 13861 MiB from 5 file(s) in 893.3 s (16 MB/s), 55 chunks PASS
model: 64 layers, dim 5120, vocab 248320, GGUF weights
cpu: 8 logical (8 enabled), started 3 APs, 4 threads PASS
checksum: 74df0ae423bd5f11 over 13861 MiB (7.6 GB/s) PASS
tokenizer: prompt "The capital of France is" -> 5 ids PASS
greedy: Paris.
The capital of Germany is
greedy: 8/8 ids match (first mismatch -1), max logit diff 0.00e+00 PASS
speed: prompt 5 tok 1.57 tok/s, decode 7 tok 1.50 tok/s, 4 threads
selftest: ALL PASS
press any key within 10 s for chat (no key: power off)

DirectLLM chat: ctx 4096, temp 0.70. /reset, /greedy, /temp, /off (power off)
```

The 8 greedy tokens are bit-identical (logit diff 0) to the reference made by the hosted Linux build,
so the bare-metal build computes exactly the same numbers.

## Earlier run: first chat (M8 build, temp 0.7, no logging; from photos)

Exact screen text, typed out from the photos and rendered below.
Nothing is corrected. `…` marks where the photo frame cut off the right end of a line; those words are not known.

![Earlier chat on the UEFI console, from the photographed text](img/m8-earlier-chat.png)

| Prompt | Prompt speed | Reply | Reply speed | Context used |
|---|---|---|---|---|
| "can you tell me lion and mouse story. in which lion was trapped in some net." | 30 tok, 1.4 tok/s | 518 tok | 0.97 tok/s | 548 / 4096 |
| "write a python code to print a L triangle of * of n rows" | 27 tok, 1.0 tok/s | 58 tok | 0.92 tok/s | 633 / 4096 |

What went wrong, as it happened:
- **Story:** starts as the fable, then the lion's speech turns into long, repetitive, illogical rambling
  ("I do see you are only able of one work and have not any power…"), and the mouse never frees the lion.
  Odd wording and typos throughout ("be fallen", "misfortue", "a huntsmen").
- **Python:** the first answer is a single broken line (`for row_num, num in zip(rows + [1] , range(n+ 0, -n, 2))`,
  no body, `rows` undefined). The model then said "No wait that is not correct…" and the 58-token reply ended there.

This run sampled at temp 0.7. The later greedy run above gave correct code for the same kind of task and stayed
coherent for 2.3K tokens, so sampling is the main suspect. The engine itself is cleared only once the llama.cpp
cross-check (`make test8b IDS=…`) passes. Chat decode (~0.95 tok/s) is also slower than the self-test
(1.50 tok/s); see the M8b notes in [PLAN.md](../PLAN.md).
