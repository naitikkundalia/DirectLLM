# DirectLLM

LLM inference with no operating system in the way: how far can the hardware go on its own?

DirectLLM is written in x86-64 assembly and freestanding C. It runs **Qwen3.8-27B** on a 4-core laptop, either
under Linux or booted straight from a USB stick as a UEFI app with no operating system. The CPU is the first
stage; GPU and more RAM come later.

It is written from scratch for the hybrid `qwen3_5` architecture used by Qwen3.5 / 3.6 / 3.8:

- 3 × Gated DeltaNet (linear attention) layers, then 1 × full-attention layer, repeated
- Full attention: GQA, head_dim 256, sigmoid output gate, partial RoPE (25%), theta 1e7
- DeltaNet: causal conv1d (k=4), L2-normed q/k, gated delta-rule fp32 state
- SiLU FFN, RMSNorm, 248K-token BPE tokenizer and chat template

## Aim

**Private AI on hardware you control.** Prompts and data stay on your own machine: no account, no cloud, no
internet connection. Nothing stands between the model and the silicon: hand-written kernels for the hot loops,
no framework, no runtime, and optionally no operating system.

1. **Try different things on the current laptop and record what really happens**, failures included.
2. **Make it repeatable on other hardware**, so that other machines (ours later, or yours, see
   [Try it on your hardware](#try-it-on-your-hardware)) can be compared with the same tests.
3. **Use it in real scenarios** once the experiments show where it works well, for example a private service
   that answers questions. A planned OpenAI-compatible API will let existing apps use it unchanged.

The 27B run is a **feasibility test**: can a 27B model run at all on a 4-core laptop with 16 GB of RAM? It can.
On this hardware memory bandwidth caps the speed and RAM caps the context, so the next steps are more RAM and,
later, a GPU, using the same engine.

## Results

Tested on an HP ENVY x360 13 laptop: Intel Core i7-1165G7 (4 cores / 8 threads, AVX2 + FMA), 16 GB RAM.
Hosted runs use Windows 11 + WSL2 Ubuntu; bare-metal runs boot from a FAT32 USB 2 stick. All runs use 4 threads
(one per core; 8 threads were ~28% slower). Every number below was measured; nothing is cherry-picked.

**Qwen3.8-27B (IQ4_XS, 14.5 GB) on bare metal:**
- **It runs:** all 64 layers in RAM, 4K-token context, loaded from the USB stick in 893 s.
- **It is exact:** the boot self-test is bit-identical to the Linux build, and the top-1 token agrees with
  llama.cpp at 21/21 checked positions.
- **Speed:** 1.50 tok/s decode in the self-test, 0.92–0.97 tok/s in chat; prompts 1.0–1.57 tok/s.
- **Quality:** a 2,357-token greedy chat was coherent and correct. An earlier chat at temperature 0.7 rambled
  and produced broken code. Both are shown below.

### Correctness

| Check | Result |
|---|---|
| Gated DeltaNet + full attention (0.8B) | all layers and 64 greedy tokens match Hugging Face |
| Tokenizer + chat template | 44/44 encodings and the template identical to Hugging Face |
| K-quant kernels (0.8B, 4B, 9B) | top-1 matches llama.cpp |
| Qwen3.8-27B IQ4_XS | top-1 21/21 vs llama.cpp, greedy output identical |
| Bare-metal boot (27B) | weight checksum, tokenizer and 8 greedy tokens bit-identical to the Linux build |

### Speed (decode, 4 threads)

| Model | Where | DirectLLM | llama.cpp | Notes |
|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | WSL2 | 25.0 tok/s | — | 12.7 tok/s on 1 thread |
| Qwen3.5-0.8B Q4_K_M | WSL2 | 34.1 tok/s | 41.9 tok/s | measured before later speed work |
| Qwen3.5-4B Q4_K_M | WSL2 | 8.68 tok/s | 9.27 tok/s | 94%; average of 5 alternating rounds, idle machine |
| Qwen3.5-9B Q4_K_M | WSL2 | 4.11 tok/s | 4.37 tok/s | 94%; same method |
| Qwen3.8-27B IQ4_XS | WSL2 | 0.05 tok/s | — | does not fit WSL's 13 GB: runs from disk, correctness only |
| Qwen3.8-27B IQ4_XS | bare metal | 1.50 tok/s | — | self-test; 0.92–0.97 tok/s in chat |

The laptop throttles under load (llama.cpp itself ranged 9.0 → 6.3 tok/s on 4B between runs), so the two engines
were run in alternating rounds.

### Bare metal: boot and self-test

![UEFI boot and self-test](docs/img/m8-boot.png)

### Chat, greedy (latest run)

Two turns, 2,357 tokens, taken from the token log the app writes to the stick. The Flask code has not been run.
The log has no timing, so no speed line is shown.

![Latest chat, turn 1](docs/img/m8-chat-1.png)

![Latest chat, turn 2 (first 62 lines of the reply)](docs/img/m8-chat-2.png)

### Chat, temperature 0.7 (first run): the failures

Shown uncorrected (`…` = cut off by the photo frame). The story rambles and repeats, and the mouse never frees
the lion. The Python answer is one broken line, then "No wait that is not correct…". The greedy run did not show
this, so sampling is the main suspect; a full cross-check against llama.cpp is still pending.

![First chat run, temperature 0.7](docs/img/m8-earlier-chat.png)

Screens are re-rendered from the real text, not photographed. More detail: [docs/m8-boot-log.md](docs/m8-boot-log.md).
Full development log: [PLAN.md](PLAN.md).

## Experiments

What we have tried and what really happened. A row is added for each new use case or machine.

| Date | Use case | Model / hardware | Result |
|---|---|---|---|
| 2026-11-29 | Offline chat on bare metal: story, simple Python, Flask login API | Qwen3.8-27B IQ4_XS, laptop (16 GB) | Runs at ~1 tok/s. Greedy: coherent and correct. Temperature 0.7: rambling story, broken code |

## Try it on your hardware

Results from other machines are welcome, especially different CPUs, more RAM, older desktops or servers.
Open an issue with the lines exactly as printed (please don't round or summarize):

```
Machine:     CPU model, cores/threads, RAM size and type (e.g. 32 GB DDR4-3200, dual channel)
Mode:        Linux / WSL2 / bare metal (UEFI)
Model:       e.g. Qwen3.5-0.8B Q8_0, Qwen3.8-27B IQ4_XS
Threads:     -j value used
Test output: the PASS/FAIL lines (make test4 / test6 / boot self-test)
Speed:       the speed line(s) as printed
Notes:       anything odd: throttling, load time, wrong answers
```

Each report is added to Experiments with credit.

## Use cases

**Works today:**
- Private, offline chat with a 27B model on an ordinary laptop.
- A dedicated AI machine from a USB stick: nothing installed, nothing written to the internal disk.
- Learning how a current LLM works: one small engine, tested layer by layer against Hugging Face and llama.cpp.

**To explore (not yet tried).** A 27B model should handle these, but none has been tested here; each moves to
Experiments once it is. At about 1 token per second, the best fits have **short output**, **no rush** (run as
a batch, e.g. overnight) and **private data**.

| Use case | Example | Needs |
|---|---|---|
| Pull data out of documents | invoices, forms, resumes → name, date, amount into a spreadsheet | — |
| Sort and label | emails, feedback, messages → category, sentiment, urgency | — |
| Check documents | "Does this contract have a penalty clause?" | — |
| Translate | letters, notices and manuals, including Hindi and other Indian languages | — |
| Explain private paperwork | medical reports, legal notices, bank statements in plain language (not professional advice) | — |
| Draft and teach | letters, notices, practice questions, explanations, offline in schools and remote areas | — |
| Ask your own documents | questions over your PDFs, notes and emails | faster prompt processing |
| Photo library | captions, tags, search by sentence, reading receipts | vision support |
| Hardware test | the bit-exact self-test flags faulty RAM, overheating or an unstable overclock | — |

**Not a good fit on this hardware:** anything needing instant answers (voice assistants, smart-home commands,
live camera alerts), long creative writing, and serious coding (the model writes simple code but lacks deep
expertise). Duplicate photos and face recognition are better done by dedicated tools.

**On quality:** a 4-bit model is not a frontier cloud model, and it can state wrong things confidently. We keep
4-bit as the floor, use greedy or low temperature for facts and structured output, and prefer answering from
given documents over answering from memory. Because the engine is checked against reference implementations,
a bad answer can be traced to the model or its settings rather than to an engine bug.

## Ways to run it

| Mode | How it works | Status |
|---|---|---|
| Background on Windows | runs in WSL2 next to normal work and reads Windows folders directly; small and medium models | works (chat) |
| Overnight job on bare metal | boot the stick, process a job folder on it, power off; read the results in Windows next morning | planned |
| Server on the local network | a spare PC boots the stick and serves an OpenAI-compatible API | planned |
| Storage + AI box | a Linux NAS tags, describes and indexes its files in the background | planned |

On bare metal the app cannot read the Windows drive (NTFS with BitLocker; firmware reads only FAT32) and never
writes to it, so job files travel on the USB stick. For file help, the model only suggests names, tags and
summaries; it never moves or deletes files on its own.

## More RAM, same model

The next hardware test keeps the same **Qwen3.8-27B at 4-bit**. The weights stay 14.5 GB, so extra RAM goes to
context and headroom, not speed (speed follows memory bandwidth).

| | Context | Runs under Windows (WSL2) | Speed |
|---|---|---|---|
| 16 GB (tested) | 4K tokens | no (does not fit) | measured above |
| 32 GB (to test) | much longer: about 64 KB per extra token | yes | about the same |
| Faster SSD (to test) | no change | no change | loads in about a minute instead of ~15; answers no faster |

Long prompts will stay slow until prompt processing is batched. The test laptop's RAM is most likely soldered,
so this test will probably run on a desktop.

## Known limitations

- **Speed:** big models are slow (see Results), and prompts are processed one token at a time today.
- **One architecture:** only the `qwen3_5` family, text only (no vision, no multi-token prediction yet).
- **CPU only so far:** x86-64 with AVX2 + FMA; no ARM or GPU support yet. A GPU without an OS needs our own GPU
  driver, a large job, especially for vendors with closed drivers.
- **Bare metal:** needs Secure Boot off, and has no networking yet.
- **Hosted build:** Linux / WSL2 only; no native Windows build.
- **27B quality:** not fully verified; the long-chat cross-check against llama.cpp is pending.

## Roadmap

| What | Why |
|---|---|
| Cross-check the full 27B chat against llama.cpp, position by position | settles the quality question |
| Same small model on WSL2 vs bare metal | measures what removing the OS gains |
| Idle cores halt instead of spinning | less heat and throttling; chat closer to self-test speed |
| Overnight job mode on bare metal | real batch work on the 27B without giving up Windows |
| Batched prompt processing | prompts are slow today |
| Local-network server (OpenAI-compatible API, API keys, TLS) | use it from any device and from apps |
| Multi-token prediction (the model's own draft head) | faster decode |
| Vision support (the models are multimodal) | photos, OCR, image questions |
| More RAM, then GPU + RAM | longer context, then much faster prompts and replies |

Results are added only once measured. Plans and estimates live in [PLAN.md](PLAN.md).

## Build

Linux or WSL2 (Ubuntu) on an x86-64 CPU with AVX2 + FMA:

```sh
sudo apt install build-essential nasm python3-venv
make                                # build/test_m3 … test_m6, build/chat
```

Model files are not included. Make a GGUF with llama.cpp (or download one), then convert and chat:

```sh
python3 tools/convert_gguf.py model.gguf model.dlm
./build/chat model.dlm -j 4
```

Test reference data (`ref/`) is not committed; regenerate it with `tools/make_ref.py` and
`tools/make_tok_ref.py`. The Makefile comments describe each `test*` target.

```
src/          engine (C), GEMV kernels (NASM), tokenizer, loader, thread pool, chat, tests
src/efi/      UEFI entry point, CPU setup, minimal UEFI headers
tools/        GGUF converter, reference generators, compare and benchmark scripts
```

**Dependencies.** Build: gcc, nasm (UEFI build: clang, lld). Running needs only a model file. Tests only:
Python with `transformers`, llama.cpp (`test6`, `test7`, `test8b`), QEMU + OVMF (`test8`).

## Make a bootable USB stick (bare metal)

**You need:** a UEFI PC with AVX2 + FMA (Intel Haswell / AMD Zen or newer); RAM larger than the model file plus
1–2 GB; a **FAT32** USB stick larger than the model files (USB 3 loads much faster than USB 2); and
`sudo apt install clang lld`.

**1. Build the app and the self-test tool**

```sh
make efi                            # build/efi/BOOTX64.EFI and build/mkselftest
```

**2. Convert the model.** Small model (under 4 GB): one file.

```sh
python3 tools/convert_gguf.py model.gguf model.dlm
```

Large model (over 4 GB, e.g. the 27B): FAT32 cannot hold files over 4 GB, so the `.dlm` keeps only the header
and tokenizer, and the GGUF is split into parts. Keep the GGUF's file name: the app finds the parts by it.

```sh
python3 tools/convert_gguf.py model.gguf model.dlm --ref
split -b 3G -d -a 3 model.gguf model.gguf.     # model.gguf.000, .001, ...
```

**3. Self-test reference (optional, recommended).** At boot the app checks the weights, the tokenizer and a few
greedy tokens against this file.

```sh
./build/mkselftest model.dlm SELFTEST.BIN "The capital of France is" 8 4
```

**4. Copy to the stick**

```
EFI/BOOT/BOOTX64.EFI        from build/efi/
DLM/MODEL.DLM               your model.dlm, renamed
DLM/SELFTEST.BIN            optional, from step 3
DLM/model.gguf.000 ...      large models only: all parts from step 2
```

In WSL, mount the stick first (e.g. drive E:): `sudo mkdir -p /mnt/e && sudo mount -t drvfs E: /mnt/e`.
For small models, `make usb8 MODEL8=model.dlm` instead builds a disk image (`~/m8/usb.img`; needs `mtools`,
`fdisk`) to write with `dd` or Rufus "DD image" mode. This erases the stick.

**5. Boot**

1. If Windows uses BitLocker, **save the recovery key first**: changing Secure Boot can make Windows ask for it.
2. In the firmware setup, turn **Secure Boot off**.
3. Pick the USB stick in the boot menu (HP: Esc then F9; often F12 or F11 elsewhere).
4. The app loads the model, runs the self-test and prints `selftest: ALL PASS`.
5. Press a key within 10 seconds to chat, or it powers off. Commands: `/greedy`, `/temp`, `/reset`, `/off`;
   Esc stops a reply. Conversations are logged as token ids to `\DLM\CHAT.IDS` on the stick.
6. Afterwards, turn **Secure Boot back on**.

Checklist with troubleshooting: [M8_LAPTOP.md](M8_LAPTOP.md).

## Acknowledgements

Inspired by [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev, which showed that LLM inference
in plain assembly is practical. DirectLLM uses no code from it; it was the starting idea and an early speed
baseline.

Built with the help of [Claude](https://claude.ai) (Anthropic) through Claude Code.

## License

MIT, see [LICENSE](LICENSE).
