# Build inside WSL2 from this folder: make && make test3
CC      = gcc
NASM    = nasm
ARCH    = -mavx2 -mfma -mf16c
CORE_CF = -O2 -g -Wall -Wextra -ffreestanding -fno-math-errno -fno-stack-protector $(ARCH)
HOST_CF = -O2 -g -Wall $(ARCH)
B       = build
CORE    = $(B)/engine.o $(B)/fmath.o $(B)/gemv_q8.o $(B)/gemv_qk.o $(B)/tokenizer.o
HOST    = $(B)/pool.o $(B)/load.o
MODEL  ?= $(HOME)/models/qwen3.5-0.8b-q8_0.dlm

all: $(B)/test_m3 $(B)/test_m4 $(B)/test_m5 $(B)/test_m6 $(B)/chat

$(B):
	mkdir -p $(B)
$(B)/%.o: src/%.c src/*.h | $(B)
	$(CC) $(CORE_CF) -c $< -o $@
$(B)/%.o: src/%.asm | $(B)
	$(NASM) -f elf64 $< -o $@
$(B)/pool.o: src/pool.c src/pool.h src/engine.h | $(B)
	$(CC) $(HOST_CF) -c $< -o $@
$(B)/load.o: src/load.c src/load.h src/engine.h src/dlm_format.h | $(B)
	$(CC) $(HOST_CF) -c $< -o $@
$(B)/test_m3: src/test_m3.c $(CORE) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm
$(B)/test_m4: src/test_m4.c $(CORE) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm
$(B)/test_m5: src/test_m5.c $(CORE) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm
$(B)/test_m6: src/test_m6.c $(CORE) $(HOST) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm -lpthread
$(B)/chat: src/chat.c $(CORE) $(HOST) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm -lpthread
# Unicode L/M/N ranges for the pre-tokenizer (committed; regenerate only on purpose)
src/unicode_tab.h: tools/gen_unicode.py
	python3 $< > $@
$(B)/tokenizer.o: src/tokenizer.c src/tokenizer.h src/unicode_tab.h | $(B)
	$(CC) $(CORE_CF) -c $< -o $@

PYTHON ?= $(HOME)/venv/bin/python

# 1) exact (fp32 activations): logic check, every tensor, tight tol
# 2) q8 (real fast path): layer outputs only; intermediates carry expected Q8 activation noise
test3: $(B)/test_m3
	@echo "== exact mode (logic, all tensors, tol 1e-2)"
	@./$(B)/test_m3 $(MODEL) ref $(B)/out3e exact | grep -v "^dumps"
	@$(PYTHON) tools/compare.py ref $(B)/out3e --tol 1e-2 --only L
	@echo "== q8 mode (fast path, layer outputs, tol 3e-2)"
	@./$(B)/test_m3 $(MODEL) ref $(B)/out3 | grep -E "gemv"
	@$(PYTHON) tools/compare.py ref $(B)/out3 --tol 3e-2 --only out.bin

# M4: all 24 layers (ref inputs) + end-to-end logits + 64 greedy tokens vs HF
# (e2e tol 3e-2: Q8 weight error accumulates over 24 layers; q8 mode checks only L*.out)
test4: $(B)/test_m4
	@echo "== exact mode (logic, all tensors, tol 1e-2)"
	@./$(B)/test_m4 $(MODEL) ref $(B)/out4e exact | tail -2
	@$(PYTHON) tools/compare.py ref $(B)/out4e --tol 1e-2 --only L | tail -1
	@$(PYTHON) tools/compare.py ref $(B)/out4e/e2e --tol 3e-2
	@echo "== q8 mode (fast path, tol 3e-2)"
	@./$(B)/test_m4 $(MODEL) ref $(B)/out4 | tail -3
	@$(PYTHON) tools/compare.py ref $(B)/out4 --tol 3e-2 --only out.bin | tail -1
	@$(PYTHON) tools/compare.py ref $(B)/out4/e2e --tol 3e-2

# M5: tokenizer vs HF ids (ref/tok from tools/make_tok_ref.py) + long chat prompt greedy vs HF
# exact: logic, greedy must equal HF. q8: Q8 activation noise flips near-ties (HF margin 0.229 at the
# last prompt position), so only confident (margin>1) argmax mismatches and logits (tol 6e-2) are checked.
test5: $(B)/test_m5
	@echo "== exact mode (logic, greedy = HF)"
	@./$(B)/test_m5 $(MODEL) ref/tok exact | grep -E "PASS|FAIL"
	@echo "== q8 mode (fast path)"
	@./$(B)/test_m5 $(MODEL) ref/tok | grep -E "prompt argmax|last-position|prefill"

# M6: K-quant kernels + scaled model vs llama.cpp (same GGUF).
#   make test6 MODEL6=~/models/x.dlm GGUF6=~/models/x.gguf
MODEL6 ?= $(HOME)/models/qwen3.5-0.8b-q4_k_m.dlm
GGUF6  ?= $(HOME)/models/qwen3.5-0.8b-q4_k_m.gguf
LLAMA  ?= $(HOME)/llama.cpp/build/bin
PROMPT ?= The capital of France is
NGEN   ?= 32
THREADS ?= 4
$(B)/llama_top: tools/llama_top.c | $(B)
	$(CC) -O2 $< -I$(LLAMA)/../../include -I$(LLAMA)/../../ggml/include -L$(LLAMA) -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA) -o $@
test6: $(B)/test_m6 $(B)/llama_top
	@LLAMA=$(LLAMA) PYTHON=$(PYTHON) NGEN=$(NGEN) PROMPT="$(PROMPT)" bash tools/test6.sh $(MODEL6) $(GGUF6) $(THREADS)

clean:
	rm -rf $(B)
.PHONY: all test3 test4 test5 test6 test7 clean

# M7: 27B (IQ4_XS, .dlm made with convert_gguf.py --ref). Tokenizer/template vs HF needs
#   python3 tools/make_tok_ref.py --model <HF 27B id> --out ref/tok27 --no-model --no-think   (tokenizer files only)
MODEL7 ?= $(HOME)/models/qwen3.8-27b-iq4_xs.dlm
GGUF7  ?= $(HOME)/models/qwen3.8-27b-iq4_xs.gguf
TOK7   ?= ref/tok27
NGEN7  ?= 16
test7: $(B)/test_m5 $(B)/test_m6 $(B)/llama_top
	@echo "== tokenizer + chat template vs HF"
	@./$(B)/test_m5 $(MODEL7) $(TOK7) tok | grep -E "PASS|FAIL"
	@echo "== kernels + top-1 vs llama.cpp"
	@LLAMA=$(LLAMA) PYTHON=$(PYTHON) NGEN=$(NGEN7) PROMPT="$(PROMPT)" bash tools/test6.sh $(MODEL7) $(GGUF7) $(THREADS)

# M8: UEFI app (clang + lld-link -> PE32+; NASM win64). Same clang flags build a hosted copy of the core for
# build/mkselftest, so the boot self-test reference is bit-comparable to the UEFI build.
CLANG  ?= clang
CL_CF   = -O2 -Wall -Wextra -ffreestanding -fno-math-errno -fno-stack-protector -mno-red-zone $(ARCH)
EFI_CF  = -target x86_64-unknown-windows $(CL_CF) -fshort-wchar -mno-stack-arg-probe
E       = $(B)/efi
CB      = $(B)/clang
$(E) $(CB):
	mkdir -p $@
$(E)/%.o: src/%.c src/*.h | $(E)
	$(CLANG) $(EFI_CF) -c $< -o $@
$(E)/%.o: src/efi/%.c src/efi/uefi.h src/*.h | $(E)
	$(CLANG) $(EFI_CF) -c $< -o $@
$(E)/%.obj: src/%.asm | $(E)
	$(NASM) -f win64 $< -o $@
$(E)/%.obj: src/efi/%.asm | $(E)
	$(NASM) -f win64 $< -o $@
$(E)/BOOTX64.EFI: $(E)/efi_main.o $(E)/engine.o $(E)/fmath.o $(E)/tokenizer.o $(E)/cpu.obj $(E)/gemv_q8.obj $(E)/gemv_qk.obj
	lld-link -subsystem:efi_application -entry:efi_entry -nodefaultlib -machine:x64 -out:$@ $^
$(CB)/%.o: src/%.c src/*.h | $(CB)
	$(CLANG) $(CL_CF) -c $< -o $@
$(B)/mkselftest: src/mkselftest.c $(CB)/engine.o $(CB)/fmath.o $(CB)/tokenizer.o $(B)/gemv_q8.o $(B)/gemv_qk.o $(HOST) | $(B)
	$(CC) $(HOST_CF) $^ -o $@ -lm -lpthread
efi: $(E)/BOOTX64.EFI $(B)/mkselftest

#   make test8 [MODEL8=~/models/x.dlm] [NGEN8=16]   (QEMU + OVMF + KVM, 4 cores, USB stick image in ~/m8)
MODEL8 ?= $(HOME)/models/qwen3.5-0.8b-iq4_xs.dlm
NGEN8  ?= 16
test8: efi
	@NGEN=$(NGEN8) PROMPT="$(PROMPT)" bash tools/test8.sh $(MODEL8)
# write a real USB stick image (raw, dd it or use Rufus "DD mode"): make usb8 MODEL8=... -> ~/m8/usb.img
usb8: efi
	@NGEN=$(NGEN8) PROMPT="$(PROMPT)" NOBOOT=1 bash tools/test8.sh $(MODEL8)
.PHONY: efi test8 usb8

# M8b: long-context top-1 vs llama.cpp.  make test8b (0.8B hosted)  |  make test8b IDS=/mnt/e/DLM/CHAT.IDS (27B chat log)
MODEL8B ?= $(HOME)/models/qwen3.5-0.8b-q8_0.dlm
GGUF8B  ?= $(HOME)/models/qwen3.5-0.8b-q8_0.gguf
test8b: $(B)/test_m6 $(B)/llama_top
	@if [ -n "$(IDS)" ]; then LLAMA=$(LLAMA) PYTHON=$(PYTHON) bash tools/test8b.sh chat $(GGUF7) "$(IDS)"; 	else LLAMA=$(LLAMA) PYTHON=$(PYTHON) bash tools/test8b.sh host $(MODEL8B) $(GGUF8B); fi
.PHONY: test8b
