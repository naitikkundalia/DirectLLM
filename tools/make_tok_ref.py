#!/usr/bin/env python3
"""M5 references from HF: tokenizer ids for test strings + a long chat prompt with greedy reply.
Output (default ref/tok):
  cases.bin        u32 n; n x (u32 len, utf8 bytes, u32 n_ids, i32 ids[n_ids])
  chat_user.txt    the user message;  chat_system.txt  the system message
  chat_prompt.txt  apply_chat_template(..., add_generation_prompt=True) text
  chat_prompt.bin  i32 ids of that text
  chat_greedy.bin  i32 greedy reply ids (--gen, stops at <|im_end|>)
usage: python3 tools/make_tok_ref.py [--model Qwen/Qwen3.5-0.8B] [--gen 48]"""
import argparse, os, struct, sys, unicodedata
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
ap.add_argument("--out", default="ref/tok")
ap.add_argument("--gen", type=int, default=48)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--no-model", action="store_true", help="tokenizer cases only")
ap.add_argument("--no-think", action="store_true", help="enable_thinking=False (Qwen3.8 template; = our chat_format_turn)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.model)

CASES = [
    "", " ", "a", "Hello world", "Hello, world!", "  leading and trailing  ", "tabs\tand\t\ttabs",
    "line1\nline2\r\nline3\n\n\nline4", "   \n  \n", "trailing spaces   ", "x  \n  y",
    "I'm you're we've they'll he'd it's I'M YOU'RE", "don't 'tis 'sam", "1234567890 3.14159 -42 1e10",
    "foo_bar-baz.qux/quux\\corge", "!!!??? ... ---- ==== #### $$$ %%%", "(a+b)*c = d^2; x[i] {y}",
    "def f(x):\n    return x * 2  # comment\n\nprint(f(3))\n",
    "int main(void) {\n\tprintf(\"hi\\n\");\n\treturn 0;\n}\n",
    "<html><body class=\"x\">text &amp; more</body></html>",
    "héllo naïve café résumé Ñandú", "Привет, мир! Как дела?", "Γειά σου Κόσμε", "שלום עולם", "مرحبا بالعالم",
    "你好，世界！今天天气很好。", "日本語のテキストとカタカナ、ひらがな", "한국어 텍스트입니다", "ภาษาไทย ทดสอบ",
    "हिन्दी पाठ परीक्षण", "emoji 😀🎉👍🏽 👨‍👩‍👧 flags 🇮🇳🇫🇷", "math ∑∫√∞ ≤ ≥ ≠ → ←", "€100 £50 ¥1000 ₹500",
    "zero​width nbsp　ideographic", "mixed中文English混合123数字",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "<think>\n\n</think>\n\n", "a<|im_end|>b<tool_call>c",
    "<|im_start|> <|im_start|>x<|endoftext|>", "<not special> <|fake|>", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "The quick brown fox jumps over the lazy dog. " * 5,
    "https://example.com/path?query=1&b=2#frag user@example.org",
]
# a big mixed document: the chat template itself
tmpl = getattr(tok, "chat_template", None) or ""
if isinstance(tmpl, str) and tmpl:
    CASES.append(tmpl)

with open(f"{args.out}/cases.bin", "wb") as f:
    keep = [c for c in CASES if unicodedata.is_normalized("NFC", c)]
    f.write(struct.pack("<I", len(keep)))
    for c in keep:
        b = c.encode("utf-8")
        ids = tok(c, add_special_tokens=False)["input_ids"]
        f.write(struct.pack("<I", len(b)) + b + struct.pack("<I", len(ids)) + np.array(ids, "<i4").tobytes())
print(f"cases: {len(keep)} written ({len(CASES) - len(keep)} non-NFC skipped)")

SYSTEM = "You are a concise, helpful assistant."
USER = ("I am writing an inference engine for a hybrid language model in x86-64 assembly and C. "
        "It has three Gated DeltaNet layers followed by one full attention layer, repeated. "
        "The full attention layers use grouped query attention with an output gate, partial rotary "
        "embeddings on a quarter of each head, and a head dimension of 256. The linear attention layers "
        "keep a fixed-size recurrent state per head instead of a growing key-value cache, which makes "
        "long conversations cheap in memory. I verify every layer against reference tensors dumped from "
        "the Python implementation, and I compare greedy decoding token by token. "
        "Explain in three short bullet points why a recurrent state is cheaper than a KV cache for long contexts.")
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
kw = {"enable_thinking": False} if args.no_think else {}
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
ids = tok(text, add_special_tokens=False)["input_ids"]
for name, s in (("chat_system", SYSTEM), ("chat_user", USER), ("chat_prompt", text)):
    open(f"{args.out}/{name}.txt", "w", encoding="utf-8", newline="").write(s)
np.array(ids, "<i4").tofile(f"{args.out}/chat_prompt.bin")
print(f"chat prompt: {len(ids)} tokens")
if args.no_model:
    sys.exit(0)

import torch, transformers
torch.set_num_threads(args.threads)
model = None
for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
    try:
        model = getattr(transformers, cls_name).from_pretrained(args.model, torch_dtype=torch.float32)
        break
    except Exception as e:
        print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:200]}")
if model is None:
    sys.exit("FAIL: could not load model")
model.eval()
im_end = tok.convert_tokens_to_ids("<|im_end|>")
with torch.no_grad():
    lg = model(torch.tensor([ids])).logits[0].float()          # [T, vocab]
    top2 = lg.topk(2, dim=-1)
    np.array(top2.indices[:, 0].numpy(), "<i4").tofile(f"{args.out}/chat_argmax.bin")
    np.array((top2.values[:, 0] - top2.values[:, 1]).numpy(), "<f4").tofile(f"{args.out}/chat_margin.bin")
    lg[-1].numpy().astype("<f4").tofile(f"{args.out}/chat_last_logits.bin")
    print(f"per-position argmax/margin saved; last-position margin {float(top2.values[-1,0]-top2.values[-1,1]):.3f}")
    g = model.generate(torch.tensor([ids]), max_new_tokens=args.gen, do_sample=False, eos_token_id=im_end)
new = g[0, len(ids):].tolist()
np.array(new, "<i4").tofile(f"{args.out}/chat_greedy.bin")
print(f"greedy {len(new)} tokens: {tok.decode(new)!r}")
