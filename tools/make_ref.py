#!/usr/bin/env python3
"""Dump reference tensors from HF Qwen3.5 (fp32, CPU) for DirectLLM verification.

Output (default ./ref):
  manifest.txt       one line per tensor: <file> <dtype> <dim0> <dim1> ...
  tokens.bin         int32 prompt ids
  embed.bin          f32 [T, hidden]  token embeddings (layer 0 input)
  L{i}.out.bin       f32 [T, hidden]  output of decoder layer i
  L{i}.<sub>.bin     f32              every submodule output inside layers given by --deep
  final_norm.bin     f32 [T, hidden]
  logits.bin         f32 [T, vocab]
  greedy.bin         int32 [N]        greedy continuation ids (--gen)
All files are raw little-endian, row-major.
"""
import argparse, os, sys
import numpy as np
import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--out", default="ref")
ap.add_argument("--deep", default="0,3", help="layers to dump every submodule of (first linear + first full attn)")
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(0)
os.makedirs(args.out, exist_ok=True)

import transformers
from transformers import AutoTokenizer, AutoConfig
print(f"transformers {transformers.__version__}, torch {torch.__version__}")

tok = AutoTokenizer.from_pretrained(args.model)
model = None
for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
    try:
        model = getattr(transformers, cls_name).from_pretrained(args.model, torch_dtype=torch.float32)
        print(f"loaded with {cls_name}")
        break
    except Exception as e:
        print(f"{cls_name} failed: {type(e).__name__}: {str(e)[:200]}")
if model is None:
    sys.exit("FAIL: could not load model (pip install -U transformers?)")
model.eval()

cfg = model.config
tcfg = getattr(cfg, "text_config", cfg)
n_layers = tcfg.num_hidden_layers

# locate the text decoder layer list (skip any vision tower)
layers_name, layers = None, None
for name, m in model.named_modules():
    if isinstance(m, nn.ModuleList) and len(m) == n_layers and name.endswith("layers") \
            and "visual" not in name and "vision" not in name:
        layers_name, layers = name, m
        break
if layers is None:
    sys.exit("FAIL: decoder layer list not found")
parent = model.get_submodule(layers_name.rsplit(".", 1)[0]) if "." in layers_name else model
print(f"layers: {layers_name} ({n_layers})")
print("layer types:", "".join("F" if hasattr(l, "self_attn") else "L" for l in layers),
      "(F=full attn, L=linear/DeltaNet)")

manifest = {}  # name -> line (a module called twice keeps its last output)
def save(name, t, dtype=np.float32):
    a = t.detach().to(torch.float32 if dtype == np.float32 else torch.int64).cpu().numpy().astype(dtype)
    if a.ndim >= 2 and a.shape[0] == 1:  # drop batch dim
        a = a[0]
    a = np.ascontiguousarray(a)
    a.tofile(os.path.join(args.out, name + ".bin"))
    manifest[name] = f"{name}.bin {'f32' if dtype == np.float32 else 'i32'} " + " ".join(map(str, a.shape))

def first_tensor(o):
    if torch.is_tensor(o):
        return o
    if isinstance(o, (tuple, list)):
        for x in o:
            if torch.is_tensor(x):
                return x
    return None

hooks = []
def hook_to(name):
    def fn(mod, inp, out):
        t = first_tensor(out)
        if t is not None and t.is_floating_point():
            save(name, t)
    return fn

emb = model.get_input_embeddings()
hooks.append(emb.register_forward_hook(hook_to("embed")))
for i, layer in enumerate(layers):
    hooks.append(layer.register_forward_hook(hook_to(f"L{i}.out")))
deep = {int(x) for x in args.deep.split(",") if x != ""}
for i in sorted(deep):
    for sub, m in layers[i].named_modules():
        if sub:
            hooks.append(m.register_forward_hook(hook_to(f"L{i}.{sub}")))
if hasattr(parent, "norm"):
    hooks.append(parent.norm.register_forward_hook(hook_to("final_norm")))

ids = tok(args.prompt, return_tensors="pt").input_ids
save("tokens", ids, np.int32)
print(f"prompt {args.prompt!r} -> {ids[0].tolist()}")

with torch.no_grad():
    out = model(input_ids=ids, use_cache=False)
for h in hooks:
    h.remove()
save("logits", out.logits)

# self-checks
logits = out.logits[0]
top = int(logits[-1].argmax())
print(f"next token: {top} {tok.decode([top])!r}")
fin = np.fromfile(os.path.join(args.out, "final_norm.bin"), np.float32) if hasattr(parent, "norm") else None
if fin is not None:
    lm = model.get_output_embeddings()
    re = lm(torch.from_numpy(fin.reshape(ids.shape[1], -1)))
    d = (re - logits).abs().max().item()
    print(f"check final_norm->lm_head reproduces logits: max diff {d:.2e} {'PASS' if d < 1e-3 else 'FAIL'}")
n_out = sum(1 for m in manifest if m.startswith("L") and m.endswith(".out"))
print(f"check layer outputs saved: {n_out}/{n_layers} {'PASS' if n_out == n_layers else 'FAIL'}")

if args.gen > 0:
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=args.gen, do_sample=False)
    new = g[0, ids.shape[1]:]
    save("greedy", new, np.int32)
    print(f"greedy {len(new)} tokens: {tok.decode(new)!r}")

with open(os.path.join(args.out, "manifest.txt"), "w") as f:
    f.write("\n".join(manifest.values()) + "\n")
print(f"saved {len(manifest)} tensors to {args.out}/")
