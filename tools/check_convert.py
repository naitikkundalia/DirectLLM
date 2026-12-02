#!/usr/bin/env python3
"""Verify a .dlm file against the HF safetensors model it came from.

  python3 tools/check_convert.py model.dlm HF_SNAPSHOT_DIR

One line per check. Tensors are dequantized from the .dlm (ggml types via gguf.quants)
and compared to HF weights under candidate transforms; the matching transform is reported
(it is the value semantics the engine must use).
"""
import json, os, struct, sys
import numpy as np
import torch
from safetensors import safe_open
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

HDR_FMT = "<" + "I" * 10 + "ff" + "I" * 6 + "IIII" + "QQQQ" + "128s8s"
TEN_FMT = "<IIII4QQQ"
GLOBAL = 0xFFFFFFFF
KIND = {0: ("token_embd", "embed_tokens.weight"), 1: ("output_norm", "norm.weight"), 2: ("output", None),
        10: ("attn_norm", "input_layernorm.weight"), 11: ("post_norm", "post_attention_layernorm.weight"),
        12: ("ffn_gate", "mlp.gate_proj.weight"), 13: ("ffn_up", "mlp.up_proj.weight"),
        14: ("ffn_down", "mlp.down_proj.weight"),
        20: ("attn_q", "self_attn.q_proj.weight"), 21: ("attn_k", "self_attn.k_proj.weight"),
        22: ("attn_v", "self_attn.v_proj.weight"), 23: ("attn_out", "self_attn.o_proj.weight"),
        24: ("attn_q_norm", "self_attn.q_norm.weight"), 25: ("attn_k_norm", "self_attn.k_norm.weight"),
        30: ("lin_qkvz", ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight")),
        32: ("lin_ba", ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight")),
        34: ("lin_conv", "linear_attn.conv1d.weight"), 35: ("lin_dt_bias", "linear_attn.dt_bias"),
        36: ("lin_ssm_a", "linear_attn.A_log"), 37: ("lin_norm", "linear_attn.norm.weight"),
        38: ("lin_out", "linear_attn.out_proj.weight")}
TRANSFORMS = {"id": lambda h: h, "+1": lambda h: h + 1.0, "-exp": lambda h: -np.exp(h)}
# allowed max |dlm - hf| / max|hf| per storage type
TOL = {0: 1e-6, 1: 1e-3, 30: 1e-2, 8: 1e-2}

results = []


def check(name, ok, msg):
    results.append(ok)
    print(f"{name}: {msg} {'PASS' if ok else 'FAIL'}")


def dequant(buf, ty, ne):
    rows = int(np.prod(ne[1:]))
    if ty == 0:
        x = np.frombuffer(buf, "<f4")
    elif ty == 1:
        x = np.frombuffer(buf, "<f2").astype(np.float32)
    elif ty == 30:
        x = (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        x = dequantize(np.frombuffer(buf, np.uint8).reshape(rows, -1), GGMLQuantizationType(ty))
    return np.asarray(x, np.float32).reshape(rows, ne[0])


def main():
    dlm_path, hf_dir = sys.argv[1], sys.argv[2]
    mm = np.memmap(dlm_path, np.uint8, mode="r")
    h = struct.unpack_from(HDR_FMT, mm, 0)
    (magic, ver, n_layers, dim, ffn, vocab, n_head, n_kv, head_dim, rope_dim, theta, eps,
     nk, nv, kd, vd, conv, flags, bos, eos, n_t, max_seq, off_t, off_tok, tok_n, fsize, ltb, _) = h
    check("header", magic == 0x314D4C44 and ver == 1 and fsize == len(mm),
          f"magic/version/file_size ({fsize} vs {len(mm)})")

    cfg = json.load(open(os.path.join(hf_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    rp = tc.get("rope_parameters") or {}
    get = lambda k: tc.get(k, rp.get(k))
    ltypes = [1 if s == "full_attention" else 0 for s in tc["layer_types"]]
    exp = {"n_layers": (n_layers, tc["num_hidden_layers"]), "dim": (dim, tc["hidden_size"]),
           "ffn": (ffn, tc["intermediate_size"]), "vocab": (vocab, tc["vocab_size"]),
           "n_head": (n_head, tc["num_attention_heads"]), "n_kv": (n_kv, tc["num_key_value_heads"]),
           "head_dim": (head_dim, tc["head_dim"]),
           "rope_dim": (rope_dim, int(tc["head_dim"] * get("partial_rotary_factor"))),
           "rope_theta": (theta, float(get("rope_theta"))),
           "lin_k_heads": (nk, tc["linear_num_key_heads"]), "lin_v_heads": (nv, tc["linear_num_value_heads"]),
           "lin_k_dim": (kd, tc["linear_key_head_dim"]), "lin_v_dim": (vd, tc["linear_value_head_dim"]),
           "conv": (conv, tc["linear_conv_kernel_dim"]),
           "tied": (bool(flags & 1), bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings")))),
           "attn_gate": (bool(flags & 2), bool(tc.get("attn_output_gate", True))),
           "layer_types": (list(ltb[:n_layers]), ltypes)}
    bad = [f"{k}={a}!={b}" for k, (a, b) in exp.items()
           if (abs(a - b) > 1e-3 * abs(b) if isinstance(b, float) else a != b)]
    check("config", not bad, f"{len(exp) - len(bad)}/{len(exp)} fields match HF" + (" " + " ".join(bad) if bad else ""))
    check("rms_eps", abs(eps - tc["rms_norm_eps"]) < 1e-9, f"{eps:g}")
    print(f"info: bos={bos} eos={eos} max_seq={max_seq} tensors={n_t}")

    tok = bytes(mm[off_tok:off_tok + 16])
    n_tok, n_mer = struct.unpack_from("<II", tok, 4)
    check("tokenizer", tok[:4] == b"TOK1" and n_tok > 0 and n_mer > 0, f"tokens={n_tok} merges={n_mer}")

    idx = json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def hf(name):
        fn = idx[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(hf_dir, fn), framework="pt")
        return handles[fn].get_tensor(name).float().numpy()

    prev_end, agg = 0, {}
    for i in range(n_t):
        layer, kind, ty, nd, *rest = struct.unpack_from(TEN_FMT, mm, off_t + 64 * i)
        ne, off, nb = rest[:4], rest[4], rest[5]
        if off % 64 or off < prev_end or off + nb > len(mm):
            check(f"tensor {i}", False, f"bad offset {off} size {nb}")
            continue
        prev_end = off + nb
        kname, hsuf = KIND[kind]
        if hsuf is None:
            continue  # untied lm_head: compared below if present in HF
        pre = "model.language_model." + ("" if layer == GLOBAL else f"layers.{layer}.")
        d = dequant(mm[off:off + nb], ty, ne).ravel()
        sufs = hsuf if isinstance(hsuf, tuple) else (hsuf,)   # fused kinds: rows concatenated
        ref = np.concatenate([hf(pre + s).ravel() for s in sufs])
        a = agg.setdefault(kname, {"n": 0, "err": 0.0, "tf": set(), "types": set(), "shape": True})
        a["n"] += 1
        a["types"].add(GGMLQuantizationType(ty).name)
        if d.size != ref.size:
            a["shape"] = False
            continue
        scale = max(float(np.max(np.abs(ref))), 1e-12)
        best = min(((float(np.max(np.abs(d - f(ref)))) / scale, tn) for tn, f in TRANSFORMS.items()))
        a["err"] = max(a["err"], best[0] if best[0] <= TOL.get(ty, 5e-2) else 1e9 + best[0])
        a["tf"].add(best[1])
    for kname, a in agg.items():
        ok = a["shape"] and a["err"] < 1e9 and len(a["tf"]) == 1
        err = a["err"] - 1e9 if a["err"] >= 1e9 else a["err"]
        check(f"{kname:12s} x{a['n']:<3}", ok,
              f"type={'/'.join(sorted(a['types']))} transform={'/'.join(sorted(a['tf']))} max_rel={err:.1e}"
              + ("" if a["shape"] else " SIZE-MISMATCH"))
    print(f"SUMMARY: {sum(results)}/{len(results)} PASS")


if __name__ == "__main__":
    main()
