#!/usr/bin/env python3
"""GGUF (llama.cpp, arch qwen35) -> DirectLLM .dlm. Format: src/dlm_format.h.

  python3 tools/convert_gguf.py --list  model.gguf             # show tensor-name patterns + metadata
  python3 tools/convert_gguf.py model.gguf out.dlm [--max-seq 4096] [--ref]

--ref: tensors stay in the GGUF (DLM_FLAG_EXT_WEIGHTS); the .dlm holds header, table, tokenizer and the
GGUF path (absolute). Needed for 27B (disk). Keep the GGUF where it is.

Tensor bytes are copied unchanged (any ggml type). Vision / MTP tensors are dropped.
Model dims come from tensor shapes; GGUF metadata is only cross-checked.
"""
import argparse, os, re, struct, sys, time
from collections import OrderedDict
import numpy as np
from gguf import GGUFReader

MAGIC, VERSION, GLOBAL = 0x314D4C44, 1, 0xFFFFFFFF
FLAG_TIED, FLAG_GATE, FLAG_EXT = 1, 2, 4
LINEAR, FULL = 0, 1
HDR_FMT = "<" + "I" * 10 + "ff" + "I" * 6 + "IIII" + "QQQQ" + "128sQ"
assert struct.calcsize(HDR_FMT) == 256
TEN_FMT = "<IIII4QQQ"
assert struct.calcsize(TEN_FMT) == 64

GLOBAL_KINDS = {"token_embd.weight": 0, "output_norm.weight": 1, "output.weight": 2}
# GGUF blk suffix -> kind (several spellings accepted where llama.cpp versions differ)
LAYER_KINDS = {
    "attn_norm.weight": 10, "post_attention_norm.weight": 11, "ffn_norm.weight": 11,
    "ffn_gate.weight": 12, "ffn_up.weight": 13, "ffn_down.weight": 14,
    "attn_q.weight": 20, "attn_k.weight": 21, "attn_v.weight": 22, "attn_output.weight": 23,
    "attn_q_norm.weight": 24, "attn_k_norm.weight": 25,
    "ssm_conv1d.weight": 34, "ssm_dt.bias": 35, "ssm_dt_bias": 35, "ssm_a": 36,
    "ssm_norm.weight": 37, "ssm_out.weight": 38,
}
# fused kinds: (kind, part) — parts are concatenated along rows (ne[1]) if stored separately
FUSED = {"attn_qkv_gate.weight": (30, -1), "attn_qkv.weight": (30, 0), "attn_gate.weight": (30, 1),
         "ssm_beta_alpha.weight": (32, -1), "ssm_beta.weight": (32, 0), "ssm_alpha.weight": (32, 1)}
COMMON = {10, 11, 12, 13, 14}
FULL_REQ = COMMON | {20, 21, 22, 23, 24, 25}
LIN_REQ = COMMON | {30, 32, 34, 35, 36, 37, 38}
SKIP = re.compile(r"^(v\.|mm\.|mtp|nextn)|\.nextn\.|mtp")


def field(r, key, default=None):
    f = r.fields.get(key)
    if f is None:
        return default
    v = f.parts[f.data[0]]
    if len(f.types) == 1 and f.types[0].name == "STRING":
        return bytes(v).decode("utf-8", "replace")
    return v[0].item() if hasattr(v[0], "item") else v[0]


def str_array(r, key):
    f = r.fields.get(key)
    return [] if f is None else [bytes(f.parts[i]) for i in f.data]


def ne_of(t):
    return [int(x) for x in t.shape]


class Entry:
    """One output tensor; several GGUF tensors are concatenated along rows (ne[1])."""
    def __init__(self, ts):
        self.ts = ts
        nes = [ne_of(t) for t in ts]
        self.type = ts[0].tensor_type
        if len(ts) > 1:
            assert all(t.tensor_type == self.type for t in ts), f"{ts[0].name}: mixed types, cannot fuse"
            assert all(len(n) == 2 and n[0] == nes[0][0] for n in nes), f"{ts[0].name}: ne0 differs"
            self.ne = [nes[0][0], sum(n[1] for n in nes)]
        else:
            self.ne = nes[0]
        self.n_bytes = sum(int(t.n_bytes) for t in ts)


def list_mode(r):
    arch = field(r, "general.architecture")
    print(f"arch={arch}  tensors={len(r.tensors)}")
    for k, f in r.fields.items():
        if k.startswith(("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
                         "tokenizer.chat_template")):
            continue
        try:
            print(f"  meta {k} = {field(r, k)}")
        except Exception:
            print(f"  meta {k} = <array>")
    seen = OrderedDict()
    for t in r.tensors:
        pat = re.sub(r"^blk\.\d+\.", "blk.N.", t.name)
        key = (pat, t.tensor_type.name, tuple(ne_of(t)))
        seen[key] = seen.get(key, 0) + 1
    for (pat, ty, ne), n in seen.items():
        print(f"  x{n:<3} {pat:40s} {ty:6s} {list(ne)}")


def convert(r, out_path, max_seq, ref=None):
    t0 = time.time()
    arch = field(r, "general.architecture")
    n_blocks = int(field(r, f"{arch}.block_count"))
    n_mtp = int(field(r, f"{arch}.nextn_predict_layers", 0) or 0)
    n_real = n_blocks - n_mtp                      # MTP blocks sit at the end: drop them
    glob, layers, parts, unknown, skipped = {}, {}, {}, [], 0
    for t in r.tensors:
        m = re.match(r"^blk\.(\d+)\.(.+)$", t.name)
        if m and int(m.group(1)) >= n_real:
            skipped += 1
        elif m and m.group(2) in LAYER_KINDS:
            layers.setdefault(int(m.group(1)), {})[LAYER_KINDS[m.group(2)]] = Entry([t])
        elif m and m.group(2) in FUSED:
            k, p = FUSED[m.group(2)]
            parts.setdefault((int(m.group(1)), k), {})[p] = t
        elif t.name in GLOBAL_KINDS:
            glob[GLOBAL_KINDS[t.name]] = Entry([t])
        elif SKIP.search(t.name):
            skipped += 1
        else:
            unknown.append(f"{t.name} {t.tensor_type.name} {ne_of(t)}")
    if unknown:
        sys.exit("FAIL unknown tensors (add to LAYER_KINDS):\n  " + "\n  ".join(unknown))
    for (l, k), ps in parts.items():
        if set(ps) not in ({-1}, {0, 1}):
            sys.exit(f"FAIL layer {l} kind {k}: inconsistent fused parts {sorted(ps)}")
        apart = set(ps) == {0, 1} and (ps[0].tensor_type != ps[1].tensor_type or
                 (ref and int(ps[1].data_offset) != int(ps[0].data_offset) + int(ps[0].n_bytes)))
        if apart:
            # mixed quant types (e.g. Q4_K_M bumps attn_qkv), or --ref and the parts are not adjacent
            # in the GGUF: store part 1 as kind k+1 (LIN_Z / LIN_A)
            layers.setdefault(l, {})[k] = Entry([ps[0]])
            layers[l][k + 1] = Entry([ps[1]])
        else:
            layers.setdefault(l, {})[k] = Entry([ps[p] for p in sorted(ps)])
    n_layers = len(layers)
    assert n_layers == n_real, f"{n_layers} layers found, block_count-nextn = {n_real}"
    assert sorted(layers) == list(range(n_layers)), "layer indices not contiguous"
    if n_layers > 128:
        sys.exit("FAIL more than 128 layers")

    # --- layer types + required tensors
    ltype = []
    for l in range(n_layers):
        ks = set(layers[l]) - {31, 33}          # optional split parts
        lt = FULL if 20 in ks else LINEAR
        req = FULL_REQ if lt == FULL else LIN_REQ
        if ks != req:
            sys.exit(f"FAIL layer {l}: missing {sorted(req - ks)} extra {sorted(ks - req)}")
        ltype.append(lt)
    full = [l for l in range(n_layers) if ltype[l] == FULL]
    lin = [l for l in range(n_layers) if ltype[l] == LINEAR]

    # --- dims from shapes (ggml ne: ne[0] = input / row length)
    dim, vocab = glob[0].ne
    ffn_dim = layers[0][12].ne[1]
    tied = 2 not in glob
    n_head = n_head_kv = head_dim = rope_dim = 0
    flags = FLAG_TIED if tied else 0
    if full:
        L = layers[full[0]]
        head_dim = L[24].ne[0]
        n_head = L[23].ne[0] // head_dim
        n_head_kv = L[21].ne[1] // head_dim
        q_rows = L[20].ne[1]
        if q_rows == 2 * n_head * head_dim:
            flags |= FLAG_GATE
        else:
            assert q_rows == n_head * head_dim, f"attn_q rows {q_rows}"
        rope_dim = int(field(r, f"{arch}.rope.dimension_count", 0) or 0)
        if not rope_dim:
            rope_dim = head_dim // 4
            print(f"WARN no rope.dimension_count, using head_dim/4 = {rope_dim}")
    n_k = n_v = k_dim = v_dim = conv_k = 0
    if lin:
        L = layers[lin[0]]
        n_v = L[36].ne[0]
        v_dim = L[37].ne[0]
        conv_k = L[34].ne[0]
        qkvz_rows = L[30].ne[1] + (L[31].ne[1] if 31 in L else 0)
        ba_rows = L[32].ne[1] + (L[33].ne[1] if 33 in L else 0)
        k_dim = int(field(r, f"{arch}.ssm.state_size", 0) or 0) or v_dim
        n_k = (qkvz_rows - 2 * n_v * v_dim) // (2 * k_dim)
        assert 2 * n_k * k_dim + 2 * n_v * v_dim == qkvz_rows, f"qkv+z rows {qkvz_rows}"
        assert ba_rows == 2 * n_v, f"beta+alpha rows {ba_rows}"
        g = field(r, f"{arch}.ssm.group_count")
        if g is not None and int(g) != n_k:
            print(f"WARN ssm.group_count={g} but shapes give n_k_heads={n_k}")

    rope_theta = float(field(r, f"{arch}.rope.freq_base", 0.0) or 0.0)
    rms_eps = float(field(r, f"{arch}.attention.layer_norm_rms_epsilon", 0.0) or 0.0)
    if not rope_theta or not rms_eps:
        sys.exit(f"FAIL missing metadata rope.freq_base={rope_theta} rms_eps={rms_eps}")
    for key, val in (("embedding_length", dim), ("feed_forward_length", ffn_dim),
                     ("attention.head_count", n_head), ("attention.head_count_kv", n_head_kv),
                     ("attention.key_length", head_dim), ("ssm.conv_kernel", conv_k)):
        m = field(r, f"{arch}.{key}")
        if m is not None and int(m) != val:
            print(f"WARN metadata {key}={m} but shapes give {val}")
    ctx = int(field(r, f"{arch}.context_length", 0) or 0)
    if max_seq is None:
        max_seq = min(ctx, 4096) if ctx else 4096
    bos = int(field(r, "tokenizer.ggml.bos_token_id", 0xFFFFFFFF) or 0)
    eos = int(field(r, "tokenizer.ggml.eos_token_id", 0xFFFFFFFF))

    # --- tensor order: globals, then each layer by kind
    order = [(GLOBAL, k, glob[k]) for k in sorted(glob)]
    for l in range(n_layers):
        order += [(l, k, layers[l][k]) for k in sorted(layers[l])]

    # --- tokenizer blob
    toks = str_array(r, "tokenizer.ggml.tokens")
    merges = str_array(r, "tokenizer.ggml.merges")
    tt = r.fields.get("tokenizer.ggml.token_type")
    ttypes = np.array([tt.parts[i][0] for i in tt.data], dtype="<i4") if tt else np.ones(len(toks), "<i4")
    assert len(toks) <= vocab and len(ttypes) == len(toks), f"tokens {len(toks)} vocab {vocab}"
    pre = (field(r, "tokenizer.ggml.pre", "") or "").encode()
    tmpl = (field(r, "tokenizer.chat_template", "") or "").encode()
    tb = [b"TOK1", struct.pack("<III", len(toks), len(merges), 0), ttypes.tobytes()]
    for s in toks + merges + [pre, tmpl]:
        tb += [struct.pack("<I", len(s)), s]
    tok_blob = b"".join(tb)

    al = lambda n: (n + 63) & ~63
    off_tensors = 256
    off_tok = al(off_tensors + 64 * len(order))
    pos = al(off_tok + len(tok_blob))
    table = []
    off_wpath = 0
    if ref:                                      # offsets into the GGUF; parts of a fused entry are adjacent
        flags |= FLAG_EXT
        wpath = ref.encode() + b"\0"
        off_wpath = pos
        for (l, k, e) in order:
            ne, nb = e.ne, e.n_bytes
            o = int(e.ts[0].data_offset)
            table.append(struct.pack(TEN_FMT, l, k, int(e.type), len(ne), *(ne + [1] * (4 - len(ne))), o, nb))
        file_size = os.path.getsize(ref)
        out_size = off_wpath + len(wpath)
    else:
        for (l, k, e) in order:
            ne, nb = e.ne, e.n_bytes
            table.append(struct.pack(TEN_FMT, l, k, int(e.type), len(ne), *(ne + [1] * (4 - len(ne))), pos, nb))
            pos = al(pos + nb)
        file_size = out_size = pos

    lt_bytes = bytes(ltype) + b"\0" * (128 - n_layers)
    hdr = struct.pack(HDR_FMT, MAGIC, VERSION, n_layers, dim, ffn_dim, vocab,
                      n_head, n_head_kv, head_dim, rope_dim, rope_theta, rms_eps,
                      n_k, n_v, k_dim, v_dim, conv_k, flags,
                      bos & 0xFFFFFFFF, eos & 0xFFFFFFFF, len(order), max_seq,
                      off_tensors, off_tok, len(tok_blob), file_size, lt_bytes, off_wpath)

    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(b"".join(table))
        f.seek(off_tok)
        f.write(tok_blob)
        types = {}
        for i, (l, k, e) in enumerate(order):
            types[e.type.name] = types.get(e.type.name, 0) + 1
            if ref:
                continue
            off = struct.unpack_from("<Q", table[i], 48)[0]
            f.seek(off)
            for t in e.ts:                       # fused parts: rows concatenate byte-wise
                mv = memoryview(np.ascontiguousarray(t.data)).cast("B")
                assert mv.nbytes == int(t.n_bytes), f"{t.name}: {mv.nbytes} != {t.n_bytes}"
                f.write(mv)
        if ref:
            f.seek(off_wpath)
            f.write(wpath)
        f.truncate(out_size)

    print(f"arch={arch} layers={n_layers} (full={len(full)} linear={len(lin)}) dim={dim} ffn={ffn_dim} vocab={vocab}")
    print(f"full-attn: heads={n_head}/{n_head_kv} head_dim={head_dim} rope_dim={rope_dim} theta={rope_theta:g} "
          f"gate={bool(flags & FLAG_GATE)} | linear: k_heads={n_k} v_heads={n_v} k_dim={k_dim} v_dim={v_dim} conv={conv_k}")
    print(f"tied={tied} eps={rms_eps:g} bos={bos} eos={eos} max_seq={max_seq} tokens={len(toks)} merges={len(merges)}")
    print(f"tensors={len(order)} skipped={skipped} types={types} size={out_size / 2**20:.1f} MiB{' (weights in GGUF)' if ref else ''} "
          f"time={time.time() - t0:.1f}s -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-seq", type=int)
    ap.add_argument("--ref", action="store_true", help="no tensor copy: small .dlm whose offsets point into the GGUF")
    a = ap.parse_args()
    r = GGUFReader(a.gguf)
    if a.list or not a.out:
        list_mode(r)
    else:
        convert(r, a.out, a.max_seq, os.path.abspath(a.gguf) if a.ref else None)


if __name__ == "__main__":
    main()
