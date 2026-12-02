#!/usr/bin/env python3
"""Reference dequant for test_m6: for each quantized type in a .dlm, take the first 2-D tensor of
that type, dequantize its first 4 rows with gguf-py (llama.cpp's own Python reference) and write
<out>/<TYPE>.bin = u32 layer, kind, rows, K, then f32[rows*K].
usage: dequant_ref.py <model.dlm> <out dir>"""
import os, struct, sys
import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize

TEN_FMT = "<IIII4QQQ"
dlm, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
with open(dlm, "rb") as f:
    hdr = f.read(256)
    n_tensors = struct.unpack_from("<I", hdr, 80)[0]
    off_t = struct.unpack_from("<Q", hdr, 88)[0]
    if struct.unpack_from("<I", hdr, 68)[0] & 4:        # DLM_FLAG_EXT_WEIGHTS: tensors live in the GGUF
        f.seek(struct.unpack_from("<Q", hdr, 248)[0])
        wpath = f.read(4096).split(b"\0")[0].decode()
    else:
        wpath = dlm
    w = open(wpath, "rb")
    f.seek(off_t)
    table = [struct.unpack(TEN_FMT, f.read(64)) for _ in range(n_tensors)]
    done = set()
    for layer, kind, ty, nd, ne0, ne1, _, _, off, nb in table:
        if nd != 2 or ty in done or ty == 0:
            continue
        done.add(ty)
        qt = QT(ty)
        rows = min(4, ne1)
        row_bytes = nb // ne1
        w.seek(off)
        raw = np.frombuffer(w.read(rows * row_bytes), dtype=np.uint8).reshape(rows, row_bytes)
        y = dequantize(raw, qt).astype(np.float32).reshape(rows, ne0)
        with open(os.path.join(out, f"{qt.name}.bin"), "wb") as g:
            g.write(struct.pack("<IIII", layer, kind, rows, ne0))
            g.write(y.tobytes())
        print(f"{qt.name}: layer {layer if layer != 0xFFFFFFFF else 'G'} kind {kind} K={ne0} rows={rows}")
