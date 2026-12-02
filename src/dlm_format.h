/* DirectLLM weight file (.dlm) — written by tools/convert_gguf.py.
 * Little-endian. All offsets are absolute u64 file offsets, 64-byte aligned.
 * Layout: [header 256 B][tensor table n_tensors x 64 B][tokenizer blob][tensors...]
 * or, with DLM_FLAG_EXT_WEIGHTS: [header][table][tokenizer blob][weights path]; tensors stay in the GGUF
 * (offsets then follow GGUF alignment, 32 B; kernels use unaligned loads).
 * Tensor data is copied byte-for-byte from GGUF (ggml block layouts, ggml type ids),
 * ne[0] is the contiguous (row) dimension, as in ggml.
 * Value semantics follow llama.cpp's GGUF, not HF: tools/check_convert.py reports the
 * transform per kind (e.g. norm weights stored as 1+w, ssm_a stored as -exp(A_log)).
 * Freestanding: no libc. */
#ifndef DLM_FORMAT_H
#define DLM_FORMAT_H
#include <stdint.h>

#define DLM_MAGIC   0x314D4C44u   /* "DLM1" */
#define DLM_VERSION 1u
#define DLM_MAX_LAYERS 128

#define DLM_FLAG_TIED_EMB  1u     /* no OUTPUT tensor: lm_head = TOK_EMBD */
#define DLM_FLAG_ATTN_GATE 2u     /* attn_q rows = 2 * n_head * head_dim (query|gate per head) */
#define DLM_FLAG_EXT_WEIGHTS 4u   /* tensor offsets point into an external file (the source GGUF, no copy):
                                   * its path is a NUL-terminated string at off_wpath in this file,
                                   * file_size = that file's size */

enum dlm_layer_type { DLM_LAYER_LINEAR = 0, DLM_LAYER_FULL = 1 };

enum dlm_ggml_type {              /* subset of ggml_type ids */
    DLM_F32 = 0, DLM_F16 = 1, DLM_Q4_0 = 2, DLM_Q8_0 = 8,
    DLM_Q2_K = 10, DLM_Q3_K = 11, DLM_Q4_K = 12, DLM_Q5_K = 13, DLM_Q6_K = 14, DLM_IQ4_XS = 23,
    DLM_BF16 = 30
};

enum dlm_kind {
    /* global (layer = DLM_GLOBAL) */
    DLM_TOK_EMBD = 0, DLM_OUTPUT_NORM = 1, DLM_OUTPUT = 2,
    /* every layer */
    DLM_ATTN_NORM = 10, DLM_POST_NORM = 11, DLM_FFN_GATE = 12, DLM_FFN_UP = 13, DLM_FFN_DOWN = 14,
    /* full-attention layers */
    DLM_ATTN_Q = 20, DLM_ATTN_K = 21, DLM_ATTN_V = 22, DLM_ATTN_OUT = 23,
    DLM_ATTN_Q_NORM = 24, DLM_ATTN_K_NORM = 25,
    /* linear-attention (Gated DeltaNet) layers */
    DLM_LIN_QKVZ = 30,     /* rows [in_proj_qkv ; in_proj_z]: q,k (n_k*k_dim each), v, z (n_v*v_dim each) */
    DLM_LIN_Z = 31,        /* optional: z stored apart (parts had different quant types); then 30 = qkv only */
    DLM_LIN_BA = 32,       /* rows [in_proj_b ; in_proj_a]: beta (n_v), alpha (n_v) */
    DLM_LIN_A = 33,        /* optional: alpha stored apart (as DLM_LIN_Z); then 32 = beta only */
    /* NOTE: if n_k_heads != n_v_heads, llama.cpp reorders v-heads grouped->tiled in v, z,
     * beta, alpha, dt_bias, A and out_proj columns (conversion/qwen.py _reorder_v_heads). */
    DLM_LIN_CONV = 34,     /* conv1d weight, ne = [kernel, channels] */
    DLM_LIN_DT_BIAS = 35,  /* dt_bias */
    DLM_LIN_SSM_A = 36,    /* A (see transform note above) */
    DLM_LIN_NORM = 37,     /* gated RMSNorm weight, per head dim */
    DLM_LIN_OUT = 38,      /* out_proj */
    DLM_KIND_COUNT = 39
};

#define DLM_GLOBAL 0xFFFFFFFFu

typedef struct {                  /* 256 bytes */
    uint32_t magic, version;
    uint32_t n_layers, dim, ffn_dim, vocab;
    uint32_t n_head, n_head_kv, head_dim, rope_dim;      /* full attention */
    float    rope_theta, rms_eps;
    uint32_t lin_n_k_heads, lin_n_v_heads, lin_k_dim, lin_v_dim, conv_kernel;
    uint32_t flags;
    uint32_t bos_id, eos_id, n_tensors, max_seq;
    uint64_t off_tensors, off_tokenizer, tokenizer_bytes, file_size;
    uint8_t  layer_type[DLM_MAX_LAYERS];
    uint64_t off_wpath;           /* DLM_FLAG_EXT_WEIGHTS: weights path string offset; else 0 */
} dlm_header;

typedef struct {                  /* 64 bytes */
    uint32_t layer, kind, type, n_dims;
    uint64_t ne[4];
    uint64_t offset, nbytes;
} dlm_tensor;

/* Tokenizer blob (parsed in milestone 5):
 *   "TOK1", u32 n_tokens, u32 n_merges, u32 reserved,
 *   i32 token_type[n_tokens],
 *   n_tokens x (u32 len, bytes), n_merges x (u32 len, bytes),
 *   (u32 len, bytes) pre-tokenizer name, (u32 len, bytes) chat template */

typedef char dlm_header_size_check[sizeof(dlm_header) == 256 ? 1 : -1];
typedef char dlm_tensor_size_check[sizeof(dlm_tensor) == 64 ? 1 : -1];

#endif
