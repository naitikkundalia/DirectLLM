/* engine.h — DirectLLM inference core. Freestanding: no libc; caller owns all memory. */
#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>
#include "dlm_format.h"

/* NASM kernels use the SysV ABI; the UEFI build (clang -target x86_64-unknown-windows) defaults to MS x64 */
#ifdef _WIN32
#define ASMABI __attribute__((sysv_abi))
#else
#define ASMABI
#endif

typedef struct {
    const dlm_header *h;
    const uint8_t    *base;                               /* tensor data: the .dlm, or the GGUF (EXT_WEIGHTS) */
    const uint8_t    *file;                               /* the .dlm (header, table, tokenizer) */
    const dlm_tensor *t[DLM_MAX_LAYERS][DLM_KIND_COUNT];  /* per-layer tensors */
    const dlm_tensor *g[3];                               /* globals: TOK_EMBD, OUTPUT_NORM, OUTPUT */
    int  full_idx[DLM_MAX_LAYERS];                        /* layer -> KV cache slot, -1 if linear */
    int  n_full;
    int  lin_idx[DLM_MAX_LAYERS];                         /* layer -> recurrent state slot, -1 if full */
    int  n_lin;
    float rope_inv_freq[256];                             /* rope_dim/2 entries */
} dlm_model;

typedef struct {                  /* scratch; sizes from engine_scratch_floats() */
    float *xn, *q, *k, *v, *att, *gate, *up, *tmp, *scores, *xs;
    float *ba, *dl;               /* DeltaNet: beta|alpha (2*n_v), delta row (v_dim) */
    int8_t *xq;
    uint8_t *xk;                  /* Q8_K activations: K/256 blocks of DLM_Q8K_BYTES */
} dlm_scratch;
#define DLM_Q8K_BYTES 292         /* ggml block_q8_K: f32 d, int8 qs[256], int16 bsums[16] */

typedef struct {                  /* DeltaNet recurrent state, per linear layer slot; zero = empty */
    float *conv;                  /* [n_lin][conv_kernel-1][conv_channels], oldest first */
    float *ssm;                   /* [n_lin][n_v][v_dim][k_dim] fp32 */
} dlm_rs;

typedef struct {                  /* KV cache: [n_full][max_seq][n_head_kv*head_dim] each */
    float *k, *v;
    uint32_t max_seq;
} dlm_kv;

/* Debug hook: called with named intermediate vectors (one token). NULL = off. */
extern void (*dlm_dump)(int layer, const char *name, const float *p, int n);
extern int dlm_exact_gemv;        /* debug: 1 = Q8_0 weights x fp32 activations in C (slow, exact) */

/* Thread hook (host sets it): run fn(ctx, i, n) for i = 0..n-1 in parallel, return when all done.
 * NULL = single thread. The engine splits GEMV rows and DeltaNet heads by (ith, nth). */
extern void (*dlm_parallel)(void (*fn)(void *ctx, int ith, int nth), void *ctx);

int  engine_init(dlm_model *m, const void *file, uint64_t size);   /* 0 = ok */
/* DLM_FLAG_EXT_WEIGHTS files: map the GGUF named at file + h->off_wpath and bind it (0 = ok) */
int  engine_bind_weights(dlm_model *m, const void *weights, uint64_t size);
#define DLM_IS_Q8K(t) (((t) >= DLM_Q3_K && (t) <= DLM_Q6_K) || (t) == DLM_IQ4_XS)  /* Q8_K activations */
uint64_t engine_scratch_floats(const dlm_model *m, uint32_t max_seq);
void engine_scratch_bind(const dlm_model *m, dlm_scratch *s, float *buf, uint32_t max_seq);
uint64_t engine_kv_floats(const dlm_model *m, uint32_t max_seq);    /* per K or V */
uint64_t engine_rs_conv_floats(const dlm_model *m);
uint64_t engine_rs_ssm_floats(const dlm_model *m);

/* x[dim] in/out: x = x + attn(norm(x)); x = x + ffn(norm(x)). Full-attention layers only (M3). */
void layer_full_attn(const dlm_model *m, int l, float *x, uint32_t pos, dlm_kv *kv, dlm_scratch *s);
void layer_linear_attn(const dlm_model *m, int l, float *x, dlm_rs *rs, dlm_scratch *s);
void embed_token(const dlm_model *m, uint32_t tok, float *x);
/* one token through all layers; logits[vocab] (NULL = skip lm_head). Dumps use layer -1. */
void engine_forward(const dlm_model *m, uint32_t tok, uint32_t pos, float *x,
                    dlm_kv *kv, dlm_rs *rs, dlm_scratch *s, float *logits);

/* building blocks (exposed for tests) */
void matvec(const dlm_tensor *w, const uint8_t *base, const float *x, float *out, dlm_scratch *s);
uint64_t dlm_row_bytes(uint32_t type, uint64_t n);                      /* 0 = unsupported */
void dlm_dequant(uint32_t type, const uint8_t *src, float *dst, uint64_t n); /* scalar reference */
void dlm_quantize_q8_K(const float *x, uint8_t *out, uint64_t K);
void rmsnorm(float *out, const float *x, const float *w, int n, float eps);
#endif
