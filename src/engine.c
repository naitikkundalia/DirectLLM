/* engine.c — layer math in C; GEMV in NASM (gemv_q8.asm). Freestanding. */
#include "engine.h"
#include "fmath.h"

void (*dlm_dump)(int layer, const char *name, const float *p, int n) = 0;
int dlm_exact_gemv = 0;
#define DUMP(l, name, p, n) do { if (dlm_dump) dlm_dump((l), (name), (p), (n)); } while (0)

ASMABI void gemv_q8_0(const void *W, const int8_t *xq, const float *xs, float *out, uint64_t K, uint64_t rows);

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, f = h & 0x3FF, u;
    if (e == 0) {
        if (!f) u = s;
        else { e = 127 - 15 + 1; while (!(f & 0x400)) { f <<= 1; e--; } u = s | (e << 23) | ((f & 0x3FF) << 13); }
    } else if (e == 31) u = s | 0x7F800000 | (f << 13);
    else u = s | ((e + 127 - 15) << 23) | (f << 13);
    union { uint32_t u; float f; } c = { u };
    return c.f;
}

int engine_init(dlm_model *m, const void *file, uint64_t size) {
    const uint8_t *b = (const uint8_t *)file;
    const dlm_header *h = (const dlm_header *)b;
    if (size < sizeof(dlm_header) || h->magic != DLM_MAGIC || h->version != DLM_VERSION) return 1;
    const int ext = (h->flags & DLM_FLAG_EXT_WEIGHTS) != 0;
    if (h->n_layers > DLM_MAX_LAYERS || h->rope_dim / 2 > 256 || (!ext && h->file_size > size)) return 2;
    if (h->off_tensors + 64ull * h->n_tensors > size || h->off_tokenizer + h->tokenizer_bytes > size) return 2;
    if (ext && (h->off_wpath >= size || h->off_wpath < sizeof(dlm_header))) return 2;
    for (uint32_t l = 0; l < DLM_MAX_LAYERS; l++)
        for (int k = 0; k < DLM_KIND_COUNT; k++) m->t[l][k] = 0;
    m->g[0] = m->g[1] = m->g[2] = 0;
    m->h = h; m->base = ext ? 0 : b;                 /* ext: engine_bind_weights sets base */
    m->file = b;
    const uint64_t wsize = ext ? h->file_size : size;
    const dlm_tensor *tt = (const dlm_tensor *)(b + h->off_tensors);
    for (uint32_t i = 0; i < h->n_tensors; i++) {
        const dlm_tensor *t = &tt[i];
        if (t->offset + t->nbytes > wsize || t->kind >= DLM_KIND_COUNT) return 3;
        if (t->layer == DLM_GLOBAL) { if (t->kind < 3) m->g[t->kind] = t; }
        else if (t->layer < h->n_layers) m->t[t->layer][t->kind] = t;
    }
    m->n_full = 0;
    for (uint32_t l = 0; l < h->n_layers; l++)
        m->full_idx[l] = h->layer_type[l] == DLM_LAYER_FULL ? m->n_full++ : -1;
    m->n_lin = 0;
    for (uint32_t l = 0; l < h->n_layers; l++) {
        if (h->layer_type[l] == DLM_LAYER_FULL) { m->lin_idx[l] = -1; continue; }
        m->lin_idx[l] = m->n_lin++;
        static const int need[] = { DLM_LIN_QKVZ, DLM_LIN_BA, DLM_LIN_CONV, DLM_LIN_DT_BIAS,
                                    DLM_LIN_SSM_A, DLM_LIN_NORM, DLM_LIN_OUT };
        for (int i = 0; i < 7; i++) if (!m->t[l][need[i]]) return 4;
        for (int i = 2; i < 6; i++) if (m->t[l][need[i]]->type != DLM_F32) return 5;  /* small tensors f32 */
    }
    for (uint32_t i = 0; i < h->n_tensors; i++) {                  /* supported types, whole blocks per row */
        const dlm_tensor *t = &tt[i];
        uint64_t qk = t->type == DLM_Q8_0 ? 32 : DLM_IS_Q8K(t->type) ? 256 : 1;
        if (!dlm_row_bytes(t->type, qk) || t->ne[0] % qk) return 7;
    }
    if (!m->g[0] || !m->g[1]) return 6;
    /* inv_freq[i] = theta^(-2i/rope_dim) */
    double lt = f_log((double)h->rope_theta);
    for (uint32_t i = 0; i < h->rope_dim / 2; i++)
        m->rope_inv_freq[i] = (float)f_exp(-(2.0 * i / h->rope_dim) * lt);
    return 0;
}

int engine_bind_weights(dlm_model *m, const void *w, uint64_t wsize) {
    if (!(m->h->flags & DLM_FLAG_EXT_WEIGHTS)) return 1;
    if (wsize != m->h->file_size) return 2;          /* not the GGUF this .dlm was made from */
    m->base = (const uint8_t *)w;
    return 0;
}

static uint64_t scratch_big(const dlm_header *h) {
    uint64_t big = h->ffn_dim, qd = 2ull * h->n_head * h->head_dim;
    uint64_t qkvz = 2ull * h->lin_n_k_heads * h->lin_k_dim + 2ull * h->lin_n_v_heads * h->lin_v_dim;
    if (qd > big) big = qd;
    if (qkvz > big) big = qkvz;
    if (h->vocab > big) big = h->vocab;
    if (h->dim > big) big = h->dim;
    return (big + 31) & ~31ull;
}

uint64_t engine_scratch_floats(const dlm_model *m, uint32_t max_seq) {
    const dlm_header *h = m->h;
    uint64_t big = scratch_big(h);
    /* xn, tmp: dim; q, att, gate, up: big; k,v: kv; scores: max_seq; xs: big/32; ba: 2*n_v;
     * dl: v_dim; xq: big bytes (+ align) */
    uint64_t kvd = (uint64_t)h->n_head_kv * h->head_dim;
    return 2ull * h->dim + 4 * big + 2 * kvd + max_seq + big / 32 + 8 + 2ull * h->lin_n_v_heads
           + h->lin_v_dim + big / 4 + 96 + big / 256 * (DLM_Q8K_BYTES / 4) + 16;
}

void engine_scratch_bind(const dlm_model *m, dlm_scratch *s, float *p, uint32_t max_seq) {
    const dlm_header *h = m->h;
    uint64_t big = scratch_big(h);
    uint64_t kvd = (uint64_t)h->n_head_kv * h->head_dim;
    s->xn = p; p += h->dim;  s->tmp = p; p += h->dim;
    s->q = p; p += big;  s->att = p; p += big;  s->gate = p; p += big;  s->up = p; p += big;
    s->k = p; p += kvd;  s->v = p; p += kvd;  s->scores = p; p += max_seq;
    s->xs = p; p += big / 32 + 8;
    s->ba = p; p += 2ull * h->lin_n_v_heads;  s->dl = p; p += h->lin_v_dim;
    s->xq = (int8_t *)(((uintptr_t)p + 31) & ~(uintptr_t)31);
    s->xk = (uint8_t *)s->xq + big + 32;
}

uint64_t engine_kv_floats(const dlm_model *m, uint32_t max_seq) {
    return (uint64_t)m->n_full * max_seq * m->h->n_head_kv * m->h->head_dim;
}

static uint64_t conv_channels(const dlm_header *h) {
    return 2ull * h->lin_n_k_heads * h->lin_k_dim + (uint64_t)h->lin_n_v_heads * h->lin_v_dim;
}
uint64_t engine_rs_conv_floats(const dlm_model *m) {
    return (uint64_t)m->n_lin * (m->h->conv_kernel - 1) * conv_channels(m->h);
}
uint64_t engine_rs_ssm_floats(const dlm_model *m) {
    const dlm_header *h = m->h;
    return (uint64_t)m->n_lin * h->lin_n_v_heads * h->lin_v_dim * h->lin_k_dim;
}

/* ---- primitives ---- */
void (*dlm_parallel)(void (*fn)(void *ctx, int ith, int nth), void *ctx) = 0;
static void par(void (*fn)(void *, int, int), void *ctx) { if (dlm_parallel) dlm_parallel(fn, ctx); else fn(ctx, 0, 1); }

ASMABI void gemv_q4_K(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows);
ASMABI void gemv_q5_K(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows);
ASMABI void gemv_q6_K(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows);
ASMABI void gemv_q3_K(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows);
ASMABI void gemv_iq4_xs(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows);

static void quantize_q8_0(const float *x, int8_t *q, float *d, uint64_t K) {
    for (uint64_t b = 0; b < K / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; i++) { float a = xb[i] < 0 ? -xb[i] : xb[i]; if (a > amax) amax = a; }
        float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
        d[b] = dd;
        for (int i = 0; i < 32; i++) {
            float v = xb[i] * id;
            q[b * 32 + i] = (int8_t)(int)(v + (v >= 0 ? 0.5f : -0.5f));
        }
    }
}

/* ggml quantize_row_q8_K_ref: block = f32 d, int8 qs[256], int16 bsums[16] (292 B) */
static int nearest_int(float f) {
    union { float f; int32_t i; } u = { f + 12582912.f };
    return (u.i & 0x007fffff) - 0x00400000;
}
void dlm_quantize_q8_K(const float *x, uint8_t *out, uint64_t K) {
    for (uint64_t b = 0; b < K / 256; b++, x += 256, out += DLM_Q8K_BYTES) {
        float mx = 0.f, amax = 0.f;
        for (int j = 0; j < 256; j++) { float a = x[j] < 0 ? -x[j] : x[j]; if (a > amax) { amax = a; mx = x[j]; } }
        float *d = (float *)out;
        int8_t *qs = (int8_t *)(out + 4);
        int16_t *bs = (int16_t *)(out + 260);
        if (!amax) { *d = 0.f; for (int j = 0; j < 256; j++) qs[j] = 0; for (int j = 0; j < 16; j++) bs[j] = 0; continue; }
        float is = -127.f / mx;
        for (int j = 0; j < 256; j++) { int v = nearest_int(is * x[j]); qs[j] = (int8_t)(v > 127 ? 127 : v); }
        for (int j = 0; j < 16; j++) { int s = 0; for (int i = 0; i < 16; i++) s += qs[j * 16 + i]; bs[j] = (int16_t)s; }
        *d = 1.f / is;
    }
}

/* bytes for n values (n a multiple of the block size); 0 = unsupported type */
uint64_t dlm_row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case DLM_F32: return n * 4;
    case DLM_F16: return n * 2;
    case DLM_Q8_0: return n / 32 * 34;
    case DLM_Q3_K: return n / 256 * 110;
    case DLM_Q4_K: return n / 256 * 144;
    case DLM_Q5_K: return n / 256 * 176;
    case DLM_Q6_K: return n / 256 * 210;
    case DLM_IQ4_XS: return n / 256 * 136;
    default: return 0;
    }
}

static void scale_min_k4(int j, const uint8_t *q, int *sc, int *mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

/* scalar dequant of n values (ggml dequantize_row_* semantics); reference for the NASM kernels */
void dlm_dequant(uint32_t type, const uint8_t *b, float *y, uint64_t n) {
    if (type == DLM_F32) { const float *f = (const float *)b; for (uint64_t i = 0; i < n; i++) y[i] = f[i]; return; }
    if (type == DLM_F16) { for (uint64_t i = 0; i < n; i++) y[i] = fp16_to_f32((uint16_t)(b[2 * i] | b[2 * i + 1] << 8)); return; }
    if (type == DLM_Q8_0) {
        for (uint64_t k = 0; k < n / 32; k++, b += 34) {
            float d = fp16_to_f32((uint16_t)(b[0] | b[1] << 8));
            for (int i = 0; i < 32; i++) *y++ = d * (float)(int8_t)b[2 + i];
        }
        return;
    }
    for (uint64_t k = 0; k < n / 256; k++) {
        if (type == DLM_Q4_K || type == DLM_Q5_K) {
            const int q5 = type == DLM_Q5_K;
            float d = fp16_to_f32((uint16_t)(b[0] | b[1] << 8)), dm = fp16_to_f32((uint16_t)(b[2] | b[3] << 8));
            const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + (q5 ? 48 : 16);
            for (int j = 0; j < 4; j++, ql += 32) {
                int s1, m1, s2, m2;
                scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
                for (int l = 0; l < 32; l++) {
                    int h1 = q5 && (qh[l] >> (2 * j) & 1) ? 16 : 0, h2 = q5 && (qh[l] >> (2 * j + 1) & 1) ? 16 : 0;
                    y[64 * j + l]      = d * s1 * ((ql[l] & 0xF) + h1) - dm * m1;
                    y[64 * j + 32 + l] = d * s2 * ((ql[l] >> 4) + h2) - dm * m2;
                }
            }
            b += q5 ? 176 : 144;
        } else if (type == DLM_Q6_K) {
            const uint8_t *ql = b, *qh = b + 128;
            const int8_t *sc = (const int8_t *)(b + 192);
            float d = fp16_to_f32((uint16_t)(b[208] | b[209] << 8));
            for (int h = 0; h < 2; h++, ql += 64, qh += 32, sc += 8)
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    y[128 * h + l]      = d * sc[is + 0] * (((ql[l] & 0xF) | ((qh[l] >> 0 & 3) << 4)) - 32);
                    y[128 * h + l + 32] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | ((qh[l] >> 2 & 3) << 4)) - 32);
                    y[128 * h + l + 64] = d * sc[is + 4] * (((ql[l] >> 4) | ((qh[l] >> 4 & 3) << 4)) - 32);
                    y[128 * h + l + 96] = d * sc[is + 6] * (((ql[l + 32] >> 4) | ((qh[l] >> 6 & 3) << 4)) - 32);
                }
            b += 210;
        } else if (type == DLM_Q3_K) {
            const uint8_t *hm = b, *q = b + 32, *s = b + 96;
            float d = fp16_to_f32((uint16_t)(b[108] | b[109] << 8));
            int sc[16];
            for (int j = 0; j < 16; j++) {
                int lo = j < 8 ? s[j] & 0xF : s[j - 8] >> 4;        /* low nibbles of bytes 0..7, then high */
                int hi = (s[8 + j % 4] >> (2 * (j / 4))) & 3;        /* 2 high bits from bytes 8..11 */
                sc[j] = (lo | hi << 4) - 32;
            }
            for (int h = 0; h < 2; h++, q += 32)
                for (int j = 0; j < 4; j++)
                    for (int l = 0; l < 32; l++) {
                        int v = (q[l] >> (2 * j) & 3) - ((hm[l] >> (4 * h + j) & 1) ? 0 : 4);
                        y[128 * h + 32 * j + l] = d * sc[8 * h + 2 * j + l / 16] * v;
                    }
            b += 110;
        } else if (type == DLM_IQ4_XS) {     /* f16 d @0, u16 scales_h @2, scales_l[4] @4, qs[128] @8 */
            static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
            float d = fp16_to_f32((uint16_t)(b[0] | b[1] << 8));
            uint32_t sh = b[2] | b[3] << 8;
            const uint8_t *q = b + 8;
            for (int ib = 0; ib < 8; ib++, q += 16) {
                int ls = ((b[4 + ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++) {
                    y[32 * ib + j]      = dl * kv[q[j] & 0xF];
                    y[32 * ib + j + 16] = dl * kv[q[j] >> 4];
                }
            }
            b += 136;
        } else {
            for (int i = 0; i < 256; i++) y[i] = 0.f;
        }
        y += 256;
    }
}

typedef struct { const uint8_t *W; const float *x; float *out; const dlm_scratch *s; uint64_t K, R, rb, chunk;
                 uint32_t type; uint32_t next; } mv_job;

static void mv_rows(const mv_job *j, uint64_t r0, uint64_t r1) {
    const uint8_t *W = j->W + r0 * j->rb;
    float *out = j->out + r0;
    uint64_t n = r1 - r0;
    if (dlm_exact_gemv || j->type == DLM_F32 || j->type == DLM_F16) {   /* fp32 activations, C */
        float buf[256];
        for (uint64_t r = 0; r < n; r++, W += j->rb) {
            float a = 0.f;
            for (uint64_t c0 = 0; c0 < j->K; c0 += 256) {
                uint64_t m = j->K - c0 < 256 ? j->K - c0 : 256;
                dlm_dequant(j->type, W + dlm_row_bytes(j->type, c0), buf, m);
                for (uint64_t i = 0; i < m; i++) a += buf[i] * j->x[c0 + i];
            }
            out[r] = a;
        }
        return;
    }
    switch (j->type) {
    case DLM_Q8_0: gemv_q8_0(W, j->s->xq, j->s->xs, out, j->K, n); break;
    case DLM_Q4_K: gemv_q4_K(W, j->s->xk, out, j->K, n); break;
    case DLM_Q5_K: gemv_q5_K(W, j->s->xk, out, j->K, n); break;
    case DLM_Q6_K: gemv_q6_K(W, j->s->xk, out, j->K, n); break;
    case DLM_Q3_K: gemv_q3_K(W, j->s->xk, out, j->K, n); break;
    case DLM_IQ4_XS: gemv_iq4_xs(W, j->s->xk, out, j->K, n); break;
    }
}

/* dynamic row chunks (atomic counter): a throttled or preempted core just takes fewer chunks */
static void mv_task(void *c, int ith, int nth) {
    mv_job *j = (mv_job *)c;
    (void)ith; (void)nth;
    for (;;) {
        uint64_t r0 = (uint64_t)__atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED) * j->chunk;
        if (r0 >= j->R) return;
        mv_rows(j, r0, r0 + j->chunk < j->R ? r0 + j->chunk : j->R);
    }
}

void matvec(const dlm_tensor *w, const uint8_t *base, const float *x, float *out, dlm_scratch *s) {
    mv_job j = { base + w->offset, x, out, s, w->ne[0], w->ne[1], dlm_row_bytes(w->type, w->ne[0]), 0, w->type, 0 };
    j.chunk = (j.R / 64 + 15) & ~15ull;              /* ~64 chunks per matrix, rows multiple of 16 */
    if (j.chunk < 16) j.chunk = 16;
    if (!dlm_exact_gemv) {
        if (w->type == DLM_Q8_0) quantize_q8_0(x, s->xq, s->xs, j.K);
        else if (DLM_IS_Q8K(w->type)) dlm_quantize_q8_K(x, s->xk, j.K);
    }
    par(mv_task, &j);
}

void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.f / f_sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

static const float *F32(const dlm_model *m, int l, int kind) {
    return (const float *)(m->base + m->t[l][kind]->offset);
}

/* NEOX-style partial RoPE on first rope_dim dims: pairs (i, i + rope_dim/2) */
static void rope(const dlm_model *m, float *v, uint32_t pos) {
    int half = m->h->rope_dim / 2;
    for (int i = 0; i < half; i++) {
        double sn, cs;
        f_sincos((double)pos * m->rope_inv_freq[i], &sn, &cs);
        float a = v[i], b = v[i + half];
        v[i] = a * (float)cs - b * (float)sn;
        v[i + half] = b * (float)cs + a * (float)sn;
    }
}

static float silu(float x) { return x / (1.f + f_expf(-x)); }
static float sigm(float x) { return 1.f / (1.f + f_expf(-x)); }
static float softplus(float x) { return x > 20.f ? x : (float)f_log(1.0 + f_exp((double)x)); }
static void ffn(const dlm_model *m, int l, float *x, dlm_scratch *s);

/* ---- full-attention layer (gated GQA, q/k per-head RMSNorm, partial RoPE) ---- */
void layer_full_attn(const dlm_model *m, int l, float *x, uint32_t pos, dlm_kv *kv, dlm_scratch *s) {
    const dlm_header *h = m->h;
    const int D = h->dim, HD = h->head_dim, NH = h->n_head, NKV = h->n_head_kv;
    const int kvd = NKV * HD, grp = NH / NKV;
    const float eps = h->rms_eps, scale = 1.f / f_sqrtf((float)HD);

    rmsnorm(s->xn, x, F32(m, l, DLM_ATTN_NORM), D, eps);
    DUMP(l, "input_layernorm", s->xn, D);
    matvec(m->t[l][DLM_ATTN_Q], m->base, s->xn, s->q, s);      /* per head: [query HD | gate HD] */
    DUMP(l, "self_attn.q_proj", s->q, 2 * NH * HD);
    matvec(m->t[l][DLM_ATTN_K], m->base, s->xn, s->k, s);
    DUMP(l, "self_attn.k_proj", s->k, kvd);
    matvec(m->t[l][DLM_ATTN_V], m->base, s->xn, s->v, s);
    DUMP(l, "self_attn.v_proj", s->v, kvd);

    /* split query/gate: query -> att (contiguous NH*HD), gate -> gate */
    const float *qn = F32(m, l, DLM_ATTN_Q_NORM), *kn = F32(m, l, DLM_ATTN_K_NORM);
    for (int hh = 0; hh < NH; hh++) {
        rmsnorm(s->att + hh * HD, s->q + hh * 2 * HD, qn, HD, eps);
        for (int i = 0; i < HD; i++) s->gate[hh * HD + i] = s->q[hh * 2 * HD + HD + i];
    }
    DUMP(l, "self_attn.q_norm", s->att, NH * HD);
    for (int hh = 0; hh < NKV; hh++) rmsnorm(s->k + hh * HD, s->k + hh * HD, kn, HD, eps);
    DUMP(l, "self_attn.k_norm", s->k, kvd);
    for (int hh = 0; hh < NH; hh++) rope(m, s->att + hh * HD, pos);
    for (int hh = 0; hh < NKV; hh++) rope(m, s->k + hh * HD, pos);

    /* append to cache */
    uint64_t slot = (uint64_t)m->full_idx[l] * kv->max_seq * kvd;
    float *Kc = kv->k + slot, *Vc = kv->v + slot;
    for (int i = 0; i < kvd; i++) { Kc[(uint64_t)pos * kvd + i] = s->k[i]; Vc[(uint64_t)pos * kvd + i] = s->v[i]; }

    /* attention per head; output into q buffer (reuse), then gate */
    float *o = s->q;
    for (int hh = 0; hh < NH; hh++) {
        const float *qh = s->att + hh * HD;
        int kh = hh / grp;
        float mx = -3.0e38f;
        for (uint32_t t = 0; t <= pos; t++) {
            const float *kt = Kc + (uint64_t)t * kvd + kh * HD;
            float a = 0.f;
            for (int i = 0; i < HD; i++) a += qh[i] * kt[i];
            a *= scale;
            s->scores[t] = a;
            if (a > mx) mx = a;
        }
        float sum = 0.f;
        for (uint32_t t = 0; t <= pos; t++) { s->scores[t] = f_expf(s->scores[t] - mx); sum += s->scores[t]; }
        float inv = 1.f / sum;
        float *oh = o + hh * HD;
        for (int i = 0; i < HD; i++) oh[i] = 0.f;
        for (uint32_t t = 0; t <= pos; t++) {
            const float *vt = Vc + (uint64_t)t * kvd + kh * HD;
            float p = s->scores[t] * inv;
            for (int i = 0; i < HD; i++) oh[i] += p * vt[i];
        }
        for (int i = 0; i < HD; i++) oh[i] *= sigm(s->gate[hh * HD + i]);
    }
    matvec(m->t[l][DLM_ATTN_OUT], m->base, o, s->tmp, s);
    DUMP(l, "self_attn.o_proj", s->tmp, D);
    DUMP(l, "self_attn", s->tmp, D);
    for (int i = 0; i < D; i++) x[i] += s->tmp[i];
    ffn(m, l, x, s);
}

/* x += SwiGLU FFN(post_norm(x)); dumps "out" */
static void ffn(const dlm_model *m, int l, float *x, dlm_scratch *s) {
    const dlm_header *h = m->h;
    const int D = h->dim;
    const float eps = h->rms_eps;
    rmsnorm(s->xn, x, F32(m, l, DLM_POST_NORM), D, eps);
    DUMP(l, "post_attention_layernorm", s->xn, D);
    const int F = h->ffn_dim;
    matvec(m->t[l][DLM_FFN_GATE], m->base, s->xn, s->gate, s);
    DUMP(l, "mlp.gate_proj", s->gate, F);
    matvec(m->t[l][DLM_FFN_UP], m->base, s->xn, s->up, s);
    DUMP(l, "mlp.up_proj", s->up, F);
    for (int i = 0; i < F; i++) s->gate[i] = silu(s->gate[i]);
    DUMP(l, "mlp.act_fn", s->gate, F);
    for (int i = 0; i < F; i++) s->gate[i] *= s->up[i];
    matvec(m->t[l][DLM_FFN_DOWN], m->base, s->gate, s->tmp, s);
    DUMP(l, "mlp.down_proj", s->tmp, D);
    DUMP(l, "mlp", s->tmp, D);
    for (int i = 0; i < D; i++) x[i] += s->tmp[i];
    DUMP(l, "out", x, D);
}

typedef struct { const dlm_model *m; int l; const float *cv, *z; float *o, *ssm; const float *ba; int next; } dn_job;

/* gated delta rule per v-head (heads split across threads). State M[j][i] (j: v dim, i: k dim).
 *   M *= exp(g);  d = (v - M k) * beta;  M += d k^T;  o = M q * scale
 * g = softplus(alpha + dt_bias) * A (A stored as -exp(A_log)).
 * k-head for v-head hv is hv % NK (llama.cpp tiled order).
 * Then gated RMSNorm per head: rmsnorm(o_head) * w * silu(z_head). */
static void dn_heads(void *c, int ith, int nth) {
    dn_job *j = (dn_job *)c;
    const dlm_model *m = j->m;
    const dlm_header *h = m->h;
    const int l = j->l, NK = h->lin_n_k_heads, NV = h->lin_n_v_heads;
    const int KD = h->lin_k_dim, VD = h->lin_v_dim, QK = NK * KD;
    const float eps = h->rms_eps, scale = 1.f / f_sqrtf((float)KD);
    const float *dtb = F32(m, l, DLM_LIN_DT_BIAS), *A = F32(m, l, DLM_LIN_SSM_A), *nw = F32(m, l, DLM_LIN_NORM);
    (void)ith; (void)nth;
    for (;;) {                                        /* dynamic: one head at a time */
        const int hv = (int)__atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (hv >= NV) break;
        const int hk = hv % NK;
        const float *q = j->cv + hk * KD, *k = j->cv + QK + hk * KD, *v = j->cv + 2 * QK + hv * VD;
        const float beta = sigm(j->ba[hv]);
        const float decay = f_expf(softplus(j->ba[NV + hv] + dtb[hv]) * A[hv]);
        float *M = j->ssm + (uint64_t)hv * VD * KD, *oh = j->o + hv * VD;
        for (int jj = 0; jj < VD; jj++) {
            float *Mj = M + (uint64_t)jj * KD, a = 0.f;
            for (int i = 0; i < KD; i++) { Mj[i] *= decay; a += Mj[i] * k[i]; }
            float d = (v[jj] - a) * beta, b = 0.f;
            for (int i = 0; i < KD; i++) { Mj[i] += d * k[i]; b += Mj[i] * q[i]; }
            oh[jj] = b * scale;
        }
        const float *z = j->z + hv * VD;
        rmsnorm(oh, oh, nw, VD, eps);
        for (int jj = 0; jj < VD; jj++) oh[jj] *= silu(z[jj]);
    }
}

/* ---- Gated DeltaNet layer (one token, recurrent form).
 * Semantics = llama.cpp qwen35.cpp + ggml gated_delta_net (CPU op). ---- */
void layer_linear_attn(const dlm_model *m, int l, float *x, dlm_rs *rs, dlm_scratch *s) {
    const dlm_header *h = m->h;
    const int D = h->dim, NK = h->lin_n_k_heads, NV = h->lin_n_v_heads;
    const int KD = h->lin_k_dim, VD = h->lin_v_dim, KS = h->conv_kernel;
    const int QK = NK * KD, VV = NV * VD, C = 2 * QK + VV;
    const float eps = h->rms_eps;
    const int slot = m->lin_idx[l];

    rmsnorm(s->xn, x, F32(m, l, DLM_ATTN_NORM), D, eps);
    DUMP(l, "input_layernorm", s->xn, D);
    float *qkvz = s->q;                                       /* [q QK | k QK | v VV | z VV] */
    matvec(m->t[l][DLM_LIN_QKVZ], m->base, s->xn, qkvz, s);
    if (m->t[l][DLM_LIN_Z]) matvec(m->t[l][DLM_LIN_Z], m->base, s->xn, qkvz + C, s);
    DUMP(l, "linear_attn.in_proj_qkv", qkvz, C);
    DUMP(l, "linear_attn.in_proj_z", qkvz + C, VV);
    matvec(m->t[l][DLM_LIN_BA], m->base, s->xn, s->ba, s);    /* [beta NV | alpha NV] */
    if (m->t[l][DLM_LIN_A]) matvec(m->t[l][DLM_LIN_A], m->base, s->xn, s->ba + NV, s);
    DUMP(l, "linear_attn.in_proj_b", s->ba, NV);
    DUMP(l, "linear_attn.in_proj_a", s->ba + NV, NV);

    /* causal depthwise conv1d over [state (KS-1) | current], then SiLU; shift state */
    const float *cw = F32(m, l, DLM_LIN_CONV);                 /* [C][KS], last tap = current token */
    float *cs = rs->conv + (uint64_t)slot * (KS - 1) * C;     /* [KS-1][C], oldest first */
    float *cv = s->att;
    for (int c = 0; c < C; c++) {
        const float *w = cw + (uint64_t)c * KS;
        float a = w[KS - 1] * qkvz[c];
        for (int k = 0; k < KS - 1; k++) a += w[k] * cs[(uint64_t)k * C + c];
        cv[c] = silu(a);
    }
    for (int k = 0; k < KS - 2; k++)
        for (int c = 0; c < C; c++) cs[(uint64_t)k * C + c] = cs[(uint64_t)(k + 1) * C + c];
    for (int c = 0; c < C; c++) cs[(uint64_t)(KS - 2) * C + c] = qkvz[c];

    /* L2-normalize q, k per head: x / sqrt(sum x^2 + eps) */
    for (int hh = 0; hh < 2 * NK; hh++) {
        float *p = cv + hh * KD, ss = 0.f;
        for (int i = 0; i < KD; i++) ss += p[i] * p[i];
        float r = 1.f / f_sqrtf(ss + eps);
        for (int i = 0; i < KD; i++) p[i] *= r;
    }

    /* gated delta rule + gated norm per v-head (see dn_heads) */
    dn_job dj = { m, l, cv, qkvz + C, s->up, rs->ssm + (uint64_t)slot * NV * VD * KD, s->ba, 0 };
    par(dn_heads, &dj);
    float *o = s->up;
    DUMP(l, "linear_attn.norm", o, VV);
    matvec(m->t[l][DLM_LIN_OUT], m->base, o, s->tmp, s);
    DUMP(l, "linear_attn.out_proj", s->tmp, D);
    DUMP(l, "linear_attn", s->tmp, D);
    for (int i = 0; i < D; i++) x[i] += s->tmp[i];
    ffn(m, l, x, s);
}

void embed_token(const dlm_model *m, uint32_t tok, float *x) {
    const dlm_tensor *e = m->g[DLM_TOK_EMBD];
    const uint64_t D = e->ne[0];
    const uint8_t *W = m->base + e->offset;
    dlm_dequant(e->type, W + (uint64_t)tok * dlm_row_bytes(e->type, D), x, D);
}

void engine_forward(const dlm_model *m, uint32_t tok, uint32_t pos, float *x,
                    dlm_kv *kv, dlm_rs *rs, dlm_scratch *s, float *logits) {
    const dlm_header *h = m->h;
    embed_token(m, tok, x);
    DUMP(-1, "embed", x, h->dim);
    for (uint32_t l = 0; l < h->n_layers; l++) {
        if (h->layer_type[l] == DLM_LAYER_FULL) layer_full_attn(m, l, x, pos, kv, s);
        else layer_linear_attn(m, l, x, rs, s);
    }
    rmsnorm(s->xn, x, (const float *)(m->base + m->g[DLM_OUTPUT_NORM]->offset), h->dim, h->rms_eps);
    DUMP(-1, "final_norm", s->xn, h->dim);
    if (!logits) return;
    const dlm_tensor *lm = m->g[DLM_OUTPUT] ? m->g[DLM_OUTPUT] : m->g[DLM_TOK_EMBD];
    matvec(lm, m->base, s->xn, logits, s);
    DUMP(-1, "logits", logits, h->vocab);
}
