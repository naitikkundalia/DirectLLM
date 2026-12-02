/* test_m6.c — K-quant kernels + scaled models.
 *   test_m6 kern <model.dlm> [qref dir] [threads]
 *       per weight type in the file: C dequant vs gguf-py (qref, from tools/dequant_ref.py),
 *       NASM GEMV vs C reference on the same Q8_K activations, and vs fp32 activations (info).
 *   test_m6 gen <model.dlm> <prompt> <n> [threads] [exact]
 *       greedy: prompt + generated text to stdout (raw, for tools/cmp_gen.py), stats to stderr.
 *   test_m6 bench <model.dlm> <n> [threads]   decode speed only (stderr). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <math.h>
#include "engine.h"
#include "tokenizer.h"
#include "pool.h"
#include "load.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const char *tname(uint32_t t) {
    switch (t) { case 0: return "F32"; case 1: return "F16"; case 8: return "Q8_0"; case 11: return "Q3_K";
                 case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; case 23: return "IQ4_XS"; default: return "?"; }
}

static dlm_model m;
static const uint8_t *map;          /* the .dlm (weights: m.base) */
static dlm_scratch s;
static float *sbuf;

static void load(const char *path, uint32_t ms) {
    map = dlm_load(path, &m, 1);
    if (!map) { printf("load FAIL\n"); exit(1); }
    sbuf = aligned_alloc(64, (engine_scratch_floats(&m, ms) * 4 + 63) & ~63ull);
    engine_scratch_bind(&m, &s, sbuf, ms);
}

static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) / 16777216.f) * 2.f - 1.f; }

static int kern(const char *qref) {
    const dlm_header *h = m.h;
    const dlm_tensor *tt = (const dlm_tensor *)(map + h->off_tensors);
    int seen[32] = {0}, fails = 0;
    for (uint32_t i = 0; i < h->n_tensors; i++) {
        const dlm_tensor *t = &tt[i];
        if (t->n_dims != 2 || t->type >= 32 || seen[t->type] || t->type == DLM_F32) continue;
        seen[t->type] = 1;
        const uint64_t K = t->ne[0], R = t->ne[1] < 512 ? t->ne[1] : 512;
        const uint8_t *W = m.base + t->offset;
        const uint64_t rb = dlm_row_bytes(t->type, K);
        /* A) dequant vs gguf-py */
        if (qref) {
            char p[600]; snprintf(p, sizeof p, "%s/%s.bin", qref, tname(t->type));
            FILE *f = fopen(p, "rb");
            uint32_t hd[4];
            if (!f || fread(hd, 4, 4, f) != 4) { printf("%-5s dequant vs gguf-py: no ref %s FAIL\n", tname(t->type), p); fails++; }
            else {
                float *ref = malloc(hd[2] * hd[3] * 4), *y = malloc(hd[3] * 4);
                size_t got = fread(ref, 4, (size_t)hd[2] * hd[3], f);
                const dlm_tensor *rt = m.t[hd[0]][hd[1]];
                if (hd[0] == 0xFFFFFFFFu) rt = m.g[hd[1]];
                double md = 0, mr = 0;
                for (uint32_t r = 0; r < hd[2] && got; r++) {
                    dlm_dequant(rt->type, m.base + rt->offset + r * dlm_row_bytes(rt->type, hd[3]), y, hd[3]);
                    for (uint32_t c = 0; c < hd[3]; c++) {
                        double d = fabs(y[c] - ref[(size_t)r * hd[3] + c]);
                        if (d > md) md = d;
                        if (fabs(ref[(size_t)r * hd[3] + c]) > mr) mr = fabs(ref[(size_t)r * hd[3] + c]);
                    }
                }
                int ok = got && md <= 1e-6 * mr;
                printf("%-5s dequant vs gguf-py: %u rows, max diff %.2e (max |w| %.3f) %s\n", tname(rt->type), hd[2], md, mr, ok ? "PASS" : "FAIL");
                fails += !ok;
                free(ref); free(y);
                fclose(f);
            }
        }
        /* B) NASM GEMV vs C on identical Q8_K activations; C) vs fp32 activations */
        float *x = malloc(K * 4), *xd = malloc(K * 4), *w = malloc(K * 4), *out = malloc(R * 4);
        for (uint64_t c = 0; c < K; c++) x[c] = frand() * (1.f + (c % 7));   /* uneven magnitudes */
        int q8k = DLM_IS_Q8K(t->type);
        if (q8k) {   /* dequant of the activation quantization */
            uint8_t *xk = malloc(K / 256 * DLM_Q8K_BYTES);
            dlm_quantize_q8_K(x, xk, K);
            for (uint64_t b = 0; b < K / 256; b++) {
                float d; memcpy(&d, xk + b * DLM_Q8K_BYTES, 4);
                for (int c = 0; c < 256; c++) xd[b * 256 + c] = d * (int8_t)xk[b * DLM_Q8K_BYTES + 4 + c];
            }
            free(xk);
        } else memcpy(xd, x, K * 4);
        /* speed on the whole tensor (real memory traffic), correctness on the first R rows */
        float *outf = malloc(t->ne[1] * 4);
        double t0 = now();
        int reps = 0;
        do { matvec(t, m.base, x, outf, &s); reps++; } while (now() - t0 < 0.3);
        double sec = (now() - t0) / reps;
        free(outf);
        dlm_tensor sub = *t; sub.ne[1] = R;
        matvec(&sub, m.base, x, out, &s);
        double e_q = 0, e_f = 0, nq = 0;
        for (uint64_t r = 0; r < R; r++) {
            dlm_dequant(t->type, W + r * rb, w, K);
            double aq = 0, af = 0;
            for (uint64_t c = 0; c < K; c++) { aq += (double)w[c] * xd[c]; af += (double)w[c] * x[c]; }
            e_q += (out[r] - aq) * (out[r] - aq); e_f += (out[r] - af) * (out[r] - af); nq += af * af;
        }
        double rq = sqrt(e_q / nq), rf = sqrt(e_f / nq);
        int ok = q8k ? rq < 1e-5 : 1;
        printf("%-5s gemv %llux%llu: rel vs C(same act) %.1e, vs fp32 act %.1e | %llu rows %.1f GB/s %s\n", tname(t->type),
               (unsigned long long)R, (unsigned long long)K, rq, rf, (unsigned long long)t->ne[1],
               t->ne[1] * rb / sec / 1e9, ok ? "PASS" : "FAIL");
        fails += !ok;
        free(x); free(xd); free(w); free(out);
    }
    printf("kern: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}

static uint32_t argmax(const float *v, uint32_t n) { uint32_t b = 0; for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }

static int gen(const char *prompt, int n, int bench_only) {
    const dlm_header *h = m.h;
    static dlm_tok tk;
    const uint8_t *blob = map + h->off_tokenizer;
    uint64_t need = tok_mem_bytes(blob, h->tokenizer_bytes);
    if (!need || tok_init(&tk, blob, h->tokenizer_bytes, malloc(need))) { printf("tokenizer FAIL\n"); return 1; }
    const uint32_t MS = 4096;
    uint64_t nkv = engine_kv_floats(&m, MS);
    dlm_kv kv = { calloc(nkv, 4), calloc(nkv, 4), MS };
    dlm_rs rs = { calloc(engine_rs_conv_floats(&m), 4), calloc(engine_rs_ssm_floats(&m), 4) };
    float *x = malloc(h->dim * 4), *logits = malloc((size_t)h->vocab * 4);
    uint32_t ids[1024];
    int np = tok_encode(&tk, prompt, strlen(prompt), ids, 1024);
    if (np <= 0) { printf("encode FAIL\n"); return 1; }
    double t0 = now();
    for (int i = 0; i < np; i++) engine_forward(&m, ids[i], i, x, &kv, &rs, &s, i == np - 1 ? logits : 0);
    double tp = now() - t0;
    if (!bench_only) fwrite(prompt, 1, strlen(prompt), stdout);
    uint32_t tok = argmax(logits, h->vocab);
    t0 = now();
    for (int k = 0; k < n; k++) {
        if (k < 8 && !bench_only) {   /* top1 - top2 logit margin: small = near-tie, flips are noise */
            float m2 = -1e30f;
            for (uint32_t i = 0; i < h->vocab; i++) if (i != tok && logits[i] > m2) m2 = logits[i];
            fprintf(stderr, "tok %d id %u margin %.3f\n", k, tok, logits[tok] - m2);
        }
        uint32_t len; const uint8_t *b = tok_decode(&tk, tok, &len);
        if (!bench_only && b) fwrite(b, 1, len, stdout);
        fflush(stdout);
        if (tok == h->eos_id) break;
        if (k == n - 1) break;
        engine_forward(&m, tok, np + k, x, &kv, &rs, &s, logits);
        tok = argmax(logits, h->vocab);
    }
    double td = now() - t0;
    if (!bench_only) printf("\n");
    fprintf(stderr, "prefill %d tok %.2f tok/s | decode %d tok %.2f tok/s\n", np, np / tp, n - 1, (n - 1) / td);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: see top of test_m6.c\n"); return 2; }
    const char *mode = argv[1];
    int th = 4;
    if (!strcmp(mode, "kern")) {
        if (argc > 4) th = atoi(argv[4]);
        load(argv[2], 16);
        th = pool_start(th);
        printf("threads=%d\n", th);
        return kern(argc > 3 && strcmp(argv[3], "-") ? argv[3] : 0);
    }
    if (!strcmp(mode, "gen") && argc >= 5) {
        if (argc > 5) th = atoi(argv[5]);
        if (argc > 6 && !strcmp(argv[6], "exact")) dlm_exact_gemv = 1;
        load(argv[2], 4096);
        fprintf(stderr, "threads=%d\n", pool_start(th));
        return gen(argv[3], atoi(argv[4]), 0);
    }
    if (!strcmp(mode, "top") && argc >= 4) {   /* top-2 logits per position (format = tools/llama_top.c) */
        if (argc > 4 && !strcmp(argv[4], "exact")) dlm_exact_gemv = 1;
        load(argv[2], 4096);
        pool_start(th);
        static dlm_tok tk;
        const uint8_t *blob = map + m.h->off_tokenizer;
        if (tok_init(&tk, blob, m.h->tokenizer_bytes, malloc(tok_mem_bytes(blob, m.h->tokenizer_bytes)))) return 1;
        uint64_t nkv = engine_kv_floats(&m, 4096);
        dlm_kv kv = { calloc(nkv, 4), calloc(nkv, 4), 4096 };
        dlm_rs rs = { calloc(engine_rs_conv_floats(&m), 4), calloc(engine_rs_ssm_floats(&m), 4) };
        float *x = malloc(m.h->dim * 4), *lg = malloc((size_t)m.h->vocab * 4);
        static uint32_t ids[4096];
        const char *txt = argv[3];
        if (txt[0] == '@') {   /* text from a file (M8b long-context check) */
            FILE *f = fopen(txt + 1, "rb");
            if (!f) return 1;
            static char tb[1 << 20];
            tb[fread(tb, 1, sizeof tb - 1, f)] = 0; fclose(f); txt = tb;
        }
        int n = tok_encode(&tk, txt, strlen(txt), ids, 4096);
        if (n < 0) { fprintf(stderr, "text too long (> 4096 tokens)\n"); return 1; }
        for (int i = 0; i < n; i++) {
            engine_forward(&m, ids[i], i, x, &kv, &rs, &s, lg);
            uint32_t a = argmax(lg, m.h->vocab), b = a ? 0 : 1;
            for (uint32_t j = 0; j < m.h->vocab; j++) if (j != a && lg[j] > lg[b]) b = j;
            printf("pos %2d in %6u | top %6u %8.3f | 2nd %6u %8.3f | margin %.3f\n", i, ids[i], a, lg[a], b, lg[b], lg[a] - lg[b]);
        }
        return 0;
    }
    if (!strcmp(mode, "bench") && argc >= 4) {
        if (argc > 4) th = atoi(argv[4]);
        load(argv[2], 4096);
        fprintf(stderr, "threads=%d\n", pool_start(th));
        return gen("The history of the Roman Empire", atoi(argv[3]), 1);
    }
    fprintf(stderr, "bad args\n");
    return 2;
}
