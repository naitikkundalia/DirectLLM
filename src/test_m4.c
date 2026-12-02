/* test_m4.c — hosted test: every layer (DeltaNet + full attn) and end-to-end greedy vs HF refs.
 * usage: test_m4 <model.dlm> <ref_dir> <out_dir> [exact] [n_gen]
 *  A) per layer: feed ref L{l-1}.out (L0: embed.bin) into layer l -> <out>/L{l}.out.bin
 *     (+ deep dumps of L0 and L3)
 *  B) end to end from tokens.bin -> <out>/e2e/{embed,final_norm,logits}.bin, then greedy
 *     continuation -> <out>/e2e/greedy.bin
 * then: python3 tools/compare.py ref <out_dir> ... ; compare.py ref <out_dir>/e2e ... */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "engine.h"

static char g_dir[512];
static int g_tok, g_e2e;

static void hook(int layer, const char *name, const float *p, int n) {
    char path[600];
    if (g_e2e) {
        if (layer >= 0) return;
        snprintf(path, sizeof path, "%s/%s.bin", g_dir, name);
    } else {
        if (layer < 0) return;
        if (strcmp(name, "out") != 0 && layer != 0 && layer != 3) return;
        snprintf(path, sizeof path, "%s/L%d.%s.bin", g_dir, layer, name);
    }
    FILE *f = fopen(path, g_tok == 0 ? "wb" : "ab");
    if (!f) { perror(path); exit(1); }
    fwrite(p, 4, n, f);
    fclose(f);
}

static void *load_file(const char *dir, const char *name, size_t *bytes) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = malloc(sz);
    if (fread(p, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *bytes = sz;
    return p;
}

static uint32_t argmax(const float *v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.dlm ref_dir out_dir [exact] [n_gen]\n", argv[0]); return 2; }
    const char *ref = argv[2], *out = argv[3];
    int n_gen = 64;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "exact")) dlm_exact_gemv = 1;
        else n_gen = atoi(argv[i]);
    }
    mkdir(out, 0755);
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat st; fstat(fd, &st);
    void *map = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    static dlm_model m;
    int rc = engine_init(&m, map, st.st_size);
    if (rc) { printf("engine_init: rc=%d FAIL\n", rc); return 1; }
    const dlm_header *h = m.h;
    printf("model: layers=%u (lin %d, full %d) lin k/v heads=%u/%u k/v dim=%u/%u conv=%u emb type=%u\n",
           h->n_layers, m.n_lin, m.n_full, h->lin_n_k_heads, h->lin_n_v_heads, h->lin_k_dim, h->lin_v_dim,
           h->conv_kernel, m.g[DLM_TOK_EMBD]->type);

    const uint32_t MS = 256;
    dlm_scratch s;
    float *sbuf = aligned_alloc(64, (engine_scratch_floats(&m, MS) * 4 + 63) & ~63ull);
    engine_scratch_bind(&m, &s, sbuf, MS);
    uint64_t nkv = engine_kv_floats(&m, MS), nc = engine_rs_conv_floats(&m), ns = engine_rs_ssm_floats(&m);
    dlm_kv kv = { calloc(nkv, 4), calloc(nkv, 4), MS };
    dlm_rs rs = { calloc(nc, 4), calloc(ns, 4) };
    float *x = malloc(h->dim * 4), *logits = malloc((size_t)h->vocab * 4);
    dlm_dump = hook;

    /* A) per-layer, ref inputs */
    snprintf(g_dir, sizeof g_dir, "%s", out);
    double t0 = now();
    for (uint32_t l = 0; l < h->n_layers; l++) {
        char name[64];
        if (l == 0) snprintf(name, sizeof name, "embed.bin");
        else snprintf(name, sizeof name, "L%u.out.bin", l - 1);
        size_t nb;
        float *in = load_file(ref, name, &nb);
        int T = (int)(nb / 4 / h->dim);
        for (g_tok = 0; g_tok < T; g_tok++) {
            memcpy(x, in + (size_t)g_tok * h->dim, h->dim * 4);
            if (h->layer_type[l] == DLM_LAYER_FULL) layer_full_attn(&m, l, x, g_tok, &kv, &s);
            else layer_linear_attn(&m, l, x, &rs, &s);
        }
        free(in);
    }
    printf("per-layer pass: %.2f s\n", now() - t0);

    /* B) end to end from tokens, fresh state */
    memset(kv.k, 0, nkv * 4); memset(kv.v, 0, nkv * 4);
    memset(rs.conv, 0, nc * 4); memset(rs.ssm, 0, ns * 4);
    snprintf(g_dir, sizeof g_dir, "%s/e2e", out);
    mkdir(g_dir, 0755);
    g_e2e = 1;
    size_t nb;
    int32_t *toks = load_file(ref, "tokens.bin", &nb);
    int T = (int)(nb / 4);
    t0 = now();
    for (g_tok = 0; g_tok < T; g_tok++) engine_forward(&m, toks[g_tok], g_tok, x, &kv, &rs, &s, logits);
    double tp = now() - t0;
    dlm_dump = 0;

    int32_t *gen = malloc(n_gen * 4);
    uint32_t pos = T;
    t0 = now();
    for (int i = 0; i < n_gen; i++) {
        gen[i] = (int32_t)argmax(logits, h->vocab);
        if (i + 1 < n_gen) engine_forward(&m, gen[i], pos++, x, &kv, &rs, &s, logits);
    }
    double tg = now() - t0;
    printf("prefill %d tok %.2f s, decode %d tok %.2f s (%.1f tok/s, 1 thread)\n",
           T, tp, n_gen - 1, tg, n_gen > 1 ? (n_gen - 1) / tg : 0.0);
    printf("first generated id %d (ref Paris = 11751) %s\n", gen[0], gen[0] == 11751 ? "PASS" : "FAIL");

    char path[600];
    snprintf(path, sizeof path, "%s/greedy.bin", g_dir);
    FILE *f = fopen(path, "wb"); fwrite(gen, 4, n_gen, f); fclose(f);
    int32_t *rg = load_file(ref, "greedy.bin", &nb);
    int nr = (int)(nb / 4), first = -1;
    for (int i = 0; i < nr && i < n_gen; i++) if (rg[i] != gen[i]) { first = i; break; }
    if (first < 0) printf("greedy %d tokens: identical to HF PASS\n", nr < n_gen ? nr : n_gen);
    else printf("greedy: first mismatch at %d (ours %d, HF %d) FAIL\n", first, gen[first], rg[first]);
    return 0;
}
