/* test_m3.c — hosted test: full-attention layers vs HF refs.
 * usage: test_m3 <model.dlm> <ref_dir> <out_dir>
 * Feeds ref L{l-1}.out into each full-attn layer l, writes L{l}.out.bin (+ deep L3.* dumps)
 * to out_dir; then run: python3 tools/compare.py ref <out_dir> --tol ... */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "engine.h"

void gemv_q8_0(const void *W, const int8_t *xq, const float *xs, float *out, uint64_t K, uint64_t rows);

static const char *g_out;
static int g_tok, g_deep_layer = 3;

static void hook(int layer, const char *name, const float *p, int n) {
    int is_out = strcmp(name, "out") == 0;
    if (!is_out && layer != g_deep_layer) return;
    char path[512];
    snprintf(path, sizeof path, "%s/L%d.%s.bin", g_out, layer, name);
    FILE *f = fopen(path, g_tok == 0 ? "wb" : "ab");
    if (!f) { perror(path); exit(1); }
    fwrite(p, 4, n, f);
    fclose(f);
}

static float *load_ref(const char *dir, const char *name, size_t *n) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc(sz);
    if (fread(p, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *n = sz / 4;
    return p;
}

static float h2f(uint16_t h) {   /* hosted check only */
    int e = (h >> 10) & 31, f = h & 1023; float v;
    if (e == 0) v = ldexpf((float)f, -24); else v = ldexpf((float)(f | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

/* GEMV kernel vs exact dequant x fp32 on one weight matrix */
static void check_gemv(const dlm_model *m, dlm_scratch *s, const float *x) {
    const dlm_tensor *w = m->t[3][DLM_ATTN_Q];
    uint64_t K = w->ne[0], R = w->ne[1], nb = K / 32;
    float *ref = malloc(R * 4), *got = malloc(R * 4);
    const uint8_t *W = m->base + w->offset;
    for (uint64_t r = 0; r < R; r++) {
        double a = 0;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = W + (r * nb + b) * 34;
            float d = h2f(*(const uint16_t *)blk);
            for (int i = 0; i < 32; i++) a += (double)d * (int8_t)blk[2 + i] * x[b * 32 + i];
        }
        ref[r] = (float)a;
    }
    matvec(w, m->base, x, got, s);
    double md = 0, mr = 0;
    for (uint64_t r = 0; r < R; r++) { md = fmax(md, fabs(got[r] - ref[r])); mr = fmax(mr, fabs(ref[r])); }
    double rel = md / (mr + 1e-6);
    printf("gemv_q8_0 vs exact (%llux%llu): rel diff %.2e %s\n", (unsigned long long)R,
           (unsigned long long)K, rel, rel < 1e-2 ? "PASS" : "FAIL");
    free(ref); free(got);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.dlm ref_dir out_dir\n", argv[0]); return 2; }
    g_out = argv[3];
    if (argc > 4 && !strcmp(argv[4], "exact")) dlm_exact_gemv = 1;
    mkdir(g_out, 0755);
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat st; fstat(fd, &st);
    void *map = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    static dlm_model m;
    int rc = engine_init(&m, map, st.st_size);
    if (rc) { printf("engine_init: rc=%d FAIL\n", rc); return 1; }
    const dlm_header *h = m.h;
    printf("model: layers=%u dim=%u heads=%u/%u head_dim=%u rope_dim=%u theta=%g full=%d\n",
           h->n_layers, h->dim, h->n_head, h->n_head_kv, h->head_dim, h->rope_dim, h->rope_theta, m.n_full);

    const uint32_t MS = 64;
    dlm_scratch s;
    float *sbuf = aligned_alloc(64, (engine_scratch_floats(&m, MS) * 4 + 63) & ~63ull);
    engine_scratch_bind(&m, &s, sbuf, MS);
    dlm_kv kv = { calloc(engine_kv_floats(&m, MS), 4), calloc(engine_kv_floats(&m, MS), 4), MS };

    size_t n;
    float *in3 = load_ref(argv[2], "L3.input_layernorm.bin", &n);
    check_gemv(&m, &s, in3);
    free(in3);

    dlm_dump = hook;
    float *x = malloc(h->dim * 4);
    for (uint32_t l = 0; l < h->n_layers; l++) {
        if (h->layer_type[l] != DLM_LAYER_FULL) continue;
        if (l == 0) { printf("layer 0 is full-attn: needs embed input, skipped\n"); continue; }
        char name[64];
        snprintf(name, sizeof name, "L%u.out.bin", l - 1);
        float *in = load_ref(argv[2], name, &n);
        int T = (int)(n / h->dim);
        for (g_tok = 0; g_tok < T; g_tok++) {
            memcpy(x, in + (size_t)g_tok * h->dim, h->dim * 4);
            layer_full_attn(&m, l, x, g_tok, &kv, &s);
        }
        free(in);
    }
    printf("dumps written to %s\n", g_out);
    return 0;
}
