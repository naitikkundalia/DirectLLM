/* mkselftest.c — write SELFTEST.BIN for the UEFI boot self-test (hosted; link with the clang-built core so the
 * greedy run is bit-comparable to the UEFI build).
 *   mkselftest <model.dlm> <out.bin> <prompt> <n_gen> [threads] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "engine.h"
#include "tokenizer.h"
#include "selftest.h"
#include "pool.h"
#include "load.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model.dlm out.bin prompt n_gen [threads]\n", argv[0]); return 2; }
    const char *prompt = argv[3];
    int n_gen = atoi(argv[4]);
    pool_start(argc > 5 ? atoi(argv[5]) : 4);
    static dlm_model m;
    const uint8_t *map = dlm_load(argv[1], &m, 0);
    if (!map) return 1;
    const dlm_header *h = m.h;
    st_head sh = { ST_MAGIC, 0, (uint32_t)n_gen, (uint32_t)strlen(prompt), h->file_size, 0, 0 };
    double t0 = now();
    st_sum cs = {0, 0};
    st_checksum(&cs, m.base, h->file_size);
    sh.sum_a = cs.a; sh.sum_b = cs.b;
    fprintf(stderr, "checksum %016llx %016llx over %llu bytes (%.1f s)\n", (unsigned long long)cs.a,
            (unsigned long long)cs.b, (unsigned long long)h->file_size, now() - t0);

    static dlm_tok tk;
    const uint8_t *blob = map + h->off_tokenizer;
    if (tok_init(&tk, blob, h->tokenizer_bytes, malloc(tok_mem_bytes(blob, h->tokenizer_bytes)))) return 1;
    uint32_t ids[1024];
    int n = tok_encode(&tk, prompt, sh.prompt_len, ids, 1024);
    if (n <= 0) { fprintf(stderr, "encode failed\n"); return 1; }
    sh.n_prompt = n;

    const uint32_t ctx = n + n_gen + 8;
    dlm_scratch s;
    engine_scratch_bind(&m, &s, aligned_alloc(64, (engine_scratch_floats(&m, ctx) * 4 + 63) & ~63ull), ctx);
    uint64_t nkv = engine_kv_floats(&m, ctx);
    dlm_kv kv = { calloc(nkv, 4), calloc(nkv, 4), ctx };
    dlm_rs rs = { calloc(engine_rs_conv_floats(&m), 4), calloc(engine_rs_ssm_floats(&m), 4) };
    float *x = malloc(h->dim * 4), *logits = malloc((size_t)h->vocab * 4);
    uint32_t *gen = malloc(n_gen * 4);
    float *gl = malloc(n_gen * 4);
    uint32_t pos = 0;
    for (int i = 0; i < n; i++) engine_forward(&m, ids[i], pos++, x, &kv, &rs, &s, i == n - 1 ? logits : 0);
    for (int g = 0; g < n_gen; g++) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < h->vocab; i++) if (logits[i] > logits[best]) best = i;
        gen[g] = best; gl[g] = logits[best];
        if (g + 1 < n_gen) engine_forward(&m, best, pos++, x, &kv, &rs, &s, logits);
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) { perror(argv[2]); return 1; }
    static const char pad[4];
    fwrite(&sh, sizeof sh, 1, f);
    fwrite(prompt, 1, sh.prompt_len, f);
    fwrite(pad, 1, (4 - sh.prompt_len % 4) % 4, f);
    fwrite(ids, 4, n, f);
    fwrite(gen, 4, n_gen, f);
    fwrite(gl, 4, n_gen, f);
    fclose(f);
    fprintf(stderr, "prompt %d ids, %d greedy ids:", n, n_gen);
    for (int g = 0; g < n_gen; g++) fprintf(stderr, " %u", gen[g]);
    fprintf(stderr, "\nwrote %s\n", argv[2]);
    return 0;
}
