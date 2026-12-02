/* test_m5.c — hosted test: tokenizer vs HF ids, decode round trip, chat template, and a long
 * chat prompt run end to end (greedy reply vs HF).
 * usage: test_m5 <model.dlm> <ref/tok dir> [exact|tok] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <math.h>
#include "engine.h"
#include "tokenizer.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void *load_file(const char *dir, const char *name, size_t *bytes) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *p = malloc(sz + 1);
    if (fread(p, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    p[sz] = 0;
    fclose(f);
    *bytes = sz;
    return p;
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static uint32_t argmax(const float *v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static void print_ids(const char *tag, const uint32_t *a, int n, int from) {
    printf("    %s:", tag);
    for (int i = from; i < n && i < from + 8; i++) printf(" %u", a[i]);
    printf("\n");
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.dlm ref/tok [exact]\n", argv[0]); return 2; }
    const char *ref = argv[2];
    if (argc > 3 && !strcmp(argv[3], "exact")) dlm_exact_gemv = 1;
    const int tok_only = argc > 3 && !strcmp(argv[3], "tok");   /* tokenizer + template only (no weights) */
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat st; fstat(fd, &st);
    uint8_t *map = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    static dlm_model m;
    if (engine_init(&m, map, st.st_size)) { printf("engine_init FAIL\n"); return 1; }
    const dlm_header *h = m.h;

    /* tokenizer init */
    double t0 = now();
    const uint8_t *blob = map + h->off_tokenizer;
    uint64_t need = tok_mem_bytes(blob, h->tokenizer_bytes);
    static dlm_tok tk;
    void *tmem = need ? malloc(need) : 0;
    int rc = tmem ? tok_init(&tk, blob, h->tokenizer_bytes, tmem) : -9;
    printf("tok_init: rc=%d tokens=%u merges=%u specials=%u mem=%.1f MB %.2f s %s\n", rc, tk.n_tokens,
           tk.n_merges, tk.n_special, need / 1048576.0, now() - t0, rc == 0 && tk.n_special == 33 ? "PASS" : "FAIL");
    /* 33 = HF's 26 added tokens + 7 GGUF-only audio/tts control tokens (248070..248076) */
    if (rc) return 1;

    /* A) encode cases vs HF + decode round trip */
    size_t nb;
    uint8_t *cb = load_file(ref, "cases.bin", &nb);
    uint32_t nc = rd32(cb), p = 4, ok = 0, rt_ok = 0, cap = 1 << 16;
    uint32_t *ids = malloc(cap * 4), *rids = malloc(cap * 4);
    char *dec = malloc(1 << 20);
    t0 = now();
    uint64_t tot_tok = 0, tot_bytes = 0;
    for (uint32_t c = 0; c < nc; c++) {
        uint32_t len = rd32(cb + p); const char *s = (const char *)cb + p + 4; p += 4 + len;
        uint32_t nr = rd32(cb + p); memcpy(rids, cb + p + 4, nr * 4); p += 4 + nr * 4;
        int n = tok_encode(&tk, s, len, ids, cap);
        tot_tok += n > 0 ? n : 0; tot_bytes += len;
        int same = n == (int)nr && !memcmp(ids, rids, nr * 4);
        ok += same;
        if (!same) {
            int d = 0;
            while (d < n && d < (int)nr && ids[d] == rids[d]) d++;
            printf("  case %u (len %u, \"%.40s\"): ours %d ids, HF %u, first diff at %d FAIL\n", c, len, s, n, nr, d);
            print_ids("ours", ids, n, d > 2 ? d - 2 : 0);
            print_ids("HF  ", rids, nr, d > 2 ? d - 2 : 0);
        }
        uint32_t dl = 0;
        for (int i = 0; i < n; i++) {
            uint32_t l; const uint8_t *b = tok_decode(&tk, ids[i], &l);
            memcpy(dec + dl, b, l); dl += l;
        }
        if (dl == len && !memcmp(dec, s, len)) rt_ok++;
        else printf("  case %u: decode round trip FAIL\n", c);
    }
    double te = now() - t0;
    printf("encode vs HF: %u/%u cases identical %s\n", ok, nc, ok == nc ? "PASS" : "FAIL");
    printf("decode round trip: %u/%u %s\n", rt_ok, nc, rt_ok == nc ? "PASS" : "FAIL");
    printf("encode speed: %lu bytes -> %lu tokens in %.3f s\n", (unsigned long)tot_bytes, (unsigned long)tot_tok, te);

    /* B) chat template + long prompt end to end */
    char *sys_ = load_file(ref, "chat_system.txt", &nb), *usr = load_file(ref, "chat_user.txt", &nb);
    size_t plen; char *ptxt = load_file(ref, "chat_prompt.txt", &plen);
    char *fmt = malloc(1 << 16);
    int fl = chat_format_turn(fmt, 1 << 16, sys_, usr, 0);
    int fsame = fl == (int)plen && !memcmp(fmt, ptxt, plen);
    printf("chat template text == HF apply_chat_template %s\n", fsame ? "PASS" : "FAIL");
    if (!fsame) printf("  ours:\n%s\n  HF:\n%s\n", fmt, ptxt);
    uint32_t *pref = load_file(ref, "chat_prompt.bin", &nb);
    int np_ = (int)(nb / 4);
    int n = tok_encode(&tk, fmt, fl, ids, cap);
    printf("chat prompt ids: %d (HF %d) %s\n", n, np_, n == np_ && !memcmp(ids, pref, nb) ? "PASS" : "FAIL");
    if (tok_only) return 0;

    uint32_t *gref = load_file(ref, "chat_greedy.bin", &nb);
    int ng = (int)(nb / 4);
    const uint32_t MS = 1024;
    dlm_scratch s;
    float *sbuf = aligned_alloc(64, (engine_scratch_floats(&m, MS) * 4 + 63) & ~63ull);
    engine_scratch_bind(&m, &s, sbuf, MS);
    uint64_t nkv = engine_kv_floats(&m, MS);
    dlm_kv kv = { calloc(nkv, 4), calloc(nkv, 4), MS };
    dlm_rs rs = { calloc(engine_rs_conv_floats(&m), 4), calloc(engine_rs_ssm_floats(&m), 4) };
    float *x = malloc(h->dim * 4), *logits = malloc((size_t)h->vocab * 4);
    t0 = now();
    uint32_t *href = load_file(ref, "chat_argmax.bin", &nb);
    float *hmar = load_file(ref, "chat_margin.bin", &nb);
    int mis = 0, mis_conf = 0, first_conf = -1;
    float worst = 0.f;
    for (int i = 0; i < n; i++) {
        engine_forward(&m, ids[i], i, x, &kv, &rs, &s, logits);
        uint32_t a = argmax(logits, h->vocab);
        if (a != href[i]) {
            mis++;
            if (hmar[i] > worst) worst = hmar[i];
            if (hmar[i] > 1.0f) { mis_conf++; if (first_conf < 0) first_conf = i; }
        }
    }
    double tp = now() - t0;
    printf("prompt argmax vs HF: %d/%d positions differ, max HF margin among them %.3f; "
           "confident (margin>1) mismatches %d (first at %d) %s\n",
           mis, n, worst, mis_conf, first_conf, mis_conf == 0 ? "PASS" : "FAIL");
    float *hl = load_file(ref, "chat_last_logits.bin", &nb);
    double dd = 0, rr = 0, dot = 0, oo = 0;
    for (uint32_t i = 0; i < h->vocab; i++) {
        double d = logits[i] - hl[i];
        dd += d * d; rr += (double)hl[i] * hl[i]; dot += (double)logits[i] * hl[i]; oo += (double)logits[i] * logits[i];
    }
    uint32_t hb = argmax(hl, h->vocab), ob = argmax(logits, h->vocab);
    printf("last-position logits: rel diff %.2e cos %.6f | HF top %u (ours %.3f vs HF %.3f), ours top %u (ours %.3f vs HF %.3f), HF margin %.3f %s\n",
           sqrt(dd / rr), dot / sqrt(rr * oo), hb, logits[hb], hl[hb], ob, logits[ob], hl[ob],
           hmar[n - 1], sqrt(dd / rr) < (dlm_exact_gemv ? 3e-2 : 6e-2) ? "PASS" : "FAIL");
    /* tol: exact 3e-2 (Q8 weights only); q8 6e-2 (+ Q8 activations, accumulates over 167 tokens) */
    uint32_t *gen = malloc((ng + 1) * 4);
    int k = 0, first = -1;
    t0 = now();
    for (; k < ng; k++) {
        gen[k] = argmax(logits, h->vocab);
        if (gen[k] != gref[k] && first < 0) first = k;
        if (gen[k] == h->eos_id) { k++; break; }
        engine_forward(&m, gen[k], n + k, x, &kv, &rs, &s, logits);
    }
    double tg = now() - t0;
    printf("prefill %d tok %.2f s (%.1f tok/s), decode %d tok %.2f s (%.1f tok/s), 1 thread\n",
           n, tp, n / tp, k, tg, k / tg);
    printf("reply: \"");
    for (int i = 0; i < k; i++) { uint32_t l; const uint8_t *b = tok_decode(&tk, gen[i], &l); fwrite(b, 1, l, stdout); }
    printf("\"\n");
    if (first < 0 && k == ng) printf("chat greedy %d tokens (prompt %d): identical to HF PASS\n", ng, n);
    else if (first < 0) printf("chat greedy: stopped after %d of %d FAIL\n", k, ng);
    else printf("chat greedy: first mismatch at %d (ours %u, HF %u) FAIL\n", first, gen[first], gref[first]);
    return 0;
}
