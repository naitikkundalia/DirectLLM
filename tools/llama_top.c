/* llama_top.c — reference: run a text through llama.cpp and print the top-2 logits per position.
 * Same output format as `test_m6 top`.  build: see Makefile target build/llama_top.
 * usage: llama_top model.gguf "text" [f32kv]        one token at a time (decode path, like ours); "@file" reads the text
 *        llama_top model.gguf ids CHAT.IDS [f32kv]   M8b: the token ids of a chat log (efi_main.c clog), batched
 *                                                    (one weight pass per 512 tokens), "reset" lines start a new segment */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }

static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1);
    b[fread(b, 1, n, f)] = 0;
    fclose(f);
    return b;
}
static void top2(const float *lg, int nv, int *a, int *b) {
    *a = 0; *b = -1;
    for (int j = 1; j < nv; j++) if (lg[j] > lg[*a]) *a = j;
    for (int j = 0; j < nv; j++) if (j != *a && (*b < 0 || lg[j] > lg[*b])) *b = j;
}
static struct llama_context *mkctx(struct llama_model *model, int nctx, int f32kv) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = nctx < 512 ? 512 : nctx; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4;
    if (f32kv) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    return llama_init_from_model(model, cp);
}

static int ids_mode(struct llama_model *model, const char *path, int f32kv, int nv) {
    char *t = slurp(path);
    int cap = 1 << 16, n = 0, seg = 0;
    llama_token *ids = malloc(cap * sizeof *ids);
    int *pos = malloc(cap * sizeof *pos);
    for (char *l = strtok(t, "\n"); ; l = strtok(0, "\n")) {
        int p, id;
        if (l && sscanf(l, "pos %d in %d", &p, &id) == 2 && n < cap) { pos[n] = p; ids[n++] = id; continue; }
        if (l && strncmp(l, "reset", 5)) continue;
        if (n) {   /* run one segment */
            struct llama_context *ctx = mkctx(model, n, f32kv);
            if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
            for (int i0 = 0; i0 < n; i0 += 512) {
                int k = n - i0 < 512 ? n - i0 : 512;
                struct llama_batch bt = llama_batch_init(k, 0, 1);
                for (int i = 0; i < k; i++) {
                    bt.token[i] = ids[i0 + i]; bt.pos[i] = i0 + i; bt.n_seq_id[i] = 1; bt.seq_id[i][0] = 0; bt.logits[i] = 1;
                    if (pos[i0 + i] != i0 + i) { fprintf(stderr, "log position gap at %d\n", i0 + i); return 1; }
                }
                bt.n_tokens = k;
                if (llama_decode(ctx, bt)) { fprintf(stderr, "decode failed\n"); return 1; }
                for (int i = 0; i < k; i++) {
                    const float *lg = llama_get_logits_ith(ctx, i);
                    int a, b; top2(lg, nv, &a, &b);
                    printf("pos %d in %d | top %d %.3f | 2nd %d %.3f | margin %.3f\n", i0 + i, ids[i0 + i], a, lg[a], b, lg[b], lg[a] - lg[b]);
                }
                llama_batch_free(bt);
                fflush(stdout);
            }
            llama_free(ctx);
        }
        if (!l) break;
        printf("reset\n"); n = 0; seg++;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: see top of llama_top.c\n"); return 2; }
    llama_log_set(quiet, 0);
    llama_backend_init();
    struct llama_model *model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    if (!strcmp(argv[2], "ids") && argc > 3) return ids_mode(model, argv[3], argc > 4 && !strcmp(argv[4], "f32kv"), nv);
    const char *text = argv[2][0] == '@' ? slurp(argv[2] + 1) : argv[2];
    int len = (int)strlen(text);
    int n = -llama_tokenize(vocab, text, len, 0, 0, 1, 1);
    llama_token *toks = malloc(n * sizeof *toks);
    llama_tokenize(vocab, text, len, toks, n, 1, 1);
    struct llama_context *ctx = mkctx(model, n, argc > 3 && !strcmp(argv[3], "f32kv"));
    for (int i = 0; i < n; i++) {
        if (llama_decode(ctx, llama_batch_get_one(&toks[i], 1))) { fprintf(stderr, "decode failed\n"); return 1; }
        const float *lg = llama_get_logits_ith(ctx, -1);
        int a, b; top2(lg, nv, &a, &b);
        printf("pos %2d in %6d | top %6d %8.3f | 2nd %6d %8.3f | margin %.3f\n", i, toks[i], a, lg[a], b, lg[b], lg[a] - lg[b]);
    }
    return 0;
}
