/* tokenizer.c — see tokenizer.h. Freestanding. */
#include "tokenizer.h"
#include "unicode_tab.h"

#define NONE 0xFFFFFFFFu

/* ---------- blob reading (strings are unaligned u32 len + bytes) */
static uint32_t rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static uint32_t pow2_at_least(uint64_t n) { uint32_t p = 1; while (p < n) p <<= 1; return p; }

static uint32_t fnv(const uint8_t *p, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}
static uint32_t pair_hash(uint32_t a, uint32_t b) {
    uint64_t x = ((uint64_t)a << 32 | b) * 0x9E3779B97F4A7C15ull;
    return (uint32_t)(x >> 32);
}

/* layout inside caller memory */
typedef struct { uint64_t off, pool, str, mrg, tmp, total; uint32_t smask, mmask; } layout;

static int blob_layout(const uint8_t *b, uint64_t nb, layout *L, uint32_t *nt, uint32_t *nm, uint64_t *strbytes) {
    if (nb < 16 || rd32(b) != 0x314B4F54u) return -1;            /* "TOK1" */
    *nt = rd32(b + 4); *nm = rd32(b + 8);
    uint64_t p = 16 + 4ull * *nt, sb = 0;
    for (uint64_t i = 0; i < (uint64_t)*nt + *nm + 2; i++) {
        if (p + 4 > nb) return -1;
        uint32_t n = rd32(b + p);
        p += 4 + n;
        if (p > nb) return -1;
        if (i < *nt) sb += n;
    }
    *strbytes = sb;
    L->smask = pow2_at_least(2ull * *nt) - 1;
    L->mmask = pow2_at_least(2ull * *nm + 2) - 1;
    uint64_t o = 0;
    L->off = o;  o += 4ull * (*nt + 1);
    L->pool = o; o += (sb + 64) & ~63ull;
    L->str = o;  o += 4ull * (L->smask + 1);
    L->mrg = o;  o += 16ull * (L->mmask + 1);
    L->tmp = o;  o += 4096;
    L->total = o;
    return 0;
}

uint64_t tok_mem_bytes(const void *blob, uint64_t nb) {
    layout L; uint32_t nt, nm; uint64_t sb;
    return blob_layout(blob, nb, &L, &nt, &nm, &sb) ? 0 : L.total;
}

/* ---------- GPT-2 byte-level mapping: unicode codepoint -> byte (or -1) */
static int g_cp2byte[324];
static void init_bytemap(void) {
    for (int i = 0; i < 324; i++) g_cp2byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        if (keep) g_cp2byte[b] = b;
        else g_cp2byte[256 + n++] = b;
    }
}

/* UTF-8 decode one codepoint; invalid -> returns 0xFFFFFFFF with *adv = 1 */
static uint32_t utf8(const uint8_t *s, uint32_t n, uint32_t *adv) {
    uint8_t c = s[0];
    if (c < 0x80) { *adv = 1; return c; }
    int k = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : -1;
    if (k < 0 || c >= 0xF8 || (uint32_t)k >= n) { *adv = 1; return NONE; }
    uint32_t cp = c & (0x3F >> k);
    for (int i = 1; i <= k; i++) {
        if ((s[i] & 0xC0) != 0x80) { *adv = 1; return NONE; }
        cp = cp << 6 | (s[i] & 0x3F);
    }
    *adv = k + 1;
    return cp;
}

/* byte-level token text -> raw bytes; returns length or -1 */
static int unmap(const uint8_t *s, uint32_t n, uint8_t *out) {
    int len = 0;
    for (uint32_t i = 0; i < n;) {
        uint32_t adv, cp = utf8(s + i, n - i, &adv);
        if (cp >= 324 || g_cp2byte[cp] < 0) return -1;
        out[len++] = (uint8_t)g_cp2byte[cp];
        i += adv;
    }
    return len;
}

static int bytes_eq(const uint8_t *a, const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) if (a[i] != b[i]) return 0;
    return 1;
}

static uint32_t str_lookup(const dlm_tok *t, const uint8_t *s, uint32_t n) {
    for (uint32_t h = fnv(s, n) & t->str_mask;; h = (h + 1) & t->str_mask) {
        uint32_t v = t->str_hash[h];
        if (!v) return NONE;
        uint32_t id = v - 1, a = t->off[id], len = t->off[id + 1] - a;
        if (len == n && bytes_eq(t->pool + a, s, n)) return id;
    }
}

static const uint32_t *mrg_lookup(const dlm_tok *t, uint32_t a, uint32_t b) {
    for (uint32_t h = pair_hash(a, b) & t->mrg_mask;; h = (h + 1) & t->mrg_mask) {
        const uint32_t *e = t->mrg_hash + 4ull * h;
        if (!e[2]) return 0;
        if (e[0] == a && e[1] == b) return e;
    }
}

uint32_t tok_find(const dlm_tok *t, const char *s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return str_lookup(t, (const uint8_t *)s, n);
}

int tok_init(dlm_tok *t, const void *blob, uint64_t nb, void *mem) {
    const uint8_t *b = blob;
    layout L; uint32_t nt, nm; uint64_t sb;
    if (blob_layout(b, nb, &L, &nt, &nm, &sb)) return -1;
    init_bytemap();
    uint8_t *M = mem;
    t->n_tokens = nt; t->n_merges = nm;
    t->type = (const int32_t *)(b + 16);
    t->off = (uint32_t *)(M + L.off);
    t->pool = M + L.pool;
    t->str_hash = (uint32_t *)(M + L.str); t->str_mask = L.smask;
    t->mrg_hash = (uint32_t *)(M + L.mrg); t->mrg_mask = L.mmask;
    t->tmp = M + L.tmp;
    for (uint64_t i = 0; i <= L.smask; i++) t->str_hash[i] = 0;
    for (uint64_t i = 0; i < 4ull * (L.mmask + 1); i++) t->mrg_hash[i] = 0;
    t->n_special = 0;

    /* tokens: specials (control / user-defined, "<...>") stay literal, the rest is byte-level */
    uint64_t p = 16 + 4ull * nt;
    uint32_t pos = 0;
    for (uint32_t i = 0; i < nt; i++) {
        uint32_t n = rd32(b + p);
        const uint8_t *s = b + p + 4;
        p += 4 + n;
        t->off[i] = pos;
        int ty = t->type[i], len;
        if ((ty == 3 || ty == 4) && n > 1 && s[0] == '<') {
            for (uint32_t k = 0; k < n; k++) t->pool[pos + k] = s[k];
            len = (int)n;
            if (t->n_special < TOK_MAX_SPECIAL) t->special[t->n_special++] = i;
        } else {
            len = unmap(s, n, t->pool + pos);
            if (len < 0) len = 0;                          /* unmappable: never matched */
        }
        pos += len;
        t->off[i + 1] = pos;
        if (len) {                                         /* first id wins on duplicates */
            uint32_t h = fnv(t->pool + t->off[i], len) & L.smask;
            int dup = 0;
            for (; t->str_hash[h]; h = (h + 1) & L.smask) {
                uint32_t id = t->str_hash[h] - 1, a = t->off[id];
                if (t->off[id + 1] - a == (uint32_t)len && bytes_eq(t->pool + a, t->pool + t->off[i], len)) { dup = 1; break; }
            }
            if (!dup) t->str_hash[h] = i + 1;
        }
    }
    for (int c = 0; c < 256; c++) {
        uint8_t ch = (uint8_t)c;
        t->byte_id[c] = str_lookup(t, &ch, 1);
        if (t->byte_id[c] == NONE) return -2;
    }

    /* merges "A B" -> (id(A), id(B)) : rank, id(AB) */
    for (uint32_t r = 0; r < nm; r++) {
        uint32_t n = rd32(b + p);
        const uint8_t *s = b + p + 4;
        p += 4 + n;
        uint32_t sp = 0;
        while (sp < n && s[sp] != ' ') sp++;
        if (sp == n) return -3;
        int la = unmap(s, sp, t->tmp), lb = la < 0 ? -1 : unmap(s + sp + 1, n - sp - 1, t->tmp + la);
        if (la <= 0 || lb <= 0 || la + lb > 4096) return -3;
        uint32_t ia = str_lookup(t, t->tmp, la), ib = str_lookup(t, t->tmp + la, lb),
                 im = str_lookup(t, t->tmp, la + lb);
        if (ia == NONE || ib == NONE || im == NONE) continue;
        uint32_t h = pair_hash(ia, ib) & L.mmask;
        while (t->mrg_hash[4ull * h + 2]) {
            if (t->mrg_hash[4ull * h] == ia && t->mrg_hash[4ull * h + 1] == ib) break;
            h = (h + 1) & L.mmask;
        }
        uint32_t *e = t->mrg_hash + 4ull * h;
        if (e[2]) continue;                                /* keep lowest rank */
        e[0] = ia; e[1] = ib; e[2] = r + 1; e[3] = im;
    }
    p += 4 + rd32(b + p);                                  /* pre-tokenizer name */
    t->chat_template_len = rd32(b + p);
    t->chat_template = b + p + 4;
    return 0;
}

const uint8_t *tok_decode(const dlm_tok *t, uint32_t id, uint32_t *len) {
    if (id >= t->n_tokens) return 0;
    *len = t->off[id + 1] - t->off[id];
    return t->pool + t->off[id];
}

/* ---------- character classes for the pre-tokenizer regex */
enum { C_OTHER = 0, C_L = 1, C_M = 2, C_N = 3, C_WS = 4 };

static int is_ws(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

static int cls(uint32_t c) {
    if (c == NONE) return C_OTHER;
    if (c < 128) {
        if ((c | 32) >= 'a' && (c | 32) <= 'z') return C_L;
        if (c >= '0' && c <= '9') return C_N;
        return is_ws(c) ? C_WS : C_OTHER;
    }
    if (is_ws(c)) return C_WS;
    int lo = 0, hi = UNI_N_RANGES - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (c < uni_ranges[mid][0]) hi = mid - 1;
        else if (c > uni_ranges[mid][1]) lo = mid + 1;
        else return uni_class[mid];
    }
    return C_OTHER;
}

typedef struct { const uint8_t *s; uint32_t e; } span;

static uint32_t cp_at(const span *S, uint32_t i, uint32_t *next) {
    uint32_t adv, c = utf8(S->s + i, S->e - i, &adv);
    *next = i + adv;
    return c;
}

/* end of a run of codepoints whose class is in mask, starting at i */
static uint32_t run(const span *S, uint32_t i, int mask) {
    while (i < S->e) {
        uint32_t nx, c = cp_at(S, i, &nx);
        if (!(mask >> cls(c) & 1)) break;
        i = nx;
    }
    return i;
}
static uint32_t nl_run(const span *S, uint32_t i) {
    while (i < S->e && (S->s[i] == '\r' || S->s[i] == '\n')) i++;
    return i;
}

/* (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
 * | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+    -> end of the match at i */
static uint32_t pretok_match(const span *S, uint32_t i) {
    const uint8_t *s = S->s;
    uint32_t i1, c = cp_at(S, i, &i1);
    int k = cls(c);
    if (c == '\'' && i1 < S->e) {
        uint8_t a = s[i1] | 32, b2 = i1 + 1 < S->e ? s[i1 + 1] | 32 : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i1 + 1;
        if ((a == 'r' && b2 == 'e') || (a == 'v' && b2 == 'e') || (a == 'l' && b2 == 'l')) return i1 + 2;
    }
    const int LM = 1 << C_L | 1 << C_M;
    if (k == C_L || k == C_M) return run(S, i, LM);
    if (c != '\r' && c != '\n' && k != C_N && i1 < S->e) {
        uint32_t nx, c2 = cp_at(S, i1, &nx);
        int k2 = cls(c2);
        if (k2 == C_L || k2 == C_M) return run(S, i1, LM);
    }
    if (k == C_N) return i1;
    if (c == ' ' && i1 < S->e) {
        uint32_t nx, c2 = cp_at(S, i1, &nx);
        if (cls(c2) == C_OTHER) return nl_run(S, run(S, i1, 1 << C_OTHER));
    }
    if (k == C_OTHER) return nl_run(S, run(S, i, 1 << C_OTHER));
    /* whitespace */
    uint32_t j = i, last = i, nl = NONE, cnt = 0;
    while (j < S->e) {
        uint32_t nx, cc = cp_at(S, j, &nx);
        if (cls(cc) != C_WS) break;
        if (cc == '\r' || cc == '\n') nl = j;
        last = j; j = nx; cnt++;
    }
    if (nl != NONE) return nl + 1;                         /* \s*[\r\n]+ */
    if (j == S->e) return j;                               /* \s+(?!\S) at end */
    if (cnt >= 2) return last;                             /* \s+(?!\S): leave one space */
    return j;                                              /* \s+ */
}

/* BPE over raw bytes p[0..n) written into ids (cap >= n). Returns count. */
static uint32_t bpe(const dlm_tok *t, const uint8_t *p, uint32_t n, uint32_t *ids) {
    uint32_t m = n;
    for (uint32_t i = 0; i < n; i++) ids[i] = t->byte_id[p[i]];
    while (m > 1) {
        uint32_t best = NONE, bi = 0, bid = 0;
        for (uint32_t i = 0; i + 1 < m; i++) {
            const uint32_t *e = mrg_lookup(t, ids[i], ids[i + 1]);
            if (e && e[2] < best) { best = e[2]; bi = i; bid = e[3]; }
        }
        if (best == NONE) break;
        ids[bi] = bid;
        for (uint32_t i = bi + 1; i + 1 < m; i++) ids[i] = ids[i + 1];
        m--;
    }
    return m;
}

static int encode_plain(const dlm_tok *t, const uint8_t *s, uint32_t n, uint32_t *ids, uint32_t cap, uint32_t *cnt) {
    span S = { s, n };
    for (uint32_t i = 0; i < n;) {
        uint32_t e = pretok_match(&S, i);
        if (*cnt + (e - i) > cap) return -1;
        *cnt += bpe(t, s + i, e - i, ids + *cnt);
        i = e;
    }
    return 0;
}

int tok_encode(const dlm_tok *t, const char *text, uint32_t len, uint32_t *ids, uint32_t cap) {
    const uint8_t *s = (const uint8_t *)text;
    uint32_t cnt = 0, seg = 0;
    for (uint32_t i = 0; i < len;) {
        uint32_t hit = NONE, hl = 0;
        if (s[i] == '<')
            for (uint32_t k = 0; k < t->n_special; k++) {
                uint32_t id = t->special[k], a = t->off[id], l = t->off[id + 1] - a;
                if (l > hl && i + l <= len && bytes_eq(t->pool + a, s + i, l)) { hit = id; hl = l; }
            }
        if (hit == NONE) { i++; continue; }
        if (encode_plain(t, s + seg, i - seg, ids, cap, &cnt)) return -1;
        if (cnt >= cap) return -1;
        ids[cnt++] = hit;
        i += hl; seg = i;
    }
    if (encode_plain(t, s + seg, len - seg, ids, cap, &cnt)) return -1;
    return (int)cnt;
}

/* ---------- chat template */
static int is_sp(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

typedef struct { char *o; uint32_t n, cap; int err; } sbuf;
static void put(sbuf *b, const char *s, int trim) {
    uint32_t n = 0;
    while (s[n]) n++;
    uint32_t a = 0;
    if (trim) { while (a < n && is_sp(s[a])) a++; while (n > a && is_sp(s[n - 1])) n--; }
    for (uint32_t i = a; i < n; i++) {
        if (b->n + 1 >= b->cap) { b->err = 1; return; }
        b->o[b->n++] = s[i];
    }
}

int chat_format_turn(char *out, uint32_t cap, const char *system, const char *user, int cont) {
    sbuf b = { out, 0, cap, 0 };
    if (cap == 0) return -1;
    if (cont) put(&b, "\n", 0);
    if (system) { put(&b, "<|im_start|>system\n", 0); put(&b, system, 1); put(&b, "<|im_end|>\n", 0); }
    put(&b, "<|im_start|>user\n", 0); put(&b, user, 1);
    put(&b, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 0);
    out[b.n] = 0;
    return b.err ? -1 : (int)b.n;
}
