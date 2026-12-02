/* efi_main.c — DirectLLM as a UEFI application (M8). Boot services stay active (no ExitBootServices):
 * firmware does files (EFI_FILE_PROTOCOL), console, memory, and wakes the APs (EFI_MP_SERVICES).
 * Ours: AVX enable (cpu.asm), a page-table window that maps scattered 2 MB-aligned RAM chunks to one contiguous
 * virtual range for the weights, a spin pool on the APs, a boot self-test, and a chat REPL.
 * Files on the boot volume, folder \DLM\: MODEL.DLM, SELFTEST.BIN (optional), and for EXT_WEIGHTS files the GGUF
 * named by the .dlm (basename), either whole or split as <name>.000, .001, ... (FAT32: < 4 GiB per file). */
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include "uefi.h"
#include "../engine.h"
#include "../tokenizer.h"
#include "../selftest.h"
#include "../fmath.h"

#define CTX_MAX  4096            /* chat context; halved (to >= 512) while RAM is short. fp32 KV 27B: 128 KB/token */
#define MAXTH    8
#define CHUNK    (256ull << 20)  /* max weight chunk: also exercises the multi-chunk window in QEMU */
#define RESERVE  (128ull << 20)  /* conventional memory left for firmware + small buffers */
#define VIDX     254ull          /* PML4 slot of the weights window */
#define VBASE    (VIDX << 39)

/* ---------- freestanding libc bits the compiler may emit calls to ---------- */
int _fltused = 0;
void *memset(void *d, int c, size_t n) { void *r = d; __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory"); return r; }
void *memcpy(void *d, const void *s, size_t n) { void *r = d; __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory"); return r; }
void *memmove(void *d, const void *s, size_t n) {
    uint8_t *a = d; const uint8_t *b = s;
    if (a <= b || a >= b + n) return memcpy(d, s, n);
    while (n--) a[n] = b[n];
    return d;
}
int memcmp(const void *x, const void *y, size_t n) {
    const uint8_t *a = x, *b = y;
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return a[i] - b[i];
    return 0;
}
static size_t slen(const char *s) { size_t n = 0; while (s[n]) n++; return n; }

/* ---------- console: UTF-8 -> UCS-2, '\n' -> "\r\n" ---------- */
static EFI_SYSTEM_TABLE *ST;
static EFI_BOOT_SERVICES *BS;
static CHAR16 obuf[512];
static int on;
static void oflush(void) { if (on) { obuf[on] = 0; ST->ConOut->OutputString(ST->ConOut, obuf); on = 0; } }
static void oput(uint32_t c) {
    if (on >= 508) oflush();
    if (c == '\n') obuf[on++] = '\r';
    obuf[on++] = (CHAR16)(c > 0xFFFF ? 0xFFFD : c);
}
static uint32_t u8cp; static int u8need;
static void out_bytes(const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = b[i];
        if (u8need && (c >> 6) == 2) { u8cp = u8cp << 6 | (c & 63); if (!--u8need) oput(u8cp); continue; }
        if (u8need) { u8need = 0; oput(0xFFFD); }
        if (c < 0x80) oput(c);
        else if ((c >> 5) == 6) { u8cp = c & 31; u8need = 1; }
        else if ((c >> 4) == 14) { u8cp = c & 15; u8need = 2; }
        else if ((c >> 3) == 30) { u8cp = c & 7; u8need = 3; }
        else oput(0xFFFD);
    }
}
static char *put_u64(char *p, uint64_t v, int base, int width) {
    char t[24]; int n = 0;
    do { t[n++] = "0123456789abcdef"[v % base]; v /= base; } while (v);
    while (n < width) t[n++] = '0';
    while (n) *p++ = t[--n];
    return p;
}
static int vfmt(char *buf, int cap, const char *f, va_list ap) {   /* cap >= 64 */
    char *p = buf, *e = buf + cap - 48;
    for (; *f && p < e; f++) {
        if (*f != '%') { *p++ = *f; continue; }
        f++;
        int prec = -1, width = 0, ll = 0;
        while (*f == '0' || (*f >= '1' && *f <= '9')) width = width * 10 + (*f++ - '0');
        if (*f == '.') { prec = 0; f++; while (*f >= '0' && *f <= '9') prec = prec * 10 + (*f++ - '0'); }
        while (*f == 'l') { ll++; f++; }
        switch (*f) {
        case 'd': { int64_t v = ll ? va_arg(ap, int64_t) : va_arg(ap, int); if (v < 0) { *p++ = '-'; v = -v; } p = put_u64(p, v, 10, width); break; }
        case 'u': p = put_u64(p, ll ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 10, width); break;
        case 'x': p = put_u64(p, ll ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 16, width); break;
        case 'c': *p++ = (char)va_arg(ap, int); break;
        case 's': { const char *s = va_arg(ap, const char *); while (*s && p < e) *p++ = *s++; break; }
        case 'f': case 'e': {
            double v = va_arg(ap, double);
            if (prec < 0) prec = 2;
            if (v < 0) { *p++ = '-'; v = -v; }
            int ex = 0;
            if (*f == 'e') { if (v != 0) { while (v >= 10) { v /= 10; ex++; } while (v < 1) { v *= 10; ex--; } } }
            double r = 0.5; for (int i = 0; i < prec; i++) r /= 10;
            v += r;
            if (*f == 'e' && v >= 10) { v /= 10; ex++; }
            uint64_t ip = (uint64_t)v; p = put_u64(p, ip, 10, 0);
            if (prec) { *p++ = '.'; double fr = v - (double)ip; for (int i = 0; i < prec; i++) { fr *= 10; int d = (int)fr; *p++ = '0' + d; fr -= d; } }
            if (*f == 'e') { *p++ = 'e'; if (ex < 0) { *p++ = '-'; ex = -ex; } else *p++ = '+'; p = put_u64(p, ex, 10, 2); }
            break;
        }
        case '%': *p++ = '%'; break;
        default: *p++ = '?';
        }
    }
    return (int)(p - buf);
}
static void kprintf(const char *f, ...) {
    char buf[1024];
    va_list ap; va_start(ap, f);
    int n = vfmt(buf, sizeof buf, f, ap);
    va_end(ap);
    out_bytes((const uint8_t *)buf, (uint32_t)n);
    oflush();
}

/* ---------- time ---------- */
static double tsc_hz = 1e9;
static double now(void) { return (double)__builtin_ia32_rdtsc() / tsc_hz; }

/* ---------- memory ---------- */
static void *palloc(uint64_t bytes) {
    uint64_t a;
    if (BS->AllocatePages(AllocateAnyPages, EfiLoaderData, (bytes + 4095) >> 12, &a)) return 0;
    memset((void *)a, 0, bytes);
    return (void *)a;
}

typedef struct { uint64_t phys, len; } chunk;
static chunk ch[1024];
static int nch;
static uint64_t new_cr3;
static uint32_t CTX = CTX_MAX;

/* take `need` bytes as 2 MB-aligned chunks (<= CHUNK) from conventional memory, largest regions first.
 * RESERVE + fixed + CTX * per_tok must stay free afterwards (state is allocated later); CTX shrinks to fit. */
static int region_alloc(uint64_t need, uint64_t fixed, uint64_t per_tok) {
    need = (need + (2ull << 20) - 1) & ~((2ull << 20) - 1);
    UINTN msz = 0, key, dsz; uint32_t dv;
    BS->GetMemoryMap(&msz, 0, &key, &dsz, &dv);
    msz += 16 * 1024;
    uint8_t *map = palloc(msz);
    if (!map || BS->GetMemoryMap(&msz, (EFI_MEMORY_DESCRIPTOR *)map, &key, &dsz, &dv)) { kprintf("memory map FAIL\n"); return -1; }
    static chunk fr[1024];
    int nf = 0;
    uint64_t total = 0, all = 0;
    for (UINTN o = 0; o + dsz <= msz; o += dsz) {
        EFI_MEMORY_DESCRIPTOR *d = (EFI_MEMORY_DESCRIPTOR *)(map + o);
        if (d->Type != EfiConventionalMemory) continue;
        all += d->NumberOfPages << 12;
        uint64_t s = (d->PhysicalStart + (2ull << 20) - 1) & ~((2ull << 20) - 1);
        uint64_t e = (d->PhysicalStart + (d->NumberOfPages << 12)) & ~((2ull << 20) - 1);
        if (s < (16ull << 20)) s = 16ull << 20;
        if (e <= s || nf == 1024) continue;
        int i = nf++;
        while (i > 0 && fr[i - 1].len < e - s) { fr[i] = fr[i - 1]; i--; }   /* keep sorted, largest first */
        fr[i].phys = s; fr[i].len = e - s;
        total += e - s;
    }
    kprintf("memory: %llu MiB free (%llu MiB in %d 2M-aligned regions, largest %llu MiB), weights need %llu MiB\n",
            all >> 20, total >> 20, nf, nf ? fr[0].len >> 20 : 0, need >> 20);
    while (CTX > 512 && total < need + RESERVE + fixed + CTX * per_tok) CTX /= 2;
    if (total < need + RESERVE + fixed + CTX * per_tok) { kprintf("memory: not enough RAM FAIL\n"); return -1; }
    kprintf("memory: context %u tokens (%llu MiB state)\n", CTX, (fixed + CTX * per_tok) >> 20);
    uint64_t got = 0;
    for (int r = 0; r < nf && got < need; r++) {
        while (fr[r].len && got < need && nch < 1024) {
            uint64_t take = fr[r].len < CHUNK ? fr[r].len : CHUNK, addr = fr[r].phys;
            if (take > need - got) take = need - got;
            if (BS->AllocatePages(AllocateAddress, EfiLoaderData, take >> 12, &addr)) break;
            ch[nch].phys = addr; ch[nch].len = take; nch++;
            fr[r].phys += take; fr[r].len -= take; got += take;
        }
    }
    BS->FreePages((uint64_t)map, (msz + 4095) >> 12);
    if (got < need) { kprintf("memory: allocated %llu of %llu MiB FAIL\n", got >> 20, need >> 20); return -1; }
    return 0;
}

/* copy the firmware PML4, add a slot mapping the chunks back to back at VBASE (2 MB pages), load it */
static int region_map(void) {
    uint64_t cr3, cr4, total = 0;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    if (cr4 & (1u << 12)) { kprintf("paging: 5-level paging active, unsupported FAIL\n"); return -1; }
    const uint64_t *old = (const uint64_t *)(cr3 & 0x000FFFFFFFFFF000ull);
    if (old[VIDX] & 1) { kprintf("paging: PML4 slot %llu in use FAIL\n", VIDX); return -1; }
    for (int i = 0; i < nch; i++) total += ch[i].len;
    uint64_t npd = (total + (1ull << 30) - 1) >> 30;
    uint64_t *pml4 = palloc(4096), *pdpt = palloc(4096), *pd = palloc(npd * 4096);
    if (!pml4 || !pdpt || !pd || npd > 512) return -1;
    for (int i = 0; i < 512; i++) pml4[i] = old[i];
    uint64_t v = 0;
    for (int i = 0; i < nch; i++)
        for (uint64_t o = 0; o < ch[i].len; o += 2ull << 20, v += 2ull << 20)
            pd[v >> 21] = (ch[i].phys + o) | 0x83;              /* present, writable, 2 MB page */
    for (uint64_t i = 0; i < npd; i++) pdpt[i] = (uint64_t)(pd + i * 512) | 3;
    pml4[VIDX] = (uint64_t)pdpt | 3;
    new_cr3 = (uint64_t)pml4 | (cr3 & 0xFFF);
    __asm__ volatile("mov %0, %%cr3" : : "r"(new_cr3) : "memory");
    return 0;
}

/* ---------- files ---------- */
static EFI_FILE_PROTOCOL *root;
static EFI_FILE_PROTOCOL *fopen8(const char *name) {
    CHAR16 w[300]; int i = 0;
    for (const char *s = "\\DLM\\"; *s; s++) w[i++] = *s;
    for (; *name && i < 298; name++) w[i++] = *name == '/' ? '\\' : (uint8_t)*name;
    w[i] = 0;
    EFI_FILE_PROTOCOL *f;
    return root->Open(root, &f, w, EFI_FILE_MODE_READ, 0) ? 0 : f;
}
static EFI_FILE_PROTOCOL *fcreate8(const char *name, int fresh) {   /* fresh: delete an old file first */
    CHAR16 w[64]; int i = 0;
    for (const char *s = "\\DLM\\"; *s; s++) w[i++] = *s;
    for (; *name && i < 62; name++) w[i++] = (uint8_t)*name;
    w[i] = 0;
    EFI_FILE_PROTOCOL *f;
    if (fresh && !root->Open(root, &f, w, EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE, 0)) f->Delete(f);
    return root->Open(root, &f, w, EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE | EFI_FILE_MODE_CREATE, 0) ? 0 : f;
}
static uint64_t fsize(EFI_FILE_PROTOCOL *f) {
    uint64_t buf[128]; UINTN n = sizeof buf;
    return f->GetInfo(f, &FILE_INFO_GUID, &n, buf) ? 0 : ((EFI_FILE_INFO *)buf)->FileSize;
}
static int fread_n(EFI_FILE_PROTOCOL *f, void *dst, uint64_t n) {
    uint8_t *p = dst;
    while (n) {
        UINTN k = n < (16u << 20) ? n : (16u << 20);
        if (f->Read(f, &k, p) || !k) return -1;
        p += k; n -= k;
    }
    return 0;
}
static void *read_whole(const char *name, uint64_t *size) {
    EFI_FILE_PROTOCOL *f = fopen8(name);
    if (!f) return 0;
    *size = fsize(f);
    void *b = palloc(*size + 1);
    if (!b || fread_n(f, b, *size)) b = 0;
    f->Close(f);
    return b;
}

/* stream `name` (or name.000, .001, ...) into the chunks, in order; returns 0 if exactly `size` bytes */
static int load_weights(const char *name, uint64_t size) {
    char nm[300]; size_t l = slen(name);
    if (l > 290) return -1;
    memcpy(nm, name, l + 1);
    EFI_FILE_PROTOCOL *f = fopen8(nm);
    int part = -1, nfiles = 1;
    uint64_t left = 0;
    if (!f) {
        part = 0;
        memcpy(nm + l, ".000", 5);
        f = fopen8(nm);
        if (!f) { kprintf("load: %s not found (also no %s) FAIL\n", name, nm); return -1; }
    }
    left = fsize(f);
    uint64_t done = 0, mark = 0;
    double t0 = now();
    for (int c = 0; c < nch && done < size; c++) {
        uint8_t *p = (uint8_t *)ch[c].phys;            /* identity-mapped physical address: safe for DMA */
        uint64_t cl = ch[c].len < size - done ? ch[c].len : size - done;
        while (cl) {
            if (!left) {
                f->Close(f); f = 0;
                if (part < 0) break;
                part++;
                char *q = put_u64(nm + l + 1, part, 10, 3); *q = 0;
                f = fopen8(nm);
                if (!f) break;
                left = fsize(f); nfiles++;
                continue;
            }
            uint64_t k = cl < left ? cl : left;
            if (k > (64ull << 20)) k = 64ull << 20;
            if (fread_n(f, p, k)) { kprintf("\nload: read error in %s FAIL\n", nm); return -1; }
            p += k; cl -= k; left -= k; done += k;
            if (done - mark >= (512ull << 20)) {
                mark = done;
                kprintf("\rload: %llu / %llu MiB (%.0f MB/s)   ", done >> 20, size >> 20, done / 1e6 / (now() - t0));
            }
        }
        if (cl) break;
    }
    if (f) f->Close(f);
    double t = now() - t0;
    int ok = done == size && left == 0;
    kprintf("\rload: %llu MiB from %d file(s) in %.1f s (%.0f MB/s), %d chunks %s\n",
            done >> 20, nfiles, t, done / 1e6 / t, nch, ok ? "PASS" : "FAIL");
    return ok ? 0 : -1;
}

/* ---------- AP spin pool (same protocol as src/pool.c) ---------- */
typedef struct { uint64_t cr3, stack_top, unused; } ap_arg;
void ap_entry(void *arg);                              /* cpu.asm */
static ap_arg apa[MAXTH];
static volatile int n_th = 1;
static void (*volatile job_fn)(void *, int, int);
static void *volatile job_ctx;
static int gen, done_cnt, arrived;

void ap_main(void) {
    int id = __atomic_add_fetch(&arrived, 1, __ATOMIC_ACQ_REL);
    int seen = __atomic_load_n(&gen, __ATOMIC_ACQUIRE);
    for (;;) {
        int g;
        while ((g = __atomic_load_n(&gen, __ATOMIC_ACQUIRE)) == seen) __builtin_ia32_pause();
        seen = g;
        if (id < n_th) {
            job_fn(job_ctx, id, n_th);
            __atomic_add_fetch(&done_cnt, 1, __ATOMIC_RELEASE);
        }
    }
}
static void pool_run(void (*fn)(void *, int, int), void *ctx) {
    job_fn = fn; job_ctx = ctx;
    __atomic_store_n(&done_cnt, 0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&gen, 1, __ATOMIC_RELEASE);
    fn(ctx, 0, n_th);
    while (__atomic_load_n(&done_cnt, __ATOMIC_ACQUIRE) != n_th - 1) __builtin_ia32_pause();
}
static void noop_notify(EFI_EVENT e, void *c) { (void)e; (void)c; }

/* one worker per physical core (hyperthread siblings skipped), BSP included */
static void start_aps(int want) {
    EFI_MP_SERVICES_PROTOCOL *mp;
    UINTN n = 1, en = 1;
    if (BS->LocateProtocol(&MP_GUID, 0, (void **)&mp) || mp->GetNumberOfProcessors(mp, &n, &en)) {
        kprintf("cpu: no MP services, 1 thread\n");
        return;
    }
    EFI_PROCESSOR_INFORMATION pi, bsp = {0};
    for (UINTN i = 0; i < n; i++)
        if (!mp->GetProcessorInfo(mp, i, &pi) && (pi.StatusFlag & PROCESSOR_AS_BSP_BIT)) bsp = pi;
    int k = 0;
    for (UINTN i = 0; i < n && k + 1 < want; i++) {
        if (mp->GetProcessorInfo(mp, i, &pi)) continue;
        if ((pi.StatusFlag & PROCESSOR_AS_BSP_BIT) || !(pi.StatusFlag & PROCESSOR_ENABLED_BIT)) continue;
        if (pi.Location.Thread != 0) continue;
        if (pi.Location.Package == bsp.Location.Package && pi.Location.Core == bsp.Location.Core) continue;
        uint8_t *stk = palloc(1 << 20);
        EFI_EVENT ev;
        if (!stk || BS->CreateEvent(EVT_NOTIFY_SIGNAL, TPL_CALLBACK, noop_notify, 0, &ev)) break;
        apa[k].cr3 = new_cr3; apa[k].stack_top = (uint64_t)(stk + (1 << 20));
        if (!mp->StartupThisAP(mp, ap_entry, i, ev, 0, &apa[k], 0)) k++;
    }
    double t0 = now();
    while (__atomic_load_n(&arrived, __ATOMIC_ACQUIRE) < k && now() - t0 < 2.0) __builtin_ia32_pause();
    n_th = 1 + __atomic_load_n(&arrived, __ATOMIC_ACQUIRE);
    if (n_th > 1) dlm_parallel = pool_run;
    kprintf("cpu: %llu logical (%llu enabled), started %d APs, %d threads %s\n",
            (uint64_t)n, (uint64_t)en, k, n_th, n_th == k + 1 ? "PASS" : "FAIL");
}

/* ---------- model state ---------- */
static dlm_model m;
static dlm_tok tk;
static dlm_scratch s;
static dlm_kv kv;
static dlm_rs rs;
static float *xbuf, *logits;
static uint64_t nkv, ncv, nss;
static void state_reset(void) {
    memset(kv.k, 0, nkv * 4); memset(kv.v, 0, nkv * 4);
    memset(rs.conv, 0, ncv * 4); memset(rs.ssm, 0, nss * 4);
}
static uint32_t argmax(void) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < m.h->vocab; i++) if (logits[i] > logits[b]) b = i;
    return b;
}

static int fails;
static void verdict(int ok) { kprintf(" %s\n", ok ? "PASS" : "FAIL"); fails += !ok; }

static void selftest(void) {
    uint64_t sz;
    const uint8_t *b = read_whole("SELFTEST.BIN", &sz);
    if (!b) { kprintf("selftest: no \\DLM\\SELFTEST.BIN, skipped\n"); return; }
    const st_head *sh = (const st_head *)b;
    const char *praw = (const char *)(sh + 1);
    const uint32_t *pid = (const uint32_t *)(praw + ((sh->prompt_len + 3) & ~3u));
    static char prompt[1024];
    if (sh->prompt_len >= sizeof prompt) { kprintf("selftest: prompt too long"); verdict(0); return; }
    memcpy(prompt, praw, sh->prompt_len); prompt[sh->prompt_len] = 0;
    const uint32_t *gid = pid + sh->n_prompt;
    const float *glg = (const float *)(gid + sh->n_gen);
    if (sh->magic != ST_MAGIC || (const uint8_t *)(glg + sh->n_gen) > b + sz || sh->n_prompt + sh->n_gen + 2 > CTX) {
        kprintf("selftest: bad SELFTEST.BIN"); verdict(0); return;
    }
    /* weights checksum over the virtual window = what the engine reads */
    double t0 = now();
    st_sum cs = {0, 0};
    st_checksum(&cs, m.base, sh->weight_bytes);
    double t = now() - t0;
    kprintf("checksum: %016llx over %llu MiB (%.1f GB/s)", cs.b, sh->weight_bytes >> 20, sh->weight_bytes / 1e9 / t);
    verdict(sh->weight_bytes == m.h->file_size && cs.a == sh->sum_a && cs.b == sh->sum_b);

    static uint32_t ids[1024];
    int n = tok_encode(&tk, prompt, sh->prompt_len, ids, 1024), same = n == (int)sh->n_prompt;
    for (int i = 0; same && i < n; i++) same = ids[i] == pid[i];
    kprintf("tokenizer: prompt \"%s\" -> %d ids", prompt, n);
    verdict(same);

    state_reset();
    uint32_t pos = 0;
    t0 = now();
    for (uint32_t i = 0; i < sh->n_prompt; i++)
        engine_forward(&m, pid[i], pos++, xbuf, &kv, &rs, &s, i + 1 == sh->n_prompt ? logits : 0);
    double tp = now() - t0;
    int match = 0, first_bad = -1;
    double md = 0;
    t0 = now();
    kprintf("greedy:");
    for (uint32_t g = 0; g < sh->n_gen; g++) {
        uint32_t tok = argmax();
        if (tok == gid[g]) match++; else if (first_bad < 0) first_bad = g;
        double d = logits[tok] - glg[g]; if (d < 0) d = -d; if (tok == gid[g] && d > md) md = d;
        uint32_t l; const uint8_t *tb = tok_decode(&tk, gid[g], &l);
        if (tb) out_bytes(tb, l);
        oflush();
        if (g + 1 < sh->n_gen) engine_forward(&m, gid[g], pos++, xbuf, &kv, &rs, &s, logits);  /* teacher-forced */
    }
    double tg = now() - t0;
    kprintf("\ngreedy: %d/%u ids match (first mismatch %d), max logit diff %.2e", match, sh->n_gen, first_bad, md);
    verdict(match == (int)sh->n_gen && md < 1e-2);
    kprintf("speed: prompt %u tok %.2f tok/s, decode %u tok %.2f tok/s, %d threads\n",
            sh->n_prompt, sh->n_prompt / tp, sh->n_gen - 1, (sh->n_gen - 1) / tg, n_th);
}

/* ---------- chat ---------- */
static uint64_t rng;
static float frand(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (float)((rng * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f;
}
#define MAXK 64
static uint32_t sample(float temp, float top_p, int top_k) {
    if (temp <= 0.f) return argmax();
    uint32_t id[MAXK]; float v[MAXK]; int n = 0;
    if (top_k > MAXK) top_k = MAXK;
    for (uint32_t i = 0; i < m.h->vocab; i++) {
        if (n == top_k && logits[i] <= v[n - 1]) continue;
        int j = n < top_k ? n++ : n - 1;
        while (j > 0 && v[j - 1] < logits[i]) { v[j] = v[j - 1]; id[j] = id[j - 1]; j--; }
        v[j] = logits[i]; id[j] = i;
    }
    float sum = 0.f;
    for (int i = 0; i < n; i++) { v[i] = f_expf((v[i] - v[0]) / temp); sum += v[i]; }
    float cum = 0.f; int mm = n;
    for (int i = 0; i < n; i++) { cum += v[i] / sum; if (cum >= top_p) { mm = i + 1; break; } }
    float tot = 0.f;
    for (int i = 0; i < mm; i++) tot += v[i];
    float r = frand() * tot;
    for (int i = 0; i < mm; i++) { r -= v[i]; if (r <= 0.f) return id[i]; }
    return id[mm - 1];
}
static int getkey(EFI_INPUT_KEY *k) {
    for (;;) {
        if (!ST->ConIn->ReadKeyStroke(ST->ConIn, k)) return 0;
        BS->Stall(2000);
    }
}
static int readline(char *buf, int cap) {
    int n = 0;
    for (;;) {
        EFI_INPUT_KEY k;
        getkey(&k);
        if (k.ch == '\r' || k.ch == '\n') { kprintf("\n"); buf[n] = 0; return n; }
        if (k.ch == 8) {
            if (n) { while (n > 1 && (buf[n - 1] & 0xC0) == 0x80) n--; n--; kprintf("\b \b"); }
            continue;
        }
        uint32_t c = k.ch;
        if (c < 32 || n + 4 >= cap) continue;
        if (c < 0x80) buf[n++] = c;
        else if (c < 0x800) { buf[n++] = 0xC0 | c >> 6; buf[n++] = 0x80 | (c & 63); }
        else { buf[n++] = 0xE0 | c >> 12; buf[n++] = 0x80 | (c >> 6 & 63); buf[n++] = 0x80 | (c & 63); }
        oput(c); oflush();
    }
}
/* chat log \DLM\CHAT.IDS (M8b): every fed token id; where logits were computed also our top-2 (format of
 * tools/llama_top.c). "reset" starts a new segment. Rewritten after each reply; checked in WSL by llama_top ids mode. */
#define CLOG_CAP (4u << 20)
static char clog[CLOG_CAP];
static uint32_t clog_n, clog_fresh = 1, clog_ok = 1;
static void clog_line(const char *f, ...) {
    if (clog_n + 160 > CLOG_CAP) return;
    va_list ap; va_start(ap, f);
    clog_n += vfmt(clog + clog_n, 160, f, ap);
    va_end(ap);
}
static void clog_tok(uint32_t tok, uint32_t pos, int haslog) {
    if (!haslog) { clog_line("pos %u in %u\n", pos, tok); return; }
    uint32_t a = argmax(), b = a ? 0 : 1;
    for (uint32_t j = 0; j < m.h->vocab; j++) if (j != a && logits[j] > logits[b]) b = j;
    clog_line("pos %u in %u | top %u %.3f | 2nd %u %.3f | margin %.3f\n", pos, tok, a, logits[a], b, logits[b],
              logits[a] - logits[b]);
}
static void clog_save(void) {
    if (!clog_ok) return;
    EFI_FILE_PROTOCOL *f = fcreate8("CHAT.IDS", clog_fresh);
    UINTN n = clog_n;
    if (!f || f->Write(f, &n, clog) || n != clog_n) { clog_ok = 0; kprintf("\n(chat log: write to \\DLM\\CHAT.IDS failed, logging off)"); }
    if (f) f->Close(f);
    clog_fresh = 0;
}
static void chat(void) {
    static char line[4096], fmt[8192];
    static uint32_t ids[4096];
    uint32_t im_end = tok_find(&tk, "<|im_end|>"), eot = tok_find(&tk, "<|endoftext|>");
    float temp = 0.7f;
    uint32_t pos = 0;
    state_reset();
    kprintf("\nDirectLLM chat: ctx %u, temp %.2f. /reset, /greedy, /temp, /off (power off)\n", CTX, temp);
    for (;;) {
        kprintf("\n> ");
        int ln = readline(line, sizeof line);
        if (!ln) continue;
        if (!memcmp(line, "/off", 5)) return;
        if (!memcmp(line, "/greedy", 8)) { temp = 0.f; kprintf("(greedy)"); continue; }
        if (!memcmp(line, "/temp", 6)) { temp = 0.7f; kprintf("(temp 0.7)"); continue; }
        if (!memcmp(line, "/reset", 7)) { state_reset(); pos = 0; clog_line("reset\n"); kprintf("(conversation cleared)"); continue; }
        int fl = chat_format_turn(fmt, sizeof fmt, 0, line, pos > 0);
        int n = fl < 0 ? -1 : tok_encode(&tk, fmt, fl, ids, 4096);
        if (n < 0) { kprintf("(input too long)"); continue; }
        if (pos + n + 2 >= CTX) { kprintf("(context full: /reset)"); continue; }
        double t0 = now();
        for (int i = 0; i < n; i++) {
            engine_forward(&m, ids[i], pos, xbuf, &kv, &rs, &s, i == n - 1 ? logits : 0);
            clog_tok(ids[i], pos++, i == n - 1);
        }
        double t1 = now();
        int g = 0;
        while (pos + 1 < CTX) {
            uint32_t tok = sample(temp, 0.8f, 20);
            g++;
            if (tok == im_end || tok == eot) break;
            uint32_t l; const uint8_t *tb = tok_decode(&tk, tok, &l);
            if (tb) { out_bytes(tb, l); oflush(); }
            EFI_INPUT_KEY k;
            if (!ST->ConIn->ReadKeyStroke(ST->ConIn, &k) && k.scan == 0x17) break;   /* Esc stops the reply */
            engine_forward(&m, tok, pos, xbuf, &kv, &rs, &s, logits);
            clog_tok(tok, pos++, 1);
        }
        engine_forward(&m, im_end, pos, xbuf, &kv, &rs, &s, 0);
        clog_tok(im_end, pos++, 0);
        double t2 = now();
        clog_save();
        kprintf("\n[prompt %d tok %.1f tok/s | reply %d tok %.2f tok/s | ctx %u/%u]", n, n / (t1 - t0), g, g / (t2 - t1), pos, CTX);
    }
}

static EFI_STATUS finish(void) {
    kprintf("power off\n");
    ST->RuntimeServices->ResetSystem(EfiResetShutdown, 0, 0, 0);
    return 0;
}

EFI_STATUS efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE *st) {
    ST = st; BS = st->BootServices;
    BS->SetWatchdogTimer(0, 0, 0, 0);                  /* firmware arms 5 min for boot options */
    kprintf("\nDirectLLM M8 (UEFI app)\n");
    uint64_t c0 = __builtin_ia32_rdtsc();
    BS->Stall(100000);
    tsc_hz = (double)(__builtin_ia32_rdtsc() - c0) * 10.0;
    rng = __builtin_ia32_rdtsc() | 1;
    kprintf("cpu: AVX2 enabled, tsc %.2f GHz\n", tsc_hz / 1e9);

    EFI_LOADED_IMAGE_PROTOCOL *li;
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *fs;
    if (BS->HandleProtocol(image, &LOADED_IMAGE_GUID, (void **)&li) ||
        BS->HandleProtocol(li->DeviceHandle, &SFS_GUID, (void **)&fs) || fs->OpenVolume(fs, &root)) {
        kprintf("boot volume: cannot open FAIL\n"); return finish();
    }
    /* header first: decides where the tensors live */
    EFI_FILE_PROTOCOL *f = fopen8("MODEL.DLM");
    static dlm_header hd;
    if (!f || fread_n(f, &hd, sizeof hd) || hd.magic != DLM_MAGIC) { kprintf("model: \\DLM\\MODEL.DLM missing or bad FAIL\n"); return finish(); }
    uint64_t dsize = fsize(f);
    f->Close(f);
    const int ext = (hd.flags & DLM_FLAG_EXT_WEIGHTS) != 0;
    const uint64_t wbytes = ext ? hd.file_size : dsize;
    /* state memory is allocated after the weights: keep it out of the region estimate */
    uint64_t n_full = 0;
    for (uint32_t l = 0; l < hd.n_layers; l++) n_full += hd.layer_type[l] == DLM_LAYER_FULL;
    uint64_t per_tok = 2 * n_full * hd.n_head_kv * hd.head_dim * 4;
    uint64_t fixed = (hd.n_layers - n_full) * (uint64_t)hd.lin_n_v_heads * hd.lin_v_dim * hd.lin_k_dim * 4 + (64ull << 20);
    if (region_alloc(wbytes, fixed, per_tok) || region_map()) return finish();

    int rc;
    if (ext) {
        uint64_t sz;
        const uint8_t *dlm = read_whole("MODEL.DLM", &sz);
        if (!dlm || (rc = engine_init(&m, dlm, sz))) { kprintf("model: engine_init FAIL\n"); return finish(); }
        const char *wp = (const char *)dlm + m.h->off_wpath, *bn = wp;
        for (const char *q = wp; *q; q++) if (*q == '/' || *q == '\\') bn = q + 1;
        if (load_weights(bn, wbytes)) return finish();
        if ((rc = engine_bind_weights(&m, (const void *)VBASE, wbytes))) { kprintf("model: bind rc=%d FAIL\n", rc); return finish(); }
    } else {
        if (load_weights("MODEL.DLM", wbytes)) return finish();
        if ((rc = engine_init(&m, (const void *)VBASE, wbytes))) { kprintf("model: engine_init rc=%d FAIL\n", rc); return finish(); }
    }
    const dlm_header *h = m.h;
    kprintf("model: %u layers, dim %u, vocab %u, %s weights\n", h->n_layers, h->dim, h->vocab, ext ? "GGUF" : ".dlm");

    const uint8_t *blob = m.file + h->off_tokenizer;
    uint64_t need = tok_mem_bytes(blob, h->tokenizer_bytes);
    void *tm = need ? palloc(need) : 0;
    nkv = engine_kv_floats(&m, CTX); ncv = engine_rs_conv_floats(&m); nss = engine_rs_ssm_floats(&m);
    float *sb = palloc(engine_scratch_floats(&m, CTX) * 4 + 64);
    kv.k = palloc(nkv * 4); kv.v = palloc(nkv * 4); kv.max_seq = CTX;
    rs.conv = palloc(ncv * 4); rs.ssm = palloc(nss * 4);
    xbuf = palloc(h->dim * 4); logits = palloc((uint64_t)h->vocab * 4);
    if (!tm || tok_init(&tk, blob, h->tokenizer_bytes, tm) || !sb || !kv.k || !kv.v || !rs.conv || !rs.ssm || !xbuf || !logits) {
        kprintf("state: allocation/tokenizer FAIL\n"); return finish();
    }
    engine_scratch_bind(&m, &s, sb, CTX);

    start_aps(MAXTH);
    selftest();
    kprintf("selftest: %s\n", fails ? "FAIL" : "ALL PASS");

    kprintf("press any key within 10 s for chat (no key: power off)\n");
    ST->ConIn->Reset(ST->ConIn, 0);
    for (int i = 0; i < 1000; i++) {
        EFI_INPUT_KEY k;
        if (!ST->ConIn->ReadKeyStroke(ST->ConIn, &k)) { chat(); break; }
        BS->Stall(10000);
    }
    return finish();
}
