/* selftest.h — boot self-test reference (written by build/mkselftest on the host, checked by the UEFI app).
 * File layout (little-endian):
 *   st_head, prompt text (prompt_len bytes, padded to 4), u32 prompt_ids[n_prompt],
 *   u32 gen_ids[n_gen], f32 gen_logit[n_gen] (logit of the chosen id at each greedy step)
 * Freestanding. */
#ifndef SELFTEST_H
#define SELFTEST_H
#include <stdint.h>

#define ST_MAGIC 0x31545344u     /* "DST1" */
typedef struct {
    uint32_t magic, n_prompt, n_gen, prompt_len;
    uint64_t weight_bytes;        /* bytes summed: the whole weights file (GGUF for EXT_WEIGHTS, else the .dlm) */
    uint64_t sum_a, sum_b;        /* st_checksum */
} st_head;

/* Fletcher-style over u64 words (tail zero-padded): a += w, b += a (mod 2^64). Order-sensitive. */
typedef struct { uint64_t a, b; } st_sum;
static inline void st_checksum(st_sum *s, const uint8_t *p, uint64_t n) {
    uint64_t a = s->a, b = s->b, i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; __builtin_memcpy(&w, p + i, 8); a += w; b += a; }
    if (i < n) { uint64_t w = 0; for (uint64_t j = 0; i + j < n; j++) w |= (uint64_t)p[i + j] << (8 * j); a += w; b += a; }
    s->a = a; s->b = b;
}
#endif
