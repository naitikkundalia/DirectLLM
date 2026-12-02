/* tokenizer.h — byte-level BPE for Qwen3.5 (248K vocab) from the .dlm tokenizer blob.
 * Freestanding: no libc; caller owns all memory (size from tok_mem_bytes).
 * Matches HF tokenizers for NFC input (the NFC normalizer itself is not implemented:
 * typed/pasted text is almost always NFC already). Added tokens (<|im_start|>, <think>, ...)
 * are always recognised in the input text, as HF does. */
#ifndef TOKENIZER_H
#define TOKENIZER_H
#include <stdint.h>

#define TOK_MAX_SPECIAL 64

typedef struct {
    uint32_t n_tokens, n_merges;
    const int32_t *type;          /* ggml token type per id (1 normal, 3 control, 4 user-defined, ...) */
    uint32_t *off;                /* [n_tokens+1] raw-byte offsets into pool */
    uint8_t  *pool;               /* decoded (raw byte) token strings */
    uint32_t *str_hash, str_mask; /* id+1, open addressing on raw bytes */
    uint32_t *mrg_hash, mrg_mask; /* 4 u32 per slot: left, right, rank+1, merged id */
    uint32_t byte_id[256];
    uint32_t special[TOK_MAX_SPECIAL], n_special;
    uint8_t  *tmp;                /* 4 KB scratch for building merges */
    const uint8_t *chat_template; /* jinja text from the blob (informational) */
    uint32_t chat_template_len;
} dlm_tok;

uint64_t tok_mem_bytes(const void *blob, uint64_t blob_bytes);   /* 0 = bad blob */
int  tok_init(dlm_tok *t, const void *blob, uint64_t blob_bytes, void *mem);  /* 0 = ok */
uint32_t tok_find(const dlm_tok *t, const char *s);     /* exact token text -> id, 0xFFFFFFFF if none */

/* text -> ids. Returns number of ids, or -1 if `cap` is too small. */
int  tok_encode(const dlm_tok *t, const char *text, uint32_t len, uint32_t *ids, uint32_t cap);
/* id -> raw bytes (not NUL terminated); NULL if id is out of range */
const uint8_t *tok_decode(const dlm_tok *t, uint32_t id, uint32_t *len);

/* Qwen3.5 chat template (non-thinking: assistant turn opens with an empty <think></think>).
 * Writes one user turn ready to generate from; `system` may be NULL. `cont` = 1 when the
 * previous assistant reply ended with <|im_end|> already in the state (adds the "\n").
 * Returns bytes written (NUL terminated), or -1 if `cap` is too small. */
int  chat_format_turn(char *out, uint32_t cap, const char *system, const char *user, int cont);
#endif
