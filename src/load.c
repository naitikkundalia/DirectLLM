/* load.c — host loader: mmap a .dlm, and for DLM_FLAG_EXT_WEIGHTS also the GGUF it points into. */
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "load.h"

static const uint8_t *map_file(const char *path, uint64_t *size, int populate) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 0; }
    struct stat st;
    if (fstat(fd, &st)) { perror(path); close(fd); return 0; }
    /* pre-fault only files that surely fit in RAM; a 27B GGUF streams from page cache on demand */
    int fl = MAP_PRIVATE | (populate && st.st_size <= (4ll << 30) ? MAP_POPULATE : 0);
    void *p = mmap(0, st.st_size, PROT_READ, fl, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return 0; }
    *size = st.st_size;
    return p;
}

const uint8_t *dlm_load(const char *path, dlm_model *m, int populate) {
    uint64_t size, wsize;
    const uint8_t *f = map_file(path, &size, populate);
    if (!f) return 0;
    int rc = engine_init(m, f, size);
    if (rc) { fprintf(stderr, "%s: engine_init rc=%d\n", path, rc); return 0; }
    if (m->h->flags & DLM_FLAG_EXT_WEIGHTS) {
        const char *wp = (const char *)f + m->h->off_wpath;
        const uint8_t *w = map_file(wp, &wsize, populate);
        if (!w) return 0;
        rc = engine_bind_weights(m, w, wsize);
        if (rc) { fprintf(stderr, "%s: weights %s rc=%d (size %llu, want %llu)\n", path, wp, rc,
                          (unsigned long long)wsize, (unsigned long long)m->h->file_size); return 0; }
    }
    return f;
}
