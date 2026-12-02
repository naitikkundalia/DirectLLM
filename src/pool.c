/* pool.c — hosted spin thread pool implementing dlm_parallel (pthreads). Not part of the core. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <unistd.h>
#include <immintrin.h>
#include "engine.h"
#include "pool.h"

static int n_th = 1;
static void (*job_fn)(void *, int, int);
static void *job_ctx;
static atomic_int gen, done;

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg, seen = 0;
    for (;;) {
        int g, spins = 0;
        while ((g = atomic_load_explicit(&gen, memory_order_acquire)) == seen) {
            _mm_pause();
            if (++spins > 200000) { usleep(200); spins = 200000 - 1000; }   /* idle: back off */
        }
        seen = g;
        job_fn(job_ctx, id, n_th);
        atomic_fetch_add_explicit(&done, 1, memory_order_release);
    }
    return 0;
}

static void run(void (*fn)(void *, int, int), void *ctx) {
    job_fn = fn; job_ctx = ctx;
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    fn(ctx, 0, n_th);
    while (atomic_load_explicit(&done, memory_order_acquire) != n_th - 1) _mm_pause();
}

int pool_start(int n) {
    if (n <= 1) { dlm_parallel = 0; return 1; }
    n_th = n;
    for (int i = 1; i < n; i++) {
        pthread_t t;
        if (pthread_create(&t, 0, worker, (void *)(intptr_t)i)) { n_th = i; break; }
        pthread_detach(t);
    }
    dlm_parallel = n_th > 1 ? run : 0;
    return n_th;
}
