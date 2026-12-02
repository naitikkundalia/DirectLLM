/* load.h — hosted loader (mmap). */
#ifndef LOAD_H
#define LOAD_H
#include "engine.h"
/* map + engine_init (+ map/bind the GGUF for EXT_WEIGHTS files). Returns the .dlm mapping, 0 = error.
 * populate: pre-fault pages (ignored for files over 4 GiB). */
const uint8_t *dlm_load(const char *path, dlm_model *m, int populate);
#endif
