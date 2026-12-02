/* pool.h — hosted thread pool for dlm_parallel. */
#ifndef POOL_H
#define POOL_H
int pool_start(int n_threads);   /* sets dlm_parallel; returns threads actually running */
#endif
