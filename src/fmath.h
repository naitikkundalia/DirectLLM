#ifndef FMATH_H
#define FMATH_H
#include <stdint.h>
double f_exp(double x);
double f_log(double x);
void   f_sincos(double x, double *s, double *c);
static inline float f_sqrtf(float x) { return __builtin_sqrtf(x); }
/* single-precision exp (Cephes expf polynomial, ~1 ulp), branch-free so loops vectorize.
 * Clamped to [-87.3, 88.3]: tiny results flush to ~1e-38 instead of 0, never inf. */
static inline float f_expf(float x) {
    x = x < -87.3f ? -87.3f : x > 88.3f ? 88.3f : x;
    float n = __builtin_floorf(x * 1.44269504088896341f + 0.5f);
    float r = x - n * 0.693359375f + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.f;
    union { int32_t i; float f; } u = { ((int32_t)n + 127) << 23 };
    return p * u.f;
}
#endif
