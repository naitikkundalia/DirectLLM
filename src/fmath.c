/* fmath.c — libc-free math for the engine core (double precision, ~1e-15 rel). */
#include "fmath.h"
#include <stdint.h>

static double ldexp_i(double x, int k) {          /* x * 2^k, |k| <= 1022 */
    union { double d; uint64_t u; } s;
    s.u = (uint64_t)(k + 1023) << 52;
    return x * s.d;
}

static double round_d(double x) { return (double)(int64_t)(x + (x >= 0 ? 0.5 : -0.5)); }

double f_exp(double x) {
    if (x < -708.0) return 0.0;
    if (x > 709.0) x = 709.0;
    const double ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    double k = round_d(x * 1.44269504088896338700);
    double r = (x - k * ln2_hi) - k * ln2_lo;        /* |r| <= 0.347 */
    double p = 1.0, t = 1.0;
    for (int i = 1; i <= 13; i++) { t *= r / i; p += t; }
    int ki = (int)k;
    if (ki < -1022) return ldexp_i(ldexp_i(p, ki + 600), -600);
    return ldexp_i(p, ki);
}

double f_log(double x) {                           /* x > 0, normal */
    union { double d; uint64_t u; } s = { x };
    int e = (int)((s.u >> 52) & 0x7FF) - 1023;
    s.u = (s.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;   /* m in [1,2) */
    double m = s.d;
    if (m > 1.41421356237309504880) { m *= 0.5; e++; }
    double z = (m - 1.0) / (m + 1.0), z2 = z * z, t = z, sum = 0.0;
    for (int i = 1; i <= 25; i += 2) { sum += t / i; t *= z2; }
    return 2.0 * sum + e * 6.93147180559945309417e-01;
}

void f_sincos(double x, double *sn, double *cs) {
    const double pio2_hi = 1.57079632673412561417e+00, pio2_lo = 6.07710050650619224932e-11;
    double n = round_d(x * 6.36619772367581382433e-01);
    double r = (x - n * pio2_hi) - n * pio2_lo;      /* |r| <= pi/4 */
    double r2 = r * r, s = r, c = 1.0, ts = r, tc = 1.0;
    for (int i = 1; i <= 8; i++) {
        ts *= -r2 / ((2 * i) * (2 * i + 1)); s += ts;
        tc *= -r2 / ((2 * i - 1) * (2 * i)); c += tc;
    }
    switch ((int64_t)n & 3) {
        case 0: *sn = s;  *cs = c;  break;
        case 1: *sn = c;  *cs = -s; break;
        case 2: *sn = -s; *cs = -c; break;
        default:*sn = -c; *cs = s;  break;
    }
}
