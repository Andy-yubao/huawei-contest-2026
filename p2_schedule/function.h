#ifndef FUNCTION_H
#define FUNCTION_H

#include <cstdint>
#include <cmath>
#include <cstring>

// ============ Problem Size Constants (with padding) ============
#define MAX_N 55
#define MAX_P 35
#define MAX_K 40
#define MAX_T 20
#define MAX_M 10
#define MAX_RU_SIZE 12

// ============ Global Penalty LUT ============
extern const double PENALTY_LUT[11];

// ============ Function Declarations ============
void solve();

// Cap lookup: FSE → transmission rate (inline, no branching beyond if-else)
inline int cap_lookup(double fse) {
    if (fse <= -10.0) return 0;
    if (fse <= 0.0)   return 8;
    if (fse <= 3.0)   return 24;
    if (fse <= 10.0)  return 90;
    if (fse <= 15.0)  return 120;
    if (fse <= 20.0)  return 162;
    return 222;
}

// lin2db: 10 * log10(x)
inline double lin2db(double x) {
    return 10.0 * log10(x);
}

// ============ XorShift32 PRNG (faster than rand(), no locks) ============
inline uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline double fast_rand_01(uint32_t& state) {
    return static_cast<double>(xorshift32(state)) * (1.0 / 4294967296.0);
}

#endif
