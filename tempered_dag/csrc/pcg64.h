/* NumPy's PCG64 in C: the same generator and the same calls as np.random.Generator (integers
 * with 32-bit Lemire rejection, random with 53 bits), starting from the state of a Python
 * generator (tempered_dag/native.py, generator_states). */
#ifndef TDS_PCG64_H
#define TDS_PCG64_H

#include <stdint.h>

typedef unsigned __int128 u128;

typedef struct {
    u128 state, inc;
    int has_uint32;      /* NumPy keeps the upper half of a 64-bit number ... */
    uint32_t uinteger;   /* ... for the next 32-bit request */
} pcg64_t;

static const u128 PCG_MULTIPLIER =
    ((u128) 0x2360ED051FC65DA4ULL << 64) | (u128) 0x4385DF649FCCF645ULL;

static inline uint64_t pcg_next64(pcg64_t *g) {
    g->state = g->state * PCG_MULTIPLIER + g->inc;
    uint64_t x = (uint64_t) (g->state >> 64) ^ (uint64_t) g->state;
    unsigned rot = (unsigned) (g->state >> 122);
    return (x >> rot) | (x << ((-rot) & 63));
}

static inline uint32_t pcg_next32(pcg64_t *g) {
    if (g->has_uint32) {
        g->has_uint32 = 0;
        return g->uinteger;
    }
    uint64_t next = pcg_next64(g);
    g->has_uint32 = 1;
    g->uinteger = (uint32_t) (next >> 32);
    return (uint32_t) (next & 0xffffffffULL);
}

/* Generator.random() */
static inline double pcg_double(pcg64_t *g) {
    return (double) (pcg_next64(g) >> 11) * (1.0 / 9007199254740992.0);
}

/* Generator.integers(0, high) with 1 <= high < 2^32 (32-bit Lemire) */
static inline int64_t pcg_integer(pcg64_t *g, int64_t high) {
    uint32_t rng = (uint32_t) (high - 1);
    if (rng == 0) return 0;   /* NumPy draws nothing */
    uint32_t excl = rng + 1;
    uint64_t m = (uint64_t) pcg_next32(g) * excl;
    uint32_t leftover = (uint32_t) m;
    if (leftover < excl) {
        uint32_t threshold = (UINT32_MAX - rng) % excl;
        while (leftover < threshold) {
            m = (uint64_t) pcg_next32(g) * excl;
            leftover = (uint32_t) m;
        }
    }
    return (int64_t) (m >> 32);
}

static inline void pcg_load(pcg64_t *g, const uint64_t *words, int has_uint32, uint32_t uinteger) {
    g->state = ((u128) words[0] << 64) | words[1];
    g->inc = ((u128) words[2] << 64) | words[3];
    g->has_uint32 = has_uint32;
    g->uinteger = uinteger;
}

#endif
