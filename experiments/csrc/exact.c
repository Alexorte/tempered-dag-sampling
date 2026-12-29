/* Exact edge probabilities under a uniform prior over DAGs, in C with OpenMP.
 *
 * With A_x(S) = log sum_{Pa subset of S} exp(s_x(Pa)):
 *
 * - Z(S), the sum over the DAGs on S, by inclusion-exclusion over the sinks T:
 *     Z(S) = sum_{T non-empty in S} (-1)^(|T|+1) Z(S \ T) prod_{x in T} exp(A_x(S \ T)).
 * - P(u -> v) = Z_u(V) / Z(V), where Z_u repeats the recursion counting only the DAGs with
 *   u -> v. The d - 1 edges into v go together, on a linear scale, as ratios in [0, 1], so
 *   each term of Z(S) is computed once: O(d 3^d) exponentials. Feasible up to about 22
 *   variables.
 *
 * Tables are indexed by bit masks (bit i = variable i). Checks: Z(V) also comes from a
 * different recursion, over the sources, and both must agree; the margin of each subtraction
 * says how many digits are lost. Called from experiments/exact.py. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t mask_t;

#define MAX_VARIABLES 24
#define MAX_OUTSIDE 16     /* parents from outside per node (linked blocks) */

static inline double log_add(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b));
}

/* One-pass log-sum-exp: sum = exp(max) * scale */
typedef struct { double max, scale; } lse_t;

static inline void lse_init(lse_t *acc) { acc->max = -INFINITY; acc->scale = 0.; }

static inline void lse_add(lse_t *acc, double t) {
    if (t <= acc->max) {
        acc->scale += exp(t - acc->max);
    } else if (t != -INFINITY) {
        acc->scale = acc->scale * exp(acc->max - t) + 1.;
        acc->max = t;
    }
}

static inline double lse_value(const lse_t *acc) {
    return acc->max == -INFINITY ? -INFINITY : acc->max + log(acc->scale);
}

/* log(P - N) from log P and log N; -inf if P <= N. margin = 1 - N / P */
static inline double log_sub(double p, double n, double *margin) {
    if (n == -INFINITY) { *margin = 1.; return p; }
    if (!(p > n)) { *margin = 0.; return -INFINITY; }
    *margin = -expm1(n - p);
    return p + log(*margin);
}

static int popcount(mask_t x) { return __builtin_popcount(x); }

/* ------------------------------------------------------------------------ */
/* Local BDeu scores                                                        */
/* ------------------------------------------------------------------------ */

typedef struct {
    int n, d, v, max_parents;
    const int32_t *codes;      /* by columns: codes[x * n + row] */
    const int32_t *levels;
    double ess;
    double *table;             /* row v of the table, 2^d entries */
    int32_t *ids;              /* ids[k * n + row]: configuration of the parents */
    int32_t *num_configs;      /* configurations observed at each depth */
    double *q;                 /* possible configurations at each depth */
    int32_t *lookup, *count_j, *count_jk, *hist_j, *hist_jk;
} bdeu_ctx;

static double bdeu_score(bdeu_ctx *c, int depth) {
    const int n = c->n, r = c->levels[c->v];
    const int32_t *ids = c->ids + (size_t) depth * n, *child = c->codes + (size_t) c->v * n;
    const int nj = c->num_configs[depth];
    for (int i = 0; i < n; i++) {
        c->count_j[ids[i]]++;
        c->count_jk[ids[i] * r + child[i]]++;
    }
    int max_j = 0, max_jk = 0;
    for (int j = 0; j < nj; j++) {
        int cj = c->count_j[j];
        c->hist_j[cj]++;
        if (cj > max_j) max_j = cj;
        c->count_j[j] = 0;
        for (int k = 0; k < r; k++) {
            int cjk = c->count_jk[j * r + k];
            if (cjk) {
                c->hist_jk[cjk]++;
                if (cjk > max_jk) max_jk = cjk;
                c->count_jk[j * r + k] = 0;
            }
        }
    }
    double score = 0.;
    const double a_j = c->ess / c->q[depth], a_jk = c->ess / (c->q[depth] * r);
    const double lg_j = lgamma(a_j), lg_jk = lgamma(a_jk);
    for (int m = 1; m <= max_j; m++) {
        if (c->hist_j[m]) { score += c->hist_j[m] * (lg_j - lgamma(a_j + m)); c->hist_j[m] = 0; }
    }
    for (int m = 1; m <= max_jk; m++) {
        if (c->hist_jk[m]) { score += c->hist_jk[m] * (lgamma(a_jk + m) - lg_jk); c->hist_jk[m] = 0; }
    }
    return score;
}

static void bdeu_visit(bdeu_ctx *c, int depth, int start, mask_t parents) {
    c->table[parents] = bdeu_score(c, depth);
    if (depth == c->max_parents) return;
    const int n = c->n;
    const int32_t *ids = c->ids + (size_t) depth * n;
    int32_t *next = c->ids + (size_t) (depth + 1) * n;
    for (int x = start; x < c->d; x++) {
        if (x == c->v) continue;
        const int32_t *col = c->codes + (size_t) x * n;
        const int r = c->levels[x];
        int count = 0;
        for (int i = 0; i < n; i++) {
            int key = ids[i] * r + col[i];
            if (c->lookup[key] < 0) c->lookup[key] = count++;
            next[i] = c->lookup[key];
        }
        for (int i = 0; i < n; i++) c->lookup[ids[i] * r + col[i]] = -1;
        c->num_configs[depth + 1] = count;
        c->q[depth + 1] = c->q[depth] * r;
        bdeu_visit(c, depth + 1, x + 1, parents | ((mask_t) 1 << x));
    }
}

/* table[v * 2^d + Pa] = BDeu(v | Pa); -inf if Pa contains v or has more than max_parents */
int tdx_bdeu_table(const int32_t *codes, int n, int d, const int32_t *levels, double ess,
                   int max_parents, double *table) {
    if (d < 1 || d > MAX_VARIABLES || n < 1 || max_parents < 0) return 1;
    if (max_parents > d - 1) max_parents = d - 1;
    const size_t size = (size_t) 1 << d;
    int max_levels = 1;
    for (int x = 0; x < d; x++) if (levels[x] > max_levels) max_levels = levels[x];
    for (size_t i = 0; i < (size_t) d * size; i++) table[i] = -INFINITY;
    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(|:failed)
    for (int v = 0; v < d; v++) {
        bdeu_ctx c = {n, d, v, max_parents, codes, levels, ess, table + (size_t) v * size};
        c.ids = calloc((size_t) (max_parents + 1) * n, sizeof(int32_t));
        c.num_configs = calloc(max_parents + 1, sizeof(int32_t));
        c.q = calloc(max_parents + 1, sizeof(double));
        c.lookup = malloc((size_t) n * max_levels * sizeof(int32_t));
        c.count_j = calloc(n, sizeof(int32_t));
        c.count_jk = calloc((size_t) n * max_levels, sizeof(int32_t));
        c.hist_j = calloc(n + 1, sizeof(int32_t));
        c.hist_jk = calloc(n + 1, sizeof(int32_t));
        if (!c.ids || !c.num_configs || !c.q || !c.lookup || !c.count_j || !c.count_jk
                || !c.hist_j || !c.hist_jk) {
            failed = 1;
        } else {
            for (size_t i = 0; i < (size_t) n * max_levels; i++) c.lookup[i] = -1;
            c.num_configs[0] = 1;
            c.q[0] = 1.;
            bdeu_visit(&c, 0, 0, 0);
        }
        free(c.ids); free(c.num_configs); free(c.q); free(c.lookup);
        free(c.count_j); free(c.count_jk); free(c.hist_j); free(c.hist_jk);
    }
    return failed ? 2 : 0;
}

/* ------------------------------------------------------------------------ */
/* Edge probabilities                                                       */
/* ------------------------------------------------------------------------ */

/* Masks sorted by number of bits: each layer only depends on the previous ones */
static mask_t *masks_by_size(int d, size_t *start) {
    const size_t size = (size_t) 1 << d;
    mask_t *order = malloc(size * sizeof(mask_t));
    if (!order) return NULL;
    size_t pos = 0;
    for (int k = 0; k <= d; k++) {
        start[k] = pos;
        for (size_t S = 0; S < size; S++) if (popcount((mask_t) S) == k) order[pos++] = (mask_t) S;
    }
    start[d + 1] = pos;
    return order;
}

/* Log-scale zeta transform: row[S] = log of the sum over the subsets of S */
static void zeta(double *row, int d) {
    const size_t size = (size_t) 1 << d;
    for (int i = 0; i < d; i++)
        for (size_t S = 0; S < size; S++)
            if (S >> i & 1) row[S] = log_add(row[S], row[S ^ ((size_t) 1 << i)]);
}

/* Input: table (d x 2^d) of local scores, overwritten. Output: probs[u * d + v] = P(u -> v);
 * returns log Z(V), or NAN on failure.
 *
 * Parents from outside (linked blocks, experiments/blocks.py): the table already adds up, for
 * each set of inside parents P, the outside sets Q allowed with P: log sum_Q exp(s_x(P u Q)).
 * For the outside parent j of node outside_target[j], outside_table[j][P] is the same sum over
 * the Q that contain j only (overwritten), and outside_probs[j] = P(j -> outside_target[j]).
 * Outside parents cannot close cycles, so this is one more ratio in the same recursion.
 *
 * diagnostics[0]: |log Z(V) by sinks - by sources|; [1]: smallest margin of the subtractions;
 * [2]: largest sum of absolute values of the terms of an edge ratio (times the machine epsilon,
 * the scale of the absolute rounding error); [3]: negative ratios, taken as 0. */
double tdx_edges(int d, double *table, int n_outside, const int32_t *outside_target,
                 double *outside_table, double *probs, double *outside_probs,
                 double *diagnostics) {
    if (d < 1 || d > MAX_VARIABLES || n_outside < 0) return NAN;
    const size_t size = (size_t) 1 << d;
    const mask_t full = (mask_t) (size - 1);
    int outside[MAX_VARIABLES] = {0}, which[MAX_VARIABLES][MAX_OUTSIDE];
    int most = 0;
    for (int j = 0; j < n_outside; j++) {
        const int v = outside_target[j];
        if (v < 0 || v >= d || outside[v] >= MAX_OUTSIDE) return NAN;
        which[v][outside[v]++] = j;
        if (outside[v] > most) most = outside[v];
    }
    const int W = d + most;   /* ratios per mask: inside and outside parents */
    double *A = table;
    double *At = malloc(size * d * sizeof(double));
    double *log_z = malloc(size * sizeof(double));
    double *log_b = malloc(size * sizeof(double));
    double *F = malloc(size * W * sizeof(double));
    size_t start[MAX_VARIABLES + 2];
    mask_t *order = masks_by_size(d, start);
    if (!At || !log_z || !log_b || !F || !order) {
        free(At); free(log_z); free(log_b); free(F); free(order);
        return NAN;
    }

#pragma omp parallel for schedule(static)
    for (int x = 0; x < d; x++) zeta(A + (size_t) x * size, d);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n_outside; j++) zeta(outside_table + (size_t) j * size, d);
#pragma omp parallel for schedule(static)
    for (size_t S = 0; S < size; S++)
        for (int x = 0; x < d; x++) At[S * d + x] = A[(size_t) x * size + S];

    double min_margin = 1., edge_terms = 0.;
    long negative = 0;
    int failed = 0;

    /* Z(S), over the sinks */
    log_z[0] = 0.;
    for (int k = 1; k <= d; k++) {
#pragma omp parallel for schedule(dynamic, 64) reduction(min:min_margin) reduction(|:failed)
        for (size_t idx = start[k]; idx < start[k + 1]; idx++) {
            const mask_t S = order[idx];
            lse_t pos, neg;
            lse_init(&pos); lse_init(&neg);
            for (mask_t T = S; T; T = (T - 1) & S) {
                const mask_t R = S ^ T;
                const double *a = At + (size_t) R * d;
                double t = log_z[R];
                for (mask_t bits = T; bits; bits &= bits - 1) t += a[__builtin_ctz(bits)];
                lse_add(popcount(T) & 1 ? &pos : &neg, t);
            }
            double margin;
            log_z[S] = log_sub(lse_value(&pos), lse_value(&neg), &margin);
            if (margin < min_margin) min_margin = margin;
            if (log_z[S] == -INFINITY) failed = 1;
        }
    }

    /* Check, over the sources: B(R) = sum_{T non-empty in R} (-1)^(|T|+1) B(R \ T)
     * prod_{x in T} exp(A_x(V \ R)), the sum over the parents of R chosen in the whole V
     * without cycles in R. B(V) = Z(V). */
    log_b[0] = 0.;
    for (int k = 1; k <= d; k++) {
#pragma omp parallel reduction(min:min_margin) reduction(|:failed)
        {
            double *partial = malloc(((size_t) 1 << k) * sizeof(double));
            double a[MAX_VARIABLES];
            if (!partial) failed = 1;
#pragma omp for schedule(dynamic, 64)
            for (size_t idx = start[k]; idx < start[k + 1]; idx++) {
                if (!partial) continue;
                const mask_t R = order[idx], Q = full ^ R;
                int pos_bits = 0;
                for (mask_t bits = R; bits; bits &= bits - 1)
                    a[pos_bits++] = A[(size_t) __builtin_ctz(bits) * size + Q];
                lse_t pos, neg;
                lse_init(&pos); lse_init(&neg);
                partial[0] = 0.;
                mask_t T = 0;   /* i counts the subsets of R, and T is the same subset */
                for (size_t i = 1; i < ((size_t) 1 << k); i++) {
                    T = (T - R) & R;
                    partial[i] = partial[i & (i - 1)] + a[__builtin_ctzll(i)];
                    lse_add(popcount(T) & 1 ? &pos : &neg, partial[i] + log_b[R ^ T]);
                }
                double margin;
                log_b[R] = log_sub(lse_value(&pos), lse_value(&neg), &margin);
                if (margin < min_margin) min_margin = margin;
                if (log_b[R] == -INFINITY) failed = 1;
            }
            free(partial);
        }
    }

    /* Edges into v, all at once:
     *   F[R][u] = Z_u(R) / Z(R)                    if v is in R,
     *   F[R][u] = 1 - exp(A_v(R \ {u}) - A_v(R))   if not (the part of exp(A_v(R)) with u),
     * and for S with v, with w = Z(R) prod_{x in T} exp(A_x(R)) / Z(S) and R = S \ T,
     *   F[S][u] = sum_T (-1)^(|T|+1) w F[R][u]. */
    for (size_t i = 0; i < (size_t) d * d; i++) probs[i] = 0.;
    for (int j = 0; j < n_outside; j++) outside_probs[j] = 0.;
    for (int v = 0; v < d && !failed; v++) {
        const size_t vbit = (size_t) 1 << v;
        const double *Av = A + (size_t) v * size;
        const int m = d + outside[v];
#pragma omp parallel for schedule(static)
        for (size_t R = 0; R < size; R++) {
            if (R & vbit) continue;
            for (int u = 0; u < d; u++)
                F[R * W + u] = (R >> u & 1) ? -expm1(Av[R ^ ((size_t) 1 << u)] - Av[R]) : 0.;
            for (int k = 0; k < outside[v]; k++)
                F[R * W + d + k] = exp(outside_table[(size_t) which[v][k] * size + R] - Av[R]);
        }
        for (int k = 1; k <= d; k++) {
#pragma omp parallel for schedule(dynamic, 64) reduction(max:edge_terms) reduction(+:negative)
            for (size_t idx = start[k]; idx < start[k + 1]; idx++) {
                const mask_t S = order[idx];
                if (!(S & vbit)) continue;
                double pos[MAX_VARIABLES + MAX_OUTSIDE] = {0.};
                double neg[MAX_VARIABLES + MAX_OUTSIDE] = {0.};
                for (mask_t T = S; T; T = (T - 1) & S) {
                    const mask_t R = S ^ T;
                    const double *a = At + (size_t) R * d, *f = F + (size_t) R * W;
                    double t = log_z[R] - log_z[S];
                    for (mask_t bits = T; bits; bits &= bits - 1) t += a[__builtin_ctz(bits)];
                    const double w = exp(t);
                    double *acc = popcount(T) & 1 ? pos : neg;
                    for (int u = 0; u < m; u++) acc[u] += w * f[u];
                }
                double *out = F + (size_t) S * W;
                for (int u = 0; u < m; u++) {
                    const double value = pos[u] - neg[u];
                    if (pos[u] + neg[u] > edge_terms) edge_terms = pos[u] + neg[u];
                    if (value < 0.) negative++;
                    out[u] = value > 0. ? value : 0.;
                }
            }
        }
        for (int u = 0; u < d; u++)
            probs[(size_t) u * d + v] = u == v ? 0. : F[(size_t) full * W + u];
        for (int k = 0; k < outside[v]; k++)
            outside_probs[which[v][k]] = F[(size_t) full * W + d + k];
    }
    diagnostics[0] = fabs(log_z[full] - log_b[full]);
    diagnostics[1] = min_margin;
    diagnostics[2] = edge_terms;
    diagnostics[3] = (double) negative;
    const double total = log_z[full];
    free(At); free(log_z); free(log_b); free(F); free(order);
    return failed ? NAN : total;
}
