/* Parent-set lists, tempered Gibbs sampling over DAGs, and annealed importance sampling.
 *
 * 1. For every node, all parent sets of at most K parents with their BDeu score, pruned
 *    without changing the answer: a set pi is dropped if, for each u in pi, some proper subset
 *    of pi that contains u scores more than s(pi) + prune. Whenever pi is allowed, that subset
 *    is allowed too, and weighs e^prune times more. With prune = 40 and about 4 million sets
 *    per node, what is dropped weighs less than 4e6 * e^-40 = 2e-11 of what is kept. The empty
 *    set and the sets of one parent are never dropped.
 * 2. Gibbs sampling of the parent sets, one node at a time or in blocks of up to 4 nodes
 *    (Goudie and Mukherjee, JMLR 2016), with parallel tempering (Geyer, 1991).
 * 3. Annealed importance sampling (Neal, 2001) with the one-node Gibbs step. It is a baseline
 *    of the paper, not part of the methods.
 *
 * Graphs are arrays of parent masks: bit u of masks[v] is the edge u -> v. A table of scores
 * is indexed by set size and, within a size, by colexicographic rank (sum_i C(c_i, i), with
 * c_1 < ... < c_k the positions of the parents among the d - 1 variables other than v).
 *
 * Called from tempered_dag/parent_sets.py, tempered_dag/gibbs.py and experiments/competitors.py. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pcg64.h"

#define MAX_VARIABLES 63
#define MAX_PARENTS 8
#define MAX_BLOCK 4
#define TAIL 1e-17          /* stop adding when what is left weighs less than this */
#define UNDERFLOW 1e-250    /* below this, the sum is repeated on another scale */
#define ENUM_FACTOR 4       /* AIS: enumerate if it gives less than 1/4 of the list */

/* ------------------------------------------------------------------------ */
/* Parent sets                                                              */
/* ------------------------------------------------------------------------ */

typedef struct {
    int64_t count, full;     /* kept, and before pruning */
    uint64_t *masks;         /* from highest to lowest score */
    double *scores;
    double *weights;         /* exp(s - s of the first) */
    double empty;            /* s_v(empty set) */
    double *table;           /* score of every set by index, -inf if pruned (NULL with given lists) */
} plist_t;

typedef struct {
    int d, K;
    plist_t *lists;
} model_t;

static int64_t binomial[MAX_VARIABLES + 1][MAX_PARENTS + 2];

static void fill_binomial(void) {
    for (int a = 0; a <= MAX_VARIABLES; a++) {
        binomial[a][0] = 1;
        for (int b = 1; b <= MAX_PARENTS + 1; b++)
            binomial[a][b] = a == 0 ? 0 : binomial[a - 1][b - 1] + binomial[a - 1][b];
    }
}

/* BDeu of the parent sets of v: depth-first, refining the parent configuration of each case */
typedef struct {
    int n, d, v, K;
    const int32_t *codes, *levels;      /* codes by columns: codes[x * n + row] */
    double ess;
    double *scores;                     /* by index */
    uint64_t *masks;
    const int64_t *offset;              /* first index of each size */
    int32_t *ids, *num_configs, *lookup, *count_j, *count_jk, *hist_j, *hist_jk;
    double *q;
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

static void bdeu_visit(bdeu_ctx *c, int depth, int start, uint64_t parents, int64_t rank) {
    int64_t index = c->offset[depth] + rank;
    c->scores[index] = bdeu_score(c, depth);
    c->masks[index] = parents;
    if (depth == c->K) return;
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
        int position = x < c->v ? x : x - 1;
        bdeu_visit(c, depth + 1, x + 1, parents | (1ULL << x),
                   rank + binomial[position][depth + 1]);
    }
}

/* Index of a set given by its sorted positions */
static inline int64_t set_index(const int64_t *offset, const int *positions, int k) {
    int64_t rank = 0;
    for (int i = 0; i < k; i++) rank += binomial[positions[i]][i + 1];
    return offset[k] + rank;
}

typedef struct { double score; int64_t index; } ranked_t;

static int compare_desc(const void *a, const void *b) {   /* ties: by index */
    const ranked_t *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return (x->index > y->index) - (x->index < y->index);
}

/* The list of v: scores of all the sets, pruning and sorting. `allowed`: the parents that v may
 * have (mask); a set with any other parent is not kept. 0 on success. */
static int build_list(plist_t *out, const int32_t *codes, int n, int d, const int32_t *levels,
                      double ess, int K, double prune, int v, uint64_t allowed) {
    const int N = d - 1;
    int64_t offset[MAX_PARENTS + 2];
    offset[0] = 0;
    for (int k = 0; k <= K; k++) offset[k + 1] = offset[k] + binomial[N][k];
    const int64_t total = offset[K + 1];
    int max_levels = 1;
    for (int x = 0; x < d; x++) if (levels[x] > max_levels) max_levels = levels[x];

    int status = 1;
    double *scores = malloc((size_t) total * sizeof(double));
    uint64_t *masks = malloc((size_t) total * sizeof(uint64_t));
    double *best = malloc((size_t) total * (K > 0 ? K : 1) * sizeof(double));  /* M(pi, u) */
    char *keep = malloc((size_t) total);
    ranked_t *order = NULL;
    bdeu_ctx c = {n, d, v, K, codes, levels, ess, scores, masks, offset};
    c.ids = calloc((size_t) (K + 1) * n, sizeof(int32_t));
    c.num_configs = calloc(K + 1, sizeof(int32_t));
    c.q = calloc(K + 1, sizeof(double));
    c.lookup = malloc((size_t) n * max_levels * sizeof(int32_t));
    c.count_j = calloc(n, sizeof(int32_t));
    c.count_jk = calloc((size_t) n * max_levels, sizeof(int32_t));
    c.hist_j = calloc(n + 1, sizeof(int32_t));
    c.hist_jk = calloc(n + 1, sizeof(int32_t));
    if (!scores || !masks || !best || !keep || !c.ids || !c.num_configs || !c.q || !c.lookup
        || !c.count_j || !c.count_jk || !c.hist_j || !c.hist_jk)
        goto done;
    for (size_t i = 0; i < (size_t) n * max_levels; i++) c.lookup[i] = -1;
    c.num_configs[0] = 1;
    c.q[0] = 1.;
    bdeu_visit(&c, 0, 0, 0, 0);

    /* M(pi, u) = max of s(pi') over the subsets pi' of pi that contain u; pi is dropped if, for
     * every u, the maximum over the proper subsets is more than s(pi) + prune */
    int64_t kept = 0;
    for (int k = 0; k <= K; k++) {
        for (int64_t index = offset[k]; index < offset[k + 1]; index++) {
            int positions[MAX_PARENTS], sub[MAX_PARENTS], i = 0;
            for (uint64_t m = masks[index]; m; m &= m - 1) {
                int x = __builtin_ctzll(m);
                positions[i++] = x < v ? x : x - 1;
            }
            double s = scores[index];
            int dominated = k >= 2;
            for (int slot = 0; slot < k; slot++) {
                double proper = -INFINITY;
                for (int t = 0; t < k; t++) {
                    if (t == slot) continue;
                    int j = 0;
                    for (int e = 0; e < k; e++) if (e != t) sub[j++] = positions[e];
                    int64_t below = set_index(offset, sub, k - 1);
                    double value = best[(size_t) below * K + (slot - (t < slot))];
                    if (value > proper) proper = value;
                }
                best[(size_t) index * K + slot] = proper > s ? proper : s;
                if (!(proper > s + prune)) dominated = 0;
            }
            keep[index] = !dominated && !(masks[index] & ~allowed);
            kept += keep[index];
        }
    }

    order = malloc((size_t) kept * sizeof(ranked_t));
    out->masks = malloc((size_t) kept * sizeof(uint64_t));
    out->scores = malloc((size_t) kept * sizeof(double));
    out->weights = malloc((size_t) kept * sizeof(double));
    if (!order || !out->masks || !out->scores || !out->weights) goto done;
    int64_t j = 0;
    for (int64_t index = 0; index < total; index++)
        if (keep[index]) order[j++] = (ranked_t) {scores[index], index};
    qsort(order, (size_t) kept, sizeof(ranked_t), compare_desc);
    for (int64_t i = 0; i < kept; i++) {
        out->masks[i] = masks[order[i].index];
        out->scores[i] = order[i].score;
        out->weights[i] = exp(order[i].score - order[0].score);
    }
    out->count = kept;
    out->full = total;
    out->empty = scores[0];
    for (int64_t index = 0; index < total; index++)
        if (!keep[index]) scores[index] = -INFINITY;
    out->table = scores;
    scores = NULL;
    status = 0;

done:
    free(scores); free(masks); free(best); free(keep); free(order);
    free(c.ids); free(c.num_configs); free(c.q); free(c.lookup);
    free(c.count_j); free(c.count_jk); free(c.hist_j); free(c.hist_jk);
    return status;
}

void tds_free(void *handle) {
    model_t *model = handle;
    if (!model) return;
    for (int v = 0; v < model->d; v++) {
        free(model->lists[v].masks);
        free(model->lists[v].scores);
        free(model->lists[v].weights);
        free(model->lists[v].table);
    }
    free(model->lists);
    free(model);
}

static model_t *new_model(int d, int K) {
    if (d < 2 || d > MAX_VARIABLES || K < 0 || K > MAX_PARENTS) return NULL;
    fill_binomial();
    model_t *model = calloc(1, sizeof(model_t));
    if (!model) return NULL;
    model->d = d;
    model->K = K > d - 1 ? d - 1 : K;
    model->lists = calloc(d, sizeof(plist_t));
    if (!model->lists) { free(model); return NULL; }
    return model;
}

/* The lists of all the nodes, computed from data. allowed[v]: the parents that v may have.
 * kept[v] and full[v]: number of sets kept and before pruning. NULL if there is no memory. */
void *tds_lists_from_data(const int32_t *codes, int n, int d, const int32_t *levels, double ess,
                          int K, double prune, int threads, const uint64_t *allowed,
                          int64_t *kept, int64_t *full) {
    model_t *model = n < 1 ? NULL : new_model(d, K);
    if (!model) return NULL;
    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(|:failed) num_threads(threads)
    for (int v = 0; v < d; v++)
        failed |= build_list(&model->lists[v], codes, n, d, levels, ess, model->K, prune, v,
                             allowed[v]);
    if (failed) { tds_free(model); return NULL; }
    for (int v = 0; v < d; v++) {
        kept[v] = model->lists[v].count;
        full[v] = model->lists[v].full;
    }
    return model;
}

/* Lists given by the caller (who checks them): the sets of v are masks[offsets[v] ..
 * offsets[v + 1]), the empty one among them; any other set is forbidden. No pruning. */
void *tds_lists_given(int d, int K, const int64_t *offsets, const uint64_t *masks,
                      const double *scores, int64_t *kept, int64_t *full) {
    model_t *model = new_model(d, K);
    if (!model) return NULL;
    for (int v = 0; v < d; v++) {
        plist_t *out = &model->lists[v];
        const int64_t from = offsets[v], n = offsets[v + 1] - from;
        ranked_t *order = malloc((size_t) (n + 1) * sizeof(ranked_t));
        out->masks = malloc((size_t) (n + 1) * sizeof(uint64_t));
        out->scores = malloc((size_t) (n + 1) * sizeof(double));
        out->weights = malloc((size_t) (n + 1) * sizeof(double));
        if (!order || !out->masks || !out->scores || !out->weights) {
            free(order);
            tds_free(model);
            return NULL;
        }
        for (int64_t i = 0; i < n; i++) order[i] = (ranked_t) {scores[from + i], from + i};
        qsort(order, (size_t) n, sizeof(ranked_t), compare_desc);
        for (int64_t i = 0; i < n; i++) {
            out->masks[i] = masks[order[i].index];
            out->scores[i] = order[i].score;
            out->weights[i] = exp(order[i].score - order[0].score);
            if (!out->masks[i]) out->empty = out->scores[i];
        }
        free(order);
        kept[v] = full[v] = out->count = out->full = n;
    }
    return model;
}

/* Copies the list of v */
void tds_get_list(void *handle, int v, uint64_t *masks, double *scores) {
    const plist_t *list = &((model_t *) handle)->lists[v];
    memcpy(masks, list->masks, (size_t) list->count * sizeof(uint64_t));
    memcpy(scores, list->scores, (size_t) list->count * sizeof(double));
}

/* ------------------------------------------------------------------------ */
/* One node: its parents given the rest of the graph                        */
/* ------------------------------------------------------------------------ */

/* Sum of the weights exp(beta (s - base)) of the sets of the list contained in A. With beta = 1
 * and base = NAN, the stored weights. If rb is not NULL, rb[u] += weight of the sets with u. If
 * picked is not NULL, it stops as soon as the sum reaches target and leaves there the index. */
static double gibbs_scan(const plist_t *list, uint64_t A, double beta, double base, double *rb,
                         double target, int64_t *first, int64_t *picked) {
    const uint64_t outside = ~A;
    const int64_t count = list->count;
    const uint64_t *masks = list->masks;
    const int stored = beta == 1. && isnan(base);
    const double top = list->count ? list->scores[0] : 0.;
    if (isnan(base)) base = top;
    double sum = 0.;
    *first = -1;
    for (int64_t i = 0; i < count; i++) {
        double w = stored ? list->weights[i] : exp(beta * (list->scores[i] - base));
        if ((i & 1023) == 0 && *first >= 0 && (double) (count - i) * w < TAIL * sum) break;
        uint64_t m = masks[i];
        if (m & outside) continue;
        if (*first < 0) *first = i;
        sum += w;
        if (picked) {
            *picked = i;
            if (sum >= target) break;
        }
        if (rb) for (uint64_t b = m; b; b &= b - 1) rb[__builtin_ctzll(b)] += w;
    }
    return sum;
}

/* Draws the parents of v among the sets contained in A, with probability proportional to
 * exp(beta s); returns the index in the list. If rb is not NULL (only with beta = 1),
 * rb[u] = P(u -> v | rest of the graph). The empty set is always allowed. */
static int64_t gibbs_draw(const plist_t *list, int d, uint64_t A, double beta, double u01,
                          double *rb) {
    int64_t first, picked = 0;
    if (rb) memset(rb, 0, (size_t) d * sizeof(double));
    double base = NAN;
    double sum = gibbs_scan(list, A, beta, base, rb, -1., &first, NULL);
    if (sum < UNDERFLOW) {   /* the weights vanish: another scale */
        base = list->scores[first];
        if (rb) memset(rb, 0, (size_t) d * sizeof(double));
        sum = gibbs_scan(list, A, beta, base, rb, -1., &first, NULL);
    }
    if (rb) for (int u = 0; u < d; u++) rb[u] /= sum;
    gibbs_scan(list, A, beta, base, NULL, u01 * sum, &first, &picked);
    return picked;
}

/* Nodes reached from v (without v) */
static uint64_t descendants(const uint64_t *children, int v) {
    uint64_t seen = 0, frontier = children[v];
    while (frontier) {
        seen |= frontier;
        uint64_t next = 0;
        for (uint64_t f = frontier; f; f &= f - 1) next |= children[__builtin_ctzll(f)];
        frontier = next & ~seen;
    }
    return seen;
}

/* One replica: parents and children of each node, local scores and total */
typedef struct {
    uint64_t parents[MAX_VARIABLES], children[MAX_VARIABLES];
    double s[MAX_VARIABLES], total;
} replica_t;

typedef struct { uint64_t mask; double score; } choice_t;

/* ------------------------------------------------------------------------ */
/* A block: the parents of up to 4 nodes at once                            */
/* ------------------------------------------------------------------------ */

/* Without the edges into the block B, reach[i] is B[i] plus the nodes reached from it. A parent
 * set of B[k] cannot have nodes of reach[k] (a cycle through the rest), and its "pattern" is
 * the set of i such that it has some node of reach[i] (i -> k in the graph of B). The whole
 * graph is acyclic if and only if the graph given by the patterns is. So the conditional is
 * exact if we add up, for each node, its sets by pattern (Z[k][p]) and, for each acyclic
 * combination of patterns, the product of the Z: draw a combination and then a set of each
 * pattern. */

static int block_acyclic(const int *in, int nb) {   /* in[k]: the i with i -> k */
    int removed = 0;
    for (int round = 0; round < nb; round++)
        for (int k = 0; k < nb; k++)
            if (!((removed >> k) & 1) && !(in[k] & ~removed)) removed |= 1 << k;
    return removed == (1 << nb) - 1;
}

static int block_pattern(uint64_t m, const uint64_t *reach, int nb) {
    int p = 0;
    for (int i = 0; i < nb; i++)
        if (m & reach[i]) p |= 1 << i;
    return p;
}

/* For each pattern p < 2^nb, Z[p] = sum of exp(beta (s - base[p])) over the allowed sets with
 * that pattern, with base[p] the score of the best of them (NAN if there is none). Each pattern
 * has its own base because there can be hundreds of nats between them. */
static void block_sums(const plist_t *list, uint64_t allowed, const uint64_t *reach, int nb,
                       double beta, double *Z, double *base) {
    const uint64_t outside = ~allowed;
    for (int p = 0; p < (1 << nb); p++) {
        Z[p] = 0.;
        base[p] = NAN;
    }
    for (int64_t i = 0; i < list->count; i++) {
        uint64_t m = list->masks[i];
        if (m & outside) continue;
        int p = block_pattern(m, reach, nb);
        if (isnan(base[p])) base[p] = list->scores[i];   /* from highest to lowest */
        Z[p] += exp(beta * (list->scores[i] - base[p]));
    }
}

/* Draws the new parents of the nodes of B in replica c, at temperature beta, into out[k] */
static void block_draw(const model_t *model, const replica_t *c, const int *B, int nb, double beta,
                       pcg64_t *g, choice_t *out) {
    const int d = model->d;
    const uint64_t all = (1ULL << d) - 1;
    uint64_t reach[MAX_BLOCK], rest[MAX_VARIABLES], inside = 0;
    double Z[MAX_BLOCK][1 << MAX_BLOCK], base[MAX_BLOCK][1 << MAX_BLOCK], logZ[MAX_BLOCK][1 << MAX_BLOCK];
    memcpy(rest, c->children, (size_t) d * sizeof(uint64_t));
    for (int k = 0; k < nb; k++) inside |= 1ULL << B[k];
    for (int u = 0; u < d; u++) rest[u] &= ~inside;
    for (int k = 0; k < nb; k++) reach[k] = (1ULL << B[k]) | descendants(rest, B[k]);
    for (int k = 0; k < nb; k++) {
        block_sums(&model->lists[B[k]], all & ~reach[k], reach, nb, beta, Z[k], base[k]);
        for (int p = 0; p < (1 << nb); p++)   /* -inf if no set has that pattern */
            logZ[k][p] = isnan(base[k][p]) ? -INFINITY : beta * base[k][p] + log(Z[k][p]);
    }

    /* An acyclic combination of patterns with probability proportional to the product (first
     * pass, the maximum; second, the sum; third, the draw). The pattern of k does not have k:
     * it is counted with nb - 1 bits (q) and a 0 is inserted at position k. There is always
     * one: every node with the empty set. */
    const int Q = 1 << (nb - 1), combos = 1 << (nb * (nb - 1));
    double top = -INFINITY, total = 0., target = INFINITY;
    int chosen[MAX_BLOCK] = {0};
    for (int pass = 0; pass < 3; pass++) {
        double sum = 0.;
        if (pass == 2) target = pcg_double(g) * total;
        for (int code = 0; code < combos; code++) {
            int in[MAX_BLOCK];
            double lw = 0.;
            for (int k = 0; k < nb; k++) {
                int q = (code >> (k * (nb - 1))) & (Q - 1);
                in[k] = (q & ((1 << k) - 1)) | ((q >> k) << (k + 1));
                lw += logZ[k][in[k]];
            }
            if (lw == -INFINITY || !block_acyclic(in, nb)) continue;
            if (pass == 0) {
                if (lw > top) top = lw;
                continue;
            }
            sum += exp(lw - top);
            memcpy(chosen, in, (size_t) nb * sizeof(int));   /* the last one, if rounding falls short */
            if (sum >= target) break;
        }
        if (pass == 1) total = sum;
    }
    for (int k = 0; k < nb; k++) {   /* a set of the chosen pattern for each node */
        const plist_t *list = &model->lists[B[k]];
        const uint64_t outside = ~(all & ~reach[k]);
        int p = chosen[k];
        double want = pcg_double(g) * Z[k][p], sum = 0.;
        for (int64_t i = 0; i < list->count; i++) {
            uint64_t m = list->masks[i];
            if ((m & outside) || block_pattern(m, reach, nb) != p) continue;
            out[k] = (choice_t) {m, list->scores[i]};
            sum += exp(beta * (list->scores[i] - base[k][p]));
            if (sum >= want) break;
        }
    }
}

/* ------------------------------------------------------------------------ */
/* The chain                                                                */
/* ------------------------------------------------------------------------ */

static double thread_time(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

/* Bookkeeping of how many steps each edge has been in the cold replica */
static void toggle(int64_t *since, int64_t *accumulated, int d, int u, int v, int on, int64_t step) {
    int64_t i = (int64_t) u * d + v;
    if (on) {
        since[i] = step;
    } else {
        accumulated[i] += step - since[i];
        since[i] = -1;
    }
}

static void set_parents(replica_t *c, int d, int v, uint64_t now, double s, int cold,
                        int64_t *since, int64_t *accumulated, int64_t step) {
    for (uint64_t diff = c->parents[v] ^ now; diff; diff &= diff - 1) {
        int u = __builtin_ctzll(diff);
        c->children[u] ^= 1ULL << v;
        if (cold) toggle(since, accumulated, d, u, v, (int) ((now >> u) & 1), step);
    }
    c->parents[v] = now;
    c->total += s - c->s[v];
    c->s[v] = s;
}

static double list_score(const plist_t *list, uint64_t mask) {   /* -inf if it is not there */
    for (int64_t i = 0; i < list->count; i++)
        if (list->masks[i] == mask) return list->scores[i];
    return -INFINITY;
}

/* Where each chain starts (all its replicas, from the same graph) */
enum { START_EMPTY = 0, START_ORDER = 1, START_GIVEN = 2 };

typedef struct {
    double block_prob;
    int max_block;
    const int64_t *offsets;   /* neighbours of v: neighbours[offsets[v] .. offsets[v + 1]) */
    const int32_t *neighbours;
} blocks_t;

typedef struct {   /* outputs of one chain (see tds_gibbs) */
    int64_t *counts, *stored_steps, *stored_masks, *n_stored;
    double *rb_sums, *rb_counts, *cpu, *swaps_tried, *swaps_done, *stored_scores;
} outputs_t;

static int run_gibbs(const model_t *model, int64_t last, int n_marks, const int64_t *marks,
                     int64_t thin, int M, const double *betas, blocks_t blocks, int start_mode,
                     const int64_t *start_masks, pcg64_t *g, outputs_t out) {
    const int d = model->d, S = M > 1 ? M - 1 : 1;
    const uint64_t all = (1ULL << d) - 1;
    int status = 1;
    double *rb_sum = calloc((size_t) d * d, sizeof(double)), *rb_count = calloc(d, sizeof(double));
    double *row = malloc((size_t) d * sizeof(double));
    double *tried = calloc(S, sizeof(double)), *done_swaps = calloc(S, sizeof(double));
    int64_t *since = malloc((size_t) d * d * sizeof(int64_t));
    int64_t *accumulated = calloc((size_t) d * d, sizeof(int64_t));
    replica_t *replicas = calloc(M, sizeof(replica_t));
    if (!rb_sum || !rb_count || !row || !tried || !done_swaps || !since || !accumulated || !replicas)
        goto done;

    double start = thread_time();
    for (int64_t i = 0; i < (int64_t) d * d; i++) since[i] = -1;
    for (int m = 0; m < M; m++) {
        replicas[m].total = 0.;
        for (int v = 0; v < d; v++) {
            replicas[m].s[v] = model->lists[v].empty;
            replicas[m].total += replicas[m].s[v];
        }
    }
    if (start_mode == START_ORDER) {
        /* A random order of the nodes and, in it, the parents of each node among the sets of
         * earlier nodes with probability proportional to exp(s): a DAG of P(G | order) */
        int order[MAX_VARIABLES];
        for (int v = 0; v < d; v++) order[v] = v;
        for (int i = d - 1; i > 0; i--) {   /* Fisher-Yates */
            int j = (int) pcg_integer(g, (int64_t) i + 1);
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        uint64_t before = 0;
        for (int i = 0; i < d; i++) {
            const int v = order[i];
            const plist_t *list = &model->lists[v];
            int64_t k = gibbs_draw(list, d, before, 1., pcg_double(g), NULL);
            for (int m = 0; m < M; m++)
                set_parents(&replicas[m], d, v, list->masks[k], list->scores[k], m == 0, since,
                            accumulated, 0);
            before |= 1ULL << v;
        }
    }
    if (start_mode == START_GIVEN) {
        for (int v = 0; v < d; v++) {
            const double s = list_score(&model->lists[v], (uint64_t) start_masks[v]);
            if (!isfinite(s)) { status = 2; goto done; }
            for (int m = 0; m < M; m++)
                set_parents(&replicas[m], d, v, (uint64_t) start_masks[v], s, m == 0, since,
                            accumulated, 0);
        }
    }
    int64_t stored = 0;
    int mark_index = 0;
    for (int64_t step = 1; step <= last; step++) {
        for (int m = 0; m < M; m++) {
            replica_t *c = &replicas[m];
            int v = (int) pcg_integer(g, d);
            int degree = blocks.block_prob > 0. ? (int) (blocks.offsets[v + 1] - blocks.offsets[v]) : 0;
            if (blocks.block_prob > 0. && pcg_double(g) < blocks.block_prob && degree > 0) {
                /* v and between 1 and max_block - 1 of its neighbours, at random */
                int B[MAX_BLOCK], pool[MAX_VARIABLES];
                int most = degree < blocks.max_block - 1 ? degree : blocks.max_block - 1;
                int nb = 2 + (int) pcg_integer(g, (uint64_t) most);
                memcpy(pool, blocks.neighbours + blocks.offsets[v], (size_t) degree * sizeof(int));
                B[0] = v;
                for (int j = 1; j < nb; j++) {
                    int r = j - 1 + (int) pcg_integer(g, (uint64_t) (degree - j + 1));
                    int tmp = pool[j - 1]; pool[j - 1] = pool[r]; pool[r] = tmp;
                    B[j] = pool[j - 1];
                }
                choice_t now[MAX_BLOCK];
                block_draw(model, c, B, nb, betas[m], g, now);
                for (int k = 0; k < nb; k++)
                    set_parents(c, d, B[k], now[k].mask, now[k].score, m == 0, since, accumulated,
                                step);
                continue;
            }
            const plist_t *list = &model->lists[v];
            uint64_t allowed = all & ~descendants(c->children, v) & ~(1ULL << v);
            int64_t k = gibbs_draw(list, d, allowed, betas[m], pcg_double(g), m == 0 ? row : NULL);
            if (m == 0) {
                for (int u = 0; u < d; u++) rb_sum[(size_t) u * d + v] += row[u];
                rb_count[v] += 1;
            }
            set_parents(c, d, v, list->masks[k], list->scores[k], m == 0, since, accumulated, step);
        }
        if (M > 1) {   /* swap two neighbouring replicas */
            int m = (int) pcg_integer(g, M - 1);
            tried[m] += 1;
            if (log(pcg_double(g)) < (betas[m] - betas[m + 1]) * (replicas[m + 1].total - replicas[m].total)) {
                if (m == 0) {   /* the cold replica changes its graph */
                    for (int v = 0; v < d; v++) {
                        uint64_t now = replicas[1].parents[v];
                        for (uint64_t diff = replicas[0].parents[v] ^ now; diff; diff &= diff - 1) {
                            int u = __builtin_ctzll(diff);
                            toggle(since, accumulated, d, u, v, (int) ((now >> u) & 1), step);
                        }
                    }
                }
                replica_t tmp = replicas[m];
                replicas[m] = replicas[m + 1];
                replicas[m + 1] = tmp;
                done_swaps[m] += 1;
            }
        }
        if (step % thin == 0) {
            for (int v = 0; v < d; v++) out.stored_masks[stored * d + v] = (int64_t) replicas[0].parents[v];
            out.stored_steps[stored] = step;
            double total = 0.;
            for (int v = 0; v < d; v++) total += replicas[0].s[v];
            out.stored_scores[stored] = total;
            stored++;
        }
        if (mark_index < n_marks && step == marks[mark_index]) {
            int64_t *c = out.counts + (size_t) mark_index * d * d;
            for (int64_t i = 0; i < (int64_t) d * d; i++)
                c[i] = accumulated[i] + (since[i] >= 0 ? step - since[i] : 0);
            memcpy(out.rb_sums + (size_t) mark_index * d * d, rb_sum, (size_t) d * d * sizeof(double));
            memcpy(out.rb_counts + (size_t) mark_index * d, rb_count, (size_t) d * sizeof(double));
            out.cpu[mark_index] = thread_time() - start;
            memcpy(out.swaps_tried + (size_t) mark_index * S, tried, (size_t) S * sizeof(double));
            memcpy(out.swaps_done + (size_t) mark_index * S, done_swaps, (size_t) S * sizeof(double));
            mark_index++;
        }
        if (step % 4096 == 0) {   /* so that rounding errors do not build up */
            for (int m = 0; m < M; m++) {
                replicas[m].total = 0.;
                for (int v = 0; v < d; v++) replicas[m].total += replicas[m].s[v];
            }
        }
    }
    *out.n_stored = stored;
    status = 0;

done:
    free(rb_sum); free(rb_count); free(row); free(tried); free(done_swaps);
    free(since); free(accumulated); free(replicas);
    return status;
}

/* P(u is a parent of v) over all the sets of the list of v, without the rest of the graph:
 * out[u * d + v]. Used to choose the neighbours of the blocks. */
int tds_membership(void *handle, double *out) {
    const model_t *model = handle;
    const int d = model->d;
    double *row = malloc((size_t) d * sizeof(double));
    if (!row) return 1;
    for (int v = 0; v < d; v++) {
        gibbs_draw(&model->lists[v], d, ((1ULL << d) - 1) & ~(1ULL << v), 1., 0.5, row);
        for (int u = 0; u < d; u++) out[(size_t) u * d + v] = row[u];
    }
    free(row);
    return 0;
}

/* Several chains in parallel (one per thread) with the same lists. In each step, each replica
 * takes a node v at random and draws its parents given the rest of the graph; with probability
 * block_prob, instead, those of v and 1 to max_block - 1 of its neighbours at once. Replica m
 * follows the posterior to the power betas[m] (betas[0] = 1), and a swap between two
 * neighbouring replicas is proposed in every step. start_masks (chains x d) is only used with
 * START_GIVEN. Returns 0, 1 if there is no memory, or 2 if a starting parent set is not in the
 * lists.
 *
 * Outputs per chain and mark: counts (steps that each edge has been in the cold replica),
 * rb_sums (sum of P(u -> v | rest) over the one-node steps of the cold replica in v), rb_counts
 * (how many), cpu, swaps_tried and swaps_done. States of the cold replica every thin steps:
 * stored_steps, stored_masks, stored_scores and n_stored. */
int tds_gibbs(void *handle, int chains, int threads, int64_t last, int n_marks,
              const int64_t *marks, int64_t thin, int M, const double *betas, double block_prob,
              int max_block, const int64_t *offsets, const int32_t *neighbours, int start_mode,
              const int64_t *start_masks, const uint64_t *rng_words, const int *rng_has32,
              const uint32_t *rng_u32, int64_t *counts, double *rb_sums, double *rb_counts,
              double *cpu, double *swaps_tried, double *swaps_done, int64_t capacity,
              int64_t *stored_steps, int64_t *stored_masks, double *stored_scores,
              int64_t *n_stored) {
    const model_t *model = handle;
    const int d = model->d, S = M > 1 ? M - 1 : 1;
    const blocks_t blocks = {block_prob, max_block < MAX_BLOCK ? max_block : MAX_BLOCK, offsets,
                             neighbours};
    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(|:failed)
    for (int c = 0; c < chains; c++) {
        pcg64_t g;
        pcg_load(&g, rng_words + 4 * c, rng_has32[c], rng_u32[c]);
        outputs_t out = {
            .counts = counts + (size_t) c * n_marks * d * d,
            .stored_steps = stored_steps + (size_t) c * capacity,
            .stored_masks = stored_masks + (size_t) c * capacity * d,
            .n_stored = n_stored + c,
            .rb_sums = rb_sums + (size_t) c * n_marks * d * d,
            .rb_counts = rb_counts + (size_t) c * n_marks * d,
            .cpu = cpu + (size_t) c * n_marks,
            .swaps_tried = swaps_tried + (size_t) c * n_marks * S,
            .swaps_done = swaps_done + (size_t) c * n_marks * S,
            .stored_scores = stored_scores + (size_t) c * capacity};
        failed |= run_gibbs(model, last, n_marks, marks, thin, M, betas, blocks, start_mode,
                            start_masks ? start_masks + (size_t) c * d : NULL, &g, out);
    }
    return failed;
}

/* ------------------------------------------------------------------------ */
/* Annealed importance sampling (a baseline of the paper)                   */
/* ------------------------------------------------------------------------ */

/* When v has few possible parents left it is cheaper to enumerate their subsets, with the
 * scores of the table, than to go through the whole list. They are the same sets. */
typedef struct { uint64_t *m; double *s, *w; } enum_buf;

typedef struct {
    const double *table;
    const int64_t *offset;
    int K, a, var[MAX_VARIABLES], pos[MAX_VARIABLES];
    enum_buf *b;
    int64_t n;
} enum_ctx;

static void enum_visit(enum_ctx *e, int depth, int start, uint64_t mask, int64_t rank) {
    double s = e->table[e->offset[depth] + rank];
    if (s > -INFINITY) {
        e->b->m[e->n] = mask;
        e->b->s[e->n++] = s;
    }
    if (depth == e->K) return;
    for (int i = start; i < e->a; i++)
        enum_visit(e, depth + 1, i + 1, mask | (1ULL << e->var[i]),
                   rank + binomial[e->pos[i]][depth + 1]);
}

static int use_enumeration(const model_t *model, int v, uint64_t A) {
    if (!model->lists[v].table) return 0;
    const int a = __builtin_popcountll(A & ~(1ULL << v));
    int64_t subsets = 0;
    for (int k = 0; k <= model->K && k <= a; k++) subsets += binomial[a][k];
    return ENUM_FACTOR * subsets < model->lists[v].count;
}

static choice_t enumerated_draw(const model_t *model, int v, uint64_t A, double beta, enum_buf *b,
                                double u01) {
    const int N = model->d - 1, K = model->K;
    int64_t offset[MAX_PARENTS + 2];
    offset[0] = 0;
    for (int k = 0; k <= K; k++) offset[k + 1] = offset[k] + binomial[N][k];
    enum_ctx e = {.table = model->lists[v].table, .offset = offset, .K = K, .a = 0, .b = b, .n = 0};
    for (uint64_t m = A & ~(1ULL << v); m; m &= m - 1) {
        int x = __builtin_ctzll(m);
        e.var[e.a] = x;
        e.pos[e.a++] = x < v ? x : x - 1;
    }
    enum_visit(&e, 0, 0, 0, 0);
    double top = -INFINITY, sum = 0.;
    for (int64_t j = 0; j < e.n; j++) if (b->s[j] > top) top = b->s[j];
    for (int64_t j = 0; j < e.n; j++) sum += b->w[j] = exp(beta * (b->s[j] - top));
    double target = u01 * sum, acc = 0.;
    int64_t j = 0;
    for (; j < e.n - 1; j++) {
        acc += b->w[j];
        if (acc >= target) break;
    }
    return (choice_t) {b->m[j], b->s[j]};
}

/* One run over P(G | D)^beta: from the empty graph, burn one-node Gibbs steps at betas[0]; then,
 * for t = 1 .. T - 1, log_w += (betas[t] - betas[t - 1]) s(G) and `steps` Gibbs steps at
 * betas[t]. At the end, rb[u * d + v] = P(u -> v | rest of the final graph). */
static int run_ais(const model_t *model, int T, const double *betas, int64_t steps, int64_t burn,
                   pcg64_t *g, double *log_w, double *rb, double *cpu) {
    const int d = model->d;
    const uint64_t all = (1ULL << d) - 1;
    int status = 1;
    int64_t cap = 1;
    for (int v = 0; v < d; v++)
        if (model->lists[v].count / ENUM_FACTOR > cap) cap = model->lists[v].count / ENUM_FACTOR;
    cap++;
    enum_buf buf = {malloc((size_t) cap * sizeof(uint64_t)), malloc((size_t) cap * sizeof(double)),
                    malloc((size_t) cap * sizeof(double))};
    double *row = malloc((size_t) d * sizeof(double));
    replica_t *c = calloc(1, sizeof(replica_t));
    if (!row || !c || !buf.m || !buf.s || !buf.w) goto done;
    double start = thread_time();
    for (int v = 0; v < d; v++) {
        c->s[v] = model->lists[v].empty;
        c->total += c->s[v];
    }
    double lw = 0.;
    for (int t = 0; t < T; t++) {
        if (t > 0) {
            double total = 0.;
            for (int v = 0; v < d; v++) total += c->s[v];
            lw += (betas[t] - betas[t - 1]) * total;
        }
        const int64_t n = t == 0 ? burn : steps;
        for (int64_t i = 0; i < n; i++) {
            const int v = (int) pcg_integer(g, d);
            const plist_t *list = &model->lists[v];
            const uint64_t allowed = all & ~descendants(c->children, v) & ~(1ULL << v);
            choice_t now;
            if (use_enumeration(model, v, allowed)) {
                now = enumerated_draw(model, v, allowed, betas[t], &buf, pcg_double(g));
            } else {
                int64_t k = gibbs_draw(list, d, allowed, betas[t], pcg_double(g), NULL);
                now = (choice_t) {list->masks[k], list->scores[k]};
            }
            set_parents(c, d, v, now.mask, now.score, 0, NULL, NULL, 0);
        }
    }
    for (int v = 0; v < d; v++) {
        const uint64_t allowed = all & ~descendants(c->children, v) & ~(1ULL << v);
        gibbs_draw(&model->lists[v], d, allowed, 1., 0.5, row);
        for (int u = 0; u < d; u++) rb[(size_t) u * d + v] = row[u];
    }
    *log_w = lw;
    *cpu = thread_time() - start;
    status = 0;

done:
    free(row); free(c);
    free(buf.m); free(buf.s); free(buf.w);
    return status;
}

int tds_ais(void *handle, int runs, int threads, int T, const double *betas, int64_t steps,
            int64_t burn, const uint64_t *rng_words, const int *rng_has32, const uint32_t *rng_u32,
            double *log_w, double *rb, double *cpu) {
    const model_t *model = handle;
    const int d = model->d;
    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(|:failed)
    for (int r = 0; r < runs; r++) {
        pcg64_t g;
        pcg_load(&g, rng_words + 4 * r, rng_has32[r], rng_u32[r]);
        failed |= run_ais(model, T, betas, steps, burn, &g, log_w + r, rb + (size_t) r * d * d,
                          cpu + r);
    }
    return failed;
}
