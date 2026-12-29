/* Two deterministic computations over the parent-set lists:
 *
 * - tdk_climb: from a graph to its local maximum.
 * - tdk_class_kernel: log of the probability that one Gibbs sweep takes a graph G to some DAG
 *   of an equivalence class C, log sum_{H in C} K_H(G -> H), where K_H is the sweep over the
 *   nodes in a topological order of H. The class is the product of the orientations of its
 *   undirected components, so the sum is done component by component, as a tree, and the
 *   branches that fall `prune` nats below the best leaf are cut.
 *
 * No global variables: each process has its own copy of the model and of its cache.
 * Called from tempered_dag/kernel.py. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t mix(uint64_t x) {   /* splitmix64 */
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    uint64_t forbidden;
    double value;
    int32_t v;   /* -1: free */
} cache_t;

typedef struct {
    int d;
    int64_t *n;                /* number of sets of each node */
    uint64_t **masks;
    double **scores;
    uint64_t **hash_key;       /* hash table of each node: mask -> index */
    int64_t **hash_index;      /* -1: free */
    uint64_t *hash_mask;       /* capacity - 1 */
    cache_t *cache;            /* normalizers */
    uint64_t cache_mask;
    int64_t cache_used, cache_max;
} model_t;

void tdk_free(void *p) {
    model_t *m = p;
    if (!m) return;
    for (int v = 0; v < m->d; v++) {
        if (m->masks) free(m->masks[v]);
        if (m->scores) free(m->scores[v]);
        if (m->hash_key) free(m->hash_key[v]);
        if (m->hash_index) free(m->hash_index[v]);
    }
    free(m->n); free(m->masks); free(m->scores); free(m->hash_key); free(m->hash_index);
    free(m->hash_mask); free(m->cache);
    free(m);
}

/* The lists of the nodes one after another: n[v] sets (mask and score). The cache has
 * 2^cache_log2 slots and is emptied when it is 3/4 full. */
void *tdk_model(int d, const int64_t *n, const uint64_t *masks, const double *scores,
                int cache_log2) {
    if (d < 1 || d > 64) return NULL;
    model_t *m = calloc(1, sizeof(model_t));
    if (!m) return NULL;
    m->d = d;
    m->n = calloc(d, sizeof(int64_t));
    m->masks = calloc(d, sizeof(uint64_t *));
    m->scores = calloc(d, sizeof(double *));
    m->hash_key = calloc(d, sizeof(uint64_t *));
    m->hash_index = calloc(d, sizeof(int64_t *));
    m->hash_mask = calloc(d, sizeof(uint64_t));
    if (!m->n || !m->masks || !m->scores || !m->hash_key || !m->hash_index || !m->hash_mask) {
        tdk_free(m);
        return NULL;
    }
    int64_t from = 0;
    for (int v = 0; v < d; v++) {
        const int64_t k = n[v];
        uint64_t cap = 16;
        while (cap < 2 * (uint64_t) k) cap <<= 1;
        m->n[v] = k;
        m->masks[v] = malloc((size_t) (k ? k : 1) * sizeof(uint64_t));
        m->scores[v] = malloc((size_t) (k ? k : 1) * sizeof(double));
        m->hash_key[v] = malloc(cap * sizeof(uint64_t));
        m->hash_index[v] = malloc(cap * sizeof(int64_t));
        if (!m->masks[v] || !m->scores[v] || !m->hash_key[v] || !m->hash_index[v]) {
            tdk_free(m);
            return NULL;
        }
        m->hash_mask[v] = cap - 1;
        for (uint64_t j = 0; j < cap; j++) m->hash_index[v][j] = -1;
        memcpy(m->masks[v], masks + from, (size_t) k * sizeof(uint64_t));
        memcpy(m->scores[v], scores + from, (size_t) k * sizeof(double));
        for (int64_t j = 0; j < k; j++) {
            uint64_t x = m->masks[v][j], h = mix(x) & m->hash_mask[v];
            while (m->hash_index[v][h] >= 0 && m->hash_key[v][h] != x) h = (h + 1) & m->hash_mask[v];
            m->hash_key[v][h] = x;
            m->hash_index[v][h] = j;
        }
        from += k;
    }
    const uint64_t cap = (uint64_t) 1 << cache_log2;
    m->cache = malloc(cap * sizeof(cache_t));
    if (!m->cache) {
        tdk_free(m);
        return NULL;
    }
    m->cache_mask = cap - 1;
    m->cache_max = (int64_t) (cap / 4 * 3);
    for (uint64_t j = 0; j < cap; j++) m->cache[j].v = -1;
    return m;
}

static double set_score(const model_t *m, int v, uint64_t x) {   /* -inf if it is not there */
    uint64_t h = mix(x) & m->hash_mask[v];
    while (m->hash_index[v][h] >= 0) {
        if (m->hash_key[v][h] == x) return m->scores[v][m->hash_index[v][h]];
        h = (h + 1) & m->hash_mask[v];
    }
    return -INFINITY;
}

static uint64_t slot(const model_t *m, int v, uint64_t forbidden) {
    return mix(forbidden ^ ((uint64_t) (v + 1) * 0x9e3779b97f4a7c15ULL)) & m->cache_mask;
}

/* log of the sum of exp(s) over the sets of v without nodes of `forbidden` (cached) */
static double normalizer(model_t *m, int v, uint64_t forbidden) {
    uint64_t h = slot(m, v, forbidden);
    while (m->cache[h].v >= 0) {
        if (m->cache[h].v == v && m->cache[h].forbidden == forbidden) return m->cache[h].value;
        h = (h + 1) & m->cache_mask;
    }
    const uint64_t *masks = m->masks[v];
    const double *s = m->scores[v];
    const int64_t k = m->n[v];
    double top = -INFINITY;
    for (int64_t j = 0; j < k; j++)
        if (!(masks[j] & forbidden) && s[j] > top) top = s[j];
    double value = top;
    if (isfinite(top)) {
        double sum = 0.;
        for (int64_t j = 0; j < k; j++)
            if (!(masks[j] & forbidden)) sum += exp(s[j] - top);
        value = top + log(sum);
    }
    if (m->cache_used >= m->cache_max) {
        for (uint64_t j = 0; j <= m->cache_mask; j++) m->cache[j].v = -1;
        m->cache_used = 0;
        h = slot(m, v, forbidden);
    }
    m->cache[h] = (cache_t) {forbidden, value, v};
    m->cache_used++;
    return value;
}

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

static void fill_children(const uint64_t *parents, uint64_t *children, int d) {
    memset(children, 0, (size_t) d * sizeof(uint64_t));
    for (int v = 0; v < d; v++)
        for (uint64_t x = parents[v]; x; x &= x - 1) children[__builtin_ctzll(x)] |= (uint64_t) 1 << v;
}

static uint64_t set_parents(uint64_t *parents, uint64_t *children, int v, uint64_t now) {
    const uint64_t before = parents[v];
    for (uint64_t x = before ^ now; x; x &= x - 1) children[__builtin_ctzll(x)] ^= (uint64_t) 1 << v;
    parents[v] = now;
    return before;
}

/* ------------------------------------------------------------------------ */
/* From a graph to a class                                                  */
/* ------------------------------------------------------------------------ */

typedef struct {
    model_t *m;
    uint64_t parents[64], children[64];
    int components;
    const int32_t *options, *length;
    const int64_t *from;       /* first entry of option 0 of each component */
    const int32_t *nodes;
    const uint64_t *masks;
    double prune, best;
    double *leaves;
    int64_t n_leaves, cap_leaves;
    int error;
} search_t;

/* Takes option o of component c: the sum of its log conditionals. The parents before are left
 * in `before`, and in *changed how many nodes were changed. */
static double apply(search_t *e, int c, int o, uint64_t *before, int *changed) {
    const int L = e->length[c];
    const int32_t *nodes = e->nodes + e->from[c] + (int64_t) o * L;
    const uint64_t *masks = e->masks + e->from[c] + (int64_t) o * L;
    double total = 0.;
    *changed = 0;
    for (int i = 0; i < L; i++) {
        const int v = nodes[i];
        const uint64_t below = descendants(e->children, v);
        double s = masks[i] & below ? -INFINITY : set_score(e->m, v, masks[i]);
        total += s == -INFINITY ? s : s - normalizer(e->m, v, below);
        before[i] = set_parents(e->parents, e->children, v, masks[i]);
        *changed = i + 1;
        if (total == -INFINITY) break;
    }
    return total;
}

static void undo(search_t *e, int c, int o, const uint64_t *before, int changed) {
    const int32_t *nodes = e->nodes + e->from[c] + (int64_t) o * e->length[c];
    for (int i = changed - 1; i >= 0; i--) set_parents(e->parents, e->children, nodes[i], before[i]);
}

static void add_leaf(search_t *e, double a) {
    if (e->n_leaves == e->cap_leaves) {
        int64_t cap = e->cap_leaves ? 2 * e->cap_leaves : 256;
        double *leaves = realloc(e->leaves, (size_t) cap * sizeof(double));
        if (!leaves) {
            e->error = 1;
            return;
        }
        e->leaves = leaves;
        e->cap_leaves = cap;
    }
    e->leaves[e->n_leaves++] = a;
    if (a > e->best) e->best = a;
}

static void descend(search_t *e, int c, double so_far) {
    if (e->error) return;
    if (c == e->components) {
        add_leaf(e, so_far);
        return;
    }
    uint64_t before[64];
    int changed;
    const int n = e->options[c];
    if (n == 1) {
        double a = so_far + apply(e, c, 0, before, &changed);
        if (a > -INFINITY && a >= e->best - e->prune) descend(e, c + 1, a);
        undo(e, c, 0, before, changed);
        return;
    }
    double *values = malloc((size_t) n * sizeof(double));
    int *order = malloc((size_t) n * sizeof(int));
    if (!values || !order) {
        free(values); free(order);
        e->error = 1;
        return;
    }
    for (int o = 0; o < n; o++) {
        values[o] = apply(e, c, o, before, &changed);
        undo(e, c, o, before, changed);
    }
    for (int i = 0; i < n; i++) {   /* from highest to lowest; ties, the highest index first */
        int o = n - 1 - i, j = i;
        while (j > 0 && values[order[j - 1]] < values[o]) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = o;
    }
    for (int i = 0; i < n; i++) {
        const int o = order[i];
        double a = so_far + values[o];
        if (a == -INFINITY || a < e->best - e->prune) break;
        apply(e, c, o, before, &changed);
        descend(e, c + 1, a);
        undo(e, c, o, before, changed);
        if (e->error) break;
    }
    free(values);
    free(order);
}

/* For each of the n graphs (d parent masks each), the log of the probability of landing in the
 * class, in out. The class: its components in topological order; component c has options[c]
 * options of length[c] nodes, option o in the entries from[c] + o * length[c], ... of `nodes`
 * (in topological order) and `masks` (their parents). Returns -1 if there is no memory. */
int tdk_class_kernel(void *p, int64_t n, const uint64_t *graphs, int components,
                     const int32_t *options, const int32_t *length, const int64_t *from,
                     const int32_t *nodes, const uint64_t *masks, double prune, double *out) {
    search_t e = {.m = p, .components = components, .options = options, .length = length,
                  .from = from, .nodes = nodes, .masks = masks, .prune = prune};
    const int d = e.m->d;
    for (int64_t g = 0; g < n; g++) {
        memcpy(e.parents, graphs + g * d, (size_t) d * sizeof(uint64_t));
        fill_children(e.parents, e.children, d);
        e.n_leaves = 0;
        e.best = -INFINITY;
        descend(&e, 0, 0.);
        if (e.error) {
            free(e.leaves);
            return -1;
        }
        double top = -INFINITY, sum = 0.;
        for (int64_t i = 0; i < e.n_leaves; i++) if (e.leaves[i] > top) top = e.leaves[i];
        for (int64_t i = 0; i < e.n_leaves; i++) sum += exp(e.leaves[i] - top);
        out[g] = isfinite(top) ? top + log(sum) : top;
    }
    free(e.leaves);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* From a graph to its local maximum                                        */
/* ------------------------------------------------------------------------ */

/* In each sweep, each node in order takes the best set of its list among those without
 * descendants of it, if it scores more than the one it has, until a sweep changes nothing. The
 * graph is overwritten with its local maximum. Returns -2 if a node has no allowed set. */
int tdk_climb(void *p, uint64_t *parents, int max_sweeps) {
    const model_t *m = p;
    const int d = m->d;
    uint64_t children[64];
    fill_children(parents, children, d);
    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        int changed = 0;
        for (int v = 0; v < d; v++) {
            const uint64_t below = descendants(children, v), *masks = m->masks[v];
            const double *s = m->scores[v];
            int64_t best = -1;
            for (int64_t j = 0; j < m->n[v]; j++)
                if (!(masks[j] & below) && (best < 0 || s[j] > s[best])) best = j;
            if (best < 0) return -2;
            if (masks[best] != parents[v] && s[best] > set_score(m, v, parents[v])) {
                set_parents(parents, children, v, masks[best]);
                changed = 1;
            }
        }
        if (!changed) break;
    }
    return 0;
}
