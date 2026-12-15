/* Investigation 1: test the actual allocator in the unswitched parent.
 * No fork(), PES syscall, training, or private workspace allocation.
 * Two logical slabs are sufficient even on a single hardware NUMA node.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include "neural_network.h"

/* Internal allocator exported by numa_api.c in allocation_nn.
 * Test-only declaration: no change to the public API is needed. */
extern NeuralNet *newNetSharedAlloc(int, int [], size_t);

static void fail(const char *msg, int r, const char *field, int k, int i, int j)
{
    fprintf(stderr, "FAIL slab=%d %s layer=%d row=%d col=%d: %s\n",
            r, field, k, i, j, msg);
    exit(EXIT_FAILURE);
}

/* Check every canonical pointer BEFORE following it. This is a virtual
 * address translation in the parent's original mapping, not a physical one. */
static void *resolve(const NeuralNet *base, int r, const void *p, size_t bytes,
                     size_t align, const char *field, int k, int i)
{
    uintptr_t b = (uintptr_t)base, a = (uintptr_t)p;
    size_t s = global_aligned_slab_size;
    if (a < b || a - b < sizeof(NeuralNet) || a - b >= s ||
        bytes > s - (a - b) || a % align != 0)
        fail("invalid canonical pointer or span", r, field, k, i, -1);
    return (char *)base + (size_t)r * s + (size_t)(a - b);
}

static const NeuralNet *descriptor(const NeuralNet *base, int r)
{
    return (const NeuralNet *)((const char *)base +
                               (size_t)r * global_aligned_slab_size);
}

/* Inspect a replica's own pointer tables, translating at EVERY level.
 * Check canonical pointer equality and array extent before reading data. */
static void inspect(const NeuralNet *base, int r, const int *shape,
                    int layers, int values)
{
    const NeuralNet *d = descriptor(base, r);
    if (d->magic_test_value != 100.0 * (r + 1) || d->n_layers != layers)
        fail("unexpected canary or layer count", r, "descriptor", -1, -1, -1);
    if (d->n_neurons_per_layer != base->n_neurons_per_layer)
        fail("noncanonical metadata pointer", r, "shape", -1, -1, -1);
    const int *dims = resolve(base, r, d->n_neurons_per_layer,
                             (size_t)layers * sizeof(int), sizeof(int), "shape", -1, -1);
    for (int k = 0; k < layers; ++k)
        if (dims[k] != shape[k]) fail("wrong dimension", r, "shape", k, -1, -1);

    double ***m[] = {d->w, d->momentum_w, d->momentum2_w};
    double ***m0[] = {base->w, base->momentum_w, base->momentum2_w};
    double **v[] = {d->b, d->momentum_b, d->momentum2_b};
    double **v0[] = {base->b, base->momentum_b, base->momentum2_b};
    const char *mn[] = {"w", "momentum_w", "momentum2_w"};
    const char *vn[] = {"b", "momentum_b", "momentum2_b"};
    size_t nonzero = 0;

    for (int f = 0; f < 3; ++f) {
        if (m[f] != m0[f] || v[f] != v0[f])
            fail("different top-level pointer", r, mn[f], -1, -1, -1);
        double ***mt = resolve(base, r, m[f], (size_t)(layers-1)*sizeof(double **),
                               sizeof(double **), mn[f], -1, -1);
        double ***mt0 = resolve(base, 0, m0[f], (size_t)(layers-1)*sizeof(double **),
                                sizeof(double **), mn[f], -1, -1);
        double **vt = resolve(base, r, v[f], (size_t)(layers-1)*sizeof(double *),
                              sizeof(double *), vn[f], -1, -1);
        double **vt0 = resolve(base, 0, v0[f], (size_t)(layers-1)*sizeof(double *),
                               sizeof(double *), vn[f], -1, -1);
        for (int k = 0; k < layers - 1; ++k) {
            int ni = shape[k] + 1, no = shape[k+1] + 1;
            if (mt[k] != mt0[k] || vt[k] != vt0[k])
                fail("different layer pointer", r, mn[f], k, -1, -1);
            double **rows = resolve(base, r, mt[k], (size_t)ni*sizeof(double *),
                                    sizeof(double *), mn[f], k, -1);
            double **rows0 = resolve(base, 0, mt0[k], (size_t)ni*sizeof(double *),
                                     sizeof(double *), mn[f], k, -1);
            for (int i = 0; i < ni; ++i) {
                if (rows[i] != rows0[i])
                    fail("different row pointer", r, mn[f], k, i, -1);
                const double *a = resolve(base, r, rows[i], (size_t)no*sizeof(double),
                                          sizeof(double), mn[f], k, i);
                const double *ref = resolve(base, 0, rows0[i], (size_t)no*sizeof(double),
                                            sizeof(double), mn[f], k, i);
                if (!values) continue;
                for (int j = 0; j < no; ++j) {
                    if (!isfinite(a[j]) || !isfinite(ref[j]))
                        fail("nonfinite value", r, mn[f], k, i, j);
                    if ((f != 0 || i == 0 || j == 0) && a[j] != 0.0)
                        fail("expected zero", r, mn[f], k, i, j);
                    if (memcmp(a+j, ref+j, sizeof(double)) != 0) {
                        fprintf(stderr, "Expected %.17g, got %.17g\n", ref[j], a[j]);
                        fail("different initial value", r, mn[f], k, i, j);
                    }
                    if (f == 0 && i > 0 && j > 0 && a[j] != 0.0) ++nonzero;
                }
            }
            const double *a = resolve(base, r, vt[k], (size_t)no*sizeof(double),
                                      sizeof(double), vn[f], k, -1);
            const double *ref = resolve(base, 0, vt0[k], (size_t)no*sizeof(double),
                                        sizeof(double), vn[f], k, -1);
            if (values) for (int j = 0; j < no; ++j) {
                if (!isfinite(a[j]) || a[j] != 0.0 ||
                    memcmp(a+j, ref+j, sizeof(double)) != 0)
                    fail("expected identical zero", r, vn[f], k, -1, j);
            }
        }
    }
    if (values && !nonzero) fail("all active weights zero", r, "w", -1, -1, -1);
    if (values)
        fprintf(stderr, "PASS slab %d: canary=%.0f, %zu nonzero active weights, all six arrays match\n",
                r, d->magic_test_value, nonzero);
    else
        fprintf(stderr, "PASS slab %d: canary=%.0f, pointer tables and spans valid\n",
                r, d->magic_test_value);
}

int main(int argc, char **argv)
{
    int layout_only = 0, probe = 0, mnist = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--layout-only")) layout_only = 1;
        else if (!strcmp(argv[i], "--probe")) probe = 1;
        else if (!strcmp(argv[i], "--mnist")) mnist = 1;
        else { fprintf(stderr, "Usage: %s [--layout-only | --probe] [--mnist]\n", argv[0]); return 2; }
    }
    if (layout_only && probe) return 2;
    int small[] = {3, 5, 2}, large[] = {784, 64, 32, 10};
    int *shape = mnist ? large : small;
    int layers = mnist ? 4 : 3;
    num_numa_nodes = 2;
    fprintf(stderr, "[stage 1] %s: %s; 2 logical replicas; no PES\n",
            layout_only ? "newNetSharedAlloc" : "setup_numa_model",
            mnist ? "MNIST shape" : "small shape");
    NeuralNet *base = layout_only ? newNetSharedAlloc(layers, shape, PDE_ALIGN_SIZE)
                                  : setup_numa_model(layers, shape);
    fprintf(stderr, "[stage 2] allocator returned %p; stride=%zu; total=%zu\n",
            (void *)base, global_aligned_slab_size, global_mmap_total_size);
    if (!base || base == MAP_FAILED || base != global_mmap_start ||
        (uintptr_t)base != base_address || (uintptr_t)base % PDE_ALIGN_SIZE ||
        num_numa_nodes != 2 || global_aligned_slab_size != PDE_ALIGN_SIZE ||
        global_mmap_total_size != 2*(size_t)PDE_ALIGN_SIZE)
        fail("unexpected mapping metadata", -1, "mapping", -1, -1, -1);
    fprintf(stderr, "[stage 3] inspect descriptors and pointer tables\n");
    for (int r = 0; r < 2; ++r) inspect(base, r, shape, layers, 0);
    if (!layout_only) {
        fprintf(stderr, "[stage 4] compare actual replica contents\n");
        if (probe) {
            /* After checking the pointer graph, obtain the canonical offset.
             * Do NOT use descriptor(base,1)->w[0][1][1] as a replica read. */
            const double *p = &base->w[0][1][1];
            const double *q = resolve(base, 1, p, sizeof(double), sizeof(double), "w", 0, 1);
            fprintf(stderr, "w[0][1][1]: slab0=%p %.17g; slab1=%p %.17g\n",
                    (const void *)p, *p, (const void *)q, *q);
            if (!isfinite(*p) || *p == 0.0)
                fail("probe reference must be finite and nonzero", 0, "w", 0, 1, 1);
            if (memcmp(p, q, sizeof(double)))
                fail("replica not initialized", 1, "w", 0, 1, 1);
        } else {
            for (int r = 0; r < 2; ++r) inspect(base, r, shape, layers, 1);
        }
    }
    fprintf(stderr, "[stage 5] unmap\n");
    unmap_nn();
    if (global_mmap_start != NULL) fail("unmap failed", -1, "mapping", -1, -1, -1);
    fprintf(stderr, "PASS %s (logical contents only; no physical-placement claim)\n",
            layout_only ? "layout" : probe ? "initialization probe" : "full initialization");
    return EXIT_SUCCESS;
}
