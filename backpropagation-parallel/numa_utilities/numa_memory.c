/* Shared slab ownership, construction, initialization and teardown. */
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/mman.h>
#include <unistd.h>

#include "numa_memory.h"
#include "numa_topology.h"

unsigned long base_address = 0x1000000000;
void* global_mmap_start = NULL;
size_t global_mmap_total_size = 0;
size_t global_aligned_slab_size = 0;

/* Master-only evaluation workspace; never store heap pointers in a slab. */
static NeuralNet master_test_view;
static bool master_test_buffers_allocated = false;

/* Checked arithmetic: preserve the exact footprint, even for an oversized
 * model, provided it is representable in size_t. Invalid input is fatal,
 * matching mmap_alloc's existing failure convention. */
static void slab_fail(const char *reason) {
    fprintf(stderr, "[NUMA-ALLOC] %s\n", reason);
    exit(EXIT_FAILURE);
}

static size_t slab_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) slab_fail("size arithmetic overflow");
    return a + b;
}

static size_t slab_mul(size_t a, size_t b) {
    if (a != 0 && b > SIZE_MAX / a) slab_fail("size arithmetic overflow");
    return a * b;
}

static size_t slab_align64(size_t n) {
    if (n > SIZE_MAX - (CACHELINE_SIZE - 1))
        slab_fail("alignment arithmetic overflow");
    return ALIGN_CACHELINE(n);
}

size_t calculate_shared_slab_size(int n_layers, const int n_neurons_per_layer[]) {
    if (n_layers < 2 || !n_neurons_per_layer)
        slab_fail("invalid network shape");
    for (int i = 0; i < n_layers; ++i) {
        /* The rest of the implementation uses int dimensions + 1. */
        if (n_neurons_per_layer[i] <= 0 || n_neurons_per_layer[i] == INT_MAX)
            slab_fail("invalid neuron count");
    }

    size_t layers = (size_t)n_layers;
    size_t transitions = layers - 1;
    size_t size = slab_align64(sizeof(NeuralNet));
    size = slab_align64(slab_add(size, slab_mul(layers, sizeof(int))));

    /* Top-level weight and bias pointer tables, as actually allocated. */
    size = slab_add(size, slab_mul(transitions, 3 * sizeof(double **)));
    size = slab_add(size, slab_mul(transitions, 3 * sizeof(double *)));
    size = slab_align64(size);

    for (int i = 0; i < n_layers - 1; ++i) {
        size_t n_in = (size_t)n_neurons_per_layer[i] + 1;
        size = slab_add(size, slab_mul(n_in, 3 * sizeof(double *)));
    }
    size = slab_align64(size);

    /* Three independently padded bias vectors per transition. */
    for (int i = 0; i < n_layers - 1; ++i) {
        size_t n_out = (size_t)n_neurons_per_layer[i+1] + 1;
        size_t row = slab_align64(slab_mul(n_out, sizeof(double)));
        size = slab_add(size, slab_mul(3, row));
    }

    /* Three independently padded weight rows per input neuron. */
    for (int i = 0; i < n_layers - 1; ++i) {
        size_t n_in = (size_t)n_neurons_per_layer[i] + 1;
        size_t n_out = (size_t)n_neurons_per_layer[i+1] + 1;
        size_t row = slab_align64(slab_mul(n_out, sizeof(double)));
        size = slab_add(size, slab_mul(n_in, slab_mul(3, row)));
    }
    return size;
}

static void require_single_pmd(size_t raw_size) {
    if (raw_size == 0 || raw_size > (size_t)PDE_ALIGN_SIZE) {
        fprintf(stderr, "[NUMA-ALLOC] replica footprint %zu exceeds supported limit %zu bytes (one PMD)\n",
                raw_size, (size_t)PDE_ALIGN_SIZE);
        exit(EXIT_FAILURE);
    }
}

/* Check the cursor before forming the next pointer, not after an overrun. */
static void slab_advance(char **curr, char *base, size_t capacity, size_t bytes) {
    size_t used = (size_t)(*curr - base);
    if (used > capacity || bytes > capacity - used)
        slab_fail("layout exceeds replica boundary");
    *curr += bytes;
}

void* mmap_alloc(size_t size) {
    if (size == 0 || size > SIZE_MAX - (PAGE_ALIGNMENT - 1))
        slab_fail("invalid mmap size or alignment overflow");
    size_t aligned_size = ALIGN_PAGE(size);
    void* addr = (void*)base_address;

    if ((uintptr_t)addr % PDE_ALIGN_SIZE != 0) {
        fprintf(stderr, "FATAL: base_address is not 2MB aligned!\n");
        exit(EXIT_FAILURE);
    }

    void* ret = mmap(addr, aligned_size,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                     -1, 0);

    if (ret == MAP_FAILED) {
        perror("mmap fixed allocation failed");
        exit(EXIT_FAILURE);
    }

    if (ret != addr) {
        munmap(ret, aligned_size);
        slab_fail("mmap did not return the canonical base address");
    }
    return ret;
}

NeuralNet* newNetSharedAlloc(int n_layers, int n_neurons_per_layer[], size_t aligned_slab_size) {
    if (global_mmap_start != NULL)
        slab_fail("a shared model is already allocated");
    size_t raw_size = calculate_shared_slab_size(n_layers, n_neurons_per_layer);
    require_single_pmd(raw_size);
    if (aligned_slab_size != (size_t)PDE_ALIGN_SIZE)
        slab_fail("replica stride must be exactly one PMD");
    if (num_numa_nodes <= 0) slab_fail("invalid replica count");
    if (sysconf(_SC_PAGESIZE) != PAGE_SIZE)
        slab_fail("unsupported base page size");
    /* The current PES module indexes a single 512-entry PMD directory. */
    size_t first_pmd = ((uintptr_t)base_address / PDE_ALIGN_SIZE) % 512;
    if ((size_t)num_numa_nodes > 512 - first_pmd)
        slab_fail("replica range crosses PES page-directory boundary");
    size_t total_map_size = slab_mul((size_t)num_numa_nodes, aligned_slab_size);
    if (total_map_size > (size_t)PTRDIFF_MAX ||
        total_map_size > UINTPTR_MAX - (uintptr_t)base_address)
        slab_fail("mapping address range overflow");
    void* mmap_block = mmap_alloc(total_map_size);

    global_mmap_start = mmap_block;
    global_mmap_total_size = total_map_size;
    global_aligned_slab_size = aligned_slab_size;

    char* virtual_base = (char*)mmap_block;

    for (int numa_node = 0; numa_node < num_numa_nodes; numa_node++) {
        char* net_addr = (char*)mmap_block + (numa_node * aligned_slab_size);
        bind_memory_to_numa_node(net_addr, aligned_slab_size, numa_node);

        /* Deliberate write-first-touch, after installing this slab's policy.
         * Touch the full PMD-sized reservation, including the unused tail. */
        for (size_t i = 0; i < aligned_slab_size; i += PAGE_SIZE) {
            *((volatile char*)(net_addr + i)) = 0;
        }
        verify_slab_residency(net_addr, numa_node);

        struct NeuralNet* nn = (struct NeuralNet*)net_addr;
        char* curr = net_addr;

        #define V_ADDR (virtual_base + (curr - net_addr))
        #define ADVANCE(bytes) slab_advance(&curr, net_addr, aligned_slab_size, (bytes))
        #define ALIGN_CURSOR() ADVANCE(ALIGN_CACHELINE((size_t)(curr - net_addr)) - (size_t)(curr - net_addr))

        ADVANCE(sizeof(NeuralNet));
        nn->magic_test_value = 100.0 * (double)(numa_node + 1);
        nn->n_layers = n_layers;

        ALIGN_CURSOR();
        nn->n_neurons_per_layer = (int*)V_ADDR;
        int *dims_local = (int*)curr;
        ADVANCE((size_t)n_layers * sizeof(int));
        for (int i = 0; i < n_layers; i++) {
            dims_local[i] = n_neurons_per_layer[i];
        }

        ALIGN_CURSOR();
        nn->w           = (double***)V_ADDR; ADVANCE((n_layers - 1) * sizeof(double**));
        nn->momentum_w  = (double***)V_ADDR; ADVANCE((n_layers - 1) * sizeof(double**));
        nn->momentum2_w = (double***)V_ADDR; ADVANCE((n_layers - 1) * sizeof(double**));

        nn->b           = (double**)V_ADDR;  ADVANCE((n_layers - 1) * sizeof(double*));
        nn->momentum_b  = (double**)V_ADDR;  ADVANCE((n_layers - 1) * sizeof(double*));
        nn->momentum2_b = (double**)V_ADDR;  ADVANCE((n_layers - 1) * sizeof(double*));

        ALIGN_CURSOR();
        for (int i = 0; i < n_layers - 1; i++) {
            int n_in = n_neurons_per_layer[i] + 1;
            double*** w_phys   = (double***)(net_addr + ((char*)nn->w - virtual_base));
            double*** mw_phys  = (double***)(net_addr + ((char*)nn->momentum_w - virtual_base));
            double*** mw2_phys = (double***)(net_addr + ((char*)nn->momentum2_w - virtual_base));

            w_phys[i]   = (double**)V_ADDR; ADVANCE(n_in * sizeof(double*));
            mw_phys[i]  = (double**)V_ADDR; ADVANCE(n_in * sizeof(double*));
            mw2_phys[i] = (double**)V_ADDR; ADVANCE(n_in * sizeof(double*));
        }

        ALIGN_CURSOR();
        for (int i = 0; i < n_layers - 1; i++) {
            int n_out = n_neurons_per_layer[i+1] + 1;
            double** b_phys   = (double**)(net_addr + ((char*)nn->b - virtual_base));
            double** mb_phys  = (double**)(net_addr + ((char*)nn->momentum_b - virtual_base));
            double** mb2_phys = (double**)(net_addr + ((char*)nn->momentum2_b - virtual_base));

            b_phys[i]   = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
            mb_phys[i]  = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
            mb2_phys[i] = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
        }

        for (int i = 0; i < n_layers - 1; i++) {
            int n_in  = n_neurons_per_layer[i] + 1;
            int n_out = n_neurons_per_layer[i+1] + 1;

            double*** w_phys   = (double***)(net_addr + ((char*)nn->w - virtual_base));
            double*** mw_phys  = (double***)(net_addr + ((char*)nn->momentum_w - virtual_base));
            double*** mw2_phys = (double***)(net_addr + ((char*)nn->momentum2_w - virtual_base));

            double** w_rows   = (double**)(net_addr + ((char*)w_phys[i] - virtual_base));
            double** mw_rows  = (double**)(net_addr + ((char*)mw_phys[i] - virtual_base));
            double** mw2_rows = (double**)(net_addr + ((char*)mw2_phys[i] - virtual_base));

            for (int j = 0; j < n_in; j++) {
                w_rows[j]   = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
                mw_rows[j]  = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
                mw2_rows[j] = (double*)V_ADDR; ADVANCE(ALIGN_CACHELINE(n_out * sizeof(double)));
            }
        }

        if ((size_t)(curr - net_addr) != raw_size)
            slab_fail("calculated footprint differs from constructed layout");
        #undef ALIGN_CURSOR
        #undef ADVANCE
        #undef V_ADDR
    }

    return (struct NeuralNet*)mmap_block;
}

/* Internal bridge for the linker wrapper, not part of the public NN API.
 * Call only in the unswitched master, after workers have been joined. */
NeuralNet* get_master_test_view(NeuralNet *nn) {
    if (!nn || nn != global_mmap_start)
        slab_fail("evaluation requires the active canonical model");
    if (!master_test_buffers_allocated) {
        master_test_view = *nn;
        init_process_working_buffers(&master_test_view);
        master_test_buffers_allocated = true;
    }
    return &master_test_view;
}

void unmap_nn(void) {
    if (global_mmap_start == NULL) return;

    /* The dimensions required by free_process_working_buffers are still mapped. */
    if (master_test_buffers_allocated) {
        free_process_working_buffers(&master_test_view);
        memset(&master_test_view, 0, sizeof(master_test_view));
        master_test_buffers_allocated = false;
    }
    if (munmap(global_mmap_start, global_mmap_total_size) < 0) {
        perror("[NUMA-ALLOC] munmap failed");
        exit(EXIT_FAILURE);
    }
    global_mmap_start = NULL;
    global_mmap_total_size = 0;
    global_aligned_slab_size = 0;
    printf("[NUMA] Memory unmapped successfully.\n");
}

void init_nn_shared(struct NeuralNet* nn) {
    for (int k = 0; k < nn->n_layers - 1; k++) {
        int n_in  = nn->n_neurons_per_layer[k] + 1;
        int n_out = nn->n_neurons_per_layer[k+1] + 1;

        for (int j = 0; j < n_out; j++) {
            nn->b[k][j] = 0.0;
            nn->momentum_b[k][j] = 0.0;
            nn->momentum2_b[k][j] = 0.0;
        }

        for (int i = 0; i < n_in; i++) {
            for (int j = 0; j < n_out; j++) {
                if (i >= 1 && j >= 1) {
                    nn->w[k][i][j] = randn();
                } else {
                    nn->w[k][i][j] = 0.0;
                }
                nn->momentum_w[k][i][j] = 0.0;
                nn->momentum2_w[k][i][j] = 0.0;
            }
        }
    }
}

struct NeuralNet* setup_numa_model(int n_layers, int n_neurons_per_layer[]) {
    size_t raw_slab_size = calculate_shared_slab_size(n_layers, n_neurons_per_layer);
    require_single_pmd(raw_slab_size);
    size_t aligned_size = ALIGN_PAGE(raw_slab_size);

    detect_numa_topology();
    NeuralNet* nn_mapped = newNetSharedAlloc(n_layers, n_neurons_per_layer, aligned_size);

    /* Investigation 1: canonical pointers resolve to slab 0 before PES. */
    seed = 12345;
    init_nn_shared(nn_mapped);
    for (int i = 1; i < num_numa_nodes; ++i) {
        char *dst = (char*)nn_mapped + (size_t)i * aligned_size;
        memcpy(dst + sizeof(NeuralNet),
               (char*)nn_mapped + sizeof(NeuralNet),
               raw_slab_size - sizeof(NeuralNet));
    }
    return nn_mapped;
}

void init_process_working_buffers(struct NeuralNet* nn) {
    int n_layers = nn->n_layers;

    nn->dw    = malloc((n_layers - 1) * sizeof(double**));
    nn->db    = malloc((n_layers - 1) * sizeof(double*));
    nn->in    = malloc(n_layers * sizeof(double*));
    nn->out   = malloc(n_layers * sizeof(double*));
    nn->delta = malloc(n_layers * sizeof(double*));

    for (int i = 0; i < n_layers - 1; i++) {
        int n_in  = nn->n_neurons_per_layer[i] + 1;
        int n_out = nn->n_neurons_per_layer[i+1] + 1;

        nn->dw[i] = malloc(n_in * sizeof(double*));
        nn->db[i] = calloc(n_out, sizeof(double));

        for (int j = 0; j < n_in; j++) {
            nn->dw[i][j] = calloc(n_out, sizeof(double));
        }
    }

    for (int i = 0; i < n_layers; i++) {
        int n = nn->n_neurons_per_layer[i] + 1;
        nn->in[i]    = calloc(n, sizeof(double));
        nn->out[i]   = calloc(n, sizeof(double));
        nn->delta[i] = calloc(n, sizeof(double));
    }

    nn->targets = calloc(nn->n_neurons_per_layer[n_layers - 1] + 1, sizeof(double));
}

void free_process_working_buffers(struct NeuralNet* nn) {
    for (int i = 0; i < nn->n_layers - 1; i++) {
        int n_in = nn->n_neurons_per_layer[i] + 1;
        for (int j = 0; j < n_in; j++) {
            free(nn->dw[i][j]);
        }
        free(nn->dw[i]);
        free(nn->db[i]);
    }
    free(nn->dw);
    free(nn->db);

    for (int i = 0; i < nn->n_layers; i++) {
        free(nn->in[i]);
        free(nn->out[i]);
        free(nn->delta[i]);
    }
    free(nn->in);
    free(nn->out);
    free(nn->delta);
    free(nn->targets);
}
