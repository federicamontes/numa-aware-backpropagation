/* Auxiliary shared reduction storage and process-shared primitives. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "neural_network.h"
#include "ipc_lock.h"

// ============================================================================
// init_node_ipc_context
// Allocates NodeIPCContext and shared reduction buffers in a single mmap region.
// Configures process-shared attributes for mutex and barriers.
// ============================================================================
NodeIPCContext* init_node_ipc_context(int n_workers, int n_layers, const int n_neurons_per_layer[], int total_samples) {
    // 1. Calculate reduction buffer footprint
    size_t size = sizeof(NodeIPCContext);
    size = ALIGN_CACHELINE(size);

    // Shuffle index buffer
    size += total_samples * sizeof(int);
    size = ALIGN_CACHELINE(size);

    // Top-level pointers for shared_dw and shared_db
    size += (size_t)(n_layers - 1) * sizeof(double**); // shared_dw
    size += (size_t)(n_layers - 1) * sizeof(double*);   // shared_db
    size = ALIGN_CACHELINE(size);

    // Row pointers for shared_dw
    for (int i = 0; i < n_layers - 1; i++) {
        size_t n_in = (size_t)(n_neurons_per_layer[i] + 1);
        size += n_in * sizeof(double*);
    }
    size = ALIGN_CACHELINE(size);

    // Flat data buffers for shared_db
    for (int i = 0; i < n_layers - 1; i++) {
        size_t n_out = (size_t)(n_neurons_per_layer[i + 1] + 1);
        size += ALIGN_CACHELINE(n_out * sizeof(double));
    }

    // Flat data buffers for shared_dw
    for (int i = 0; i < n_layers - 1; i++) {
        size_t n_in  = (size_t)(n_neurons_per_layer[i] + 1);
        size_t n_out = (size_t)(n_neurons_per_layer[i + 1] + 1);
        size += ALIGN_CACHELINE(n_in * n_out * sizeof(double));
    }

    size_t total_alloc = ALIGN_PAGE(size);

    // 2. Allocate shared memory region
    void* mem = mmap(NULL, total_alloc,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        perror("[IPC-INIT] mmap failed for NodeIPCContext");
        exit(EXIT_FAILURE);
    }
    memset(mem, 0, total_alloc);

    NodeIPCContext* ipc = (NodeIPCContext*)mem;
    ipc->total_mmap_bytes = total_alloc;
    ipc->total_samples = total_samples;

    char* curr = (char*)mem + sizeof(NodeIPCContext);
    curr = ALIGN_CACHELINE_PTR(curr);

    // Bind shared shuffle array
    ipc->shared_sample_order = (int*)curr;
    curr += (total_samples * sizeof(int));
    curr = ALIGN_CACHELINE_PTR(curr);

    // Bind top-level pointer tables
    ipc->shared_dw = (double***)curr; curr += (n_layers - 1) * sizeof(double**);
    ipc->shared_db = (double**)curr;  curr += (n_layers - 1) * sizeof(double*);
    curr = ALIGN_CACHELINE_PTR(curr);

    // Bind row pointer tables for shared_dw
    for (int i = 0; i < n_layers - 1; i++) {
        int n_in = n_neurons_per_layer[i] + 1;
        ipc->shared_dw[i] = (double**)curr;
        curr += n_in * sizeof(double*);
    }
    curr = ALIGN_CACHELINE_PTR(curr);

    // Bind flat reduction buffers for shared_db
    for (int i = 0; i < n_layers - 1; i++) {
        int n_out = n_neurons_per_layer[i + 1] + 1;
        ipc->shared_db[i] = (double*)curr;
        curr += ALIGN_CACHELINE(n_out * sizeof(double));
    }

    // Bind flat reduction buffers for shared_dw
    for (int i = 0; i < n_layers - 1; i++) {
        int n_in  = n_neurons_per_layer[i] + 1;
        int n_out = n_neurons_per_layer[i + 1] + 1;
        for (int j = 0; j < n_in; j++) {
            ipc->shared_dw[i][j] = (double*)curr;
            curr += ALIGN_CACHELINE(n_out * sizeof(double));
        }
    }

    // 3. Initialize Process-Shared Mutex
    pthread_mutexattr_t m_attr;
    pthread_mutexattr_init(&m_attr);
    pthread_mutexattr_setpshared(&m_attr, PTHREAD_PROCESS_SHARED);
    if (pthread_mutex_init(&ipc->lock, &m_attr) != 0) {
        perror("[IPC-INIT] pthread_mutex_init failed");
        exit(EXIT_FAILURE);
    }
    pthread_mutexattr_destroy(&m_attr);

    // 4. Initialize Process-Shared Barriers
    pthread_barrierattr_t b_attr;
    pthread_barrierattr_init(&b_attr);
    pthread_barrierattr_setpshared(&b_attr, PTHREAD_PROCESS_SHARED);
    if (pthread_barrier_init(&ipc->barrier_accumulate, &b_attr, n_workers) != 0 ||
        pthread_barrier_init(&ipc->barrier_update, &b_attr, n_workers) != 0) {
        perror("[IPC-INIT] pthread_barrier_init failed");
        exit(EXIT_FAILURE);
    }
    pthread_barrierattr_destroy(&b_attr);

    return ipc;
}

// ============================================================================
// destroy_node_ipc_context
// Destroys synchronization primitives and unmaps shared memory.
// ============================================================================
void destroy_node_ipc_context(NodeIPCContext* ipc) {
    if (!ipc) return;
    pthread_mutex_destroy(&ipc->lock);
    pthread_barrier_destroy(&ipc->barrier_accumulate);
    pthread_barrier_destroy(&ipc->barrier_update);
    munmap(ipc, ipc->total_mmap_bytes);
}
