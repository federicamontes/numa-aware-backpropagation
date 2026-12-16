/* NUMA discovery, physical memory policy and worker CPU affinity. */
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <errno.h>
#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <unistd.h>

#include "numa_topology.h"

int num_numa_nodes = 1;

// ============================================================================
// detect_numa_topology
// Dynamically discovers the hardware NUMA topology from the Linux kernel.
// ============================================================================
static void placement_problem(int node, const char *reason);

void detect_numa_topology(void) {
    // Only auto-detect if not already explicitly set (e.g., by test_pes emulation)
    if (num_numa_nodes <= 1) {
        if (numa_available() >= 0) {
            int detected = numa_num_configured_nodes();
            /* Current architecture supports a dense physical node-ID space.
             * Do not silently interpret a sparse topology as a dense one. */
            if (detected <= 0 || numa_max_node() != detected - 1)
                placement_problem(-1, "unsupported topology: expected consecutive node IDs starting at 0");
            if (detected > 1) {
                num_numa_nodes = detected;
            } else {
                num_numa_nodes = 1;
            }
        } else {
            num_numa_nodes = 1;
        }
    }
}

/* Keep logical emulation available for the existing userspace regressions.
 * For physical-placement experiments opt into fail-closed validation. */
static int strict_numa_placement(void) {
    const char *value = getenv("NUMA_STRICT_PLACEMENT");
    return value && strcmp(value, "1") == 0;
}

static void placement_problem(int node, const char *reason) {
    int strict = strict_numa_placement();
    if (node >= 0)
        fprintf(stderr, "[NUMA-PLACEMENT] %s node %d: %s\n",
                strict ? "ERROR" : "WARNING (unverified)", node, reason);
    else
        fprintf(stderr, "[NUMA-PLACEMENT] %s: %s\n",
                strict ? "ERROR" : "WARNING (unverified)", reason);
    if (strict) exit(EXIT_FAILURE);
}

void bind_memory_to_numa_node(void* addr, size_t size, int node) {
    /* A logical replica index remains identical to the intended node ID.
     * Do not silently remap sparse or unavailable physical nodes. */
    if (numa_available() < 0 || node < 0 || node > numa_max_node() ||
        numa_node_size64(node, NULL) <= 0) {
        placement_problem(node, "target node unavailable or has no memory");
        return;
    }

    struct bitmask *mask = numa_allocate_nodemask();
    if (!mask || (unsigned long)node >= mask->size) {
        if (mask) numa_bitmask_free(mask);
        placement_problem(node, "cannot represent target node in nodemask");
        return;
    }
    numa_bitmask_clearall(mask);
    numa_bitmask_setbit(mask, (unsigned int)node);

    /* Install the policy BEFORE any write to this new shared-anonymous slab.
     * No migration is needed. A singleton mask outside the allowed memory
     * set is rejected by mbind(). */
    long rc = mbind(addr, size, MPOL_BIND, mask->maskp, mask->size, 0);
    int err = errno;
    numa_bitmask_free(mask);
    if (rc != 0) {
        char reason[256];
        snprintf(reason, sizeof(reason), "mbind failed: %s", strerror(err));
        placement_problem(node, reason);
        return;
    }
    printf("[NUMA-PLACEMENT] policy installed for %p-%p: node %d (residency not yet verified)\n",
           addr, (char*)addr + size, node);
}

/* Snapshot every base-page address before returning a strict allocation.
 * The caller has already write-faulted the whole slab. */
void verify_slab_residency(void *addr, int node) {
    if (!strict_numa_placement()) return;
    enum { COUNT = PDE_ALIGN_SIZE / PAGE_SIZE };
    void *pages[COUNT];
    int status[COUNT];
    for (size_t i = 0; i < COUNT; ++i) {
        pages[i] = (char*)addr + i * PAGE_SIZE;
        status[i] = INT_MIN;
    }
    long rc = move_pages(0, COUNT, pages, NULL, status, 0);
    if (rc != 0) {
        char reason[256];
        if (rc < 0)
            snprintf(reason, sizeof(reason), "move_pages query failed: %s", strerror(errno));
        else
            snprintf(reason, sizeof(reason), "move_pages query returned %ld", rc);
        placement_problem(node, reason);
        return;
    }
    for (size_t i = 0; i < COUNT; ++i) {
        if (status[i] != node) {
            char reason[256];
            snprintf(reason, sizeof(reason), "page %p expected node %d, status=%d",
                     pages[i], node, status[i]);
            placement_problem(node, reason);
            return;
        }
    }
    printf("[NUMA-PLACEMENT] verified %d/%d base-page addresses on node %d\n",
           COUNT, COUNT, node);
}

/* Read the inherited affinity, including taskset and cpuset restrictions.
 * Grow the mask if the kernel's CPU ID space exceeds the initial size. */
static cpu_set_t *read_worker_affinity(int *capacity, size_t *bytes) {
    for (int n = 128; ; ) {
        cpu_set_t *mask = CPU_ALLOC(n);
        if (!mask) return NULL;
        size_t len = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(len, mask);
        if (sched_getaffinity(0, len, mask) == 0) {
            *capacity = n;
            *bytes = len;
            return mask;
        }
        int err = errno;
        CPU_FREE(mask);
        if (err != EINVAL || n > INT_MAX / 2) {
            errno = err;
            return NULL;
        }
        n *= 2;
    }
}

static void affinity_warning(int rank, int node, const char *reason) {
    fprintf(stderr, "[NUMA-AFFINITY] WARNING worker %d target node %d: %s\n",
            rank, node, reason);
}

void pin_process_to_node(int rank, int target_node) {
    if (rank < 0 || target_node < 0 || num_numa_nodes <= 0) {
        affinity_warning(rank, target_node, "invalid worker assignment; affinity unchanged");
        return;
    }
    int capacity;
    size_t bytes;
    cpu_set_t *allowed = read_worker_affinity(&capacity, &bytes);
    if (!allowed) {
        affinity_warning(rank, target_node, "cannot read inherited affinity; affinity unchanged");
        return;
    }

    struct bitmask *node_cpus = NULL;
    if (numa_available() >= 0 && target_node <= numa_max_node()) {
        node_cpus = numa_allocate_cpumask();
        if (node_cpus && numa_node_to_cpus(target_node, node_cpus) != 0) {
            numa_bitmask_free(node_cpus);
            node_cpus = NULL;
        }
    }
    int local_count = 0;
    if (node_cpus) {
        for (int cpu = 0; cpu < capacity; ++cpu)
            if (CPU_ISSET_S(cpu, bytes, allowed) &&
                (unsigned long)cpu < node_cpus->size &&
                numa_bitmask_isbitset(node_cpus, (unsigned int)cpu))
                ++local_count;
    }
    int count = local_count ? local_count : CPU_COUNT_S(bytes, allowed);
    if (!local_count)
        affinity_warning(rank, target_node, "no eligible local CPU; using inherited CPUs (locality unverified)");
    if (count <= 0) {
        affinity_warning(rank, target_node, "empty inherited affinity; affinity unchanged");
        goto done;
    }

    /* rank % num_numa_nodes selects the logical replica in both trainers.
     * The quotient is its per-replica worker index. */
    int slot = (local_count ? rank / num_numa_nodes : rank) % count;
    int selected = -1;
    for (int cpu = 0; cpu < capacity; ++cpu) {
        if (!CPU_ISSET_S(cpu, bytes, allowed)) continue;
        if (local_count && ((unsigned long)cpu >= node_cpus->size ||
            !numa_bitmask_isbitset(node_cpus, (unsigned int)cpu))) continue;
        if (slot-- == 0) { selected = cpu; break; }
    }
    if (selected < 0) {
        affinity_warning(rank, target_node, "CPU selection failed; affinity unchanged");
        goto done;
    }
    cpu_set_t *chosen = CPU_ALLOC(capacity);
    if (!chosen) {
        affinity_warning(rank, target_node, "cannot allocate CPU mask; affinity unchanged");
        goto done;
    }
    CPU_ZERO_S(bytes, chosen);
    CPU_SET_S(selected, bytes, chosen);
    if (sched_setaffinity(0, bytes, chosen) < 0) {
        char reason[256];
        snprintf(reason, sizeof(reason), "sched_setaffinity failed: %s", strerror(errno));
        affinity_warning(rank, target_node, reason);
    } else {
        CPU_ZERO_S(bytes, chosen);
        if (sched_getaffinity(0, bytes, chosen) < 0 ||
            CPU_COUNT_S(bytes, chosen) != 1 ||
            !CPU_ISSET_S(selected, bytes, chosen)) {
            affinity_warning(rank, target_node, "cannot confirm selected CPU");
        } else {
            const char *verbose = getenv("NUMA_AFFINITY_VERBOSE");
            if (verbose && strcmp(verbose, "1") == 0)
                fprintf(stderr, "[NUMA-AFFINITY] worker %d target node %d CPU %d (%s)\n",
                        rank, target_node, selected, local_count ? "local CPU" : "fallback CPU");
        }
    }
    CPU_FREE(chosen);
done:
    if (node_cpus) numa_bitmask_free(node_cpus);
    CPU_FREE(allowed);
}
