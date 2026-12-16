/* Userspace boundary to the PES kernel service. */
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/syscall.h>

#include "numa_view.h"

#define PES 156

static inline int pes_syscall(unsigned long vaddr, int index_a, int index_b) {
    return (int)syscall(PES, vaddr, index_a, index_b);
}

int activate_numa_view(int numa_node_id, void* base_ptr, size_t base_nn_size) {
    if (!base_ptr || base_ptr != global_mmap_start ||
        (uintptr_t)base_ptr % PDE_ALIGN_SIZE != 0 ||
        base_nn_size != (size_t)PDE_ALIGN_SIZE ||
        base_nn_size != global_aligned_slab_size ||
        global_mmap_total_size % base_nn_size != 0 ||
        numa_node_id < 0 ||
        (size_t)numa_node_id >= global_mmap_total_size / base_nn_size ||
        (size_t)numa_node_id >= 512 - ((uintptr_t)base_ptr / PDE_ALIGN_SIZE) % 512) {
        fprintf(stderr, "[NUMA-ACTIVATE] Invalid mapping, replica index or stride\n");
        return -1;
    }

    int pde_index_target = numa_node_id;

    // Node 0 already maps to physical frame 0 by default mmap
    if (pde_index_target == 0) {
        return 0;
    }

    volatile char* touch_ptr = (char*)base_ptr;
    for (size_t offset = 0; offset < base_nn_size; offset += PAGE_SIZE) {
        touch_ptr[offset] = touch_ptr[offset];
        touch_ptr[(pde_index_target * base_nn_size) + offset] =
            touch_ptr[(pde_index_target * base_nn_size) + offset];
    }

    int ret = pes_syscall((unsigned long)base_ptr, 0, pde_index_target);
    if (ret < 0) {
        perror("[NUMA-ACTIVATE] pes_syscall failed");
        return -1;
    }

    return 0;
}
