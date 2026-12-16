#ifndef NUMA_TOPOLOGY_H
#define NUMA_TOPOLOGY_H

#include "neural_network.h"

/* Memory-policy services used by the shared slab allocator. */
void bind_memory_to_numa_node(void* addr, size_t size, int node);
void verify_slab_residency(void* addr, int node);

#endif /* NUMA_TOPOLOGY_H */
