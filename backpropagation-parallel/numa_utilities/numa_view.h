#ifndef NUMA_VIEW_H
#define NUMA_VIEW_H

#include "neural_network.h"

/* The canonical-view API is also declared in neural_network.h for
 * compatibility with existing users and tests. */
int activate_numa_view(int numa_node_id, void* base_ptr, size_t base_nn_size);

#endif /* NUMA_VIEW_H */
