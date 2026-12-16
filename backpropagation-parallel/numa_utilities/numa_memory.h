#ifndef NUMA_MEMORY_H
#define NUMA_MEMORY_H

#include "neural_network.h"

/* Public allocation/workspace declarations and globals remain in
 * neural_network.h for source compatibility. Internal entry points: */
void* mmap_alloc(size_t size);
NeuralNet* newNetSharedAlloc(int n_layers, int n_neurons_per_layer[], size_t aligned_slab_size);
void init_nn_shared(NeuralNet* nn);
NeuralNet* get_master_test_view(NeuralNet* nn);

#endif /* NUMA_MEMORY_H */
