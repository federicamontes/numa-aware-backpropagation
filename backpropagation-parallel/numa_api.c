/* NUMA-aware training: gradient computation, replica updates and worker orchestration. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <string.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "neural_network.h"
#include "activation.h"
#include "numa_utilities/numa_memory.h"
#include "numa_utilities/numa_topology.h"
#include "numa_utilities/numa_view.h"
#include "numa_utilities/ipc_lock.h"

#define DEBUG if(0)

#if defined(ATOMIC_UPDATE)
/**
 * Atomic Fetch-And-Subtract for 64-bit double precision floats.
 * Implemented via a lock-free 64-bit CAS (Compare-And-Swap) loop.
 *
 * @param target Pointer to the double in shared memory.
 * @param delta  Value to subtract (*target -= delta).
 * @return The old value before subtraction.
 */
static inline double atomic_sub_double(double *target, double delta) {
    union {
        double   d;
        uint64_t u;
    } old_val, new_val;

    // Load current value as 64-bit integer
    old_val.u = __atomic_load_n((uint64_t*)target, __ATOMIC_RELAXED);

    do {
        // Compute subtraction using standard floating-point arithmetic
        new_val.d = old_val.d - delta;

        // Atomically replace *target if its memory still matches old_val.u.
        // If another core modified *target in the meantime, CAS fails,
        // reloads the new value into old_val.u, and retries the loop.
    } while (!__atomic_compare_exchange_n((uint64_t*)target, 
                                          &old_val.u, 
                                          new_val.u, 
                                          true,                // Weak CAS for loop efficiency
                                          __ATOMIC_RELEASE,   // Publish updated weight
                                          __ATOMIC_RELAXED)); // Relaxed on reload failure

    return old_val.d;
}
#endif

#if defined(ATOMIC_UPDATE)
    // Mode 3: Atomic Lock-Free FAD (Orders updates per float without global locks)
    #define APPLY_REPLICA_DELTA(target_ptr, delta) atomic_sub_double((target_ptr), (delta))
#else
    // Mode 1: Default Asynchronous (Hogwild! style, direct write)
    #define APPLY_REPLICA_DELTA(target_ptr, delta) (*(target_ptr) -= (delta))
#endif

#define UPDATE_REPLICAS_GLOBAL(local_addr, delta_val, slab_size, num_nodes) do {       \
    uintptr_t _l_addr = (uintptr_t)(local_addr);                                      \
    uintptr_t _base   = (uintptr_t)global_mmap_start;                                \
    size_t    _tot    = global_mmap_total_size;                                       \
    if (_base && _l_addr >= _base && _l_addr < _base + _tot) {                        \
        uintptr_t _offset = (_l_addr - _base) % (slab_size);                          \
        for (int _n = 0; _n < (num_nodes); _n++) {                                    \
            uintptr_t _target_addr = _base + ((uintptr_t)_n * (slab_size)) + _offset; \
            double* _target = (double*)_target_addr;                                  \
            APPLY_REPLICA_DELTA(_target, delta_val);                                  \
        }                                                                             \
    } else {                                                                          \
        APPLY_REPLICA_DELTA((double*)_l_addr, delta_val);                             \
    }                                                                                 \
} while (0)

// ============================================================================
// accumulate_gradients_locked
// Invoked while holding ipc->lock. Accumulates private worker gradients into
// the shared reduction buffer and resets private accumulators to 0.0.
// ============================================================================
void accumulate_gradients_locked(NodeIPCContext* ipc, struct NeuralNet* local_nn) {
    for (int k = 0; k < local_nn->n_layers - 1; k++) {
        int n_in  = local_nn->n_neurons_per_layer[k];
        int n_out = local_nn->n_neurons_per_layer[k + 1];

        for (int j = 1; j <= n_out; j++) {
            ipc->shared_db[k][j] += local_nn->db[k][j];
            local_nn->db[k][j] = 0.0;
        }

        for (int i = 1; i <= n_in; i++) {
            for (int j = 1; j <= n_out; j++) {
                ipc->shared_dw[k][i][j] += local_nn->dw[k][i][j];
                local_nn->dw[k][i][j] = 0.0;
            }
        }
    }
}

// ============================================================================
// update_weights_from_shared
// Executed strictly by Worker 0 between Barrier 1 and Barrier 2.
// Normalizes accumulated gradients by the total mini-batch size, executes the
// optimizer step, and clears the shared reduction buffers to 0.0.
// ============================================================================
static void update_weights_from_shared(struct NeuralNet* nn, NodeIPCContext* ipc, 
                                      double lr, char* opt, int itr, int cur_batch) {
    double inv_batch = 1.0 / (double)cur_batch;
    int is_adam = (strcmp(opt, "adam") == 0);
    int is_sgd  = (strcmp(opt, "sgd") == 0);

    double bias_corr1 = 1.0;
    double bias_corr2 = 1.0;
    if (is_adam) {
        bias_corr1 = 1.0 - pow(beta_1, itr);
        bias_corr2 = 1.0 - pow(beta_2, itr);
        if (bias_corr1 <= 0.0) bias_corr1 = 1e-15;
        if (bias_corr2 <= 0.0) bias_corr2 = 1e-15;
    }

    for (int k = 0; k < nn->n_layers - 1; k++) {
        int n_in  = nn->n_neurons_per_layer[k];
        int n_out = nn->n_neurons_per_layer[k + 1];

        // 1. Biases Update
        for (int j = 1; j <= n_out; j++) {
            double grad_b  = ipc->shared_db[k][j] * inv_batch;
            double delta_b = 0.0;

            if (is_sgd) {
                delta_b = lr * grad_b;
            } else if (is_adam) {

                nn->momentum_b[k][j] = beta_1 * nn->momentum_b[k][j] + (1.0 - beta_1) * grad_b;
                nn->momentum2_b[k][j] = beta_2 * nn->momentum2_b[k][j] + (1.0 - beta_2) * grad_b * grad_b;

                double m_cap = nn->momentum_b[k][j] / bias_corr1;
                double v_cap = nn->momentum2_b[k][j] / bias_corr2;
                if (v_cap < 0.0) v_cap = 0.0;

                delta_b = (lr * m_cap) / (sqrt(v_cap) + epsilon);
            }

            UPDATE_REPLICAS_GLOBAL(&(nn->b[k][j]), delta_b, global_aligned_slab_size, num_numa_nodes);
            ipc->shared_db[k][j] = 0.0; // Reset shared buffer
        }

        // 2. Weights Update
        for (int i = 1; i <= n_in; i++) {
            for (int j = 1; j <= n_out; j++) {
                double grad_w  = ipc->shared_dw[k][i][j] * inv_batch;
                double delta_w = 0.0;

                if (is_sgd) {
                    delta_w = lr * grad_w;
                } else if (is_adam) {
                    nn->momentum_w[k][i][j] = beta_1 * nn->momentum_w[k][i][j] + (1.0 - beta_1) * grad_w;
                    nn->momentum2_w[k][i][j] = beta_2 * nn->momentum2_w[k][i][j] + (1.0 - beta_2) * grad_w * grad_w;

                    double m_cap = nn->momentum_w[k][i][j] / bias_corr1;
                    double v_cap = nn->momentum2_w[k][i][j] / bias_corr2;
                    if (v_cap < 0.0) v_cap = 0.0;

                    delta_w = (lr * m_cap) / (sqrt(v_cap) + epsilon);
                }

                UPDATE_REPLICAS_GLOBAL(&(nn->w[k][i][j]), delta_w, global_aligned_slab_size, num_numa_nodes);
                ipc->shared_dw[k][i][j] = 0.0; // Reset shared buffer
            }
        }
    }
}


void back_propagation_accumulate(struct NeuralNet* nn, char* activation_fun, char* loss) {
    int last = nn->n_layers - 1;

    for (int i = 1; i <= nn->n_neurons_per_layer[last]; i++) {
        if (strcmp(loss, "mse") == 0) {
            nn->delta[last][i] = (nn->out[last][i] - nn->targets[i]) * sigmoid_d(nn->out[last][i]);
        } else {
            nn->delta[last][i] = nn->out[last][i] - nn->targets[i];
        }
    }

    for (int k = nn->n_layers - 2; k > 0; k--) {
        for (int i = 1; i <= nn->n_neurons_per_layer[k]; i++) {
            double sum = 0.0;
            for (int j = 1; j <= nn->n_neurons_per_layer[k + 1]; j++) {
                sum += nn->w[k][i][j] * nn->delta[k + 1][j];
            }

            double grad;
            if (strcmp(activation_fun, "tanh") == 0)      grad = tanh_d(nn->out[k][i]);
            else if (strcmp(activation_fun, "relu") == 0) grad = relu_d(nn->out[k][i]);
            else                                          grad = sigmoid_d(nn->out[k][i]);

            nn->delta[k][i] = grad * sum;
        }
    }

    for (int k = 0; k < nn->n_layers - 1; k++) {
        for (int j = 1; j <= nn->n_neurons_per_layer[k + 1]; j++) {
            nn->db[k][j] += nn->delta[k + 1][j];
            for (int i = 1; i <= nn->n_neurons_per_layer[k]; i++) {
                nn->dw[k][i][j] += nn->delta[k + 1][j] * nn->out[k][i];
            }
        }
    }
}

void update_weights_batch(struct NeuralNet* nn, double lr, char* opt, int itr, int batch_size) {
    double inv_batch = 1.0 / (double)batch_size;
    int is_adam = (strcmp(opt, "adam") == 0);
    int is_sgd  = (strcmp(opt, "sgd") == 0);

    double bias_corr1 = 1.0;
    double bias_corr2 = 1.0;
    if (is_adam) {
        bias_corr1 = 1.0 - pow(beta_1, itr);
        bias_corr2 = 1.0 - pow(beta_2, itr);
        if (bias_corr1 <= 0.0) bias_corr1 = 1e-15;
        if (bias_corr2 <= 0.0) bias_corr2 = 1e-15;
    }

    for (int k = 0; k < nn->n_layers - 1; k++) {
        int n_in  = nn->n_neurons_per_layer[k];
        int n_out = nn->n_neurons_per_layer[k + 1];

        // 1. Biases
        for (int j = 1; j <= n_out; j++) {
            double grad_b  = nn->db[k][j] * inv_batch;
            double delta_b = 0.0;

            if (is_sgd) {
                delta_b = lr * grad_b;
            } else if (is_adam) {
                /* 
                 * ARCHITECTURE NOTE: Adam Momentum 
                 * Momentum is allocated in the shared 2MB socket slab to persist across epochs.
                 * - In SYNC_LOCK mode: Safe (Only Worker 0 writes here).
                 * - In ASYNC/ATOMIC modes: Concurrent writes by sibling workers cause minor 
                 *   races on v_t, but testing proves the impact is negligible at batch >= 16.
                 */
                nn->momentum_b[k][j] = beta_1 * nn->momentum_b[k][j] + (1.0 - beta_1) * grad_b;
                nn->momentum2_b[k][j] = beta_2 * nn->momentum2_b[k][j] + (1.0 - beta_2) * grad_b * grad_b;
                // memory fence qui?
                double m_cap = nn->momentum_b[k][j] / bias_corr1;
                double v_cap = nn->momentum2_b[k][j] / bias_corr2;
                if (v_cap < 0.0) v_cap = 0.0;

                delta_b = (lr * m_cap) / (sqrt(v_cap) + epsilon);
            }

            UPDATE_REPLICAS_GLOBAL(&(nn->b[k][j]), delta_b, 
                                   global_aligned_slab_size, num_numa_nodes);
            nn->db[k][j] = 0.0;
        }

        // 2. Weights
        for (int i = 1; i <= n_in; i++) {
            for (int j = 1; j <= n_out; j++) {
                double grad_w  = nn->dw[k][i][j] * inv_batch;
                double delta_w = 0.0;

                if (is_sgd) {
                    delta_w = lr * grad_w;
                } else if (is_adam) {
                    /* 
                 * ARCHITECTURE NOTE: Adam Momentum 
                 * Momentum is allocated in the shared 2MB socket slab to persist across epochs.
                 * - In SYNC_LOCK mode: Safe (Only Worker 0 writes here).
                 * - In ASYNC/ATOMIC modes: Concurrent writes by sibling workers cause minor 
                 *   races on v_t, but testing proves the impact is negligible at batch >= 16.
                 */
                    nn->momentum_w[k][i][j] = beta_1 * nn->momentum_w[k][i][j] + (1.0 - beta_1) * grad_w;
                    nn->momentum2_w[k][i][j] = beta_2 * nn->momentum2_w[k][i][j] + (1.0 - beta_2) * grad_w * grad_w;

                    double m_cap = nn->momentum_w[k][i][j] / bias_corr1;
                    double v_cap = nn->momentum2_w[k][i][j] / bias_corr2;
                    if (v_cap < 0.0) v_cap = 0.0;

                    delta_w = (lr * m_cap) / (sqrt(v_cap) + epsilon);
                }

                UPDATE_REPLICAS_GLOBAL(&(nn->w[k][i][j]), delta_w, 
                                       global_aligned_slab_size, num_numa_nodes);
                nn->dw[k][i][j] = 0.0;
            }
        }
    }
}

double* new_model_train(struct NeuralNet* nn, double** X_train, double** y_train, 
                        double* y_train_temp, char* activation_fun, char* loss, 
                        char* opt, double learning_rate, int num_samples_to_train, 
                        int itr, int batch_size) {

    int* arr = malloc(num_samples_to_train * sizeof(int));
    if (!arr) {
        perror("malloc failed in new_model_train");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < num_samples_to_train; i++) arr[i] = i;
    shuffle(arr, num_samples_to_train);

    int correct = 0;
    double loss_val = 0.0;
    int last = nn->n_layers - 1;
    int n_out_last = nn->n_neurons_per_layer[last];
    int n_in_first = nn->n_neurons_per_layer[0];

    for (int i = 0; i < num_samples_to_train; i += batch_size) {
        int cur_batch = (i + batch_size > num_samples_to_train) ? 
                        (num_samples_to_train - i) : batch_size;

        for (int b = 0; b < cur_batch; b++) {
            int idx = arr[i + b];

            for (int j = 1; j <= n_in_first; j++)
                nn->out[0][j] = X_train[idx][j - 1];

            for (int j = 1; j <= n_out_last; j++)
                nn->targets[j] = y_train[idx][j - 1];

            forward_propagation(nn, activation_fun, loss);

            for (int j = 1; j <= n_out_last; j++) {
                if (strcmp(loss, "mse") == 0) {
                    loss_val += 0.5 * pow(nn->out[last][j] - nn->targets[j], 2);
                } else {
                    // Safe Cross-Entropy: only accumulate when target > 0
                    if (nn->targets[j] > 0.0) {
                        double p = nn->out[last][j];
                        if (p < 1e-15) p = 1e-15;
                        loss_val -= nn->targets[j] * log(p);
                    }
                }
            }

            double max_v = (double)INT_MIN;
            int pred = -1;
            for (int j = 1; j <= n_out_last; j++) {
                if (nn->out[last][j] > max_v) {
                    max_v = nn->out[last][j];
                    pred = j - 1;
                }
            }
            if (pred == (int)y_train_temp[idx]) correct++;

            back_propagation_accumulate(nn, activation_fun, loss);
        }

        update_weights_batch(nn, learning_rate, opt, itr, cur_batch);
    }

    free(arr);

    double* metrics = malloc(2 * sizeof(double));
    metrics[0] = loss_val / (double)num_samples_to_train;
    metrics[1] = (double)correct / (double)num_samples_to_train;
    return metrics;
}

// ============================================================================
// parallel_training_sync_lock
// Deterministic synchronous mini-batch training with lock-based reduction.
// ============================================================================
double* parallel_training_sync_lock(struct NeuralNet* base_nn, double** X_train, double** y_train, 
                                    double* y_train_temp, char* activation_fun, char* loss, 
                                    char* opt, double learning_rate, int total_samples, 
                                    int itr, int batch_size, int n_workers) {

    // 1. Initialize auxiliary shared IPC context & reduction buffers
    NodeIPCContext* ipc = init_node_ipc_context(n_workers, base_nn->n_layers, 
                                                base_nn->n_neurons_per_layer, total_samples);

    // 2. Master generates deterministic shuffle in shared memory
    for (int i = 0; i < total_samples; i++) ipc->shared_sample_order[i] = i;
    shuffle(ipc->shared_sample_order, total_samples);

    pid_t* pids = malloc(n_workers * sizeof(pid_t));
    if (!pids) {
        perror("malloc pids failed");
        exit(EXIT_FAILURE);
    }

    for (int rank = 0; rank < n_workers; rank++) {
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork failed");
            exit(EXIT_FAILURE);
        }

        if (pid == 0) {
            free(pids);

            // Bind process to node
            int my_node = rank % num_numa_nodes;
            pin_process_to_node(rank, my_node);

            if (activate_numa_view(my_node, base_nn, global_aligned_slab_size) < 0) {
                fprintf(stderr, "[WORKER %d] Failed to activate NUMA view\n", rank);
                exit(EXIT_FAILURE);
            }

            // Construct local struct pointing to shared 2MB slab
            struct NeuralNet local_nn;
            memset(&local_nn, 0, sizeof(struct NeuralNet));
            local_nn.magic_test_value    = base_nn->magic_test_value;
            local_nn.n_layers            = base_nn->n_layers;
            local_nn.n_neurons_per_layer = base_nn->n_neurons_per_layer;
            local_nn.w                   = base_nn->w;
            local_nn.b                   = base_nn->b;
            local_nn.momentum_w          = base_nn->momentum_w;
            local_nn.momentum2_w         = base_nn->momentum2_w;
            local_nn.momentum_b          = base_nn->momentum_b;
            local_nn.momentum2_b         = base_nn->momentum2_b;

            // Private heap working buffers (dw, db, in, out, delta)
            init_process_working_buffers(&local_nn);

            int last = local_nn.n_layers - 1;
            int n_out_last = local_nn.n_neurons_per_layer[last];
            int n_in_first = local_nn.n_neurons_per_layer[0];

            // ----------------------------------------------------------------
            // Synchronous Mini-Batch Step Loop
            // ----------------------------------------------------------------
            for (int b_start = 0; b_start < total_samples; b_start += batch_size) {
                int cur_batch = (b_start + batch_size > total_samples) ? 
                                (total_samples - b_start) : batch_size;

                // Evenly partition current global mini-batch among workers
                int base_count = cur_batch / n_workers;
                int rem        = cur_batch % n_workers;
                int my_offset  = rank * base_count + (rank < rem ? rank : rem);
                int my_count   = base_count + (rank < rem ? 1 : 0);

                double local_loss = 0.0;
                int local_correct = 0;

                // 1. Forward & Private Backward Pass on local partition
                for (int s = 0; s < my_count; s++) {
                    int idx = ipc->shared_sample_order[b_start + my_offset + s];

                    for (int j = 1; j <= n_in_first; j++)
                        local_nn.out[0][j] = X_train[idx][j - 1];

                    for (int j = 1; j <= n_out_last; j++)
                        local_nn.targets[j] = y_train[idx][j - 1];

                    forward_propagation(&local_nn, activation_fun, loss);

                    // Compute loss
                    for (int j = 1; j <= n_out_last; j++) {
                        if (strcmp(loss, "mse") == 0) {
                            local_loss += 0.5 * pow(local_nn.out[last][j] - local_nn.targets[j], 2);
                        } else {
                            if (local_nn.targets[j] > 0.0) {
                                double p = local_nn.out[last][j];
                                if (p < 1e-15) p = 1e-15;
                                local_loss -= local_nn.targets[j] * log(p);
                            }
                        }
                    }

                    // Compute argmax prediction
                    double max_v = (double)INT_MIN;
                    int pred = -1;
                    for (int j = 1; j <= n_out_last; j++) {
                        if (local_nn.out[last][j] > max_v) {
                            max_v = local_nn.out[last][j];
                            pred = j - 1;
                        }
                    }
                    if (pred == (int)y_train_temp[idx]) local_correct++;

                    // Backpropagate into private dw and db
                    back_propagation_accumulate(&local_nn, activation_fun, loss);
                }

                // 2. Lock-Based Reduction Phase
                pthread_mutex_lock(&ipc->lock);
                accumulate_gradients_locked(ipc, &local_nn);
                ipc->epoch_loss += local_loss;
                ipc->epoch_correct += (double)local_correct;
                pthread_mutex_unlock(&ipc->lock);

                // 3. Barrier 1: Wait until all W workers contribute gradients
                pthread_barrier_wait(&ipc->barrier_accumulate);

                // 4. Parameter Update: Worker 0 applies step to shared slab
                if (rank == 0) {
                    update_weights_from_shared(&local_nn, ipc, learning_rate, opt, itr, cur_batch);
                }

                // 5. Barrier 2: Wait until Worker 0 finishes weight update
                pthread_barrier_wait(&ipc->barrier_update);
            }

            free_process_working_buffers(&local_nn);
            exit(0);
        }

        pids[rank] = pid;
    }

    // Master collects workers
    int child_failed = 0;
    for (int i = 0; i < n_workers; i++) {
        int status;
        waitpid(pids[i], &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "[MASTER] Worker PID %d failed\n", pids[i]);
            child_failed = 1;
        }
    }
    free(pids);

    if (child_failed) {
        destroy_node_ipc_context(ipc);
        exit(EXIT_FAILURE);
    }

    //double* final_metrics = malloc(2 * sizeof(double));
    static double final_metrics[2];
    final_metrics[0] = ipc->epoch_loss / (double)total_samples;
    final_metrics[1] = ipc->epoch_correct / (double)total_samples;

    destroy_node_ipc_context(ipc);
    return final_metrics;
}


double* parallel_training(struct NeuralNet* base_nn, double** X_train, double** y_train, 
                         double* y_train_temp, char* activation_fun, char* loss, 
                         char* opt, double learning_rate, int total_samples, 
                         int itr, int batch_size, int n_workers) {

    double* shared_metrics = mmap(NULL, n_workers * 2 * sizeof(double),
                                  PROT_READ | PROT_WRITE, 
                                  MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared_metrics == MAP_FAILED) {
        perror("mmap shared_metrics failed");
        exit(EXIT_FAILURE);
    }

    pid_t* pids = malloc(n_workers * sizeof(pid_t));
    if (!pids) {
        perror("malloc pids failed");
        exit(EXIT_FAILURE);
    }

    volatile char* ptr = (char*)base_nn;
    for (size_t i = 0; i < global_mmap_total_size; i += PAGE_SIZE) {
        ptr[i] = ptr[i];
    }

    for (int rank = 0; rank < n_workers; rank++) {
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork failed");
            exit(EXIT_FAILURE);
        }

        if (pid == 0) {
            free(pids);

             // If 1 worker, keep seed 12345 so shuffle matches serial nn_app_std exactly
            if (n_workers == 1) {
                srand(12345);
            } else {
                unsigned int worker_seed = 12345 + (rank * 10007) + (itr * 31);
                srand(worker_seed);
            }

            int my_node = rank % num_numa_nodes;
            pin_process_to_node(rank, my_node);

            if (activate_numa_view(my_node, base_nn, global_aligned_slab_size) < 0) {
                fprintf(stderr, "[WORKER %d] Failed to activate NUMA view for Node %d\n", rank, my_node);
                exit(EXIT_FAILURE);
            }

            struct NeuralNet local_nn;
            memset(&local_nn, 0, sizeof(struct NeuralNet));
            local_nn.magic_test_value    = base_nn->magic_test_value;
            local_nn.n_layers            = base_nn->n_layers;
            local_nn.n_neurons_per_layer = base_nn->n_neurons_per_layer;
            local_nn.w                   = base_nn->w;
            local_nn.b                   = base_nn->b;
            local_nn.momentum_w          = base_nn->momentum_w;
            local_nn.momentum2_w         = base_nn->momentum2_w;
            local_nn.momentum_b          = base_nn->momentum_b;
            local_nn.momentum2_b         = base_nn->momentum2_b;

            init_process_working_buffers(&local_nn);

            int samples_per_worker = total_samples / n_workers;
            int start = rank * samples_per_worker;
            int count = (rank == n_workers - 1) ? (total_samples - start) : samples_per_worker;

            double* results = new_model_train(&local_nn, 
                                             X_train + start, 
                                             y_train + start, 
                                             y_train_temp + start, 
                                             activation_fun, loss, opt, learning_rate, 
                                             count, itr, batch_size);

            shared_metrics[rank * 2]     = results[0] * (double)count;
            shared_metrics[rank * 2 + 1] = results[1] * (double)count;

            free(results);
            free_process_working_buffers(&local_nn);
            exit(0);
        }

        pids[rank] = pid;
    }

    int child_failed = 0;
    for (int i = 0; i < n_workers; i++) {
        int status;
        waitpid(pids[i], &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "[MASTER] Worker PID %d failed\n", pids[i]);
            child_failed = 1;
        }
    }
    free(pids);

    if (child_failed) {
        exit(EXIT_FAILURE);
    }

    double total_loss_sum = 0.0, total_correct_sum = 0.0;
    for (int i = 0; i < n_workers; i++) {
        total_loss_sum    += shared_metrics[i * 2];
        total_correct_sum += shared_metrics[i * 2 + 1];
    }

    //double* final_metrics = malloc(2 * sizeof(double));
    static double final_metrics[2];
    final_metrics[0] = total_loss_sum / (double)total_samples;
    final_metrics[1] = total_correct_sum / (double)total_samples;

    munmap(shared_metrics, n_workers * 2 * sizeof(double));
    return final_metrics;
}
