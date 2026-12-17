# NUMA-Aware Parallel Neural Network Engine in C

This research prototype implements feedforward neural network training using C, with SGD and Adam optimizers, mini-batching in the parallel engine and MNIST digit classification as the application. The current `main.c` selects the architecture `[784, 64, 32, 10]`; changing the architecture requires editing that configuration and rebuilding. The sequential implementation is retained as a reference.

The NUMA-aware engine uses shared model replicas and a custom Linux kernel module (PES) to switch PMD entries in a worker's address space. A worker can use the same canonical pointer values to address its selected replica. The PMD exchange itself does not copy the model; the complete activation also touches the corresponding pages and performs TLB invalidation. GCC linker wrapping (`-Wl,--wrap`) redirects selected neural network functions while retaining the existing public API.

Original sequential code adapted from [Neural-Network-Backprop-using-C](https://github.com/sm823zw/Neural-Network-Backprop-using-C).

## 1. Source organization

```text
backpropagation-parallel/
├── main.c
├── neural_network.c
├── neural_network.h
├── activation.h
├── read_data.h
├── numa_api.c
├── wrappers.c
├── numa_utilities/
│   ├── numa_memory.c
│   ├── numa_memory.h
│   ├── numa_topology.c
│   ├── numa_topology.h
│   ├── numa_view.c
│   ├── numa_view.h
│   ├── ipc_lock.c
│   └── ipc_lock.h
├── tests/
│   ├── README.md
│   ├── test_replica_init.c
│   ├── test_slab_footprint.c
│   ├── test_numa_placement.c
│   ├── test_numa_topology.c
│   ├── test_memory_lifecycle.c
│   ├── test_numa_nn.c
│   ├── test_correctness.c
│   ├── test_numerical_audit.c
│   ├── test_forward_loss.c
│   └── test_gradient_check.c
├── results_baseline_training/
├── Makefile
└── README.md
```

| Module | Responsibility |
|---|---|
| `main.c` | Dataset loading, CLI configuration, epoch loop and metrics |
| `neural_network.c/.h` | Sequential neural network routines, public API and `NeuralNet` structure |
| `numa_api.c` | Gradient accumulation, SGD/Adam updates, replica reconciliation, atomic operations, worker creation and training orchestration in all three modes |
| `wrappers.c` | Linker interception: allocation, initialization, training, evaluation and deallocation |
| `numa_utilities/numa_memory.c/.h` | Checked slab footprint, canonical mapping, replica initialization, private workspace allocation, master evaluation view and teardown |
| `numa_utilities/numa_topology.c/.h` | Node discovery, `mbind()`, `move_pages()` residency queries, CPU affinity and diagnostics |
| `numa_utilities/numa_view.c/.h` | Validation and activation of canonical views, PES syscall interface |
| `numa_utilities/ipc_lock.c/.h` | LOCK-mode auxiliary mapping, gradient reduction storage, mutexes and barriers (not the training reduction algorithm) |

The utility objects are mode-independent and linked into ASYNC, ATOMIC and LOCK binaries. `numa_api.c` is compiled separately for each mode; `wrappers.c` retains its existing LOCK-specific build. `neural_network.h`, function signatures, shared layout and global names are unchanged. The former top-level `ipc_lock.h` is now in `numa_utilities/`.

### Shared and private memory

The allocator reserves a canonical range beginning at `0x1000000000` with one 2 MiB stride per replica. Each slab stores dimensions, pointer tables, weights, biases and both Adam moments for weights and biases. For the MNIST shape, the exact aligned payload is 1,456,256 bytes per replica; the complete reservation is 2,097,152 bytes. Oversized models and ranges crossing the supported PES page-directory boundary are rejected.

All stored shared pointers are canonical. Before any switch, the parent sees replica 0 through those pointers; the allocator initializes that replica once and copies the payload into other slabs. Workers are assigned a replica by `rank % num_numa_nodes`, pinned and then activate its view. Each worker uses a private `NeuralNet` descriptor with shared parameter pointers and private heap allocations (`in`, `out`, `targets`, `delta`, `dw`, `db`). Evaluation similarly uses a master-private descriptor without modifying the shared descriptor. The master evaluates replica 0 after workers terminate. The correctness of global model reconciliation is a separate training investigation.

## 2. Prerequisites

Linux x86-64 with 4 KiB base pages, GCC, GNU Make, libm, pthreads and libnuma. On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential libnuma-dev numactl
# Only needed to compile the kernel modules:
sudo apt install linux-headers-$(uname -r)
```

Run all subsequent commands from `backpropagation-parallel/`.

### Dataset

For actual training, provide the full MNIST CSV files with header rows in this directory (60,000 training and 10,000 test rows). The loader reads both full datasets, even if a smaller training subset is requested. The tests use synthetic inputs or network dimensions only and do not need the CSV files.

```bash
ls -lh mnist_train.csv mnist_test.csv
# If using the repository's dataset archive, extract it first.
```

### Kernel module (PES)

Required when activating nonzero replica views, not for the ordinary single-replica UMA path or the userspace-only tests. Use an isolated experimental machine/VM and the kernel version supported by the module. Verify the installed syscall number matches `PES` in `numa_utilities/numa_view.c` (currently 156).

```bash
make modules-load
lsmod | grep -E 'the_pte_entry_switcher|the_usctm'
# When finished, with no active workers:
make modules-unload
```

## 3. Build targets

| Command | Output / purpose |
|---|---|
| `make` or `make std` | `nn_app_std` — sequential heap baseline, no wrapping or NUMA utilities |
| `make async` | `nn_app_numa_async` — asynchronous direct parameter updates (Hogwild-like) |
| `make atomic` | `nn_app_numa_atomic` — CAS-based atomic subtraction of parameter deltas |
| `make lock` | `nn_app_numa_lock` — synchronous mini-batch reduction with mutex and two barriers |
| `make tests` | Build all 13 test binaries; no execution |
| `make all-apps` | Build all four applications and all test binaries |
| `make clean-tests` | Remove test executables and test object files |
| `make clean-userspace` | Remove application, utility and test objects/executables; preserve metrics and kernel build trees |
| `make clean` | Clean userspace and kernel builds and remove `metrics_training.txt` |

The legacy selectors `make NUMA=1 MODE=ASYNC`, `MODE=ATOMIC` and `MODE=LOCK` remain available. The mode-specific training objects are `numa_api_async.o`, `numa_api_atomic.o`, `numa_api_lock.o`; all link the four common utility objects. Fault-injection flags remain restricted to their respective test targets.

```bash
make clean-userspace
make -j all-apps
```

## 4. Training

All four applications accept the same optional positional arguments:

```text
./<binary> [lr] [init_lr] [act] [loss] [opt] [samples] [batch_size] [epochs] [workers] [wct]
```

| Position | Argument | Default | Description |
|---|---|---|---|
| 1 | `lr` | `0.0001` | Learning rate for the first epoch |
| 2 | `init_lr` | `0.0001` | Base for subsequent exponential LR decay |
| 3 | `act` | `relu` | Hidden activation: `relu`, `tanh`, `sigmoid` |
| 4 | `loss` | `ce` | Cross entropy (`ce`) or half squared error (`mse`) |
| 5 | `opt` | `adam` | `adam` or `sgd` |
| 6 | `samples` | `10000` | Training samples per epoch, at most 60,000 |
| 7 | `batch_size` | `1` | Parallel gradient accumulation window; unused by STD |
| 8 | `epochs` | `5` | Epoch limit; zero selects the effective `INT_MAX` limit |
| 9 | `workers` | `1` | Worker processes; unused by STD |
| 10 | `wct` | `0` | Wall-clock limit in seconds; zero disables it |

The time limit is checked before starting each epoch, so a running epoch is not interrupted and may finish after the requested time. Use positive sample and batch sizes and a positive worker count. Avoid oversubscription. The current driver sets `NUMA_BATCH_SIZE` and `NUMA_WORKERS` from the positional arguments.

```bash
# Sequential and single-worker regression reference runs (same CLI settings).
./nn_app_std         0.0001 0.0001 relu ce adam 10000 1 5 1 0
./nn_app_numa_async  0.0001 0.0001 relu ce adam 10000 1 5 1 0
./nn_app_numa_atomic 0.0001 0.0001 relu ce adam 10000 1 5 1 0
./nn_app_numa_lock   0.0001 0.0001 relu ce adam 10000 1 5 1 0

# Example UMA run: four eligible CPUs, no physical NUMA speedup claim.
NUMA_AFFINITY_VERBOSE=1 ./nn_app_numa_atomic 0.002 0.002 relu ce adam 10000 32 5 4 0
# Example: time-limited run, checking the limit between epochs.
./nn_app_numa_atomic 0.002 0.002 relu ce adam 10000 32 0 4 20
```

Each application writes `metrics_training.txt`, replacing the previous file. Archive it after every run. The CSV schema is:

```csv
epoch,time_sec,train_loss,train_acc,test_loss,test_acc
```

`time_sec` is cumulative elapsed time measured from the start of training; accuracy is reported as a fraction. `results_baseline_training/` contains reference runs of the sequential and single-worker parallel configurations. Some historical CSVs have duplicate header rows; filter these when parsing. Use identical input data, CLI options and build settings for before/after regressions, and compare the numerical columns separately from timing. Existing baselines are similar but not identical across training strategies; this is not a claim of exact sequential equivalence.

## 5. Experimental topology assumptions

The current target is static Linux NUMA topology with dense node IDs starting at zero, memory-bearing nodes, full access to the selected worker CPUs and no oversubscription. The allocator binds before first-touch. In strict mode (`NUMA_STRICT_PLACEMENT=1`) memory policy/residency failures are fatal; default mode retains explicit warnings and logical emulation for UMA tests. `NUMA_AFFINITY_VERBOSE=1` prints selected worker CPUs. Affinity fallback is retained for emulation; strict memory mode does not enforce unique or local CPU assignments by itself. Reject fallback and repeated CPU assignments in real experiments. Control SMT if one worker per physical core is required.

```bash
numactl --hardware
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
getconf PAGESIZE
```

A UMA host normally uses one replica, and no PES switch is needed. Two or three logical replicas on UMA test virtual layout and switching, not physical locality. Real multi-node placement must be verified before and after the intended view switch in a separate hardware validation.

## 6. Regression suite

See [tests/README.md](tests/README.md) for all test targets, options, expected results and coverage limits. The following is the routine userspace regression gate:

```bash
unset NUMA_STRICT_PLACEMENT
make clean-userspace
make all-apps
make check-init check-footprint check-topology check-lifecycle
make check-placement
./tests/test_correctness
```

With the intended PES kernel module loaded, in the experimental VM:

```bash
NUMA_AFFINITY_VERBOSE=1 ./tests/test_pes 1 4
NUMA_AFFINITY_VERBOSE=1 ./tests/test_pes 2 4
make check-pointers
sudo dmesg | tail -100
```

The two-replica run is logical emulation on UMA and may reuse a CPU. `check-pointers` checks the complete canonical pointer graph and reads/writes all six numerical arrays after switching. These are isolated memory tests, not concurrent optimizer tests.

## 7. Current validation boundaries

The allocation investigations passed on a single-node VM, including controlled logical-replica PES access tests. Actual multi-node physical residency and residency after PMD switching require separate hardware validation.

Forward propagation, activation functions, loss computation and backward gradient computation have been independently validated using deterministic synthetic networks. The validation covers all supported activation/loss combinations, networks with up to two hidden layers, one-hot and normalized soft targets, private gradient accumulation and selected saturated-region numerical cases.

The standard backward implementation and all three compiled NUMA accumulation variants agree with an independent finite-difference reference. The STD sanitizer configuration also passes the numerical regression suite.

The current validation does not establish full sequential-to-parallel training equivalence.

Outstanding investigations include:

- Adam optimizer-step semantics and bias correction.
- Random-number generation and deterministic initialization.
- Single-worker end-to-end numerical equivalence.
- Mini-batch semantics and worker workload partitioning.
- Concurrent parameter reconciliation and Adam-state updates.
- Private allocation-failure handling and LOCK IPC sizing.
- Actual multi-node placement, PES TLB invalidation and page-table teardown correctness.
- Strict dedicated-core enforcement.
- Full synthetic-workload and MNIST training convergence and accuracy.

See [tests/README.md](tests/README.md) for numerical and allocation regression coverage, expected results and limitations.