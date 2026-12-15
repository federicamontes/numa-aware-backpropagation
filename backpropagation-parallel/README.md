# NUMA-Aware Parallel Neural Network Engine in C

In this project, the backpropagation algorithm in feedforward neural networks is implemented using standard C. A data structure to store and manipulate neural network weights is created. Algorithms are designed to perform forward propagation, back propagation, and update weights using Stochastic Gradient Descent (SGD) and Adam optimizers with mini-batching. The user can specify the number of hidden layers, number of neurons in each hidden layer, the loss function, the optimizer, and the activation function to be used. For demonstration, a neural network model is trained and tested on the MNIST dataset for handwritten digit recognition.

**Novel Contribution:** This repository introduces a high-performance **NUMA-aware parallelization engine**. Using a custom Linux Kernel Module (LKM), it performs zero-copy $O(1)$ Page Middle Directory (PMD) switching at 2 MiB PMD-aligned boundaries. This keeps working buffers process-private while allowing shared model parameters to be synchronized across multiple NUMA sockets. The parallelization is achieved transparently via GCC linker wrapping (`-Wl,--wrap`), requiring **zero modifications** to the standard serial machine learning logic.

Original sequential code adapted from: [https://github.com/sm823zw/Neural-Network-Backprop-using-C/tree/allocation_nn](https://github.com/sm823zw/Neural-Network-Backprop-using-C/tree/allocation_nn)

## Prerequisites

To build and run this project, you need a Linux environment with the following:

*   **Compiler:** `gcc` (GNU Compiler Collection)

*   **Math Library:** Standard C math library (`-lm` flag)

*   **NUMA Library:** `libnuma` for memory policies and hardware discovery (`-lnuma` flag)
    *   Install on Ubuntu/Debian: `sudo apt update && sudo apt install build-essential linux-headers-$(uname -r) libnuma-dev`

---

## Building the Project

### 1. Dataset Preparation
Ensure the MNIST datasets are present and uncompressed in the `backpropagation-parallel` directory:

```bash
ls -lh mnist_train.csv mnist_test.csv
# If zipped: unzip mnist_t.zip
```

### 2. Kernel Module Management (LKM)
**Compile and load the LKM into the kernel (prompts for sudo)**

```bash
make modules-load
```

**Verify the modules have been loaded successfully:**

```bash
lsmod | grep -E "the_pte_entry_switcher|the_usctm"
```

**Unload the LKM when finished:**

```bash
make modules-unload
```

### 3. Compiling the Application Binaries

Run the following commands from `backpropagation-parallel/`. The build system supports compiling the standard sequential baseline alongside three distinct parallel synchronization modes. Test sources, object files and executables are located in `tests/`.

| Make Command      | Generated Binary      | Description |
|---                |---                    |          ---|
| `make std`        | `nn_app_std`          | Standard CPU baseline (heap malloc, sequential, no wrappers). |
| `make async`      | `nn_app_numa_async`   | NUMA engine: asynchronous (Hogwild!-like) lock-free updates. |
| `make atomic`     | `nn_app_numa_atomic`  | NUMA engine: atomic FAD (Fetch-And-Add) CAS loop updates. |
| `make lock`       | `nn_app_numa_lock`    | NUMA engine: synchronous lock-based reduction (2-phase barriers). |
| `make tests` | All five test executables in `tests/` | Compiles the validation suite without executing it. |
| `make test_replica_init` | `tests/test_replica_init_async` | Compiles the replica initialization regression test (ASYNC). |
| `make test_pes` | `tests/test_pes` | Compiles the PMD switching and workspace isolation test. |
| `make test_correctness` | `tests/test_correctness` | Compiles the controlled numerical parity test. |
| `make check-init` | `tests/test_replica_init_{async,atomic,lock}` | Builds and runs the replica initialization checks in all three modes. |
| `make all-apps` | All application and test binaries | Compiles all binaries without running the tests. |
| `make clean-tests` | — | Removes test executables and test object files. |
| `make clean-userspace` | — | Removes userspace build artifacts; preserves kernel module build trees and `metrics_training.txt`. |
| `make clean` | — | Cleans userspace and kernel module build artifacts and removes `metrics_training.txt`. |

**Example build:**

```bash
make clean-userspace
make all-apps
```

## Running
All application binaries (`nn_app_std`, `nn_app_numa_async`, `nn_app_numa_atomic`, `nn_app_numa_lock`) share the exact same CLI positional arguments. 

**Format:**

```bash
./<binary> [lr] [init_lr] [act] [loss] [opt] [samples] [batch_size] [epochs] [workers]
```

**Positional Arguments:**

| Index | Parameter | Example Value | Description |
|---|---|---|---|
| `argv[1]` | Learning Rate (`lr`) | `0.0001` | Initial step size for gradient updates. |
| `argv[2]` | Decay Base LR (`init_lr`) | `0.0001` | Base learning rate for exponential decay. |
| `argv[3]` | Activation Function (`act`) | `relu` | Hidden layer activation function (`relu`, `tanh`, or `sigmoid`). |
| `argv[4]` | Loss Function (`loss`) | `ce` | Loss criterion (`ce` for Cross-Entropy, `mse` for Mean Squared Error). |
| `argv[5]` | Optimizer (`opt`) | `adam` | Optimization algorithm (`adam` or `sgd`). |
| `argv[6]` | Training Samples | `10000` | Number of training samples per epoch (up to 60,000). |
| `argv[7]` | Mini-Batch Size | `16` | Gradient accumulation window (*ignored by `nn_app_std`*). |
| `argv[8]` | Epochs | `5` | Max epochs to run (0 to rely purely on WCT time limit).. |
| `argv[9]` | Workers | `2` or `4` | Number of parallel worker processes (*ignored by `nn_app_std`*). |
| `argv[10]`| WCT | 20 | Wall-clock time limit in seconds (0.0 for no time limit).|


**Stopping Criterion Logic ("Whichever Comes First")**:

    If epochs > 0 and wct = 0, training stops after N epochs.

    If epochs = 0 and wct > 0, training runs continuously until the time limit elapses.

    If epochs > 0 and wct > 0, training stops when either the epoch limit OR the time limit is hit first.

**Example runs:**

**Sequential Baseline (5 epochs)**
`./nn_app_std 0.0001 0.0001 relu ce adam 10000 16 5 1`

**Parallel Version (Atomic, 4 Workers, Batch 32, 20s WCT)**
`./nn_app_numa_atomic 0.002 0.002 relu ce adam 10000 32 0 4 20`

**Parallel Version (Atomic, 4 Workers, Batch 32, 5 epochs OR 20s WCT)**
`./nn_app_numa_atomic 0.002 0.002 relu ce adam 10000 32 5 4 20`


## Output:
The program will print epoch-by-epoch metrics to the console and generate an output file named metrics_training.txt with the following CSV format:

*epoch,train_loss,train_acc,test_loss,test_acc*

## Testing & Validation Suite

The project includes three validation tests in `backpropagation-parallel/tests/`: replica initialization, controlled numerical parity, and PMD switching with process-private workspace isolation. All commands below are run from `backpropagation-parallel/`.

```bash
make tests
```

This builds all test executables without executing them. The initialization and numerical parity tests require neither the custom kernel module nor the MNIST dataset. The PMD switching test requires the PES kernel module to be loaded when testing noncanonical views.

### 1. Replica Initialization Regression Test (`test_replica_init.c`)

Before PMD switching, all shared internal pointers resolve to the canonical slab in the parent's address space. Calling `init_nn_shared()` on each replica descriptor would therefore repeatedly initialize slab 0. The corrected `setup_numa_model()` initializes slab 0 once and copies its payload into the remaining slabs, excluding the `NeuralNet` descriptor to preserve replica-specific canaries and metadata.

The regression test inspects each logical replica through the parent's unswitched mapping using slab-local offsets. It checks:

- Fixed canonical address, slab stride, mapping size and replica-specific canaries.
- Layer dimensions, canonical pointer values at every pointer-table level and memory span bounds.
- Finite and identical initialized weights, zero-initialized biases and Adam state, and zero reserved weight indices.

**Run the complete initialization suite:**

```bash
make check-init
```

This builds `tests/test_replica_init_async`, `tests/test_replica_init_atomic` and `tests/test_replica_init_lock`, then runs five checks for each executable (15 checks in total). The tests use two logical replicas and the small `[3, 5, 2]` and MNIST `[784, 64, 32, 10]` network architectures.

**Run individual checks (ASYNC example):**

```bash
make test_replica_init
./tests/test_replica_init_async --layout-only
./tests/test_replica_init_async --layout-only --mnist
./tests/test_replica_init_async --probe
./tests/test_replica_init_async
./tests/test_replica_init_async --mnist
```

`--layout-only` checks allocation before numerical initialization; `--probe` compares one active weight across replicas; the default mode checks all shared numerical arrays. `--mnist` selects the larger architecture without loading the dataset.

**Expected result:** All checks report `PASS` and exit with status 0. Before the initialization fix, the layout checks are expected to pass but the initialized weight comparisons fail. These tests validate logical replica contents for the tested architectures, not physical NUMA residency, arbitrary model sizes, PMD switching or concurrent update correctness.

### 2. Controlled Numerical Parity Test (`test_correctness.c`)

Compares a heap-allocated model and a NUMA-mapped model using identical manually initialized parameters and inputs. Both models use the same gradient accumulation and parameter update routines. The test checks shared/private memory separation, forward propagation, backpropagation deltas, accumulated gradients, one SGD update and 100 Adam updates.

```bash
make test_correctness
./tests/test_correctness
```

**Expected result:** All checks pass within an absolute tolerance of `1e-12`, with finite numerical values and exit status 0. The revised test reports `>>> FINAL RESULT: CONTROLLED NUMERICAL PARITY WITHIN TOLERANCE <<<` on success. This is a controlled numerical comparison, not a proof of bit-for-bit parity with the complete sequential training algorithm.

### 3. PMD Switching & Memory Isolation Test (`test_numa_nn.c` / `test_pes`)

Checks the custom `pes` syscall's view selection through replica-specific canaries and tests process-private activation isolation across workers.

**Usage:** `./tests/test_pes [num_numa_nodes] [num_workers]`

```bash
make test_pes
# With the intended PES kernel module loaded:
./tests/test_pes 2 4
```

The example launches four workers over two logical replicas. The revised test checks child termination status in addition to the canary, layer dimension and private activation checks.

**Expected result:** Each worker observes its expected canary and retains its own activation value. The suite reports `>>> SUITE RESULT: SUCCESS ... <<<` and exits with status 0. This test does not establish physical NUMA page residency.

The numerical parity and PMD switching executables are linked against the ASYNC implementation; only the replica initialization regression test is built and executed in all three synchronization configurations by `make check-init`.

## 📁 Directory Structure

```text
.
├── backpropagation-original/        # BASELINE: Standard sequential implementation (reference)
│   ├── neural_network.c             # Original ML logic 
│   ├── activation.h                 # Standard activation functions
│   ├── read_data.h                  # MNIST CSV loader
│   └── Makefile                     # Build script for baseline execution
│
├── backpropagation-parallel/        # NUMA-AWARE PARALLEL FRAMEWORK
│   ├── main.c                       # Application entry point (pure C, should be transparent)
│   ├── neural_network.c             # Standard ML logic (pure C, sequential baseline)
│   ├── numa_api.c                   # Memory allocation, NUMA-aware API, and synchronization logic
│   ├── wrappers.c                   # GCC linker-level wrappers for execution transparency
│   ├── ipc_lock.h                   # 128-byte padded shared memory structures (Barriers/Mutexes)
│   ├── activation.h                 # Shared math headers
│   ├── read_data.h                  # Shared data loading logic
│   ├── tests/                       # Validation sources and generated test artifacts
│   │   ├── test_replica_init.c       # Replica layout and initialization regression test
│   │   ├── test_numa_nn.c            # PMD switching and private workspace isolation
│   │   └── test_correctness.c        # Controlled numerical parity test
│   └── Makefile                     # Advanced build script for std/async/atomic/lock targets
│
├── pte-entry-switcher/              # KERNEL: LKM support infrastructure
│   ├── PTE-entry-switcher/          # Core module for dynamic Page Table manipulation
│   │   └── pte-entry-switcher.c     # Implementation of the custom PTE-switch syscall (156)
│   └── Linux-sys_call_table.../     # Kernel utility to locate the sys_call_table
│       ├── lib/                     # Support libraries for table discovery
│       └── usctm.c                  # System Call Table Modifier implementation
│
├── Project Report.pdf               # Comprehensive technical documentation
├── README.md                        # Project overview and architecture (This file)
└── TODO.txt                         # Development roadmap and pending tasks

```