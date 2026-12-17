# NUMA allocation and training regression suite

Run commands from `backpropagation-parallel/`. Tests are compiled from the sources in `tests/`, against the actual NUMA utilities and training objects. No test needs MNIST CSV files. Only tests selecting a nonzero replica via the custom PES syscall require the loaded kernel module.

## 1. Build and routine regression

```bash
unset NUMA_STRICT_PLACEMENT
make clean-userspace
make tests
make check-init
make check-footprint
make check-topology
make check-lifecycle
make check-placement
./tests/test_correctness
```

Do not export strict placement globally when running logical-replica tests on UMA. `make check-placement` enables strict mode for its own command. `make all-apps` builds the same tests plus all four applications. `make clean-tests` removes generated test objects/executables; `make clean-userspace` also removes the utility and training build artifacts.

| Source | Build target | Run target / binary | Modes |
|---|---|---|---|
| `test_replica_init.c` | `make test_replica_init` | `make check-init` | ASYNC, ATOMIC, LOCK |
| `test_slab_footprint.c` | `make test_slab_footprint` | `make check-footprint` | ASYNC, ATOMIC, LOCK |
| `test_numa_placement.c` | `make test_numa_placement` | `make check-placement` | ASYNC |
| `test_numa_topology.c` | `make test_numa_topology` | `make check-topology` | ASYNC |
| `test_memory_lifecycle.c` | `make test_memory_lifecycle` | `make check-lifecycle`; optional `make check-pointers` | All three for lifecycle; ASYNC for `--pes` |
| `test_numa_nn.c` | `make test_pes` | `./tests/test_pes [replicas] [workers]` | ASYNC |
| `test_correctness.c` | `make test_correctness` | `./tests/test_correctness` | ASYNC |

The individual build shortcuts for replica initialization, footprint and lifecycle build the ASYNC variant. Their `check-*` targets build and execute all three variants. Topology tests link test-only wrappers for `mbind`, `numa_max_node`, `numa_num_configured_nodes`; lifecycle tests inject `munmap` failures via a test-only wrapper. Normal application binaries do not include these injection wrappers.

## 2. Replica initialization

```bash
make check-init
```

Five runs per mode (15 total) cover the small `[3,5,2]` model and MNIST shape `[784,64,32,10]` with two logical replicas:

```bash
make test_replica_init
./tests/test_replica_init_async --layout-only
./tests/test_replica_init_async --layout-only --mnist
./tests/test_replica_init_async --probe
./tests/test_replica_init_async
./tests/test_replica_init_async --mnist
```

`--layout-only` directly inspects allocation before initialization; `--probe` compares an active weight; default mode compares all six numerical arrays. The parent translates canonical pointers to each slab at every pointer-table level. Checks cover canonical base/stride, canaries, dimensions, pointer equality and span bounds, finite and identical weights, zero reserved indices, biases and Adam moments. Expected: all tests pass, with 25 and 52,544 nonzero active weights for the small and MNIST models respectively. No PES or physical residency claim.

## 3. Footprint and boundaries

```bash
make check-footprint
# ASYNC-only measurement without fatal-case subprocesses:
make test_slab_footprint
./tests/test_slab_footprint_async --measure
```

The independent layout walk measures all pointer tables and aligned spans. Fixed fixtures check small, MNIST, aligned and unaligned rows and an exact one-PMD model. Examples: MNIST 1,456,256 bytes; exact boundary 2,097,152 bytes; first above-boundary fixture 2,098,176 bytes. Negative cases reject oversize via setup, direct allocation and wrapping, wrong strides, zero replicas, invalid dimensions and size arithmetic overflow. Expected: exact calculated/measured agreement and intentional rejection in each mode; no invalid memory access is accepted as a passing rejection.

## 4. Physical placement

```bash
make test_numa_placement
./tests/test_numa_placement
make check-placement
```

The test uses `move_pages()` in query mode to check every 4 KiB address within each 2 MiB slab. It prints per-node residency counts, `/proc/self/maps` and `/proc/self/numa_maps`. A successful strict allocation additionally performs a residency check before returning. On UMA, normal output includes `local=512/512 remote=0 unknown=0` on node 0. `/proc/self/numa_maps` is supporting evidence, not a replacement for per-address residency queries.

On a single-node VM, the following are intentionally negative tests:

```bash
./tests/test_numa_placement --replicas 2
NUMA_STRICT_PLACEMENT=1 ./tests/test_numa_placement --replicas 2
```

The first permits logical allocation but reports the second replica misplaced; the second rejects the unavailable target. Neither should be interpreted as a regression on UMA. `--hold` pauses before teardown for manual inspection. Direct test execution may return 77 when the required multi-replica topology or residency-query permission is unavailable; strict allocation failures instead terminate with failure.

On a real multi-node machine with dense accessible node IDs:

```bash
numactl --hardware
make check-placement PLACEMENT_ARGS=--require-multi
numactl --cpunodebind=0 env NUMA_STRICT_PLACEMENT=1 ./tests/test_numa_placement --require-multi
```

The CPU-restricted run deliberately tests whether memory placement is independent of the allocating CPU. All intended memory nodes must remain allowed. These checks are initial residency snapshots, not proof of residency throughout training or after PMD switching. Physical multi-node validation is still pending.

## 5. Topology and CPU affinity

```bash
make check-topology
```

Tests synthetic sparse node IDs, injected `mbind` failures, default continuation versus strict rejection, inherited CPU masks, per-replica worker indexing and unavailable-target fallback. Actual affinity is checked in child processes. Modulo wrap under exhausted CPU capacity is explicitly tested as current behavior, not an accepted experimental policy. Real runs must avoid oversubscription and fallback CPUs; one worker per logical CPU does not necessarily mean one per physical core (SMT).

## 6. Memory lifecycle and private evaluation

```bash
make check-lifecycle
# Optional individual ASYNC cases:
make test_memory_lifecycle
./tests/test_memory_lifecycle_async --raw
./tests/test_memory_lifecycle_async --master
./tests/test_memory_lifecycle_async --invalid
./tests/test_memory_lifecycle_async --local-view
```

- Raw lifecycle: six repeated allocation lifetimes with alternating logical replica counts, `mincore()` checks for absent former mappings, exact canonical address reuse, zeroed metadata, fresh contents and child-only unmap isolation.
- Master evaluation: synthetic data; repeated metrics match and shared bytes remain unchanged; both teardown paths are reusable.
- Invalid cases: malformed views, duplicate live allocation, injected unmap failure, fixed-address collision and PES directory boundary rejection.
- Local view: complete shared pointer graph, all six numerical arrays, replica-specific write visibility and isolation from other replicas, parent view preservation and teardown, without PES switching.

Expected: all cases pass in ASYNC, ATOMIC and LOCK. Deliberate fatal diagnostics are expected. Successful `munmap` and `mincore` checks establish virtual mapping removal, not proof of physical-frame reclamation or absence of kernel leaks.

## 7. PES integration and canonical parameter access

Only execute nonzero-view tests in an experimental VM or machine with the intended module loaded. Verify that the syscall number matches the userspace `PES` definition. The existing kernel TLB warning is an outstanding issue; do not use these results as proof of general kernel correctness.

```bash
make test_pes
NUMA_AFFINITY_VERBOSE=1 ./tests/test_pes 1 4
# With the matching PES kernel module loaded:
NUMA_AFFINITY_VERBOSE=1 ./tests/test_pes 2 4
make check-pointers
sudo dmesg | tail -100
```

`test_pes` (`test_numa_nn.c`) checks worker termination, canaries, layer dimension and private activation values. The one-replica case does not switch PMDs. The two-logical-replica case on UMA is useful for switching but may reuse CPUs and is not a locality benchmark.

`make check-pointers` runs `./tests/test_memory_lifecycle_async --pes`. Children select replicas in order 1, 0, 1, verify canonical pointer values, read/write 160,926 stored weights, biases and Adam-state scalars each, and terminate sequentially. The parent checks destination replica values, non-target isolation, its unchanged address view and mapping teardown. The expected summary is `PASS PES switched views: pointer graph, all six arrays, write visibility/isolation, parent unchanged, teardown`. This tests serialized access and visibility rather than concurrent gradient updates.

## 8. Controlled numerical parity

```bash
make test_correctness
./tests/test_correctness
```

The test creates a heap and a NUMA-mapped model, overwrites both with identical parameter fixtures, and uses the same gradient/update routines. It compares forward propagation, backpropagation deltas, gradients, one SGD update and 100 Adam steps with tolerance `1e-12` and finite-value checks. Expected: `CONTROLLED NUMERICAL PARITY WITHIN TOLERANCE`. It does not compare the complete original serial algorithm against concurrent parallel training, prove Adam-state synchronization, or measure end-to-end MNIST accuracy.

For training regressions, compare identical before/after revisions with the same worker count, dataset, seed, optimizer and batch size, using numerical CSV columns rather than execution time. See [the parallel engine README](../README.md) for the application commands and stored baselines.

## 9. Interpreting results

A suite exits zero on success, nonzero on failure (including deliberate negative scenarios when invoked directly), and may use 77 for a skipped/inconclusive placement query. Warnings about missing nodes 1/2 in logical emulation and injected failures are expected; unexpected segmentation faults, failed pointer comparisons, residency mismatches for actual target nodes, hangs or kernel warnings must be investigated. Check the final PASS summaries and exit status, not merely log text.

The allocation suite has been validated on a single-node VM; actual multi-node hardware, PES TLB/teardown correctness, LOCK IPC sizing, strict worker assignment and concurrent training correctness remain separate investigations. See [current project overview](../../README.md).

## 10. Independent numerical validation

The numerical regression suite complements the allocation and memory-representation tests by comparing the production neural network routines against independent mathematical references.

| Source | Purpose |
|---|---|
| `test_numerical_audit.c` | Analytical fixtures for activation derivatives, cross-entropy, optimizer behavior and numerical defects |
| `test_forward_loss.c` | Independent validation of forward propagation, activation functions, loss computation and evaluation metrics |
| `test_gradient_check.c` | Central finite-difference gradient checking, gradient accumulation and saturated-region numerical stability |

### 10.1 Forward propagation and loss

The forward/loss regression covers asymmetric network dimensions, weight orientation, bias indexing, all supported activation/loss combinations, softmax normalization and translation invariance, extreme logits, probability underflow, normalized soft targets and evaluation bounds.

The STD, ASYNC, ATOMIC and LOCK variants have been validated on deterministic synthetic fixtures. The wrapped NUMA training tests use one replica, one worker and batch size one, without nontrivial PES switching.

Expected result:

`03.2 mismatches: 0`

### 10.2 Backpropagation and numerical gradient checking

The gradient regression covers three network architectures:

- `[2,3]`
- `[2,3,2]`
- `[3,4,3,2]`

Every architecture is tested with sigmoid, tanh and ReLU hidden activations, combined with categorical cross-entropy and half-squared-error loss.

The test evaluates all active parameters using two deterministic samples per configuration. An independent scalar implementation using `long double` provides the finite-difference reference.

STD gradients are recovered from actual SGD parameter updates. NUMA gradients are obtained directly from the production private gradient accumulators.

The NUMA configurations additionally verify gradient accumulation, preservation of model parameters and optimizer states, and exclusion of inactive array entries.

| Comparison | Checks per variant | Observed maximum absolute error |
|---|---:|---:|
| Production vs independent finite differences | 780 | 1.874e-11 |
| STD gradients vs independent reference | 780 | 1.695e-12 |
| NUMA gradients vs independent reference | 780 | 1.695e-12 |
| NUMA accumulated gradient sums | 780 | Within tolerance |

Expected result:

`03.3 core mismatches: 0`

### 10.3 Saturated-region numerical stability

The `--saturation` option of `test_gradient_check.c` verifies:

- Sigmoid derivative symmetry and preservation of small derivatives.
- Tanh derivatives at large-magnitude pre-activations.
- Cross-entropy error signals for highly confident predictions.
- Dominant-class cancellation avoidance.
- One-hot and normalized soft targets.
- Preservation of small gradients in NUMA weight and bias accumulators.

Expected result:

`Saturation mismatches: 0`

All four compiled modes and the STD AddressSanitizer/UndefinedBehaviorSanitizer configuration passed the applicable gradient and saturation regressions.

### 10.4 Validation boundaries

These tests establish forward propagation, loss and backward gradient correctness within the tested numerical domain.

They do not establish correctness of concurrent parameter updates, concurrent Adam moment updates, optimizer-step scheduling, global mini-batch semantics, multi-node reconciliation or full MNIST training convergence.

The numerical audit currently retains two expected failures associated with the use of epoch numbers instead of optimizer update numbers for Adam bias correction.

The RNG signed-integer-overflow defect also remains outstanding and is intentionally excluded from the deterministic numerical fixtures.

Finite-precision limitations remain for sufficiently saturated activations and parameter updates smaller than the representable spacing of a parameter.