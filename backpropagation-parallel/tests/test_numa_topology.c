/* Investigation 4: observe real worker affinity, no PES or dataset. */
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>
#include <sched.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <numaif.h>
#include <numa.h>
#include "neural_network.h"

/* These linker wrappers are present only in this test executable. */
static int inject_sparse;
static volatile int *injected_mbind;
extern int __real_numa_max_node(void);
extern int __real_numa_num_configured_nodes(void);
extern long __real_mbind(void *, unsigned long, int, const unsigned long *,
                         unsigned long, unsigned);
extern void bind_memory_to_numa_node(void *, size_t, int);

int __wrap_numa_max_node(void)
{
    return inject_sparse ? 2 : __real_numa_max_node();
}
int __wrap_numa_num_configured_nodes(void)
{
    return inject_sparse ? 2 : __real_numa_num_configured_nodes();
}
long __wrap_mbind(void *addr, unsigned long len, int mode,
                  const unsigned long *mask, unsigned long maxnode, unsigned flags)
{
    if (injected_mbind) {
        *injected_mbind = 1;
        errno = EPERM;
        return -1;
    }
    return __real_mbind(addr, len, mode, mask, maxnode, flags);
}

static int child_exit_is(pid_t pid, int expected)
{
    int status;
    pid_t rc;
    do { rc = waitpid(pid, &status, 0); } while (rc < 0 && errno == EINTR);
    return rc == pid && WIFEXITED(status) && WEXITSTATUS(status) == expected;
}

static int test_sparse(int strict)
{
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 1; }
    if (pid == 0) {
        if (setenv("NUMA_STRICT_PLACEMENT", strict ? "1" : "0", 1) != 0) _exit(2);
        inject_sparse = 1; num_numa_nodes = 1;
        detect_numa_topology();
        /* In strict mode, a successful return is itself a failure. */
        _exit(num_numa_nodes == 2 ? 0 : 2);
    }
    int ok = child_exit_is(pid, strict ? EXIT_FAILURE : 0);
    printf("%s synthetic sparse topology (%s)\n", ok ? "PASS" : "FAIL",
           strict ? "strict rejection" : "default continuation");
    return !ok;
}

static int test_mbind_failure(int node, int strict)
{
    volatile int *hit = mmap(NULL, sizeof(int), PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (hit == MAP_FAILED) { perror("mmap test flag"); return 1; }
    *hit = 0;
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); munmap((void *)hit, sizeof(int)); return 1; }
    if (pid == 0) {
        if (setenv("NUMA_STRICT_PLACEMENT", strict ? "1" : "0", 1) != 0) _exit(2);
        void *mem = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) _exit(2);
        injected_mbind = hit;
        bind_memory_to_numa_node(mem, PAGE_SIZE, node);
        munmap(mem, PAGE_SIZE);
        _exit(0);
    }
    int ok = child_exit_is(pid, strict ? EXIT_FAILURE : 0) && *hit == 1;
    munmap((void *)hit, sizeof(int));
    printf("%s injected mbind EPERM (%s)\n", ok ? "PASS" : "FAIL",
           strict ? "strict rejection" : "default continuation");
    return !ok;
}

static int run_case(const char *label, int rank, int node, int replicas,
                    int capacity, size_t bytes, const cpu_set_t *restricted,
                    int expected)
{
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 1; }
    if (pid == 0) {
        cpu_set_t *actual = CPU_ALLOC(capacity);
        if (!actual) _exit(1);
        if (sched_setaffinity(0, bytes, restricted) != 0) {
            perror("restrict child affinity"); _exit(1);
        }
        num_numa_nodes = replicas;
        pin_process_to_node(rank, node);
        CPU_ZERO_S(bytes, actual);
        int ok = sched_getaffinity(0, bytes, actual) == 0 &&
                 CPU_COUNT_S(bytes, actual) == 1 &&
                 CPU_ISSET_S(expected, bytes, actual);
        printf("%s %s: rank=%d replica count=%d target=N%d expected CPU=%d observed=",
               ok ? "PASS" : "FAIL", label, rank, replicas, node, expected);
        for (int c = 0; c < capacity; ++c)
            if (CPU_ISSET_S(c, bytes, actual)) printf("%d,", c);
        putchar('\n');
        CPU_FREE(actual);
        fflush(NULL);
        _exit(ok ? 0 : 1);
    }
    int status;
    pid_t rc;
    do { rc = waitpid(pid, &status, 0); } while (rc < 0 && errno == EINTR);
    return rc != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0;
}

int main(void)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (numa_available() < 0) {
        puts("SKIP: NUMA discovery unavailable; no topology validation"); return 77;
    }
    int configured = numa_num_configured_nodes(), max_node = numa_max_node();
    if (configured <= 0 || max_node < 0 || max_node >= INT_MAX / 4) {
        fprintf(stderr, "FAIL invalid reported topology\n"); return 1;
    }
    printf("configured nodes=%d max node ID=%d\n", configured, max_node);
    struct bitmask *node_cpus = numa_allocate_cpumask();
    if (!node_cpus || node_cpus->size == 0 || node_cpus->size > INT_MAX) return 1;
    int capacity = (int)node_cpus->size;
    size_t bytes = CPU_ALLOC_SIZE(capacity);
    cpu_set_t *allowed = CPU_ALLOC(capacity), *restricted = CPU_ALLOC(capacity);
    if (!allowed || !restricted) return 1;
    CPU_ZERO_S(bytes, allowed);
    if (sched_getaffinity(0, bytes, allowed) != 0) {
        perror("sched_getaffinity"); return 1;
    }
    int failures = 0, tested = 0, multi_cpu_cases = 0;
    failures += test_sparse(0);
    failures += test_sparse(1);
    int memory_node = -1;
    for (int node = 0; node <= max_node; ++node)
        if (numa_node_size64(node, NULL) > 0) { memory_node = node; break; }
    if (memory_node >= 0) {
        failures += test_mbind_failure(memory_node, 0);
        failures += test_mbind_failure(memory_node, 1);
    } else puts("SKIP: no node with memory for injected mbind test");
    int fallback_first = -1, fallback_second = -1;
    for (int c = 0; c < capacity; ++c) if (CPU_ISSET_S(c, bytes, allowed)) {
        fallback_first = fallback_second; fallback_second = c;
    }
    if (fallback_second < 0) return 1;
    if (fallback_first < 0) fallback_first = fallback_second;

    /* Verify every real node with eligible CPUs. Restrict each child to the
     * last two eligible IDs: the old implementation selects from ALL CPUs. */
    for (int node = 0; node <= max_node; ++node) {
        numa_bitmask_clearall(node_cpus);
        if (numa_node_to_cpus(node, node_cpus) != 0) continue;
        int first = -1, second = -1, count = 0;
        for (int c = 0; c < capacity; ++c) {
            if (CPU_ISSET_S(c, bytes, allowed) &&
                numa_bitmask_isbitset(node_cpus, (unsigned int)c)) {
                first = second; second = c; ++count;
            }
        }
        printf("node %d: allowed local CPU count=%d\n", node, count);
        if (!count) continue;
        ++tested;
        if (first < 0) first = second;
        if (count > 1) ++multi_cpu_cases;
        CPU_ZERO_S(bytes, restricted);
        CPU_SET_S(first, bytes, restricted); CPU_SET_S(second, bytes, restricted);
        int replicas = max_node + 1;
        failures += run_case("restricted first worker", node, node, replicas,
                             capacity, bytes, restricted, first);
        failures += run_case("restricted sibling worker", node + replicas, node, replicas,
                             capacity, bytes, restricted, second);
        failures += run_case("oversubscription wraps", node + 2 * replicas, node, replicas,
                             capacity, bytes, restricted, first);
        /* Different logical replica count deliberately exercises emulation. */
        int emulated = replicas + 1;
        if (emulated == configured) ++emulated;
        failures += run_case("logical replica stride", node + emulated, node, emulated,
                             capacity, bytes, restricted, second);
        /* Also test a real target with no eligible local CPU when possible. */
        for (int other = 0; other <= max_node; ++other) {
            if (other == node) continue;
            numa_bitmask_clearall(node_cpus);
            if (numa_node_to_cpus(other, node_cpus) != 0) continue;
            if (!numa_bitmask_isbitset(node_cpus, (unsigned int)first) &&
                !numa_bitmask_isbitset(node_cpus, (unsigned int)second)) {
                failures += run_case("CPU-restricted real node fallback", other, other, replicas,
                                     capacity, bytes, restricted, (first != second && other % 2) ? second : first);
                break;
            }
        }
    }
    CPU_ZERO_S(bytes, restricted);
    CPU_SET_S(fallback_first, bytes, restricted);
    CPU_SET_S(fallback_second, bytes, restricted);
    int absent = max_node + 1;
    failures += run_case("unavailable target fallback", absent, absent, absent + 1,
                         capacity, bytes, restricted,
                         (fallback_first != fallback_second && absent % 2) ? fallback_second : fallback_first);
    numa_bitmask_free(node_cpus); CPU_FREE(allowed); CPU_FREE(restricted);
    if (failures) { printf("FAIL: %d topology/affinity cases\n", failures); return 1; }
    if (memory_node < 0 || !tested || !multi_cpu_cases) {
        puts("INCONCLUSIVE: memory or >=2 eligible local CPUs unavailable; coverage incomplete"); return 77;
    }
    printf("PASS topology/affinity: %d CPU-accessible nodes, %d with >=2 eligible CPUs; no PES\n",
           tested, multi_cpu_cases);
    return 0;
}