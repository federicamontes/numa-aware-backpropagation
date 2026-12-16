/* Investigation 3: observe actual slab residency, without PES or training. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <inttypes.h>
#include <unistd.h>
#include <numaif.h>
#include "neural_network.h"

#define SKIP 77
#define PAGES_PER_SLAB (PDE_ALIGN_SIZE / PAGE_SIZE)

static void show_proc(const char *path, uintptr_t base, size_t length)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return; }
    char *line = NULL;
    size_t cap = 0;
    printf("--- %s ---\n", path);
    while (getline(&line, &cap, f) >= 0) {
        uintptr_t start;
        if (sscanf(line, "%" SCNxPTR, &start) == 1 &&
            start >= base && start - base < length)
            fputs(line, stdout);
    }
    free(line);
    fclose(f);
}

static void show_allowed(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) { perror("/proc/self/status"); return; }
    char *line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, f) >= 0) {
        if (!strncmp(line, "Cpus_allowed_list:", 18) ||
            !strncmp(line, "Mems_allowed_list:", 18))
            fputs(line, stdout);
    }
    free(line);
    fclose(f);
}

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static int check_slab(char *slab, int node)
{
    void *pages[PAGES_PER_SLAB];
    int status[PAGES_PER_SLAB];
    for (size_t i = 0; i < PAGES_PER_SLAB; ++i) {
        pages[i] = slab + i * PAGE_SIZE;
        status[i] = INT_MIN;
    }
    /* NULL destination: query only, never migrate or fault missing pages. */
    long rc = move_pages(0, PAGES_PER_SLAB, pages, NULL, status, 0);
    if (rc != 0) {
        if (rc == -1) {
            int err = errno;
            fprintf(stderr, "slab %d: move_pages query failed: %s\n", node, strerror(err));
            return (err == EPERM || err == EACCES || err == ENOSYS) ? SKIP : 1;
        }
        fprintf(stderr, "slab %d: unexpected move_pages return %ld\n", node, rc);
        return 1;
    }

    size_t local = 0, remote = 0, unknown = 0;
    for (size_t i = 0; i < PAGES_PER_SLAB; ++i) {
        if (status[i] == node) ++local;
        else if (status[i] >= 0) {
            if (remote++ == 0)
                fprintf(stderr, "slab %d: first misplaced address %p (offset %#zx) on node %d\n",
                        node, pages[i], i * (size_t)PAGE_SIZE, status[i]);
        } else {
            if (unknown++ == 0)
                fprintf(stderr, "slab %d: first unverified address %p (offset %#zx), status=%d\n",
                        node, pages[i], i * (size_t)PAGE_SIZE, status[i]);
        }
    }
    printf("slab %d [%p, %p): target=N%d local=%zu/%d remote=%zu unknown=%zu\n",
           node, (void *)slab, (void *)(slab + PDE_ALIGN_SIZE), node,
           local, (int)PAGES_PER_SLAB, remote, unknown);
    qsort(status, PAGES_PER_SLAB, sizeof(status[0]), cmp_int);
    printf("  residency histogram:");
    for (size_t i = 0; i < PAGES_PER_SLAB;) {
        size_t j = i + 1;
        while (j < PAGES_PER_SLAB && status[j] == status[i]) ++j;
        if (status[i] >= 0) printf(" N%d=%zu", status[i], j - i);
        else printf(" status(%d)=%zu", status[i], j - i);
        i = j;
    }
    putchar('\n');
    return remote || unknown ? 1 : 0;
}

int main(int argc, char **argv)
{
    int replicas = 0, require_multi = 0, hold = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--require-multi")) require_multi = 1;
        else if (!strcmp(argv[i], "--hold")) hold = 1;
        else if (!strcmp(argv[i], "--replicas") && i + 1 < argc) {
            char *end;
            errno = 0;
            long n = strtol(argv[++i], &end, 10);
            if (errno || *end || n < 2 || n > INT_MAX) goto usage;
            replicas = (int)n;
        } else goto usage;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (sysconf(_SC_PAGESIZE) != PAGE_SIZE) {
        fprintf(stderr, "Unsupported base page size; expected %d bytes\n", PAGE_SIZE);
        return SKIP;
    }
    if (replicas) num_numa_nodes = replicas;
    detect_numa_topology();
    printf("PID=%ld, logical replicas=%d, base-page size=%d\n",
           (long)getpid(), num_numa_nodes, PAGE_SIZE);
    show_allowed();
    if (require_multi && num_numa_nodes < 2) {
        puts("SKIP: multiple logical replicas unavailable; no multi-node validation");
        return SKIP;
    }

    int shape[] = {784, 64, 32, 10};
    NeuralNet *base = setup_numa_model(4, shape);
    if (!base || (uintptr_t)base != (uintptr_t)base_address ||
        global_aligned_slab_size != PDE_ALIGN_SIZE || num_numa_nodes <= 0 ||
        (size_t)num_numa_nodes > SIZE_MAX / (size_t)PDE_ALIGN_SIZE ||
        global_mmap_total_size != (size_t)num_numa_nodes * PDE_ALIGN_SIZE) {
        fprintf(stderr, "FAIL: invalid mapping metadata\n");
        if (base) unmap_nn();
        return 1;
    }
    int result = 0;
    for (int s = 0; s < num_numa_nodes; ++s) {
        int rc = check_slab((char *)base + (size_t)s * PDE_ALIGN_SIZE, s);
        if (rc == 1) result = 1;
        else if (rc == SKIP && result == 0) result = SKIP;
    }
    /* Supporting evidence only; do not treat VMA policy as page residency. */
    show_proc("/proc/self/maps", (uintptr_t)base, global_mmap_total_size);
    show_proc("/proc/self/numa_maps", (uintptr_t)base, global_mmap_total_size);
    if (hold) {
        printf("Inspect /proc/%ld/numa_maps and /proc/%ld/maps, then press Enter.\n",
               (long)getpid(), (long)getpid());
        (void)getchar();
    }
    if (result == 0)
        printf("PASS: all addresses reside on their intended NUMA nodes (%s snapshot)\n",
               num_numa_nodes > 1 ? "multi-node" : "single-node only");
    else if (result == SKIP)
        puts("INCONCLUSIVE: residency query unavailable; inspect numa_maps, no per-page PASS");
    else puts("FAIL: at least one requested slab has misplaced or unverified pages");
    unmap_nn();
    return result;
usage:
    fprintf(stderr, "Usage: %s [--replicas N (N>=2)] [--require-multi] [--hold]\n", argv[0]);
    return 2;
}