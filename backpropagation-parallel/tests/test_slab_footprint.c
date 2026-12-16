/* Investigation 2: independent layout walk and one-PMD admission tests.
 * No PES, training, or dataset required. Expected bytes are for Linux LP64. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <sys/wait.h>
#include "neural_network.h"

extern NeuralNet *newNetSharedAlloc(int, int [], size_t);

static void check(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", why); exit(EXIT_FAILURE); }
}

/* Independent round-up (not the production alignment macro). */
static size_t round64(size_t n) { return ((n + 63) / 64) * 64; }

/* Walk the ACTUAL canonical pointer graph in allocation order. Before
 * dereferencing a table, require its expected offset and full span. */
static void *take(NeuralNet *base, int replica, const void *canonical,
                  size_t *cursor, size_t bytes) {
    check(*cursor <= PDE_ALIGN_SIZE && bytes <= PDE_ALIGN_SIZE - *cursor,
          "object exceeds slab boundary");
    check((uintptr_t)canonical == (uintptr_t)base + *cursor,
          "unexpected canonical pointer offset (gap, overlap or alias)");
    void *local = (char*)base + (size_t)replica * PDE_ALIGN_SIZE + *cursor;
    *cursor += bytes;
    return local;
}

static size_t measure(NeuralNet *base, int replica, int n, const int *shape) {
    NeuralNet *d = (NeuralNet*)((char*)base + (size_t)replica * PDE_ALIGN_SIZE);
    check(d->n_layers == n && d->magic_test_value == 100.0*(replica+1), "descriptor");
    size_t off = round64(sizeof(*d));
    int *dims = take(base, replica, d->n_neurons_per_layer, &off, (size_t)n*sizeof(int));
    for (int k=0; k<n; ++k) check(dims[k] == shape[k], "dimension table");
    off = round64(off);
    double ***m[3] = {d->w, d->momentum_w, d->momentum2_w};
    double **v[3] = {d->b, d->momentum_b, d->momentum2_b};
    double ***mt[3]; double **vt[3];
    for (int f=0; f<3; ++f)
        mt[f] = take(base, replica, m[f], &off, (size_t)(n-1)*sizeof(double**));
    for (int f=0; f<3; ++f)
        vt[f] = take(base, replica, v[f], &off, (size_t)(n-1)*sizeof(double*));
    off = round64(off);
    for (int k=0; k<n-1; ++k)
        for (int f=0; f<3; ++f)
            (void)take(base, replica, mt[f][k], &off, ((size_t)shape[k]+1)*sizeof(double*));
    off = round64(off);
    for (int k=0; k<n-1; ++k)
        for (int f=0; f<3; ++f)
            (void)take(base, replica, vt[f][k], &off, round64(((size_t)shape[k+1]+1)*sizeof(double)));
    for (int k=0; k<n-1; ++k) {
        double **rows[3];
        /* Row-table pointers have already been checked above. */
        for (int f=0; f<3; ++f)
            rows[f] = (double**)((char*)d + ((uintptr_t)mt[f][k] - (uintptr_t)base));
        for (int i=0; i<=shape[k]; ++i)
            for (int f=0; f<3; ++f)
                (void)take(base, replica, rows[f][i], &off, round64(((size_t)shape[k+1]+1)*sizeof(double)));
    }
    return off;
}

static int layout_case(const char *name, int n, int *shape, size_t expected) {
    num_numa_nodes = 2;
    size_t reported = calculate_shared_slab_size(n, shape);
    /* Only allocate known-safe shapes, even on the unfixed implementation. */
    NeuralNet *base = newNetSharedAlloc(n, shape, PDE_ALIGN_SIZE);
    check(base && (uintptr_t)base == base_address && base == global_mmap_start &&
          global_aligned_slab_size == PDE_ALIGN_SIZE &&
          global_mmap_total_size == 2*(size_t)PDE_ALIGN_SIZE, "mapping metadata");
    size_t a = measure(base, 0, n, shape), b = measure(base, 1, n, shape);
    check(a == expected && b == expected, "actual layout differs from reference fixture");
    int ok = reported == a;
    printf("%s %s: calculated=%zu measured=%zu,%zu expected=%zu\n",
           ok ? "PASS" : "FAIL", name, reported, a, b, expected);
    unmap_nn();
    check(global_mmap_start == NULL, "unmap failed");
    return ok;
}

/* A rejected request must exit normally with EXIT_FAILURE, NOT SIGSEGV,
 * and must not publish a mapping. The diagnostic is checked via a pipe. */
static void no_mapping_at_exit(void) {
    if (global_mmap_start != NULL) _Exit(97);
}

enum reject_case { OVER_SETUP, OVER_DIRECT, OVER_WRAP, ABOVE_SETUP,
                   WRONG_STRIDE, SHORT_STRIDE, BAD_COUNT, BAD_LAYERS,
                   NULL_SHAPE, ZERO_DIM, NEG_DIM, MAX_DIM, OVERFLOW };
static void rejected_call(enum reject_case kind) {
    int over[] = {1200,64}, above[] = {2130,32}, small[] = {3,5,2};
    int zero[] = {3,0}, neg[] = {-1,3}, max[] = {INT_MAX,3};
    int huge[] = {INT_MAX-1,INT_MAX-1};
    num_numa_nodes = 2;
    switch (kind) {
    case OVER_SETUP: (void)setup_numa_model(2,over); break;
    case OVER_DIRECT: (void)newNetSharedAlloc(2,over,PDE_ALIGN_SIZE); break;
    case OVER_WRAP: (void)newNet(2,over); break;
    case ABOVE_SETUP: (void)setup_numa_model(2,above); break;
    case WRONG_STRIDE: (void)newNetSharedAlloc(3,small,2*(size_t)PDE_ALIGN_SIZE); break;
    case SHORT_STRIDE: (void)newNetSharedAlloc(3,small,4096); break;
    case BAD_COUNT: num_numa_nodes=0; (void)newNetSharedAlloc(3,small,PDE_ALIGN_SIZE); break;
    case BAD_LAYERS: (void)setup_numa_model(1,small); break;
    case NULL_SHAPE: (void)setup_numa_model(2,NULL); break;
    case ZERO_DIM: (void)setup_numa_model(2,zero); break;
    case NEG_DIM: (void)setup_numa_model(2,neg); break;
    case MAX_DIM: (void)setup_numa_model(2,max); break;
    case OVERFLOW: (void)calculate_shared_slab_size(2,huge); break;
    }
    _Exit(98); /* returning normally is a failure of rejection */
}

static void expect_reject(const char *name, enum reject_case kind, const char *reason) {
    int fd[2]; check(pipe(fd)==0,"pipe"); fflush(NULL);
    pid_t pid=fork(); check(pid>=0,"fork");
    if (pid==0) {
        close(fd[0]);
        if (dup2(fd[1],STDERR_FILENO)<0) _Exit(99);
        close(fd[1]);
        if (atexit(no_mapping_at_exit)!=0) _Exit(99);
        rejected_call(kind);
    }
    close(fd[1]);
    char text[1024]; size_t used=0; char buf[256]; ssize_t got;
    for (;;) {
        got=read(fd[0],buf,sizeof(buf));
        if (got<0 && errno==EINTR) continue;
        if (got<=0) break;
        size_t copy=(size_t)got;
        if (copy>sizeof(text)-1-used) copy=sizeof(text)-1-used;
        memcpy(text+used,buf,copy); used+=copy;
    }
    close(fd[0]); text[used]='\0';
    int status; pid_t w;
    do {w=waitpid(pid,&status,0);} while(w<0 && errno==EINTR);
    if (w!=pid || !WIFEXITED(status) || WEXITSTATUS(status)!=EXIT_FAILURE || !strstr(text,reason)) {
        fprintf(stderr,"FAIL rejection %s: diagnostic=%s\n",name,text); exit(EXIT_FAILURE);
    }
    printf("PASS rejected %s: %s",name,text);
}

int main(int argc, char **argv) {
    int measure_only=argc==2 && !strcmp(argv[1],"--measure");
    check(argc==1 || measure_only,"usage: test_slab_footprint [--measure]");
    check(sizeof(NeuralNet)==120 && sizeof(void*)==8 && sizeof(int)==4 && sizeof(double)==8 && CACHELINE_SIZE==64 && PDE_ALIGN_SIZE==2097152,
          "fixtures require the project's 64-bit Linux ABI");
    int small[]={3,5,2}, mnist[]={784,64,32,10}, aligned[]={1,7}, unaligned[]={1,8};
    int exact[]={2129,32}, above[]={2130,32}, over[]={1200,64};
    int ok=1;
    ok &= layout_case("small",3,small,2880);
    ok &= layout_case("MNIST",4,mnist,1456256);
    ok &= layout_case("already aligned rows",2,aligned,896);
    ok &= layout_case("unaligned rows",2,unaligned,1472);
    ok &= layout_case("exactly one PMD",2,exact,2097152);
    size_t a=calculate_shared_slab_size(2,above), b=calculate_shared_slab_size(2,over);
    printf("%s above-boundary calculation: %zu expected=2098176\n",a==2098176?"PASS":"FAIL",a);
    printf("%s hidden oversized calculation: %zu expected=2106176\n",b==2106176?"PASS":"FAIL",b);
    ok &= a==2098176 && b==2106176;
    /* Never try an unsafe allocation with the original implementation. */
    if (!ok || measure_only) return ok?EXIT_SUCCESS:EXIT_FAILURE;
    num_numa_nodes=2;
    NeuralNet *nn=newNet(2,exact); /* exercise real linker wrapper */
    check(measure(nn,0,2,exact)==PDE_ALIGN_SIZE && measure(nn,1,2,exact)==PDE_ALIGN_SIZE,"wrapped exact-fit layout");
    check(nn->w[0][1][1]!=0.0,"exact-fit initialization");
    double *remote=(double*)((char*)nn+PDE_ALIGN_SIZE+((uintptr_t)&nn->w[0][1][1]-(uintptr_t)nn));
    check(*remote==nn->w[0][1][1],"exact-fit replica initialization");
    free_NN(nn); check(global_mmap_start==NULL,"wrapped unmap");
    expect_reject("oversized setup",OVER_SETUP,"exceeds supported limit");
    expect_reject("oversized direct allocator",OVER_DIRECT,"exceeds supported limit");
    expect_reject("oversized wrapper",OVER_WRAP,"exceeds supported limit");
    expect_reject("just above boundary",ABOVE_SETUP,"exceeds supported limit");
    expect_reject("4 MiB stride",WRONG_STRIDE,"stride must be exactly one PMD");
    expect_reject("4 KiB stride",SHORT_STRIDE,"stride must be exactly one PMD");
    expect_reject("zero replicas",BAD_COUNT,"invalid replica count");
    expect_reject("one layer",BAD_LAYERS,"invalid network shape");
    expect_reject("null shape",NULL_SHAPE,"invalid network shape");
    expect_reject("zero neurons",ZERO_DIM,"invalid neuron count");
    expect_reject("negative neurons",NEG_DIM,"invalid neuron count");
    expect_reject("INT_MAX neurons",MAX_DIM,"invalid neuron count");
    expect_reject("size_t overflow",OVERFLOW,"size arithmetic overflow");
    puts("PASS all footprint and boundary tests");
    return EXIT_SUCCESS;
}
