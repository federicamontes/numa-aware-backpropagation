/* Investigation 5: allocation lifecycle and opt-in real PES integration.
 * No dataset required. --pes must be run only with the project's LKM loaded. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <math.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include "neural_network.h"

extern NeuralNet *newNetSharedAlloc(int, int [], size_t);
extern int __real_munmap(void *, size_t);
static int inject_unmap_failure;
int __wrap_munmap(void *p, size_t n) {
    if (inject_unmap_failure && p == global_mmap_start) {
        errno = EINVAL;
        return -1;
    }
    return __real_munmap(p, n);
}

static void check(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", why); exit(EXIT_FAILURE); }
}
static void no_mapping(uintptr_t base, size_t bytes) {
    unsigned char v;
    for (size_t i = 0; i < bytes; i += PAGE_SIZE) {
        errno = 0;
        check(mincore((void *)(base+i), PAGE_SIZE, &v) == -1 && errno == ENOMEM,
              "page still mapped after teardown (or mincore failed unexpectedly)");
    }
}
static void empty_metadata(void) {
    check(!global_mmap_start && !global_mmap_total_size && !global_aligned_slab_size,
          "allocation metadata not reset");
}
static void mapped(uintptr_t base, size_t bytes) {
    unsigned char v;
    for (size_t i = 0; i < bytes; i += PAGE_SIZE)
        check(mincore((void *)(base+i), PAGE_SIZE, &v) == 0, "expected live mapped page");
}
static void join(pid_t child, int expected, const char *name) {
    int status; pid_t r;
    check(child > 0, "fork failed");
    do { r = waitpid(child, &status, 0); } while (r < 0 && errno == EINTR);
    check(r == child, "waitpid failed");
    if (WIFSIGNALED(status)) fprintf(stderr, "%s: child signal %d\n", name, WTERMSIG(status));
    check(WIFEXITED(status) && WEXITSTATUS(status) == expected, name);
}
static void raw_lifecycle(void) {
    int shape[] = {3,5,2};
    unmap_nn(); empty_metadata();
    for (int cycle = 0; cycle < 6; ++cycle) {
        num_numa_nodes = 2 + cycle % 2;
        NeuralNet *nn = setup_numa_model(3, shape);
        uintptr_t addr = (uintptr_t)nn;
        size_t bytes = global_mmap_total_size;
        check(addr == base_address && bytes == (size_t)num_numa_nodes*PDE_ALIGN_SIZE,
              "unexpected raw mapping");
        mapped(addr, bytes);
        for (int s = 0; s < num_numa_nodes; ++s) {
            char *slab = (char *)nn + (size_t)s*PDE_ALIGN_SIZE;
            check(slab[PDE_ALIGN_SIZE-1] == 0, "stale slab tail on reallocation");
            check(((NeuralNet *)slab)->magic_test_value == 100.0*(s+1), "stale canary");
            slab[PDE_ALIGN_SIZE-1] = 42;
        }
        if (cycle == 0) {
            fflush(NULL); pid_t child = fork();
            if (child == 0) { unmap_nn(); empty_metadata(); no_mapping(addr, bytes); _exit(0); }
            join(child, 0, "child-only teardown");
            mapped(addr, bytes);
            check(nn->magic_test_value == 100, "child unmap changed parent mapping");
        }
        unmap_nn(); no_mapping(addr, bytes); empty_metadata();
        unmap_nn(); empty_metadata();
        /* Independently reserve the entire former range without replacing anything. */
        void *q = mmap((void *)addr, bytes, PROT_READ|PROT_WRITE,
                       MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE, -1, 0);
        check(q == (void *)addr, "canonical range not reusable");
        check(munmap(q, bytes) == 0, "release reuse probe");
        no_mapping(addr, bytes);
    }
    puts("PASS repeated raw allocation/teardown, child-only unmap, zero metadata, exact range reuse");
}

static void master_lifecycle(void) {
    /* model_test prints ten logits, so use ten output classes. */
    int shape[] = {3,5,10};
    double x[] = {0.1,0.2,0.3}, y[10] = {1};
    double **X = malloc(N_TEST_SAMPLES*sizeof(*X)), **Y = malloc(N_TEST_SAMPLES*sizeof(*Y));
    double *labels = calloc(N_TEST_SAMPLES,sizeof(*labels));
    check(X && Y && labels, "fixture allocation");
    for (int i = 0; i < N_TEST_SAMPLES; ++i) { X[i]=x; Y[i]=y; }
    double reference[2] = {0};
    for (int cycle = 0; cycle < 3; ++cycle) {
        num_numa_nodes = 2;
        NeuralNet *nn = newNet(3, shape);
        init_nn(nn);
        uintptr_t addr = (uintptr_t)nn; size_t bytes = global_mmap_total_size;
        unsigned char *snapshot = malloc(bytes);
        check(snapshot != NULL, "snapshot allocation");
        memcpy(snapshot, nn, bytes);
        for (int i = 0; i < 2; ++i) {
            double *metrics = model_test(nn, X, Y, labels, "relu", "ce");
            check(metrics && isfinite(metrics[0]) && isfinite(metrics[1]), "nonfinite evaluation");
            if (cycle == 0 && i == 0) { reference[0]=metrics[0]; reference[1]=metrics[1]; }
            else check(metrics[0]==reference[0] && metrics[1]==reference[1], "evaluation changed between lifetimes");
            check(memcmp(snapshot, nn, bytes) == 0, "evaluation modified shared bytes (private pointers or parameters)");
        }
        free(snapshot);
        if (cycle == 1) unmap_nn(); else free_NN(nn); /* Both teardown entry points. */
        no_mapping(addr, bytes); empty_metadata();
    }
    free(X); free(Y); free(labels);
    puts("PASS wrapped evaluation: shared bytes unchanged, repeated metrics identical, both teardown paths reusable");
}

static uintptr_t fail_base;
static size_t fail_size, fail_stride;
static void verify_failure_metadata(void) {
    /* atexit runs after the intentional munmap failure, before kernel teardown. */
    unsigned char v;
    if ((uintptr_t)global_mmap_start != fail_base || global_mmap_total_size != fail_size ||
        global_aligned_slab_size != fail_stride ||
        mincore((void *)fail_base, PAGE_SIZE, &v) != 0) _Exit(3);
}
static void invalid_lifecycle(void) {
    int shape[] = {3,5,2};
    num_numa_nodes = 2;
    NeuralNet *nn = setup_numa_model(3, shape);
    uintptr_t addr = (uintptr_t)nn; size_t bytes = global_mmap_total_size;
    /* Invalid requests must return before touching pages or invoking PES. */
    check(activate_numa_view(-1, nn, PDE_ALIGN_SIZE) < 0, "negative replica accepted");
    check(activate_numa_view(2, nn, PDE_ALIGN_SIZE) < 0, "out-of-range replica accepted");
    check(activate_numa_view(0, nn, 0) < 0, "zero stride accepted");
    check(activate_numa_view(0, nn, PAGE_SIZE) < 0, "wrong stride accepted");
    check(activate_numa_view(0, (char *)nn+PDE_ALIGN_SIZE, PDE_ALIGN_SIZE) < 0, "wrong base accepted");
    check(activate_numa_view(0, nn, PDE_ALIGN_SIZE) == 0, "valid canonical view rejected");
    fflush(NULL); pid_t child = fork();
    if (child == 0) { (void)newNetSharedAlloc(3, shape, PDE_ALIGN_SIZE); _exit(0); }
    join(child, EXIT_FAILURE, "second live allocation must fail normally");
    check(nn->magic_test_value == 100, "duplicate allocation changed model");
    fflush(NULL); child = fork();
    if (child == 0) {
        fail_base=addr; fail_size=bytes; fail_stride=global_aligned_slab_size;
        check(atexit(verify_failure_metadata)==0,"atexit");
        inject_unmap_failure=1; unmap_nn(); _exit(0);
    }
    join(child, EXIT_FAILURE, "injected munmap failure must be fatal and preserve mapping metadata");
    mapped(addr, bytes);
    unmap_nn(); empty_metadata(); no_mapping(addr, bytes);
    void *occupied=mmap((void *)addr, bytes, PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE,-1,0);
    check(occupied==(void *)addr,"collision fixture");
    *(volatile unsigned char *)occupied=0x5a;
    fflush(NULL); child=fork();
    if(child==0){ (void)newNetSharedAlloc(3,shape,PDE_ALIGN_SIZE); _exit(0); }
    join(child,EXIT_FAILURE,"fixed-address collision must fail normally");
    check(*(volatile unsigned char *)occupied==0x5a,"collision changed existing mapping");
    check(munmap(occupied,bytes)==0,"collision fixture cleanup");
    fflush(NULL); child=fork();
    if(child==0){ num_numa_nodes=513; (void)newNetSharedAlloc(3,shape,PDE_ALIGN_SIZE); _exit(0); }
    join(child,EXIT_FAILURE,"PES directory crossing must fail before allocation");
    empty_metadata(); no_mapping(addr, bytes);
    puts("PASS invalid views, duplicate allocation, injected unmap failure, address collision, directory bound");
}

/* Distinct exact-valued markers for EVERY stored scalar. A child dereferences
 * ordinary canonical pointers; only the unswitched parent translates offsets. */
static double marker(int logical, int gen, size_t index) {
    return 1000000.0*(logical+1)+200000.0*gen+(double)index;
}
static void scalar(NeuralNet *base, double *p, int mapped_slot, int logical,
                   int gen, int next, size_t *index) {
    uintptr_t a=(uintptr_t)p, b=(uintptr_t)base;
    check(a>=b && a-b<=PDE_ALIGN_SIZE-sizeof(double),"noncanonical scalar pointer");
    double *q=mapped_slot==0 ? p : (double *)((char *)base+(size_t)mapped_slot*PDE_ALIGN_SIZE+(a-b));
    size_t i=(*index)++;
    if(gen>=0) check(*q==marker(logical,gen,i),"incorrect replica scalar or cross-replica modification");
    if(next>=0) *q=marker(logical,next,i);
}
static size_t walk(NeuralNet *base,int mapped_slot,int logical,int gen,int next) {
    double ***m[]={base->w,base->momentum_w,base->momentum2_w};
    double **v[]={base->b,base->momentum_b,base->momentum2_b};
    size_t n=0;
    for(int f=0;f<3;++f) for(int k=0;k<base->n_layers-1;++k){
        int ni=base->n_neurons_per_layer[k]+1,no=base->n_neurons_per_layer[k+1]+1;
        for(int j=0;j<no;++j) scalar(base,&v[f][k][j],mapped_slot,logical,gen,next,&n);
        for(int i=0;i<ni;++i) for(int j=0;j<no;++j)
            scalar(base,&m[f][k][i][j],mapped_slot,logical,gen,next,&n);
    }
    return n;
}
static void view_test(int pes) {
    if(pes) check(access("/sys/module/the_pte_entry_switcher",F_OK)==0,
                  "PES module not visible; load project LKM before --pes");
    int shape[]={784,64,32,10}; num_numa_nodes=2;
    NeuralNet *nn=setup_numa_model(4,shape);
    uintptr_t addr=(uintptr_t)nn; size_t bytes=global_mmap_total_size;
    /* Current layout places all metadata/pointer tables before first bias. */
    size_t prefix=(uintptr_t)nn->b[0]-addr;
    check(prefix>sizeof(NeuralNet) && prefix<PDE_ALIGN_SIZE,"invalid metadata prefix");
    unsigned char *snapshot=malloc(prefix);
    check(snapshot!=NULL,"metadata snapshot"); memcpy(snapshot,nn,prefix);
    int generations[2]={0,0};
    size_t n=walk(nn,0,0,-1,0); check(walk(nn,1,1,-1,0)==n,"scalar count");
    int order[]={1,0,1};
    for(int step=0;step<(pes?3:1);++step){
        int r=pes?order[step]:0;
        fflush(NULL); pid_t child=fork();
        if(child==0){
            pin_process_to_node(r,r);
            check(activate_numa_view(r,nn,PDE_ALIGN_SIZE)==0,"view activation");
            check(nn->magic_test_value==100.0*(r+1),"wrong canonical canary");
            check(memcmp((char *)nn+sizeof(double),snapshot+sizeof(double),prefix-sizeof(double))==0,
                  "canonical metadata/pointer graph changed after activation");
            check(walk(nn,0,r,generations[r],generations[r]+1)==n,"child scalar count");
            fprintf(stderr,"PASS child replica %d: %zu canonical scalar reads/writes\n",r,n);
            _exit(0); /* same swapped-view teardown via process exit as workers */
        }
        join(child,0,"canonical child view"); ++generations[r];
        check(nn->magic_test_value==100.0,"parent canonical view changed");
        check(memcmp(nn,snapshot,prefix)==0,"parent canonical pointer graph changed");
        for(int s=0;s<2;++s){
            const char *slab=(const char *)nn+(size_t)s*PDE_ALIGN_SIZE;
            check(((const NeuralNet *)slab)->magic_test_value==100.0*(s+1),"parent replica canary changed");
            check(memcmp(slab+sizeof(double),snapshot+sizeof(double),prefix-sizeof(double))==0,"replica pointer graph changed");
            check(walk(nn,s,s,generations[s],-1)==n,"parent scalar count");
        }
    }
    free(snapshot); unmap_nn(); empty_metadata(); no_mapping(addr,bytes);
    printf("PASS %s: pointer graph, all six arrays, write visibility/isolation, parent unchanged, teardown\n",pes?"PES switched views":"unswitched child view");
}

int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc==1){raw_lifecycle();master_lifecycle();invalid_lifecycle();view_test(0);}
    else if(argc==2 && !strcmp(argv[1],"--raw"))raw_lifecycle();
    else if(argc==2 && !strcmp(argv[1],"--master"))master_lifecycle();
    else if(argc==2 && !strcmp(argv[1],"--invalid"))invalid_lifecycle();
    else if(argc==2 && !strcmp(argv[1],"--local-view"))view_test(0);
    else if(argc==2 && !strcmp(argv[1],"--pes"))view_test(1);
    else{fprintf(stderr,"Usage: %s [--raw|--master|--invalid|--local-view|--pes]\n",argv[0]);return 2;}
    puts("PASS memory lifecycle suite"); return 0;
}