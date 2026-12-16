/* Investigation 03.2. Independent, deterministic forward/loss regressions.
 * Compile without wrapping for heap-only STD; with NUMA_API_ENABLED and
 * the production WRAP_FLAGS for one-replica, one-worker integration.
 * No randn()/init_nn(), no CSV, no optimizer updates (SGD with lr=0).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fenv.h>
#include "neural_network.h"
extern double calc_loss(NeuralNet *, char *);
#ifdef NUMA_API_ENABLED
#include "numa_utilities/numa_memory.h"
extern NeuralNet *__real_newNet(int, int []);
extern void __real_free_NN(NeuralNet *);
#define HEAP_NEW __real_newNet
#define HEAP_FREE __real_free_NN
#else
#define HEAP_NEW newNet
#define HEAP_FREE free_NN
#endif
static int failures;
static void verdict(const char *name, int ok, double actual, double expected) {
    if (!ok) fprintf(stderr, "FAIL %s: actual=%.17g expected=%.17g\n", name, actual, expected);
    else printf("PASS %s\n", name);
    failures += !ok;
}
static void near(const char *name, double actual, double expected) {
    verdict(name, isfinite(actual) && fabs(actual-expected) <= 1e-12+1e-12*fabs(expected), actual, expected);
}
static void exact(const char *name, double actual, double expected) {
    verdict(name, actual == expected, actual, expected);
}
/* Relative check without an absolute tolerance that masks tiny values. */
static void tiny(const char *name, double actual, double expected) {
    verdict(name, isfinite(actual) && actual > 0 && fabs(actual/expected-1.0) <= 1e-12, actual, expected);
}
static void zero_parameters(NeuralNet *nn) {
    for (int k=0;k<nn->n_layers-1;k++) {
        for (int j=0;j<=nn->n_neurons_per_layer[k+1];j++) {
            nn->b[k][j]=nn->momentum_b[k][j]=nn->momentum2_b[k][j]=0;
            for(int i=0;i<=nn->n_neurons_per_layer[k];i++)
                nn->w[k][i][j]=nn->momentum_w[k][i][j]=nn->momentum2_w[k][i][j]=0;
        }
    }
}
static NeuralNet *heap_model(int n, int *shape) {
    NeuralNet *nn=HEAP_NEW(n,shape);
    zero_parameters(nn);
    return nn;
}
/* Hand-computed hidden logits [-2,1,0.5]. Remaining constants independently
 * evaluated with high-precision scalar arithmetic (not production routines).
 * Check all six hidden activation/output loss combinations.
 */
static void forward_fixture(void) {
    int shape[]={2,3,2};
    NeuralNet *nn=heap_model(3,shape);
    double w0[2][3]={{1,-1,.5},{3,.5,-1}}, b0[]={-1,3.5,-1.5};
    double w1[3][2]={{1,-2},{-1,.5},{2,1}}, b1[]={.25,-.75};
    for(int j=1;j<=3;j++) {
        nn->b[0][j]=b0[j-1];
        for(int i=1;i<=2;i++) nn->w[0][i][j]=w0[i-1][j-1];
    }
    for(int j=1;j<=2;j++) {
        nn->b[1][j]=b1[j-1];
        for(int i=1;i<=3;i++) nn->w[1][i][j]=w1[i-1][j-1];
    }
    /* Nonzero padding must not act as a bias neuron or influence the loss. */
    for(int k=0;k<2;k++) {
        nn->b[k][0]=123;
        for(int j=0;j<=shape[k+1];j++) nn->w[k][0][j]=123;
        for(int i=0;i<=shape[k];i++) nn->w[k][i][0]=123;
    }
    nn->out[0][0]=123; nn->out[1][0]=123;
    nn->out[0][1]=2; nn->out[0][2]=-1;
    nn->targets[0]=123; nn->targets[1]=0; nn->targets[2]=1;
    char *acts[]={"sigmoid","tanh","relu"};
    char *losses[]={"ce","mse"};
    const double hidden_z[]={-2,1,.5};
    const double hidden_a[3][3]={
        {0.11920292202211756,0.7310585786300049,0.6224593312018546},
        {-0.9640275800758169,0.7615941559557649,0.46211715726000974},
        {0,1,.5}
    };
    /* Independent reference: explicitly evaluate two scalar output sums. */
    for(int a=0;a<3;a++) {
        const double *v=hidden_a[a];
        long double z1=.25L+v[0]-v[1]+2.L*v[2];
        long double z2=-.75L-2.L*v[0]+.5L*v[1]+v[2];
        for(int l=0;l<2;l++) {
            printf("\n[2,3,2] %s / %s\n",acts[a],losses[l]);
            /* Poison preactivations and repeat: forward must clear them. */
            for(int repeat=0;repeat<2;repeat++) {
                for(int k=0;k<3;k++) for(int j=0;j<=shape[k];j++) nn->in[k][j]=777;
                forward_propagation(nn,acts[a],losses[l]);
                for(int j=1;j<=3;j++) {
                    near("hidden z",nn->in[1][j],hidden_z[j-1]);
                    near("hidden activation",nn->out[1][j],v[j-1]);
                }
                near("output z1",nn->in[2][1],(double)z1);
                near("output z2",nn->in[2][2],(double)z2);
                long double p1,p2,loss;
                if(l==0) {
                    /* Binary logistic identity independent of production softmax. */
                    p1=1/(1+expl(z2-z1)); p2=1/(1+expl(z1-z2));
                    loss=log1pl(expl(z1-z2));
                } else {
                    p1=1/(1+expl(-z1)); p2=1/(1+expl(-z2));
                    loss=(p1*p1+(p2-1)*(p2-1))/2;
                }
                near("output 1",nn->out[2][1],(double)p1);
                near("output 2",nn->out[2][2],(double)p2);
                near("loss",calc_loss(nn,losses[l]),(double)loss);
            }
        }
    }
    HEAP_FREE(nn);
}
static void ce_fixture(void) {
    int shape[]={1,2}; NeuralNet *nn=heap_model(2,shape);
    nn->out[0][1]=0; nn->targets[1]=0; nn->targets[2]=1;
    forward_propagation(nn,"relu","ce");
    exact("equal logits p1",nn->out[1][1],.5);
    exact("equal logits p2",nn->out[1][2],.5);
    exact("equal logits normalized",nn->out[1][1]+nn->out[1][2],1);
    near("equal logits CE",calc_loss(nn,"ce"),log(2.0));
    double shifts[]={0,1000,-1000};
    for(int i=0;i<3;i++) {
        nn->b[0][1]=shifts[i]; nn->b[0][2]=shifts[i]+1;
        forward_propagation(nn,"relu","ce");
        near("shift-invariant p1",nn->out[1][1],0.2689414213699951);
        near("shift-invariant p2",nn->out[1][2],0.7310585786300049);
        near("shift-invariant CE",calc_loss(nn,"ce"),0.31326168751822286);
    }
    nn->b[0][1]=0; nn->b[0][2]=-40;
    forward_propagation(nn,"relu","ce");
    near("CE unclipped at gap 40",calc_loss(nn,"ce"),40);
    /* dL/dz2 = -1/(1+exp(-40)), to the precision of binary64. */
    double h=1e-4;
    nn->b[0][2]=-40+h; forward_propagation(nn,"relu","ce"); double plus=calc_loss(nn,"ce");
    nn->b[0][2]=-40-h; forward_propagation(nn,"relu","ce"); double minus=calc_loss(nn,"ce");
    double fd=(plus-minus)/(2*h);
    verdict("CE finite difference at gap 40",fabs(fd+1)<1e-9,fd,-1);
    nn->b[0][2]=-40; nn->targets[1]=1; nn->targets[2]=0;
    forward_propagation(nn,"relu","ce");
    tiny("tiny positive CE for dominant class",calc_loss(nn,"ce"),4.248354255291589e-18);
    nn->b[0][2]=-1000; nn->targets[1]=0; nn->targets[2]=1;
    forward_propagation(nn,"relu","ce");
    exact("underflowed target probability",nn->out[1][2],0);
    near("finite CE despite probability underflow",calc_loss(nn,"ce"),1000);
    nn->b[0][2]=-2; nn->targets[1]=.25; nn->targets[2]=.75;
    forward_propagation(nn,"relu","ce");
    near("normalized soft targets CE",calc_loss(nn,"ce"),1.6269280110429725);
    HEAP_FREE(nn);
}
static void multiclass_fixture(void) {
    int shape[]={1,3}; NeuralNet *nn=heap_model(2,shape);
    nn->out[0][1]=0;
    nn->b[0][1]=0; nn->b[0][2]=log(2.0); nn->b[0][3]=log(4.0);
    nn->targets[1]=0; nn->targets[2]=1; nn->targets[3]=0;
    forward_propagation(nn,"relu","ce");
    near("three-class p1",nn->out[1][1],1.0/7);
    near("three-class p2",nn->out[1][2],2.0/7);
    near("three-class p3",nn->out[1][3],4.0/7);
    near("three-class normalization",nn->out[1][1]+nn->out[1][2]+nn->out[1][3],1);
    near("three-class CE",calc_loss(nn,"ce"),log(3.5));
    HEAP_FREE(nn);
    int single[]={1,1}; nn=heap_model(2,single);
    nn->out[0][1]=0; nn->targets[1]=1; nn->b[0][1]=1000;
    forward_propagation(nn,"relu","ce");
    exact("single-class softmax",nn->out[1][1],1);
    exact("single-class CE",calc_loss(nn,"ce"),0);
    HEAP_FREE(nn);
}
static void sigmoid_fixture(void) {
    int shape[]={1,1}; NeuralNet *nn=heap_model(2,shape);
    nn->out[0][1]=0; nn->targets[1]=1; nn->b[0][1]=-710;
    feclearexcept(FE_ALL_EXCEPT);
    forward_propagation(nn,"relu","mse");
    int overflow=fetestexcept(FE_OVERFLOW);
    /* On the target Linux binary64 platform with gradual underflow. */
    tiny("sigmoid at -710",nn->out[1][1],(double)expl(-710.L));
    exact("sigmoid avoids overflow",overflow,0);
    nn->b[0][1]=710; forward_propagation(nn,"relu","mse");
    exact("sigmoid at +710",nn->out[1][1],1);
    HEAP_FREE(nn);
}
static void metrics_fixture(void) {
    int shape[]={1,2};
#ifdef NUMA_API_ENABLED
    num_numa_nodes=1; detect_numa_topology();
    if(num_numa_nodes!=1) { fprintf(stderr,"This integration test requires one visible NUMA node\n"); exit(EXIT_FAILURE); }
    /* Direct allocator avoids setup_numa_model's known RNG UB. Use the actual
     * wrapped train/test/free functions with the canonical shared model. */
    NeuralNet *nn=newNetSharedAlloc(2,shape,PDE_ALIGN_SIZE);
    zero_parameters(nn);
    setenv("NUMA_WORKERS","1",1); setenv("NUMA_BATCH_SIZE","1",1);
#else
    NeuralNet *nn=heap_model(2,shape);
#endif
    nn->b[0][2]=-40;
    double x[]={0}, y[]={0,1}; double *X[]={x}, *Y[]={y}, labels[]={1};
    double *m=model_train(nn,X,Y,labels,"relu","ce","sgd",0,1,1);
    near("actual training path CE",m[0],40);
    exact("actual training path wrong-class accuracy",m[1],0);
    m=model_train(nn,X,Y,labels,"relu","mse","sgd",0,1,1);
    near("actual training path squared error",m[0],.625);
    exact("actual training path MSE accuracy",m[1],0);
    exact("zero learning rate leaves bias unchanged",nn->b[0][2],-40);
    /* Full current fixed evaluation sample count, intentionally 2 classes. */
    double **TX=malloc(N_TEST_SAMPLES*sizeof(*TX));
    double **TY=malloc(N_TEST_SAMPLES*sizeof(*TY));
    double *TL=malloc(N_TEST_SAMPLES*sizeof(*TL));
    if(!TX||!TY||!TL) exit(EXIT_FAILURE);
    for(int i=0;i<N_TEST_SAMPLES;i++){TX[i]=x;TY[i]=y;TL[i]=1;}
    m=model_test(nn,TX,TY,TL,"relu","ce");
    near("evaluation CE",m[0],40); exact("evaluation wrong-class accuracy",m[1],0);
    /* Correct class 0 wins a tie by the existing first-maximum convention. */
    nn->b[0][2]=0; y[0]=1; y[1]=0;
    for(int i=0;i<N_TEST_SAMPLES;i++) TL[i]=0;
    m=model_test(nn,TX,TY,TL,"relu","ce");
    near("evaluation tie CE",m[0],log(2.0)); exact("evaluation tie accuracy",m[1],1);
    free(TX);free(TY);free(TL);free_NN(nn);
}
int main(void) {
    forward_fixture(); ce_fixture(); multiclass_fixture(); sigmoid_fixture(); metrics_fixture();
    printf("\n03.2 mismatches: %d\n",failures);
    return failures?EXIT_FAILURE:EXIT_SUCCESS;
}
