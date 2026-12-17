/* Investigation 03.3: exhaustive active-parameter gradient checks.
 * Heap-only, deterministic, no initialization RNG, fork, PES or optimizer state update.
 * NUMA_API_ENABLED additionally calls the actual private accumulation kernel.
 * --saturation runs separate strict diagnostics for tiny gradients.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "neural_network.h"
#include "activation.h"

#define MAX_L 4
#define MAX_W 4
#define MAX_P 64
#define LR 0.125
static int failures, fd_count, std_count;
#ifdef NUMA_API_ENABLED
static int acc_count, sum_count;
static double max_acc_error;
#endif
static double max_std_error, max_fd_error;
static const char *context = "";

typedef struct { double *p; int k,i,j; } Param; /* i=0 denotes bias */
static void check(const char *what, int ok) {
    if (!ok) { fprintf(stderr,"FAIL %s: %s\n",context,what); ++failures; }
}
static void compare(const char *what, Param p, double got, double expected, double abs_tol, double rel_tol) {
    if (!isfinite(got) || !isfinite(expected) || fabs(got-expected)>abs_tol+rel_tol*fabs(expected)) {
        fprintf(stderr,"FAIL %s: %s k=%d i=%d j=%d got=%.17g expected=%.17g\n",context,what,p.k,p.i,p.j,got,expected); ++failures;
    }
}
static NeuralNet *fixture(int L,int *width) {
    NeuralNet *n=newNet(L,width);
    for(int k=0;k<L-1;k++) for(int j=0;j<=width[k+1];j++) {
        /* Deliberate inactive sentinels; nonzero optimizer states detect mutation. */
        n->b[k][j]=j ? (j%2 ? 0.5 : -0.5)+0.03*k : 71.0;
        n->momentum_b[k][j]=0.13; n->momentum2_b[k][j]=0.27;
        for(int i=0;i<=width[k];i++) {
            n->w[k][i][j]=(i&&j) ? 0.04*((7*i+3*j+2*k)%9-4) : -53.0;
            n->momentum_w[k][i][j]=0.17; n->momentum2_w[k][i][j]=0.31;
        }
    }
    return n;
}
static void sample(NeuralNet *n,int s) {
    static const double x[2][MAX_W]={{0.7,-0.4,0.2,0.0},{-0.3,0.0,0.6,-0.2}};
    int last=n->n_layers-1, out=n->n_neurons_per_layer[last];
    n->out[0][0]=99.; n->targets[0]=-77.;
    for(int i=1;i<=n->n_neurons_per_layer[0];i++) n->out[0][i]=x[s][i-1];
    for(int j=1;j<=out;j++) n->targets[j]=s ? (double)j/(out*(out+1)/2.0) : (j==out?1.:0.);
}
/* Independent scalar forward and loss in long double; no production activation,
 * forward, loss, or derivative calls. Used only on nonsaturated small fixtures. */
static long double oracle(NeuralNet *n,const char *act,const char *loss) {
    long double a[MAX_L][MAX_W+1]={{0}},z[MAX_L][MAX_W+1]={{0}};
    int last=n->n_layers-1, out=n->n_neurons_per_layer[last];
    for(int i=1;i<=n->n_neurons_per_layer[0];i++) a[0][i]=n->out[0][i];
    for(int k=1;k<=last;k++) for(int j=1;j<=n->n_neurons_per_layer[k];j++) {
        z[k][j]=n->b[k-1][j];
        for(int i=1;i<=n->n_neurons_per_layer[k-1];i++) z[k][j]+=a[k-1][i]*(long double)n->w[k-1][i][j];
        if(k!=last) {
            if(!strcmp(act,"relu")) a[k][j]=fmaxl(0,z[k][j]);
            else if(!strcmp(act,"tanh")) a[k][j]=tanhl(z[k][j]);
            else a[k][j]=1/(1+expl(-z[k][j]));
        }
    }
    long double L=0;
    if(!strcmp(loss,"mse")) {
        for(int j=1;j<=out;j++) { long double d=1/(1+expl(-z[last][j]))-n->targets[j]; L+=d*d/2; }
    } else {
        long double m=z[last][1],den=0;
        for(int j=2;j<=out;j++) m=fmaxl(m,z[last][j]);
        for(int j=1;j<=out;j++) den+=expl(z[last][j]-m);
        for(int j=1;j<=out;j++) L+=(long double)n->targets[j]*(m-z[last][j]+logl(den));
    }
    return L;
}
static double eval(NeuralNet *n,char *act,char *loss) {
    forward_propagation(n,act,loss);
    if(!strcmp(act,"relu")) for(int k=1;k<n->n_layers-1;k++) {
        int pos=0,neg=0;
        for(int j=1;j<=n->n_neurons_per_layer[k];j++) {
            double z=n->in[k][j];
            check("ReLU finite difference away from kink",fabs(z)>0.05);
            pos+=z>0; neg+=z<0;
        }
        check("ReLU fixture has both active and inactive units",pos&&neg);
    }
    return calc_loss(n,loss);
}
static int enumerate(NeuralNet *n,Param *p) {
    int count=0;
    for(int k=0;k<n->n_layers-1;k++) for(int j=1;j<=n->n_neurons_per_layer[k+1];j++) {
        p[count++]=(Param){&n->b[k][j],k,0,j};
        for(int i=1;i<=n->n_neurons_per_layer[k];i++) p[count++]=(Param){&n->w[k][i][j],k,i,j};
    }
    return count;
}
static void invariant(NeuralNet *n) {
    for(int k=0;k<n->n_layers-1;k++) for(int j=0;j<=n->n_neurons_per_layer[k+1];j++) {
        check("bias moments unchanged",n->momentum_b[k][j]==0.13 && n->momentum2_b[k][j]==0.27);
        if(!j) check("inactive bias unchanged",n->b[k][j]==71.0);
        for(int i=0;i<=n->n_neurons_per_layer[k];i++) {
            check("weight moments unchanged",n->momentum_w[k][i][j]==0.17 && n->momentum2_w[k][i][j]==0.31);
            if(!i||!j) check("inactive weight unchanged",n->w[k][i][j]==-53.0);
        }
    }
}
#ifdef NUMA_API_ENABLED
static NeuralNet view_of(NeuralNet *n) {
    NeuralNet v={0};
    v.n_layers=n->n_layers; v.n_neurons_per_layer=n->n_neurons_per_layer;
    v.w=n->w; v.b=n->b; v.momentum_w=n->momentum_w; v.momentum2_w=n->momentum2_w;
    v.momentum_b=n->momentum_b; v.momentum2_b=n->momentum2_b;
    init_process_working_buffers(&v); return v;
}
static double accum(NeuralNet *v,Param p) { return p.i ? v->dw[p.k][p.i][p.j] : v->db[p.k][p.j]; }
static void accum_inactive(NeuralNet *v) {
    for(int k=0;k<v->n_layers-1;k++) for(int j=0;j<=v->n_neurons_per_layer[k+1];j++) {
        if(!j) check("inactive db unchanged",v->db[k][j]==0.0);
        for(int i=0;i<=v->n_neurons_per_layer[k];i++) if(!i||!j) check("inactive dw unchanged",v->dw[k][i][j]==0.0);
    }
}
#endif
static void run(int L,int *width,char *act,char *loss) {
    char label[100]; snprintf(label,sizeof label,"layers=%d %s/%s",L,act,loss); context=label;
    NeuralNet *n=fixture(L,width); Param p[MAX_P]; int count=enumerate(n,p);
    double orig[MAX_P],g[MAX_P];
    for(int t=0;t<count;t++) orig[t]=*p[t].p;
#ifdef NUMA_API_ENABLED
    NeuralNet v=view_of(n); double refsum[MAX_P]={0};
#endif
    int before=failures;
    for(int s=0;s<2;s++) {
        sample(n,s);
        double base=eval(n,act,loss);
        check("independent forward/loss oracle",fabs(base-(double)oracle(n,act,loss))<1e-12);
        for(int t=0;t<count;t++) {
            double h=1e-5*fmax(1.,fabs(orig[t]));
            *p[t].p=orig[t]+h; double plus=*p[t].p, lp=eval(n,act,loss); long double op=oracle(n,act,loss);
            *p[t].p=orig[t]-h; double minus=*p[t].p, lm=eval(n,act,loss); long double om=oracle(n,act,loss);
            *p[t].p=orig[t];
            g[t]=(double)((op-om)/((long double)plus-minus));
            double fd=(lp-lm)/(plus-minus);
            compare("production central FD vs independent FD",p[t],fd,g[t],2e-8,2e-6); ++fd_count;
            max_fd_error=fmax(max_fd_error,fabs(fd-g[t]));
        }
        /* Restore original cached activations after the final perturbation. */
        eval(n,act,loss);
#ifdef NUMA_API_ENABLED
        double prev[MAX_P]; for(int t=0;t<count;t++) prev[t]=accum(&v,p[t]);
        sample(&v,s); eval(&v,act,loss); back_propagation_accumulate(&v,act,loss);
        for(int t=0;t<count;t++) {
            double now=accum(&v,p[t]), delta=now-prev[t];
            compare("NUMA per-sample gradient",p[t],delta,g[t],2e-8,2e-6); ++acc_count;
            max_acc_error=fmax(max_acc_error,fabs(delta-g[t]));
            refsum[t]+=g[t];
            compare("NUMA running gradient sum",p[t],now,refsum[t],4e-8,2e-6); ++sum_count;
            check("accumulate leaves parameters unchanged",*p[t].p==orig[t]);
        }
        invariant(n); accum_inactive(&v);
#endif
        back_propagation(n,act,LR,loss,"sgd",1);
        for(int t=0;t<count;t++) {
            double got=(orig[t]-*p[t].p)/LR;
            compare("STD SGD-inferred gradient",p[t],got,g[t],2e-8,2e-6); ++std_count;
            max_std_error=fmax(max_std_error,fabs(got-g[t]));
        }
        invariant(n);
        for(int t=0;t<count;t++) *p[t].p=orig[t];
    }
#ifdef NUMA_API_ENABLED
    free_process_working_buffers(&v);
#endif
    printf("%s %s: %d active parameters x 2 samples\n",before==failures?"PASS":"FAIL",label,count);
    free_NN(n); context="";
}
/* Separate strict diagnostics: absolute tolerances would hide these defects. */
static void tiny(const char *name,double actual,double expected) {
    int ok=isfinite(actual)&&fabs(actual-expected)<=fabs(expected)*1e-7;
    printf("%s %s: actual=%.17g expected=%.17g\n",ok?"PASS":"FAIL",name,actual,expected); failures+=!ok;
}
/* Three-class saturation: dominant class is deliberately not index 1.
 * Include a representably normalized near-one soft target. */
static void saturation_multiclass(void) {
    int w[]={1,3};
    const double q=exp(-40.), r=exp(-42.);
    const double den=1.+q+r, p1=q/den, p3=r/den;
    for(int soft=0;soft<=1;soft++) {
        double e=soft ? 0x1p-52 : 0.;
        double expected[]={0.,p1-e,e-(p1+p3),p3};
        NeuralNet *n=fixture(2,w);
        for(int j=1;j<=3;j++) n->w[0][1][j]=0.;
        n->b[0][1]=-40.; n->b[0][2]=0.; n->b[0][3]=-42.;
        n->out[0][1]=1.;
        n->targets[1]=e; n->targets[2]=1.-e; n->targets[3]=0.;
        char label[100];
#ifdef NUMA_API_ENABLED
        NeuralNet v=view_of(n);
        v.out[0][1]=1.;
        for(int j=1;j<=3;j++) v.targets[j]=n->targets[j];
        forward_propagation(&v,"relu","ce");
        back_propagation_accumulate(&v,"relu","ce");
        for(int j=1;j<=3;j++) {
            snprintf(label,sizeof label,"NUMA three-class %s delta[%d]",soft?"soft":"one-hot",j);
            tiny(label,v.delta[1][j],expected[j]);
            snprintf(label,sizeof label,"NUMA three-class %s db[%d]",soft?"soft":"one-hot",j);
            tiny(label,v.db[0][j],expected[j]);
            snprintf(label,sizeof label,"NUMA three-class %s dw[1][%d]",soft?"soft":"one-hot",j);
            tiny(label,v.dw[0][1][j],expected[j]);
        }
        free_process_working_buffers(&v);
#endif
        forward_propagation(n,"relu","ce");
        back_propagation(n,"relu",0.,"ce","sgd",1);
        for(int j=1;j<=3;j++) {
            snprintf(label,sizeof label,"STD three-class %s delta[%d]",soft?"soft":"one-hot",j);
            tiny(label,n->delta[1][j],expected[j]);
        }
        free_NN(n);
    }
}
static void saturation(void) {
    double q=exp(-40.), ds=q/((1+q)*(1+q)), dt=4*q/((1+q)*(1+q));
    tiny("sigmoid_d(+40)",sigmoid_d(40),ds);
    tiny("sigmoid_d(-40)",sigmoid_d(-40),ds);
    tiny("tanh_d(+20)",tanh_d(20),dt);
    tiny("tanh_d(-20)",tanh_d(-20),dt);
    int w[]={1,2}; NeuralNet *n=fixture(2,w);
    n->w[0][1][1]=n->w[0][1][2]=0.; n->b[0][1]=0.; n->b[0][2]=-40.;
    n->out[0][1]=1.; n->targets[1]=1.; n->targets[2]=0.;
    double h=1e-4; n->b[0][1]=h; forward_propagation(n,"relu","ce"); double lp=calc_loss(n,"ce");
    n->b[0][1]=-h; forward_propagation(n,"relu","ce"); double lm=calc_loss(n,"ce");
    n->b[0][1]=0.; forward_propagation(n,"relu","ce");
    tiny("CE dominant logit central FD",(lp-lm)/(2*h),-q/(1+q));
#ifdef NUMA_API_ENABLED
    NeuralNet v=view_of(n); v.out[0][1]=1.; v.targets[1]=1.; v.targets[2]=0.;
    forward_propagation(&v,"relu","ce"); back_propagation_accumulate(&v,"relu","ce");
    tiny("NUMA CE dominant delta",v.delta[1][1],-q/(1+q));
    tiny("NUMA CE other delta",v.delta[1][2],q/(1+q));
    free_process_working_buffers(&v);
#endif
    back_propagation(n,"relu",0.,"ce","sgd",1);
    tiny("STD CE dominant delta",n->delta[1][1],-q/(1+q));
    tiny("STD CE other delta",n->delta[1][2],q/(1+q));
    free_NN(n);
    saturation_multiclass();
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--saturation")) { saturation(); printf("Saturation mismatches: %d\n",failures); return failures?1:0; }
    if(argc!=1) { fprintf(stderr,"Usage: %s [--saturation]\n",argv[0]); return 2; }
    int a[]={2,3},b[]={2,3,2},c[]={3,4,3,2};
    char *acts[]={"sigmoid","tanh","relu"},*losses[]={"ce","mse"};
    for(int i=0;i<3;i++) for(int j=0;j<2;j++) {
        run(2,a,acts[i],losses[j]); run(3,b,acts[i],losses[j]); run(4,c,acts[i],losses[j]);
    }
    printf("FD comparisons=%d, max abs error=%.3e\n",fd_count,max_fd_error);
    printf("STD gradients=%d, max abs error=%.3e\n",std_count,max_std_error);
#ifdef NUMA_API_ENABLED
    printf("NUMA gradients=%d, sums=%d, max abs error=%.3e\n",acc_count,sum_count,max_acc_error);
#endif
    printf("03.3 core mismatches: %d\n",failures); return failures?1:0;
}
