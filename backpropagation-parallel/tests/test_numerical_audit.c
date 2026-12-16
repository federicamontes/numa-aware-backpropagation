/* Investigation 03.1: independent heap-only numerical audit witnesses.
 * No RNG initialization, NUMA mapping, fork or PES in the numerical fixtures.
 * Compile with -DNUMA_API_ENABLED to also exercise gradient accumulation.
 * See the accompanying audit for build commands and expected failures.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "neural_network.h"

/* Existing implementation symbol; not currently declared in the public header. */
extern double calc_loss(struct NeuralNet *, char *);
static int failures;
static void check(const char *name, double actual, double expected) {
    int ok = isfinite(actual) && fabs(actual - expected) <=
             1e-12 + 1e-10 * fabs(expected);
    printf("%s %-36s actual=% .15g expected=% .15g\n",
           ok ? "PASS" : "FAIL", name, actual, expected);
    failures += !ok;
}

/* Avoid init_nn(): its legacy RNG has signed-overflow UB. */
static NeuralNet *zero_model(int layers, int *width) {
    NeuralNet *nn = newNet(layers, width);
    for (int k = 0; k < layers - 1; ++k) {
        for (int j = 0; j <= width[k+1]; ++j) {
            nn->b[k][j] = nn->momentum_b[k][j] = nn->momentum2_b[k][j] = 0;
            for (int i = 0; i <= width[k]; ++i)
                nn->w[k][i][j] = nn->momentum_w[k][i][j] = nn->momentum2_w[k][i][j] = 0;
        }
    }
    return nn;
}

/* [1,1,2], x=1, hidden z=q, outgoing weights +1,-1, target class 1.
 * Analytic delta_hidden = 2 * p(class 0) * f'(q).
 * Check both the error signal and actual SGD parameter subtractions.
 */
static void hidden_fixture(char *act, double q, double a, double deriv) {
    int width[] = {1, 1, 2};
    NeuralNet *nn = zero_model(3, width);
    nn->b[0][1] = q;
    nn->w[1][1][1] = 1;
    nn->w[1][1][2] = -1;
    nn->out[0][1] = 1;
    nn->targets[1] = 0;
    nn->targets[2] = 1;
    double p = 1.0 / (1.0 + exp(-2.0*a));
    double d = 2.0 * p * deriv;
    printf("\nHidden %s, z=%g\n", act, q);
    forward_propagation(nn, act, "ce");
    check("hidden activation", nn->out[1][1], a);
    check("output probability", nn->out[2][1], p);
#ifdef NUMA_API_ENABLED
    NeuralNet view = {0};
    view.n_layers = nn->n_layers;
    view.n_neurons_per_layer = nn->n_neurons_per_layer;
    view.w = nn->w; view.b = nn->b;
    view.momentum_w = nn->momentum_w; view.momentum2_w = nn->momentum2_w;
    view.momentum_b = nn->momentum_b; view.momentum2_b = nn->momentum2_b;
    init_process_working_buffers(&view);
    view.out[0][1] = 1; view.targets[1] = 0; view.targets[2] = 1;
    forward_propagation(&view, act, "ce");
    back_propagation_accumulate(&view, act, "ce");
    check("accumulate hidden delta", view.delta[1][1], d);
    check("accumulate hidden dw", view.dw[0][1][1], d);
    check("accumulate hidden db", view.db[0][1], d);
    check("accumulate leaves weight unchanged", view.w[0][1][1], 0);
    check("accumulate leaves bias unchanged", view.b[0][1], q);
    free_process_working_buffers(&view);
#endif
    back_propagation(nn, act, 0.125, "ce", "sgd", 1);
    check("STD hidden delta", nn->delta[1][1], d);
    check("STD hidden weight", nn->w[0][1][1], -0.125*d);
    check("STD hidden bias", nn->b[0][1], q-0.125*d);
    free_NN(nn);
}

static void mse_fixture(void) {
    int width[] = {1, 1};
    NeuralNet *nn = zero_model(2, width);
    nn->out[0][1] = 1; nn->targets[1] = 1;
    puts("\nSigmoid output + half squared error, z=0");
    forward_propagation(nn, "relu", "mse");
    check("output activation", nn->out[1][1], 0.5);
    check("loss", calc_loss(nn, "mse"), 0.125);
#ifdef NUMA_API_ENABLED
    NeuralNet view = {0};
    view.n_layers = nn->n_layers;
    view.n_neurons_per_layer = nn->n_neurons_per_layer;
    view.w = nn->w; view.b = nn->b;
    view.momentum_w = nn->momentum_w; view.momentum2_w = nn->momentum2_w;
    view.momentum_b = nn->momentum_b; view.momentum2_b = nn->momentum2_b;
    init_process_working_buffers(&view);
    view.out[0][1] = 1; view.targets[1] = 1;
    forward_propagation(&view, "relu", "mse");
    back_propagation_accumulate(&view, "relu", "mse");
    check("accumulate output delta", view.delta[1][1], -0.125);
    check("accumulate output dw", view.dw[0][1][1], -0.125);
    check("accumulate output db", view.db[0][1], -0.125);
    free_process_working_buffers(&view);
#endif
    back_propagation(nn, "relu", 0.1, "mse", "sgd", 1);
    check("STD output delta", nn->delta[1][1], -0.125);
    check("STD updated weight", nn->w[0][1][1], 0.0125);
    check("STD updated bias", nn->b[0][1], 0.0125);
    free_NN(nn);
}

static void ce_fixture(void) {
    int width[] = {1, 2};
    NeuralNet *nn = zero_model(2, width);
    nn->out[0][1] = 0; nn->targets[1] = 0; nn->targets[2] = 1;
    forward_propagation(nn, "relu", "ce");
    /* Equal zero logits have an exactly representable softmax (0.5, 0.5).
     * This specific fixture needs no floating-point tolerance. */
    double sum = nn->out[1][1] + nn->out[1][2];
    printf("%s %-36s actual=%.17g expected=1\n",
           sum == 1.0 ? "PASS" : "FAIL", "softmax equal-logit normalization", sum);
    failures += sum != 1.0;
    nn->b[0][2] = -40;
    puts("\nExtreme but finite CE logits (0,-40)");
    forward_propagation(nn, "relu", "ce");
    check("conventional CE", calc_loss(nn, "ce"), 40.0 + log1p(exp(-40.0)));
    back_propagation(nn, "relu", 0, "ce", "sgd", 1);
    double backward = nn->delta[1][2];
    check("conventional output delta", backward, -1.0/(1.0+exp(-40.0)));
    const double h = 1e-4;
    nn->b[0][2] = -40+h;
    forward_propagation(nn, "relu", "ce");
    double plus = calc_loss(nn, "ce");
    nn->b[0][2] = -40-h;
    forward_propagation(nn, "relu", "ce");
    double minus = calc_loss(nn, "ce");
    check("reported loss derivative vs backward", (plus-minus)/(2*h), backward);
    free_NN(nn);
}

/* Two identical samples eliminate permutation as a confounding variable.
 * No hidden layer; x=0; target class 1. Independent conventional Adam
 * reference for the two output biases (symmetric, opposite signs).
 */
static void adam_fixture(void) {
    int width[] = {1, 2};
    NeuralNet *nn = zero_model(2, width);
    double x[] = {0}, y[] = {0, 1};
    double *X[] = {x,x}, *Y[] = {y,y}, labels[] = {1,1};
    double b = 0, m = 0, v = 0, lr = 0.01;
    for (int t = 1; t <= 2; ++t) {
        double g = 1.0/(1.0+exp(-2*b));
        m = 0.9*m + (1.0-0.9)*g;
        v = 0.999*v + (1.0-0.999)*g*g;
        b -= lr*(m/(1.0-pow(0.9,t)))/(sqrt(v/(1.0-pow(0.999,t)))+1e-8);
    }
    puts("\nTwo optimizer steps in epoch 1 (STD)");
    model_train(nn, X, Y, labels, "relu", "ce", "adam", lr, 2, 1);
    check("conventional Adam bias 0", nn->b[0][1], b);
    check("conventional Adam bias 1", nn->b[0][2], -b);
    check("first moment after two samples", nn->momentum_b[0][1], m);
    check("second moment after two samples", nn->momentum2_b[0][1], v);
    free_NN(nn);
}

/* Run ONLY in the separate ASan build. Supply the entire hard-coded
 * sample count, so the first invalid access is the debug output loop.
 */
static void test_shape_fixture(void) {
    int width[] = {1,2};
    NeuralNet *nn = zero_model(2, width);
    double x[] = {0}, y[] = {1,0};
    double **X = malloc(N_TEST_SAMPLES*sizeof(*X));
    double **Y = malloc(N_TEST_SAMPLES*sizeof(*Y));
    double *labels = calloc(N_TEST_SAMPLES,sizeof(*labels));
    if (!X || !Y || !labels) exit(EXIT_FAILURE);
    for (int i = 0; i < N_TEST_SAMPLES; ++i) { X[i]=x; Y[i]=y; }
    double *metrics = model_test(nn, X, Y, labels, "relu", "ce");
    check("two-output test accuracy", metrics[1], 1.0);
    free(X); free(Y); free(labels); free_NN(nn);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "rng")) {
        seed = 12345;
        printf("randn() = %.17g\n", randn());
    } else if (argc == 2 && !strcmp(argv[1], "test-shape")) {
        test_shape_fixture();
    } else if (argc == 1) {
        double s = 1.0/(1.0+exp(-1.0)), t = tanh(1.0);
        hidden_fixture("sigmoid", 1, s, s*(1-s));
        hidden_fixture("tanh", 1, t, 1-t*t);
        hidden_fixture("relu", -1, 0, 0);
        hidden_fixture("relu", 1, 1, 1); /* positive control */
        mse_fixture(); ce_fixture(); adam_fixture();
    } else {
        fprintf(stderr, "usage: %s [rng|test-shape]\n", argv[0]);
        return EXIT_FAILURE;
    }
    printf("\nAudit mismatches: %d\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
