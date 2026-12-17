#include <stdio.h>
#include <stdlib.h>
#include <math.h>


// Sigmoid activation function
static inline double sigmoid(double x) {

    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }

    double e = exp(x);

    return e / (1.0 + e);
}


// Derivative of Sigmoid activation function
static inline double sigmoid_d(double x) {
    double e = exp(-fabs(x));
    double d = 1.0 + e;

    return e / (d * d);
}


// ReLU activation function
static inline double relu(double x){
    if(x < 0.0){
        return 0.0;
    }
    return x;
}


// Derivative of ReLU activation function
static inline double relu_d(double x){
    if(x < 0.0){
        return 0.0;
    }
    return 1.0;
}

// Derivative of tanh activation function
// changed for numerical stability
static inline double tanh_d(double x) {
    double e = exp(-fabs(x));
    double s = (2.0 * e) / (1.0 + e * e);

    return s * s;
}


// Numerically stable softmax cross-entropy error signal.
// Assumes normalized target probabilities.
static inline double softmax_ce_delta(
    const double* p,
    const double* y,
    int n_out,
    int i
) {
    // Avoid cancellation when both probability and target
    // are close to one.
    if (p[i] > 0.5 && y[i] > 0.5) {

        double sum_other = 0.0;

        for (int j = 1; j <= n_out; j++) {
            if (j != i)
                sum_other += p[j];
        }

        return (1.0 - y[i]) - sum_other;
    }

    return p[i] - y[i];
}