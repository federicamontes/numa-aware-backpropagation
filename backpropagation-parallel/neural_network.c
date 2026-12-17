#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <time.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>

#include "read_data.h"
#include "activation.h"
#include "neural_network.h"

const double epsilon = 1e-8;
const double beta = 0.9;
const double beta_1 = 0.9;
const double beta_2 = 0.999;

int seed;
double randn(){
  int a = 1103515245;
  int m = 2147483647;
  int c = 12345;
  seed = (a * seed + c) % m;
  double x = (double)seed/(double)m;
  return x;
}

struct NeuralNet* newNet(int n_layers, int n_neurons_per_layer[]){
    struct NeuralNet* nn = malloc(sizeof(struct NeuralNet));
    nn->n_layers = n_layers;

    nn->n_neurons_per_layer = malloc(nn->n_layers * sizeof(int));
    for(int i=0;i<n_layers;i++){
        nn->n_neurons_per_layer[i] = n_neurons_per_layer[i];
    }

    nn->w = malloc((nn->n_layers-1)*sizeof(double**));
    nn->momentum_w = malloc((nn->n_layers-1)*sizeof(double**));
    nn->momentum2_w = malloc((nn->n_layers-1)*sizeof(double**));
    nn->b = malloc((nn->n_layers-1)*sizeof(double*));
    nn->momentum_b = malloc((nn->n_layers-1)*sizeof(double*));
    nn->momentum2_b = malloc((nn->n_layers-1)*sizeof(double*));

    for(int i=0;i<nn->n_layers-1;i++){
        int n_in  = nn->n_neurons_per_layer[i] + 1;
        int n_out = nn->n_neurons_per_layer[i+1] + 1;

        nn->w[i] = malloc(n_in * sizeof(double*));
        nn->momentum_w[i] = malloc(n_in * sizeof(double*));
        nn->momentum2_w[i] = malloc(n_in * sizeof(double*));

        nn->b[i] = malloc(n_out * sizeof(double));
        nn->momentum_b[i] = malloc(n_out * sizeof(double));
        nn->momentum2_b[i] = malloc(n_out * sizeof(double));

        for(int j=0;j<n_in;j++){
            nn->w[i][j] = malloc(n_out * sizeof(double));
            nn->momentum_w[i][j] = malloc(n_out * sizeof(double));
            nn->momentum2_w[i][j] = malloc(n_out * sizeof(double));
        }
    }

    nn->delta = malloc((nn->n_layers)*sizeof(double*));
    nn->in = malloc((nn->n_layers)*sizeof(double*));
    nn->out = malloc((nn->n_layers)*sizeof(double*));
    for(int i=0;i<nn->n_layers;i++){
        int n = nn->n_neurons_per_layer[i] + 1;
        nn->in[i] = malloc(n * sizeof(double));
        nn->out[i] = malloc(n * sizeof(double));
        nn->delta[i] = malloc(n * sizeof(double));
    }

    nn->targets = malloc((nn->n_neurons_per_layer[nn->n_layers-1]+1)*sizeof(double));
    return nn;
}

void free_NN(NeuralNet* nn) {
    for(int i=0;i<nn->n_layers-1;i++){
        int n_in = nn->n_neurons_per_layer[i] + 1;
        for(int j=0;j<n_in;j++){
            free(nn->w[i][j]);
            free(nn->momentum_w[i][j]);
            free(nn->momentum2_w[i][j]);
        }
        free(nn->w[i]);
        free(nn->momentum_w[i]);
        free(nn->momentum2_w[i]);
        free(nn->b[i]);
        free(nn->momentum_b[i]);
        free(nn->momentum2_b[i]);
    }
    free(nn->w);
    free(nn->momentum_w);
    free(nn->momentum2_w);
    free(nn->b);
    free(nn->momentum_b);
    free(nn->momentum2_b);
    
    for(int i=0;i<nn->n_layers;i++){
        free(nn->in[i]);
        free(nn->out[i]);
        free(nn->delta[i]);
    }

    free(nn->in);
    free(nn->out);
    free(nn->delta);
    free(nn->targets);
    free(nn->n_neurons_per_layer);
    free(nn);
}

// Initialize standard weights, biases and Adam states
void init_nn(struct NeuralNet* nn){
    for(int k=0;k<nn->n_layers-1;k++){
        int n_in  = nn->n_neurons_per_layer[k] + 1;
        int n_out = nn->n_neurons_per_layer[k+1] + 1;

        for(int j=0;j<n_out;j++){
            nn->b[k][j] = 0.0;
            nn->momentum_b[k][j] = 0.0;
            nn->momentum2_b[k][j] = 0.0;
        }

        for(int i=0;i<n_in;i++){
            for(int j=0;j<n_out;j++){
                if (i >= 1 && j >= 1) {
                    nn->w[k][i][j] = randn();
                } else {
                    nn->w[k][i][j] = 0.0;
                }
                nn->momentum_w[k][i][j] = 0.0;
                nn->momentum2_w[k][i][j] = 0.0;
            }
        }
    }
}

void shuffle(int* arr, size_t n){
    if(n > 1){
        for(size_t i=0;i<n-1;i++){
            size_t j = i+rand()/(RAND_MAX/(n-i)+1);
            int t = arr[j];
            arr[j] = arr[i];
            arr[i] = t;
        }
    }
}

// Compute weighted sums and layer activations
void forward_propagation(struct NeuralNet* nn, char* activation_fun, char* loss){
    for(int i=0;i<nn->n_layers;i++){
        for(int j=0;j<nn->n_neurons_per_layer[i]+1;j++){
            nn->in[i][j] = 0.0;
        }
    }

    for(int k=1;k<nn->n_layers;k++){
        for(int j=1;j<nn->n_neurons_per_layer[k]+1;j++){
            nn->in[k][j] += 1.0 * nn->b[k-1][j];
        }

        for(int i=1;i<nn->n_neurons_per_layer[k-1]+1;i++){
            for(int j=1;j<nn->n_neurons_per_layer[k]+1;j++){
                nn->in[k][j] += nn->out[k-1][i] * nn->w[k-1][i][j];
            }
        }

        if(k == nn->n_layers-1){
            if(strcmp(loss, "mse") == 0){
                for(int j=1;j<nn->n_neurons_per_layer[k]+1;j++){
                    nn->out[k][j] = sigmoid(nn->in[k][j]);
                }
            }
            else if(strcmp(loss, "ce") == 0){
                // Numerically stable Softmax: subtract max to prevent exp() overflow
                double max_val = nn->in[k][1];
                for(int j=2; j<=nn->n_neurons_per_layer[k]; j++){
                    if(nn->in[k][j] > max_val) max_val = nn->in[k][j];
                }
                double deno = 0.0;
                for(int j=1; j<=nn->n_neurons_per_layer[k]; j++){
                    deno += exp(nn->in[k][j] - max_val);
                }
                for(int j=1; j<=nn->n_neurons_per_layer[k]; j++){
                    nn->out[k][j] = exp(nn->in[k][j] - max_val) / deno;
                }
            }
        } else{
            for(int j=1;j<nn->n_neurons_per_layer[k]+1;j++){
                if(strcmp(activation_fun, "sigmoid") == 0){
                    nn->out[k][j] = sigmoid(nn->in[k][j]);
                }
                else if(strcmp(activation_fun, "tanh") == 0){
                    nn->out[k][j] = tanh(nn->in[k][j]);
                }
                else if(strcmp(activation_fun, "relu") == 0){
                    nn->out[k][j] = relu(nn->in[k][j]);
                }
                else{
                    nn->out[k][j] = sigmoid(nn->in[k][j]);
                }
            }
        }
    }
}

//Compute scalar loss from cached outputs and targets
double calc_loss(struct NeuralNet* nn, char* loss) {

    double loss_val = 0.0;
    int last_layer = nn->n_layers - 1;
    int n_out = nn->n_neurons_per_layer[last_layer];

    if (strcmp(loss, "mse") == 0) {

        for (int i = 1; i <= n_out; i++) {
            loss_val +=
                0.5 *
                (nn->out[last_layer][i] - nn->targets[i]) *
                (nn->out[last_layer][i] - nn->targets[i]);
        }

    } else if (strcmp(loss, "ce") == 0) {

        // Cross-entropy from cached logits, not clipped probabilities.
        const double* z = nn->in[last_layer];

        int max_idx = 1;

        for (int i = 2; i <= n_out; i++) {
            if (z[i] > z[max_idx])
                max_idx = i;
        }

        // Separate one exp(0) term so log1p retains small positive losses.
        double sum_other = 0.0;

        for (int i = 1; i <= n_out; i++) {
            if (i != max_idx)
                sum_other += exp(z[i] - z[max_idx]);
        }

        double log_deno = log1p(sum_other);

        for (int i = 1; i <= n_out; i++) {

            if (nn->targets[i] > 0.0) {

                loss_val += nn->targets[i] *
                    ((z[max_idx] - z[i]) + log_deno);
            }
        }
    }

    return loss_val;
}


// Compute error outputs and perform a per-sample optimizer update
void back_propagation(struct NeuralNet* nn, char* activation_fun, double learning_rate, char* loss, char* opt, int itr){
    int last_layer = nn->n_layers-1;

    for(int i=1;i<nn->n_neurons_per_layer[last_layer]+1;i++){
        if(strcmp(loss, "mse") == 0){
            double grad = sigmoid_d(nn->in[last_layer][i]);
            nn->delta[last_layer][i] = grad*(nn->out[last_layer][i] - nn->targets[i]);
        }
        else if (strcmp(loss, "ce") == 0) {
            nn->delta[last_layer][i] =
                softmax_ce_delta(nn->out[last_layer], nn->targets, nn->n_neurons_per_layer[last_layer],i);
        }
    }

    for(int k=nn->n_layers-2;k>0;k--){
        for(int i=1;i<nn->n_neurons_per_layer[k]+1;i++){
            double sum = 0.0;
            for(int j=1;j<nn->n_neurons_per_layer[k+1]+1;j++){
                sum += nn->w[k][i][j] * nn->delta[k+1][j];
            }

            double grad;
            if(strcmp(activation_fun, "sigmoid") == 0)      grad = sigmoid_d(nn->in[k][i]);
            else if(strcmp(activation_fun, "tanh") == 0) grad = tanh_d(nn->in[k][i]);
            else if(strcmp(activation_fun, "relu") == 0) grad = relu_d(nn->in[k][i]);
            else                                          grad = sigmoid_d(nn->in[k][i]);

            nn->delta[k][i] = grad * sum;
        }
    }

    for(int k=0;k<nn->n_layers-1;k++){
        for(int j=1;j<nn->n_neurons_per_layer[k+1]+1;j++){
            double db = nn->delta[k+1][j] * 1.0;

            if(strcmp(opt, "sgd") == 0){
                nn->b[k][j] -= learning_rate * db;
            }
            else if(strcmp(opt, "adam") == 0){
                nn->momentum_b[k][j] = beta_1 * nn->momentum_b[k][j] + (1.0-beta_1) * db;
                nn->momentum2_b[k][j] = beta_2 * nn->momentum2_b[k][j] + (1.0-beta_2) * db * db;
                double m_cap = (double)nn->momentum_b[k][j]/(double)(1.0 - pow(beta_1, itr));
                double v_cap = (double)nn->momentum2_b[k][j]/(double)(1.0 - pow(beta_2, itr));
                if (v_cap < 0.0) v_cap = 0.0;
                nn->b[k][j] -= (learning_rate * m_cap)/(sqrt(v_cap) + epsilon);
            }
        }

        for(int i=1;i<nn->n_neurons_per_layer[k]+1;i++){
            for(int j=1;j<nn->n_neurons_per_layer[k+1]+1;j++){
                double dw = nn->delta[k+1][j] * nn->out[k][i];

                if(strcmp(opt, "sgd") == 0){
                    nn->w[k][i][j] -= learning_rate * dw;
                }
                else if(strcmp(opt, "adam") == 0){
                    nn->momentum_w[k][i][j] = beta_1 * nn->momentum_w[k][i][j] + (1.0-beta_1) * dw;
                    nn->momentum2_w[k][i][j] = beta_2 * nn->momentum2_w[k][i][j] + (1.0-beta_2) * dw * dw;
                    double m_cap = (double)nn->momentum_w[k][i][j]/(double)(1.0 - pow(beta_1, itr));
                    double v_cap = (double)nn->momentum2_w[k][i][j]/(double)(1.0 - pow(beta_2, itr));
                    if (v_cap < 0.0) v_cap = 0.0;
                    nn->w[k][i][j] -= (learning_rate * m_cap)/(sqrt(v_cap) + epsilon);
                }
            }
        }
    }
}


// Execute one standard sequential training epoch
double* model_train(struct NeuralNet* nn, double** X_train, double** y_train, double* y_train_temp, 
                    char* activation_fun, char* loss, char* opt, double learning_rate,
                    int num_samples_to_train, int itr){

    int* arr = malloc(num_samples_to_train * sizeof(int));
    for(int i=0;i<num_samples_to_train;i++) arr[i] = i;
    shuffle(arr, num_samples_to_train);

    int correct = 0;
    double loss_val = 0.0;
    int last_layer = nn->n_layers - 1;

    for(int i=0;i<num_samples_to_train;i++){
        int idx = arr[i];

        for(int j=1;j<nn->n_neurons_per_layer[0]+1;j++){
            nn->out[0][j] = X_train[idx][j-1];
        }
        for(int j=1;j<nn->n_neurons_per_layer[last_layer]+1;j++){
            nn->targets[j] = y_train[idx][j-1];
        }

        forward_propagation(nn, activation_fun, loss);
        back_propagation(nn, activation_fun, learning_rate, loss, opt, itr);
        loss_val += calc_loss(nn, loss);
            
        double max_val = (double)INT_MIN;
        int pred = -1;
        for(int j=1;j<nn->n_neurons_per_layer[last_layer]+1;j++){
            if(nn->out[last_layer][j] > max_val){
                max_val = nn->out[last_layer][j];
                pred = j-1;
            }
        }
        if(pred == (int)y_train_temp[idx]){
            correct++;
        }
    }

    free(arr);

    loss_val /=(double)num_samples_to_train;
    double accuracy = (double)correct/(double)num_samples_to_train;
    static double metrics[2];
    metrics[0] = loss_val;
    metrics[1] = accuracy;
    return metrics;
}


// Evaluate the current model without updating trainable parameters
double* model_test(struct NeuralNet* nn, double** X_test, double** y_test, double* y_test_temp, char* activation_fun, char* loss){
    int correct = 0;
    double loss_val = 0.0;
    int end = nn->n_neurons_per_layer[0];
    int last_layer = nn->n_layers - 1;

    for(int i=0;i<N_TEST_SAMPLES;i++){
        double max_val = (double)INT_MIN;
        int pred = -1;

        for(int j=1;j<=end;j++){
            nn->out[0][j] = X_test[i][j-1];
        }
        for(int j=1;j<=nn->n_neurons_per_layer[last_layer];j++){
            nn->targets[j] = y_test[i][j-1];
        }
        forward_propagation(nn, activation_fun, loss);
        loss_val += calc_loss(nn, loss);

        if (i == 0) {

            printf("[DEBUG-TEST-FP] First Sample Probabilities (Scientific):\n  ");

            for (int j = 1; j <= nn->n_neurons_per_layer[last_layer]; j++)
                printf("%.2e ", nn->out[last_layer][j]);

            printf("\n");

            printf("[DEBUG-TEST-FP] First Sample Raw Logits (z):\n  ");

            for (int j = 1; j <= nn->n_neurons_per_layer[last_layer]; j++)
                printf("%6.2f ", nn->in[last_layer][j]);

            printf("\n");
        }
            
        for(int j=1;j<=nn->n_neurons_per_layer[last_layer];j++){
            if(nn->out[last_layer][j] > max_val){
                max_val = nn->out[last_layer][j];
                pred = j-1;
            }
        }
        if(pred == (int)y_test_temp[i]){
            correct++;
        }
    }
    loss_val /= (double)N_TEST_SAMPLES;
    double accuracy = (double)correct/(double)N_TEST_SAMPLES;
    static double metrics[2];
    metrics[0] = loss_val;
    metrics[1] = accuracy;
    return metrics;
}