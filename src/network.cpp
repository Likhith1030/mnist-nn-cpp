#include "network.h"
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <numeric>

// ── ReLU and its derivative ──────────────────
static inline double relu(double x)       { return x > 0.0 ? x : 0.0; }
static inline double relu_prime(double x) { return x > 0.0 ? 1.0 : 0.0; }

// ─────────────────────────────────────────────
//  Constructor — He initialisation
// ─────────────────────────────────────────────
Network::Network(int batch_size, double lr, unsigned seed)
    : batch_size(batch_size), lr(lr), rng_(seed)
{
    // He init:  std = sqrt(2 / fan_in)
    W1 = Matrix::randn(128, 784, std::sqrt(2.0 / 784),  rng_);
    b1 = Matrix(128, 1, 0.0);

    W2 = Matrix::randn(64, 128,  std::sqrt(2.0 / 128),  rng_);
    b2 = Matrix(64,  1, 0.0);

    W3 = Matrix::randn(10, 64,   std::sqrt(2.0 / 64),   rng_);
    b3 = Matrix(10,  1, 0.0);
}

// ─────────────────────────────────────────────
//  Forward pass
//  X : [784, batch]
//  returns A3 : [10, batch]  (softmax probabilities)
// ─────────────────────────────────────────────
Matrix Network::forward(const Matrix& X) {
    X_ = X;

    // Layer 1
    Z1_ = W1.matmul(X).add_bias(b1);           // [128, batch]
    A1_ = Z1_.apply(relu);                      // [128, batch]

    // Layer 2
    Z2_ = W2.matmul(A1_).add_bias(b2);         // [64, batch]
    A2_ = Z2_.apply(relu);                      // [64, batch]

    // Layer 3
    Z3_ = W3.matmul(A2_).add_bias(b3);         // [10, batch]
    A3_ = Z3_.softmax_cols();                   // [10, batch]

    return A3_;
}

// ─────────────────────────────────────────────
//  Backward pass + SGD update
//  X : [784, batch]   Y : [10, batch] one-hot
//  Returns mean cross-entropy loss for the batch.
// ─────────────────────────────────────────────
double Network::train_batch(const Matrix& X, const Matrix& Y) {
    int bs = X.cols;

    // Forward
    Matrix probs = forward(X);

    // ── Compute cross-entropy loss ────────────
    double loss = 0.0;
    for (int j = 0; j < bs; ++j)
        for (int i = 0; i < 10; ++i)
            if (Y(i, j) > 0.5)
                loss -= std::log(std::max(probs(i, j), 1e-12));
    loss /= bs;

    // ── Backprop ─────────────────────────────
    // dZ3 = A3 - Y  (softmax + cross-entropy combined gradient)
    Matrix dZ3 = probs - Y;                     // [10, batch]

    // Gradients for layer 3
    Matrix dW3 = dZ3.matmul(A2_.T()) * (1.0 / bs);  // [10, 64]
    Matrix db3 = dZ3.sum_cols()      * (1.0 / bs);  // [10,  1]

    // Propagate to layer 2
    Matrix dA2 = W3.T().matmul(dZ3);               // [64, batch]
    Matrix dZ2 = dA2 * Z2_.apply(relu_prime);       // [64, batch]

    Matrix dW2 = dZ2.matmul(A1_.T()) * (1.0 / bs); // [64, 128]
    Matrix db2 = dZ2.sum_cols()      * (1.0 / bs); // [64,  1]

    // Propagate to layer 1
    Matrix dA1 = W2.T().matmul(dZ2);               // [128, batch]
    Matrix dZ1 = dA1 * Z1_.apply(relu_prime);       // [128, batch]

    Matrix dW1 = dZ1.matmul(X_.T()) * (1.0 / bs);  // [128, 784]
    Matrix db1_grad = dZ1.sum_cols() * (1.0 / bs); // [128,  1]

    // ── SGD update ───────────────────────────
    W3 -= dW3 * lr;
    b3 -= db3 * lr;

    W2 -= dW2 * lr;
    b2 -= db2 * lr;

    W1 -= dW1 * lr;
    b1 -= db1_grad * lr;

    return loss;
}

// ─────────────────────────────────────────────
//  Accuracy evaluation
// ─────────────────────────────────────────────
double Network::accuracy(const Matrix& X, const std::vector<int>& labels) {
    // Process in chunks to avoid huge memory allocation
    int n = X.cols;
    int chunk = 512;
    int correct = 0;

    for (int start = 0; start < n; start += chunk) {
        int end = std::min(start + chunk, n);
        int sz  = end - start;

        // Extract sub-matrix columns [start, end)
        Matrix Xb(784, sz);
        for (int j = 0; j < sz; ++j)
            for (int i = 0; i < 784; ++i)
                Xb(i, j) = X(i, start + j);

        Matrix probs = forward(Xb);
        auto preds   = probs.argmax_cols();

        for (int j = 0; j < sz; ++j)
            if (preds[j] == labels[start + j]) ++correct;
    }
    return static_cast<double>(correct) / n;
}

// ─────────────────────────────────────────────
//  Single-sample prediction
// ─────────────────────────────────────────────
int Network::predict(const Matrix& x) {
    Matrix probs = forward(x);
    return probs.argmax_cols()[0];
}

// ─────────────────────────────────────────────
//  Save weights to binary file
// ─────────────────────────────────────────────
static void write_matrix(std::ofstream& f, const Matrix& m) {
    f.write(reinterpret_cast<const char*>(&m.rows), sizeof(int));
    f.write(reinterpret_cast<const char*>(&m.cols), sizeof(int));
    f.write(reinterpret_cast<const char*>(m.data.data()),
            m.rows * m.cols * sizeof(double));
}

static void read_matrix(std::ifstream& f, Matrix& m) {
    int r, c;
    f.read(reinterpret_cast<char*>(&r), sizeof(int));
    f.read(reinterpret_cast<char*>(&c), sizeof(int));
    m = Matrix(r, c);
    f.read(reinterpret_cast<char*>(m.data.data()),
           r * c * sizeof(double));
}

void Network::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file for writing: " + path);
    write_matrix(f, W1); write_matrix(f, b1);
    write_matrix(f, W2); write_matrix(f, b2);
    write_matrix(f, W3); write_matrix(f, b3);
}

void Network::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file for reading: " + path);
    read_matrix(f, W1); read_matrix(f, b1);
    read_matrix(f, W2); read_matrix(f, b2);
    read_matrix(f, W3); read_matrix(f, b3);
}
