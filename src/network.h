#pragma once
#include "matrix.h"
#include <random>
#include <vector>
#include <string>

// ─────────────────────────────────────────────────────────────
//  FeedForward Neural Network
//
//  Architecture:  Input(784) → Dense(128,ReLU) → Dense(64,ReLU)
//                           → Dense(10, Softmax)
//
//  Loss:     Cross-entropy
//  Optimizer: Mini-batch SGD
// ─────────────────────────────────────────────────────────────
class Network {
public:
    // Hyper-parameters
    int    batch_size;
    double lr;          // learning rate

    // ── Layer weights & biases ───────────────
    //   Layer 1: [128, 784]  weights,  [128, 1]  bias
    //   Layer 2: [64,  128]  weights,  [64,  1]  bias
    //   Layer 3: [10,   64]  weights,  [10,  1]  bias
    Matrix W1, b1;
    Matrix W2, b2;
    Matrix W3, b3;

    // ── Constructor ──────────────────────────
    Network(int batch_size = 64, double lr = 0.1, unsigned seed = 42);

    // ── Forward pass → returns predicted probabilities [10, batch] ──
    Matrix forward(const Matrix& X);

    // ── Backward pass + parameter update ─────
    //  X : [784, batch]   inputs for this mini-batch
    //  Y : [10,  batch]   one-hot ground-truth labels
    double train_batch(const Matrix& X, const Matrix& Y);

    // ── Evaluate accuracy on a dataset ───────
    //  X : [784, n]   Y_labels: raw int labels
    double accuracy(const Matrix& X, const std::vector<int>& labels);

    // ── Predict single sample [784, 1] → class index ──
    int predict(const Matrix& x);

    // ── Save / load weights ───────────────────
    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    std::mt19937 rng_;

    // Cache for backprop
    Matrix Z1_, A1_;
    Matrix Z2_, A2_;
    Matrix Z3_, A3_;
    Matrix X_;          // input saved for dW1
};
