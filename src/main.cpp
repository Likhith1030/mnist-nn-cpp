#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>
#include <iomanip>
#include <chrono>

#include "matrix.h"
#include "mnist_loader.h"
#include "network.h"

// ── ASCII art rendering of a 28×28 digit ─────
static void print_digit(const Matrix& X, int sample_col) {
    for (int row = 0; row < 28; ++row) {
        for (int col = 0; col < 28; ++col) {
            double v = X(row * 28 + col, sample_col);
            if      (v > 0.75) std::cout << "##";
            else if (v > 0.50) std::cout << "++";
            else if (v > 0.25) std::cout << "--";
            else                std::cout << "  ";
        }
        std::cout << "\n";
    }
}

// ── Shuffle column indices ────────────────────
static std::vector<int> shuffle_indices(int n, std::mt19937& rng) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    return idx;
}

// ── Extract a sub-batch by column indices ─────
static Matrix gather_cols(const Matrix& M, const std::vector<int>& idx,
                           int start, int end) {
    int sz = end - start;
    Matrix out(M.rows, sz);
    for (int j = 0; j < sz; ++j)
        for (int i = 0; i < M.rows; ++i)
            out(i, j) = M(i, idx[start + j]);
    return out;
}

int main(int argc, char* argv[]) {

    // ── Parse optional data directory arg ────
    std::string data_dir = "data/MNIST/raw";
    if (argc > 1) data_dir = argv[1];

    std::string train_images = data_dir + "/train-images-idx3-ubyte";
    std::string train_labels = data_dir + "/train-labels-idx1-ubyte";
    std::string test_images  = data_dir + "/t10k-images-idx3-ubyte";
    std::string test_labels  = data_dir + "/t10k-labels-idx1-ubyte";

    // ── Hyper-parameters ─────────────────────
    const int    EPOCHS      = 20;
    const int    BATCH_SIZE  = 64;
    const double LR          = 0.05;
    const int    PREVIEW_N   = 20;   // samples to show in predictions.txt

    std::cout << "╔══════════════════════════════════════════╗\n"
              << "║    MNIST Feedforward Neural Network      ║\n"
              << "║    Architecture: 784→128→64→10           ║\n"
              << "║    Activation: ReLU / Softmax            ║\n"
              << "╚══════════════════════════════════════════╝\n\n";

    // ── Load data ────────────────────────────
    std::cout << "Loading MNIST data from '" << data_dir << "' ...\n";
    mnist::Dataset train, test;
    try {
        train = mnist::load(train_images, train_labels);
        test  = mnist::load(test_images,  test_labels);
    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << "\n"
                  << "Run 'uv run python download_mnist.py' first to fetch the data.\n";
        return 1;
    }
    std::cout << "  Train samples : " << train.n_samples << "\n"
              << "  Test  samples : " << test.n_samples  << "\n\n";

    // ── Build network ─────────────────────────
    Network net(BATCH_SIZE, LR);

    std::mt19937 rng(123);
    int n_batches = (train.n_samples + BATCH_SIZE - 1) / BATCH_SIZE;

    std::cout << std::left
              << std::setw(6)  << "Epoch"
              << std::setw(14) << "Train Loss"
              << std::setw(14) << "Train Acc"
              << std::setw(14) << "Test Acc"
              << "Time(s)\n"
              << std::string(62, '-') << "\n";

    for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
        auto t0 = std::chrono::steady_clock::now();

        // Shuffle training data each epoch
        auto idx = shuffle_indices(train.n_samples, rng);
        double epoch_loss = 0.0;

        for (int b = 0; b < n_batches; ++b) {
            int start = b * BATCH_SIZE;
            int end   = std::min(start + BATCH_SIZE, train.n_samples);

            Matrix Xb = gather_cols(train.X, idx, start, end);
            Matrix Yb = gather_cols(train.Y, idx, start, end);

            epoch_loss += net.train_batch(Xb, Yb);
        }
        epoch_loss /= n_batches;

        auto t1  = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        double train_acc = net.accuracy(train.X, train.labels);
        double test_acc  = net.accuracy(test.X,  test.labels);

        std::cout << std::setw(6)  << epoch
                  << std::setw(14) << std::fixed << std::setprecision(4) << epoch_loss
                  << std::setw(14) << std::fixed << std::setprecision(4) << train_acc
                  << std::setw(14) << std::fixed << std::setprecision(4) << test_acc
                  << std::fixed    << std::setprecision(2) << elapsed << "\n";
        std::cout.flush();
    }

    // ── Save model weights ────────────────────
    net.save("model.bin");
    std::cout << "\nModel saved to model.bin\n";

    // ── Sample predictions ────────────────────
    std::ofstream pf("predictions.txt");
    pf << "Sample Predictions on Test Set\n"
       << std::string(40, '=') << "\n\n";

    int correct_preview = 0;
    for (int s = 0; s < PREVIEW_N; ++s) {
        // Extract single sample column
        Matrix xs(784, 1);
        for (int i = 0; i < 784; ++i) xs(i, 0) = test.X(i, s);

        int pred  = net.predict(xs);
        int truth = test.labels[s];
        bool ok   = (pred == truth);
        if (ok) ++correct_preview;

        pf << "Sample #" << std::setw(3) << (s + 1)
           << "  |  True: " << truth
           << "  |  Pred: " << pred
           << "  |  " << (ok ? "✓ CORRECT" : "✗ WRONG") << "\n";
    }
    pf << "\n" << std::string(40, '-') << "\n"
       << "Correct: " << correct_preview << " / " << PREVIEW_N << "\n";
    pf.close();

    std::cout << "\nSample predictions saved to predictions.txt\n";

    // ── Print ASCII previews to console ──────
    std::cout << "\n── First 5 test predictions (ASCII art) ──\n";
    for (int s = 0; s < 5; ++s) {
        Matrix xs(784, 1);
        for (int i = 0; i < 784; ++i) xs(i, 0) = test.X(i, s);
        int pred  = net.predict(xs);
        int truth = test.labels[s];
        std::cout << "\n[Sample " << s + 1 << "]  True=" << truth
                  << "  Pred=" << pred
                  << (pred == truth ? "  ✓" : "  ✗") << "\n";
        print_digit(test.X, s);
    }

    std::cout << "\nDone.\n";
    return 0;
}
