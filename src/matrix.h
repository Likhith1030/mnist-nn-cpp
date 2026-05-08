#pragma once
#include <vector>
#include <functional>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>

// ─────────────────────────────────────────────
//  Dense Matrix  (row-major, double precision)
// ─────────────────────────────────────────────
class Matrix {
public:
    int rows, cols;
    std::vector<double> data;   // row-major: data[r*cols + c]

    // ── Construction ────────────────────────
    Matrix() : rows(0), cols(0) {}
    Matrix(int rows, int cols, double val = 0.0)
        : rows(rows), cols(cols), data(rows * cols, val) {}

    // ── Element access ───────────────────────
    double& operator()(int r, int c)             { return data[r * cols + c]; }
    const double& operator()(int r, int c) const { return data[r * cols + c]; }

    // ── Matrix multiply  C = A @ B ───────────
    Matrix matmul(const Matrix& B) const {
        assert(cols == B.rows);
        Matrix C(rows, B.cols, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < cols; ++k) {
                double a = (*this)(i, k);
                if (a == 0.0) continue;
                for (int j = 0; j < B.cols; ++j)
                    C(i, j) += a * B(k, j);
            }
        return C;
    }

    // ── Transpose ────────────────────────────
    Matrix T() const {
        Matrix R(cols, rows);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                R(j, i) = (*this)(i, j);
        return R;
    }

    // ── Element-wise ops ─────────────────────
    Matrix operator+(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix R(rows, cols);
        for (int i = 0; i < (int)data.size(); ++i) R.data[i] = data[i] + o.data[i];
        return R;
    }
    Matrix operator-(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix R(rows, cols);
        for (int i = 0; i < (int)data.size(); ++i) R.data[i] = data[i] - o.data[i];
        return R;
    }
    Matrix operator*(const Matrix& o) const {   // hadamard
        assert(rows == o.rows && cols == o.cols);
        Matrix R(rows, cols);
        for (int i = 0; i < (int)data.size(); ++i) R.data[i] = data[i] * o.data[i];
        return R;
    }
    Matrix operator*(double s) const {
        Matrix R(rows, cols);
        for (int i = 0; i < (int)data.size(); ++i) R.data[i] = data[i] * s;
        return R;
    }
    void operator-=(const Matrix& o) {
        assert(rows == o.rows && cols == o.cols);
        for (int i = 0; i < (int)data.size(); ++i) data[i] -= o.data[i];
    }

    // ── Add bias vector [rows,1] to every column of [rows,n] ──
    Matrix add_bias(const Matrix& b) const {
        assert(b.cols == 1 && b.rows == rows);
        Matrix R(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                R(i, j) = (*this)(i, j) + b(i, 0);
        return R;
    }

    // ── Apply function element-wise ──────────
    Matrix apply(const std::function<double(double)>& f) const {
        Matrix R(rows, cols);
        for (int i = 0; i < (int)data.size(); ++i) R.data[i] = f(data[i]);
        return R;
    }

    // ── Sum over columns → [rows, 1] ─────────
    Matrix sum_cols() const {
        Matrix R(rows, 1, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                R(i, 0) += (*this)(i, j);
        return R;
    }

    // ── Softmax applied column-by-column ─────
    Matrix softmax_cols() const {
        Matrix R(rows, cols);
        for (int j = 0; j < cols; ++j) {
            double mx = (*this)(0, j);
            for (int i = 1; i < rows; ++i) mx = std::max(mx, (*this)(i, j));
            double sum = 0.0;
            for (int i = 0; i < rows; ++i) sum += std::exp((*this)(i, j) - mx);
            for (int i = 0; i < rows; ++i) R(i, j) = std::exp((*this)(i, j) - mx) / sum;
        }
        return R;
    }

    // ── Argmax over each column → vector of ints ─
    std::vector<int> argmax_cols() const {
        std::vector<int> out(cols);
        for (int j = 0; j < cols; ++j) {
            int best = 0;
            for (int i = 1; i < rows; ++i)
                if ((*this)(i, j) > (*this)(best, j)) best = i;
            out[j] = best;
        }
        return out;
    }

    // ── Factory: He-initialised random matrix ─
    static Matrix randn(int rows, int cols, double stddev, std::mt19937& rng) {
        std::normal_distribution<double> dist(0.0, stddev);
        Matrix R(rows, cols);
        for (auto& v : R.data) v = dist(rng);
        return R;
    }
};
