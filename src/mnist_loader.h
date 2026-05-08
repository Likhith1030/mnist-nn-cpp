#pragma once
#include "matrix.h"
#include <fstream>
#include <string>
#include <stdexcept>

// MNIST .idx binary format:
//   Images: magic(4B) | num_items(4B) | rows(4B) | cols(4B) | pixels...
//   Labels: magic(4B) | num_items(4B) | labels...
// All integers are big-endian.

namespace mnist {

// Read a big-endian 32-bit integer from the stream.
static int read_int(std::ifstream& f) {
    unsigned char buf[4];
    f.read(reinterpret_cast<char*>(buf), 4);
    return (buf[0] << 24) | (buf[1] << 16) | (buf[2] << 8) | buf[3];
}

struct Dataset {
    Matrix X;   // [784, n_samples]  — pixel values in [0, 1]
    Matrix Y;   // [10,  n_samples]  — one-hot labels
    std::vector<int> labels;  // raw label integers for display
    int n_samples;
};

// Load MNIST images and labels from .idx files.
// Returns a Dataset ready for mini-batch training.
Dataset load(const std::string& images_path,
             const std::string& labels_path,
             int max_samples = -1) {

    // ── Images ───────────────────────────────
    std::ifstream img_f(images_path, std::ios::binary);
    if (!img_f.is_open())
        throw std::runtime_error("Cannot open images file: " + images_path);

    int magic_img = read_int(img_f);
    if (magic_img != 2051)
        throw std::runtime_error("Bad magic number in images file");

    int n_images = read_int(img_f);
    int n_rows   = read_int(img_f);
    int n_cols   = read_int(img_f);
    int n_pixels = n_rows * n_cols;  // 784

    if (max_samples > 0 && max_samples < n_images) n_images = max_samples;

    // ── Labels ───────────────────────────────
    std::ifstream lbl_f(labels_path, std::ios::binary);
    if (!lbl_f.is_open())
        throw std::runtime_error("Cannot open labels file: " + labels_path);

    int magic_lbl = read_int(lbl_f);
    if (magic_lbl != 2049)
        throw std::runtime_error("Bad magic number in labels file");

    int n_labels = read_int(lbl_f);
    (void)n_labels;

    // ── Fill Dataset ─────────────────────────
    Dataset ds;
    ds.n_samples = n_images;
    ds.X = Matrix(n_pixels, n_images, 0.0);
    ds.Y = Matrix(10,       n_images, 0.0);
    ds.labels.resize(n_images);

    std::vector<unsigned char> pixel_buf(n_pixels);
    for (int s = 0; s < n_images; ++s) {
        img_f.read(reinterpret_cast<char*>(pixel_buf.data()), n_pixels);
        for (int p = 0; p < n_pixels; ++p)
            ds.X(p, s) = pixel_buf[p] / 255.0;

        unsigned char lbl;
        lbl_f.read(reinterpret_cast<char*>(&lbl), 1);
        ds.labels[s] = lbl;
        ds.Y(lbl, s) = 1.0;   // one-hot
    }

    return ds;
}

} // namespace mnist
