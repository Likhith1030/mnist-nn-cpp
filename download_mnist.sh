#!/usr/bin/env bash
# Download and decompress the MNIST dataset into the data/ directory.
set -euo pipefail

DATA_DIR="data"
BASE_URL="http://yann.lecun.com/exdb/mnist"

# Mirrors if the above is slow:
# BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"

FILES=(
    "train-images-idx3-ubyte.gz"
    "train-labels-idx1-ubyte.gz"
    "t10k-images-idx3-ubyte.gz"
    "t10k-labels-idx1-ubyte.gz"
)

mkdir -p "$DATA_DIR"

for file in "${FILES[@]}"; do
    target="$DATA_DIR/${file%.gz}"
    if [ -f "$target" ]; then
        echo "  [skip] $target already exists"
        continue
    fi
    echo "  Downloading $file ..."
    curl -fsSL "$BASE_URL/$file" -o "$DATA_DIR/$file"
    echo "  Decompressing ..."
    gunzip "$DATA_DIR/$file"
done

echo ""
echo "MNIST data ready in '$DATA_DIR/'."
echo "Run:  make run"
