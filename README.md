# MNIST Neural Network in C++

A feedforward neural network trained on the MNIST handwritten digit dataset, implemented from scratch in C++ with no external dependencies.

---

## Architecture

```
Input (784)  →  Dense (128, ReLU)  →  Dense (64, ReLU)  →  Output (10, Softmax)
```

| Layer   | Neurons | Activation | Parameters  |
|---------|---------|------------|-------------|
| Input   | 784     | —          | —           |
| Hidden1 | 128     | ReLU       | 100,480     |
| Hidden2 | 64      | ReLU       | 8,256       |
| Output  | 10      | Softmax    | 650         |
| **Total** | —     | —          | **109,386** |

- **Loss**: Cross-entropy  
- **Optimizer**: Mini-batch SGD  
- **Weight init**: He initialisation  
- **Expected test accuracy**: ~97–98% after 20 epochs  

---

## Project Layout

```
mnist-nn-cpp/
├── src/
│   ├── matrix.h          # Dense matrix class (matmul, transpose, activations)
│   ├── mnist_loader.h    # MNIST .idx binary parser
│   ├── network.h         # Network declaration
│   ├── network.cpp       # Forward pass, backprop, SGD, save/load
│   └── main.cpp          # Training loop, evaluation, predictions
├── data/                 # MNIST binary files go here (git-ignored)
├── download_mnist.py     # Download MNIST via torchvision
├── pyproject.toml
├── Makefile
└── README.md
```

---

## Requirements

- **C++17** compiler (g++ or clang++)
- **[uv](https://github.com/astral-sh/uv)** — Python package manager (`torchvision` is installed automatically)

---

## Quick Start

### 1. Download MNIST data
```bash
uv run python download_mnist.py
```

### 2. Build
```bash
make
```

### 3. Train and evaluate
```bash
./mnist_nn          # uses data/ by default
# or
./mnist_nn /path/to/data
```

A single command does all three (download → build → run):
```bash
make run
```

---

## Output

During training you'll see a table like:

```
Epoch  Train Loss    Train Acc     Test Acc      Time(s)
--------------------------------------------------------------
1      0.4821        0.8612        0.8734        12.31
5      0.1203        0.9645        0.9612        11.89
10     0.0721        0.9801        0.9762        11.94
20     0.0431        0.9887        0.9801        12.01
```

After training:
- `model.bin` — saved weights (reload with `net.load("model.bin")`)
- `predictions.txt` — predicted vs true labels for the first 20 test samples
- ASCII art renders of the first 5 test digits in the terminal

---

## Implementation Notes

### Forward Pass
```
Z1 = W1 · X + b1        A1 = ReLU(Z1)
Z2 = W2 · A1 + b2       A2 = ReLU(Z2)
Z3 = W3 · A2 + b3       A3 = Softmax(Z3)
```

### Backward Pass (cross-entropy + softmax gradient combined)
```
dZ3 = A3 − Y
dW3 = dZ3 · A2ᵀ / N
dZ2 = (W3ᵀ · dZ3) ⊙ ReLU'(Z2)
dW2 = dZ2 · A1ᵀ / N
dZ1 = (W2ᵀ · dZ2) ⊙ ReLU'(Z1)
dW1 = dZ1 · Xᵀ / N
```

---

## Tuning

Edit the constants at the top of `src/main.cpp`:

| Constant     | Default | Effect                            |
|--------------|---------|-----------------------------------|
| `EPOCHS`     | 20      | More epochs → higher accuracy     |
| `BATCH_SIZE` | 64      | Smaller → noisier but often better|
| `LR`         | 0.05    | Tune if loss diverges or stalls   |
