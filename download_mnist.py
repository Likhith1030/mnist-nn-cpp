#!/usr/bin/env python3
"""Download the MNIST dataset using torchvision."""

from torchvision.datasets import MNIST

MNIST(root="data", train=True, download=True)
MNIST(root="data", train=False, download=True)

print("MNIST data ready in 'data/MNIST/raw/'.")
print("Run:  make run")
