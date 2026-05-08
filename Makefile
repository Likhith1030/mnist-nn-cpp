CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic
SRCDIR   := src
SRCS     := $(SRCDIR)/main.cpp $(SRCDIR)/network.cpp
TARGET   := mnist_nn

.PHONY: all clean run download

all: $(TARGET)

$(TARGET): $(SRCS) $(SRCDIR)/matrix.h $(SRCDIR)/mnist_loader.h $(SRCDIR)/network.h
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS)

download:
	uv run python download_mnist.py

# Download data, build, and run
run: download all
	./$(TARGET) data/MNIST/raw

clean:
	rm -f $(TARGET) model.bin predictions.txt
