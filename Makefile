CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic
SRCDIR   := src
SRCS     := $(SRCDIR)/main.cpp $(SRCDIR)/network.cpp
TARGET   := mnist_nn

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRCS) $(SRCDIR)/matrix.h $(SRCDIR)/mnist_loader.h $(SRCDIR)/network.h
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS)

# Download data, build, and run
run: all
	./$(TARGET) data

clean:
	rm -f $(TARGET) model.bin predictions.txt
