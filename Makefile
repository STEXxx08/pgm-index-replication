CXX = g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Iinclude

.PHONY: all test bench plots demo clean

all: build/test_correctness build/benchmark

build:
	mkdir -p build results

build/test_correctness: src/test_correctness.cpp include/optimal_pla.hpp include/pgm_index.hpp include/dynamic_pgm.hpp include/btree_baseline.hpp | build
	$(CXX) $(CXXFLAGS) src/test_correctness.cpp -o $@

build/benchmark: src/benchmark.cpp include/optimal_pla.hpp include/pgm_index.hpp include/dynamic_pgm.hpp include/btree_baseline.hpp | build
	$(CXX) $(CXXFLAGS) src/benchmark.cpp -o $@

test: build/test_correctness
	./build/test_correctness

bench: build/benchmark
	./build/benchmark

plots:
	python3 scripts/generate_plots.py

demo: all
	bash run_demo.sh

clean:
	rm -rf build results/*.csv results/*.png results/*.pdf
