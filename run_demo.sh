#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  PGM-Index (VLDB 2020) Replication - Live Demo Script"
echo "============================================================"
echo ""
echo "[Step 1/4] Compiling C++17 binaries with -O3..."
make all
echo ""

echo "[Step 2/4] Running Correctness & 50,000-op Randomized Fuzz Tests..."
./build/test_correctness
echo ""

echo "[Step 3/4] Running Full Static, Scalability & Dynamic Benchmarks..."
./build/benchmark
echo ""

echo "[Step 4/4] Generating Experimental Plots..."
python3 scripts/generate_plots.py
echo ""
echo "Demo complete! CSVs and figures are in ./results/"
ls -lh results/
