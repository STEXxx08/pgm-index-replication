# PGM-Index (VLDB 2020) Replication

A from-scratch C++17 replication and experimental evaluation of:

> **Paolo Ferragina and Giorgio Vinciguerra.** *"The PGM-index: a fully-dynamic compressed learned index with provable worst-case bounds."* Proceedings of the VLDB Endowment (PVLDB), Vol. 13, No. 8, pp. 1162–1175, 2020.  
> Official PDF: https://www.vldb.org/pvldb/vol13/p1162-ferragina.pdf

## Project Structure

```text
pgm-index-replication/
├── include/
│   ├── optimal_pla.hpp      # O(n) streaming convex-hull Optimal ε-PLA (O'Rourke 1981)
│   ├── pgm_index.hpp        # Static Recursive PGM-Index (lookup, lower_bound, range_query)
│   ├── dynamic_pgm.hpp      # Dynamic PGM-Index (Bentley-Saxe logarithmic dynamization + tombstones)
│   └── btree_baseline.hpp   # Cache-friendly B+-Tree baseline (B = 64, bulk-load & dynamic ops)
├── src/
│   ├── test_correctness.cpp # Unit tests, edge cases, ε-bound verification & 50K-op fuzz test vs std::map
│   └── benchmark.cpp        # Static Pareto, scalability (100K–5M keys), and dynamic workload benchmarks
├── scripts/
│   └── generate_plots.py    # Publication-grade matplotlib visualizations from benchmark CSVs
├── results/                 # Generated CSV datasets and PNG figures
├── Makefile                 # Build, test, benchmark, and plot targets
├── run_demo.sh              # One-command live demo script
└── README.md
```

## Dependencies

- **C++ Compiler**: `g++` (GCC 9+ with C++17 support and `__int128_t`)
- **Python 3** (for plotting only): `pandas`, `numpy`, `matplotlib`

Zero external C++ libraries are required.

## Quick Start

```bash
# 1. Build all binaries with -O3
make all

# 2. Run unit tests, ε-bound invariant checks, and 50,000-op randomized fuzz tests
make test

# 3. Run full static, scalability, and dynamic benchmarks (outputs CSVs to results/)
make bench

# 4. Generate all experimental plots (outputs PNGs to results/)
make plots

# Or run the entire end-to-end demo in one command:
make demo
```

## Key Replicated Results (2M 64-bit Keys)

| Dataset | Method | Index Size | Point Lookup | Range-100 Query |
| :--- | :--- | ---: | ---: | ---: |
| Uniform | **PGM-Index (ε=64)** | **3.4 KB** | **112.1 ns** | **169.9 ns** |
| Uniform | B+-Tree (B=64) | 501.5 KB (146.6×) | 232.0 ns (2.07×) | 357.7 ns (2.10×) |
| Uniform | Binary Search | 0 KB | 218.7 ns (1.95×) | 282.0 ns (1.66×) |
| Uniform | `std::map` (RB-Tree) | 61.0 MB (18,265×) | 1,054.7 ns (9.41×) | 2,547.0 ns (14.99×) |
| Lognormal | **PGM-Index (ε=64)** | **4.6 KB** | **176.1 ns** | **266.9 ns** |
| Lognormal | B+-Tree (B=64) | 485.1 KB (106.1×) | 308.9 ns (1.75×) | 576.3 ns (2.16×) |

## License & Citation

Original implementation authored for a graduate/undergraduate Database Systems course project. Please cite Ferragina & Vinciguerra (PVLDB 2020) when referencing the PGM-index algorithm.
