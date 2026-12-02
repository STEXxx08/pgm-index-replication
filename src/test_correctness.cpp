#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <vector>

#include "btree_baseline.hpp"
#include "dynamic_pgm.hpp"
#include "optimal_pla.hpp"
#include "pgm_index.hpp"

using namespace pgm;

static void test_static_pgm_distribution(const std::string& name,
                                         const std::vector<uint64_t>& keys,
                                         size_t eps) {
    PGMIndex<uint64_t> idx(eps, 4);
    idx.build(keys);
    auto st = idx.stats();

    // 1. Check provable worst-case error invariant (epsilon + 1 due to integer intercept rounding)
    size_t max_err = idx.max_observed_error(keys);
    assert(max_err <= eps + 1 && "PGM leaf prediction error exceeded epsilon + 1!");

    // 2. Check exact lower_bound on all sampled existing keys and between-keys
    std::mt19937_64 rng(42);
    size_t step = std::max<size_t>(1, keys.size() / 5000);
    for (size_t i = 0; i < keys.size(); i += step) {
        uint64_t k = keys[i];
        size_t got = idx.lower_bound(keys, k);
        size_t expected = static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), k) - keys.begin());
        assert(got == expected);
        assert(idx.contains(keys, k));

        // Probe k - 1 and k + 1
        if (k > 0) {
            size_t g1 = idx.lower_bound(keys, k - 1);
            size_t e1 = static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), k - 1) - keys.begin());
            assert(g1 == e1);
        }
        size_t g2 = idx.lower_bound(keys, k + 1);
        size_t e2 = static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), k + 1) - keys.begin());
        assert(g2 == e2);
    }

    // 3. Check boundary keys (0, max)
    assert(idx.lower_bound(keys, 0) == static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), 0ULL) - keys.begin()));
    assert(idx.lower_bound(keys, UINT64_MAX - 1) ==
           static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), UINT64_MAX - 1) - keys.begin()));

    // 4. Check range queries
    for (int q = 0; q < 200; ++q) {
        size_t i1 = rng() % keys.size();
        size_t i2 = std::min(keys.size() - 1, i1 + (rng() % 500));
        uint64_t lo = keys[i1];
        uint64_t hi = keys[i2];
        std::vector<uint64_t> out;
        size_t cnt = idx.range_query(keys, lo, hi, &out);
        auto it1 = std::lower_bound(keys.begin(), keys.end(), lo);
        auto it2 = std::upper_bound(keys.begin(), keys.end(), hi);
        assert(cnt == static_cast<size_t>(it2 - it1));
        assert(out.size() == cnt);
    }

    std::cout << "[PASS] Static PGM (" << name << ", eps=" << eps
              << "): n=" << keys.size() << ", segs=" << st.leaf_segments
              << ", levels=" << st.num_levels << ", max_err=" << max_err
              << ", bytes=" << st.index_bytes << "\n";
}

static void test_edge_cases() {
    // Empty, single element, duplicates, extreme gaps
    {
        std::vector<uint64_t> empty;
        PGMIndex<uint64_t> idx(16);
        idx.build(empty);
        assert(idx.lower_bound(empty, 10) == 0);
        assert(!idx.contains(empty, 10));
    }
    {
        std::vector<uint64_t> single = {123456789ULL};
        PGMIndex<uint64_t> idx(16);
        idx.build(single);
        assert(idx.contains(single, 123456789ULL));
        assert(!idx.contains(single, 123456788ULL));
        assert(idx.lower_bound(single, 0) == 0);
        assert(idx.lower_bound(single, 999999999ULL) == 1);
    }
    {
        // Heavy duplicates
        std::vector<uint64_t> dups;
        for (int i = 0; i < 1000; ++i) {
            for (int r = 0; r < 5; ++r) dups.push_back(static_cast<uint64_t>(i * 10));
        }
        test_static_pgm_distribution("Duplicates", dups, 16);
    }
    std::cout << "[PASS] Edge cases (empty, single, heavy duplicates)\n";
}

static void test_dynamic_pgm_and_btree_fuzz() {
    std::mt19937_64 rng(2026);
    std::map<uint64_t, uint64_t> oracle;
    DynamicPGMIndex<uint64_t, uint64_t> dpgm(32, 4, 128, 4);
    BPlusTree<uint64_t, uint64_t> btree;

    // Initial bulk load of 10,000 sorted items
    std::vector<std::pair<uint64_t, uint64_t>> init_items;
    init_items.reserve(10000);
    uint64_t cur = 100;
    for (size_t i = 0; i < 10000; ++i) {
        cur += 1 + (rng() % 50);
        init_items.emplace_back(cur, i * 3 + 7);
        oracle[cur] = i * 3 + 7;
    }
    dpgm.bulk_load(init_items);
    btree.bulk_load(init_items);

    // 50,000 randomized mixed operations: insert, update, delete, lookup, range_query
    for (int op = 0; op < 50000; ++op) {
        int r = static_cast<int>(rng() % 100);
        uint64_t k = rng() % 600000;
        if (r < 45) {
            // Insert or update
            uint64_t v = rng();
            oracle[k] = v;
            dpgm.insert(k, v);
            btree.insert(k, v);
        } else if (r < 65) {
            // Erase
            oracle.erase(k);
            dpgm.erase(k);
            btree.erase(k);
        } else if (r < 95) {
            // Point lookup
            auto o_it = oracle.find(k);
            auto d_res = dpgm.find(k);
            auto b_res = btree.find(k);
            if (o_it == oracle.end()) {
                assert(!d_res.has_value());
                assert(!b_res.has_value());
            } else {
                assert(d_res.has_value() && *d_res == o_it->second);
                assert(b_res.has_value() && *b_res == o_it->second);
            }
        } else {
            // Range query
            uint64_t hi = k + (rng() % 2000);
            auto d_vec = dpgm.range_query(k, hi);
            std::vector<std::pair<uint64_t, uint64_t>> b_vec;
            btree.range_query(k, hi, &b_vec);

            std::vector<std::pair<uint64_t, uint64_t>> o_vec;
            for (auto it = oracle.lower_bound(k); it != oracle.end() && it->first <= hi; ++it) {
                o_vec.emplace_back(it->first, it->second);
            }
            assert(d_vec == o_vec);
            assert(b_vec == o_vec);
        }
    }

    auto st = dpgm.stats();
    std::cout << "[PASS] Dynamic PGM & B+-Tree 50,000-op fuzz test vs std::map "
              << "(final live keys=" << oracle.size()
              << ", DPGM active_levels=" << st.active_levels
              << ", DPGM merges=" << st.total_merges
              << ", DPGM index_bytes=" << st.index_bytes << ")\n";
}

int main() {
    std::cout << "=== PGM-Index (VLDB 2020) Correctness Validation Suite ===\n";
    test_edge_cases();

    std::mt19937_64 rng(12345);
    const size_t N = 200000;

    // 1. Uniform distribution
    {
        std::vector<uint64_t> keys(N);
        std::uniform_int_distribution<uint64_t> dist(0, 1ULL << 40);
        for (auto& k : keys) k = dist(rng);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (size_t eps : {16, 64, 256}) {
            test_static_pgm_distribution("Uniform", keys, eps);
        }
    }

    // 2. Lognormal (highly skewed) distribution
    {
        std::vector<uint64_t> keys(N);
        std::lognormal_distribution<double> dist(0.0, 2.0);
        for (auto& k : keys) {
            double v = dist(rng) * 1e6;
            if (v > 1e15) v = 1e15;
            k = static_cast<uint64_t>(v);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (size_t eps : {16, 64, 256}) {
            test_static_pgm_distribution("Lognormal", keys, eps);
        }
    }

    // 3. Clustered / bursty timestamps
    {
        std::vector<uint64_t> keys;
        keys.reserve(N);
        uint64_t base = 1700000000ULL;
        for (size_t i = 0; i < N; ++i) {
            if (i % 1000 == 0) base += 1000000ULL + (rng() % 5000000ULL);
            base += 1 + (rng() % 15);
            keys.push_back(base);
        }
        test_static_pgm_distribution("Clustered-Timestamps", keys, 64);
    }

    test_dynamic_pgm_and_btree_fuzz();
    std::cout << "=== ALL CORRECTNESS TESTS PASSED ===\n";
    return 0;
}
