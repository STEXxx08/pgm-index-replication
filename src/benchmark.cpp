#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "btree_baseline.hpp"
#include "dynamic_pgm.hpp"
#include "pgm_index.hpp"

using namespace pgm;
using Clock = std::chrono::high_resolution_clock;

static std::vector<uint64_t> generate_dataset(const std::string& name, size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint64_t> keys;
    keys.reserve(n);

    if (name == "Uniform") {
        std::uniform_int_distribution<uint64_t> dist(0, 1ULL << 44);
        for (size_t i = 0; i < n; ++i) keys.push_back(dist(rng));
    } else if (name == "Normal") {
        std::normal_distribution<double> dist(1e11, 2e10);
        for (size_t i = 0; i < n; ++i) {
            double v = dist(rng);
            if (v < 0) v = 0;
            keys.push_back(static_cast<uint64_t>(v));
        }
    } else if (name == "Lognormal") {
        std::lognormal_distribution<double> dist(0.0, 1.8);
        for (size_t i = 0; i < n; ++i) {
            double v = dist(rng) * 1e7;
            if (v > 1e15) v = 1e15;
            keys.push_back(static_cast<uint64_t>(v));
        }
    } else if (name == "Clustered_TS") {
        // Simulates real-world bursty IoT/web-log timestamps with variable-gap clusters
        uint64_t base = 1700000000000ULL;
        for (size_t i = 0; i < n; ++i) {
            if (i % 500 == 0) base += 500000ULL + (rng() % 2000000ULL);
            base += 1 + (rng() % 20);
            keys.push_back(base);
        }
    }

    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

template <typename Fn>
static double measure_ns_per_op(Fn&& fn, size_t ops) {
    auto t0 = Clock::now();
    volatile uint64_t sink = fn();
    auto t1 = Clock::now();
    (void)sink;
    double elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return elapsed_ns / static_cast<double>(ops);
}

static void run_static_pareto_benchmark(const std::string& out_csv) {
    std::ofstream ofs(out_csv);
    ofs << "dataset,method,epsilon,n_keys,index_bytes,leaf_segments,levels,build_ms,lookup_ns,range100_ns\n";

    const size_t N = 2000000;
    const size_t NUM_QUERIES = 300000;
    const size_t NUM_RANGE = 50000;
    const std::vector<std::string> datasets = {"Uniform", "Normal", "Lognormal", "Clustered_TS"};
    const std::vector<size_t> epsilons = {8, 16, 32, 64, 128, 256, 512, 1024};

    for (const auto& ds : datasets) {
        std::cout << "[Static Pareto] Generating " << ds << " (target N=" << N << ")...\n";
        auto keys = generate_dataset(ds, N, 202601);
        const size_t actual_n = keys.size();

        std::mt19937_64 qrng(999);
        std::vector<uint64_t> queries(NUM_QUERIES);
        for (size_t i = 0; i < NUM_QUERIES; ++i) {
            queries[i] = keys[qrng() % actual_n];
        }
        std::vector<std::pair<uint64_t, uint64_t>> ranges(NUM_RANGE);
        for (size_t i = 0; i < NUM_RANGE; ++i) {
            size_t idx = qrng() % (actual_n - 101);
            ranges[i] = {keys[idx], keys[idx + 100]};
        }

        // 1. Binary Search baseline (0 extra index bytes)
        double bs_lookup_ns = measure_ns_per_op([&]() {
            uint64_t acc = 0;
            for (uint64_t q : queries) {
                auto it = std::lower_bound(keys.begin(), keys.end(), q);
                acc += static_cast<uint64_t>(it - keys.begin());
            }
            return acc;
        }, NUM_QUERIES);

        double bs_range_ns = measure_ns_per_op([&]() {
            uint64_t acc = 0;
            for (const auto& r : ranges) {
                auto it = std::lower_bound(keys.begin(), keys.end(), r.first);
                while (it != keys.end() && *it <= r.second) {
                    acc += *it;
                    ++it;
                }
            }
            return acc;
        }, NUM_RANGE);

        ofs << ds << ",BinarySearch,0," << actual_n << ",0,0,0,0.0,"
            << std::fixed << std::setprecision(2) << bs_lookup_ns << "," << bs_range_ns << "\n";

        // 2. B+-Tree baseline (bulk loaded)
        std::vector<std::pair<uint64_t, uint64_t>> kv;
        kv.reserve(actual_n);
        for (size_t i = 0; i < actual_n; ++i) kv.emplace_back(keys[i], i);

        BPlusTree<uint64_t, uint64_t> btree;
        auto bt0 = Clock::now();
        btree.bulk_load(kv);
        double bt_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - bt0).count();
        auto bt_st = btree.stats();

        double bt_lookup_ns = measure_ns_per_op([&]() {
            uint64_t acc = 0;
            for (uint64_t q : queries) {
                auto res = btree.find(q);
                if (res) acc += *res;
            }
            return acc;
        }, NUM_QUERIES);

        double bt_range_ns = measure_ns_per_op([&]() {
            uint64_t acc = 0;
            for (const auto& r : ranges) {
                acc += btree.range_query(r.first, r.second, nullptr);
            }
            return acc;
        }, NUM_RANGE);

        ofs << ds << ",BPlusTree,0," << actual_n << "," << bt_st.index_bytes << ","
            << bt_st.num_leaf_nodes << ",3," << bt_build_ms << ","
            << bt_lookup_ns << "," << bt_range_ns << "\n";

        // 3. std::map (Red-Black Tree) baseline on Uniform & Lognormal
        if (ds == "Uniform" || ds == "Lognormal") {
            std::map<uint64_t, uint64_t> rbtree;
            auto mt0 = Clock::now();
            for (const auto& p : kv) rbtree.emplace_hint(rbtree.end(), p.first, p.second);
            double map_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - mt0).count();
            // Red-Black tree node overhead: ~32 bytes per node (3 ptrs + color) excluding key+val
            size_t map_index_bytes = actual_n * 32;

            double map_lookup_ns = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (uint64_t q : queries) {
                    auto it = rbtree.find(q);
                    if (it != rbtree.end()) acc += it->second;
                }
                return acc;
            }, NUM_QUERIES);

            double map_range_ns = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (const auto& r : ranges) {
                    for (auto it = rbtree.lower_bound(r.first); it != rbtree.end() && it->first <= r.second; ++it) {
                        acc += it->second;
                    }
                }
                return acc;
            }, NUM_RANGE);

            ofs << ds << ",StdMap,0," << actual_n << "," << map_index_bytes << ",0,21,"
                << map_build_ms << "," << map_lookup_ns << "," << map_range_ns << "\n";
        }

        // 4. PGM-Index across epsilon values
        for (size_t eps : epsilons) {
            PGMIndex<uint64_t> pgm(eps, 4);
            auto pt0 = Clock::now();
            pgm.build(keys);
            double p_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - pt0).count();
            auto st = pgm.stats();

            double p_lookup_ns = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (uint64_t q : queries) {
                    acc += pgm.lower_bound(keys, q);
                }
                return acc;
            }, NUM_QUERIES);

            double p_range_ns = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (const auto& r : ranges) {
                    acc += pgm.range_query(keys, r.first, r.second, nullptr);
                }
                return acc;
            }, NUM_RANGE);

            ofs << ds << ",PGMIndex," << eps << "," << actual_n << "," << st.index_bytes << ","
                << st.leaf_segments << "," << st.num_levels << "," << p_build_ms << ","
                << p_lookup_ns << "," << p_range_ns << "\n";
        }
    }
    std::cout << "[Static Pareto] Saved to " << out_csv << "\n";
}

static void run_scalability_benchmark(const std::string& out_csv) {
    std::ofstream ofs(out_csv);
    ofs << "dataset,method,n_keys,index_bytes,leaf_segments,build_ms,lookup_ns\n";

    const std::vector<size_t> sizes = {100000, 500000, 1000000, 2000000, 5000000};
    const std::vector<std::string> datasets = {"Uniform", "Lognormal"};
    const size_t NUM_QUERIES = 200000;

    for (const auto& ds : datasets) {
        for (size_t n : sizes) {
            std::cout << "[Scalability] " << ds << " N=" << n << "...\n";
            auto keys = generate_dataset(ds, n, 7777);
            size_t actual_n = keys.size();

            std::mt19937_64 qrng(4242);
            std::vector<uint64_t> queries(NUM_QUERIES);
            for (size_t i = 0; i < NUM_QUERIES; ++i) queries[i] = keys[qrng() % actual_n];

            // PGM (eps = 64)
            PGMIndex<uint64_t> pgm(64, 4);
            auto t0 = Clock::now();
            pgm.build(keys);
            double p_build = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            auto pst = pgm.stats();
            double p_lat = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (uint64_t q : queries) acc += pgm.lower_bound(keys, q);
                return acc;
            }, NUM_QUERIES);
            ofs << ds << ",PGMIndex_64," << actual_n << "," << pst.index_bytes << ","
                << pst.leaf_segments << "," << std::fixed << std::setprecision(2)
                << p_build << "," << p_lat << "\n";

            // Binary Search
            double bs_lat = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (uint64_t q : queries) {
                    acc += static_cast<uint64_t>(std::lower_bound(keys.begin(), keys.end(), q) - keys.begin());
                }
                return acc;
            }, NUM_QUERIES);
            ofs << ds << ",BinarySearch," << actual_n << ",0,0,0.0," << bs_lat << "\n";

            // B+-Tree
            std::vector<std::pair<uint64_t, uint64_t>> kv;
            kv.reserve(actual_n);
            for (size_t i = 0; i < actual_n; ++i) kv.emplace_back(keys[i], i);
            BPlusTree<uint64_t, uint64_t> btree;
            auto bt0 = Clock::now();
            btree.bulk_load(kv);
            double bt_build = std::chrono::duration<double, std::milli>(Clock::now() - bt0).count();
            auto bst = btree.stats();
            double bt_lat = measure_ns_per_op([&]() {
                uint64_t acc = 0;
                for (uint64_t q : queries) {
                    auto r = btree.find(q);
                    if (r) acc += *r;
                }
                return acc;
            }, NUM_QUERIES);
            ofs << ds << ",BPlusTree," << actual_n << "," << bst.index_bytes << ","
                << bst.num_leaf_nodes << "," << bt_build << "," << bt_lat << "\n";
        }
    }
    std::cout << "[Scalability] Saved to " << out_csv << "\n";
}

static void run_dynamic_benchmark(const std::string& out_csv) {
    std::ofstream ofs(out_csv);
    ofs << "workload,method,init_keys,num_ops,total_ms,throughput_kops,avg_op_ns,final_index_bytes\n";

    const size_t INIT_N = 500000;
    const size_t NUM_OPS = 200000;
    auto init_keys = generate_dataset("Uniform", INIT_N, 8888);
    std::vector<std::pair<uint64_t, uint64_t>> init_kv;
    init_kv.reserve(init_keys.size());
    for (size_t i = 0; i < init_keys.size(); ++i) init_kv.emplace_back(init_keys[i], i);

    struct WorkloadSpec {
        std::string name;
        int lookup_pct;
        int insert_pct;
        // remainder is delete_pct
    };
    std::vector<WorkloadSpec> workloads = {
        {"ReadHeavy_80R_15I_5D", 80, 15},
        {"Balanced_50R_40I_10D", 50, 40},
        {"WriteHeavy_20R_70I_10D", 20, 70},
    };

    struct Op {
        uint8_t type;  // 0=lookup, 1=insert, 2=delete
        uint64_t key;
        uint64_t val;
    };

    for (const auto& wl : workloads) {
        std::cout << "[Dynamic] Running " << wl.name << "...\n";
        std::mt19937_64 rng(5555);
        std::uniform_int_distribution<uint64_t> key_dist(0, 1ULL << 44);
        std::vector<Op> ops(NUM_OPS);
        for (size_t i = 0; i < NUM_OPS; ++i) {
            int r = static_cast<int>(rng() % 100);
            if (r < wl.lookup_pct) {
                ops[i] = {0, init_keys[rng() % init_keys.size()], 0};
            } else if (r < wl.lookup_pct + wl.insert_pct) {
                ops[i] = {1, key_dist(rng), i};
            } else {
                ops[i] = {2, init_keys[rng() % init_keys.size()], 0};
            }
        }

        // 1. Dynamic PGM-Index (eps=64)
        {
            DynamicPGMIndex<uint64_t, uint64_t> dpgm(64, 4, 256, 8);
            dpgm.bulk_load(init_kv);
            auto t0 = Clock::now();
            volatile uint64_t acc = 0;
            for (const auto& op : ops) {
                if (op.type == 0) {
                    auto res = dpgm.find(op.key);
                    if (res) acc += *res;
                } else if (op.type == 1) {
                    dpgm.insert(op.key, op.val);
                } else {
                    dpgm.erase(op.key);
                }
            }
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            (void)acc;
            auto st = dpgm.stats();
            double kops = static_cast<double>(NUM_OPS) / ms;
            double ns = (ms * 1e6) / static_cast<double>(NUM_OPS);
            ofs << wl.name << ",DynamicPGM_64," << init_kv.size() << "," << NUM_OPS << ","
                << std::fixed << std::setprecision(2) << ms << "," << kops << "," << ns << ","
                << st.index_bytes << "\n";
        }

        // 2. B+-Tree (B=64)
        {
            BPlusTree<uint64_t, uint64_t> btree;
            btree.bulk_load(init_kv);
            auto t0 = Clock::now();
            volatile uint64_t acc = 0;
            for (const auto& op : ops) {
                if (op.type == 0) {
                    auto res = btree.find(op.key);
                    if (res) acc += *res;
                } else if (op.type == 1) {
                    btree.insert(op.key, op.val);
                } else {
                    btree.erase(op.key);
                }
            }
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            (void)acc;
            auto st = btree.stats();
            double kops = static_cast<double>(NUM_OPS) / ms;
            double ns = (ms * 1e6) / static_cast<double>(NUM_OPS);
            ofs << wl.name << ",BPlusTree," << init_kv.size() << "," << NUM_OPS << ","
                << std::fixed << std::setprecision(2) << ms << "," << kops << "," << ns << ","
                << st.index_bytes << "\n";
        }

        // 3. std::map (Red-Black Tree)
        {
            std::map<uint64_t, uint64_t> rbtree;
            for (const auto& p : init_kv) rbtree.emplace_hint(rbtree.end(), p.first, p.second);
            auto t0 = Clock::now();
            volatile uint64_t acc = 0;
            for (const auto& op : ops) {
                if (op.type == 0) {
                    auto it = rbtree.find(op.key);
                    if (it != rbtree.end()) acc += it->second;
                } else if (op.type == 1) {
                    rbtree[op.key] = op.val;
                } else {
                    rbtree.erase(op.key);
                }
            }
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            (void)acc;
            size_t map_idx_bytes = rbtree.size() * 32;
            double kops = static_cast<double>(NUM_OPS) / ms;
            double ns = (ms * 1e6) / static_cast<double>(NUM_OPS);
            ofs << wl.name << ",StdMap," << init_kv.size() << "," << NUM_OPS << ","
                << std::fixed << std::setprecision(2) << ms << "," << kops << "," << ns << ","
                << map_idx_bytes << "\n";
        }
    }
    std::cout << "[Dynamic] Saved to " << out_csv << "\n";
}

int main() {
    std::cout << "=== PGM-Index (VLDB 2020) Experimental Evaluation Suite ===\n";
    run_static_pareto_benchmark("results/pareto_static.csv");
    run_scalability_benchmark("results/scalability.csv");
    run_dynamic_benchmark("results/dynamic_bench.csv");
    std::cout << "=== ALL BENCHMARKS COMPLETED ===\n";
    return 0;
}
