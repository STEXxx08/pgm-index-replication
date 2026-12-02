#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "optimal_pla.hpp"

namespace pgm {

/**
 * Static Recursive PGM-Index (Piecewise Geometric Model Index).
 *
 * Faithfully replicates the static index structure of Ferragina & Vinciguerra
 * (PVLDB 2020):
 *  - Bottom level: Optimal epsilon-PLA segments over the sorted key array.
 *  - Recursive internal levels: Optimal epsilon_rec-PLA segments over the
 *    first keys of the previous level, until the top level has <= 1 segment.
 *  - Query: Top-down prediction with bounded local correction within
 *    [pos - eps_rec - 2, pos + eps_rec + 2] at internal levels, and
 *    [pos - eps - 2, pos + eps + 2] at the leaf data array.
 */
template <typename K = uint64_t>
class PGMIndex {
public:
    struct Segment {
        K key;             // First key covered by this segment
        double slope;      // Linear model slope
        int64_t intercept; // Integer intercept at 'key'

        inline size_t predict_clamped(K k, size_t upper) const {
            if (k <= key) {
                if (intercept <= 0) return 0;
                return std::min(static_cast<size_t>(intercept), upper);
            }
            double diff = static_cast<double>(k - key);
            double pred = diff * slope + static_cast<double>(intercept);
            if (pred <= 0.0) return 0;
            if (pred >= static_cast<double>(upper)) return upper;
            return static_cast<size_t>(pred);
        }

        inline int64_t predict_raw(K k) const {
            if (k <= key) return intercept;
            double diff = static_cast<double>(k - key);
            double pred = diff * slope + static_cast<double>(intercept);
            if (pred >= static_cast<double>(std::numeric_limits<int64_t>::max() / 2)) {
                return std::numeric_limits<int64_t>::max() / 2;
            }
            if (pred <= static_cast<double>(std::numeric_limits<int64_t>::min() / 2)) {
                return std::numeric_limits<int64_t>::min() / 2;
            }
            return static_cast<int64_t>(pred);
        }
    };

    struct ApproxPos {
        size_t pos;
        size_t lo;
        size_t hi;
    };

    struct IndexStats {
        size_t num_keys = 0;
        size_t num_levels = 0;
        size_t total_segments = 0;
        size_t leaf_segments = 0;
        size_t index_bytes = 0;
    };

    explicit PGMIndex(size_t epsilon = 64, size_t epsilon_recursive = 4)
        : epsilon_(epsilon), epsilon_recursive_(epsilon_recursive) {}

    void build(const std::vector<K>& sorted_keys) {
        levels_.clear();
        n_ = sorted_keys.size();
        if (n_ == 0) return;

        // Level 0 (leaf level): Optimal PLA on sorted_keys
        OptimalPLA<K> leaf_pla(epsilon_);
        auto raw_segs = leaf_pla.fit(sorted_keys);

        std::vector<Segment> curr_level;
        curr_level.reserve(raw_segs.size() + 1);
        for (const auto& s : raw_segs) {
            curr_level.push_back(Segment{s.first_key, s.slope, s.intercept});
        }
        curr_level.push_back(Segment{std::numeric_limits<K>::max(), 0.0, static_cast<int64_t>(n_)});
        levels_.push_back(std::move(curr_level));

        // Build recursive levels until top level has <= 1 real segment (+1 sentinel)
        OptimalPLA<K> rec_pla(epsilon_recursive_);
        while (levels_.back().size() > 2) {
            const auto& prev = levels_.back();
            size_t real_count = prev.size() - 1;
            std::vector<std::pair<K, size_t>> level_keys;
            level_keys.reserve(real_count);
            for (size_t i = 0; i < real_count; ++i) {
                level_keys.emplace_back(prev[i].key, i);
            }

            auto next_raw = rec_pla.fit_pairs(level_keys);
            std::vector<Segment> next_level;
            next_level.reserve(next_raw.size() + 1);
            for (const auto& s : next_raw) {
                next_level.push_back(Segment{s.first_key, s.slope, s.intercept});
            }
            next_level.push_back(Segment{std::numeric_limits<K>::max(), 0.0, static_cast<int64_t>(real_count)});
            levels_.push_back(std::move(next_level));
        }
    }

    /**
     * Returns approximate position and guaranteed search range [lo, hi) in the
     * underlying sorted key array such that lower_bound(key) lies in [lo, hi].
     */
    inline ApproxPos search(K key) const {
        if (n_ == 0) return {0, 0, 0};

        size_t level_idx = levels_.size() - 1;
        size_t seg_idx = 0;

        while (level_idx > 0) {
            const auto& seg = levels_[level_idx][seg_idx];
            const auto& next_seg = levels_[level_idx][seg_idx + 1];
            const auto& next_level = levels_[level_idx - 1];
            const size_t next_real = next_level.size() - 1;

            size_t upper_bound_pos = (next_seg.intercept > 0)
                ? std::min<size_t>(static_cast<size_t>(next_seg.intercept), next_real)
                : 0;
            size_t pos = std::min(seg.predict_clamped(key, next_real), upper_bound_pos);
            size_t err = epsilon_recursive_ + 2;
            size_t lo = (pos > err) ? (pos - err) : 0;
            size_t hi = std::min(pos + err + 1, next_real);

            size_t it = upper_bound_seg(next_level, lo, hi, key);
            seg_idx = (it > 0) ? (it - 1) : 0;
            --level_idx;
        }

        const auto& leaf_seg = levels_[0][seg_idx];
        const auto& next_leaf_seg = levels_[0][seg_idx + 1];
        size_t upper_bound_pos = (next_leaf_seg.intercept > 0)
            ? std::min<size_t>(static_cast<size_t>(next_leaf_seg.intercept), n_)
            : 0;
        size_t pos = std::min(leaf_seg.predict_clamped(key, n_), upper_bound_pos);
        size_t err = epsilon_ + 2;
        size_t lo = (pos > err) ? (pos - err) : 0;
        size_t hi = std::min(pos + err + 1, n_);
        return {pos, lo, hi};
    }

    inline size_t lower_bound(const std::vector<K>& sorted_keys, K key) const {
        if (n_ == 0) return 0;
        ApproxPos ap = search(key);
        auto first = sorted_keys.begin() + static_cast<std::ptrdiff_t>(ap.lo);
        auto last = sorted_keys.begin() + static_cast<std::ptrdiff_t>(ap.hi);
        auto it = std::lower_bound(first, last, key);
        return static_cast<size_t>(it - sorted_keys.begin());
    }

    inline bool contains(const std::vector<K>& sorted_keys, K key) const {
        size_t idx = lower_bound(sorted_keys, key);
        return idx < n_ && sorted_keys[idx] == key;
    }

    inline size_t range_query(const std::vector<K>& sorted_keys, K lo_key, K hi_key,
                              std::vector<K>* out = nullptr) const {
        if (n_ == 0 || lo_key > hi_key) return 0;
        size_t idx = lower_bound(sorted_keys, lo_key);
        size_t count = 0;
        while (idx < n_ && sorted_keys[idx] <= hi_key) {
            if (out) out->push_back(sorted_keys[idx]);
            ++count;
            ++idx;
        }
        return count;
    }

    IndexStats stats() const {
        IndexStats st;
        st.num_keys = n_;
        st.num_levels = levels_.size();
        if (!levels_.empty()) {
            st.leaf_segments = levels_[0].size() - 1;
        }
        for (const auto& lvl : levels_) {
            st.total_segments += (lvl.size() > 0 ? lvl.size() - 1 : 0);
            st.index_bytes += lvl.size() * sizeof(Segment);
        }
        return st;
    }

    size_t epsilon() const { return epsilon_; }
    size_t epsilon_recursive() const { return epsilon_recursive_; }
    size_t size() const { return n_; }

    size_t max_observed_error(const std::vector<K>& sorted_keys) const {
        if (n_ == 0) return 0;
        size_t max_err = 0;
        size_t seg_idx = 0;
        const auto& leaf = levels_[0];
        const size_t real_segs = leaf.size() - 1;
        for (size_t i = 0; i < n_; ++i) {
            while (seg_idx + 1 < real_segs && leaf[seg_idx + 1].key <= sorted_keys[i]) {
                ++seg_idx;
            }
            int64_t pred = leaf[seg_idx].predict_raw(sorted_keys[i]);
            int64_t diff = std::llabs(pred - static_cast<int64_t>(i));
            if (static_cast<size_t>(diff) > max_err) {
                max_err = static_cast<size_t>(diff);
            }
        }
        return max_err;
    }

private:
    size_t epsilon_;
    size_t epsilon_recursive_;
    size_t n_ = 0;
    std::vector<std::vector<Segment>> levels_;

    static inline size_t upper_bound_seg(const std::vector<Segment>& level,
                                         size_t lo, size_t hi, K key) {
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (level[mid].key <= key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
};

}  // namespace pgm
