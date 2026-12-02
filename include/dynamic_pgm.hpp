#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "pgm_index.hpp"

namespace pgm {

/**
 * Dynamic PGM-Index (DPGM) via Bentley-Saxe Logarithmic Dynamization.
 *
 * Faithfully replicates Section 3 of Ferragina & Vinciguerra (PVLDB 2020):
 *  - Maintains a hierarchy of exponentially growing sorted levels L_0, L_1, ...
 *    with capacity base^(i+1) (default base = 8, small buffer L_0).
 *  - Each non-empty level above the small unsorted/sorted buffer is indexed by
 *    a static PGMIndex<K>.
 *  - Insertions go into L_0; when L_0 overflows, consecutive full levels are
 *    merged in linear time into the first empty level, deduplicating keys
 *    (keeping the newest value/tombstone) and rebuilding that level's PGM-index.
 *  - Deletions insert a tombstone entry; queries scan from newest level (L_0)
 *    to oldest and respect the most recent tombstone/value.
 */
template <typename K = uint64_t, typename V = uint64_t>
class DynamicPGMIndex {
public:
    struct Entry {
        K key;
        V value;
        bool deleted = false;
    };

    struct DynamicStats {
        size_t active_levels = 0;
        size_t total_entries = 0;
        size_t index_bytes = 0;
        size_t data_bytes = 0;
        size_t total_merges = 0;
    };

    explicit DynamicPGMIndex(size_t epsilon = 64, size_t epsilon_recursive = 4,
                             size_t buffer_cap = 256, size_t growth_factor = 8)
        : epsilon_(epsilon),
          epsilon_recursive_(epsilon_recursive),
          buffer_cap_(buffer_cap),
          growth_factor_(growth_factor) {}

    /**
     * Bulk load sorted (key, value) pairs into a single large indexed level.
     */
    void bulk_load(const std::vector<std::pair<K, V>>& sorted_items) {
        levels_.clear();
        total_merges_ = 0;
        if (sorted_items.empty()) return;

        size_t lvl_idx = 0;
        size_t cap = buffer_cap_;
        while (cap < sorted_items.size()) {
            cap *= growth_factor_;
            ++lvl_idx;
        }
        levels_.resize(lvl_idx + 1);
        auto& lvl = levels_[lvl_idx];
        lvl.keys.reserve(sorted_items.size());
        lvl.entries.reserve(sorted_items.size());
        for (const auto& kv : sorted_items) {
            lvl.keys.push_back(kv.first);
            lvl.entries.push_back(Entry{kv.first, kv.second, false});
        }
        lvl.index = PGMIndex<K>(epsilon_, epsilon_recursive_);
        if (lvl.keys.size() > buffer_cap_) {
            lvl.index.build(lvl.keys);
            lvl.has_index = true;
        }
    }

    void insert(K key, V value) {
        upsert_internal(Entry{key, value, false});
    }

    void erase(K key) {
        upsert_internal(Entry{key, V{}, true});
    }

    /**
     * Point lookup: checks newest level to oldest; returns std::nullopt if absent
     * or most recently deleted (tombstone).
     */
    std::optional<V> find(K key) const {
        for (size_t i = 0; i < levels_.size(); ++i) {
            const auto& lvl = levels_[i];
            if (lvl.keys.empty()) continue;

            size_t idx = find_in_level(lvl, key);
            if (idx < lvl.keys.size() && lvl.keys[idx] == key) {
                if (lvl.entries[idx].deleted) return std::nullopt;
                return lvl.entries[idx].value;
            }
        }
        return std::nullopt;
    }

    /**
     * Range query returning all live (key, value) pairs in [lo_key, hi_key]
     * in sorted key order, properly shadowing older versions and tombstones.
     */
    std::vector<std::pair<K, V>> range_query(K lo_key, K hi_key) const {
        std::vector<std::pair<K, V>> result;
        if (lo_key > hi_key) return result;

        // Collect candidates from each level with level priority (smaller i = newer)
        struct Cursor {
            size_t level_idx;
            size_t pos;
            size_t end;
        };
        std::vector<Cursor> cursors;
        for (size_t i = 0; i < levels_.size(); ++i) {
            const auto& lvl = levels_[i];
            if (lvl.keys.empty()) continue;
            size_t pos = find_in_level(lvl, lo_key);
            if (pos < lvl.keys.size() && lvl.keys[pos] <= hi_key) {
                cursors.push_back(Cursor{i, pos, lvl.keys.size()});
            }
        }

        // K-way merge across active levels (typically <= 8 levels)
        while (!cursors.empty()) {
            // Find minimum key; tie-break by smallest level_idx (newest)
            size_t best = 0;
            K min_k = levels_[cursors[0].level_idx].keys[cursors[0].pos];
            for (size_t c = 1; c < cursors.size(); ++c) {
                K ck = levels_[cursors[c].level_idx].keys[cursors[c].pos];
                if (ck < min_k ||
                    (ck == min_k && cursors[c].level_idx < cursors[best].level_idx)) {
                    min_k = ck;
                    best = c;
                }
            }

            const Entry& e = levels_[cursors[best].level_idx].entries[cursors[best].pos];
            if (!e.deleted) {
                result.emplace_back(e.key, e.value);
            }

            // Advance all cursors positioned at min_k (shadowing older versions)
            for (size_t c = 0; c < cursors.size(); ) {
                const auto& lvl = levels_[cursors[c].level_idx];
                if (lvl.keys[cursors[c].pos] == min_k) {
                    ++cursors[c].pos;
                    if (cursors[c].pos >= cursors[c].end || lvl.keys[cursors[c].pos] > hi_key) {
                        cursors.erase(cursors.begin() + static_cast<std::ptrdiff_t>(c));
                        continue;
                    }
                }
                ++c;
            }
        }
        return result;
    }

    DynamicStats stats() const {
        DynamicStats st;
        st.total_merges = total_merges_;
        for (const auto& lvl : levels_) {
            if (!lvl.keys.empty()) {
                ++st.active_levels;
                st.total_entries += lvl.keys.size();
                st.data_bytes += lvl.entries.size() * sizeof(Entry) + lvl.keys.size() * sizeof(K);
                if (lvl.has_index) {
                    st.index_bytes += lvl.index.stats().index_bytes;
                }
            }
        }
        return st;
    }

private:
    struct Level {
        std::vector<K> keys;
        std::vector<Entry> entries;
        PGMIndex<K> index;
        bool has_index = false;
    };

    size_t epsilon_;
    size_t epsilon_recursive_;
    size_t buffer_cap_;
    size_t growth_factor_;
    std::vector<Level> levels_;
    size_t total_merges_ = 0;

    inline size_t level_capacity(size_t lvl_idx) const {
        size_t cap = buffer_cap_;
        for (size_t i = 0; i < lvl_idx; ++i) cap *= growth_factor_;
        return cap;
    }

    inline size_t find_in_level(const Level& lvl, K key) const {
        if (lvl.has_index) {
            return lvl.index.lower_bound(lvl.keys, key);
        }
        auto it = std::lower_bound(lvl.keys.begin(), lvl.keys.end(), key);
        return static_cast<size_t>(it - lvl.keys.begin());
    }

    void upsert_internal(const Entry& e) {
        if (levels_.empty()) levels_.resize(1);

        // Insert into sorted L_0 buffer
        auto& l0 = levels_[0];
        auto it = std::lower_bound(l0.keys.begin(), l0.keys.end(), e.key);
        size_t pos = static_cast<size_t>(it - l0.keys.begin());
        if (pos < l0.keys.size() && l0.keys[pos] == e.key) {
            l0.entries[pos] = e;  // In-place overwrite in buffer
            return;
        }
        l0.keys.insert(it, e.key);
        l0.entries.insert(l0.entries.begin() + static_cast<std::ptrdiff_t>(pos), e);

        if (l0.keys.size() >= buffer_cap_) {
            compact_from_zero();
        }
    }

    void compact_from_zero() {
        ++total_merges_;
        // Find first level j >= 1 that can absorb the merged entries without exceeding its capacity
        size_t total_sz = levels_[0].entries.size();
        size_t target = 1;
        while (target < levels_.size() && total_sz + levels_[target].entries.size() > level_capacity(target)) {
            total_sz += levels_[target].entries.size();
            ++target;
        }
        if (target >= levels_.size()) {
            levels_.resize(target + 1);
        }

        bool is_bottommost = true;
        for (size_t i = target + 1; i < levels_.size(); ++i) {
            if (!levels_[i].entries.empty()) {
                is_bottommost = false;
                break;
            }
        }

        // Merge levels 0..target (preferring smaller index = newer on duplicate keys)
        std::vector<Entry> merged = std::move(levels_[0].entries);
        levels_[0].keys.clear();
        levels_[0].entries.clear();
        levels_[0].has_index = false;

        for (size_t i = 1; i <= target; ++i) {
            if (levels_[i].entries.empty()) continue;
            merged = merge_two(merged, levels_[i].entries, is_bottommost && (i == target));
            levels_[i].keys.clear();
            levels_[i].entries.clear();
            levels_[i].has_index = false;
        }

        // If bottommost and only level 0 was merged into empty target, strip tombstones
        if (is_bottommost) {
            std::vector<Entry> cleaned;
            cleaned.reserve(merged.size());
            for (const auto& item : merged) {
                if (!item.deleted) cleaned.push_back(item);
            }
            merged.swap(cleaned);
        }

        auto& dst = levels_[target];
        dst.entries = std::move(merged);
        dst.keys.reserve(dst.entries.size());
        for (const auto& item : dst.entries) {
            dst.keys.push_back(item.key);
        }
        dst.index = PGMIndex<K>(epsilon_, epsilon_recursive_);
        if (dst.keys.size() > buffer_cap_) {
            dst.index.build(dst.keys);
            dst.has_index = true;
        } else {
            dst.has_index = false;
        }
    }

    static std::vector<Entry> merge_two(const std::vector<Entry>& newer,
                                        const std::vector<Entry>& older,
                                        bool drop_tombstones) {
        std::vector<Entry> out;
        out.reserve(newer.size() + older.size());
        size_t i = 0, j = 0;
        while (i < newer.size() && j < older.size()) {
            if (newer[i].key < older[j].key) {
                if (!drop_tombstones || !newer[i].deleted) out.push_back(newer[i]);
                ++i;
            } else if (older[j].key < newer[i].key) {
                if (!drop_tombstones || !older[j].deleted) out.push_back(older[j]);
                ++j;
            } else {
                // Newer shadows older
                if (!drop_tombstones || !newer[i].deleted) out.push_back(newer[i]);
                ++i;
                ++j;
            }
        }
        while (i < newer.size()) {
            if (!drop_tombstones || !newer[i].deleted) out.push_back(newer[i]);
            ++i;
        }
        while (j < older.size()) {
            if (!drop_tombstones || !older[j].deleted) out.push_back(older[j]);
            ++j;
        }
        return out;
    }
};

}  // namespace pgm
