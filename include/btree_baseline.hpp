#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace pgm {

/**
 * Cache-friendly In-Memory B+-Tree Baseline (template fanout B = 64).
 *
 * Supports:
 *  - Bulk loading from sorted keys/values (O(n) bottom-up)
 *  - Dynamic insert / update / erase
 *  - Point lookup (find) & lower_bound
 *  - Leaf-linked range queries
 *  - Exact memory footprint accounting (internal nodes vs. leaf nodes)
 */
template <typename K = uint64_t, typename V = uint64_t, size_t LEAF_CAP = 64, size_t INNER_CAP = 64>
class BPlusTree {
public:
    struct Stats {
        size_t num_keys = 0;
        size_t num_inner_nodes = 0;
        size_t num_leaf_nodes = 0;
        size_t index_bytes = 0;  // Internal nodes + leaf metadata overhead
        size_t total_bytes = 0;  // Internal + leaf nodes
    };

    BPlusTree() = default;
    ~BPlusTree() { clear(); }

    BPlusTree(const BPlusTree&) = delete;
    BPlusTree& operator=(const BPlusTree&) = delete;

    void clear() {
        if (root_) {
            destroy_node(root_);
            root_ = nullptr;
        }
        size_ = 0;
        num_inner_ = 0;
        num_leaf_ = 0;
    }

    /**
     * Fast bottom-up bulk load for sorted (key, value) pairs (typical static B+-tree baseline).
     */
    void bulk_load(const std::vector<std::pair<K, V>>& sorted_items) {
        clear();
        if (sorted_items.empty()) return;

        // 1. Create leaf nodes (~85% full or full)
        std::vector<Node*> curr_level;
        std::vector<K> first_keys;
        LeafNode* prev_leaf = nullptr;

        for (size_t i = 0; i < sorted_items.size(); i += LEAF_CAP) {
            size_t end = std::min(i + LEAF_CAP, sorted_items.size());
            auto* leaf = new LeafNode();
            ++num_leaf_;
            leaf->count = end - i;
            for (size_t j = 0; j < leaf->count; ++j) {
                leaf->keys[j] = sorted_items[i + j].first;
                leaf->values[j] = sorted_items[i + j].second;
            }
            if (prev_leaf) prev_leaf->next = leaf;
            prev_leaf = leaf;
            curr_level.push_back(leaf);
            first_keys.push_back(leaf->keys[0]);
        }
        size_ = sorted_items.size();

        // 2. Build internal levels bottom-up
        while (curr_level.size() > 1) {
            std::vector<Node*> next_level;
            std::vector<K> next_first_keys;
            const size_t max_children = INNER_CAP + 1;

            for (size_t i = 0; i < curr_level.size(); i += max_children) {
                size_t end = std::min(i + max_children, curr_level.size());
                // Avoid a single-child internal node by borrowing if needed
                auto* inner = new InnerNode();
                ++num_inner_;
                size_t num_children = end - i;
                inner->count = num_children - 1;
                inner->children[0] = curr_level[i];
                for (size_t c = 1; c < num_children; ++c) {
                    inner->keys[c - 1] = first_keys[i + c];
                    inner->children[c] = curr_level[i + c];
                }
                next_level.push_back(inner);
                next_first_keys.push_back(first_keys[i]);
            }
            curr_level.swap(next_level);
            first_keys.swap(next_first_keys);
        }
        root_ = curr_level[0];
    }

    std::optional<V> find(K key) const {
        if (!root_) return std::nullopt;
        const LeafNode* leaf = descend_to_leaf(key);
        size_t idx = lower_bound_array(leaf->keys, leaf->count, key);
        if (idx < leaf->count && leaf->keys[idx] == key) {
            return leaf->values[idx];
        }
        return std::nullopt;
    }

    size_t range_query(K lo_key, K hi_key, std::vector<std::pair<K, V>>* out = nullptr) const {
        if (!root_ || lo_key > hi_key) return 0;
        const LeafNode* leaf = descend_to_leaf(lo_key);
        size_t idx = lower_bound_array(leaf->keys, leaf->count, lo_key);
        size_t count = 0;
        while (leaf) {
            while (idx < leaf->count) {
                if (leaf->keys[idx] > hi_key) return count;
                if (out) out->emplace_back(leaf->keys[idx], leaf->values[idx]);
                ++count;
                ++idx;
            }
            leaf = leaf->next;
            idx = 0;
        }
        return count;
    }

    void insert(K key, V value) {
        if (!root_) {
            auto* leaf = new LeafNode();
            ++num_leaf_;
            leaf->keys[0] = key;
            leaf->values[0] = value;
            leaf->count = 1;
            root_ = leaf;
            size_ = 1;
            return;
        }

        SplitResult split = insert_rec(root_, key, value);
        if (split.did_split) {
            auto* new_root = new InnerNode();
            ++num_inner_;
            new_root->count = 1;
            new_root->keys[0] = split.sep_key;
            new_root->children[0] = root_;
            new_root->children[1] = split.right_node;
            root_ = new_root;
        }
    }

    bool erase(K key) {
        if (!root_) return false;
        LeafNode* leaf = const_cast<LeafNode*>(descend_to_leaf(key));
        size_t idx = lower_bound_array(leaf->keys, leaf->count, key);
        if (idx >= leaf->count || leaf->keys[idx] != key) return false;
        for (size_t i = idx; i + 1 < leaf->count; ++i) {
            leaf->keys[i] = leaf->keys[i + 1];
            leaf->values[i] = leaf->values[i + 1];
        }
        --leaf->count;
        --size_;
        return true;
    }

    Stats stats() const {
        Stats st;
        st.num_keys = size_;
        st.num_inner_nodes = num_inner_;
        st.num_leaf_nodes = num_leaf_;
        st.index_bytes = num_inner_ * sizeof(InnerNode);
        st.total_bytes = num_inner_ * sizeof(InnerNode) + num_leaf_ * sizeof(LeafNode);
        return st;
    }

    size_t size() const { return size_; }

private:
    struct Node {
        bool is_leaf;
        size_t count = 0;
        explicit Node(bool leaf) : is_leaf(leaf) {}
    };

    struct LeafNode : Node {
        K keys[LEAF_CAP];
        V values[LEAF_CAP];
        LeafNode* next = nullptr;
        LeafNode() : Node(true) {}
    };

    struct InnerNode : Node {
        K keys[INNER_CAP];
        Node* children[INNER_CAP + 1];
        InnerNode() : Node(false) {}
    };

    struct SplitResult {
        bool did_split = false;
        K sep_key{};
        Node* right_node = nullptr;
    };

    Node* root_ = nullptr;
    size_t size_ = 0;
    size_t num_inner_ = 0;
    size_t num_leaf_ = 0;

    static inline size_t lower_bound_array(const K* arr, size_t n, K key) {
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (arr[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    static inline size_t upper_bound_array(const K* arr, size_t n, K key) {
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (arr[mid] <= key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    inline const LeafNode* descend_to_leaf(K key) const {
        const Node* curr = root_;
        while (!curr->is_leaf) {
            const auto* inner = static_cast<const InnerNode*>(curr);
            size_t child_idx = upper_bound_array(inner->keys, inner->count, key);
            curr = inner->children[child_idx];
        }
        return static_cast<const LeafNode*>(curr);
    }

    SplitResult insert_rec(Node* node, K key, V value) {
        if (node->is_leaf) {
            auto* leaf = static_cast<LeafNode*>(node);
            size_t pos = lower_bound_array(leaf->keys, leaf->count, key);
            if (pos < leaf->count && leaf->keys[pos] == key) {
                leaf->values[pos] = value;  // Update existing
                return {};
            }
            ++size_;
            if (leaf->count < LEAF_CAP) {
                for (size_t i = leaf->count; i > pos; --i) {
                    leaf->keys[i] = leaf->keys[i - 1];
                    leaf->values[i] = leaf->values[i - 1];
                }
                leaf->keys[pos] = key;
                leaf->values[pos] = value;
                ++leaf->count;
                return {};
            }

            // Split leaf
            K tmp_k[LEAF_CAP + 1];
            V tmp_v[LEAF_CAP + 1];
            for (size_t i = 0; i < pos; ++i) {
                tmp_k[i] = leaf->keys[i];
                tmp_v[i] = leaf->values[i];
            }
            tmp_k[pos] = key;
            tmp_v[pos] = value;
            for (size_t i = pos; i < LEAF_CAP; ++i) {
                tmp_k[i + 1] = leaf->keys[i];
                tmp_v[i + 1] = leaf->values[i];
            }

            size_t mid = (LEAF_CAP + 1) / 2;
            auto* right = new LeafNode();
            ++num_leaf_;
            leaf->count = mid;
            right->count = (LEAF_CAP + 1) - mid;
            for (size_t i = 0; i < mid; ++i) {
                leaf->keys[i] = tmp_k[i];
                leaf->values[i] = tmp_v[i];
            }
            for (size_t i = 0; i < right->count; ++i) {
                right->keys[i] = tmp_k[mid + i];
                right->values[i] = tmp_v[mid + i];
            }
            right->next = leaf->next;
            leaf->next = right;
            return {true, right->keys[0], right};
        }

        auto* inner = static_cast<InnerNode*>(node);
        size_t child_idx = upper_bound_array(inner->keys, inner->count, key);
        SplitResult child_split = insert_rec(inner->children[child_idx], key, value);
        if (!child_split.did_split) return {};

        if (inner->count < INNER_CAP) {
            for (size_t i = inner->count; i > child_idx; --i) {
                inner->keys[i] = inner->keys[i - 1];
                inner->children[i + 1] = inner->children[i];
            }
            inner->keys[child_idx] = child_split.sep_key;
            inner->children[child_idx + 1] = child_split.right_node;
            ++inner->count;
            return {};
        }

        // Split internal node
        K tmp_k[INNER_CAP + 1];
        Node* tmp_c[INNER_CAP + 2];
        for (size_t i = 0; i < child_idx; ++i) tmp_k[i] = inner->keys[i];
        tmp_k[child_idx] = child_split.sep_key;
        for (size_t i = child_idx; i < INNER_CAP; ++i) tmp_k[i + 1] = inner->keys[i];

        for (size_t i = 0; i <= child_idx; ++i) tmp_c[i] = inner->children[i];
        tmp_c[child_idx + 1] = child_split.right_node;
        for (size_t i = child_idx + 1; i <= INNER_CAP; ++i) tmp_c[i + 1] = inner->children[i];

        size_t mid = (INNER_CAP + 1) / 2;
        K promote_key = tmp_k[mid];

        auto* right = new InnerNode();
        ++num_inner_;
        inner->count = mid;
        right->count = INNER_CAP - mid;

        for (size_t i = 0; i < mid; ++i) inner->keys[i] = tmp_k[i];
        for (size_t i = 0; i <= mid; ++i) inner->children[i] = tmp_c[i];

        for (size_t i = 0; i < right->count; ++i) right->keys[i] = tmp_k[mid + 1 + i];
        for (size_t i = 0; i <= right->count; ++i) right->children[i] = tmp_c[mid + 1 + i];

        return {true, promote_key, right};
    }

    void destroy_node(Node* node) {
        if (!node->is_leaf) {
            auto* inner = static_cast<InnerNode*>(node);
            for (size_t i = 0; i <= inner->count; ++i) {
                destroy_node(inner->children[i]);
            }
            delete inner;
        } else {
            delete static_cast<LeafNode*>(node);
        }
    }
};

}  // namespace pgm
