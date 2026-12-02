#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pgm {

/**
 * Optimal Piecewise Linear Approximation (Opt-PLA) in O(n) streaming time.
 *
 * Implements the single-pass convex hull algorithm of O'Rourke (1981) as
 * adapted in Ferragina & Vinciguerra, "The PGM-index: a fully-dynamic
 * compressed learned index with provable worst-case bounds" (PVLDB 2020).
 *
 * Given sorted keys (x_i, y_i) and maximum error bound epsilon >= 0, this
 * algorithm computes the minimum number of linear segments f(x) = slope * (x - key) + intercept
 * such that |f(x_i) - y_i| <= epsilon for every covered point.
 */
template <typename K = uint64_t>
class OptimalPLA {
public:
    using SignedLarge = __int128_t;

    struct Point {
        SignedLarge x;
        SignedLarge y;
    };

    struct CanonicalSegment {
        K first_key;
        double slope;
        int64_t intercept;
        size_t covered_points;

        inline int64_t predict(K k) const {
            if (k <= first_key) return intercept;
            double diff = static_cast<double>(k - first_key);
            return static_cast<int64_t>(diff * slope) + intercept;
        }
    };

    explicit OptimalPLA(size_t epsilon) : epsilon_(static_cast<SignedLarge>(epsilon)) {
        lower_.reserve(64);
        upper_.reserve(64);
    }

    /**
     * Build optimal epsilon-PLA segments from a sorted key array.
     * Duplicate keys are handled by feeding each distinct key's first and last
     * rank positions so the segment covers all duplicate ranks within epsilon.
     */
    std::vector<CanonicalSegment> fit(const std::vector<K>& keys) {
        std::vector<CanonicalSegment> segments;
        if (keys.empty()) return segments;

        reset();
        const size_t n = keys.size();
        size_t i = 0;
        while (i < n) {
            K k = keys[i];
            size_t first_pos = i;
            while (i + 1 < n && keys[i + 1] == k) {
                ++i;
            }
            size_t last_pos = i;

            // Feed (k, first_pos); if duplicates exist, also constrain at last_pos
            if (!add_point(k, first_pos)) {
                segments.push_back(finalize_segment());
                reset();
                add_point(k, first_pos);
            }
            if (last_pos != first_pos) {
                if (!add_point(k, last_pos)) {
                    segments.push_back(finalize_segment());
                    reset();
                    add_point(k, first_pos);
                    add_point(k, last_pos);
                }
            }
            ++i;
        }

        if (points_in_segment_ > 0) {
            segments.push_back(finalize_segment());
        }
        return segments;
    }

    /**
     * Build optimal epsilon-PLA segments from explicit (key, position) pairs.
     * Used for recursive internal levels of the PGM-index.
     */
    std::vector<CanonicalSegment> fit_pairs(const std::vector<std::pair<K, size_t>>& pairs) {
        std::vector<CanonicalSegment> segments;
        if (pairs.empty()) return segments;

        reset();
        for (const auto& kv : pairs) {
            if (!add_point(kv.first, kv.second)) {
                segments.push_back(finalize_segment());
                reset();
                add_point(kv.first, kv.second);
            }
        }
        if (points_in_segment_ > 0) {
            segments.push_back(finalize_segment());
        }
        return segments;
    }

private:
    SignedLarge epsilon_;
    std::vector<Point> lower_;  // Upper convex hull of p_low = (x, y - eps)
    std::vector<Point> upper_;  // Lower convex hull of p_high = (x, y + eps)
    size_t lower_start_ = 0;
    size_t upper_start_ = 0;

    // Double-wedge extreme lines:
    // L_min: rect_[0] (on upper hull) -> rect_[2] (on lower hull)  [minimum feasible slope]
    // L_max: rect_[1] (on lower hull) -> rect_[3] (on upper hull)  [maximum feasible slope]
    Point rect_[4];
    K first_key_ = 0;
    SignedLarge first_x_ = 0;
    SignedLarge first_y_ = 0;
    size_t points_in_segment_ = 0;
    SignedLarge last_x_ = 0;
    SignedLarge last_y_min_ = 0;
    SignedLarge last_y_max_ = 0;

    static inline SignedLarge cross(const Point& o, const Point& a, const Point& b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    }

    void reset() {
        lower_.clear();
        upper_.clear();
        lower_start_ = 0;
        upper_start_ = 0;
        points_in_segment_ = 0;
    }

    bool add_point(K key, size_t pos) {
        SignedLarge x = static_cast<SignedLarge>(key);
        SignedLarge y = static_cast<SignedLarge>(pos);
        Point p_low{x, y - epsilon_};
        Point p_high{x, y + epsilon_};

        if (points_in_segment_ == 0) {
            first_key_ = key;
            first_x_ = x;
            first_y_ = y;
            last_x_ = x;
            last_y_min_ = y;
            last_y_max_ = y;
            rect_[0] = p_high;
            rect_[1] = p_low;
            upper_.push_back(p_high);
            lower_.push_back(p_low);
            points_in_segment_ = 1;
            return true;
        }

        // Handle identical x (duplicate keys)
        if (x == last_x_) {
            if (points_in_segment_ == 1) {
                SignedLarge new_min = std::min(last_y_min_, y);
                SignedLarge new_max = std::max(last_y_max_, y);
                if (new_max - new_min > 2 * epsilon_) return false;
                last_y_min_ = new_min;
                last_y_max_ = new_max;
                // Tighten vertical interval at first_x_
                rect_[0] = Point{x, last_y_min_ + epsilon_};
                rect_[1] = Point{x, last_y_max_ - epsilon_};
                upper_[0] = rect_[0];
                lower_[0] = rect_[1];
                return true;
            }
            // For x == last_x_ with >=2 distinct x's, fall through to normal wedge check
        }

        if (points_in_segment_ == 1) {
            rect_[2] = p_low;
            rect_[3] = p_high;
            lower_.push_back(p_low);
            upper_.push_back(p_high);
            last_x_ = x;
            points_in_segment_ = 2;
            return true;
        }

        // Feasibility check:
        // p_high must be >= L_min (cross >= 0) AND p_low must be <= L_max (cross <= 0)
        bool outside_min = cross(rect_[0], rect_[2], p_high) < 0;
        bool outside_max = cross(rect_[1], rect_[3], p_low) > 0;
        if (outside_min || outside_max) {
            return false;
        }

        // Tighten L_min if p_low is strictly above current L_min
        if (cross(rect_[0], rect_[2], p_low) > 0) {
            rect_[2] = p_low;
            while (upper_start_ + 1 < upper_.size() &&
                   cross(upper_[upper_start_], upper_[upper_start_ + 1], p_low) >= 0) {
                ++upper_start_;
            }
            rect_[0] = upper_[upper_start_];

            // Maintain upper convex hull (right turns) on lower_
            while (lower_.size() - lower_start_ >= 2 &&
                   cross(lower_[lower_.size() - 2], lower_[lower_.size() - 1], p_low) >= 0) {
                lower_.pop_back();
            }
            lower_.push_back(p_low);
        }

        // Tighten L_max if p_high is strictly below current L_max
        if (cross(rect_[1], rect_[3], p_high) < 0) {
            rect_[3] = p_high;
            while (lower_start_ + 1 < lower_.size() &&
                   cross(lower_[lower_start_], lower_[lower_start_ + 1], p_high) <= 0) {
                ++lower_start_;
            }
            rect_[1] = lower_[lower_start_];

            // Maintain lower convex hull (left turns) on upper_
            while (upper_.size() - upper_start_ >= 2 &&
                   cross(upper_[upper_.size() - 2], upper_[upper_.size() - 1], p_high) <= 0) {
                upper_.pop_back();
            }
            upper_.push_back(p_high);
        }

        last_x_ = x;
        ++points_in_segment_;
        return true;
    }

    CanonicalSegment finalize_segment() const {
        if (points_in_segment_ <= 1) {
            int64_t mid_y = static_cast<int64_t>((last_y_min_ + last_y_max_) / 2);
            return CanonicalSegment{first_key_, 0.0, mid_y, points_in_segment_};
        }

        // Compute exact slopes of L_min (rect_[0]->rect_[2]) and L_max (rect_[1]->rect_[3])
        long double dx_min = static_cast<long double>(rect_[2].x - rect_[0].x);
        long double dy_min = static_cast<long double>(rect_[2].y - rect_[0].y);
        long double dx_max = static_cast<long double>(rect_[3].x - rect_[1].x);
        long double dy_max = static_cast<long double>(rect_[3].y - rect_[1].y);

        long double slope_min = dy_min / dx_min;
        long double slope_max = dy_max / dx_max;

        // Find intersection of L_min and L_max in shifted coordinates (relative to first_x_)
        long double x0 = static_cast<long double>(first_x_);
        long double b_min = static_cast<long double>(rect_[0].y) - slope_min * (static_cast<long double>(rect_[0].x) - x0);
        long double b_max = static_cast<long double>(rect_[1].y) - slope_max * (static_cast<long double>(rect_[1].x) - x0);

        long double slope = 0.5L * (slope_min + slope_max);
        long double intercept_ld;

        if (std::fabs(slope_max - slope_min) < 1e-18L) {
            intercept_ld = 0.5L * (b_min + b_max);
        } else {
            // Intersection x_int (shifted): slope_min * x_int + b_min = slope_max * x_int + b_max
            long double x_int = (b_min - b_max) / (slope_max - slope_min);
            long double y_int = slope_min * x_int + b_min;
            // Line passing through (x_int, y_int) with average slope
            intercept_ld = y_int - slope * x_int;
        }

        // Round intercept to integer (adds at most 0.5 rounding, safely absorbed by epsilon + 1 search window)
        int64_t intercept = static_cast<int64_t>(std::llround(intercept_ld));
        return CanonicalSegment{first_key_, static_cast<double>(slope), intercept, points_in_segment_};
    }
};

}  // namespace pgm
