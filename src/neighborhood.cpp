#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "pc_geo_ops/neighborhood.hpp"
#include "pc_geo_ops/voxel_hash.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pc_geo_ops {
namespace {

constexpr std::uint64_t kEmptySlotKey = ~std::uint64_t(0);
constexpr double kMaxScaledGridCoord  = 4.0e18;
constexpr std::int64_t kMacroBlockSz  = 32;
constexpr std::int64_t kSuperBlockSz  = 32;

inline std::uint64_t hash_mix64(std::uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

inline std::uint64_t hash_coords_63(
    std::int64_t ux,
    std::int64_t uy,
    std::int64_t uz
) noexcept {
    std::uint64_t h = hash_mix64(static_cast<std::uint64_t>(ux) * 0x9E3779B97F4A7C15ULL);
    h ^= hash_mix64(static_cast<std::uint64_t>(uy) * 0xBF58476D1CE4E5B9ULL);
    h ^= hash_mix64(static_cast<std::uint64_t>(uz) * 0x94D049BB133111EBULL);
    // Clear bit 63 so kEmptySlotKey (~0ULL) can never collide.
    return h & ~(1ULL << 63);
}

inline std::int64_t next_pow2(std::int64_t v) noexcept {
    std::int64_t p = 16;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

struct AABB3d {
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    double min_z = std::numeric_limits<double>::infinity();
    double max_z = -std::numeric_limits<double>::infinity();

    inline void expand(double x, double y, double z) noexcept {
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
        if (z < min_z) min_z = z;
        if (z > max_z) max_z = z;
    }

    inline void expand(const AABB3d& other) noexcept {
        if (other.min_x < min_x) min_x = other.min_x;
        if (other.max_x > max_x) max_x = other.max_x;
        if (other.min_y < min_y) min_y = other.min_y;
        if (other.max_y > max_y) max_y = other.max_y;
        if (other.min_z < min_z) min_z = other.min_z;
        if (other.max_z > max_z) max_z = other.max_z;
    }
};

inline double point_to_aabb_dist_sq(
    double px,
    double py,
    double pz,
    const AABB3d& box
) noexcept {
    double dx = 0.0;
    if (px < box.min_x) {
        dx = box.min_x - px;
    } else if (px > box.max_x) {
        dx = px - box.max_x;
    }

    double dy = 0.0;
    if (py < box.min_y) {
        dy = box.min_y - py;
    } else if (py > box.max_y) {
        dy = py - box.max_y;
    }

    double dz = 0.0;
    if (pz < box.min_z) {
        dz = box.min_z - pz;
    } else if (pz > box.max_z) {
        dz = pz - box.max_z;
    }

    return dx * dx + dy * dy + dz * dz;
}

AABB3d validate_and_compute_aabb(const ConstPointsRef& points, int eff_threads) {
    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    std::vector<AABB3d> local_boxes(static_cast<std::size_t>(eff_threads));
    std::vector<int> local_err(static_cast<std::size_t>(eff_threads), 0);

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
#ifdef _OPENMP
        const int tid  = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
#else
        const int tid  = 0;
        const int nthr = 1;
#endif
        const std::int64_t start = (n_pts * static_cast<std::int64_t>(tid)) / nthr;
        const std::int64_t end   = (n_pts * static_cast<std::int64_t>(tid + 1)) / nthr;

        AABB3d box;
        int err = 0;
        for (std::int64_t i = start; i < end; ++i) {
            const double px = points(i, 0);
            const double py = points(i, 1);
            const double pz = points(i, 2);
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                err = 1;
                break;
            }
            box.expand(px, py, pz);
        }
        local_boxes[static_cast<std::size_t>(tid)] = box;
        local_err[static_cast<std::size_t>(tid)]   = err;
    }

    AABB3d global_box;
    for (int t = 0; t < eff_threads; ++t) {
        if (local_err[static_cast<std::size_t>(t)] != 0) {
            throw std::invalid_argument(
                "neighborhood: input point cloud contains NaN or Inf coordinates."
            );
        }
        global_box.expand(local_boxes[static_cast<std::size_t>(t)]);
    }
    return global_box;
}

double choose_adaptive_sor_cell_size(
    const ConstPointsRef& points,
    const AABB3d& full_aabb,
    int k_neighbors
) {
    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    const double full_dx     = std::max(0.0, full_aabb.max_x - full_aabb.min_x);
    const double full_dy     = std::max(0.0, full_aabb.max_y - full_aabb.min_y);
    const double full_dz     = std::max(0.0, full_aabb.max_z - full_aabb.min_z);
    const double max_full    = std::max({full_dx, full_dy, full_dz});

    double dx = full_dx;
    double dy = full_dy;
    double dz = full_dz;

    // Subsampled inter-percentile (5%-95%) extent prevents isolated far outliers
    // from inflating the adaptive grid cell size and collapsing all inliers into 1 cell.
    if (n_pts >= 64) {
        const std::int64_t sample_n = std::min<std::int64_t>(n_pts, 2048);
        std::vector<double> sx(static_cast<std::size_t>(sample_n));
        std::vector<double> sy(static_cast<std::size_t>(sample_n));
        std::vector<double> sz(static_cast<std::size_t>(sample_n));
        for (std::int64_t s = 0; s < sample_n; ++s) {
            const std::int64_t idx = (s * n_pts) / sample_n;
            sx[static_cast<std::size_t>(s)] = points(idx, 0);
            sy[static_cast<std::size_t>(s)] = points(idx, 1);
            sz[static_cast<std::size_t>(s)] = points(idx, 2);
        }
        const std::size_t lo = static_cast<std::size_t>(sample_n * 5 / 100);
        const std::size_t hi = static_cast<std::size_t>(sample_n * 95 / 100);

        auto quantile_span = [&](std::vector<double>& v) -> double {
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo), v.end());
            const double v_lo = v[lo];
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(hi), v.end());
            const double v_hi = v[hi];
            return std::max(0.0, v_hi - v_lo) / 0.90;
        };

        const double qx = quantile_span(sx);
        const double qy = quantile_span(sy);
        const double qz = quantile_span(sz);
        if (std::max({qx, qy, qz}) > 1e-12) {
            dx = qx;
            dy = qy;
            dz = qz;
        }
    }

    std::array<double, 3> ext = {dx, dy, dz};
    std::sort(ext.begin(), ext.end(), std::greater<double>());
    const double e0 = ext[0];
    const double e1 = ext[1];
    const double e2 = ext[2];

    const double target_pts = static_cast<double>(std::max(k_neighbors, 16));
    const double n_dbl      = static_cast<double>(std::max<std::int64_t>(1, n_pts));

    double cell_size = 1.0;
    if (e0 > 1e-12) {
        const double dim_eps = e0 * 1e-6;
        if (e2 > dim_eps) {
            // 3D volumetric cloud
            cell_size = std::cbrt((e0 * e1 * e2) * target_pts / n_dbl);
        } else if (e1 > dim_eps) {
            // 2D planar / sheet cloud fallback
            cell_size = std::sqrt((e0 * e1) * target_pts / n_dbl);
        } else {
            // 1D collinear cloud fallback
            cell_size = (e0 * target_pts) / n_dbl;
        }
    }

    const double min_safe = std::max(1e-9, max_full / static_cast<double>(kVoxelMaxSpan - 16));
    if (!std::isfinite(cell_size) || cell_size < min_safe) {
        cell_size = min_safe;
    }
    return cell_size;
}

struct GridPoint {
    double x;
    double y;
    double z;
    std::int64_t orig_idx;
};

struct CellRecord {
    std::int64_t ux;
    std::int64_t uy;
    std::int64_t uz;
    AABB3d aabb;
};

struct CellHashSlot {
    std::uint64_t key;
    std::int64_t cell_id;
};

struct PointCellTag {
    std::uint64_t packed_key;
    std::int64_t ux;
    std::int64_t uy;
    std::int64_t uz;
    std::int64_t orig_idx;
};

void sort_tags_64bit(std::vector<PointCellTag>& tags) {
    const std::int64_t n = static_cast<std::int64_t>(tags.size());
    if (n <= 1) {
        return;
    }
    if (n < 65536) {
        std::sort(tags.begin(), tags.end(), [](const PointCellTag& a, const PointCellTag& b) {
            if (a.packed_key != b.packed_key) return a.packed_key < b.packed_key;
            return a.orig_idx < b.orig_idx;
        });
        return;
    }

    // Stable 4-pass 16-bit LSB radix sort preserves initial ascending orig_idx tie-order.
    std::vector<PointCellTag> tmp(static_cast<std::size_t>(n));
    std::vector<std::int64_t> hist(65536);
    PointCellTag* src = tags.data();
    PointCellTag* dst = tmp.data();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = pass * 16;
        std::fill(hist.begin(), hist.end(), 0);
        for (std::int64_t i = 0; i < n; ++i) {
            const std::size_t b = static_cast<std::size_t>((src[i].packed_key >> shift) & 0xFFFFULL);
            hist[b] += 1;
        }

        std::int64_t offset = 0;
        bool single_bucket  = false;
        for (std::size_t b = 0; b < 65536; ++b) {
            const std::int64_t c = hist[b];
            if (c == n) {
                single_bucket = true;
                break;
            }
            hist[b] = offset;
            offset += c;
        }
        if (single_bucket) {
            continue;
        }

        for (std::int64_t i = 0; i < n; ++i) {
            const std::size_t b = static_cast<std::size_t>((src[i].packed_key >> shift) & 0xFFFFULL);
            dst[hist[b]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != tags.data()) {
        std::copy(src, src + n, tags.data());
    }
}

struct FlattenedCSRGrid {
    double origin_x  = 0.0;
    double origin_y  = 0.0;
    double origin_z  = 0.0;
    double cell_size = 1.0;
    double inv_cs    = 1.0;

    std::int64_t max_ux = 0;
    std::int64_t max_uy = 0;
    std::int64_t max_uz = 0;
    bool fits_64bit     = true;

    std::int64_t num_cells = 0;
    std::vector<std::int64_t> cell_offsets; // (num_cells + 1)
    std::vector<CellRecord> cells;          // (num_cells)
    std::vector<GridPoint> grid_points;     // (N) cell-reordered contiguous points

    // Flat open-addressing lookup table: shifted cell key -> cell_id in [0, num_cells - 1]
    std::uint64_t table_mask = 0;
    std::vector<CellHashSlot> table;

    // 2-level coarse macro-cell AABB hierarchy for exact distant-outlier k-NN fallback
    std::vector<AABB3d> macro_aabbs;
    std::vector<AABB3d> super_aabbs;

    inline void quantize(
        double px,
        double py,
        double pz,
        std::int64_t& ux,
        std::int64_t& uy,
        std::int64_t& uz
    ) const noexcept {
        ux = static_cast<std::int64_t>(std::floor((px - origin_x) * inv_cs));
        uy = static_cast<std::int64_t>(std::floor((py - origin_y) * inv_cs));
        uz = static_cast<std::int64_t>(std::floor((pz - origin_z) * inv_cs));
    }

    inline std::int64_t find_cell(
        std::int64_t ux,
        std::int64_t uy,
        std::int64_t uz
    ) const noexcept {
        if (ux < 0 || ux > max_ux || uy < 0 || uy > max_uy || uz < 0 || uz > max_uz) {
            return -1;
        }
        if (fits_64bit) {
            const std::uint64_t key = pack_voxel_key_64(
                static_cast<std::uint64_t>(ux),
                static_cast<std::uint64_t>(uy),
                static_cast<std::uint64_t>(uz)
            );
            std::uint64_t slot = hash_mix64(key) & table_mask;
            for (;;) {
                const CellHashSlot& entry = table[static_cast<std::size_t>(slot)];
                if (entry.key == key) {
                    return entry.cell_id;
                }
                if (entry.key == kEmptySlotKey) {
                    return -1;
                }
                slot = (slot + 1ULL) & table_mask;
            }
        } else {
            const std::uint64_t h = hash_coords_63(ux, uy, uz);
            std::uint64_t slot    = hash_mix64(h) & table_mask;
            for (;;) {
                const CellHashSlot& entry = table[static_cast<std::size_t>(slot)];
                if (entry.key == kEmptySlotKey) {
                    return -1;
                }
                if (entry.key == h) {
                    const CellRecord& c = cells[static_cast<std::size_t>(entry.cell_id)];
                    if (c.ux == ux && c.uy == uy && c.uz == uz) {
                        return entry.cell_id;
                    }
                }
                slot = (slot + 1ULL) & table_mask;
            }
        }
    }
};

FlattenedCSRGrid build_csr_grid(
    const ConstPointsRef& points,
    const AABB3d& aabb,
    double cell_size,
    bool build_macro_hierarchy,
    int eff_threads
) {
    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());

    FlattenedCSRGrid grid;
    grid.origin_x  = aabb.min_x;
    grid.origin_y  = aabb.min_y;
    grid.origin_z  = aabb.min_z;
    grid.cell_size = cell_size;
    grid.inv_cs    = 1.0 / cell_size;

    const double max_sx = (aabb.max_x - grid.origin_x) * grid.inv_cs;
    const double max_sy = (aabb.max_y - grid.origin_y) * grid.inv_cs;
    const double max_sz = (aabb.max_z - grid.origin_z) * grid.inv_cs;
    if (!(max_sx >= 0.0 && max_sx <= kMaxScaledGridCoord &&
          max_sy >= 0.0 && max_sy <= kMaxScaledGridCoord &&
          max_sz >= 0.0 && max_sz <= kMaxScaledGridCoord)) {
        throw std::invalid_argument(
            "neighborhood: point cloud extent / cell_size overflows 64-bit integer grid."
        );
    }

    grid.max_ux = static_cast<std::int64_t>(std::floor(max_sx));
    grid.max_uy = static_cast<std::int64_t>(std::floor(max_sy));
    grid.max_uz = static_cast<std::int64_t>(std::floor(max_sz));

    grid.fits_64bit =
        (static_cast<std::uint64_t>(grid.max_ux) < kVoxelMaxSpan) &&
        (static_cast<std::uint64_t>(grid.max_uy) < kVoxelMaxSpan) &&
        (static_cast<std::uint64_t>(grid.max_uz) < kVoxelMaxSpan);

    std::vector<PointCellTag> tags(static_cast<std::size_t>(n_pts));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
    for (std::int64_t i = 0; i < n_pts; ++i) {
        std::int64_t ux = 0;
        std::int64_t uy = 0;
        std::int64_t uz = 0;
        grid.quantize(points(i, 0), points(i, 1), points(i, 2), ux, uy, uz);
        if (ux < 0) ux = 0;
        if (uy < 0) uy = 0;
        if (uz < 0) uz = 0;

        const std::uint64_t key = grid.fits_64bit
                                      ? pack_voxel_key_64(
                                            static_cast<std::uint64_t>(ux),
                                            static_cast<std::uint64_t>(uy),
                                            static_cast<std::uint64_t>(uz)
                                        )
                                      : hash_coords_63(ux, uy, uz);
        tags[static_cast<std::size_t>(i)] = PointCellTag{key, ux, uy, uz, i};
    }

    if (grid.fits_64bit) {
        sort_tags_64bit(tags);
    } else {
        std::sort(tags.begin(), tags.end(), [](const PointCellTag& a, const PointCellTag& b) {
            if (a.ux != b.ux) return a.ux < b.ux;
            if (a.uy != b.uy) return a.uy < b.uy;
            if (a.uz != b.uz) return a.uz < b.uz;
            return a.orig_idx < b.orig_idx;
        });
    }

    // Reorder points contiguously for L1 cache locality during cell scans.
    grid.grid_points.resize(static_cast<std::size_t>(n_pts));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const std::int64_t orig = tags[static_cast<std::size_t>(i)].orig_idx;
        grid.grid_points[static_cast<std::size_t>(i)] = GridPoint{
            points(orig, 0),
            points(orig, 1),
            points(orig, 2),
            orig
        };
    }

    // Run-length encode occupied cells into CSR offsets.
    grid.cell_offsets.reserve(static_cast<std::size_t>(std::min<std::int64_t>(n_pts + 1, 65536)));
    grid.cells.reserve(static_cast<std::size_t>(std::min<std::int64_t>(n_pts, 65536)));

    grid.cell_offsets.push_back(0);
    for (std::int64_t i = 0; i < n_pts;) {
        const PointCellTag& first = tags[static_cast<std::size_t>(i)];
        std::int64_t j            = i + 1;
        if (grid.fits_64bit) {
            while (j < n_pts &&
                   tags[static_cast<std::size_t>(j)].packed_key == first.packed_key) {
                ++j;
            }
        } else {
            while (j < n_pts &&
                   tags[static_cast<std::size_t>(j)].ux == first.ux &&
                   tags[static_cast<std::size_t>(j)].uy == first.uy &&
                   tags[static_cast<std::size_t>(j)].uz == first.uz) {
                ++j;
            }
        }
        CellRecord rec;
        rec.ux = first.ux;
        rec.uy = first.uy;
        rec.uz = first.uz;
        grid.cells.push_back(rec);
        grid.cell_offsets.push_back(j);
        i = j;
    }

    grid.num_cells = static_cast<std::int64_t>(grid.cells.size());

    // Build flat open-addressing lookup table with load factor <= 0.5.
    const std::int64_t cap = next_pow2(std::max<std::int64_t>(16, grid.num_cells * 2));
    grid.table_mask        = static_cast<std::uint64_t>(cap - 1);
    grid.table.assign(static_cast<std::size_t>(cap), CellHashSlot{kEmptySlotKey, -1});

    for (std::int64_t c = 0; c < grid.num_cells; ++c) {
        const CellRecord& rec   = grid.cells[static_cast<std::size_t>(c)];
        const std::uint64_t key = grid.fits_64bit
                                      ? pack_voxel_key_64(
                                            static_cast<std::uint64_t>(rec.ux),
                                            static_cast<std::uint64_t>(rec.uy),
                                            static_cast<std::uint64_t>(rec.uz)
                                        )
                                      : hash_coords_63(rec.ux, rec.uy, rec.uz);
        std::uint64_t slot = hash_mix64(key) & grid.table_mask;
        while (grid.table[static_cast<std::size_t>(slot)].key != kEmptySlotKey) {
            slot = (slot + 1ULL) & grid.table_mask;
        }
        grid.table[static_cast<std::size_t>(slot)] = CellHashSlot{key, c};
    }

    if (build_macro_hierarchy && grid.num_cells > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
        for (std::int64_t c = 0; c < grid.num_cells; ++c) {
            const std::int64_t p_begin = grid.cell_offsets[static_cast<std::size_t>(c)];
            const std::int64_t p_end   = grid.cell_offsets[static_cast<std::size_t>(c + 1)];
            AABB3d box;
            for (std::int64_t p = p_begin; p < p_end; ++p) {
                const GridPoint& gp = grid.grid_points[static_cast<std::size_t>(p)];
                box.expand(gp.x, gp.y, gp.z);
            }
            grid.cells[static_cast<std::size_t>(c)].aabb = box;
        }

        const std::int64_t num_macro =
            (grid.num_cells + kMacroBlockSz - 1) / kMacroBlockSz;
        grid.macro_aabbs.resize(static_cast<std::size_t>(num_macro));
        for (std::int64_t mb = 0; mb < num_macro; ++mb) {
            const std::int64_t c0 = mb * kMacroBlockSz;
            const std::int64_t c1 = std::min(grid.num_cells, c0 + kMacroBlockSz);
            AABB3d box;
            for (std::int64_t c = c0; c < c1; ++c) {
                box.expand(grid.cells[static_cast<std::size_t>(c)].aabb);
            }
            grid.macro_aabbs[static_cast<std::size_t>(mb)] = box;
        }

        const std::int64_t num_super =
            (num_macro + kSuperBlockSz - 1) / kSuperBlockSz;
        grid.super_aabbs.resize(static_cast<std::size_t>(num_super));
        for (std::int64_t sb = 0; sb < num_super; ++sb) {
            const std::int64_t m0 = sb * kSuperBlockSz;
            const std::int64_t m1 = std::min(num_macro, m0 + kSuperBlockSz);
            AABB3d box;
            for (std::int64_t mb = m0; mb < m1; ++mb) {
                box.expand(grid.macro_aabbs[static_cast<std::size_t>(mb)]);
            }
            grid.super_aabbs[static_cast<std::size_t>(sb)] = box;
        }
    }

    return grid;
}

inline void max_heap_push(
    double* heap,
    int& heap_size,
    int capacity,
    double dist_sq
) noexcept {
    if (heap_size < capacity) {
        int pos = heap_size++;
        while (pos > 0) {
            const int parent = (pos - 1) >> 1;
            if (heap[parent] >= dist_sq) {
                break;
            }
            heap[pos] = heap[parent];
            pos       = parent;
        }
        heap[pos] = dist_sq;
    } else if (dist_sq < heap[0]) {
        int pos = 0;
        for (;;) {
            const int left = (pos << 1) + 1;
            if (left >= capacity) {
                break;
            }
            const int right   = left + 1;
            const int largest = (right < capacity && heap[right] > heap[left]) ? right : left;
            if (dist_sq >= heap[largest]) {
                break;
            }
            heap[pos] = heap[largest];
            pos       = largest;
        }
        heap[pos] = dist_sq;
    }
}

inline void scan_cell_knn(
    const FlattenedCSRGrid& grid,
    std::int64_t cell_id,
    double px,
    double py,
    double pz,
    std::int64_t exclude_orig_idx,
    double* heap,
    int& heap_size,
    int k_eff
) noexcept {
    const std::int64_t p_begin = grid.cell_offsets[static_cast<std::size_t>(cell_id)];
    const std::int64_t p_end   = grid.cell_offsets[static_cast<std::size_t>(cell_id + 1)];
    for (std::int64_t p = p_begin; p < p_end; ++p) {
        const GridPoint& gp = grid.grid_points[static_cast<std::size_t>(p)];
        if (gp.orig_idx == exclude_orig_idx) {
            continue;
        }
        const double dx = gp.x - px;
        const double dy = gp.y - py;
        const double dz = gp.z - pz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        max_heap_push(heap, heap_size, k_eff, d2);
    }
}

inline double lower_bound_cell_dist_sq(
    double rx,
    double ry,
    double rz,
    std::int64_t qx,
    std::int64_t qy,
    std::int64_t qz,
    std::int64_t nx,
    std::int64_t ny,
    std::int64_t nz,
    double inv_cs,
    double safety_eps
) noexcept {
    auto axis_gap = [&](double r, std::int64_t q, std::int64_t n) noexcept -> double {
        if (n < q) {
            return std::max(0.0, r - (static_cast<double>(n + 1) / inv_cs) - safety_eps);
        }
        if (n > q) {
            return std::max(0.0, (static_cast<double>(n) / inv_cs) - r - safety_eps);
        }
        return 0.0;
    };
    const double gx = axis_gap(rx, qx, nx);
    const double gy = axis_gap(ry, qy, ny);
    const double gz = axis_gap(rz, qz, nz);
    return gx * gx + gy * gy + gz * gz;
}

struct NeighborOffset {
    double dist_sq;
    std::int64_t orig_idx;
    double dx;
    double dy;
    double dz;
};

}  // namespace

SORResult statistical_outlier_removal(
    const ConstPointsRef& points,
    int k_neighbors,
    double std_multiplier,
    int num_threads
) {
    if (k_neighbors < 1) {
        throw std::invalid_argument(
            "statistical_outlier_removal: k_neighbors must be >= 1."
        );
    }
    if (!std::isfinite(std_multiplier) || std_multiplier < 0.0) {
        throw std::invalid_argument(
            "statistical_outlier_removal: std_multiplier must be finite and >= 0."
        );
    }

    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    SORResult result;
    if (n_pts == 0) {
        result.filtered_points.resize(0, 3);
        result.inlier_mask.resize(0);
        result.inlier_indices.resize(0);
        result.mean_distances.resize(0);
        return result;
    }

    const int requested_threads = resolve_num_threads(num_threads);
    const int eff_threads       = (n_pts < 256) ? 1 : requested_threads;

    // Validate finiteness first even on tiny point clouds.
    const AABB3d aabb = validate_and_compute_aabb(points, eff_threads);

    if (n_pts == 1) {
        result.filtered_points = points;
        result.inlier_mask.resize(1);
        result.inlier_mask(0) = 1;
        result.inlier_indices.resize(1);
        result.inlier_indices(0) = 0;
        result.mean_distances.setZero(1);
        result.global_mean        = 0.0;
        result.global_std         = 0.0;
        result.distance_threshold = 0.0;
        return result;
    }

    const int k_eff = static_cast<int>(
        std::min<std::int64_t>(static_cast<std::int64_t>(k_neighbors), n_pts - 1)
    );
    const double cell_size = choose_adaptive_sor_cell_size(points, aabb, k_eff);
    const FlattenedCSRGrid grid = build_csr_grid(points, aabb, cell_size, true, eff_threads);

    result.mean_distances.resize(n_pts);
    constexpr int kMaxShellR = 3;
    const double safety_eps  = 1e-11 * grid.cell_size;

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> heap_buf(static_cast<std::size_t>(k_eff));
        double* heap = heap_buf.data();

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (std::int64_t i = 0; i < n_pts; ++i) {
            const double px = points(i, 0);
            const double py = points(i, 1);
            const double pz = points(i, 2);

            const double rx = px - grid.origin_x;
            const double ry = py - grid.origin_y;
            const double rz = pz - grid.origin_z;

            std::int64_t qx = static_cast<std::int64_t>(std::floor(rx * grid.inv_cs));
            std::int64_t qy = static_cast<std::int64_t>(std::floor(ry * grid.inv_cs));
            std::int64_t qz = static_cast<std::int64_t>(std::floor(rz * grid.inv_cs));
            if (qx < 0) qx = 0;
            if (qy < 0) qy = 0;
            if (qz < 0) qz = 0;

            int heap_size  = 0;
            bool converged = false;

            // Phase 1: Chebyshev shell expansion R = 0, 1, 2, 3 with exact box-boundary stopping.
            for (int r = 0; r <= kMaxShellR; ++r) {
                const std::int64_t x0 = std::max<std::int64_t>(0, qx - r);
                const std::int64_t x1 = std::min<std::int64_t>(grid.max_ux, qx + r);
                const std::int64_t y0 = std::max<std::int64_t>(0, qy - r);
                const std::int64_t y1 = std::min<std::int64_t>(grid.max_uy, qy + r);
                const std::int64_t z0 = std::max<std::int64_t>(0, qz - r);
                const std::int64_t z1 = std::min<std::int64_t>(grid.max_uz, qz + r);

                for (std::int64_t nx = x0; nx <= x1; ++nx) {
                    const bool on_x = (std::abs(nx - qx) == r);
                    for (std::int64_t ny = y0; ny <= y1; ++ny) {
                        const bool on_xy = on_x || (std::abs(ny - qy) == r);
                        for (std::int64_t nz = z0; nz <= z1; ++nz) {
                            if (!on_xy && std::abs(nz - qz) != r) {
                                continue;
                            }
                            if (heap_size == k_eff) {
                                const double lb2 = lower_bound_cell_dist_sq(
                                    rx, ry, rz, qx, qy, qz, nx, ny, nz, grid.inv_cs, safety_eps
                                );
                                if (lb2 >= heap[0]) {
                                    continue;
                                }
                            }
                            const std::int64_t cid = grid.find_cell(nx, ny, nz);
                            if (cid >= 0) {
                                scan_cell_knn(grid, cid, px, py, pz, i, heap, heap_size, k_eff);
                            }
                        }
                    }
                }

                const bool covered_all =
                    (qx - r <= 0) && (qx + r >= grid.max_ux) &&
                    (qy - r <= 0) && (qy + r >= grid.max_uy) &&
                    (qz - r <= 0) && (qz + r >= grid.max_uz);
                if (covered_all) {
                    converged = true;
                    break;
                }

                if (heap_size == k_eff) {
                    const double lo_x = static_cast<double>(qx - r) / grid.inv_cs;
                    const double hi_x = static_cast<double>(qx + r + 1) / grid.inv_cs;
                    const double lo_y = static_cast<double>(qy - r) / grid.inv_cs;
                    const double hi_y = static_cast<double>(qy + r + 1) / grid.inv_cs;
                    const double lo_z = static_cast<double>(qz - r) / grid.inv_cs;
                    const double hi_z = static_cast<double>(qz + r + 1) / grid.inv_cs;

                    const double dx_b = std::min(rx - lo_x, hi_x - rx);
                    const double dy_b = std::min(ry - lo_y, hi_y - ry);
                    const double dz_b = std::min(rz - lo_z, hi_z - rz);
                    const double d_boundary =
                        std::max(0.0, std::min({dx_b, dy_b, dz_b}) - safety_eps);

                    if (heap[0] <= d_boundary * d_boundary) {
                        converged = true;
                        break;
                    }
                }
            }

            // Phase 2: Exact 2-level coarse macro-cell AABB pruning fallback for distant outliers.
            if (!converged) {
                const std::int64_t num_macro =
                    static_cast<std::int64_t>(grid.macro_aabbs.size());
                const std::int64_t num_super =
                    static_cast<std::int64_t>(grid.super_aabbs.size());

                auto visit_macro_block = [&](std::int64_t mb) {
                    if (heap_size == k_eff &&
                        point_to_aabb_dist_sq(
                            px, py, pz, grid.macro_aabbs[static_cast<std::size_t>(mb)]
                        ) >= heap[0]) {
                        return;
                    }
                    const std::int64_t c0 = mb * kMacroBlockSz;
                    const std::int64_t c1 = std::min(grid.num_cells, c0 + kMacroBlockSz);
                    for (std::int64_t c = c0; c < c1; ++c) {
                        const CellRecord& rec = grid.cells[static_cast<std::size_t>(c)];
                        if (std::max({
                                std::abs(rec.ux - qx),
                                std::abs(rec.uy - qy),
                                std::abs(rec.uz - qz)
                            }) <= kMaxShellR) {
                            continue;
                        }
                        if (heap_size == k_eff &&
                            point_to_aabb_dist_sq(px, py, pz, rec.aabb) >= heap[0]) {
                            continue;
                        }
                        scan_cell_knn(grid, c, px, py, pz, i, heap, heap_size, k_eff);
                    }
                };

                // Seed heap quickly from the closest super-block / macro-block first.
                std::int64_t best_sb = -1;
                double best_sb_d2    = std::numeric_limits<double>::infinity();
                for (std::int64_t sb = 0; sb < num_super; ++sb) {
                    const double d2 = point_to_aabb_dist_sq(
                        px, py, pz, grid.super_aabbs[static_cast<std::size_t>(sb)]
                    );
                    if (d2 < best_sb_d2) {
                        best_sb_d2 = d2;
                        best_sb    = sb;
                    }
                }

                std::int64_t seeded_mb = -1;
                if (best_sb >= 0) {
                    const std::int64_t m0 = best_sb * kSuperBlockSz;
                    const std::int64_t m1 = std::min(num_macro, m0 + kSuperBlockSz);
                    double best_mb_d2     = std::numeric_limits<double>::infinity();
                    for (std::int64_t mb = m0; mb < m1; ++mb) {
                        const double d2 = point_to_aabb_dist_sq(
                            px, py, pz, grid.macro_aabbs[static_cast<std::size_t>(mb)]
                        );
                        if (d2 < best_mb_d2) {
                            best_mb_d2 = d2;
                            seeded_mb  = mb;
                        }
                    }
                    if (seeded_mb >= 0) {
                        visit_macro_block(seeded_mb);
                    }
                }

                for (std::int64_t sb = 0; sb < num_super; ++sb) {
                    if (heap_size == k_eff &&
                        point_to_aabb_dist_sq(
                            px, py, pz, grid.super_aabbs[static_cast<std::size_t>(sb)]
                        ) >= heap[0]) {
                        continue;
                    }
                    const std::int64_t m0 = sb * kSuperBlockSz;
                    const std::int64_t m1 = std::min(num_macro, m0 + kSuperBlockSz);
                    for (std::int64_t mb = m0; mb < m1; ++mb) {
                        if (mb == seeded_mb) {
                            continue;
                        }
                        visit_macro_block(mb);
                    }
                }
            }

            double sum_dist = 0.0;
            for (int j = 0; j < heap_size; ++j) {
                sum_dist += std::sqrt(heap[j]);
            }
            result.mean_distances(i) =
                (heap_size > 0) ? (sum_dist / static_cast<double>(heap_size)) : 0.0;
        }
    }

    // Deterministic global mean and population standard deviation (matching Open3D SOR).
    double sum_mean_d = 0.0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        sum_mean_d += result.mean_distances(i);
    }
    result.global_mean = sum_mean_d / static_cast<double>(n_pts);

    double sum_sq_diff = 0.0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const double diff = result.mean_distances(i) - result.global_mean;
        sum_sq_diff += diff * diff;
    }
    result.global_std         = std::sqrt(sum_sq_diff / static_cast<double>(n_pts));
    result.distance_threshold = result.global_mean + std_multiplier * result.global_std;

    result.inlier_mask.resize(n_pts);
    std::int64_t inlier_count = 0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const std::uint8_t keep =
            (result.mean_distances(i) <= result.distance_threshold) ? 1 : 0;
        result.inlier_mask(i) = keep;
        inlier_count += static_cast<std::int64_t>(keep);
    }

    result.filtered_points.resize(inlier_count, 3);
    result.inlier_indices.resize(inlier_count);
    std::int64_t out_idx = 0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        if (result.inlier_mask(i) != 0) {
            result.filtered_points(out_idx, 0) = points(i, 0);
            result.filtered_points(out_idx, 1) = points(i, 1);
            result.filtered_points(out_idx, 2) = points(i, 2);
            result.inlier_indices(out_idx)     = i;
            ++out_idx;
        }
    }

    return result;
}

GeometricFeaturesResult compute_geometric_features(
    const ConstPointsRef& points,
    double radius,
    int max_nn,
    int num_threads
) {
    if (!std::isfinite(radius) || radius <= 0.0) {
        throw std::invalid_argument(
            "compute_geometric_features: radius must be finite and > 0."
        );
    }

    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    GeometricFeaturesResult result;
    result.normals.setZero(n_pts, 3);
    result.linearity.setZero(n_pts);
    result.planarity.setZero(n_pts);
    result.sphericity.setZero(n_pts);
    result.verticality.setZero(n_pts);
    result.neighbor_counts.setZero(n_pts);
    result.valid_mask.setZero(n_pts);

    if (n_pts == 0) {
        return result;
    }

    const int requested_threads = resolve_num_threads(num_threads);
    const int eff_threads       = (n_pts < 256) ? 1 : requested_threads;

    const AABB3d aabb = validate_and_compute_aabb(points, eff_threads);

    // Widen cell_size by 1e-12 * radius so IEEE-754 boundary rounding never straddles
    // two points at distance <= radius across > 1 cell hop; every spherical query
    // inspects strictly at most 27 cells (dx, dy, dz in {-1, 0, 1}).
    const double cell_size      = radius * (1.0 + 1e-12);
    const double radius_sq      = radius * radius;
    const FlattenedCSRGrid grid = build_csr_grid(points, aabb, cell_size, false, eff_threads);

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<NeighborOffset> neighbors;
        neighbors.reserve(64);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (std::int64_t i = 0; i < n_pts; ++i) {
            const double px = points(i, 0);
            const double py = points(i, 1);
            const double pz = points(i, 2);

            std::int64_t qx = 0;
            std::int64_t qy = 0;
            std::int64_t qz = 0;
            grid.quantize(px, py, pz, qx, qy, qz);
            if (qx < 0) qx = 0;
            if (qy < 0) qy = 0;
            if (qz < 0) qz = 0;

            neighbors.clear();

            const std::int64_t x0 = std::max<std::int64_t>(0, qx - 1);
            const std::int64_t x1 = std::min<std::int64_t>(grid.max_ux, qx + 1);
            const std::int64_t y0 = std::max<std::int64_t>(0, qy - 1);
            const std::int64_t y1 = std::min<std::int64_t>(grid.max_uy, qy + 1);
            const std::int64_t z0 = std::max<std::int64_t>(0, qz - 1);
            const std::int64_t z1 = std::min<std::int64_t>(grid.max_uz, qz + 1);

            for (std::int64_t nx = x0; nx <= x1; ++nx) {
                for (std::int64_t ny = y0; ny <= y1; ++ny) {
                    for (std::int64_t nz = z0; nz <= z1; ++nz) {
                        const std::int64_t cid = grid.find_cell(nx, ny, nz);
                        if (cid < 0) {
                            continue;
                        }
                        const std::int64_t p_begin =
                            grid.cell_offsets[static_cast<std::size_t>(cid)];
                        const std::int64_t p_end =
                            grid.cell_offsets[static_cast<std::size_t>(cid + 1)];
                        for (std::int64_t p = p_begin; p < p_end; ++p) {
                            const GridPoint& gp = grid.grid_points[static_cast<std::size_t>(p)];
                            // Demean immediately relative to query point p_i so large
                            // GIS/UTM coordinates (1e6 m) suffer zero precision loss.
                            const double dx = gp.x - px;
                            const double dy = gp.y - py;
                            const double dz = gp.z - pz;
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= radius_sq) {
                                neighbors.push_back(NeighborOffset{d2, gp.orig_idx, dx, dy, dz});
                            }
                        }
                    }
                }
            }

            if (max_nn > 0 && static_cast<int>(neighbors.size()) > max_nn) {
                std::nth_element(
                    neighbors.begin(),
                    neighbors.begin() + static_cast<std::ptrdiff_t>(max_nn),
                    neighbors.end(),
                    [](const NeighborOffset& a, const NeighborOffset& b) {
                        if (a.dist_sq != b.dist_sq) {
                            return a.dist_sq < b.dist_sq;
                        }
                        return a.orig_idx < b.orig_idx;
                    }
                );
                neighbors.resize(static_cast<std::size_t>(max_nn));
            }

            const std::int64_t count  = static_cast<std::int64_t>(neighbors.size());
            result.neighbor_counts(i) = count;
            if (count < 3) {
                continue;
            }

            const double inv_cnt = 1.0 / static_cast<double>(count);
            double mean_dx       = 0.0;
            double mean_dy       = 0.0;
            double mean_dz       = 0.0;
            for (std::int64_t k = 0; k < count; ++k) {
                const NeighborOffset& nb = neighbors[static_cast<std::size_t>(k)];
                mean_dx += nb.dx;
                mean_dy += nb.dy;
                mean_dz += nb.dz;
            }
            mean_dx *= inv_cnt;
            mean_dy *= inv_cnt;
            mean_dz *= inv_cnt;

            double c00 = 0.0;
            double c01 = 0.0;
            double c02 = 0.0;
            double c11 = 0.0;
            double c12 = 0.0;
            double c22 = 0.0;
            for (std::int64_t k = 0; k < count; ++k) {
                const NeighborOffset& nb = neighbors[static_cast<std::size_t>(k)];
                const double ux          = nb.dx - mean_dx;
                const double uy          = nb.dy - mean_dy;
                const double uz          = nb.dz - mean_dz;
                c00 += ux * ux;
                c01 += ux * uy;
                c02 += ux * uz;
                c11 += uy * uy;
                c12 += uy * uz;
                c22 += uz * uz;
            }

            Eigen::Matrix3d cov;
            cov(0, 0) = c00 * inv_cnt;
            cov(0, 1) = c01 * inv_cnt;
            cov(0, 2) = c02 * inv_cnt;
            cov(1, 0) = cov(0, 1);
            cov(1, 1) = c11 * inv_cnt;
            cov(1, 2) = c12 * inv_cnt;
            cov(2, 0) = cov(0, 2);
            cov(2, 1) = cov(1, 2);
            cov(2, 2) = c22 * inv_cnt;

            solver.compute(cov);
            if (solver.info() != Eigen::Success) {
                continue;
            }

            // SelfAdjointEigenSolver returns ascending eigenvalues: evals(0) <= evals(1) <= evals(2).
            const double e3 = std::max(0.0, solver.eigenvalues()(0));
            const double e2 = std::max(0.0, solver.eigenvalues()(1));
            const double e1 = std::max(0.0, solver.eigenvalues()(2));

            if (e1 <= 1e-12) {
                continue;
            }

            Eigen::Vector3d n  = solver.eigenvectors().col(0);
            const double n_len = n.norm();
            if (n_len <= 0.0) {
                continue;
            }
            n /= n_len;

            // Orient normal with n_z >= 0 (tie-break n_x >= 0, then n_y >= 0).
            bool flip = false;
            if (n.z() < 0.0) {
                flip = true;
            } else if (n.z() == 0.0) {
                if (n.x() < 0.0 || (n.x() == 0.0 && n.y() < 0.0)) {
                    flip = true;
                }
            }
            if (flip) {
                n = -n;
            }
            if (n.z() == 0.0) {
                n.z() = 0.0;
            }

            const double inv_e1 = 1.0 / e1;
            result.normals(i, 0) = n.x();
            result.normals(i, 1) = n.y();
            result.normals(i, 2) = n.z();

            result.linearity(i)   = std::clamp((e1 - e2) * inv_e1, 0.0, 1.0);
            result.planarity(i)   = std::clamp((e2 - e3) * inv_e1, 0.0, 1.0);
            result.sphericity(i)  = std::clamp(e3 * inv_e1, 0.0, 1.0);
            result.verticality(i) = std::clamp(1.0 - std::abs(n.z()), 0.0, 1.0);
            result.valid_mask(i)  = 1;
        }
    }

    return result;
}

}  // namespace pc_geo_ops
