#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "pc_geo_ops/voxel_hash.hpp"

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

constexpr std::uint64_t kFibonacciMult = 11400714819323198485ULL;
constexpr std::uint64_t kEmptyKey      = ~std::uint64_t(0);
constexpr int kNumShards               = 64;
constexpr double kMaxScaledCoord       = 4.0e18;

inline int shard_of_key(std::uint64_t key) noexcept {
    return static_cast<int>((key * kFibonacciMult) >> 58);
}

inline std::uint64_t hash_mix64(std::uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

inline std::int64_t next_pow2(std::int64_t v) noexcept {
    std::int64_t p = 16;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

struct BucketItem {
    std::uint64_t key;
    double x;
    double y;
    double z;
    std::int64_t orig_idx;
};

struct VoxelSlot {
    std::uint64_t key;
    std::int64_t local_id;
};

struct VoxelAccum {
    std::uint64_t key;
    double sum_x;
    double sum_y;
    double sum_z;
    double sum_i;
    std::int64_t count;
};

struct KeyLocation {
    std::uint64_t key;
    std::int32_t shard;
    std::int32_t local_id;
};

void sort_key_locations(std::vector<KeyLocation>& arr) {
    const std::int64_t m = static_cast<std::int64_t>(arr.size());
    if (m <= 1) {
        return;
    }
    if (m < 65536) {
        std::sort(arr.begin(), arr.end(), [](const KeyLocation& a, const KeyLocation& b) {
            return a.key < b.key;
        });
        return;
    }

    // 4-pass 16-bit LSB radix sort over 64-bit unsigned voxel keys.
    std::vector<KeyLocation> tmp(static_cast<std::size_t>(m));
    std::vector<std::int64_t> hist(65536);
    KeyLocation* src = arr.data();
    KeyLocation* dst = tmp.data();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = pass * 16;
        std::fill(hist.begin(), hist.end(), 0);
        for (std::int64_t i = 0; i < m; ++i) {
            const std::size_t bucket = static_cast<std::size_t>((src[i].key >> shift) & 0xFFFFULL);
            hist[bucket] += 1;
        }

        std::int64_t offset = 0;
        bool single_bucket = false;
        for (std::size_t b = 0; b < 65536; ++b) {
            const std::int64_t c = hist[b];
            if (c == m) {
                single_bucket = true;
                break;
            }
            hist[b] = offset;
            offset += c;
        }
        if (single_bucket) {
            continue;
        }

        for (std::int64_t i = 0; i < m; ++i) {
            const std::size_t bucket = static_cast<std::size_t>((src[i].key >> shift) & 0xFFFFULL);
            dst[hist[bucket]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != arr.data()) {
        std::copy(src, src + m, arr.data());
    }
}

struct ThreadBounds {
    std::int64_t min_qx = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qx = std::numeric_limits<std::int64_t>::min();
    std::int64_t min_qy = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qy = std::numeric_limits<std::int64_t>::min();
    std::int64_t min_qz = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qz = std::numeric_limits<std::int64_t>::min();
    int error_code      = 0; // 1 = non-finite, 2 = coord overflow
    bool has_data       = false;
};

}  // namespace

VoxelDownsampleResult voxel_downsample(
    const ConstPointsRef& points,
    double voxel_size,
    const ConstVecRef& intensities,
    int num_threads
) {
    if (!std::isfinite(voxel_size) || voxel_size <= 0.0) {
        throw std::invalid_argument("voxel_downsample: voxel_size must be finite and > 0.");
    }

    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    const std::int64_t n_int = static_cast<std::int64_t>(intensities.size());
    const bool has_intensity = (n_int > 0);

    if (n_int != 0 && n_int != n_pts) {
        throw std::invalid_argument(
            "voxel_downsample: intensities must be empty or match points.rows()."
        );
    }

    VoxelDownsampleResult result;
    if (n_pts == 0) {
        result.points.resize(0, 3);
        result.intensities.resize(0);
        result.voxel_coords.resize(0, 3);
        result.counts.resize(0);
        result.raw_to_voxel.resize(0);
        return result;
    }

    const int requested_threads = resolve_num_threads(num_threads);
    const int eff_threads       = (n_pts < 1024) ? 1 : requested_threads;
    const double inv_vs         = 1.0 / voxel_size;

    // Pass 1: Parallel finiteness validation and integer floor min/max reduction.
    std::vector<ThreadBounds> t_bounds(static_cast<std::size_t>(eff_threads));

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

        ThreadBounds local;
        for (std::int64_t i = start; i < end; ++i) {
            const double px = points(i, 0);
            const double py = points(i, 1);
            const double pz = points(i, 2);

            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                local.error_code = 1;
                break;
            }
            if (has_intensity && !std::isfinite(intensities(i))) {
                local.error_code = 1;
                break;
            }

            const double sx = px * inv_vs;
            const double sy = py * inv_vs;
            const double sz = pz * inv_vs;
            if (!(sx >= -kMaxScaledCoord && sx <= kMaxScaledCoord &&
                  sy >= -kMaxScaledCoord && sy <= kMaxScaledCoord &&
                  sz >= -kMaxScaledCoord && sz <= kMaxScaledCoord)) {
                local.error_code = 2;
                break;
            }

            const std::int64_t qx = static_cast<std::int64_t>(std::floor(sx));
            const std::int64_t qy = static_cast<std::int64_t>(std::floor(sy));
            const std::int64_t qz = static_cast<std::int64_t>(std::floor(sz));

            if (qx < local.min_qx) local.min_qx = qx;
            if (qx > local.max_qx) local.max_qx = qx;
            if (qy < local.min_qy) local.min_qy = qy;
            if (qy > local.max_qy) local.max_qy = qy;
            if (qz < local.min_qz) local.min_qz = qz;
            if (qz > local.max_qz) local.max_qz = qz;
            local.has_data = true;
        }
        t_bounds[static_cast<std::size_t>(tid)] = local;
    }

    std::int64_t min_qx = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qx = std::numeric_limits<std::int64_t>::min();
    std::int64_t min_qy = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qy = std::numeric_limits<std::int64_t>::min();
    std::int64_t min_qz = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_qz = std::numeric_limits<std::int64_t>::min();

    for (int t = 0; t < eff_threads; ++t) {
        const ThreadBounds& b = t_bounds[static_cast<std::size_t>(t)];
        if (b.error_code == 1) {
            throw std::invalid_argument(
                "voxel_downsample: points or intensities contain NaN or Inf."
            );
        }
        if (b.error_code == 2) {
            throw std::invalid_argument(
                "voxel_downsample: scaled voxel coordinate exceeds 64-bit integer range."
            );
        }
        if (b.has_data) {
            min_qx = std::min(min_qx, b.min_qx);
            max_qx = std::max(max_qx, b.max_qx);
            min_qy = std::min(min_qy, b.min_qy);
            max_qy = std::max(max_qy, b.max_qy);
            min_qz = std::min(min_qz, b.min_qz);
            max_qz = std::max(max_qz, b.max_qz);
        }
    }

    const std::uint64_t span_x = static_cast<std::uint64_t>(max_qx - min_qx);
    const std::uint64_t span_y = static_cast<std::uint64_t>(max_qy - min_qy);
    const std::uint64_t span_z = static_cast<std::uint64_t>(max_qz - min_qz);

    if (span_x >= kVoxelMaxSpan || span_y >= kVoxelMaxSpan || span_z >= kVoxelMaxSpan) {
        throw std::invalid_argument(
            "voxel_downsample: axis voxel span exceeds 21-bit collision-free key limit."
        );
    }

    // Pass 2: Parallel 64-shard histogram over static ordered index partitions.
    std::vector<std::uint64_t> point_keys(static_cast<std::size_t>(n_pts));
    std::vector<std::array<std::int64_t, kNumShards>> thread_hists(
        static_cast<std::size_t>(eff_threads)
    );
    for (int t = 0; t < eff_threads; ++t) {
        thread_hists[static_cast<std::size_t>(t)].fill(0);
    }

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

        auto& hist = thread_hists[static_cast<std::size_t>(tid)];
        for (std::int64_t i = start; i < end; ++i) {
            const std::int64_t qx = static_cast<std::int64_t>(std::floor(points(i, 0) * inv_vs));
            const std::int64_t qy = static_cast<std::int64_t>(std::floor(points(i, 1) * inv_vs));
            const std::int64_t qz = static_cast<std::int64_t>(std::floor(points(i, 2) * inv_vs));

            const std::uint64_t ux = static_cast<std::uint64_t>(qx - min_qx);
            const std::uint64_t uy = static_cast<std::uint64_t>(qy - min_qy);
            const std::uint64_t uz = static_cast<std::uint64_t>(qz - min_qz);

            const std::uint64_t key = pack_voxel_key_64(ux, uy, uz);
            point_keys[static_cast<std::size_t>(i)] = key;
            hist[static_cast<std::size_t>(shard_of_key(key))] += 1;
        }
    }

    // Prefix sum across shards and threads (preserves strict ascending orig_idx inside each shard).
    std::array<std::int64_t, kNumShards + 1> shard_offsets{};
    std::vector<std::array<std::int64_t, kNumShards>> thread_write_pos(
        static_cast<std::size_t>(eff_threads)
    );

    std::int64_t running = 0;
    for (int s = 0; s < kNumShards; ++s) {
        shard_offsets[static_cast<std::size_t>(s)] = running;
        for (int t = 0; t < eff_threads; ++t) {
            thread_write_pos[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = running;
            running += thread_hists[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)];
        }
    }
    shard_offsets[kNumShards] = running;

    // Pass 3: Parallel scatter into 64 contiguous shard buckets.
    std::vector<BucketItem> bucket_items(static_cast<std::size_t>(n_pts));
    std::vector<double> bucket_intensities;
    if (has_intensity) {
        bucket_intensities.resize(static_cast<std::size_t>(n_pts));
    }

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

        auto write_pos = thread_write_pos[static_cast<std::size_t>(tid)];
        for (std::int64_t i = start; i < end; ++i) {
            const std::uint64_t key = point_keys[static_cast<std::size_t>(i)];
            const int s             = shard_of_key(key);
            const std::int64_t dst  = write_pos[static_cast<std::size_t>(s)]++;

            bucket_items[static_cast<std::size_t>(dst)] = BucketItem{
                key,
                points(i, 0),
                points(i, 1),
                points(i, 2),
                i
            };
            if (has_intensity) {
                bucket_intensities[static_cast<std::size_t>(dst)] = intensities(i);
            }
        }
    }

    // Free point_keys early to reduce peak memory footprint.
    {
        std::vector<std::uint64_t> empty_keys;
        point_keys.swap(empty_keys);
    }

    // Pass 4: Process 64 independent shards in parallel using L2-resident flat linear-probing tables.
    std::array<std::vector<VoxelAccum>, kNumShards> shard_accums;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
#endif
    for (std::int64_t s = 0; s < kNumShards; ++s) {
        const std::int64_t b_start = shard_offsets[static_cast<std::size_t>(s)];
        const std::int64_t b_end   = shard_offsets[static_cast<std::size_t>(s + 1)];
        const std::int64_t b_count = b_end - b_start;
        if (b_count == 0) {
            continue;
        }

        std::int64_t cap = next_pow2(
            std::max<std::int64_t>(64, std::min<std::int64_t>(b_count * 2, 32768))
        );
        std::uint64_t mask = static_cast<std::uint64_t>(cap - 1);
        std::vector<VoxelSlot> table(static_cast<std::size_t>(cap), VoxelSlot{kEmptyKey, -1});

        auto& acc = shard_accums[static_cast<std::size_t>(s)];
        acc.reserve(static_cast<std::size_t>(std::min<std::int64_t>(b_count, 16384)));

        for (std::int64_t k = b_start; k < b_end; ++k) {
            BucketItem& item        = bucket_items[static_cast<std::size_t>(k)];
            const std::uint64_t key = item.key;
            const double ins_val    = has_intensity
                                          ? bucket_intensities[static_cast<std::size_t>(k)]
                                          : 0.0;

            std::uint64_t slot = hash_mix64(key) & mask;
            std::int64_t lid   = -1;
            for (;;) {
                const std::uint64_t sk = table[static_cast<std::size_t>(slot)].key;
                if (sk == key) {
                    lid = table[static_cast<std::size_t>(slot)].local_id;
                    VoxelAccum& a = acc[static_cast<std::size_t>(lid)];
                    a.sum_x += item.x;
                    a.sum_y += item.y;
                    a.sum_z += item.z;
                    a.sum_i += ins_val;
                    a.count += 1;
                    break;
                }
                if (sk == kEmptyKey) {
                    lid = static_cast<std::int64_t>(acc.size());
                    table[static_cast<std::size_t>(slot)].key      = key;
                    table[static_cast<std::size_t>(slot)].local_id = lid;
                    acc.push_back(VoxelAccum{key, item.x, item.y, item.z, ins_val, 1});
                    break;
                }
                slot = (slot + 1ULL) & mask;
            }

            // Store shard-local voxel index in-place for final raw_to_voxel scatter.
            item.key = static_cast<std::uint64_t>(lid);

            if (static_cast<std::int64_t>(acc.size()) * 2 > cap) {
                cap *= 2;
                mask = static_cast<std::uint64_t>(cap - 1);
                table.assign(static_cast<std::size_t>(cap), VoxelSlot{kEmptyKey, -1});
                const std::int64_t acc_n = static_cast<std::int64_t>(acc.size());
                for (std::int64_t j = 0; j < acc_n; ++j) {
                    const std::uint64_t rk = acc[static_cast<std::size_t>(j)].key;
                    std::uint64_t rs       = hash_mix64(rk) & mask;
                    while (table[static_cast<std::size_t>(rs)].key != kEmptyKey) {
                        rs = (rs + 1ULL) & mask;
                    }
                    table[static_cast<std::size_t>(rs)].key      = rk;
                    table[static_cast<std::size_t>(rs)].local_id = j;
                }
            }
        }
    }

    // Pass 5: Globally sort M unique voxel keys ascending for 100% deterministic voxel ordering.
    std::array<std::int64_t, kNumShards + 1> voxel_base{};
    std::int64_t total_voxels = 0;
    for (int s = 0; s < kNumShards; ++s) {
        voxel_base[static_cast<std::size_t>(s)] = total_voxels;
        total_voxels += static_cast<std::int64_t>(shard_accums[static_cast<std::size_t>(s)].size());
    }
    voxel_base[kNumShards] = total_voxels;

    std::vector<KeyLocation> order(static_cast<std::size_t>(total_voxels));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
    for (std::int64_t s = 0; s < kNumShards; ++s) {
        const auto& acc         = shard_accums[static_cast<std::size_t>(s)];
        const std::int64_t base = voxel_base[static_cast<std::size_t>(s)];
        const std::int64_t m_s  = static_cast<std::int64_t>(acc.size());
        for (std::int64_t j = 0; j < m_s; ++j) {
            order[static_cast<std::size_t>(base + j)] = KeyLocation{
                acc[static_cast<std::size_t>(j)].key,
                static_cast<std::int32_t>(s),
                static_cast<std::int32_t>(j)
            };
        }
    }

    sort_key_locations(order);

    result.points.resize(total_voxels, 3);
    if (has_intensity) {
        result.intensities.resize(total_voxels);
    } else {
        result.intensities.resize(0);
    }
    result.voxel_coords.resize(total_voxels, 3);
    result.counts.resize(total_voxels);
    result.raw_to_voxel.resize(n_pts);

    std::vector<std::int64_t> uid_to_sorted(static_cast<std::size_t>(total_voxels));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
    for (std::int64_t rank = 0; rank < total_voxels; ++rank) {
        const KeyLocation loc = order[static_cast<std::size_t>(rank)];
        const std::int64_t uid =
            voxel_base[static_cast<std::size_t>(loc.shard)] +
            static_cast<std::int64_t>(loc.local_id);
        uid_to_sorted[static_cast<std::size_t>(uid)] = rank;

        const VoxelAccum& a = shard_accums[static_cast<std::size_t>(loc.shard)]
                                          [static_cast<std::size_t>(loc.local_id)];
        const double inv_cnt = 1.0 / static_cast<double>(a.count);

        result.points(rank, 0) = a.sum_x * inv_cnt;
        result.points(rank, 1) = a.sum_y * inv_cnt;
        result.points(rank, 2) = a.sum_z * inv_cnt;
        if (has_intensity) {
            result.intensities(rank) = a.sum_i * inv_cnt;
        }
        result.counts(rank) = a.count;

        std::uint64_t ux = 0;
        std::uint64_t uy = 0;
        std::uint64_t uz = 0;
        unpack_voxel_key_64(loc.key, ux, uy, uz);
        result.voxel_coords(rank, 0) = min_qx + static_cast<std::int64_t>(ux);
        result.voxel_coords(rank, 1) = min_qy + static_cast<std::int64_t>(uy);
        result.voxel_coords(rank, 2) = min_qz + static_cast<std::int64_t>(uz);
    }

    // Pass 6: Parallel inverse index write-back to raw_to_voxel.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
#endif
    for (std::int64_t s = 0; s < kNumShards; ++s) {
        const std::int64_t b_start = shard_offsets[static_cast<std::size_t>(s)];
        const std::int64_t b_end   = shard_offsets[static_cast<std::size_t>(s + 1)];
        const std::int64_t base    = voxel_base[static_cast<std::size_t>(s)];

        for (std::int64_t k = b_start; k < b_end; ++k) {
            const BucketItem& item = bucket_items[static_cast<std::size_t>(k)];
            const std::int64_t uid = base + static_cast<std::int64_t>(item.key);
            result.raw_to_voxel(item.orig_idx) = uid_to_sorted[static_cast<std::size_t>(uid)];
        }
    }

    return result;
}

}  // namespace pc_geo_ops
