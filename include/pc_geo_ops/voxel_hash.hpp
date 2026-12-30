#pragma once

#include <cstdint>
#include <stdexcept>
#include "pc_geo_ops/types.hpp"

namespace pc_geo_ops {

// 21 bits per shifted non-negative axis -> up to 2,097,151 cells per axis
// (> 104 km extent at 5 cm voxel resolution) with 100% collision-free 64-bit keys.
inline constexpr std::uint64_t kVoxelAxisBits = 21;
inline constexpr std::uint64_t kVoxelMaxSpan  = (1ULL << kVoxelAxisBits);
inline constexpr std::uint64_t kVoxelAxisMask = kVoxelMaxSpan - 1ULL;

inline std::uint64_t pack_voxel_key_64(
    std::uint64_t ux,
    std::uint64_t uy,
    std::uint64_t uz
) noexcept {
    return ((ux & kVoxelAxisMask) << 42) |
           ((uy & kVoxelAxisMask) << 21) |
           (uz & kVoxelAxisMask);
}

inline void unpack_voxel_key_64(
    std::uint64_t key,
    std::uint64_t& ux,
    std::uint64_t& uy,
    std::uint64_t& uz
) noexcept {
    ux = (key >> 42) & kVoxelAxisMask;
    uy = (key >> 21) & kVoxelAxisMask;
    uz = key & kVoxelAxisMask;
}

struct VoxelDownsampleResult {
    MatrixX3dRM points;         // (M, 3) aggregated voxel centroids
    VectorXd intensities;       // (M,) aggregated mean intensity (empty if not provided)
    MatrixX3i64RM voxel_coords; // (M, 3) global integer floor coordinates (ix, iy, iz)
    VectorXi64 counts;          // (M,) point count per occupied voxel
    VectorXi64 raw_to_voxel;    // (N,) inverse index in [0, M-1] for every input point
};

/**
 * Collision-free 64-bit spatial voxel hashing downsampling with centroid & intensity
 * aggregation and deterministic raw-to-voxel inverse index generation.
 *
 * Voxels are ordered deterministically by ascending shifted 64-bit spatial key so
 * single-thread and OpenMP multi-thread runs produce identical voxel indices.
 *
 * @param points      (N, 3) row-major point coordinates.
 * @param voxel_size  Cubic voxel edge length (> 0).
 * @param intensities Optional (N,) per-point scalar intensities (pass empty VectorXd if unused).
 * @param num_threads OpenMP thread count (<= 0 uses all available hardware threads).
 */
VoxelDownsampleResult voxel_downsample(
    const ConstPointsRef& points,
    double voxel_size,
    const ConstVecRef& intensities = VectorXd(),
    int num_threads = 0
);

}  // namespace pc_geo_ops
