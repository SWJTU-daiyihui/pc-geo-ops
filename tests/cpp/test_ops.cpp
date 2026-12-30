#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <gtest/gtest.h>

#include "pc_geo_ops/csf_dem.hpp"
#include "pc_geo_ops/icp.hpp"
#include "pc_geo_ops/neighborhood.hpp"
#include "pc_geo_ops/types.hpp"
#include "pc_geo_ops/voxel_hash.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace pc_geo_ops {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

double rotation_geodesic_error(
    const Eigen::Matrix3d& r_est,
    const Eigen::Matrix3d& r_gt
) {
    const Eigen::Matrix3d r_diff = r_est.transpose() * r_gt;
    const double cos_theta = std::clamp(0.5 * (r_diff.trace() - 1.0), -1.0, 1.0);
    return std::acos(cos_theta);
}

// Synthesize a 3-surface 3D target cloud (undulating floor + X wall + Y wall)
// with exact analytical unit normals so all 6 SE(3) DOFs are strongly observable.
void build_multi_surface_icp_target(
    MatrixX3dRM& target,
    MatrixX3dRM& target_normals
) {
    std::vector<Eigen::Vector3d> pts;
    std::vector<Eigen::Vector3d> nrms;
    pts.reserve(2700);
    nrms.reserve(2700);

    // Surface 1: Smooth undulating floor z = 0.25 * sin(0.8*x) * cos(0.8*y) on [-2, 2]^2
    for (int ix = 0; ix < 30; ++ix) {
        const double x = -2.0 + 4.0 * static_cast<double>(ix) / 29.0;
        for (int iy = 0; iy < 30; ++iy) {
            const double y  = -2.0 + 4.0 * static_cast<double>(iy) / 29.0;
            const double z  = 0.25 * std::sin(0.8 * x) * std::cos(0.8 * y);
            const double zx = 0.20 * std::cos(0.8 * x) * std::cos(0.8 * y);
            const double zy = -0.20 * std::sin(0.8 * x) * std::sin(0.8 * y);
            Eigen::Vector3d n(-zx, -zy, 1.0);
            n.normalize();
            pts.emplace_back(x, y, z);
            nrms.push_back(n);
        }
    }

    // Surface 2: Vertical wall at x = -2.2, y in [-2, 2], z in [0.2, 2.6]
    for (int iy = 0; iy < 30; ++iy) {
        const double y = -2.0 + 4.0 * static_cast<double>(iy) / 29.0;
        for (int iz = 0; iz < 30; ++iz) {
            const double z = 0.2 + 2.4 * static_cast<double>(iz) / 29.0;
            pts.emplace_back(-2.2, y, z);
            nrms.emplace_back(1.0, 0.0, 0.0);
        }
    }

    // Surface 3: Vertical wall at y = -2.2, x in [-2, 2], z in [0.2, 2.6]
    for (int ix = 0; ix < 30; ++ix) {
        const double x = -2.0 + 4.0 * static_cast<double>(ix) / 29.0;
        for (int iz = 0; iz < 30; ++iz) {
            const double z = 0.2 + 2.4 * static_cast<double>(iz) / 29.0;
            pts.emplace_back(x, -2.2, z);
            nrms.emplace_back(0.0, 1.0, 0.0);
        }
    }

    const std::int64_t n = static_cast<std::int64_t>(pts.size());
    target.resize(n, 3);
    target_normals.resize(n, 3);
    for (std::int64_t i = 0; i < n; ++i) {
        target.row(i)         = pts[static_cast<std::size_t>(i)].transpose();
        target_normals.row(i) = nrms[static_cast<std::size_t>(i)].transpose();
    }
}

// ============================================================================
// 1. Voxel Hashing Tests
// ============================================================================

TEST(VoxelHashTest, KeyPackUnpackRoundTrip) {
    const std::uint64_t ux = 0ULL;
    const std::uint64_t uy = 1048575ULL;
    const std::uint64_t uz = kVoxelAxisMask;

    const std::uint64_t key = pack_voxel_key_64(ux, uy, uz);
    std::uint64_t rx = 1, ry = 1, rz = 1;
    unpack_voxel_key_64(key, rx, ry, rz);

    EXPECT_EQ(rx, ux);
    EXPECT_EQ(ry, uy);
    EXPECT_EQ(rz, uz);
}

TEST(VoxelHashTest, EmptyCloudHandledCleanly) {
    MatrixX3dRM empty_pts(0, 3);
    const auto res = voxel_downsample(empty_pts, 0.25);

    EXPECT_EQ(res.points.rows(), 0);
    EXPECT_EQ(res.points.cols(), 3);
    EXPECT_EQ(res.intensities.size(), 0);
    EXPECT_EQ(res.voxel_coords.rows(), 0);
    EXPECT_EQ(res.counts.size(), 0);
    EXPECT_EQ(res.raw_to_voxel.size(), 0);
}

TEST(VoxelHashTest, CentroidAndIntensityExactnessWithNegativeCoords) {
    // Voxel size = 0.5
    // Voxel A (-1, 0, 2): points (-0.4, 0.1, 1.1), (-0.2, 0.3, 1.3), (-0.3, 0.2, 1.2)
    //   centroid = (-0.3, 0.2, 1.2), intensities = (10, 20, 30) -> mean 20, count = 3
    // Voxel B (0, -2, -1): points (0.1, -0.9, -0.4), (0.3, -0.7, -0.2)
    //   centroid = (0.2, -0.8, -0.3), intensities = (50, 70) -> mean 60, count = 2
    MatrixX3dRM pts(5, 3);
    pts << -0.4,  0.1,  1.1,
            0.1, -0.9, -0.4,
           -0.2,  0.3,  1.3,
            0.3, -0.7, -0.2,
           -0.3,  0.2,  1.2;

    VectorXd intensities(5);
    intensities << 10.0, 50.0, 20.0, 70.0, 30.0;

    const auto res = voxel_downsample(pts, 0.5, intensities, 1);

    ASSERT_EQ(res.points.rows(), 2);
    ASSERT_EQ(res.intensities.size(), 2);
    ASSERT_EQ(res.voxel_coords.rows(), 2);
    ASSERT_EQ(res.counts.size(), 2);
    ASSERT_EQ(res.raw_to_voxel.size(), 5);

    // Voxel A has min_qx = -1 -> ux = 0; Voxel B has qx = 0 -> ux = 1 -> A comes first!
    EXPECT_EQ(res.voxel_coords(0, 0), -1);
    EXPECT_EQ(res.voxel_coords(0, 1), 0);
    EXPECT_EQ(res.voxel_coords(0, 2), 2);
    EXPECT_EQ(res.counts(0), 3);
    EXPECT_NEAR(res.points(0, 0), -0.3, 1e-12);
    EXPECT_NEAR(res.points(0, 1), 0.2, 1e-12);
    EXPECT_NEAR(res.points(0, 2), 1.2, 1e-12);
    EXPECT_NEAR(res.intensities(0), 20.0, 1e-12);

    EXPECT_EQ(res.voxel_coords(1, 0), 0);
    EXPECT_EQ(res.voxel_coords(1, 1), -2);
    EXPECT_EQ(res.voxel_coords(1, 2), -1);
    EXPECT_EQ(res.counts(1), 2);
    EXPECT_NEAR(res.points(1, 0), 0.2, 1e-12);
    EXPECT_NEAR(res.points(1, 1), -0.8, 1e-12);
    EXPECT_NEAR(res.points(1, 2), -0.3, 1e-12);
    EXPECT_NEAR(res.intensities(1), 60.0, 1e-12);

    EXPECT_EQ(res.raw_to_voxel(0), 0);
    EXPECT_EQ(res.raw_to_voxel(1), 1);
    EXPECT_EQ(res.raw_to_voxel(2), 0);
    EXPECT_EQ(res.raw_to_voxel(3), 1);
    EXPECT_EQ(res.raw_to_voxel(4), 0);
}

TEST(VoxelHashTest, RawToVoxelInverseReconstructionAndLargeUTM) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> local_dist(-25.0, 25.0);
    std::uniform_real_distribution<double> int_dist(0.0, 255.0);

    // Sub-test 1: Full [-5e5, +5e5] span with voxel_size = 1.0 (span = 1e6 < kVoxelMaxSpan)
    {
        MatrixX3dRM wide_pts(4, 3);
        wide_pts << -500000.0, -500000.0, -100.0,
                    -499999.7, -499999.8,  -99.6,
                     499999.2,  499999.4,  100.2,
                     499999.8,  499999.6,  100.8;
        const auto wide_res = voxel_downsample(wide_pts, 1.0);
        ASSERT_EQ(wide_res.points.rows(), 2);
        EXPECT_EQ(wide_res.counts(0), 2);
        EXPECT_EQ(wide_res.counts(1), 2);
        EXPECT_NEAR(wide_res.points(0, 0), -499999.85, 1e-9);
        EXPECT_NEAR(wide_res.points(1, 0), 499999.5, 1e-9);
    }

    // Sub-test 2: Dense cloud at large negative/positive UTM offset (-5e5, +5e5) at 0.2m voxels
    const std::int64_t n_pts = 8000;
    MatrixX3dRM pts(n_pts, 3);
    VectorXd intensities(n_pts);
    for (std::int64_t i = 0; i < n_pts; ++i) {
        pts(i, 0)      = -500000.0 + local_dist(rng);
        pts(i, 1)      = 500000.0 + local_dist(rng);
        pts(i, 2)      = -250.0 + 0.2 * local_dist(rng);
        intensities(i) = int_dist(rng);
    }

    const double vs = 1.25;
    const auto res  = voxel_downsample(pts, vs, intensities, 4);
    const std::int64_t m = static_cast<std::int64_t>(res.points.rows());
    ASSERT_GT(m, 0);
    ASSERT_LT(m, n_pts);
    ASSERT_EQ(res.raw_to_voxel.size(), n_pts);

    // Reconstruct voxel sums and counts purely from raw_to_voxel inverse map.
    MatrixX3dRM recon_sum = MatrixX3dRM::Zero(m, 3);
    VectorXd recon_int    = VectorXd::Zero(m);
    VectorXi64 recon_cnt  = VectorXi64::Zero(m);

    for (std::int64_t i = 0; i < n_pts; ++i) {
        const std::int64_t v = res.raw_to_voxel(i);
        ASSERT_GE(v, 0);
        ASSERT_LT(v, m);

        EXPECT_EQ(static_cast<std::int64_t>(std::floor(pts(i, 0) / vs)), res.voxel_coords(v, 0));
        EXPECT_EQ(static_cast<std::int64_t>(std::floor(pts(i, 1) / vs)), res.voxel_coords(v, 1));
        EXPECT_EQ(static_cast<std::int64_t>(std::floor(pts(i, 2) / vs)), res.voxel_coords(v, 2));

        recon_sum.row(v) += pts.row(i);
        recon_int(v) += intensities(i);
        recon_cnt(v) += 1;
    }

    EXPECT_EQ(recon_cnt.sum(), n_pts);
    for (std::int64_t v = 0; v < m; ++v) {
        EXPECT_EQ(res.counts(v), recon_cnt(v));
        const double inv_c = 1.0 / static_cast<double>(recon_cnt(v));
        EXPECT_NEAR(res.points(v, 0), recon_sum(v, 0) * inv_c, 1e-9);
        EXPECT_NEAR(res.points(v, 1), recon_sum(v, 1) * inv_c, 1e-9);
        EXPECT_NEAR(res.points(v, 2), recon_sum(v, 2) * inv_c, 1e-9);
        EXPECT_NEAR(res.intensities(v), recon_int(v) * inv_c, 1e-10);
    }
}

TEST(VoxelHashTest, SingleVsMultiThreadBitwiseDeterminismAndRadixPath) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> u(0.0, 100.0);

    // 75,000 points at fine voxel_size = 0.2 -> > 65,536 unique voxels (exercises radix sort too!)
    const std::int64_t n_pts = 75000;
    MatrixX3dRM pts(n_pts, 3);
    VectorXd intensities(n_pts);
    for (std::int64_t i = 0; i < n_pts; ++i) {
        pts(i, 0)      = u(rng);
        pts(i, 1)      = u(rng);
        pts(i, 2)      = u(rng);
        intensities(i) = 0.5 * u(rng);
    }

    const auto r1 = voxel_downsample(pts, 0.2, intensities, 1);
    const auto r4 = voxel_downsample(pts, 0.2, intensities, 4);

    ASSERT_EQ(r1.points.rows(), r4.points.rows());
    ASSERT_GT(r1.points.rows(), 65536);

    // Verify exact bitwise voxel index & coordinate determinism.
    ASSERT_EQ(r1.voxel_coords.rows(), r4.voxel_coords.rows());
    ASSERT_EQ(r1.counts.size(), r4.counts.size());
    ASSERT_EQ(r1.raw_to_voxel.size(), r4.raw_to_voxel.size());
    EXPECT_EQ((r1.voxel_coords - r4.voxel_coords).cwiseAbs().maxCoeff(), 0);
    EXPECT_EQ((r1.counts - r4.counts).cwiseAbs().maxCoeff(), 0);
    EXPECT_EQ((r1.raw_to_voxel - r4.raw_to_voxel).cwiseAbs().maxCoeff(), 0);
    EXPECT_DOUBLE_EQ((r1.points - r4.points).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_DOUBLE_EQ((r1.intensities - r4.intensities).cwiseAbs().maxCoeff(), 0.0);

    // Verify lexicographical ascending ordering of voxel_coords (since ux, uy, uz are monotonic).
    for (std::int64_t v = 1; v < r1.voxel_coords.rows(); ++v) {
        const auto prev = r1.voxel_coords.row(v - 1);
        const auto curr = r1.voxel_coords.row(v);
        const bool strictly_ordered =
            (prev(0) < curr(0)) ||
            (prev(0) == curr(0) && prev(1) < curr(1)) ||
            (prev(0) == curr(0) && prev(1) == curr(1) && prev(2) < curr(2));
        ASSERT_TRUE(strictly_ordered);
    }
}

TEST(VoxelHashTest, InvalidVoxelSizeAndNaNThrow) {
    MatrixX3dRM pts = MatrixX3dRM::Zero(10, 3);
    EXPECT_THROW(voxel_downsample(pts, 0.0), std::invalid_argument);
    EXPECT_THROW(voxel_downsample(pts, -0.5), std::invalid_argument);
    EXPECT_THROW(
        voxel_downsample(pts, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument
    );
    EXPECT_THROW(
        voxel_downsample(pts, std::numeric_limits<double>::infinity()),
        std::invalid_argument
    );

    // Mismatched intensity vector size
    VectorXd bad_int = VectorXd::Ones(5);
    EXPECT_THROW(voxel_downsample(pts, 0.5, bad_int), std::invalid_argument);

    // NaN in point coordinates
    MatrixX3dRM nan_pts = pts;
    nan_pts(4, 1)       = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(voxel_downsample(nan_pts, 0.5), std::invalid_argument);

    // Inf in point coordinates
    MatrixX3dRM inf_pts = pts;
    inf_pts(7, 2)       = std::numeric_limits<double>::infinity();
    EXPECT_THROW(voxel_downsample(inf_pts, 0.5), std::invalid_argument);

    // Span exceeding 21-bit axis limit: 1e6 / 0.1 = 1e7 >= kVoxelMaxSpan (2,097,152)
    MatrixX3dRM huge_span(2, 3);
    huge_span << -500000.0, 0.0, 0.0,
                  500000.0, 0.0, 0.0;
    EXPECT_THROW(voxel_downsample(huge_span, 0.1), std::invalid_argument);
}

// ============================================================================
// 2. Neighborhood (SOR & Geometric Features) Tests
// ============================================================================

TEST(NeighborhoodTest, SORExactKnnVsBruteForceAndOutlierRejection) {
    std::mt19937 rng(42);
    std::normal_distribution<double> cluster_dist(0.0, 1.0);
    std::uniform_real_distribution<double> near_rad(14.0, 18.0);
    std::uniform_real_distribution<double> far_rad(28.0, 36.0);

    const std::int64_t n_inliers  = 900;
    const std::int64_t n_outliers = 24;
    const std::int64_t n_total    = n_inliers + n_outliers;

    MatrixX3dRM pts(n_total, 3);
    for (std::int64_t i = 0; i < n_inliers; ++i) {
        pts(i, 0) = cluster_dist(rng);
        pts(i, 1) = cluster_dist(rng);
        pts(i, 2) = 0.5 * cluster_dist(rng);
    }
    // Distribute 24 isolated outliers along Fibonacci-sphere rays at medium & macro-AABB radii
    constexpr double kGoldenAngle = 2.39996322972865332;
    for (std::int64_t j = 0; j < n_outliers; ++j) {
        const double u   = 1.0 - (2.0 * (static_cast<double>(j) + 0.5)) / static_cast<double>(n_outliers);
        const double rho = std::sqrt(std::max(0.0, 1.0 - u * u));
        const double phi = kGoldenAngle * static_cast<double>(j);
        const double rad = (j < 12) ? near_rad(rng) : far_rad(rng);
        pts(n_inliers + j, 0) = rad * rho * std::cos(phi);
        pts(n_inliers + j, 1) = rad * rho * std::sin(phi);
        pts(n_inliers + j, 2) = rad * u;
    }

    const int k = 15;
    const auto sor_1 = statistical_outlier_removal(pts, k, 1.5, 1);
    const auto sor_4 = statistical_outlier_removal(pts, k, 1.5, 4);

    // Exact brute-force k-NN mean distance verification across all 924 points!
    std::vector<double> dists;
    dists.reserve(static_cast<std::size_t>(n_total - 1));
    for (std::int64_t i = 0; i < n_total; ++i) {
        dists.clear();
        for (std::int64_t j = 0; j < n_total; ++j) {
            if (i == j) continue;
            dists.push_back((pts.row(i) - pts.row(j)).norm());
        }
        std::nth_element(dists.begin(), dists.begin() + k, dists.end());
        double bf_mean = 0.0;
        for (int m = 0; m < k; ++m) {
            bf_mean += dists[static_cast<std::size_t>(m)];
        }
        bf_mean /= static_cast<double>(k);

        EXPECT_NEAR(sor_1.mean_distances(i), bf_mean, 1e-11) << "Mismatch at point " << i;
        EXPECT_NEAR(sor_4.mean_distances(i), bf_mean, 1e-11) << "Mismatch at point " << i;
    }

    // All 24 injected gross outliers must be rejected
    for (std::int64_t j = 0; j < n_outliers; ++j) {
        EXPECT_EQ(sor_4.inlier_mask(n_inliers + j), 0);
    }

    // High fraction of core Gaussian inliers preserved
    std::int64_t kept_inliers = 0;
    for (std::int64_t i = 0; i < n_inliers; ++i) {
        kept_inliers += sor_4.inlier_mask(i);
    }
    EXPECT_GT(kept_inliers, static_cast<std::int64_t>(0.95 * n_inliers));
    EXPECT_EQ(sor_4.filtered_points.rows(), kept_inliers);
    EXPECT_EQ(sor_4.inlier_indices.size(), kept_inliers);
    ASSERT_EQ(sor_1.inlier_indices.size(), sor_4.inlier_indices.size());
    if (sor_1.inlier_indices.size() > 0) {
        EXPECT_EQ((sor_1.inlier_indices - sor_4.inlier_indices).cwiseAbs().maxCoeff(), 0);
    }
}

TEST(NeighborhoodTest, SOREdgeCasesAndInvalidInputs) {
    MatrixX3dRM empty_pts(0, 3);
    const auto empty_res = statistical_outlier_removal(empty_pts, 10, 2.0);
    EXPECT_EQ(empty_res.filtered_points.rows(), 0);
    EXPECT_EQ(empty_res.mean_distances.size(), 0);

    // N <= k_neighbors handled gracefully
    MatrixX3dRM small_pts(4, 3);
    small_pts << 0.0, 0.0, 0.0,
                 1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, 1.0;
    const auto small_res = statistical_outlier_removal(small_pts, 20, 2.0);
    EXPECT_EQ(small_res.mean_distances.size(), 4);
    EXPECT_EQ(small_res.filtered_points.rows(), 4);

    EXPECT_THROW(statistical_outlier_removal(small_pts, 0, 2.0), std::invalid_argument);
    EXPECT_THROW(statistical_outlier_removal(small_pts, 5, -0.1), std::invalid_argument);

    MatrixX3dRM nan_pts = small_pts;
    nan_pts(2, 0)       = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(statistical_outlier_removal(nan_pts, 2, 2.0), std::invalid_argument);
}

TEST(NeighborhoodTest, GeometricFeatures1DLine) {
    const std::int64_t n_pts = 300;
    MatrixX3dRM pts(n_pts, 3);
    const Eigen::Vector3d dir = Eigen::Vector3d(1.0, -2.0, 1.5).normalized();
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const double t = 0.05 * static_cast<double>(i);
        pts.row(i)     = (Eigen::Vector3d(10.0, -5.0, 3.0) + t * dir).transpose();
    }

    const auto feat = compute_geometric_features(pts, 0.35, 0, 4);
    ASSERT_EQ(feat.linearity.size(), n_pts);

    for (std::int64_t i = 15; i < n_pts - 15; ++i) {
        EXPECT_EQ(feat.valid_mask(i), 1);
        EXPECT_GT(feat.linearity(i), 0.99);
        EXPECT_LT(feat.planarity(i), 1e-4);
        EXPECT_LT(feat.sphericity(i), 1e-4);
        EXPECT_GE(feat.normals(i, 2), 0.0);
    }
}

TEST(NeighborhoodTest, GeometricFeaturesHorizontalPlaneAtUTM1e6) {
    // 35 x 35 regular horizontal grid at UTM offset (1e6, 1e6, 150.25)
    const int side           = 35;
    const double spacing     = 0.15;
    const std::int64_t n_pts = side * side;
    MatrixX3dRM pts(n_pts, 3);

    std::int64_t idx = 0;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            pts(idx, 0) = 1000000.0 + spacing * static_cast<double>(c);
            pts(idx, 1) = 1000000.0 + spacing * static_cast<double>(r);
            pts(idx, 2) = 150.25;
            ++idx;
        }
    }

    const double radius = 0.55;
    const auto feat     = compute_geometric_features(pts, radius, 0, 4);

    std::int64_t interior_checked = 0;
    for (int r = 5; r < side - 5; ++r) {
        for (int c = 5; c < side - 5; ++c) {
            const std::int64_t i = static_cast<std::int64_t>(r * side + c);
            ASSERT_EQ(feat.valid_mask(i), 1);
            EXPECT_GT(feat.planarity(i), 0.99);
            EXPECT_LT(feat.verticality(i), 1e-4);
            EXPECT_LT(feat.sphericity(i), 1e-4);

            const Eigen::Vector3d n_est = feat.normals.row(i).transpose();
            const double normal_err     = (n_est - Eigen::Vector3d(0.0, 0.0, 1.0)).norm();
            EXPECT_LT(normal_err, 1e-4);
            ++interior_checked;
        }
    }
    EXPECT_GT(interior_checked, 500);
}

TEST(NeighborhoodTest, GeometricFeaturesVerticalWall) {
    const int side           = 35;
    const double spacing     = 0.15;
    const std::int64_t n_pts = side * side;
    MatrixX3dRM pts(n_pts, 3);

    std::int64_t idx = 0;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            pts(idx, 0) = 42.0; // vertical wall x = const
            pts(idx, 1) = spacing * static_cast<double>(c);
            pts(idx, 2) = spacing * static_cast<double>(r);
            ++idx;
        }
    }

    const auto feat = compute_geometric_features(pts, 0.55, 0, 4);
    for (int r = 5; r < side - 5; ++r) {
        for (int c = 5; c < side - 5; ++c) {
            const std::int64_t i = static_cast<std::int64_t>(r * side + c);
            ASSERT_EQ(feat.valid_mask(i), 1);
            EXPECT_GT(feat.planarity(i), 0.99);
            EXPECT_GT(feat.verticality(i), 0.99);
            EXPECT_GE(feat.normals(i, 2), 0.0);
            EXPECT_NEAR(std::abs(feat.normals(i, 0)), 1.0, 1e-4);
        }
    }
}

TEST(NeighborhoodTest, GeometricFeatures3DIsotropicGaussianAndMaxNN) {
    std::mt19937 rng(777);
    std::normal_distribution<double> g(0.0, 1.0);

    const std::int64_t n_pts = 2500;
    MatrixX3dRM pts(n_pts, 3);
    for (std::int64_t i = 0; i < n_pts; ++i) {
        pts(i, 0) = g(rng);
        pts(i, 1) = g(rng);
        pts(i, 2) = g(rng);
    }

    const auto feat = compute_geometric_features(pts, 2.0, 0, 4);

    // Core points near origin see a large isotropic 3D Gaussian neighborhood -> high sphericity
    double sum_sph        = 0.0;
    std::int64_t core_cnt = 0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        if (pts.row(i).norm() < 0.5) {
            ASSERT_EQ(feat.valid_mask(i), 1);
            sum_sph += feat.sphericity(i);
            ++core_cnt;
        }
    }
    ASSERT_GT(core_cnt, 20);
    EXPECT_GT(sum_sph / static_cast<double>(core_cnt), 0.70);

    // Verify max_nn cap and 1-thread vs 4-thread consistency
    const auto capped_1 = compute_geometric_features(pts, 2.0, 30, 1);
    const auto capped_4 = compute_geometric_features(pts, 2.0, 30, 4);
    EXPECT_LE(capped_4.neighbor_counts.maxCoeff(), 30);
    ASSERT_EQ(capped_1.neighbor_counts.size(), capped_4.neighbor_counts.size());
    EXPECT_EQ((capped_1.neighbor_counts - capped_4.neighbor_counts).cwiseAbs().maxCoeff(), 0);
    EXPECT_NEAR((capped_1.normals - capped_4.normals).cwiseAbs().maxCoeff(), 0.0, 1e-12);
}

TEST(NeighborhoodTest, GeometricFeaturesTiltedPlaneNormalRecovery) {
    const Eigen::Vector3d n_true = Eigen::Vector3d(0.35, -0.48, 0.80).normalized();
    // Build orthonormal tangent basis (u, v) orthogonal to n_true
    const Eigen::Vector3d u = n_true.cross(Eigen::Vector3d(1.0, 0.0, 0.0)).normalized();
    const Eigen::Vector3d v = n_true.cross(u).normalized();

    const int side           = 35;
    const double spacing     = 0.15;
    const std::int64_t n_pts = side * side;
    MatrixX3dRM pts(n_pts, 3);

    const Eigen::Vector3d center(250.0, -320.0, 85.0);
    std::int64_t idx = 0;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            const double su = spacing * static_cast<double>(c - side / 2);
            const double sv = spacing * static_cast<double>(r - side / 2);
            pts.row(idx)    = (center + su * u + sv * v).transpose();
            ++idx;
        }
    }

    const auto feat = compute_geometric_features(pts, 0.55, 0, 4);
    for (int r = 5; r < side - 5; ++r) {
        for (int c = 5; c < side - 5; ++c) {
            const std::int64_t i = static_cast<std::int64_t>(r * side + c);
            ASSERT_EQ(feat.valid_mask(i), 1);
            EXPECT_GT(feat.planarity(i), 0.99);
            const Eigen::Vector3d n_est = feat.normals.row(i).transpose();
            EXPECT_LT((n_est - n_true).norm(), 1e-4);
        }
    }

    EXPECT_THROW(compute_geometric_features(pts, 0.0), std::invalid_argument);
    EXPECT_THROW(compute_geometric_features(pts, -1.0), std::invalid_argument);
}

// ============================================================================
// 3. CSF Ground Filtering & IDW DEM Tests
// ============================================================================

TEST(CSFDEMTest, SlopedUndulatingTerrainBuildingsTreesAndOutliers) {
    std::mt19937 rng(9001);
    std::normal_distribution<double> ground_noise(0.0, 0.008);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto terrain_z = [](double x, double y) -> double {
        return 15.0 + 0.04 * x - 0.03 * y + 1.0 * std::sin(0.10 * x) * std::cos(0.10 * y);
    };

    std::vector<Eigen::Vector3d> cloud;
    std::vector<std::uint8_t> gt_is_ground;
    cloud.reserve(13000);
    gt_is_ground.reserve(13000);

    // 1. Undulating sloped terrain over [0, 50] x [0, 50] at 0.5 m spacing (10,201 ground points)
    for (int iy = 0; iy <= 100; ++iy) {
        const double y = 0.5 * static_cast<double>(iy);
        for (int ix = 0; ix <= 100; ++ix) {
            const double x = 0.5 * static_cast<double>(ix);
            const double z = terrain_z(x, y) + ground_noise(rng);
            cloud.emplace_back(x, y, z);
            gt_is_ground.push_back(1);
        }
    }

    // 2. Two elevated buildings (roofs at +5.5 m and +7.0 m above terrain)
    for (int i = 0; i < 800; ++i) {
        const double x = 10.0 + 8.0 * u01(rng);
        const double y = 10.0 + 8.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + 5.5 + 0.02 * ground_noise(rng));
        gt_is_ground.push_back(0);
    }
    for (int i = 0; i < 700; ++i) {
        const double x = 32.0 + 7.0 * u01(rng);
        const double y = 28.0 + 9.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + 7.0 + 0.02 * ground_noise(rng));
        gt_is_ground.push_back(0);
    }

    // 3. Elevated vegetation / tree canopies (+3.0 to +6.5 m above terrain)
    for (int i = 0; i < 700; ++i) {
        const double angle = 2.0 * kPi * u01(rng);
        const double rad   = 3.5 * std::sqrt(u01(rng));
        const double x     = 22.0 + rad * std::cos(angle);
        const double y     = 36.0 + rad * std::sin(angle);
        const double h     = 3.0 + 3.5 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + h);
        gt_is_ground.push_back(0);
    }

    // 4. Aerial & underground outliers (35 aerial high points + 2 isolated sub-surface noise points)
    for (int i = 0; i < 35; ++i) {
        const double x = 3.0 + 44.0 * u01(rng);
        const double y = 3.0 + 44.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + 18.0 + 8.0 * u01(rng));
        gt_is_ground.push_back(0);
    }
    cloud.emplace_back(15.25, 25.25, terrain_z(15.25, 25.25) - 1.1);
    gt_is_ground.push_back(0);
    cloud.emplace_back(40.25, 12.25, terrain_z(40.25, 12.25) - 1.1);
    gt_is_ground.push_back(0);

    const std::int64_t n_pts = static_cast<std::int64_t>(cloud.size());
    MatrixX3dRM pts(n_pts, 3);
    for (std::int64_t i = 0; i < n_pts; ++i) {
        pts.row(i) = cloud[static_cast<std::size_t>(i)].transpose();
    }

    CSFParams csf_params;
    csf_params.cloth_resolution      = 1.0;
    csf_params.class_threshold       = 0.45;
    csf_params.rigidness             = 2;
    csf_params.max_iterations        = 500;
    csf_params.time_step             = 0.65;
    csf_params.convergence_threshold = 1e-4;
    csf_params.slope_smooth          = true;
    csf_params.num_threads           = 4;

    DEMParams dem_params;
    dem_params.resolution    = 0.5;
    dem_params.power         = 2.0;
    dem_params.search_radius = 1.5;
    dem_params.min_neighbors = 1;
    dem_params.num_threads   = 4;

    const auto out = csf_filter_and_dem(pts, csf_params, dem_params);

    ASSERT_EQ(out.csf.ground_mask.size(), n_pts);
    EXPECT_EQ(
        out.csf.ground_indices.size() + out.csf.non_ground_indices.size(),
        n_pts
    );

    // Check ground vs non-ground classification accuracy (> 98%)
    std::int64_t correct = 0;
    for (std::int64_t i = 0; i < n_pts; ++i) {
        if (out.csf.ground_mask(i) == gt_is_ground[static_cast<std::size_t>(i)]) {
            ++correct;
        }
    }
    const double accuracy = static_cast<double>(correct) / static_cast<double>(n_pts);
    EXPECT_GT(accuracy, 0.98) << "CSF classification accuracy: " << accuracy;

    // Check IDW DEM elevation RMSE against analytical terrain_z (< 0.05 m)
    ASSERT_GT(out.dem.rows, 0);
    ASSERT_GT(out.dem.cols, 0);
    ASSERT_EQ(out.dem.elevation.rows(), out.dem.rows);
    ASSERT_EQ(out.dem.elevation.cols(), out.dem.cols);

    double sq_err_sum       = 0.0;
    std::int64_t valid_cnt  = 0;
    for (int r = 0; r < out.dem.rows; ++r) {
        const double y = out.dem.y_coords(r);
        for (int c = 0; c < out.dem.cols; ++c) {
            if (out.dem.valid_mask(r, c) != 0) {
                const double x   = out.dem.x_coords(c);
                const double err = out.dem.elevation(r, c) - terrain_z(x, y);
                sq_err_sum += err * err;
                ++valid_cnt;
            }
        }
    }
    ASSERT_GT(valid_cnt, static_cast<std::int64_t>(0.95 * out.dem.rows * out.dem.cols));
    const double dem_rmse = std::sqrt(sq_err_sum / static_cast<double>(valid_cnt));
    EXPECT_LT(dem_rmse, 0.05) << "IDW DEM RMSE: " << dem_rmse;
}

TEST(CSFDEMTest, SORPlusCSFDEMWithExtremeUndergroundOutliers) {
    // End-to-end SOR -> CSF -> DEM with deep -15m underground & +25m aerial gross outliers
    std::mt19937 rng(31415);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto terrain_z = [](double x, double y) -> double {
        return 0.05 * x + 0.02 * y + 0.6 * std::sin(0.15 * x);
    };

    std::vector<Eigen::Vector3d> cloud;
    for (int iy = 0; iy <= 60; ++iy) {
        for (int ix = 0; ix <= 60; ++ix) {
            const double x = 0.5 * static_cast<double>(ix);
            const double y = 0.5 * static_cast<double>(iy);
            cloud.emplace_back(x, y, terrain_z(x, y));
        }
    }
    // Elevated building block
    for (int i = 0; i < 400; ++i) {
        const double x = 10.0 + 6.0 * u01(rng);
        const double y = 10.0 + 6.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + 5.0);
    }
    // 15 deep underground outliers (-15 m) and 15 high aerial outliers (+25 m)
    for (int i = 0; i < 15; ++i) {
        const double x = 2.0 + 26.0 * u01(rng);
        const double y = 2.0 + 26.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) - 15.0 - 5.0 * u01(rng));
    }
    for (int i = 0; i < 15; ++i) {
        const double x = 2.0 + 26.0 * u01(rng);
        const double y = 2.0 + 26.0 * u01(rng);
        cloud.emplace_back(x, y, terrain_z(x, y) + 25.0 + 5.0 * u01(rng));
    }

    MatrixX3dRM pts(static_cast<std::int64_t>(cloud.size()), 3);
    for (std::int64_t i = 0; i < pts.rows(); ++i) {
        pts.row(i) = cloud[static_cast<std::size_t>(i)].transpose();
    }

    const auto sor = statistical_outlier_removal(pts, 16, 2.0, 4);
    const auto out = csf_filter_and_dem(sor.filtered_points);

    double sq_err = 0.0;
    std::int64_t cnt = 0;
    for (int r = 0; r < out.dem.rows; ++r) {
        for (int c = 0; c < out.dem.cols; ++c) {
            if (out.dem.valid_mask(r, c) != 0) {
                const double err =
                    out.dem.elevation(r, c) - terrain_z(out.dem.x_coords(c), out.dem.y_coords(r));
                sq_err += err * err;
                ++cnt;
            }
        }
    }
    ASSERT_GT(cnt, 0);
    EXPECT_LT(std::sqrt(sq_err / static_cast<double>(cnt)), 0.03);
}

// ============================================================================
// 4. Point-to-Plane ICP & se3_exp Tests
// ============================================================================

TEST(ICPTest, Se3ExpAnalyticalAndPowerSeriesVerification) {
    // 1. Zero twist -> Identity
    Eigen::Matrix<double, 6, 1> xi_zero = Eigen::Matrix<double, 6, 1>::Zero();
    const Matrix4dRM T_zero             = se3_exp(xi_zero);
    EXPECT_NEAR((T_zero - Matrix4dRM::Identity()).norm(), 0.0, 1e-15);

    // 2. Tiny twist (exercises Taylor expansion for theta < 1e-8)
    Eigen::Matrix<double, 6, 1> xi_tiny;
    xi_tiny << 1e-11, -2e-11, 1.5e-11, 0.25, -0.5, 1.0;
    const Matrix4dRM T_tiny = se3_exp(xi_tiny);
    const Eigen::Matrix3d R_tiny = T_tiny.block<3, 3>(0, 0);
    EXPECT_NEAR((R_tiny.transpose() * R_tiny - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-14);
    EXPECT_NEAR(R_tiny.determinant(), 1.0, 1e-14);
    EXPECT_NEAR((T_tiny.block<3, 1>(0, 3) - xi_tiny.tail<3>()).norm(), 0.0, 1e-10);

    // 3. General 6-DOF screw motion compared against 22-term matrix exponential power series
    Eigen::Matrix<double, 6, 1> xi;
    xi << 0.35, -0.42, 0.58, 1.25, -0.85, 0.60;

    Eigen::Matrix4d hat = Eigen::Matrix4d::Zero();
    hat(0, 1) = -xi(2);
    hat(0, 2) = xi(1);
    hat(1, 0) = xi(2);
    hat(1, 2) = -xi(0);
    hat(2, 0) = -xi(1);
    hat(2, 1) = xi(0);
    hat(0, 3) = xi(3);
    hat(1, 3) = xi(4);
    hat(2, 3) = xi(5);

    Eigen::Matrix4d T_series = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d term     = Eigen::Matrix4d::Identity();
    for (int k = 1; k <= 24; ++k) {
        term = (term * hat) / static_cast<double>(k);
        T_series += term;
    }

    const Matrix4dRM T_exact = se3_exp(xi);
    EXPECT_NEAR((T_exact - T_series).norm(), 0.0, 1e-13);

    const Eigen::Matrix3d R = T_exact.block<3, 3>(0, 0);
    EXPECT_NEAR((R.transpose() * R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-14);
    EXPECT_NEAR(R.determinant(), 1.0, 1e-14);
}

TEST(ICPTest, RigidTransformRecoverySub1e4) {
    MatrixX3dRM target;
    MatrixX3dRM target_normals;
    build_multi_surface_icp_target(target, target_normals);

    // Ground-truth rigid transform T_{target <- source}
    Eigen::Matrix<double, 6, 1> xi_gt;
    xi_gt << 0.065, -0.055, 0.075, 0.20, -0.16, 0.14;
    const Matrix4dRM T_gt      = se3_exp(xi_gt);
    const Eigen::Matrix3d R_gt = T_gt.block<3, 3>(0, 0);
    const Eigen::Vector3d t_gt = T_gt.block<3, 1>(0, 3);

    // Transform subsampled target points by T_gt^{-1} to synthesize source cloud
    const std::int64_t n_src = target.rows();
    MatrixX3dRM source(n_src, 3);
    for (std::int64_t i = 0; i < n_src; ++i) {
        const Eigen::Vector3d p_t = target.row(i).transpose();
        const Eigen::Vector3d p_s = R_gt.transpose() * (p_t - t_gt);
        source.row(i)             = p_s.transpose();
    }

    ICPParams params;
    params.max_iterations          = 50;
    params.max_correspondence_dist = 1.2;
    params.damping                 = 1e-6;
    params.use_huber               = true;
    params.huber_delta             = 0.1;
    params.trans_eps               = 1e-7;
    params.rot_eps                 = 1e-7;
    params.num_threads             = 4;

    const auto res = point_to_plane_icp(
        source, target, target_normals, Matrix4dRM::Identity(), params
    );

    EXPECT_TRUE(res.converged);
    EXPECT_GT(res.fitness, 0.99);
    EXPECT_LT(res.final_rmse, 1e-4);

    const Eigen::Matrix3d R_est = res.transform.block<3, 3>(0, 0);
    const Eigen::Vector3d t_est = res.transform.block<3, 1>(0, 3);

    const double rot_err   = rotation_geodesic_error(R_est, R_gt);
    const double trans_err = (t_est - t_gt).norm();

    EXPECT_LT(rot_err, 1e-4) << "Rotation geodesic error (rad): " << rot_err;
    EXPECT_LT(trans_err, 1e-4) << "Translation L2 error (m): " << trans_err;
}

TEST(ICPTest, HuberRobustConvergenceUnder20PercentOutliers) {
    MatrixX3dRM target;
    MatrixX3dRM target_normals;
    build_multi_surface_icp_target(target, target_normals);

    Eigen::Matrix<double, 6, 1> xi_gt;
    xi_gt << 0.045, -0.040, 0.055, 0.14, -0.12, 0.11;
    const Matrix4dRM T_gt      = se3_exp(xi_gt);
    const Eigen::Matrix3d R_gt = T_gt.block<3, 3>(0, 0);
    const Eigen::Vector3d t_gt = T_gt.block<3, 1>(0, 3);

    const std::int64_t n_src      = target.rows(); // 2,700 points
    const std::int64_t n_outliers = n_src / 5;     // 20% = 540 gross outlier points
    MatrixX3dRM source(n_src, 3);
    for (std::int64_t i = 0; i < n_src; ++i) {
        const Eigen::Vector3d p_t = target.row(i).transpose();
        source.row(i)             = (R_gt.transpose() * (p_t - t_gt)).transpose();
    }

    // Corrupt 20% of source points with gross outliers (both in-gate [0.4, 0.9]m and far outliers)
    std::mt19937 rng(202604);
    std::uniform_real_distribution<double> u_dir(-1.0, 1.0);
    for (std::int64_t k = 0; k < n_outliers; ++k) {
        const std::int64_t idx = (k * 5) % n_src;
        if (k < n_outliers / 2) {
            // In-gate gross surface corruption (biased + random) within max_correspondence_dist
            Eigen::Vector3d offset(0.35 + 0.25 * u_dir(rng), 0.35 + 0.25 * u_dir(rng), 0.45);
            source.row(idx) += offset.transpose();
        } else {
            // Far gross clutter outliers
            source.row(idx) = Eigen::RowVector3d(
                15.0 + 5.0 * u_dir(rng),
                -15.0 + 5.0 * u_dir(rng),
                20.0 + 5.0 * u_dir(rng)
            );
        }
    }

    ICPParams huber_params;
    huber_params.max_iterations          = 60;
    huber_params.max_correspondence_dist = 1.2;
    huber_params.damping                 = 1e-6;
    huber_params.use_huber               = true;
    huber_params.huber_delta             = 0.01;
    huber_params.trans_eps               = 1e-7;
    huber_params.rot_eps                 = 1e-7;
    huber_params.num_threads             = 4;

    ICPParams l2_params = huber_params;
    l2_params.use_huber = false;

    const auto res_huber = point_to_plane_icp(
        source, target, target_normals, Matrix4dRM::Identity(), huber_params
    );
    const auto res_l2 = point_to_plane_icp(
        source, target, target_normals, Matrix4dRM::Identity(), l2_params
    );

    EXPECT_TRUE(res_huber.converged);

    const double huber_rot_err =
        rotation_geodesic_error(res_huber.transform.block<3, 3>(0, 0), R_gt);
    const double huber_trans_err =
        (res_huber.transform.block<3, 1>(0, 3) - t_gt).norm();

    const double l2_trans_err =
        (res_l2.transform.block<3, 1>(0, 3) - t_gt).norm();

    EXPECT_LT(huber_rot_err, 5e-3);
    EXPECT_LT(huber_trans_err, 5e-3);
    // Huber IRLS must drastically outperform un-weighted L2 under biased in-gate gross outliers
    EXPECT_LT(huber_trans_err, 0.25 * l2_trans_err);
}

TEST(ICPTest, SingleVsMultiThreadConsistencyAndValidation) {
    MatrixX3dRM target;
    MatrixX3dRM target_normals;
    build_multi_surface_icp_target(target, target_normals);

    Eigen::Matrix<double, 6, 1> xi_gt;
    xi_gt << 0.03, -0.04, 0.05, 0.10, -0.08, 0.09;
    const Matrix4dRM T_gt      = se3_exp(xi_gt);
    const Eigen::Matrix3d R_gt = T_gt.block<3, 3>(0, 0);
    const Eigen::Vector3d t_gt = T_gt.block<3, 1>(0, 3);

    MatrixX3dRM source(target.rows(), 3);
    for (std::int64_t i = 0; i < target.rows(); ++i) {
        source.row(i) = (R_gt.transpose() * (target.row(i).transpose() - t_gt)).transpose();
    }

    ICPParams p1;
    p1.num_threads = 1;
    ICPParams p4   = p1;
    p4.num_threads = 4;

    const auto r1 = point_to_plane_icp(source, target, target_normals, Matrix4dRM::Identity(), p1);
    const auto r4 = point_to_plane_icp(source, target, target_normals, Matrix4dRM::Identity(), p4);

    EXPECT_EQ(r1.converged, r4.converged);
    EXPECT_EQ(r1.iterations, r4.iterations);
    EXPECT_EQ(r1.inlier_count, r4.inlier_count);
    EXPECT_NEAR((r1.transform - r4.transform).norm(), 0.0, 1e-12);
    EXPECT_NEAR(r1.final_rmse, r4.final_rmse, 1e-12);

    // Invalid inputs throw std::invalid_argument
    MatrixX3dRM bad_normals(target.rows() - 1, 3);
    bad_normals.setZero();
    EXPECT_THROW(
        point_to_plane_icp(source, target, bad_normals),
        std::invalid_argument
    );

    ICPParams bad_params;
    bad_params.max_correspondence_dist = -1.0;
    EXPECT_THROW(
        point_to_plane_icp(source, target, target_normals, Matrix4dRM::Identity(), bad_params),
        std::invalid_argument
    );
}

}  // namespace
}  // namespace pc_geo_ops
