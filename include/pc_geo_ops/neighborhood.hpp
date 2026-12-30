#pragma once

#include "pc_geo_ops/types.hpp"

namespace pc_geo_ops {

struct SORResult {
    MatrixX3dRM filtered_points;     // (M, 3) surviving inlier points
    VectorXu8 inlier_mask;           // (N,) 1 = inlier, 0 = outlier
    VectorXi64 inlier_indices;       // (M,) original indices of inliers
    VectorXd mean_distances;         // (N,) mean Euclidean distance to k nearest neighbors
    double global_mean = 0.0;        // Mean of mean_distances across cloud
    double global_std = 0.0;         // Standard deviation of mean_distances across cloud
    double distance_threshold = 0.0; // global_mean + std_multiplier * global_std
};

struct GeometricFeaturesResult {
    MatrixX3dRM normals;             // (N, 3) oriented unit surface normals (n_z >= 0)
    VectorXd linearity;              // (N,) (e1 - e2) / e1 in [0, 1]
    VectorXd planarity;              // (N,) (e2 - e3) / e1 in [0, 1]
    VectorXd sphericity;             // (N,) e3 / e1 in [0, 1]
    VectorXd verticality;            // (N,) 1 - |n_z| in [0, 1]
    VectorXi64 neighbor_counts;      // (N,) number of neighbors used in local covariance
    VectorXu8 valid_mask;            // (N,) 1 if >= 3 non-degenerate neighbors, else 0
};

/**
 * OpenMP multi-threaded Statistical Outlier Removal (SOR) accelerated by a flattened
 * 3D CSR spatial voxel grid with exact k-NN boundary termination.
 *
 * @param points         (N, 3) input point cloud.
 * @param k_neighbors    Number of nearest neighbors per point (excluding self, >= 1).
 * @param std_multiplier Standard deviation threshold multiplier (>= 0).
 * @param num_threads    OpenMP thread count (<= 0 uses max threads).
 */
SORResult statistical_outlier_removal(
    const ConstPointsRef& points,
    int k_neighbors = 20,
    double std_multiplier = 2.0,
    int num_threads = 0
);

/**
 * OpenMP multi-threaded local covariance eigenvalue geometric descriptors and oriented
 * surface normal estimation accelerated by a flattened 3D CSR spatial voxel grid.
 *
 * Eigenvalues are ordered e1 >= e2 >= e3 >= 0 using demeaned local coordinates
 * relative to each query point for numerical stability at large GIS/UTM offsets.
 *
 * @param points      (N, 3) input point cloud.
 * @param radius      Spherical neighborhood search radius (> 0).
 * @param max_nn      Optional cap on closest neighbors within radius (<= 0 uses all within radius).
 * @param num_threads OpenMP thread count (<= 0 uses max threads).
 */
GeometricFeaturesResult compute_geometric_features(
    const ConstPointsRef& points,
    double radius,
    int max_nn = 0,
    int num_threads = 0
);

}  // namespace pc_geo_ops
