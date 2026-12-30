#pragma once

#include <cstdint>
#include <vector>
#include "pc_geo_ops/types.hpp"

namespace pc_geo_ops {

struct ICPParams {
    int max_iterations = 50;
    double max_correspondence_dist = 1.0; // Max Euclidean distance for valid point pair (m)
    double damping = 1e-6;                // Diagonal damping lambda in (J^T W J + lambda I) dx = -J^T W r
    bool use_huber = true;                // Enable Huber IRLS robust outlier down-weighting
    double huber_delta = 0.1;             // Huber threshold delta (> 0)
    double trans_eps = 1e-7;              // Translation increment convergence threshold (m)
    double rot_eps = 1e-7;                // Rotation increment convergence threshold (rad)
    int num_threads = 0;                  // OpenMP thread count (<= 0 uses max threads)
};

struct ICPResult {
    Matrix4dRM transform = Matrix4dRM::Identity(); // Estimated rigid pose T_{target <- source}
    bool converged = false;
    int iterations = 0;
    double final_rmse = 0.0;                       // Final inlier point-to-plane RMSE
    double fitness = 0.0;                          // Fraction of source points with valid correspondence
    std::int64_t inlier_count = 0;
    std::vector<double> rmse_history;              // Per-iteration point-to-plane RMSE
    std::vector<double> step_norm_history;         // Per-iteration ||dx||_2 Twist norm
};

/**
 * Lie algebra se(3) exponential map: xi = [wx, wy, wz, vx, vy, vz]^T -> T in SE(3).
 */
Matrix4dRM se3_exp(const Eigen::Matrix<double, 6, 1>& xi);

/**
 * OpenMP multi-threaded damped robust Point-to-Plane ICP using a 6x6 Gauss-Newton / LM
 * normal system (J^T W J + lambda I) dx = -J^T W r, se(3) exponential map left-updates,
 * Huber IRLS robust loss, and flattened 3D voxel grid target correspondence acceleration.
 *
 * @param source         (N_s, 3) source point cloud.
 * @param target         (N_t, 3) target point cloud.
 * @param target_normals (N_t, 3) unit surface normals aligned with target points.
 * @param init_transform (4, 4) initial SE(3) guess mapping source into target frame.
 * @param params         Solver hyperparameters.
 */
ICPResult point_to_plane_icp(
    const ConstPointsRef& source,
    const ConstPointsRef& target,
    const ConstPointsRef& target_normals,
    const Matrix4dRM& init_transform = Matrix4dRM::Identity(),
    const ICPParams& params = ICPParams{}
);

}  // namespace pc_geo_ops
