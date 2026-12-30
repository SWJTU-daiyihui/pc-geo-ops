#pragma once

#include <limits>
#include "pc_geo_ops/types.hpp"

namespace pc_geo_ops {

struct CSFParams {
    double cloth_resolution = 1.0;       // Horizontal spacing of cloth particles (m)
    double class_threshold = 0.5;        // Max |z - z_cloth| to classify as ground (m)
    int rigidness = 2;                   // Internal spring constraint iterations (1, 2, or 3)
    int max_iterations = 500;            // Maximum simulation time steps
    double time_step = 0.65;             // Verlet integration time step
    double convergence_threshold = 1e-4; // Max movable particle displacement for early stop
    bool slope_smooth = true;            // Post-process steep slope movable particle margins
    int num_threads = 0;                 // OpenMP thread count (<= 0 uses max threads)
};

struct CSFResult {
    VectorXi64 ground_indices;           // (M_g,) indices of ground points
    VectorXi64 non_ground_indices;       // (M_ng,) indices of off-ground points
    VectorXu8 ground_mask;               // (N,) 1 = ground, 0 = non-ground
    VectorXd cloth_heights;              // (N,) bilinearly interpolated cloth Z at each point
    MatrixXdRM cloth_grid;               // (cloth_rows, cloth_cols) simulated cloth Z grid
    double cloth_x_origin = 0.0;         // X coordinate of cloth grid particle (row=0, col=0)
    double cloth_y_origin = 0.0;         // Y coordinate of cloth grid particle (row=0, col=0)
    double cloth_resolution = 1.0;
    int iterations_run = 0;
};

struct DEMParams {
    double resolution = 0.5;             // Regular DEM cell size (m)
    double power = 2.0;                  // Inverse distance weighting exponent p (> 0)
    double search_radius = 1.5;          // 2D search radius (m); if <= 0, uses 2.5 * resolution
    int min_neighbors = 1;               // Minimum ground points required for valid cell
    double nodata_value = std::numeric_limits<double>::quiet_NaN();
    int num_threads = 0;                 // OpenMP thread count (<= 0 uses max threads)
};

struct DEMResult {
    MatrixXdRM elevation;                // (rows, cols) DEM elevation grid (row 0 = min Y cell center)
    MatrixXu8RM valid_mask;              // (rows, cols) 1 = valid interpolated cell, 0 = nodata
    VectorXd x_coords;                   // (cols,) X coordinates of grid cell centers
    VectorXd y_coords;                   // (rows,) Y coordinates of grid cell centers
    double x_origin = 0.0;               // Min X corner of raster bounding box
    double y_origin = 0.0;               // Min Y corner of raster bounding box
    double resolution = 0.5;
    int rows = 0;
    int cols = 0;
};

struct CSFDEMResult {
    CSFResult csf;
    DEMResult dem;
};

/**
 * Cloth Simulation Filtering (CSF) for airborne/mobile LiDAR ground and off-ground
 * point separation (Zhang et al., 2016) with OpenMP parallel simulation & interpolation.
 */
CSFResult csf_ground_filter(
    const ConstPointsRef& points,
    const CSFParams& params = CSFParams{}
);

/**
 * OpenMP 2D spatial-grid accelerated Inverse Distance Weighting (IDW) regular-grid DEM
 * generation from classified ground points.
 */
DEMResult build_idw_dem(
    const ConstPointsRef& ground_points,
    const DEMParams& params = DEMParams{}
);

/**
 * End-to-end CSF ground filtering followed by IDW regular-grid DEM generation.
 */
CSFDEMResult csf_filter_and_dem(
    const ConstPointsRef& points,
    const CSFParams& csf_params = CSFParams{},
    const DEMParams& dem_params = DEMParams{}
);

}  // namespace pc_geo_ops
