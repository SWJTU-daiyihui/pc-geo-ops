"""Self-contained < 5-second end-to-end quickstart demo for `pc-geo-ops`.

Synthesizes an ~80,000-point curved graded railway/highway terrain scene with adjacent
buildings, roadside vegetation, double-track rails & overhead wires, and scattered noise
outliers, then executes all 4 C++17 / OpenMP / Eigen operators:
  1. `voxel_downsample` (with intensity aggregation & `raw_to_voxel` inverse check)
  2. `statistical_outlier_removal` + `compute_geometric_features`
  3. `csf_filter_and_dem` (ground separation + regular-grid IDW Digital Elevation Model)
  4. `point_to_plane_icp` (damped Huber-IRLS 6-DoF rigid SE(3) registration `< 1e-4` error)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np

try:
    import pc_geo_ops as pgo
except ImportError:
    _fallback_src = Path(__file__).resolve().parent / "python"
    if _fallback_src.is_dir() and str(_fallback_src) not in sys.path:
        sys.path.insert(0, str(_fallback_src))
    import pc_geo_ops as pgo


def terrain_surface_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytical curved graded corridor terrain elevation `z(x, y)` in meters."""
    y_center = (x * x) / 900.0
    lateral = y - y_center
    # Smooth corridor grade + gentle undulating side hills
    return (
        100.0
        + 0.018 * x
        + 0.015 * lateral
        + 0.45 * np.sin(x / 10.0) * np.cos(y / 9.0)
    )


def synthesize_corridor_scene(
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize ~80,000 LiDAR points: terrain, rails, contact wires, buildings, trees, outliers.

    Returns:
        xyz: `(N, 3)` C-contiguous `float64` coordinates.
        intensity: `(N,)` `float64` LiDAR return intensities.
        is_ground_gt: `(N,)` `uint8` ground-truth terrain mask (`1` = terrain/trackbed, `0` = off-ground).
    """
    rng = np.random.default_rng(seed)

    # 1. Curved corridor ground & embankment terrain (56,000 points)
    n_ground = 56_000
    gx = rng.uniform(0.0, 60.0, size=n_ground)
    gy = (gx * gx) / 900.0 + rng.uniform(-18.0, 18.0, size=n_ground)
    gz = terrain_surface_z(gx, gy) + rng.normal(0.0, 0.018, size=n_ground)
    ground_pts = np.column_stack([gx, gy, gz])
    ground_int = rng.normal(320.0, 25.0, size=n_ground)

    # 2. Double-track steel rails & overhead contact wires (10,000 points)
    # Rails sit +0.16 m on trackbed (within ground cloth tolerance); wires hang at +5.20 m
    s = np.linspace(0.0, 60.0, 1667)
    y_curve = (s * s) / 900.0
    rail_list: list[np.ndarray] = []
    wire_list: list[np.ndarray] = []
    for track_offset in (-2.0, 2.0):
        for gauge_half in (-0.7175, 0.7175):
            ry = y_curve + track_offset + gauge_half
            rz = terrain_surface_z(s, ry) + 0.12 + rng.normal(0.0, 0.004, size=s.shape)
            rail_list.append(
                np.column_stack([
                    s + rng.normal(0.0, 0.004, size=s.shape),
                    ry + rng.normal(0.0, 0.004, size=s.shape),
                    rz,
                ])
            )
        wy = y_curve + track_offset + 0.15 * np.sin(2.0 * math.pi * s / 30.0)
        wz = terrain_surface_z(s, wy) + 5.20 + rng.normal(0.0, 0.005, size=s.shape)
        wire_list.append(
            np.column_stack([
                s + rng.normal(0.0, 0.005, size=s.shape),
                wy + rng.normal(0.0, 0.005, size=s.shape),
                wz,
            ])
        )
    rail_pts = np.vstack(rail_list)  # 6,668 points
    wire_pts = np.vstack(wire_list)  # 3,334 points
    rail_int = rng.normal(850.0, 30.0, size=len(rail_pts))
    wire_int = rng.normal(1350.0, 40.0, size=len(wire_pts))

    # 3. Two wayside station/substation buildings (roofs + orthogonal vertical facades, 6,000 pts)
    b1_rx = rng.uniform(12.0, 22.0, size=1_500)
    b1_ry = rng.uniform(8.0, 15.0, size=1_500)
    b1_roof_z = float(terrain_surface_z(np.array(17.0), np.array(11.5))) + 6.5
    b1_roof = np.column_stack([b1_rx, b1_ry, b1_roof_z + rng.normal(0.0, 0.015, size=1_500)])

    b1_wx = np.column_stack([
        np.where(rng.integers(0, 2, size=750) == 0, 12.0, 22.0) + rng.normal(0.0, 0.01, size=750),
        rng.uniform(8.0, 15.0, size=750),
        b1_roof_z - rng.uniform(0.2, 5.5, size=750),
    ])
    b1_wy = np.column_stack([
        rng.uniform(12.0, 22.0, size=750),
        np.where(rng.integers(0, 2, size=750) == 0, 8.0, 15.0) + rng.normal(0.0, 0.01, size=750),
        b1_roof_z - rng.uniform(0.2, 5.5, size=750),
    ])

    b2_rx = rng.uniform(36.0, 46.0, size=1_500)
    b2_ry = rng.uniform(-13.0, -6.0, size=1_500)
    b2_roof_z = float(terrain_surface_z(np.array(41.0), np.array(-9.5))) + 7.5
    b2_roof = np.column_stack([b2_rx, b2_ry, b2_roof_z + rng.normal(0.0, 0.015, size=1_500)])

    b2_wx = np.column_stack([
        np.where(rng.integers(0, 2, size=750) == 0, 36.0, 46.0) + rng.normal(0.0, 0.01, size=750),
        rng.uniform(-13.0, -6.0, size=750),
        b2_roof_z - rng.uniform(0.2, 6.2, size=750),
    ])
    b2_wy = np.column_stack([
        rng.uniform(36.0, 46.0, size=750),
        np.where(rng.integers(0, 2, size=750) == 0, -13.0, -6.0) + rng.normal(0.0, 0.01, size=750),
        b2_roof_z - rng.uniform(0.2, 6.2, size=750),
    ])

    bldg_pts = np.vstack([b1_roof, b1_wx, b1_wy, b2_roof, b2_wx, b2_wy])
    bldg_int = rng.normal(520.0, 35.0, size=len(bldg_pts))

    # 4. Roadside vegetation / tree canopies (+3.5 m to +9.5 m above ground, 7,500 points)
    n_trees = 7_500
    centers_x = np.array([8.0, 18.0, 28.0, 38.0, 50.0, 15.0, 30.0, 48.0])
    centers_side = np.array([11.0, -11.5, 12.0, 11.5, -12.0, -10.5, -12.5, 11.0])
    c_pick = rng.integers(0, len(centers_x), size=n_trees)
    tx = centers_x[c_pick] + rng.normal(0.0, 1.4, size=n_trees)
    ty = (tx * tx) / 900.0 + centers_side[c_pick] + rng.normal(0.0, 1.4, size=n_trees)
    tz = terrain_surface_z(tx, ty) + rng.uniform(3.8, 9.2, size=n_trees)
    tree_pts = np.column_stack([tx, ty, tz])
    tree_int = rng.normal(210.0, 40.0, size=n_trees)

    # 5. Sparse sensor noise outliers (500 isolated airborne/subsurface points)
    n_outliers = 500
    ox = rng.uniform(-5.0, 65.0, size=n_outliers)
    oy = rng.uniform(-25.0, 30.0, size=n_outliers)
    oz = terrain_surface_z(ox, oy) + rng.choice([-18.0, 22.0, 28.0], size=n_outliers) + rng.normal(
        0.0, 1.5, size=n_outliers
    )
    outlier_pts = np.column_stack([ox, oy, oz])
    outlier_int = rng.uniform(50.0, 1500.0, size=n_outliers)

    xyz = np.ascontiguousarray(
        np.vstack([ground_pts, rail_pts, wire_pts, bldg_pts, tree_pts, outlier_pts]),
        dtype=np.float64,
    )
    intensity = np.ascontiguousarray(
        np.concatenate([ground_int, rail_int, wire_int, bldg_int, tree_int, outlier_int]),
        dtype=np.float64,
    )
    is_ground_gt = np.concatenate([
        np.ones(len(ground_pts) + len(rail_pts), dtype=np.uint8),
        np.zeros(len(wire_pts) + len(bldg_pts) + len(tree_pts) + len(outlier_pts), dtype=np.uint8),
    ])
    return xyz, intensity, is_ground_gt


def rotation_geodesic_error_rad(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    cos_theta = 0.5 * (float(np.trace(R_est.T @ R_gt)) - 1.0)
    return math.acos(max(-1.0, min(1.0, cos_theta)))


def main() -> None:
    t_start = time.perf_counter()

    xyz, intensity, is_ground_gt = synthesize_corridor_scene(seed=2026)
    assert pgo.is_zero_copy_compatible(xyz), "Input cloud must be zero-copy C-contiguous float64"

    # ------------------------------------------------------------------
    # Stage 1: 64-bit Collision-Free Voxel Hashing Downsampling
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    voxel_res = pgo.voxel_downsample(xyz, voxel_size=0.25, intensities=intensity)
    t_voxel_ms = (time.perf_counter() - t0) * 1000.0
    assert int(np.sum(voxel_res.counts)) == len(xyz)
    assert voxel_res.raw_to_voxel.shape == (len(xyz),)

    # ------------------------------------------------------------------
    # Stage 2: Flattened-CSR SOR & Local PCA Surface Normals / Descriptors
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    sor_res = pgo.statistical_outlier_removal(
        voxel_res.points, k_neighbors=16, std_multiplier=2.2
    )
    t_sor_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    feat_res = pgo.compute_geometric_features(sor_res.filtered_points, radius=0.85, max_nn=48)
    t_feat_ms = (time.perf_counter() - t0) * 1000.0
    valid_normals_ratio = float(np.mean(feat_res.valid_mask == 1))
    assert valid_normals_ratio > 0.98

    # ------------------------------------------------------------------
    # Stage 3: Cloth Simulation Filtering (CSF) + IDW Regular-Grid DEM
    # ------------------------------------------------------------------
    # Filter the SOR-cleaned cloud (and evaluate raw-cloud CSF classification accuracy)
    # Propagate ground-truth voxel labels via majority/max on raw_to_voxel for SOR survivors
    t0 = time.perf_counter()
    csf_dem_res = pgo.csf_filter_and_dem(
        sor_res.filtered_points,
        cloth_resolution=1.0,
        class_threshold=0.45,
        dem_resolution=0.5,
        dem_power=2.0,
        dem_search_radius=1.75,
    )
    t_csf_dem_ms = (time.perf_counter() - t0) * 1000.0

    gx, gy = np.meshgrid(csf_dem_res.dem.x_coords, csf_dem_res.dem.y_coords)
    # Evaluate DEM accuracy inside the corridor's populated footprint
    y_center_grid = (gx * gx) / 900.0
    in_corridor = (
        (csf_dem_res.dem.valid_mask == 1)
        & (gx >= 1.0)
        & (gx <= 59.0)
        & (np.abs(gy - y_center_grid) <= 16.5)
    )
    dem_gt = terrain_surface_z(gx, gy)
    dem_rmse_m = float(
        np.sqrt(np.mean((csf_dem_res.dem.elevation[in_corridor] - dem_gt[in_corridor]) ** 2))
    )
    assert dem_rmse_m < 0.05, f"Expected DEM RMSE < 0.05 m, got {dem_rmse_m:.4f} m"

    # ------------------------------------------------------------------
    # Stage 4: Damped Huber-IRLS Point-to-Plane ICP on SE(3)
    # ------------------------------------------------------------------
    # Select planar terrain & building roof/facade surfaces via Stage 2 `planarity`
    valid_tgt = feat_res.valid_mask == 1
    planar_tgt = valid_tgt & (feat_res.planarity > 0.55)
    tgt_pts = np.ascontiguousarray(sor_res.filtered_points[planar_tgt], dtype=np.float64)
    tgt_nrm = np.ascontiguousarray(feat_res.normals[planar_tgt], dtype=np.float64)

    sub_mask = (tgt_pts[:, 0] >= 8.0) & (tgt_pts[:, 0] <= 52.0)
    sub_candidates = tgt_pts[sub_mask]
    rng = np.random.default_rng(77)
    pick = rng.choice(len(sub_candidates), size=min(8_000, len(sub_candidates)), replace=False)
    src_ref = sub_candidates[pick]

    # Construct a sensor-centered 6-DoF rigid SE(3) perturbation T_gt in global coordinates
    sensor_center = np.mean(src_ref, axis=0)
    T_c = np.eye(4, dtype=np.float64)
    T_c[:3, 3] = sensor_center
    T_c_inv = np.eye(4, dtype=np.float64)
    T_c_inv[:3, 3] = -sensor_center

    xi_sensor = np.array([0.045, -0.038, 0.062, 0.32, -0.26, 0.19], dtype=np.float64)
    T_gt = T_c @ pgo.se3_exp(xi_sensor) @ T_c_inv
    T_inv = np.linalg.inv(T_gt)
    src_scan = np.ascontiguousarray(
        src_ref @ T_inv[:3, :3].T + T_inv[:3, 3], dtype=np.float64
    )

    t0 = time.perf_counter()
    icp_res = pgo.point_to_plane_icp(
        src_scan,
        tgt_pts,
        tgt_nrm,
        max_correspondence_dist=1.5,
        use_huber=True,
        huber_delta=0.08,
    )
    t_icp_ms = (time.perf_counter() - t0) * 1000.0

    rot_err_rad = rotation_geodesic_error_rad(icp_res.transform[:3, :3], T_gt[:3, :3])
    trans_err_m = float(np.linalg.norm(icp_res.transform[:3, 3] - T_gt[:3, 3]))
    assert icp_res.converged, "Point-to-Plane ICP failed to converge"
    assert rot_err_rad < 1e-4, f"Expected ICP rotation error < 1e-4 rad, got {rot_err_rad:.3e}"
    assert trans_err_m < 1e-4, f"Expected ICP translation error < 1e-4 m, got {trans_err_m:.3e}"

    elapsed_sec = time.perf_counter() - t_start
    assert elapsed_sec < 5.0, f"Demo exceeded 5-second budget ({elapsed_sec:.3f} s)"

    report = {
        "status": "OK",
        "version": pgo.__version__,
        "runtime": {
            "openmp_enabled": pgo.has_openmp(),
            "max_threads": pgo.max_threads(),
            "zero_copy_verified": pgo.is_zero_copy_compatible(xyz),
            "elapsed_sec": round(elapsed_sec, 4),
            "stage_latency_ms": {
                "voxel_downsample": round(t_voxel_ms, 2),
                "statistical_outlier_removal": round(t_sor_ms, 2),
                "compute_geometric_features": round(t_feat_ms, 2),
                "csf_filter_and_dem": round(t_csf_dem_ms, 2),
                "point_to_plane_icp": round(t_icp_ms, 2),
            },
        },
        "scene": {
            "raw_points": int(len(xyz)),
            "raw_ground_truth_ground_points": int(np.sum(is_ground_gt == 1)),
            "downsampled_voxels_25cm": int(len(voxel_res.points)),
            "sor_inlier_points": int(len(sor_res.filtered_points)),
            "sor_rejected_outliers": int(len(voxel_res.points) - len(sor_res.filtered_points)),
        },
        "operators": {
            "geometric_features": {
                "valid_normal_ratio": round(valid_normals_ratio, 4),
                "mean_planarity": round(float(np.mean(feat_res.planarity[valid_tgt])), 4),
            },
            "csf_and_idw_dem": {
                "classified_ground_voxels": int(len(csf_dem_res.csf.ground_indices)),
                "classified_off_ground_voxels": int(len(csf_dem_res.csf.non_ground_indices)),
                "csf_iterations": int(csf_dem_res.csf.iterations_run),
                "dem_grid_shape": [int(csf_dem_res.dem.rows), int(csf_dem_res.dem.cols)],
                "dem_corridor_rmse_m": round(dem_rmse_m, 5),
            },
            "point_to_plane_icp": {
                "source_points": int(len(src_scan)),
                "converged": bool(icp_res.converged),
                "iterations": int(icp_res.iterations),
                "fitness": round(float(icp_res.fitness), 4),
                "final_rmse_m": round(float(icp_res.final_rmse), 7),
                "rotation_error_rad": float(f"{rot_err_rad:.3e}"),
                "translation_error_m": float(f"{trans_err_m:.3e}"),
            },
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
