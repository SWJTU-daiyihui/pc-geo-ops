"""Comprehensive Python regression suite for `pc_geo_ops` (compatible with pytest & unittest).

Covers:
  - True zero-copy NumPy <-> Row-Major Eigen buffer sharing & float32 / strided conversions
  - GIL release under concurrent Python `ThreadPoolExecutor` workers
  - Operator 1 (`voxel_downsample`): parity vs `numpy_baseline`, negative & 1e6 UTM coords,
    deep-learning `raw_to_voxel` gather/scatter round-trip, 1-thread vs OpenMP determinism
  - Operator 2 (`statistical_outlier_removal` & `compute_geometric_features`): parity vs
    `numpy_baseline`, 1D line / 2D UTM plane / vertical wall / tilted plane (`< 1e-4` rad) /
    3D Gaussian ball descriptors, 1-thread vs OpenMP determinism
  - Operator 3 (`csf_ground_filter`, `build_idw_dem`, `csf_filter_and_dem`): building & tree
    rejection (`> 98%` accuracy), IDW DEM RMSE `< 0.05 m`, parity vs `numpy_baseline`
  - Operator 4 (`se3_exp`, `point_to_plane_icp`): `< 1e-4` 6-DoF rigid SE(3) pose recovery,
    Huber IRLS vs L2 under 20% gross outliers, 1-thread vs OpenMP determinism
  - Invalid argument exception handling (`std::invalid_argument` -> `ValueError`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import unittest

import numpy as np

import pc_geo_ops as pgo
from pc_geo_ops import _pc_geo_ops
from pc_geo_ops import numpy_baseline as nb


def _rotation_geodesic_error(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    cos_val = 0.5 * (float(np.trace(R_est.T @ R_gt)) - 1.0)
    return math.acos(max(-1.0, min(1.0, cos_val)))


class TestZeroCopyAndRuntime(unittest.TestCase):
    def test_version_and_openmp_introspection(self) -> None:
        self.assertEqual(pgo.__version__, "0.1.0")
        self.assertIsInstance(pgo.has_openmp(), bool)
        self.assertGreaterEqual(pgo.max_threads(), 1)
        self.assertGreaterEqual(pgo.resolve_num_threads(0), 1)
        expected_two = 2 if pgo.has_openmp() else 1
        self.assertEqual(pgo.resolve_num_threads(2), expected_two)

        key = pgo.pack_voxel_key_64(12345, 678901, 2097151)
        ux, uy, uz = pgo.unpack_voxel_key_64(key)
        self.assertEqual((ux, uy, uz), (12345, 678901, 2097151))

    def test_true_zero_copy_pointer_identity(self) -> None:
        rng = np.random.default_rng(101)
        pts = np.ascontiguousarray(rng.standard_normal((512, 3)), dtype=np.float64)
        self.assertTrue(pgo.is_zero_copy_compatible(pts))

        expected_ptr = pts.__array_interface__["data"][0]
        self.assertEqual(_pc_geo_ops._points_data_address(pts), expected_ptr)
        self.assertEqual(_pc_geo_ops._points_data_address_noconvert(pts), expected_ptr)

    def test_float32_and_non_contiguous_conversions(self) -> None:
        rng = np.random.default_rng(102)
        base = np.ascontiguousarray(rng.uniform(-10.0, 10.0, size=(400, 3)), dtype=np.float64)
        pts_ref = np.ascontiguousarray(base[::2], dtype=np.float64)

        pts_strided = base[::2]  # non-contiguous row stride (48, 8)
        pts_fortran = np.asfortranarray(pts_ref)
        pts_f32 = pts_ref.astype(np.float32)

        self.assertFalse(pgo.is_zero_copy_compatible(pts_strided))
        self.assertFalse(pgo.is_zero_copy_compatible(pts_fortran))
        self.assertFalse(pgo.is_zero_copy_compatible(pts_f32))
        self.assertFalse(pgo.is_zero_copy_compatible(pts_ref.tolist()))

        with self.assertRaises(TypeError):
            _pc_geo_ops._points_data_address_noconvert(pts_f32)
        with self.assertRaises(TypeError):
            _pc_geo_ops._points_data_address_noconvert(pts_fortran)
        with self.assertRaises(TypeError):
            _pc_geo_ops._points_data_address_noconvert(pts_strided)

        vd_ref = pgo.voxel_downsample(pts_ref, 0.8)
        vd_strided = pgo.voxel_downsample(pts_strided, 0.8)
        vd_fortran = pgo.voxel_downsample(pts_fortran, 0.8)
        vd_list = pgo.voxel_downsample(pts_ref.tolist(), 0.8)
        vd_f32 = pgo.voxel_downsample(pts_f32, 0.8)

        np.testing.assert_allclose(vd_strided.points, vd_ref.points, atol=1e-12)
        np.testing.assert_allclose(vd_fortran.points, vd_ref.points, atol=1e-12)
        np.testing.assert_allclose(vd_list.points, vd_ref.points, atol=1e-12)
        self.assertEqual(vd_f32.points.dtype, np.float64)
        np.testing.assert_allclose(vd_f32.points, vd_ref.points, atol=1e-5)

    def test_gil_release_python_threadpool(self) -> None:
        rng = np.random.default_rng(103)
        clouds = [
            np.ascontiguousarray(rng.normal(0.0, 2.0, size=(1200, 3)), dtype=np.float64)
            for _ in range(4)
        ]

        def _worker(pts: np.ndarray) -> tuple[int, int]:
            vd = pgo.voxel_downsample(pts, 0.25, num_threads=2)
            sor = pgo.statistical_outlier_removal(vd.points, k_neighbors=10, num_threads=2)
            return int(vd.points.shape[0]), int(sor.filtered_points.shape[0])

        serial = [_worker(c) for c in clouds]
        with ThreadPoolExecutor(max_workers=4) as pool:
            parallel = list(pool.map(_worker, clouds))
        self.assertEqual(serial, parallel)


class TestVoxelDownsample(unittest.TestCase):
    def test_parity_against_numpy_baseline(self) -> None:
        rng = np.random.default_rng(201)
        # Snap points into shared buckets so multiple points aggregate per voxel
        anchors = rng.uniform(-20.0, 20.0, size=(400, 3))
        idx = rng.integers(0, len(anchors), size=3000)
        pts = anchors[idx] + rng.normal(0.0, 0.03, size=(3000, 3))
        inten = rng.uniform(10.0, 500.0, size=(3000,))

        cpp_res = pgo.voxel_downsample(pts, 0.25, intensities=inten)
        np_res = nb.voxel_downsample_numpy(pts, 0.25, intensities=inten)

        np.testing.assert_array_equal(cpp_res.voxel_coords, np_res.voxel_coords)
        np.testing.assert_array_equal(cpp_res.counts, np_res.counts)
        np.testing.assert_array_equal(cpp_res.raw_to_voxel, np_res.raw_to_voxel)
        np.testing.assert_allclose(cpp_res.points, np_res.points, atol=1e-11)
        np.testing.assert_allclose(cpp_res.intensities, np_res.intensities, atol=1e-11)

        as_dict = cpp_res.to_dict()
        self.assertEqual(
            set(as_dict.keys()),
            {"points", "intensities", "voxel_coords", "counts", "raw_to_voxel"},
        )
        self.assertIn("VoxelDownsampleResult", repr(cpp_res))

    def test_negative_and_large_utm_coordinates(self) -> None:
        rng = np.random.default_rng(202)
        # Wide [-5e5, +5e5] extent at 1.0 m voxel size (span 1e6 < 2^21)
        pts_wide = rng.uniform(-5e5, 5e5, size=(2500, 3))
        cpp_wide = pgo.voxel_downsample(pts_wide, 1.0)
        np_wide = nb.voxel_downsample_numpy(pts_wide, 1.0)
        np.testing.assert_array_equal(cpp_wide.voxel_coords, np_wide.voxel_coords)
        np.testing.assert_allclose(cpp_wide.points, np_wide.points, atol=1e-9)

        # High-precision 5 cm voxelization at UTM offset (500,000 E, 4,200,000 N, -125 m Z)
        utm_offset = np.array([500_000.0, 4_200_000.0, -125.0], dtype=np.float64)
        local = rng.uniform(-25.0, 25.0, size=(3000, 3))
        pts_utm = utm_offset + local
        cpp_utm = pgo.voxel_downsample(pts_utm, 0.05)
        np_utm = nb.voxel_downsample_numpy(pts_utm, 0.05)
        np.testing.assert_array_equal(cpp_utm.voxel_coords, np_utm.voxel_coords)
        np.testing.assert_array_equal(cpp_utm.raw_to_voxel, np_utm.raw_to_voxel)
        np.testing.assert_allclose(cpp_utm.points, np_utm.points, atol=1e-9)

    def test_deep_learning_raw_to_voxel_gather_scatter_roundtrip(self) -> None:
        rng = np.random.default_rng(203)
        voxel_size = 0.20
        pts = rng.uniform(-5.0, 5.0, size=(4000, 3))
        res = pgo.voxel_downsample(pts, voxel_size)

        num_voxels = res.points.shape[0]
        self.assertEqual(res.raw_to_voxel.shape, (4000,))
        self.assertTrue(np.all((res.raw_to_voxel >= 0) & (res.raw_to_voxel < num_voxels)))

        # Verify every raw point maps back to its exact integer floor coordinate
        expected_q = np.floor(pts / voxel_size).astype(np.int64)
        reconstructed_q = res.voxel_coords[res.raw_to_voxel]
        np.testing.assert_array_equal(reconstructed_q, expected_q)

        # Simulate sparse 3D UNet voxel logits -> raw point cloud scatter
        voxel_logits = (
            res.voxel_coords[:, 0:1].astype(np.float64) * 100.0
            + res.voxel_coords[:, 1:2].astype(np.float64) * 10.0
            + res.voxel_coords[:, 2:3].astype(np.float64)
        )
        point_logits = voxel_logits[res.raw_to_voxel]
        expected_logits = (
            expected_q[:, 0:1] * 100.0 + expected_q[:, 1:2] * 10.0 + expected_q[:, 2:3]
        )
        np.testing.assert_allclose(point_logits, expected_logits, atol=1e-12)

    def test_without_intensities_and_empty_cloud(self) -> None:
        pts = np.array([[0.1, 0.2, 0.3], [0.12, 0.22, 0.31]], dtype=np.float64)
        res = pgo.voxel_downsample(pts, 0.5, intensities=None)
        self.assertEqual(res.points.shape, (1, 3))
        self.assertEqual(res.intensities.shape, (0,))
        self.assertEqual(int(res.counts[0]), 2)

        empty_res = pgo.voxel_downsample(np.empty((0, 3), dtype=np.float64), 0.5)
        self.assertEqual(empty_res.points.shape, (0, 3))
        self.assertEqual(empty_res.raw_to_voxel.shape, (0,))

    def test_single_vs_multithread_determinism(self) -> None:
        rng = np.random.default_rng(204)
        pts = rng.normal(0.0, 8.0, size=(20_000, 3))
        inten = rng.uniform(0.0, 255.0, size=(20_000,))

        r1 = pgo.voxel_downsample(pts, 0.35, intensities=inten, num_threads=1)
        r4 = pgo.voxel_downsample(pts, 0.35, intensities=inten, num_threads=4)

        np.testing.assert_array_equal(r1.voxel_coords, r4.voxel_coords)
        np.testing.assert_array_equal(r1.counts, r4.counts)
        np.testing.assert_array_equal(r1.raw_to_voxel, r4.raw_to_voxel)
        np.testing.assert_allclose(r1.points, r4.points, atol=1e-12)
        np.testing.assert_allclose(r1.intensities, r4.intensities, atol=1e-12)


class TestNeighborhoodOperators(unittest.TestCase):
    def test_sor_parity_and_outlier_rejection(self) -> None:
        rng = np.random.default_rng(301)
        core = rng.normal(0.0, 0.6, size=(600, 3))
        outliers = rng.uniform(18.0, 30.0, size=(30, 3)) * rng.choice([-1.0, 1.0], size=(30, 3))
        cloud = np.vstack([core, outliers])

        cpp_res = pgo.statistical_outlier_removal(cloud, k_neighbors=16, std_multiplier=2.0)
        np_res = nb.sor_numpy(cloud, k_neighbors=16, std_multiplier=2.0)

        np.testing.assert_allclose(cpp_res.mean_distances, np_res.mean_distances, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(cpp_res.global_mean, np_res.global_mean, places=10)
        self.assertAlmostEqual(cpp_res.global_std, np_res.global_std, places=10)
        self.assertAlmostEqual(cpp_res.distance_threshold, np_res.distance_threshold, places=10)
        np.testing.assert_array_equal(cpp_res.inlier_mask, np_res.inlier_mask)
        np.testing.assert_array_equal(cpp_res.inlier_indices, np_res.inlier_indices)
        np.testing.assert_allclose(cpp_res.filtered_points, np_res.filtered_points, atol=1e-12)

        # All 30 gross outliers must be rejected, >95% of core cluster preserved
        self.assertTrue(np.all(cpp_res.inlier_mask[600:] == 0))
        self.assertGreater(float(np.mean(cpp_res.inlier_mask[:600])), 0.95)
        self.assertIn("SORResult", repr(cpp_res))
        self.assertIn("filtered_points", cpp_res.to_dict())

    def test_sor_multithread_determinism_and_small_clouds(self) -> None:
        rng = np.random.default_rng(302)
        pts = rng.normal(0.0, 3.0, size=(3000, 3))
        r1 = pgo.statistical_outlier_removal(pts, k_neighbors=20, std_multiplier=1.8, num_threads=1)
        r4 = pgo.statistical_outlier_removal(pts, k_neighbors=20, std_multiplier=1.8, num_threads=4)
        np.testing.assert_allclose(r1.mean_distances, r4.mean_distances, atol=1e-12)
        np.testing.assert_array_equal(r1.inlier_indices, r4.inlier_indices)

        empty = pgo.statistical_outlier_removal(np.empty((0, 3), dtype=np.float64), k_neighbors=5)
        self.assertEqual(empty.filtered_points.shape, (0, 3))

        tiny = pgo.statistical_outlier_removal(np.zeros((3, 3), dtype=np.float64), k_neighbors=10)
        self.assertLessEqual(tiny.filtered_points.shape[0], 3)

    def test_geometric_features_canonical_shapes_and_utm(self) -> None:
        # 1. 1D line -> linearity > 0.99
        t = np.linspace(0.0, 10.0, 201)
        line = np.column_stack([t, 2.0 * t, 0.5 * t])
        gf_line = pgo.compute_geometric_features(line, radius=0.45)
        interior_line = (t > 1.0) & (t < 9.0)
        self.assertTrue(np.all(gf_line.valid_mask[interior_line] == 1))
        self.assertGreater(float(np.min(gf_line.linearity[interior_line])), 0.99)
        self.assertLess(float(np.max(gf_line.planarity[interior_line])), 1e-6)

        # 2. Horizontal plane at 1e6 UTM offset -> planarity > 0.99, verticality < 1e-4
        gx, gy = np.meshgrid(np.linspace(0.0, 4.0, 41), np.linspace(0.0, 4.0, 41))
        hplane = np.column_stack([1e6 + gx.ravel(), 2e6 + gy.ravel(), np.full(gx.size, 125.0)])
        gf_hp = pgo.compute_geometric_features(hplane, radius=0.45)
        interior_hp = (gx.ravel() > 0.8) & (gx.ravel() < 3.2) & (gy.ravel() > 0.8) & (gy.ravel() < 3.2)
        self.assertGreater(float(np.min(gf_hp.planarity[interior_hp])), 0.99)
        self.assertLess(float(np.max(gf_hp.verticality)), 1e-4)
        ang_hp = np.arccos(np.clip(gf_hp.normals[:, 2], -1.0, 1.0))
        self.assertLess(float(np.max(ang_hp)), 1e-4)

        # 3. Vertical wall (x = const) -> verticality > 0.99
        wy, wz = np.meshgrid(np.linspace(0.0, 4.0, 41), np.linspace(0.0, 4.0, 41))
        wall = np.column_stack([np.full(wy.size, 5.0), wy.ravel(), wz.ravel()])
        gf_wall = pgo.compute_geometric_features(wall, radius=0.45)
        interior_w = (wy.ravel() > 0.8) & (wy.ravel() < 3.2) & (wz.ravel() > 0.8) & (wz.ravel() < 3.2)
        self.assertGreater(float(np.min(gf_wall.verticality[interior_w])), 0.99)
        self.assertGreater(float(np.min(gf_wall.planarity[interior_w])), 0.99)

        # 4. Tilted plane at 1e6 UTM offset -> normal error < 1e-4 rad, n_z >= 0
        tilted = np.column_stack([
            1e6 + gx.ravel(),
            2e6 + gy.ravel(),
            40.0 + 0.35 * gx.ravel() - 0.25 * gy.ravel(),
        ])
        gf_tilt = pgo.compute_geometric_features(tilted, radius=0.45)
        gt_n = np.array([-0.35, 0.25, 1.0], dtype=np.float64)
        gt_n /= np.linalg.norm(gt_n)
        ang_tilt = np.arccos(np.clip(gf_tilt.normals @ gt_n, -1.0, 1.0))
        self.assertLess(float(np.max(ang_tilt)), 1e-4)
        self.assertTrue(np.all(gf_tilt.normals[:, 2] >= 0.0))

        # 5. 3D isotropic Gaussian ball -> elevated sphericity
        rng = np.random.default_rng(303)
        ball = rng.normal(0.0, 0.5, size=(1500, 3))
        gf_ball = pgo.compute_geometric_features(ball, radius=0.6)
        valid_b = gf_ball.valid_mask == 1
        self.assertGreater(float(np.mean(gf_ball.sphericity[valid_b])), 0.20)

    def test_geometric_features_parity_max_nn_and_determinism(self) -> None:
        rng = np.random.default_rng(304)
        ux, uy = np.meshgrid(np.linspace(-2.0, 2.0, 25), np.linspace(-2.0, 2.0, 25))
        uz = 0.25 * np.sin(ux) + 0.20 * np.cos(uy) + rng.normal(0.0, 0.005, size=ux.shape)
        pts = np.column_stack([ux.ravel(), uy.ravel(), uz.ravel()])

        cpp_gf = pgo.compute_geometric_features(pts, radius=0.45, max_nn=0, num_threads=1)
        cpp_gf_mt = pgo.compute_geometric_features(pts, radius=0.45, max_nn=0, num_threads=4)
        np_gf = nb.geometric_features_numpy(pts, radius=0.45, max_nn=0)

        np.testing.assert_array_equal(cpp_gf.valid_mask, np_gf.valid_mask)
        np.testing.assert_array_equal(cpp_gf.neighbor_counts, np_gf.neighbor_counts)
        np.testing.assert_allclose(cpp_gf.linearity, np_gf.linearity, atol=1e-10)
        np.testing.assert_allclose(cpp_gf.planarity, np_gf.planarity, atol=1e-10)
        np.testing.assert_allclose(cpp_gf.sphericity, np_gf.sphericity, atol=1e-10)
        np.testing.assert_allclose(cpp_gf.verticality, np_gf.verticality, atol=1e-10)
        np.testing.assert_allclose(cpp_gf.normals, np_gf.normals, atol=1e-10)

        # Multi-thread determinism
        np.testing.assert_allclose(cpp_gf.normals, cpp_gf_mt.normals, atol=1e-12)
        np.testing.assert_allclose(cpp_gf.planarity, cpp_gf_mt.planarity, atol=1e-12)

        # max_nn cap check
        capped = pgo.compute_geometric_features(pts, radius=1.0, max_nn=12)
        self.assertLessEqual(int(np.max(capped.neighbor_counts)), 12)
        self.assertIn("normals", capped.to_dict())


class TestCSFAndIDWDEM(unittest.TestCase):
    @staticmethod
    def _terrain_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 15.0 + 0.05 * x + 0.04 * y + 0.55 * np.sin(x / 6.0) * np.cos(y / 6.0)

    def _build_terrain_building_tree_scene(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(401)
        tx, ty = np.meshgrid(np.linspace(0.0, 32.0, 65), np.linspace(0.0, 32.0, 65))
        tz = self._terrain_z(tx, ty) + rng.normal(0.0, 0.015, size=tx.shape)
        ground = np.column_stack([tx.ravel(), ty.ravel(), tz.ravel()])

        # Elevated flat-roof building (+6.5 m above local terrain)
        bx, by = np.meshgrid(np.linspace(10.0, 18.0, 17), np.linspace(10.0, 18.0, 17))
        bz = self._terrain_z(bx, by) + 6.5
        building = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])

        # Roadside tree canopy clusters (+4.0 to +9.0 m above terrain)
        tree_x = rng.uniform(21.0, 28.0, size=240)
        tree_y = rng.uniform(6.0, 14.0, size=240)
        tree_z = self._terrain_z(tree_x, tree_y) + rng.uniform(4.0, 9.0, size=240)
        trees = np.column_stack([tree_x, tree_y, tree_z])

        # High aerial outliers
        aerial_x = rng.uniform(2.0, 30.0, size=30)
        aerial_y = rng.uniform(2.0, 30.0, size=30)
        aerial_z = self._terrain_z(aerial_x, aerial_y) + 20.0
        aerial = np.column_stack([aerial_x, aerial_y, aerial_z])

        cloud = np.vstack([ground, building, trees, aerial])
        gt_ground = np.concatenate([
            np.ones(len(ground), dtype=np.uint8),
            np.zeros(len(building) + len(trees) + len(aerial), dtype=np.uint8),
        ])
        return cloud, gt_ground

    def test_csf_building_tree_separation_and_idw_dem_rmse(self) -> None:
        cloud, gt_ground = self._build_terrain_building_tree_scene()

        res = pgo.csf_filter_and_dem(
            cloud,
            cloth_resolution=1.0,
            class_threshold=0.45,
            dem_resolution=0.5,
            dem_power=2.0,
            dem_search_radius=1.5,
        )

        accuracy = float(np.mean(res.csf.ground_mask == gt_ground))
        self.assertGreater(accuracy, 0.985)
        # Verify 100% of buildings, trees, and aerial points are classified as off-ground
        n_ground_gt = int(np.sum(gt_ground == 1))
        self.assertTrue(np.all(res.csf.ground_mask[n_ground_gt:] == 0))

        # Verify IDW DEM RMSE against analytical terrain surface (< 0.05 m)
        gx, gy = np.meshgrid(res.dem.x_coords, res.dem.y_coords)
        gt_dem = self._terrain_z(gx, gy)
        valid = res.dem.valid_mask == 1
        self.assertGreater(float(np.mean(valid)), 0.98)
        dem_rmse = float(np.sqrt(np.mean((res.dem.elevation[valid] - gt_dem[valid]) ** 2)))
        self.assertLess(dem_rmse, 0.05)

        as_dict = res.to_dict()
        self.assertIn("csf", as_dict)
        self.assertIn("dem", as_dict)
        self.assertIn("CSFDEMResult", repr(res))

    def test_csf_and_idw_dem_parity_against_numpy_baseline(self) -> None:
        cloud, _ = self._build_terrain_building_tree_scene()

        cpp_csf = pgo.csf_ground_filter(cloud, cloth_resolution=1.0, class_threshold=0.45)
        np_csf = nb.csf_ground_filter_numpy(cloud, cloth_resolution=1.0, class_threshold=0.45)

        mask_agreement = float(np.mean(cpp_csf.ground_mask == np_csf.ground_mask))
        self.assertGreater(mask_agreement, 0.98)
        cloth_mae = float(np.mean(np.abs(cpp_csf.cloth_heights - np_csf.cloth_heights)))
        self.assertLess(cloth_mae, 0.05)

        ground_pts = cloud[cpp_csf.ground_indices]
        cpp_dem = pgo.build_idw_dem(ground_pts, resolution=0.5, power=2.0, search_radius=1.5)
        np_dem = nb.build_idw_dem_numpy(ground_pts, resolution=0.5, power=2.0, search_radius=1.5)

        np.testing.assert_array_equal(cpp_dem.valid_mask, np_dem.valid_mask)
        valid = cpp_dem.valid_mask == 1
        np.testing.assert_allclose(
            cpp_dem.elevation[valid], np_dem.elevation[valid], rtol=1e-10, atol=1e-10
        )

    def test_csf_dem_multithread_determinism(self) -> None:
        cloud, _ = self._build_terrain_building_tree_scene()
        r1 = pgo.csf_filter_and_dem(cloud, cloth_resolution=1.0, class_threshold=0.45, num_threads=1)
        r4 = pgo.csf_filter_and_dem(cloud, cloth_resolution=1.0, class_threshold=0.45, num_threads=4)

        np.testing.assert_array_equal(r1.csf.ground_indices, r4.csf.ground_indices)
        np.testing.assert_allclose(r1.csf.cloth_heights, r4.csf.cloth_heights, atol=1e-11)
        valid = r1.dem.valid_mask == 1
        np.testing.assert_array_equal(r1.dem.valid_mask, r4.dem.valid_mask)
        np.testing.assert_allclose(r1.dem.elevation[valid], r4.dem.elevation[valid], atol=1e-11)


class TestPointToPlaneICP(unittest.TestCase):
    @staticmethod
    def _build_curved_surface() -> tuple[np.ndarray, np.ndarray]:
        ux, uy = np.meshgrid(np.linspace(-4.0, 4.0, 45), np.linspace(-4.0, 4.0, 45))
        uz = 0.35 * np.sin(0.8 * ux) + 0.30 * np.cos(0.7 * uy) + 0.08 * ux * uy
        tgt = np.column_stack([ux.ravel(), uy.ravel(), uz.ravel()])

        dz_dx = 0.35 * 0.8 * np.cos(0.8 * ux) + 0.08 * uy
        dz_dy = -0.30 * 0.7 * np.sin(0.7 * uy) + 0.08 * ux
        tgt_n = np.column_stack([-dz_dx.ravel(), -dz_dy.ravel(), np.ones(ux.size)])
        tgt_n /= np.linalg.norm(tgt_n, axis=1, keepdims=True)
        return np.ascontiguousarray(tgt), np.ascontiguousarray(tgt_n)

    def test_se3_exp_properties_and_parity(self) -> None:
        np.testing.assert_allclose(pgo.se3_exp(np.zeros(6)), np.eye(4), atol=1e-15)

        for xi in [
            np.array([0.0, 0.0, 0.5 * math.pi, 1.0, 2.0, -3.0]),
            np.array([0.25, -0.40, 0.15, -0.8, 1.3, 0.4]),
            np.array([1e-10, -2e-10, 1.5e-10, 0.5, -0.2, 0.1]),
        ]:
            T_cpp = pgo.se3_exp(xi)
            T_np = nb.se3_exp_numpy(xi)
            np.testing.assert_allclose(T_cpp, T_np, atol=1e-13)
            R = T_cpp[:3, :3]
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-13)
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=13)

    def test_clean_rigid_pose_recovery_sub_1e4(self) -> None:
        tgt, tgt_n = self._build_curved_surface()
        xi_gt = np.array([0.09, -0.07, 0.11, 0.28, -0.22, 0.18], dtype=np.float64)
        T_gt = pgo.se3_exp(xi_gt)
        T_inv = np.linalg.inv(T_gt)

        interior = (np.abs(tgt[:, 0]) < 3.0) & (np.abs(tgt[:, 1]) < 3.0)
        src = tgt[interior] @ T_inv[:3, :3].T + T_inv[:3, 3]

        res_cpp = pgo.point_to_plane_icp(
            src,
            tgt,
            tgt_n,
            max_correspondence_dist=1.5,
            use_huber=True,
            huber_delta=0.05,
        )
        res_np = nb.point_to_plane_icp_numpy(
            src,
            tgt,
            tgt_n,
            max_correspondence_dist=1.5,
            use_huber=True,
            huber_delta=0.05,
        )

        self.assertTrue(res_cpp.converged)
        rot_err = _rotation_geodesic_error(res_cpp.transform[:3, :3], T_gt[:3, :3])
        trans_err = float(np.linalg.norm(res_cpp.transform[:3, 3] - T_gt[:3, 3]))
        self.assertLess(rot_err, 1e-4)
        self.assertLess(trans_err, 1e-4)
        self.assertLess(res_cpp.final_rmse, 1e-5)

        np.testing.assert_allclose(res_cpp.transform, res_np.transform, atol=1e-7)
        self.assertIn("ICPResult", repr(res_cpp))
        self.assertIn("transform", res_cpp.to_dict())

    def test_huber_vs_l2_under_20_percent_outliers(self) -> None:
        rng = np.random.default_rng(501)
        tgt, tgt_n = self._build_curved_surface()
        xi_gt = np.array([0.08, -0.06, 0.09, 0.24, -0.18, 0.15], dtype=np.float64)
        T_gt = pgo.se3_exp(xi_gt)
        T_inv = np.linalg.inv(T_gt)

        interior = (np.abs(tgt[:, 0]) < 3.0) & (np.abs(tgt[:, 1]) < 3.0)
        src_corrupt = tgt[interior] @ T_inv[:3, :3].T + T_inv[:3, 3]

        # Inject 20% structured gross outliers (+0.55 m in Z, inside correspondence radius)
        n_outliers = int(0.20 * len(src_corrupt))
        out_idx = rng.choice(len(src_corrupt), size=n_outliers, replace=False)
        src_corrupt[out_idx, 2] += 0.55

        res_huber = pgo.point_to_plane_icp(
            src_corrupt,
            tgt,
            tgt_n,
            max_correspondence_dist=1.5,
            use_huber=True,
            huber_delta=0.03,
        )
        res_l2 = pgo.point_to_plane_icp(
            src_corrupt,
            tgt,
            tgt_n,
            max_correspondence_dist=1.5,
            use_huber=False,
        )

        t_err_huber = float(np.linalg.norm(res_huber.transform[:3, 3] - T_gt[:3, 3]))
        t_err_l2 = float(np.linalg.norm(res_l2.transform[:3, 3] - T_gt[:3, 3]))
        r_err_huber = _rotation_geodesic_error(res_huber.transform[:3, :3], T_gt[:3, :3])

        self.assertLess(t_err_huber, 0.03)
        self.assertLess(r_err_huber, 0.01)
        self.assertLess(t_err_huber, 0.35 * t_err_l2)

    def test_icp_multithread_determinism(self) -> None:
        tgt, tgt_n = self._build_curved_surface()
        T_gt = pgo.se3_exp([0.07, -0.05, 0.08, 0.20, -0.15, 0.12])
        T_inv = np.linalg.inv(T_gt)
        interior = (np.abs(tgt[:, 0]) < 3.0) & (np.abs(tgt[:, 1]) < 3.0)
        src = tgt[interior] @ T_inv[:3, :3].T + T_inv[:3, 3]

        r1 = pgo.point_to_plane_icp(src, tgt, tgt_n, max_correspondence_dist=1.5, num_threads=1)
        r4 = pgo.point_to_plane_icp(src, tgt, tgt_n, max_correspondence_dist=1.5, num_threads=4)
        self.assertEqual(r1.converged, r4.converged)
        self.assertEqual(r1.iterations, r4.iterations)
        np.testing.assert_allclose(r1.transform, r4.transform, atol=1e-11)


class TestInvalidArguments(unittest.TestCase):
    def test_invalid_arguments_raise_value_error(self) -> None:
        pts = np.zeros((10, 3), dtype=np.float64)

        with self.assertRaises(ValueError):
            pgo.voxel_downsample(np.zeros((10, 2)), 0.1)
        with self.assertRaises(ValueError):
            pgo.voxel_downsample(pts, 0.0)
        with self.assertRaises(ValueError):
            pgo.voxel_downsample(pts, -0.5)
        with self.assertRaises(ValueError):
            pgo.voxel_downsample(pts, 0.1, intensities=np.zeros(5))

        nan_pts = pts.copy()
        nan_pts[2, 1] = float("nan")
        with self.assertRaises(ValueError):
            pgo.voxel_downsample(nan_pts, 0.1)

        with self.assertRaises(ValueError):
            pgo.statistical_outlier_removal(pts, k_neighbors=0)
        with self.assertRaises(ValueError):
            pgo.statistical_outlier_removal(pts, k_neighbors=5, std_multiplier=-1.0)
        with self.assertRaises(ValueError):
            pgo.compute_geometric_features(pts, radius=0.0)
        with self.assertRaises(ValueError):
            pgo.compute_geometric_features(pts, radius=-1.0)

        with self.assertRaises(ValueError):
            pgo.csf_ground_filter(pts, cloth_resolution=0.0)
        with self.assertRaises(ValueError):
            pgo.csf_ground_filter(pts, class_threshold=-0.1)
        with self.assertRaises(ValueError):
            pgo.build_idw_dem(pts, resolution=0.0)
        with self.assertRaises(ValueError):
            pgo.build_idw_dem(pts, power=0.0)

        with self.assertRaises(ValueError):
            pgo.se3_exp([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            pgo.point_to_plane_icp(pts, pts, np.ones((8, 3)))
        with self.assertRaises(ValueError):
            pgo.point_to_plane_icp(pts, pts, np.ones((10, 3)), init_transform=np.eye(3))
        with self.assertRaises(ValueError):
            pgo.point_to_plane_icp(pts, pts, np.ones((10, 3)), max_correspondence_dist=0.0)
        with self.assertRaises(ValueError):
            pgo.point_to_plane_icp(pts, pts, np.ones((10, 3)), max_iterations=0)


if __name__ == "__main__":
    unittest.main()
