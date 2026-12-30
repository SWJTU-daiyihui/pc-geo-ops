"""Pure Python + NumPy reference implementations of all 4 `pc_geo_ops` operators.

Used for:
  1. Independent mathematical parity verification in unit tests (zero SciPy/Open3D required).
  2. Pure Python/NumPy throughput baselines against C++17 (1-thread & OpenMP) and Open3D.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

VOXEL_AXIS_BITS: int = 21
VOXEL_MAX_SPAN: int = 1 << VOXEL_AXIS_BITS
VOXEL_AXIS_MASK: int = VOXEL_MAX_SPAN - 1


@dataclass
class NumpyVoxelDownsampleResult:
    points: np.ndarray
    intensities: np.ndarray
    voxel_coords: np.ndarray
    counts: np.ndarray
    raw_to_voxel: np.ndarray

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NumpySORResult:
    filtered_points: np.ndarray
    inlier_mask: np.ndarray
    inlier_indices: np.ndarray
    mean_distances: np.ndarray
    global_mean: float
    global_std: float
    distance_threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NumpyGeometricFeaturesResult:
    normals: np.ndarray
    linearity: np.ndarray
    planarity: np.ndarray
    sphericity: np.ndarray
    verticality: np.ndarray
    neighbor_counts: np.ndarray
    valid_mask: np.ndarray

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NumpyCSFResult:
    ground_indices: np.ndarray
    non_ground_indices: np.ndarray
    ground_mask: np.ndarray
    cloth_heights: np.ndarray
    cloth_grid: np.ndarray
    cloth_x_origin: float
    cloth_y_origin: float
    cloth_resolution: float
    iterations_run: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NumpyDEMResult:
    elevation: np.ndarray
    valid_mask: np.ndarray
    x_coords: np.ndarray
    y_coords: np.ndarray
    x_origin: float
    y_origin: float
    resolution: float
    rows: int
    cols: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NumpyCSFDEMResult:
    csf: NumpyCSFResult
    dem: NumpyDEMResult

    def to_dict(self) -> dict:
        return {"csf": self.csf.to_dict(), "dem": self.dem.to_dict()}


@dataclass
class NumpyICPResult:
    transform: np.ndarray
    converged: bool
    iterations: int
    final_rmse: float
    fitness: float
    inlier_count: int
    rmse_history: list[float]
    step_norm_history: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_points(points: ArrayLike, name: str = "points") -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"`{name}` must have shape (N, 3), got {pts.shape}.")
    if pts.size > 0 and not np.all(np.isfinite(pts)):
        raise ValueError(f"`{name}` contains NaN or infinite coordinates.")
    return np.ascontiguousarray(pts, dtype=np.float64)


# ------------------------------------------------------------------------------
# Operator 1: Collision-Free 64-Bit Spatial Voxel Hashing (NumPy Reference)
# ------------------------------------------------------------------------------
def voxel_downsample_numpy(
    points: ArrayLike,
    voxel_size: float,
    intensities: Optional[ArrayLike] = None,
) -> NumpyVoxelDownsampleResult:
    """Pure NumPy 64-bit shifted voxel hashing downsampler matching C++ voxel order."""
    pts = _validate_points(points, "points")
    if not math.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError(f"`voxel_size` must be finite and > 0, got {voxel_size}.")

    n_pts = pts.shape[0]
    has_inten = intensities is not None
    if has_inten:
        inten = np.asarray(intensities, dtype=np.float64)
        if inten.ndim != 1:
            raise ValueError(f"`intensities` must be 1D, got {inten.shape}.")
        if inten.shape[0] != 0 and inten.shape[0] != n_pts:
            raise ValueError(
                f"`intensities` length ({inten.shape[0]}) must be 0 or match N ({n_pts})."
            )
        if inten.shape[0] == 0:
            has_inten = False
        elif not np.all(np.isfinite(inten)):
            raise ValueError("`intensities` contains NaN or infinite values.")
    else:
        inten = np.empty((0,), dtype=np.float64)

    if n_pts == 0:
        return NumpyVoxelDownsampleResult(
            points=np.empty((0, 3), dtype=np.float64),
            intensities=np.empty((0,), dtype=np.float64),
            voxel_coords=np.empty((0, 3), dtype=np.int64),
            counts=np.empty((0,), dtype=np.int64),
            raw_to_voxel=np.empty((0,), dtype=np.int64),
        )

    inv_vs = 1.0 / float(voxel_size)
    q = np.floor(pts * inv_vs).astype(np.int64)
    q_min = q.min(axis=0)
    q_max = q.max(axis=0)
    spans = q_max - q_min
    if np.any(spans >= VOXEL_MAX_SPAN):
        raise ValueError(
            f"Point cloud voxel span {spans.tolist()} exceeds 21-bit limit ({VOXEL_MAX_SPAN})."
        )

    u = (q - q_min).astype(np.uint64)
    mask = np.uint64(VOXEL_AXIS_MASK)
    keys = (
        ((u[:, 0] & mask) << np.uint64(42))
        | ((u[:, 1] & mask) << np.uint64(21))
        | (u[:, 2] & mask)
    )

    unique_keys, raw_to_voxel, counts = np.unique(
        keys, return_inverse=True, return_counts=True
    )
    raw_to_voxel = raw_to_voxel.reshape(-1).astype(np.int64)
    counts = counts.astype(np.int64)
    num_voxels = unique_keys.shape[0]

    inv_counts = 1.0 / counts.astype(np.float64)
    centroids = np.column_stack([
        np.bincount(raw_to_voxel, weights=pts[:, 0], minlength=num_voxels) * inv_counts,
        np.bincount(raw_to_voxel, weights=pts[:, 1], minlength=num_voxels) * inv_counts,
        np.bincount(raw_to_voxel, weights=pts[:, 2], minlength=num_voxels) * inv_counts,
    ])

    ux = ((unique_keys >> np.uint64(42)) & mask).astype(np.int64)
    uy = ((unique_keys >> np.uint64(21)) & mask).astype(np.int64)
    uz = (unique_keys & mask).astype(np.int64)
    voxel_coords = np.column_stack([ux + q_min[0], uy + q_min[1], uz + q_min[2]])

    if has_inten:
        mean_inten = (
            np.bincount(raw_to_voxel, weights=inten, minlength=num_voxels) * inv_counts
        )
    else:
        mean_inten = np.empty((0,), dtype=np.float64)

    return NumpyVoxelDownsampleResult(
        points=np.ascontiguousarray(centroids, dtype=np.float64),
        intensities=np.ascontiguousarray(mean_inten, dtype=np.float64),
        voxel_coords=np.ascontiguousarray(voxel_coords, dtype=np.int64),
        counts=counts,
        raw_to_voxel=raw_to_voxel,
    )


# ------------------------------------------------------------------------------
# Operator 2a: Statistical Outlier Removal (NumPy Reference)
# ------------------------------------------------------------------------------
def sor_numpy(
    points: ArrayLike,
    k_neighbors: int = 20,
    std_multiplier: float = 2.0,
    *,
    chunk_size: int = 256,
) -> NumpySORResult:
    """Pure NumPy exact k-NN Statistical Outlier Removal (SOR)."""
    pts = _validate_points(points, "points")
    if int(k_neighbors) < 1:
        raise ValueError(f"`k_neighbors` must be >= 1, got {k_neighbors}.")
    if not math.isfinite(std_multiplier) or std_multiplier < 0.0:
        raise ValueError(f"`std_multiplier` must be finite and >= 0, got {std_multiplier}.")

    n_pts = pts.shape[0]
    if n_pts == 0:
        return NumpySORResult(
            filtered_points=np.empty((0, 3), dtype=np.float64),
            inlier_mask=np.empty((0,), dtype=np.uint8),
            inlier_indices=np.empty((0,), dtype=np.int64),
            mean_distances=np.empty((0,), dtype=np.float64),
            global_mean=0.0,
            global_std=0.0,
            distance_threshold=0.0,
        )

    if n_pts == 1:
        return NumpySORResult(
            filtered_points=pts.copy(),
            inlier_mask=np.ones((1,), dtype=np.uint8),
            inlier_indices=np.zeros((1,), dtype=np.int64),
            mean_distances=np.zeros((1,), dtype=np.float64),
            global_mean=0.0,
            global_std=0.0,
            distance_threshold=0.0,
        )

    k_eff = min(int(k_neighbors), n_pts - 1)
    mean_distances = np.empty((n_pts,), dtype=np.float64)

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        diff = pts[None, :, :] - pts[start:end, None, :]
        d2 = np.einsum("bij,bij->bi", diff, diff)
        rows_local = np.arange(end - start)
        d2[rows_local, start + rows_local] = np.inf
        knn_d2 = np.partition(d2, k_eff - 1, axis=1)[:, :k_eff]
        mean_distances[start:end] = np.mean(np.sqrt(np.maximum(knn_d2, 0.0)), axis=1)

    global_mean = float(np.mean(mean_distances))
    global_std = float(np.std(mean_distances, ddof=0))
    threshold = global_mean + float(std_multiplier) * global_std

    inlier_mask = (mean_distances <= threshold).astype(np.uint8)
    inlier_indices = np.flatnonzero(inlier_mask).astype(np.int64)
    filtered_points = np.ascontiguousarray(pts[inlier_indices], dtype=np.float64)

    return NumpySORResult(
        filtered_points=filtered_points,
        inlier_mask=inlier_mask,
        inlier_indices=inlier_indices,
        mean_distances=mean_distances,
        global_mean=global_mean,
        global_std=global_std,
        distance_threshold=threshold,
    )


# ------------------------------------------------------------------------------
# Operator 2b: Local PCA Geometric Descriptors & Surface Normals (NumPy Reference)
# ------------------------------------------------------------------------------
def geometric_features_numpy(
    points: ArrayLike,
    radius: float,
    max_nn: int = 0,
    *,
    chunk_size: int = 256,
) -> NumpyGeometricFeaturesResult:
    """Pure NumPy local PCA covariance descriptors and oriented normals (`n_z >= 0`)."""
    pts = _validate_points(points, "points")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"`radius` must be finite and > 0, got {radius}.")

    n_pts = pts.shape[0]
    normals = np.zeros((n_pts, 3), dtype=np.float64)
    linearity = np.zeros((n_pts,), dtype=np.float64)
    planarity = np.zeros((n_pts,), dtype=np.float64)
    sphericity = np.zeros((n_pts,), dtype=np.float64)
    verticality = np.zeros((n_pts,), dtype=np.float64)
    neighbor_counts = np.zeros((n_pts,), dtype=np.int64)
    valid_mask = np.zeros((n_pts,), dtype=np.uint8)

    if n_pts == 0:
        return NumpyGeometricFeaturesResult(
            normals=normals,
            linearity=linearity,
            planarity=planarity,
            sphericity=sphericity,
            verticality=verticality,
            neighbor_counts=neighbor_counts,
            valid_mask=valid_mask,
        )

    r2 = float(radius) * float(radius)
    cap = int(max_nn)

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        diff_all = pts[None, :, :] - pts[start:end, None, :]
        d2_all = np.einsum("bij,bij->bi", diff_all, diff_all)

        for b_idx in range(end - start):
            i = start + b_idx
            d2_row = d2_all[b_idx]
            nbrs = np.flatnonzero(d2_row <= r2)
            if cap > 0 and nbrs.shape[0] > cap:
                order = np.argsort(d2_row[nbrs], kind="mergesort")[:cap]
                nbrs = nbrs[order]

            cnt = int(nbrs.shape[0])
            neighbor_counts[i] = cnt
            if cnt < 3:
                continue

            # Demean relative to query point p_i first for full precision at 1e6 UTM offsets
            rel = pts[nbrs] - pts[i]
            centered = rel - np.mean(rel, axis=0)
            cov = (centered.T @ centered) / float(cnt)

            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            e3, e2, e1 = float(evals[0]), float(evals[1]), float(evals[2])
            if e1 <= 1e-12:
                continue

            n_vec = evecs[:, 0].copy()
            norm_n = float(np.linalg.norm(n_vec))
            if norm_n <= 1e-12:
                continue
            n_vec /= norm_n

            # Orient normal deterministically with n_z >= 0 (tie-breaking on n_x, n_y)
            if n_vec[2] < -1e-15 or (
                abs(n_vec[2]) <= 1e-15
                and (n_vec[0] < -1e-15 or (abs(n_vec[0]) <= 1e-15 and n_vec[1] < 0.0))
            ):
                n_vec = -n_vec

            normals[i] = n_vec
            linearity[i] = (e1 - e2) / e1
            planarity[i] = (e2 - e3) / e1
            sphericity[i] = e3 / e1
            verticality[i] = 1.0 - min(1.0, abs(float(n_vec[2])))
            valid_mask[i] = 1

    return NumpyGeometricFeaturesResult(
        normals=normals,
        linearity=linearity,
        planarity=planarity,
        sphericity=sphericity,
        verticality=verticality,
        neighbor_counts=neighbor_counts,
        valid_mask=valid_mask,
    )


# ------------------------------------------------------------------------------
# Operator 3a: Cloth Simulation Filtering (CSF, Zhang et al., 2016) (NumPy Reference)
# ------------------------------------------------------------------------------
def _relax_pair_arrays(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    mov_a: np.ndarray,
    mov_b: np.ndarray,
) -> None:
    """In-place CSF 1-hop spring constraint relaxation for disjoint particle pairs."""
    diff = pos_b - pos_a
    both = mov_a & mov_b
    only_a = mov_a & (~mov_b)
    only_b = (~mov_a) & mov_b

    pos_a[both] += 0.5 * diff[both]
    pos_b[both] -= 0.5 * diff[both]
    pos_a[only_a] += 0.875 * diff[only_a]
    pos_b[only_b] -= 0.875 * diff[only_b]


def csf_ground_filter_numpy(
    points: ArrayLike,
    cloth_resolution: float = 1.0,
    class_threshold: float = 0.5,
    rigidness: int = 2,
    max_iterations: int = 500,
    time_step: float = 0.65,
    convergence_threshold: float = 1e-4,
    slope_smooth: bool = True,
) -> NumpyCSFResult:
    """Pure NumPy Cloth Simulation Filtering (CSF) ground / off-ground separator."""
    pts = _validate_points(points, "points")
    if not math.isfinite(cloth_resolution) or cloth_resolution <= 0.0:
        raise ValueError(f"`cloth_resolution` must be > 0, got {cloth_resolution}.")
    if not math.isfinite(class_threshold) or class_threshold < 0.0:
        raise ValueError(f"`class_threshold` must be >= 0, got {class_threshold}.")
    if int(rigidness) < 1:
        raise ValueError(f"`rigidness` must be >= 1, got {rigidness}.")
    if int(max_iterations) < 1:
        raise ValueError(f"`max_iterations` must be >= 1, got {max_iterations}.")
    if not math.isfinite(time_step) or time_step <= 0.0:
        raise ValueError(f"`time_step` must be > 0, got {time_step}.")

    n_pts = pts.shape[0]
    if n_pts == 0:
        return NumpyCSFResult(
            ground_indices=np.empty((0,), dtype=np.int64),
            non_ground_indices=np.empty((0,), dtype=np.int64),
            ground_mask=np.empty((0,), dtype=np.uint8),
            cloth_heights=np.empty((0,), dtype=np.float64),
            cloth_grid=np.empty((0, 0), dtype=np.float64),
            cloth_x_origin=0.0,
            cloth_y_origin=0.0,
            cloth_resolution=float(cloth_resolution),
            iterations_run=0,
        )

    res = float(cloth_resolution)
    min_xy = pts[:, :2].min(axis=0)
    max_xy = pts[:, :2].max(axis=0)
    x_origin = float(min_xy[0]) - res
    y_origin = float(min_xy[1]) - res

    cols = max(3, int(math.floor((float(max_xy[0]) + res - x_origin) / res)) + 1)
    rows = max(3, int(math.floor((float(max_xy[1]) + res - y_origin) / res)) + 1)
    if rows * cols > 50_000_000:
        raise ValueError(f"CSF cloth grid ({rows}x{cols}) exceeds safety limit.")

    z_inv = -pts[:, 2]
    c_idx = np.clip(np.rint((pts[:, 0] - x_origin) / res).astype(np.int64), 0, cols - 1)
    r_idx = np.clip(np.rint((pts[:, 1] - y_origin) / res).astype(np.int64), 0, rows - 1)

    terrain_inv_z = np.full((rows, cols), -np.inf, dtype=np.float64)
    np.maximum.at(terrain_inv_z, (r_idx, c_idx), z_inv)

    # Wavefront propagation to fill empty cloth Voronoi cells from nearest neighbors
    while not np.all(np.isfinite(terrain_inv_z)):
        padded = np.pad(terrain_inv_z, 1, mode="constant", constant_values=-np.inf)
        nbr_max = np.maximum.reduce([
            padded[0:-2, 1:-1],
            padded[2:, 1:-1],
            padded[1:-1, 0:-2],
            padded[1:-1, 2:],
            padded[0:-2, 0:-2],
            padded[0:-2, 2:],
            padded[2:, 0:-2],
            padded[2:, 2:],
        ])
        empty = ~np.isfinite(terrain_inv_z)
        terrain_inv_z[empty] = nbr_max[empty]

    init_h = float(np.max(terrain_inv_z)) + 0.05
    pos = np.full((rows, cols), init_h, dtype=np.float64)
    prev_pos = pos.copy()
    movable = np.ones((rows, cols), dtype=bool)

    g_step = float(time_step) * float(time_step) * 0.2
    rig = min(max(int(rigidness), 1), 3)
    iterations_run = 0

    for it in range(int(max_iterations)):
        iterations_run = it + 1
        before = pos.copy()

        # Verlet gravity step on movable particles
        vel = pos - prev_pos
        prev_pos[movable] = pos[movable]
        pos[movable] = pos[movable] + vel[movable] - g_step

        # Terrain collision clamp
        hit = pos <= terrain_inv_z
        if np.any(hit):
            pos[hit] = terrain_inv_z[hit]
            prev_pos[hit] = terrain_inv_z[hit]
            movable[hit] = False

        # Red-Black internal spring constraints
        for _ in range(rig):
            _relax_pair_arrays(
                pos[:, 0 : cols - 1 : 2],
                pos[:, 1:cols:2],
                movable[:, 0 : cols - 1 : 2],
                movable[:, 1:cols:2],
            )
            if cols > 2:
                _relax_pair_arrays(
                    pos[:, 1 : cols - 1 : 2],
                    pos[:, 2:cols:2],
                    movable[:, 1 : cols - 1 : 2],
                    movable[:, 2:cols:2],
                )
            _relax_pair_arrays(
                pos[0 : rows - 1 : 2, :],
                pos[1:rows:2, :],
                movable[0 : rows - 1 : 2, :],
                movable[1:rows:2, :],
            )
            if rows > 2:
                _relax_pair_arrays(
                    pos[1 : rows - 1 : 2, :],
                    pos[2:rows:2, :],
                    movable[1 : rows - 1 : 2, :],
                    movable[2:rows:2, :],
                )

            hit = pos <= terrain_inv_z
            if np.any(hit):
                pos[hit] = terrain_inv_z[hit]
                prev_pos[hit] = terrain_inv_z[hit]
                movable[hit] = False

        if not np.any(movable):
            break
        max_disp = float(np.max(np.abs(pos[movable] - before[movable])))
        if it >= 5 and max_disp < float(convergence_threshold):
            break

    if slope_smooth and np.any(movable):
        for _ in range(8):
            padded = np.pad(pos, 1, mode="edge")
            avg4 = 0.25 * (
                padded[0:-2, 1:-1]
                + padded[2:, 1:-1]
                + padded[1:-1, 0:-2]
                + padded[1:-1, 2:]
            )
            pos[movable] = np.maximum(terrain_inv_z[movable], 0.5 * (pos[movable] + avg4[movable]))

    cloth_grid = np.ascontiguousarray(-pos, dtype=np.float64)

    # Bilinear interpolation at (x, y)
    u = np.clip((pts[:, 0] - x_origin) / res, 0.0, float(cols - 1) - 1e-12)
    v = np.clip((pts[:, 1] - y_origin) / res, 0.0, float(rows - 1) - 1e-12)
    c0 = np.floor(u).astype(np.int64)
    r0 = np.floor(v).astype(np.int64)
    c1 = np.minimum(c0 + 1, cols - 1)
    r1 = np.minimum(r0 + 1, rows - 1)
    du = u - c0.astype(np.float64)
    dv = v - r0.astype(np.float64)

    z00 = cloth_grid[r0, c0]
    z01 = cloth_grid[r0, c1]
    z10 = cloth_grid[r1, c0]
    z11 = cloth_grid[r1, c1]
    cloth_heights = (
        (1.0 - dv) * ((1.0 - du) * z00 + du * z01)
        + dv * ((1.0 - du) * z10 + du * z11)
    )

    ground_mask = (np.abs(pts[:, 2] - cloth_heights) <= float(class_threshold)).astype(np.uint8)
    ground_indices = np.flatnonzero(ground_mask).astype(np.int64)
    non_ground_indices = np.flatnonzero(ground_mask == 0).astype(np.int64)

    return NumpyCSFResult(
        ground_indices=ground_indices,
        non_ground_indices=non_ground_indices,
        ground_mask=ground_mask,
        cloth_heights=cloth_heights,
        cloth_grid=cloth_grid,
        cloth_x_origin=x_origin,
        cloth_y_origin=y_origin,
        cloth_resolution=res,
        iterations_run=iterations_run,
    )


# ------------------------------------------------------------------------------
# Operator 3b: Inverse Distance Weighting (IDW) DEM Builder (NumPy Reference)
# ------------------------------------------------------------------------------
def build_idw_dem_numpy(
    ground_points: ArrayLike,
    resolution: float = 0.5,
    power: float = 2.0,
    search_radius: float = 1.5,
    min_neighbors: int = 1,
    nodata_value: float = float("nan"),
) -> NumpyDEMResult:
    """Pure NumPy 2D bucket-indexed Inverse Distance Weighting (IDW) DEM generator."""
    pts = _validate_points(ground_points, "ground_points")
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"`resolution` must be > 0, got {resolution}.")
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError(f"`power` must be > 0, got {power}.")
    if int(min_neighbors) < 1:
        raise ValueError(f"`min_neighbors` must be >= 1, got {min_neighbors}.")

    res = float(resolution)
    if pts.shape[0] == 0:
        return NumpyDEMResult(
            elevation=np.empty((0, 0), dtype=np.float64),
            valid_mask=np.empty((0, 0), dtype=np.uint8),
            x_coords=np.empty((0,), dtype=np.float64),
            y_coords=np.empty((0,), dtype=np.float64),
            x_origin=0.0,
            y_origin=0.0,
            resolution=res,
            rows=0,
            cols=0,
        )

    eff_radius = float(search_radius) if search_radius > 0.0 else 2.5 * res
    x_origin = float(pts[:, 0].min())
    y_origin = float(pts[:, 1].min())
    max_x = float(pts[:, 0].max())
    max_y = float(pts[:, 1].max())

    cols = int(math.floor((max_x - x_origin) / res)) + 1
    rows = int(math.floor((max_y - y_origin) / res)) + 1

    x_coords = x_origin + (np.arange(cols, dtype=np.float64) + 0.5) * res
    y_coords = y_origin + (np.arange(rows, dtype=np.float64) + 0.5) * res

    # Index ground points into 2D buckets of width `eff_radius` so every query cell
    # inspects strictly its 9 neighboring 2D buckets without O(N_cells * N_pts) RAM blowup
    inv_b = 1.0 / eff_radius
    bx_pts = np.floor((pts[:, 0] - x_origin) * inv_b).astype(np.int64)
    by_pts = np.floor((pts[:, 1] - y_origin) * inv_b).astype(np.int64)
    b_cols = int(bx_pts.max()) + 3
    b_rows = int(by_pts.max()) + 3
    # Shift by +1 so (-1, 0, +1) neighbor offsets never underflow
    b_keys = (by_pts + 1) * b_cols + (bx_pts + 1)
    order = np.argsort(b_keys, kind="mergesort")
    sorted_keys = b_keys[order]
    px = np.ascontiguousarray(pts[order, 0], dtype=np.float64)
    py = np.ascontiguousarray(pts[order, 1], dtype=np.float64)
    pz = np.ascontiguousarray(pts[order, 2], dtype=np.float64)

    n_buckets = b_rows * b_cols
    all_bucket_ids = np.arange(n_buckets, dtype=np.int64)
    b_starts = np.searchsorted(sorted_keys, all_bucket_ids, side="left")
    b_ends = np.searchsorted(sorted_keys, all_bucket_ids, side="right")

    elevation = np.full((rows, cols), float(nodata_value), dtype=np.float64)
    valid_mask = np.zeros((rows, cols), dtype=np.uint8)

    r2 = eff_radius * eff_radius
    half_p = 0.5 * float(power)
    min_nbrs = int(min_neighbors)

    cell_bx = np.floor((x_coords - x_origin) * inv_b).astype(np.int64) + 1
    cell_by = np.floor((y_coords - y_origin) * inv_b).astype(np.int64) + 1

    for r in range(rows):
        cy = y_coords[r]
        by0 = int(cell_by[r])
        for c in range(cols):
            cx = x_coords[c]
            bx0 = int(cell_bx[c])

            # Gather slices across 3x3 neighbor buckets; note adjacent bx buckets
            # in the same row are contiguous in `sorted_keys`!
            row_m1 = (by0 - 1) * b_cols
            row_0 = by0 * b_cols
            row_p1 = (by0 + 1) * b_cols

            s0, e0 = int(b_starts[row_m1 + bx0 - 1]), int(b_ends[row_m1 + bx0 + 1])
            s1, e1 = int(b_starts[row_0 + bx0 - 1]), int(b_ends[row_0 + bx0 + 1])
            s2, e2 = int(b_starts[row_p1 + bx0 - 1]), int(b_ends[row_p1 + bx0 + 1])

            total_cand = (e0 - s0) + (e1 - s1) + (e2 - s2)
            if total_cand < min_nbrs:
                continue

            if s0 == e0 and s2 == e2:
                cand_x, cand_y, cand_z = px[s1:e1], py[s1:e1], pz[s1:e1]
            else:
                cand_x = np.concatenate((px[s0:e0], px[s1:e1], px[s2:e2]))
                cand_y = np.concatenate((py[s0:e0], py[s1:e1], py[s2:e2]))
                cand_z = np.concatenate((pz[s0:e0], pz[s1:e1], pz[s2:e2]))

            dx = cand_x - cx
            dy = cand_y - cy
            d2 = dx * dx + dy * dy
            in_r = d2 <= r2
            cnt = int(np.count_nonzero(in_r))
            if cnt < min_nbrs:
                continue

            d2_in = d2[in_r]
            z_in = cand_z[in_r]
            exact = d2_in < 1e-18
            if np.any(exact):
                elevation[r, c] = float(np.mean(z_in[exact]))
            else:
                w = 1.0 / np.power(d2_in, half_p)
                elevation[r, c] = float(np.dot(w, z_in) / np.sum(w))
            valid_mask[r, c] = 1

    return NumpyDEMResult(
        elevation=elevation,
        valid_mask=valid_mask,
        x_coords=x_coords,
        y_coords=y_coords,
        x_origin=x_origin,
        y_origin=y_origin,
        resolution=res,
        rows=rows,
        cols=cols,
    )


def csf_filter_and_dem_numpy(
    points: ArrayLike,
    cloth_resolution: float = 1.0,
    class_threshold: float = 0.5,
    dem_resolution: float = 0.5,
    dem_power: float = 2.0,
    dem_search_radius: float = 1.5,
) -> NumpyCSFDEMResult:
    """End-to-end pure NumPy CSF ground separation followed by IDW DEM generation."""
    pts = _validate_points(points, "points")
    csf_res = csf_ground_filter_numpy(
        pts,
        cloth_resolution=cloth_resolution,
        class_threshold=class_threshold,
    )
    dem_res = build_idw_dem_numpy(
        pts[csf_res.ground_indices],
        resolution=dem_resolution,
        power=dem_power,
        search_radius=dem_search_radius,
    )
    return NumpyCSFDEMResult(csf=csf_res, dem=dem_res)


# ------------------------------------------------------------------------------
# Operator 4: se(3) Exponential Map & Point-to-Plane ICP (NumPy Reference)
# ------------------------------------------------------------------------------
def se3_exp_numpy(xi: ArrayLike) -> np.ndarray:
    """Pure NumPy Lie algebra se(3) exponential map `[w, v] -> (4, 4)` SE(3) matrix."""
    vec = np.asarray(xi, dtype=np.float64).reshape(-1)
    if vec.shape[0] != 6 or not np.all(np.isfinite(vec)):
        raise ValueError(f"`xi` must be a finite 6-element vector, got shape {vec.shape}.")

    w = vec[:3]
    v = vec[3:]
    theta2 = float(np.dot(w, w))
    theta = math.sqrt(theta2)

    W = np.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ],
        dtype=np.float64,
    )
    W2 = W @ W
    I3 = np.eye(3, dtype=np.float64)

    if theta < 1e-8:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
        c = (1.0 / 6.0) - theta2 / 120.0 + (theta2 * theta2) / 5040.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2
        c = (1.0 - a) / theta2

    R = I3 + a * W + b * W2
    V = I3 + b * W + c * W2

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0.0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def point_to_plane_icp_numpy(
    source: ArrayLike,
    target: ArrayLike,
    target_normals: ArrayLike,
    init_transform: Optional[ArrayLike] = None,
    max_iterations: int = 50,
    max_correspondence_dist: float = 1.0,
    damping: float = 1e-6,
    use_huber: bool = True,
    huber_delta: float = 0.1,
    trans_eps: float = 1e-7,
    rot_eps: float = 1e-7,
    *,
    chunk_size: int = 256,
) -> NumpyICPResult:
    """Pure NumPy damped Huber-IRLS Point-to-Plane ICP on SE(3)."""
    src = _validate_points(source, "source")
    tgt = _validate_points(target, "target")
    nrm_raw = _validate_points(target_normals, "target_normals")

    if tgt.shape[0] != nrm_raw.shape[0]:
        raise ValueError(
            f"`target` ({tgt.shape[0]}) and `target_normals` ({nrm_raw.shape[0]}) row mismatch."
        )
    if int(max_iterations) < 1:
        raise ValueError(f"`max_iterations` must be >= 1, got {max_iterations}.")
    if not math.isfinite(max_correspondence_dist) or max_correspondence_dist <= 0.0:
        raise ValueError(f"`max_correspondence_dist` must be > 0, got {max_correspondence_dist}.")
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError(f"`damping` must be >= 0, got {damping}.")
    if use_huber and (not math.isfinite(huber_delta) or huber_delta <= 0.0):
        raise ValueError(f"`huber_delta` must be > 0 when `use_huber=True`, got {huber_delta}.")

    if init_transform is None:
        T = np.eye(4, dtype=np.float64)
    else:
        T = np.asarray(init_transform, dtype=np.float64).copy()
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError("`init_transform` must be a finite (4, 4) matrix.")

    n_src = src.shape[0]
    if n_src == 0 or tgt.shape[0] == 0:
        return NumpyICPResult(
            transform=T,
            converged=False,
            iterations=0,
            final_rmse=0.0,
            fitness=0.0,
            inlier_count=0,
            rmse_history=[],
            step_norm_history=[],
        )

    nrm_norms = np.linalg.norm(nrm_raw, axis=1)
    valid_nrm = nrm_norms > 1e-6
    nrm = np.zeros_like(nrm_raw)
    nrm[valid_nrm] = nrm_raw[valid_nrm] / nrm_norms[valid_nrm, None]

    max_d2 = float(max_correspondence_dist) * float(max_correspondence_dist)
    I6 = np.eye(6, dtype=np.float64)
    rmse_history: list[float] = []
    step_norm_history: list[float] = []
    converged = False
    iterations = 0

    def _find_correspondences(src_transformed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nn_idx = np.empty((n_src,), dtype=np.int64)
        nn_d2 = np.empty((n_src,), dtype=np.float64)
        for start in range(0, n_src, chunk_size):
            end = min(start + chunk_size, n_src)
            diff = tgt[None, :, :] - src_transformed[start:end, None, :]
            d2 = np.einsum("bij,bij->bi", diff, diff)
            idx_chunk = np.argmin(d2, axis=1)
            nn_idx[start:end] = idx_chunk
            nn_d2[start:end] = d2[np.arange(end - start), idx_chunk]
        valid = (nn_d2 <= max_d2) & valid_nrm[nn_idx]
        return nn_idx, valid

    for it in range(int(max_iterations)):
        R = T[:3, :3]
        t = T[:3, 3]
        src_t = src @ R.T + t

        nn_idx, valid = _find_correspondences(src_t)
        inlier_count = int(np.count_nonzero(valid))
        if inlier_count < 6:
            break

        iterations = it + 1
        p_in = src_t[valid]
        q_in = tgt[nn_idx[valid]]
        n_in = nrm[nn_idx[valid]]

        residuals = np.einsum("ij,ij->i", n_in, p_in - q_in)
        rmse = float(math.sqrt(float(np.mean(residuals * residuals))))
        rmse_history.append(rmse)

        J = np.hstack([np.cross(p_in, n_in), n_in])
        if use_huber:
            abs_r = np.abs(residuals)
            weights = np.where(abs_r <= huber_delta, 1.0, float(huber_delta) / np.maximum(abs_r, 1e-15))
        else:
            weights = np.ones_like(residuals)

        inv_m = 1.0 / float(inlier_count)
        Jw = J * weights[:, None]
        H = (Jw.T @ J) * inv_m
        b = (J.T @ (weights * residuals)) * inv_m

        dx = np.linalg.solve(H + float(damping) * I6, -b)
        step_norm = float(np.linalg.norm(dx))
        step_norm_history.append(step_norm)

        T = se3_exp_numpy(dx) @ T
        T[:3, :3] = _project_so3(T[:3, :3])

        rot_step = float(np.linalg.norm(dx[:3]))
        trans_step = float(np.linalg.norm(dx[3:]))
        if rot_step <= float(rot_eps) and trans_step <= float(trans_eps):
            converged = True
            break

    # Evaluate final pose inlier statistics
    src_final = src @ T[:3, :3].T + T[:3, 3]
    nn_idx_f, valid_f = _find_correspondences(src_final)
    final_inliers = int(np.count_nonzero(valid_f))
    if final_inliers > 0:
        res_f = np.einsum(
            "ij,ij->i",
            nrm[nn_idx_f[valid_f]],
            src_final[valid_f] - tgt[nn_idx_f[valid_f]],
        )
        final_rmse = float(math.sqrt(float(np.mean(res_f * res_f))))
    else:
        final_rmse = 0.0
    fitness = float(final_inliers) / float(n_src)

    return NumpyICPResult(
        transform=np.ascontiguousarray(T, dtype=np.float64),
        converged=converged,
        iterations=iterations,
        final_rmse=final_rmse,
        fitness=fitness,
        inlier_count=final_inliers,
        rmse_history=rmse_history,
        step_norm_history=step_norm_history,
    )


__all__ = [
    "NumpyVoxelDownsampleResult",
    "NumpySORResult",
    "NumpyGeometricFeaturesResult",
    "NumpyCSFResult",
    "NumpyDEMResult",
    "NumpyCSFDEMResult",
    "NumpyICPResult",
    "voxel_downsample_numpy",
    "sor_numpy",
    "geometric_features_numpy",
    "csf_ground_filter_numpy",
    "build_idw_dem_numpy",
    "csf_filter_and_dem_numpy",
    "se3_exp_numpy",
    "point_to_plane_icp_numpy",
]
