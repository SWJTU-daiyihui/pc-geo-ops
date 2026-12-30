"""High-performance C++17 / OpenMP / Eigen 3D point cloud geometry operators.

Provides zero-copy NumPy bindings for:
  1. Collision-free 64-bit spatial voxel hashing downsampling (`voxel_downsample`)
  2. Flattened 3D CSR Statistical Outlier Removal (`statistical_outlier_removal`)
     and local PCA geometric descriptors & surface normals (`compute_geometric_features`)
  3. Cloth Simulation Ground Filtering (`csf_ground_filter`) and IDW DEM generation
     (`build_idw_dem`, `csf_filter_and_dem`)
  4. Damped Huber-IRLS Point-to-Plane ICP on SE(3) (`se3_exp`, `point_to_plane_icp`)
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from numpy.typing import ArrayLike

from . import _pc_geo_ops
from . import numpy_baseline
from ._pc_geo_ops import (
    CSFDEMResult,
    CSFParams,
    CSFResult,
    DEMParams,
    DEMResult,
    GeometricFeaturesResult,
    ICPParams,
    ICPResult,
    SORResult,
    VOXEL_AXIS_BITS,
    VOXEL_AXIS_MASK,
    VOXEL_MAX_SPAN,
    VoxelDownsampleResult,
    _points_data_address,
    _points_data_address_noconvert,
    has_openmp,
    max_threads,
    pack_voxel_key_64,
    resolve_num_threads,
    unpack_voxel_key_64,
)

__version__ = "0.1.0"


def is_zero_copy_compatible(arr: object) -> bool:
    """Return True if `arr` maps zero-copy to `Eigen::Ref<const MatrixX3dRM>`.

    True zero-copy requires a 2D `np.ndarray` of shape `(N, 3)`, `dtype == np.float64`,
    and C-contiguous row-major strides `(24, 8)`.
    """
    if not isinstance(arr, np.ndarray):
        return False
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.dtype != np.float64:
        return False
    if not arr.flags["C_CONTIGUOUS"]:
        return False
    return arr.strides == (24, 8)


def _as_points_f64(points: ArrayLike, name: str = "points") -> np.ndarray:
    """Pass C-contiguous float64 (N, 3) arrays through untouched; convert otherwise."""
    if is_zero_copy_compatible(points):
        return points  # type: ignore[return-value]
    arr = np.asarray(points)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"`{name}` must have shape (N, 3), got {arr.shape}.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_vec_f64(values: ArrayLike, name: str = "values") -> np.ndarray:
    """Pass C-contiguous float64 1D arrays through untouched; convert otherwise."""
    if (
        isinstance(values, np.ndarray)
        and values.ndim == 1
        and values.dtype == np.float64
        and values.flags["C_CONTIGUOUS"]
        and values.strides == (8,)
    ):
        return values
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"`{name}` must be a 1D array of shape (N,), got {arr.shape}.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def voxel_downsample(
    points: ArrayLike,
    voxel_size: float,
    intensities: Optional[ArrayLike] = None,
    *,
    num_threads: int = 0,
) -> VoxelDownsampleResult:
    """Downsample an (N, 3) point cloud via deterministic 64-bit spatial voxel hashing.

    Args:
        points: `(N, 3)` point coordinates (passed zero-copy when C-contiguous float64).
        voxel_size: Cubic voxel edge length in meters (`> 0`).
        intensities: Optional `(N,)` per-point scalar intensities to average per voxel.
        num_threads: OpenMP thread count (`<= 0` uses all available threads).

    Returns:
        `VoxelDownsampleResult` with `points`, `intensities`, `voxel_coords`, `counts`,
        and `raw_to_voxel` inverse mapping in `[0, M - 1]`.
    """
    pts = _as_points_f64(points, "points")
    if intensities is None:
        return _pc_geo_ops.voxel_downsample(pts, float(voxel_size), None, int(num_threads))
    inten = _as_vec_f64(intensities, "intensities")
    return _pc_geo_ops.voxel_downsample(pts, float(voxel_size), inten, int(num_threads))


def statistical_outlier_removal(
    points: ArrayLike,
    k_neighbors: int = 20,
    std_multiplier: float = 2.0,
    *,
    num_threads: int = 0,
) -> SORResult:
    """Filter sparse noise outliers using OpenMP flattened-CSR exact k-NN search."""
    pts = _as_points_f64(points, "points")
    return _pc_geo_ops.statistical_outlier_removal(
        pts,
        int(k_neighbors),
        float(std_multiplier),
        int(num_threads),
    )


def compute_geometric_features(
    points: ArrayLike,
    radius: float,
    max_nn: int = 0,
    *,
    num_threads: int = 0,
) -> GeometricFeaturesResult:
    """Estimate oriented surface normals and PCA eigenvalue descriptors within `radius`."""
    pts = _as_points_f64(points, "points")
    return _pc_geo_ops.compute_geometric_features(
        pts,
        float(radius),
        int(max_nn),
        int(num_threads),
    )


def _resolve_csf_params(
    params: Optional[CSFParams],
    *,
    cloth_resolution: Optional[float] = None,
    class_threshold: Optional[float] = None,
    rigidness: Optional[int] = None,
    max_iterations: Optional[int] = None,
    time_step: Optional[float] = None,
    convergence_threshold: Optional[float] = None,
    slope_smooth: Optional[bool] = None,
    num_threads: Optional[int] = None,
) -> CSFParams:
    cfg = CSFParams() if params is None else CSFParams(
        cloth_resolution=params.cloth_resolution,
        class_threshold=params.class_threshold,
        rigidness=params.rigidness,
        max_iterations=params.max_iterations,
        time_step=params.time_step,
        convergence_threshold=params.convergence_threshold,
        slope_smooth=params.slope_smooth,
        num_threads=params.num_threads,
    )
    if cloth_resolution is not None:
        cfg.cloth_resolution = float(cloth_resolution)
    if class_threshold is not None:
        cfg.class_threshold = float(class_threshold)
    if rigidness is not None:
        cfg.rigidness = int(rigidness)
    if max_iterations is not None:
        cfg.max_iterations = int(max_iterations)
    if time_step is not None:
        cfg.time_step = float(time_step)
    if convergence_threshold is not None:
        cfg.convergence_threshold = float(convergence_threshold)
    if slope_smooth is not None:
        cfg.slope_smooth = bool(slope_smooth)
    if num_threads is not None:
        cfg.num_threads = int(num_threads)
    return cfg


def _resolve_dem_params(
    params: Optional[DEMParams],
    *,
    resolution: Optional[float] = None,
    power: Optional[float] = None,
    search_radius: Optional[float] = None,
    min_neighbors: Optional[int] = None,
    nodata_value: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> DEMParams:
    cfg = DEMParams() if params is None else DEMParams(
        resolution=params.resolution,
        power=params.power,
        search_radius=params.search_radius,
        min_neighbors=params.min_neighbors,
        nodata_value=params.nodata_value,
        num_threads=params.num_threads,
    )
    if resolution is not None:
        cfg.resolution = float(resolution)
    if power is not None:
        cfg.power = float(power)
    if search_radius is not None:
        cfg.search_radius = float(search_radius)
    if min_neighbors is not None:
        cfg.min_neighbors = int(min_neighbors)
    if nodata_value is not None:
        cfg.nodata_value = float(nodata_value)
    if num_threads is not None:
        cfg.num_threads = int(num_threads)
    return cfg


def csf_ground_filter(
    points: ArrayLike,
    params: Optional[CSFParams] = None,
    *,
    cloth_resolution: Optional[float] = None,
    class_threshold: Optional[float] = None,
    rigidness: Optional[int] = None,
    max_iterations: Optional[int] = None,
    time_step: Optional[float] = None,
    convergence_threshold: Optional[float] = None,
    slope_smooth: Optional[bool] = None,
    num_threads: Optional[int] = None,
) -> CSFResult:
    """Separate ground and off-ground LiDAR points via Cloth Simulation Filtering (CSF)."""
    pts = _as_points_f64(points, "points")
    cfg = _resolve_csf_params(
        params,
        cloth_resolution=cloth_resolution,
        class_threshold=class_threshold,
        rigidness=rigidness,
        max_iterations=max_iterations,
        time_step=time_step,
        convergence_threshold=convergence_threshold,
        slope_smooth=slope_smooth,
        num_threads=num_threads,
    )
    return _pc_geo_ops.csf_ground_filter(pts, cfg)


def build_idw_dem(
    ground_points: ArrayLike,
    params: Optional[DEMParams] = None,
    *,
    resolution: Optional[float] = None,
    power: Optional[float] = None,
    search_radius: Optional[float] = None,
    min_neighbors: Optional[int] = None,
    nodata_value: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> DEMResult:
    """Interpolate a regular-grid Digital Elevation Model (DEM) via 2D spatial-grid IDW."""
    pts = _as_points_f64(ground_points, "ground_points")
    cfg = _resolve_dem_params(
        params,
        resolution=resolution,
        power=power,
        search_radius=search_radius,
        min_neighbors=min_neighbors,
        nodata_value=nodata_value,
        num_threads=num_threads,
    )
    return _pc_geo_ops.build_idw_dem(pts, cfg)


def csf_filter_and_dem(
    points: ArrayLike,
    csf_params: Optional[CSFParams] = None,
    dem_params: Optional[DEMParams] = None,
    *,
    cloth_resolution: Optional[float] = None,
    class_threshold: Optional[float] = None,
    rigidness: Optional[int] = None,
    dem_resolution: Optional[float] = None,
    dem_power: Optional[float] = None,
    dem_search_radius: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> CSFDEMResult:
    """Run CSF ground separation followed immediately by IDW regular-grid DEM generation."""
    pts = _as_points_f64(points, "points")
    csf_cfg = _resolve_csf_params(
        csf_params,
        cloth_resolution=cloth_resolution,
        class_threshold=class_threshold,
        rigidness=rigidness,
        num_threads=num_threads,
    )
    dem_cfg = _resolve_dem_params(
        dem_params,
        resolution=dem_resolution,
        power=dem_power,
        search_radius=dem_search_radius,
        num_threads=num_threads,
    )
    return _pc_geo_ops.csf_filter_and_dem(pts, csf_cfg, dem_cfg)


def se3_exp(xi: ArrayLike) -> np.ndarray:
    """Map a 6D twist `[wx, wy, wz, vx, vy, vz]` in se(3) to a `(4, 4)` SE(3) matrix."""
    arr = np.asarray(xi, dtype=np.float64)
    if arr.shape == (6, 1):
        arr = arr.reshape(6)
    if arr.shape != (6,):
        raise ValueError(f"`xi` must have shape (6,), got {arr.shape}.")
    return _pc_geo_ops.se3_exp(np.ascontiguousarray(arr, dtype=np.float64))


def point_to_plane_icp(
    source: ArrayLike,
    target: ArrayLike,
    target_normals: ArrayLike,
    init_transform: Optional[ArrayLike] = None,
    params: Optional[ICPParams] = None,
    *,
    max_iterations: Optional[int] = None,
    max_correspondence_dist: Optional[float] = None,
    damping: Optional[float] = None,
    use_huber: Optional[bool] = None,
    huber_delta: Optional[float] = None,
    trans_eps: Optional[float] = None,
    rot_eps: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> ICPResult:
    """Align `source` to `target` via OpenMP damped Huber-IRLS Point-to-Plane ICP."""
    src = _as_points_f64(source, "source")
    tgt = _as_points_f64(target, "target")
    nrm = _as_points_f64(target_normals, "target_normals")

    if init_transform is None:
        init_T = np.eye(4, dtype=np.float64)
    else:
        init_T = np.asarray(init_transform, dtype=np.float64)
        if init_T.shape != (4, 4):
            raise ValueError(f"`init_transform` must have shape (4, 4), got {init_T.shape}.")
        init_T = np.ascontiguousarray(init_T, dtype=np.float64)

    cfg = ICPParams() if params is None else ICPParams(
        max_iterations=params.max_iterations,
        max_correspondence_dist=params.max_correspondence_dist,
        damping=params.damping,
        use_huber=params.use_huber,
        huber_delta=params.huber_delta,
        trans_eps=params.trans_eps,
        rot_eps=params.rot_eps,
        num_threads=params.num_threads,
    )
    if max_iterations is not None:
        cfg.max_iterations = int(max_iterations)
    if max_correspondence_dist is not None:
        cfg.max_correspondence_dist = float(max_correspondence_dist)
    if damping is not None:
        cfg.damping = float(damping)
    if use_huber is not None:
        cfg.use_huber = bool(use_huber)
    if huber_delta is not None:
        cfg.huber_delta = float(huber_delta)
    if trans_eps is not None:
        cfg.trans_eps = float(trans_eps)
    if rot_eps is not None:
        cfg.rot_eps = float(rot_eps)
    if num_threads is not None:
        cfg.num_threads = int(num_threads)

    return _pc_geo_ops.point_to_plane_icp(src, tgt, nrm, init_T, cfg)


__all__ = [
    "__version__",
    "VOXEL_AXIS_BITS",
    "VOXEL_MAX_SPAN",
    "VOXEL_AXIS_MASK",
    "has_openmp",
    "max_threads",
    "resolve_num_threads",
    "is_zero_copy_compatible",
    "pack_voxel_key_64",
    "unpack_voxel_key_64",
    "VoxelDownsampleResult",
    "SORResult",
    "GeometricFeaturesResult",
    "CSFParams",
    "CSFResult",
    "DEMParams",
    "DEMResult",
    "CSFDEMResult",
    "ICPParams",
    "ICPResult",
    "voxel_downsample",
    "statistical_outlier_removal",
    "compute_geometric_features",
    "csf_ground_filter",
    "build_idw_dem",
    "csf_filter_and_dem",
    "se3_exp",
    "point_to_plane_icp",
    "numpy_baseline",
]
