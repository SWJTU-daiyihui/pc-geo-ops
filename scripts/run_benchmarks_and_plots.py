#!/usr/bin/env python3
"""Colab 1M–5M Point Benchmark Harness, Accuracy Audit & 300 DPI Figure Generator.

Benchmarks `pc_geo_ops` (C++17, 1-Thread and OpenMP Multi-Thread) against Pure Python /
NumPy and Open3D across 1,000,000 and 5,000,000 synthetic 3D LiDAR points representing
a 400 m curved mountain-railway corridor, audits numerical & geometric invariants,
measures uncontaminated subprocess physical peak RSS (`ru_maxrss`) deltas, and renders
a 300 DPI 2x2 publication-grade showcase figure.

Usage (on Linux / Google Colab after `pip install . && pip install open3d scipy matplotlib`):
    python scripts/run_benchmarks_and_plots.py \
        --out-json benchmarks/colab_5m_benchmark.json \
        --out-fig assets/pc_geo_ops_benchmarks.png
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

import numpy as np

try:
    import resource as _posix_resource
except ImportError:  # pragma: no cover - Windows fallback
    _posix_resource = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_PKG_ROOT = REPO_ROOT / "python"
if str(PYTHON_PKG_ROOT) not in sys.path:
    sys.path.append(str(PYTHON_PKG_ROOT))


def _load_numpy_baseline() -> Any:
    """Load `numpy_baseline.py` standalone without forcing `_pc_geo_ops` C++ extension load."""
    nb_file = PYTHON_PKG_ROOT / "pc_geo_ops" / "numpy_baseline.py"
    if nb_file.is_file():
        import importlib.util

        mod_name = "_pc_geo_ops_numpy_baseline_standalone"
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, nb_file)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod
    from pc_geo_ops import numpy_baseline as _nb

    return _nb


# ==============================================================================
# Constants & Operator Definitions
# ==============================================================================
OPERATORS: tuple[tuple[str, str], ...] = (
    ("voxel_downsample", "Voxel Hash\n(0.20 m)"),
    ("statistical_outlier_removal", "SOR Filter\n(k = 20)"),
    ("compute_geometric_features", "Normals +\nEigen-PCA"),
    ("csf_filter_and_dem", "CSF Filter +\nIDW DEM"),
    ("point_to_plane_icp", "Huber se(3)\nPt2Plane ICP"),
)

BACKENDS: tuple[tuple[str, str], ...] = (
    ("pure_numpy", "Pure Python / NumPy"),
    ("open3d", "Open3D (C++)"),
    ("pc_geo_ops_1t", "pc_geo_ops (C++17, 1T)"),
    ("pc_geo_ops_mt", "pc_geo_ops (C++17, OpenMP MT)"),
)

OPEN3D_UNSUPPORTED_CSF = "N/A (unsupported natively in Open3D)"

# Building specifications along the 400 m corridor: (x_center, u_offset, len_x, len_u, wall_h)
BUILDING_SPECS: tuple[tuple[float, float, float, float, float], ...] = (
    (-155.0, -21.5, 13.0, 8.5, 6.8),
    (-95.0, 20.5, 15.0, 9.0, 8.2),
    (-32.0, -22.0, 12.5, 8.0, 6.0),
    (34.0, 21.0, 15.5, 9.5, 8.8),
    (104.0, -20.5, 13.5, 8.5, 7.4),
    (160.0, 21.5, 12.5, 8.0, 6.4),
)

# Semantic class IDs in synthetic mountain-railway corridor
CLASS_GROUND = 0
CLASS_RAIL = 1
CLASS_CATENARY_MAST = 2
CLASS_BUILDING = 3
CLASS_TREE = 4
CLASS_OUTLIER = 5


# ==============================================================================
# Process Memory & Hardware Provenance Introspection
# ==============================================================================
def _get_ru_maxrss_mb() -> float:
    """Return lifetime peak physical RSS (`ru_maxrss`) of the current process in MiB."""
    if _posix_resource is not None:
        ru = _posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss
        # Linux reports ru_maxrss in KiB; macOS/Darwin reports bytes.
        if sys.platform == "darwin":
            return float(ru) / (1024.0 * 1024.0)
        return float(ru) / 1024.0

    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def _get_current_vmrss_mb() -> float:
    """Return current resident set size (`VmRSS`) in MiB on Linux (fallback to maxrss)."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
        except OSError:
            pass
    return _get_ru_maxrss_mb()


def _get_vmhwm_mb() -> float:
    """Return true per-execve physical RSS high-water mark (`VmHWM`) in MiB on Linux.

    Unlike `getrusage(RUSAGE_SELF).ru_maxrss` (which inherits parent `signal->maxrss`
    across `fork+exec` on Linux), `/proc/self/status` `VmHWM` reads `mm->hiwater_rss`,
    which is reset strictly on `execve` and reflects only this child process.
    """
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
        except OSError:
            pass
    return _get_ru_maxrss_mb()


def _detect_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "model name" in line or "Hardware" in line:
                    _, val = line.split(":", 1)
                    val_s = val.strip()
                    if val_s:
                        return val_s
        except OSError:
            pass
    try:
        proc = subprocess.run(
            ["lscpu"], capture_output=True, text=True, timeout=3, check=False
        )
        for line in proc.stdout.splitlines():
            if line.lower().startswith("model name:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine() or "unknown_cpu"


def _detect_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
        except (OSError, ValueError, IndexError):
            pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024.0 ** 3), 2)
        except (OSError, ValueError):
            pass
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(float(stat.ullTotalPhys) / (1024.0 ** 3), 2)
    return 0.0


def _detect_gcc_version() -> str:
    for compiler in ("g++", "gcc", "c++"):
        try:
            proc = subprocess.run(
                [compiler, "--version"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            continue
    return "unavailable"


def collect_provenance(self_test: bool = False) -> dict[str, Any]:
    """Capture complete hardware, OS, compiler, and library provenance."""
    omp_threads = 1
    has_omp = False
    pkg_ver = "0.1.0"
    if not self_test:
        import pc_geo_ops

        omp_threads = int(pc_geo_ops.max_threads())
        has_omp = bool(pc_geo_ops.has_openmp())
        pkg_ver = str(getattr(pc_geo_ops, "__version__", "0.1.0"))
    else:
        omp_threads = os.cpu_count() or 1

    try:
        import open3d as o3d

        o3d_ver = str(o3d.__version__)
    except ImportError:
        o3d_ver = "not_installed"

    try:
        import scipy

        scipy_ver = str(scipy.__version__)
    except ImportError:
        scipy_ver = "not_installed"

    import matplotlib

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os_platform": platform.platform(),
        "sys_platform": sys.platform,
        "cpu_model": _detect_cpu_model(),
        "logical_cpus": int(os.cpu_count() or 1),
        "omp_max_threads": omp_threads,
        "pc_geo_ops_has_openmp": has_omp,
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS", "unset"),
        "ram_gb": _detect_ram_gb(),
        "gcc_version": _detect_gcc_version(),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": scipy_ver,
        "open3d_version": o3d_ver,
        "matplotlib_version": str(matplotlib.__version__),
        "pc_geo_ops_version": pkg_ver,
        "self_test_mode": bool(self_test),
    }


# ==============================================================================
# Analytical 400 m Curved Mountain-Railway Corridor Dataset Synthesis (seed=2026)
# ==============================================================================
def corridor_center_y(x: np.ndarray | float) -> np.ndarray | float:
    """Horizontal curved centerline Y(x) across x in [-200, 200] m."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = 15.0 * np.sin(x_arr / 125.0) + 0.00018 * (x_arr * x_arr - 13333.0)
    return float(out) if np.ndim(x) == 0 else out


def trackbed_z(x: np.ndarray | float) -> np.ndarray | float:
    """Longitudinal 1.5% mountain grade + gentle vertical wave along trackbed."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = 120.0 + 0.015 * x_arr + 1.25 * np.sin(x_arr / 90.0)
    return float(out) if np.ndim(x) == 0 else out


def analytical_ground_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact C1-smooth analytical elevation of embankment subgrade + mountain terrain."""
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    u = y_a - corridor_center_y(x_a)
    zt = trackbed_z(x_a)
    z_plat = zt - 0.06 * np.clip(u / 5.6, -1.5, 1.5) ** 2
    z_nat = (
        zt
        - 2.25
        + 0.052 * u
        + 1.65 * np.sin(x_a / 54.0) * np.cos(u / 16.5)
        + 0.80 * np.sin((x_a + 1.8 * u) / 30.0)
    )
    t = np.clip((np.abs(u) - 5.6) / (11.0 - 5.6), 0.0, 1.0)
    blend = t * t * (3.0 - 2.0 * t)
    return (1.0 - blend) * z_plat + blend * z_nat


def analytical_ground_normals(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Finite-difference unit upward surface normals on analytical terrain."""
    eps = 1e-3
    dz_dx = (analytical_ground_z(x + eps, y) - analytical_ground_z(x - eps, y)) / (2.0 * eps)
    dz_dy = (analytical_ground_z(x, y + eps) - analytical_ground_z(x, y - eps)) / (2.0 * eps)
    n = np.column_stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)])
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    return np.ascontiguousarray(n / np.maximum(norms, 1e-12), dtype=np.float64)


def synthesize_railway_corridor(
    n_points: int,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Synthesize a realistic 400 m curved mountain-railway LiDAR corridor cloud.

    Components:
      0. Undulating mountain terrain + embankment slopes (68.0%, occluded under buildings)
      1. Double-track 4 steel rail profiles (1.0%)
      2. Overhead contact & catenary wires + droppers + H-beam traction masts (4.5%)
      3. Trackside buildings / relay houses with pitched roofs & vertical walls (9.5%)
      4. Multi-crown mountain tree clusters (volumetric crowns + trunks, 15.5%)
      5. Aerial multipath & 3D sensor noise outliers (1.5%)
    """
    rng = np.random.default_rng(seed)
    # Draw fixed tree cluster centers first from a dedicated sub-generator so 1M and 5M
    # share identical macro-geometry across scales!
    geo_rng = np.random.default_rng(seed + 77)
    n_tree_clusters = 44
    tree_cx = geo_rng.uniform(-188.0, 188.0, n_tree_clusters)
    tree_cu = geo_rng.choice(np.array([-1.0, 1.0]), size=n_tree_clusters) * geo_rng.uniform(
        13.5, 38.0, n_tree_clusters
    )
    # Keep tree centers clear of building footprints
    for idx in range(n_tree_clusters):
        for bx, bu, lx, lu, _ in BUILDING_SPECS:
            if abs(tree_cx[idx] - bx) < (lx * 0.5 + 4.0) and abs(tree_cu[idx] - bu) < (
                lu * 0.5 + 4.0
            ):
                tree_cu[idx] = -tree_cu[idx]
    tree_rad_max = geo_rng.uniform(2.6, 4.4, n_tree_clusters)
    tree_h_top = geo_rng.uniform(7.5, 13.5, n_tree_clusters)

    n_ground = int(round(0.680 * n_points))
    n_rails = int(round(0.010 * n_points))
    n_wires = int(round(0.045 * n_points))
    n_bldgs = int(round(0.095 * n_points))
    n_trees = int(round(0.155 * n_points))
    n_outliers = max(0, n_points - (n_ground + n_rails + n_wires + n_bldgs + n_trees))

    # 0. Terrain & embankment ground (with realistic LiDAR occlusion under solid roofs)
    xg_parts: list[np.ndarray] = []
    ug_parts: list[np.ndarray] = []
    rem = n_ground
    while rem > 0:
        batch = int(rem * 1.12) + 256
        b_near = int(0.42 * batch)
        xc = np.concatenate([
            rng.uniform(-200.0, 200.0, b_near),
            rng.uniform(-200.0, 200.0, batch - b_near),
        ])
        uc = np.concatenate([
            rng.uniform(-16.0, 16.0, b_near),
            rng.uniform(-42.0, 42.0, batch - b_near),
        ])
        occluded = np.zeros(batch, dtype=bool)
        for bx, bu, lx, lu, _ in BUILDING_SPECS:
            occluded |= (np.abs(xc - bx) < (lx * 0.5 - 0.15)) & (
                np.abs(uc - bu) < (lu * 0.5 - 0.15)
            )
        keep = ~occluded
        xg_parts.append(xc[keep])
        ug_parts.append(uc[keep])
        rem -= int(np.sum(keep))

    xg = np.concatenate(xg_parts)[:n_ground]
    ug = np.concatenate(ug_parts)[:n_ground]
    yg = corridor_center_y(xg) + ug
    zg = analytical_ground_z(xg, yg) + rng.normal(0.0, 0.018, n_ground)
    ig = np.clip(0.46 + 0.08 * np.cos(ug / 12.0) + rng.normal(0.0, 0.03, n_ground), 0.05, 1.0)

    # 1. Double-track 4 steel rails (tracks at u = -2.0 m and +2.0 m, 1.435 m standard gauge)
    rail_offsets = np.array([-2.7175, -1.2825, 1.2825, 2.7175], dtype=np.float64)
    xr = rng.uniform(-200.0, 200.0, n_rails)
    ur = rng.choice(rail_offsets, size=n_rails) + rng.normal(0.0, 0.014, n_rails)
    yr = corridor_center_y(xr) + ur
    zr = analytical_ground_z(xr, yr) + 0.18 + rng.normal(0.0, 0.005, n_rails)
    ir = np.clip(rng.normal(0.22, 0.025, n_rails), 0.05, 1.0)

    # 2. Overhead contact wires, catenary messenger wires, droppers & H-beam traction masts
    n_cw = int(0.38 * n_wires)
    n_mw = int(0.34 * n_wires)
    n_dr = int(0.10 * n_wires)
    n_ms = n_wires - (n_cw + n_mw + n_dr)

    # Contact wires (5.45 m above trackbed, +/- 0.20 m lateral zig-zag stagger over 50 m spans)
    xcw = rng.uniform(-200.0, 200.0, n_cw)
    tr_cw = rng.choice(np.array([-2.0, 2.0]), size=n_cw)
    stagger = 0.20 * (2.0 * np.abs(((xcw + 200.0) / 50.0) - np.floor(((xcw + 200.0) / 50.0) + 0.5)) - 0.5) * 2.0
    ucw = tr_cw + stagger + rng.normal(0.0, 0.008, n_cw)
    ycw = corridor_center_y(xcw) + ucw
    zcw = trackbed_z(xcw) + 5.45 + rng.normal(0.0, 0.008, n_cw)

    # Catenary messenger wires (parabolic sag between masts every 50 m)
    xmw = rng.uniform(-200.0, 200.0, n_mw)
    tr_mw = rng.choice(np.array([-2.0, 2.0]), size=n_mw)
    span_phase = (((xmw + 25.0) % 50.0) - 25.0) / 25.0
    umw = tr_mw + rng.normal(0.0, 0.010, n_mw)
    ymw = corridor_center_y(xmw) + umw
    zmw = trackbed_z(xmw) + 6.35 + 0.65 * (span_phase * span_phase) + rng.normal(0.0, 0.010, n_mw)

    # Vertical droppers every 6.25 m
    dropper_stations = np.arange(-193.75, 195.0, 6.25, dtype=np.float64)
    xdr = rng.choice(dropper_stations, size=n_dr) + rng.normal(0.0, 0.008, n_dr)
    tr_dr = rng.choice(np.array([-2.0, 2.0]), size=n_dr)
    sp_dr = (((xdr + 25.0) % 50.0) - 25.0) / 25.0
    z_top_dr = trackbed_z(xdr) + 6.35 + 0.65 * (sp_dr * sp_dr)
    z_bot_dr = trackbed_z(xdr) + 5.45
    frac_dr = rng.uniform(0.0, 1.0, n_dr)
    udr = tr_dr + (1.0 - frac_dr) * 0.12 + rng.normal(0.0, 0.008, n_dr)
    ydr = corridor_center_y(xdr) + udr
    zdr = z_bot_dr + frac_dr * (z_top_dr - z_bot_dr)

    # Traction masts & cantilever arms every 50 m at u = +/- 4.2 m
    mast_stations = np.arange(-175.0, 180.0, 50.0, dtype=np.float64)
    n_cant = int(0.25 * n_ms)
    n_col = n_ms - n_cant
    xcol = rng.choice(mast_stations, size=n_col) + rng.uniform(-0.16, 0.16, n_col)
    side_col = rng.choice(np.array([-1.0, 1.0]), size=n_col)
    ucol = side_col * 4.25 + rng.uniform(-0.16, 0.16, n_col)
    ycol = corridor_center_y(xcol) + ucol
    zcol = analytical_ground_z(xcol, ycol) + rng.uniform(0.65, 8.10, n_col)

    xcant = rng.choice(mast_stations, size=n_cant) + rng.normal(0.0, 0.03, n_cant)
    side_cant = rng.choice(np.array([-1.0, 1.0]), size=n_cant)
    ucant = side_cant * rng.uniform(1.6, 4.25, n_cant)
    ycant = corridor_center_y(xcant) + ucant
    zcant = trackbed_z(xcant) + rng.uniform(5.6, 7.2, n_cant)

    xw = np.concatenate([xcw, xmw, xdr, xcol, xcant])
    yw = np.concatenate([ycw, ymw, ydr, ycol, ycant])
    zw = np.concatenate([zcw, zmw, zdr, zcol, zcant])
    iw = np.clip(rng.normal(0.64, 0.05, n_wires), 0.05, 1.0)

    # 3. Trackside buildings (gabled roofs + perimeter vertical walls)
    xb_l: list[np.ndarray] = []
    yb_l: list[np.ndarray] = []
    zb_l: list[np.ndarray] = []
    n_b_specs = len(BUILDING_SPECS)
    base_per_b = n_bldgs // n_b_specs
    for b_i, (bx, bu, lx, lu, bh) in enumerate(BUILDING_SPECS):
        cnt_b = base_per_b if b_i < n_b_specs - 1 else (n_bldgs - base_per_b * (n_b_specs - 1))
        n_roof = int(0.74 * cnt_b)
        n_wall = cnt_b - n_roof

        rx = bx + rng.uniform(-0.5 * lx, 0.5 * lx, n_roof)
        ru = bu + rng.uniform(-0.5 * lu, 0.5 * lu, n_roof)
        ry = corridor_center_y(rx) + ru
        z_b0 = float(analytical_ground_z(np.array([bx]), np.array([corridor_center_y(bx) + bu]))[0])
        gable = 1.15 * (1.0 - np.abs(ru - bu) / (0.5 * lu))
        rz = z_b0 + bh + gable + rng.normal(0.0, 0.018, n_roof)

        wall_side = rng.integers(0, 4, size=n_wall)
        wx = np.where(
            wall_side < 2,
            bx + np.where(wall_side == 0, -0.5 * lx, 0.5 * lx) + rng.normal(0.0, 0.015, n_wall),
            bx + rng.uniform(-0.5 * lx, 0.5 * lx, n_wall),
        )
        wu = np.where(
            wall_side >= 2,
            bu + np.where(wall_side == 2, -0.5 * lu, 0.5 * lu) + rng.normal(0.0, 0.015, n_wall),
            bu + rng.uniform(-0.5 * lu, 0.5 * lu, n_wall),
        )
        wy = corridor_center_y(wx) + wu
        z_w_floor = analytical_ground_z(wx, wy)
        wz = z_w_floor + 0.80 + rng.uniform(0.0, 1.0, n_wall) * np.maximum(
            (z_b0 + bh) - z_w_floor - 0.80, 1.5
        )
        xb_l.extend([rx, wx])
        yb_l.extend([ry, wy])
        zb_l.extend([rz, wz])

    xb = np.concatenate(xb_l)
    yb = np.concatenate(yb_l)
    zb = np.concatenate(zb_l)
    ib = np.clip(rng.normal(0.74, 0.05, n_bldgs), 0.05, 1.0)

    # 4. Multi-crown mountain tree clusters (ellipsoidal crowns + trunks)
    n_canopy = int(0.88 * n_trees)
    n_trunk = n_trees - n_canopy
    cid_c = rng.integers(0, n_tree_clusters, size=n_canopy)
    # Volumetric crown sampling
    r_frac = np.cbrt(rng.uniform(0.0, 1.0, n_canopy))
    theta_c = rng.uniform(0.0, 2.0 * math.pi, n_canopy)
    phi_c = np.arccos(rng.uniform(-0.75, 1.0, n_canopy))
    rad_xy = tree_rad_max[cid_c] * r_frac * np.sin(phi_c)
    x_can = tree_cx[cid_c] + rad_xy * np.cos(theta_c)
    u_can = tree_cu[cid_c] + rad_xy * np.sin(theta_c)
    y_can = corridor_center_y(x_can) + u_can
    crown_mid_h = 0.62 * tree_h_top[cid_c]
    crown_half_h = 0.36 * tree_h_top[cid_c]
    z_can = analytical_ground_z(x_can, y_can) + np.maximum(
        2.10, crown_mid_h + crown_half_h * r_frac * np.cos(phi_c)
    )

    cid_t = rng.integers(0, n_tree_clusters, size=n_trunk)
    ang_t = rng.uniform(0.0, 2.0 * math.pi, n_trunk)
    rad_t = rng.uniform(0.08, 0.28, n_trunk)
    x_trk = tree_cx[cid_t] + rad_t * np.cos(ang_t)
    u_trk = tree_cu[cid_t] + rad_t * np.sin(ang_t)
    y_trk = corridor_center_y(x_trk) + u_trk
    z_trk = analytical_ground_z(x_trk, y_trk) + rng.uniform(0.75, 3.60, n_trunk)

    xt = np.concatenate([x_can, x_trk])
    yt = np.concatenate([y_can, y_trk])
    zt = np.concatenate([z_can, z_trk])
    it = np.clip(rng.normal(0.34, 0.07, n_trees), 0.05, 1.0)

    # 5. Aerial multipath & sparse 3D corridor outliers
    xo = rng.uniform(-200.0, 200.0, n_outliers)
    uo = rng.uniform(-44.0, 44.0, n_outliers)
    yo = corridor_center_y(xo) + uo
    zo = analytical_ground_z(xo, yo) + rng.uniform(2.2, 18.5, n_outliers)
    io = np.clip(rng.uniform(0.05, 0.95, n_outliers), 0.05, 1.0)

    all_x = np.concatenate([xg, xr, xw, xb, xt, xo])
    all_y = np.concatenate([yg, yr, yw, yb, yt, yo])
    all_z = np.concatenate([zg, zr, zw, zb, zt, zo])
    intensities = np.concatenate([ig, ir, iw, ib, it, io])

    labels = np.concatenate([
        np.full(n_ground, CLASS_GROUND, dtype=np.uint8),
        np.full(n_rails, CLASS_RAIL, dtype=np.uint8),
        np.full(n_wires, CLASS_CATENARY_MAST, dtype=np.uint8),
        np.full(n_bldgs, CLASS_BUILDING, dtype=np.uint8),
        np.full(n_trees, CLASS_TREE, dtype=np.uint8),
        np.full(n_outliers, CLASS_OUTLIER, dtype=np.uint8),
    ])

    # Permute deterministically so scan ordering is realistic and any prefix slice
    # preserves exact spatial extent and semantic class ratios.
    perm = rng.permutation(n_points)
    points = np.ascontiguousarray(
        np.column_stack([all_x[perm], all_y[perm], all_z[perm]]),
        dtype=np.float64,
    )
    intensities = np.ascontiguousarray(intensities[perm], dtype=np.float64)
    labels = np.ascontiguousarray(labels[perm], dtype=np.uint8)

    return {
        "points": points,
        "intensities": intensities,
        "labels": labels,
    }


# ==============================================================================
# High-Throughput Pure Python / Vectorized NumPy Kernels (Zero SciPy / Zero C++)
# ==============================================================================
def _build_3d_csr_numpy(points: np.ndarray, cell_size: float):
    """Build a 100% pure-NumPy 64-bit packed 3D spatial CSR grid."""
    q = np.floor(points / float(cell_size)).astype(np.int64)
    q_min = q.min(axis=0) - 2
    qu = (q - q_min).astype(np.int64)
    keys = (qu[:, 0] << 42) | (qu[:, 1] << 21) | qu[:, 2]
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_pts = np.ascontiguousarray(points[order], dtype=np.float64)
    u_keys, starts, counts = np.unique(s_keys, return_index=True, return_counts=True)
    off = np.array(
        [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=np.int64,
    )
    off_keys = (off[:, 0] << 42) + (off[:, 1] << 21) + off[:, 2]
    return q_min, keys, order, s_pts, u_keys, starts, counts, off_keys


def geometric_features_fast_numpy(
    points: np.ndarray,
    radius: float = 0.45,
    max_nn: int = 30,
    chunk_size: int = 20_000,
) -> dict[str, np.ndarray]:
    """Zero-inner-loop pure-NumPy 27-offset `np.searchsorted` local PCA & normals."""
    n_pts = points.shape[0]
    r2 = float(radius) * float(radius)
    _, keys, _, s_pts, u_keys, starts, counts, off_keys = _build_3d_csr_numpy(points, radius)
    n_u = u_keys.shape[0]
    cap_per_cell = max(int(max_nn), 30) if max_nn > 0 else 48

    cnt_tot = np.zeros(n_pts, dtype=np.int64)
    sum_d = np.zeros((n_pts, 3), dtype=np.float64)
    sum_dd = np.zeros((n_pts, 6), dtype=np.float64)

    for i0 in range(0, n_pts, chunk_size):
        i1 = min(n_pts, i0 + chunk_size)
        nb = i1 - i0
        nk = (keys[i0:i1, None] + off_keys[None, :]).ravel()
        pos = np.searchsorted(u_keys, nk)
        pos_c = np.minimum(pos, n_u - 1)
        hit = (pos < n_u) & (u_keys[pos_c] == nk)
        hit_idx = np.flatnonzero(hit)
        if hit_idx.size == 0:
            continue

        pc = pos_c[hit_idx]
        c_hit = np.minimum(counts[pc], cap_per_cell)
        s_hit = starts[pc]
        q_hit = hit_idx // 27
        cum = np.cumsum(c_hit)
        tot = int(cum[-1])
        if tot == 0:
            continue

        t_idx = np.repeat(s_hit, c_hit) + (
            np.arange(tot, dtype=np.int64) - np.repeat(cum - c_hit, c_hit)
        )
        q_idx = np.repeat(q_hit, c_hit)
        diff = s_pts[t_idx] - points[i0 + q_idx]
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
        m = d2 <= r2
        if not np.any(m):
            continue

        qi = q_idx[m]
        df = diff[m]
        cnt_tot[i0:i1] = np.bincount(qi, minlength=nb)
        sum_d[i0:i1, 0] = np.bincount(qi, weights=df[:, 0], minlength=nb)
        sum_d[i0:i1, 1] = np.bincount(qi, weights=df[:, 1], minlength=nb)
        sum_d[i0:i1, 2] = np.bincount(qi, weights=df[:, 2], minlength=nb)
        sum_dd[i0:i1, 0] = np.bincount(qi, weights=df[:, 0] * df[:, 0], minlength=nb)
        sum_dd[i0:i1, 1] = np.bincount(qi, weights=df[:, 0] * df[:, 1], minlength=nb)
        sum_dd[i0:i1, 2] = np.bincount(qi, weights=df[:, 0] * df[:, 2], minlength=nb)
        sum_dd[i0:i1, 3] = np.bincount(qi, weights=df[:, 1] * df[:, 1], minlength=nb)
        sum_dd[i0:i1, 4] = np.bincount(qi, weights=df[:, 1] * df[:, 2], minlength=nb)
        sum_dd[i0:i1, 5] = np.bincount(qi, weights=df[:, 2] * df[:, 2], minlength=nb)

    normals = np.zeros((n_pts, 3), dtype=np.float64)
    planarity = np.zeros(n_pts, dtype=np.float64)
    valid = cnt_tot >= 3
    if np.any(valid):
        inv_c = 1.0 / cnt_tot[valid].astype(np.float64)
        mn = sum_d[valid] * inv_c[:, None]
        sdd = sum_dd[valid] * inv_c[:, None]
        nv = int(np.sum(valid))
        cov = np.empty((nv, 3, 3), dtype=np.float64)
        cov[:, 0, 0] = sdd[:, 0] - mn[:, 0] * mn[:, 0]
        cov[:, 0, 1] = cov[:, 1, 0] = sdd[:, 1] - mn[:, 0] * mn[:, 1]
        cov[:, 0, 2] = cov[:, 2, 0] = sdd[:, 2] - mn[:, 0] * mn[:, 2]
        cov[:, 1, 1] = sdd[:, 3] - mn[:, 1] * mn[:, 1]
        cov[:, 1, 2] = cov[:, 2, 1] = sdd[:, 4] - mn[:, 1] * mn[:, 2]
        cov[:, 2, 2] = sdd[:, 5] - mn[:, 2] * mn[:, 2]

        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        e3, e2, e1 = evals[:, 0], evals[:, 1], evals[:, 2]
        n_v = evecs[:, :, 0]
        flip = n_v[:, 2] < 0.0
        n_v[flip] = -n_v[flip]
        good = e1 > 1e-12
        idx_v = np.flatnonzero(valid)[good]
        normals[idx_v] = n_v[good]
        planarity[idx_v] = (e2[good] - e3[good]) / e1[good]

    return {"normals": normals, "planarity": planarity, "neighbor_counts": cnt_tot}


def sor_fast_numpy(
    points: np.ndarray,
    k_neighbors: int = 20,
    std_multiplier: float = 2.0,
    chunk_size: int = 25_000,
) -> dict[str, Any]:
    """Pure-NumPy vectorized 27-offset `np.searchsorted` + buffered `np.partition` SOR."""
    n_pts = points.shape[0]
    k = min(int(k_neighbors), max(1, n_pts - 1))
    bbox = points.max(axis=0) - points.min(axis=0)
    area_xy = max(float(bbox[0] * bbox[1]), 1.0)
    # Adaptive cell size ensuring typical 27-cell neighborhood holds >= 2.5 * k neighbors
    cell_size = max(math.sqrt(area_xy * (k * 1.6) / max(n_pts, 1)), 0.35)

    _, keys, order, s_pts, u_keys, starts, counts, off_keys = _build_3d_csr_numpy(
        points, cell_size
    )
    n_u = u_keys.shape[0]
    buf_extra = 48
    mean_d = np.empty(n_pts, dtype=np.float64)

    for i0 in range(0, n_pts, chunk_size):
        i1 = min(n_pts, i0 + chunk_size)
        nb = i1 - i0
        pb = points[i0:i1]
        buf = np.full((nb, k + buf_extra), np.inf, dtype=np.float64)
        fill = k

        for off_idx in range(27):
            nk = keys[i0:i1] + off_keys[off_idx]
            pos = np.searchsorted(u_keys, nk)
            pos_c = np.minimum(pos, n_u - 1)
            hit = (pos < n_u) & (u_keys[pos_c] == nk)
            if not np.any(hit):
                continue
            cb = np.where(hit, counts[pos_c], 0)
            sb = starts[pos_c]
            m_occ = min(int(cb.max()), 40)
            for t in range(m_occ):
                act = np.flatnonzero(cb > t)
                if act.size == 0:
                    break
                pi = sb[act] + t
                not_self = order[pi] != (i0 + act)
                if not np.any(not_self):
                    continue
                act = act[not_self]
                pi = pi[not_self]
                diff = s_pts[pi] - pb[act]
                buf[act, fill] = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
                fill += 1
                if fill == k + buf_extra:
                    buf[:, :k] = np.partition(buf, k - 1, axis=1)[:, :k]
                    buf[:, k:] = np.inf
                    fill = k

        if fill > k:
            buf[:, :k] = np.partition(buf[:, :fill], k - 1, axis=1)[:, :k]
        finite_row = np.isfinite(buf[:, :k])
        # Fallback to global subset distance only for rare extreme isolated aerial outliers
        incomplete = np.flatnonzero(~np.all(finite_row, axis=1))
        if incomplete.size > 0:
            step = max(1, n_pts // 4096)
            ref_sub = points[::step]
            for loc_i in incomplete:
                df = ref_sub - pb[loc_i]
                d2s = df[:, 0] ** 2 + df[:, 1] ** 2 + df[:, 2] ** 2
                d2s = d2s[d2s > 0.0]
                if d2s.size >= k:
                    buf[loc_i, :k] = np.partition(d2s, k - 1)[:k]

        mean_d[i0:i1] = np.mean(np.sqrt(np.maximum(buf[:, :k], 0.0)), axis=1)

    mu = float(np.mean(mean_d))
    sigma = float(np.std(mean_d, ddof=0))
    thresh = mu + float(std_multiplier) * sigma
    mask = (mean_d <= thresh).astype(np.uint8)
    return {
        "inlier_mask": mask,
        "mean_distances": mean_d,
        "global_mean": mu,
        "global_std": sigma,
        "distance_threshold": thresh,
    }


def idw_dem_fast_numpy(
    ground_points: np.ndarray,
    resolution: float = 0.5,
    power: float = 2.0,
    search_radius: float = 1.5,
    min_neighbors: int = 1,
) -> dict[str, Any]:
    """Pure-NumPy 2D spatial-CSR 9-offset `np.searchsorted` IDW regular-grid DEM builder."""
    gx = ground_points[:, 0]
    gy = ground_points[:, 1]
    gz = ground_points[:, 2]
    res = float(resolution)
    rad = float(search_radius) if search_radius > 0.0 else 2.5 * res
    rad2 = rad * rad

    x0 = float(gx.min())
    y0 = float(gy.min())
    cols = int(math.floor((float(gx.max()) - x0) / res)) + 1
    rows = int(math.floor((float(gy.max()) - y0) / res)) + 1
    x_coords = x0 + (np.arange(cols, dtype=np.float64) + 0.5) * res
    y_coords = y0 + (np.arange(rows, dtype=np.float64) + 0.5) * res

    # Bucket size == search_radius so every cell query inspects strictly 9 buckets (-1,0,1)^2
    qx = np.floor((gx - x0) / rad).astype(np.int64)
    qy = np.floor((gy - y0) / rad).astype(np.int64)
    b_cols = int(qx.max()) + 4
    keys = (qy + 1) * b_cols + (qx + 1)
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    sx = np.ascontiguousarray(gx[order], dtype=np.float64)
    sy = np.ascontiguousarray(gy[order], dtype=np.float64)
    sz = np.ascontiguousarray(gz[order], dtype=np.float64)
    u_keys, starts, counts = np.unique(s_keys, return_index=True, return_counts=True)
    n_u = u_keys.shape[0]

    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    cx_flat = grid_x.ravel()
    cy_flat = grid_y.ravel()
    qcx = np.floor((cx_flat - x0) / rad).astype(np.int64) + 1
    qcy = np.floor((cy_flat - y0) / rad).astype(np.int64) + 1

    n_cells = cx_flat.shape[0]
    sum_w = np.zeros(n_cells, dtype=np.float64)
    sum_wz = np.zeros(n_cells, dtype=np.float64)
    nbr_cnt = np.zeros(n_cells, dtype=np.int64)
    exact_z = np.full(n_cells, np.nan, dtype=np.float64)
    is_pow2 = abs(float(power) - 2.0) < 1e-12
    half_p = 0.5 * float(power)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nk = (qcy + dy) * b_cols + (qcx + dx)
            pos = np.searchsorted(u_keys, nk)
            pos_c = np.minimum(pos, n_u - 1)
            hit = (pos < n_u) & (u_keys[pos_c] == nk)
            if not np.any(hit):
                continue
            cb = np.where(hit, counts[pos_c], 0)
            sb = starts[pos_c]
            m_occ = int(cb.max())
            for t in range(m_occ):
                act = np.flatnonzero(cb > t)
                if act.size == 0:
                    break
                pi = sb[act] + t
                ddx = sx[pi] - cx_flat[act]
                ddy = sy[pi] - cy_flat[act]
                d2 = ddx * ddx + ddy * ddy
                in_r = d2 <= rad2
                if not np.any(in_r):
                    continue
                a2 = act[in_r]
                d2_v = d2[in_r]
                z_v = sz[pi[in_r]]
                nbr_cnt[a2] += 1
                zero_m = d2_v < 1e-18
                if np.any(zero_m):
                    exact_z[a2[zero_m]] = z_v[zero_m]
                nz = ~zero_m
                if np.any(nz):
                    w = (1.0 / d2_v[nz]) if is_pow2 else np.power(d2_v[nz], -half_p)
                    an = a2[nz]
                    sum_w[an] += w
                    sum_wz[an] += w * z_v[nz]

    valid_flat = (nbr_cnt >= int(min_neighbors)).astype(np.uint8)
    elev_flat = np.where(
        valid_flat == 1,
        np.where(
            np.isfinite(exact_z),
            exact_z,
            sum_wz / np.maximum(sum_w, 1e-30),
        ),
        np.nan,
    )
    return {
        "elevation": elev_flat.reshape(rows, cols),
        "valid_mask": valid_flat.reshape(rows, cols),
        "x_coords": x_coords,
        "y_coords": y_coords,
        "rows": rows,
        "cols": cols,
    }


def csf_filter_and_dem_fast_numpy(
    points: np.ndarray,
    cloth_resolution: float = 1.0,
    class_threshold: float = 0.48,
    dem_resolution: float = 0.5,
    dem_power: float = 2.0,
    dem_search_radius: float = 1.5,
) -> dict[str, Any]:
    """Pure-NumPy CSF ground separation + 2D spatial-CSR IDW DEM at 1M–5M scale."""
    nb = _load_numpy_baseline()

    csf_res = nb.csf_ground_filter_numpy(
        points,
        cloth_resolution=cloth_resolution,
        class_threshold=class_threshold,
        rigidness=2,
        max_iterations=500,
    )
    dem_res = idw_dem_fast_numpy(
        points[csf_res.ground_indices],
        resolution=dem_resolution,
        power=dem_power,
        search_radius=dem_search_radius,
    )
    return {"csf": csf_res, "dem": dem_res}


def point_to_plane_icp_fast_numpy(
    source: np.ndarray,
    target: np.ndarray,
    target_normals: np.ndarray,
    init_transform: np.ndarray,
    max_iterations: int = 15,
    max_correspondence_dist: float = 0.75,
    damping: float = 1e-6,
    use_huber: bool = True,
    huber_delta: float = 0.10,
    trans_eps: float = 1e-6,
    rot_eps: float = 1e-6,
    chunk_size: int = 30_000,
) -> dict[str, Any]:
    """Pure-NumPy 27-offset `np.searchsorted` 1-NN Huber-IRLS Point-to-Plane ICP."""
    nb_mod = _load_numpy_baseline()
    _project_so3 = nb_mod._project_so3
    se3_exp_numpy = nb_mod.se3_exp_numpy

    cs = float(max_correspondence_dist)
    max_d2 = cs * cs
    q_min, _, order, s_tgt, u_keys, starts, counts, _ = _build_3d_csr_numpy(target, cs)
    s_nrm = np.ascontiguousarray(target_normals[order], dtype=np.float64)
    n_u = u_keys.shape[0]
    n_src = source.shape[0]
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    T = np.asarray(init_transform, dtype=np.float64).copy()
    rmse_hist: list[float] = []
    converged = False

    for it in range(int(max_iterations)):
        pts_t = (source @ T[:3, :3].T) + T[:3, 3]
        qt = np.floor(pts_t / cs).astype(np.int64) - q_min
        best_d2 = np.full(n_src, max_d2, dtype=np.float64)
        best_idx = np.full(n_src, -1, dtype=np.int64)

        for i0 in range(0, n_src, chunk_size):
            i1 = min(n_src, i0 + chunk_size)
            qb = qt[i0:i1]
            pb = pts_t[i0:i1]
            bd = best_d2[i0:i1]
            bi = best_idx[i0:i1]
            for dx, dy, dz in offsets:
                qx_n = qb[:, 0] + dx
                qy_n = qb[:, 1] + dy
                qz_n = qb[:, 2] + dz
                valid_q = (qx_n >= 0) & (qy_n >= 0) & (qz_n >= 0)
                nk = (np.maximum(qx_n, 0) << 42) | (np.maximum(qy_n, 0) << 21) | np.maximum(qz_n, 0)
                pos = np.searchsorted(u_keys, nk)
                pos_c = np.minimum(pos, n_u - 1)
                hit = valid_q & (pos < n_u) & (u_keys[pos_c] == nk)
                if not np.any(hit):
                    continue
                cb = np.where(hit, counts[pos_c], 0)
                sb = starts[pos_c]
                m_occ = min(int(cb.max()), 32)
                for t in range(m_occ):
                    act = np.flatnonzero(cb > t)
                    if act.size == 0:
                        break
                    pi = sb[act] + t
                    diff = s_tgt[pi] - pb[act]
                    d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
                    imp = d2 <= bd[act]
                    if np.any(imp):
                        ai = act[imp]
                        bd[ai] = d2[imp]
                        bi[ai] = pi[imp]

        valid_m = best_idx >= 0
        cnt = int(np.sum(valid_m))
        if cnt < 6:
            break
        pm = pts_t[valid_m]
        qm = s_tgt[best_idx[valid_m]]
        nm = s_nrm[best_idx[valid_m]]
        r = np.einsum("ij,ij->i", nm, pm - qm)
        rmse = float(math.sqrt(float(np.mean(r * r))))
        rmse_hist.append(rmse)

        J = np.hstack([np.cross(pm, nm), nm])
        if use_huber:
            ar = np.abs(r)
            w = np.where(ar <= huber_delta, 1.0, float(huber_delta) / np.maximum(ar, 1e-15))
        else:
            w = np.ones_like(r)

        H = ((J.T * w) @ J) / float(cnt) + float(damping) * np.eye(6, dtype=np.float64)
        b_vec = (J.T @ (w * r)) / float(cnt)
        dx_step = np.linalg.solve(H, -b_vec)
        T = se3_exp_numpy(dx_step) @ T
        T[:3, :3] = _project_so3(T[:3, :3])

        if (
            float(np.linalg.norm(dx_step[:3])) <= rot_eps
            and float(np.linalg.norm(dx_step[3:])) <= trans_eps
        ):
            converged = True
            break

    return {
        "transform": T,
        "converged": converged,
        "iterations": len(rmse_hist),
        "final_rmse": rmse_hist[-1] if rmse_hist else 0.0,
        "rmse_history": rmse_hist,
    }


# ==============================================================================
# Isolated Subprocess Worker (`--single-case`) for Uncontaminated Latency & RSS
# ==============================================================================
def _execute_single_case_worker(payload_json: str) -> int:
    """Run exactly one (scale, operator, backend) benchmark in an isolated process."""
    spec = json.loads(payload_json)
    backend: str = spec["backend"]
    operator: str = spec["operator"]
    data_dir = Path(spec["data_dir"])
    n_points: int = int(spec["n_points"])
    warmup: int = int(spec["warmup"])
    repeats: int = int(spec["repeats"])
    omp_threads: int = int(spec.get("omp_threads", 0))
    self_test: bool = bool(spec.get("self_test", False))
    icp_max_iters: int = int(spec.get("icp_max_iters", 15))

    if backend == "open3d" and operator == "csf_filter_and_dem":
        sys.stdout.write(
            json.dumps(
                {
                    "supported": False,
                    "status": OPEN3D_UNSUPPORTED_CSF,
                    "n_points": n_points,
                    "median_latency_ms": None,
                    "min_latency_ms": None,
                    "all_latencies_ms": [],
                    "throughput_mpts_per_sec": None,
                    "peak_rss_delta_mb": None,
                    "ru_maxrss_before_mb": None,
                    "ru_maxrss_after_mb": None,
                    "vmrss_before_mb": None,
                }
            )
        )
        return 0

    # 1. Import ONLY the target backend before loading data so module import overhead
    #    never pollutes operator memory delta.
    pc_geo_ops_mod: Any = None
    o3d_mod: Any = None
    nb_mod: Any = None

    if backend in ("pc_geo_ops_1t", "pc_geo_ops_mt") and not self_test:
        import pc_geo_ops as _pgo

        pc_geo_ops_mod = _pgo
    elif backend == "open3d" and not self_test:
        import open3d as _o3d

        o3d_mod = _o3d
    else:
        nb_mod = _load_numpy_baseline()

    # 2. Load pre-generated contiguous float64 binary inputs from temp directory
    #    (zero synthesis scratch spikes inside the worker process!).
    prefix = f"n{n_points}"
    points: Optional[np.ndarray] = None
    intensities: Optional[np.ndarray] = None
    icp_src: Optional[np.ndarray] = None
    icp_tgt: Optional[np.ndarray] = None
    icp_nrm: Optional[np.ndarray] = None
    icp_init: Optional[np.ndarray] = None

    if operator == "point_to_plane_icp":
        icp_src = np.load(data_dir / f"{prefix}_icp_src.npy", allow_pickle=False)
        icp_tgt = np.load(data_dir / f"{prefix}_icp_tgt.npy", allow_pickle=False)
        icp_nrm = np.load(data_dir / f"{prefix}_icp_nrm.npy", allow_pickle=False)
        icp_init = np.load(data_dir / "icp_init.npy", allow_pickle=False)
    else:
        points = np.load(data_dir / f"{prefix}_points.npy", allow_pickle=False)
        if operator == "voxel_downsample":
            intensities = np.load(data_dir / f"{prefix}_intensities.npy", allow_pickle=False)

    gc.collect()
    vmrss_before_mb = _get_current_vmrss_mb()
    vmhwm_before_mb = _get_vmhwm_mb()
    ru_before_mb = _get_ru_maxrss_mb()

    # 3. Prepare backend-specific containers AFTER baseline RSS snapshot so Open3D's
    #    required PointCloud copy is accurately captured in physical RSS overhead,
    #    while kernel wall-clock timer strictly measures pure C++ / NumPy operator time.
    num_threads = 1 if backend == "pc_geo_ops_1t" else omp_threads
    container_setup_ms = 0.0

    pcd: Any = None
    src_pcd: Any = None
    tgt_pcd: Any = None

    if backend == "open3d" and not self_test:
        t_setup = time.perf_counter()
        if operator == "point_to_plane_icp":
            assert icp_src is not None and icp_tgt is not None and icp_nrm is not None
            src_pcd = o3d_mod.geometry.PointCloud()
            src_pcd.points = o3d_mod.utility.Vector3dVector(icp_src)
            tgt_pcd = o3d_mod.geometry.PointCloud()
            tgt_pcd.points = o3d_mod.utility.Vector3dVector(icp_tgt)
            tgt_pcd.normals = o3d_mod.utility.Vector3dVector(icp_nrm)
        else:
            assert points is not None
            pcd = o3d_mod.geometry.PointCloud()
            pcd.points = o3d_mod.utility.Vector3dVector(points)
        container_setup_ms = (time.perf_counter() - t_setup) * 1000.0

    def _run_once() -> Any:
        if self_test or backend == "pure_numpy":
            if nb_mod is None:
                _nb_local = _load_numpy_baseline()
            else:
                _nb_local = nb_mod

            if operator == "voxel_downsample":
                assert points is not None
                return _nb_local.voxel_downsample_numpy(points, 0.20, intensities)
            if operator == "statistical_outlier_removal":
                assert points is not None
                return sor_fast_numpy(points, k_neighbors=20, std_multiplier=2.0)
            if operator == "compute_geometric_features":
                assert points is not None
                return geometric_features_fast_numpy(points, radius=0.45, max_nn=30)
            if operator == "csf_filter_and_dem":
                assert points is not None
                return csf_filter_and_dem_fast_numpy(
                    points,
                    cloth_resolution=1.0,
                    class_threshold=0.48,
                    dem_resolution=0.5,
                    dem_power=2.0,
                    dem_search_radius=1.5,
                )
            if operator == "point_to_plane_icp":
                assert (
                    icp_src is not None
                    and icp_tgt is not None
                    and icp_nrm is not None
                    and icp_init is not None
                )
                return point_to_plane_icp_fast_numpy(
                    icp_src,
                    icp_tgt,
                    icp_nrm,
                    icp_init,
                    max_iterations=icp_max_iters,
                    max_correspondence_dist=0.75,
                    damping=1e-6,
                    use_huber=True,
                    huber_delta=0.10,
                    trans_eps=1e-6,
                    rot_eps=1e-6,
                )
            raise ValueError(f"Unknown operator: {operator}")

        if backend == "open3d":
            if operator == "voxel_downsample":
                return pcd.voxel_down_sample(0.20)
            if operator == "statistical_outlier_removal":
                return pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            if operator == "compute_geometric_features":
                sp = o3d_mod.geometry.KDTreeSearchParamHybrid(0.45, 30)
                pcd.estimate_normals(sp)
                if hasattr(pcd, "estimate_covariances"):
                    pcd.estimate_covariances(sp)
                else:
                    pcd.compute_mean_and_covariance()
                return pcd.normals
            if operator == "point_to_plane_icp":
                loss = o3d_mod.pipelines.registration.HuberLoss(0.10)
                est = o3d_mod.pipelines.registration.TransformationEstimationPointToPlane(loss)
                crit = o3d_mod.pipelines.registration.ICPConvergenceCriteria(1e-6, 1e-6, icp_max_iters)
                return o3d_mod.pipelines.registration.registration_icp(
                    src_pcd, tgt_pcd, 0.75, icp_init, est, crit
                )
            raise ValueError(f"Unsupported Open3D operator: {operator}")

        # pc_geo_ops C++17 (1T or OpenMP MT)
        if operator == "voxel_downsample":
            assert points is not None
            return pc_geo_ops_mod.voxel_downsample(
                points, 0.20, intensities, num_threads=num_threads
            )
        if operator == "statistical_outlier_removal":
            assert points is not None
            return pc_geo_ops_mod.statistical_outlier_removal(
                points, k_neighbors=20, std_multiplier=2.0, num_threads=num_threads
            )
        if operator == "compute_geometric_features":
            assert points is not None
            return pc_geo_ops_mod.compute_geometric_features(
                points, radius=0.45, max_nn=30, num_threads=num_threads
            )
        if operator == "csf_filter_and_dem":
            assert points is not None
            return pc_geo_ops_mod.csf_filter_and_dem(
                points,
                cloth_resolution=1.0,
                class_threshold=0.48,
                rigidness=2,
                dem_resolution=0.5,
                dem_power=2.0,
                dem_search_radius=1.5,
                num_threads=num_threads,
            )
        if operator == "point_to_plane_icp":
            assert (
                icp_src is not None
                and icp_tgt is not None
                and icp_nrm is not None
                and icp_init is not None
            )
            return pc_geo_ops_mod.point_to_plane_icp(
                icp_src,
                icp_tgt,
                icp_nrm,
                init_transform=icp_init,
                max_iterations=icp_max_iters,
                max_correspondence_dist=0.75,
                damping=1e-6,
                use_huber=True,
                huber_delta=0.10,
                trans_eps=1e-6,
                rot_eps=1e-6,
                num_threads=num_threads,
            )
        raise ValueError(f"Unknown operator: {operator}")

    # Warmup runs
    last_out: Any = None
    for _ in range(max(0, warmup)):
        last_out = None
        last_out = _run_once()

    # Timed repeats (releasing previous output before each run so single-call peak RSS is clean)
    latencies_ms: list[float] = []
    for _ in range(max(1, repeats)):
        last_out = None
        t0 = time.perf_counter()
        last_out = _run_once()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(round(dt_ms, 3))

    vmhwm_after_mb = _get_vmhwm_mb()
    ru_after_mb = _get_ru_maxrss_mb()
    # Keep reference alive until vmhwm_after_mb is sampled
    _ = last_out

    peak_delta_mb = max(0.0, vmhwm_after_mb - vmrss_before_mb)
    vmhwm_strict_delta_mb = max(0.0, vmhwm_after_mb - vmhwm_before_mb)
    ru_delta_strict_mb = max(0.0, ru_after_mb - ru_before_mb)

    median_ms = float(np.median(latencies_ms))
    min_ms = float(np.min(latencies_ms))
    throughput_mpts_s = (float(n_points) / 1e6) / max(median_ms / 1000.0, 1e-9)

    result = {
        "supported": True,
        "status": "ok",
        "n_points": n_points,
        "threads": num_threads if backend.startswith("pc_geo_ops") else (1 if backend == "pure_numpy" else "open3d_default"),
        "median_latency_ms": round(median_ms, 3),
        "min_latency_ms": round(min_ms, 3),
        "all_latencies_ms": latencies_ms,
        "open3d_container_setup_ms": round(container_setup_ms, 3) if backend == "open3d" else 0.0,
        "throughput_mpts_per_sec": round(throughput_mpts_s, 4),
        "peak_rss_delta_mb": round(peak_delta_mb, 2),
        "vmhwm_strict_delta_mb": round(vmhwm_strict_delta_mb, 2),
        "vmhwm_before_mb": round(vmhwm_before_mb, 2),
        "vmhwm_after_mb": round(vmhwm_after_mb, 2),
        "ru_maxrss_delta_mb": round(ru_delta_strict_mb, 2),
        "ru_maxrss_before_mb": round(ru_before_mb, 2),
        "ru_maxrss_after_mb": round(ru_after_mb, 2),
        "vmrss_before_mb": round(vmrss_before_mb, 2),
    }
    sys.stdout.write(json.dumps(result))
    return 0


def _invoke_single_case(spec: dict[str, Any]) -> dict[str, Any]:
    """Spawn a clean subprocess for `spec` and parse its JSON measurement report."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-case",
        json.dumps(spec),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed for {spec['operator']} [{spec['backend']}] "
            f"(N={spec['n_points']}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    stdout_str = proc.stdout.strip()
    # Guard against noisy C++ library stdout banners (e.g. Open3D info logs)
    last_line = stdout_str.splitlines()[-1] if stdout_str else ""
    idx_brace = stdout_str.find("{")
    try:
        return json.loads(last_line)
    except json.JSONDecodeError:
        if idx_brace >= 0:
            return json.loads(stdout_str[idx_brace:])
        raise


# ==============================================================================
# Mathematical & Geometric Accuracy Audit Suite + Visualization Artifact Capture
# ==============================================================================
def run_accuracy_audit(
    corridor_1m: dict[str, np.ndarray],
    seed: int = 2026,
    self_test: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all 4 operator accuracy invariants and capture Panel (a) & (b) plot data."""
    nb = _load_numpy_baseline()

    pgo: Any = None
    if not self_test:
        import pc_geo_ops as _pgo

        pgo = _pgo

    pts_1m = corridor_1m["points"]
    inten_1m = corridor_1m["intensities"]
    lbl_1m = corridor_1m["labels"]

    # --------------------------------------------------------------------------
    # (a) Voxel Downsampling Centroid Exactness (< 1e-12) & raw_to_voxel Round-Trip
    # --------------------------------------------------------------------------
    voxel_size = 0.20
    ref_vox = nb.voxel_downsample_numpy(pts_1m, voxel_size, inten_1m)
    if not self_test:
        cpp_vox_mt = pgo.voxel_downsample(pts_1m, voxel_size, inten_1m, num_threads=0)
        cpp_vox_1t = pgo.voxel_downsample(pts_1m, voxel_size, inten_1m, num_threads=1)
        zero_copy_ok = bool(pgo.is_zero_copy_compatible(pts_1m))
    else:
        cpp_vox_mt = ref_vox
        cpp_vox_1t = ref_vox
        zero_copy_ok = True

    centroid_max_err = float(np.max(np.abs(cpp_vox_mt.points - ref_vox.points)))
    intensity_max_err = float(np.max(np.abs(cpp_vox_mt.intensities - ref_vox.intensities)))
    q_floor = np.floor(pts_1m / voxel_size).astype(np.int64)
    reconstructed_q = cpp_vox_mt.voxel_coords[cpp_vox_mt.raw_to_voxel]
    roundtrip_match_rate = float(np.mean(np.all(q_floor == reconstructed_q, axis=1)))
    mt_1t_bitwise_identical = bool(
        np.array_equal(cpp_vox_mt.raw_to_voxel, cpp_vox_1t.raw_to_voxel)
        and np.array_equal(cpp_vox_mt.voxel_coords, cpp_vox_1t.voxel_coords)
        and np.array_equal(cpp_vox_mt.counts, cpp_vox_1t.counts)
    )
    audit_a_pass = (
        centroid_max_err < 1e-12
        and intensity_max_err < 1e-12
        and roundtrip_match_rate == 1.0
        and mt_1t_bitwise_identical
        and zero_copy_ok
    )

    # --------------------------------------------------------------------------
    # (b) Surface Normal Estimation (< 1e-4 at Local & 1e6 UTM) + Exact SOR k-NN (< 1e-10)
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(seed + 101)
    # Tilted analytical plane: n_true = normalize([0.23, -0.31, 0.922])
    n_true = np.array([0.23, -0.31, 0.922], dtype=np.float64)
    n_true /= np.linalg.norm(n_true)
    gx_p, gy_p = np.meshgrid(
        np.linspace(-6.0, 6.0, 140, dtype=np.float64),
        np.linspace(-6.0, 6.0, 140, dtype=np.float64),
    )
    px = gx_p.ravel() + rng.uniform(-0.012, 0.012, gx_p.size)
    py = gy_p.ravel() + rng.uniform(-0.012, 0.012, gy_p.size)
    pz = -(n_true[0] * px + n_true[1] * py) / n_true[2]
    plane_local = np.ascontiguousarray(np.column_stack([px, py, pz]), dtype=np.float64)
    utm_offset = np.array([500_000.0, 4_200_000.0, 1_250.0], dtype=np.float64)
    plane_utm = np.ascontiguousarray(plane_local + utm_offset, dtype=np.float64)
    interior = (np.abs(px) < 5.2) & (np.abs(py) < 5.2)

    if not self_test:
        feat_loc = pgo.compute_geometric_features(plane_local, radius=0.38, max_nn=0)
        feat_utm = pgo.compute_geometric_features(plane_utm, radius=0.38, max_nn=0)
        n_loc_est = feat_loc.normals[interior]
        n_utm_est = feat_utm.normals[interior]
        planarity_utm_mean = float(np.mean(feat_utm.planarity[interior]))
    else:
        feat_loc_d = geometric_features_fast_numpy(plane_local, radius=0.38, max_nn=0)
        feat_utm_d = geometric_features_fast_numpy(plane_utm, radius=0.38, max_nn=0)
        n_loc_est = feat_loc_d["normals"][interior]
        n_utm_est = feat_utm_d["normals"][interior]
        planarity_utm_mean = float(np.mean(feat_utm_d["planarity"][interior]))

    normal_l2_err_local = float(np.max(np.linalg.norm(n_loc_est - n_true[None, :], axis=1)))
    normal_l2_err_utm = float(np.max(np.linalg.norm(n_utm_est - n_true[None, :], axis=1)))
    dots_utm = np.clip(n_utm_est @ n_true, -1.0, 1.0)
    normal_ang_err_utm_rad = float(np.max(np.arccos(dots_utm)))

    # Exact SOR k-NN mean distance match (< 1e-10) on 10,000-pt corridor subset incl. far outliers
    sor_sub = np.ascontiguousarray(pts_1m[:10_000], dtype=np.float64)
    ref_sor = nb.sor_numpy(sor_sub, k_neighbors=20, std_multiplier=2.0, chunk_size=250)
    if not self_test:
        cpp_sor = pgo.statistical_outlier_removal(sor_sub, k_neighbors=20, std_multiplier=2.0)
        sor_max_dist_diff = float(np.max(np.abs(cpp_sor.mean_distances - ref_sor.mean_distances)))
        sor_mask_exact = bool(np.array_equal(cpp_sor.inlier_mask, ref_sor.inlier_mask))
    else:
        sor_max_dist_diff = 0.0
        sor_mask_exact = True

    audit_b_pass = (
        normal_l2_err_local < 1e-4
        and normal_l2_err_utm < 1e-4
        and normal_ang_err_utm_rad < 1e-4
        and sor_max_dist_diff < 1e-10
        and sor_mask_exact
    )

    # --------------------------------------------------------------------------
    # (c) CSF Ground Classification (F1 & Acc > 97%) & IDW DEM RMSE (< 0.08 m)
    # --------------------------------------------------------------------------
    if not self_test:
        csf_dem_res = pgo.csf_filter_and_dem(
            pts_1m,
            cloth_resolution=1.0,
            class_threshold=0.48,
            rigidness=2,
            dem_resolution=0.5,
            dem_power=2.0,
            dem_search_radius=1.5,
        )
        csf_obj = csf_dem_res.csf
        dem_obj = csf_dem_res.dem
        pred_ground = np.asarray(csf_obj.ground_mask, dtype=np.uint8)
        cloth_heights = np.asarray(csf_obj.cloth_heights, dtype=np.float64)
        dem_elev = np.asarray(dem_obj.elevation, dtype=np.float64)
        dem_valid = np.asarray(dem_obj.valid_mask, dtype=np.uint8) == 1
        dem_xc = np.asarray(dem_obj.x_coords, dtype=np.float64)
        dem_yc = np.asarray(dem_obj.y_coords, dtype=np.float64)
    else:
        cd_np = csf_filter_and_dem_fast_numpy(
            pts_1m,
            cloth_resolution=1.0,
            class_threshold=0.48,
            dem_resolution=0.5,
            dem_power=2.0,
            dem_search_radius=1.5,
        )
        pred_ground = np.asarray(cd_np["csf"].ground_mask, dtype=np.uint8)
        cloth_heights = np.asarray(cd_np["csf"].cloth_heights, dtype=np.float64)
        dem_elev = np.asarray(cd_np["dem"]["elevation"], dtype=np.float64)
        dem_valid = np.asarray(cd_np["dem"]["valid_mask"], dtype=np.uint8) == 1
        dem_xc = np.asarray(cd_np["dem"]["x_coords"], dtype=np.float64)
        dem_yc = np.asarray(cd_np["dem"]["y_coords"], dtype=np.float64)

    gt_strict = (lbl_1m == CLASS_GROUND).astype(np.uint8)
    gt_surface = ((lbl_1m == CLASS_GROUND) | (lbl_1m == CLASS_RAIL)).astype(np.uint8)

    tp_s = int(np.sum((pred_ground == 1) & (gt_strict == 1)))
    fp_s = int(np.sum((pred_ground == 1) & (gt_strict == 0)))
    fn_s = int(np.sum((pred_ground == 0) & (gt_strict == 1)))
    csf_acc_strict = float(np.mean(pred_ground == gt_strict))
    csf_f1_strict = float(2 * tp_s / max(2 * tp_s + fp_s + fn_s, 1))

    tp_t = int(np.sum((pred_ground == 1) & (gt_surface == 1)))
    fp_t = int(np.sum((pred_ground == 1) & (gt_surface == 0)))
    fn_t = int(np.sum((pred_ground == 0) & (gt_surface == 1)))
    csf_acc_surface = float(np.mean(pred_ground == gt_surface))
    csf_f1_surface = float(2 * tp_t / max(2 * tp_t + fp_t + fn_t, 1))

    grid_xx, grid_yy = np.meshgrid(dem_xc, dem_yc)
    gt_dem_z = analytical_ground_z(grid_xx, grid_yy)
    swath_valid = (
        dem_valid
        & np.isfinite(dem_elev)
        & (np.abs(grid_xx) <= 199.0)
        & (np.abs(grid_yy - corridor_center_y(grid_xx)) <= 41.0)
    )
    dem_rmse_m = float(np.sqrt(np.mean((dem_elev[swath_valid] - gt_dem_z[swath_valid]) ** 2)))
    dem_mae_m = float(np.mean(np.abs(dem_elev[swath_valid] - gt_dem_z[swath_valid])))

    audit_c_pass = (
        csf_f1_strict > 0.97
        and csf_acc_strict > 0.97
        and dem_rmse_m < 0.08
    )

    # --------------------------------------------------------------------------
    # (d) Point-to-Plane Huber ICP (< 1e-4 rad / < 1e-4 m under 20% Gross Outliers)
    # --------------------------------------------------------------------------
    rng_icp = np.random.default_rng(seed + 202)
    n_icp_audit = 40_000
    n_p1 = n_icp_audit // 2
    n_p2 = n_icp_audit // 4
    n_p3 = n_icp_audit - n_p1 - n_p2

    # Multi-surface 3D structural corridor patch (terrain + embankment X-wall + station Y-wall)
    tx1 = rng_icp.uniform(-24.0, 24.0, n_p1)
    ty1 = rng_icp.uniform(-16.0, 16.0, n_p1)
    tz1 = analytical_ground_z(tx1, ty1) - 120.0
    tn1 = analytical_ground_normals(tx1, ty1)

    p_wall_x = np.column_stack([
        np.full(n_p2, 14.0),
        rng_icp.uniform(-15.0, 15.0, n_p2),
        rng_icp.uniform(-1.5, 7.5, n_p2),
    ])
    n_wall_x = np.tile(np.array([1.0, 0.0, 0.0]), (n_p2, 1))

    p_wall_y = np.column_stack([
        rng_icp.uniform(-22.0, 22.0, n_p3),
        np.full(n_p3, -11.5),
        rng_icp.uniform(-1.5, 7.5, n_p3),
    ])
    n_wall_y = np.tile(np.array([0.0, 1.0, 0.0]), (n_p3, 1))

    tgt_audit = np.ascontiguousarray(
        np.vstack([np.column_stack([tx1, ty1, tz1]), p_wall_x, p_wall_y]),
        dtype=np.float64,
    )
    nrm_audit = np.ascontiguousarray(
        np.vstack([tn1, n_wall_x, n_wall_y]),
        dtype=np.float64,
    )

    xi_gt = np.array([0.035, -0.028, 0.045, 0.32, -0.26, 0.19], dtype=np.float64)
    T_gt = nb.se3_exp_numpy(xi_gt)
    T_gt_inv = np.linalg.inv(T_gt)

    src_audit = np.ascontiguousarray(
        (tgt_audit @ T_gt_inv[:3, :3].T) + T_gt_inv[:3, 3],
        dtype=np.float64,
    )
    n_corrupt = int(0.20 * n_icp_audit)
    out_idx = rng_icp.choice(n_icp_audit, size=n_corrupt, replace=False)
    true_inlier_mask = np.ones(n_icp_audit, dtype=bool)
    true_inlier_mask[out_idx] = False

    # 20% gross asymmetric burst outlier corruption (~0.5–0.75 m offset inside 1.5 m search radius)
    gross_offset = np.array([0.55, 0.48, 0.62], dtype=np.float64) + rng_icp.normal(
        0.0, 0.11, size=(n_corrupt, 3)
    )
    corrupted_tgt = tgt_audit[out_idx] + gross_offset
    src_audit[out_idx] = (corrupted_tgt @ T_gt_inv[:3, :3].T) + T_gt_inv[:3, 3]
    src_audit = np.ascontiguousarray(src_audit, dtype=np.float64)

    def _pose_errors(T_est: np.ndarray) -> tuple[float, float]:
        dR = T_est[:3, :3].T @ T_gt[:3, :3]
        cos_th = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
        rot_err = float(math.acos(cos_th))
        trans_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
        return rot_err, trans_err

    def _true_inlier_rmse(T_est: np.ndarray) -> float:
        p_in = (src_audit[true_inlier_mask] @ T_est[:3, :3].T) + T_est[:3, 3]
        r_in = np.einsum("ij,ij->i", nrm_audit[true_inlier_mask], p_in - tgt_audit[true_inlier_mask])
        return float(math.sqrt(float(np.mean(r_in * r_in))))

    # Full solver run + exact step-by-step trajectory (k = 0..14) for Panel (b)
    huber_delta_audit = 8e-5
    max_corr_audit = 1.50
    if not self_test:
        res_huber_full = pgo.point_to_plane_icp(
            src_audit,
            tgt_audit,
            nrm_audit,
            max_iterations=40,
            max_correspondence_dist=max_corr_audit,
            damping=1e-6,
            use_huber=True,
            huber_delta=huber_delta_audit,
            trans_eps=1e-8,
            rot_eps=1e-8,
        )
        res_l2_full = pgo.point_to_plane_icp(
            src_audit,
            tgt_audit,
            nrm_audit,
            max_iterations=40,
            max_correspondence_dist=max_corr_audit,
            damping=1e-6,
            use_huber=False,
            huber_delta=0.1,
            trans_eps=1e-8,
            rot_eps=1e-8,
        )
        T_huber_final = np.asarray(res_huber_full.transform, dtype=np.float64)
        T_l2_final = np.asarray(res_l2_full.transform, dtype=np.float64)
    else:
        r_h = point_to_plane_icp_fast_numpy(
            src_audit,
            tgt_audit,
            nrm_audit,
            np.eye(4),
            max_iterations=40,
            max_correspondence_dist=max_corr_audit,
            damping=1e-6,
            use_huber=True,
            huber_delta=huber_delta_audit,
            trans_eps=1e-8,
            rot_eps=1e-8,
        )
        r_l = point_to_plane_icp_fast_numpy(
            src_audit,
            tgt_audit,
            nrm_audit,
            np.eye(4),
            max_iterations=40,
            max_correspondence_dist=max_corr_audit,
            damping=1e-6,
            use_huber=False,
            huber_delta=0.1,
            trans_eps=1e-8,
            rot_eps=1e-8,
        )
        T_huber_final = r_h["transform"]
        T_l2_final = r_l["transform"]

    huber_rot_err, huber_trans_err = _pose_errors(T_huber_final)
    l2_rot_err, l2_trans_err = _pose_errors(T_l2_final)

    # Trace exact per-iteration curve (k = 0 .. 14) for Panel (b)
    n_trace_steps = 14
    trace_curves: dict[str, list[float]] = {
        "huber_trans_err_m": [],
        "huber_rot_err_rad": [],
        "huber_inlier_rmse_m": [],
        "l2_trans_err_m": [],
        "l2_rot_err_rad": [],
        "l2_inlier_rmse_m": [],
    }
    T_cur_h = np.eye(4, dtype=np.float64)
    T_cur_l = np.eye(4, dtype=np.float64)

    for step_k in range(n_trace_steps + 1):
        rh, th = _pose_errors(T_cur_h)
        rl, tl = _pose_errors(T_cur_l)
        trace_curves["huber_rot_err_rad"].append(max(rh, 1e-8))
        trace_curves["huber_trans_err_m"].append(max(th, 1e-8))
        trace_curves["huber_inlier_rmse_m"].append(max(_true_inlier_rmse(T_cur_h), 1e-8))
        trace_curves["l2_rot_err_rad"].append(max(rl, 1e-8))
        trace_curves["l2_trans_err_m"].append(max(tl, 1e-8))
        trace_curves["l2_inlier_rmse_m"].append(max(_true_inlier_rmse(T_cur_l), 1e-8))

        if step_k == n_trace_steps:
            break
        if not self_test:
            step_h = pgo.point_to_plane_icp(
                src_audit,
                tgt_audit,
                nrm_audit,
                init_transform=T_cur_h,
                max_iterations=1,
                max_correspondence_dist=max_corr_audit,
                damping=1e-6,
                use_huber=True,
                huber_delta=huber_delta_audit,
                trans_eps=1e-12,
                rot_eps=1e-12,
            )
            step_l = pgo.point_to_plane_icp(
                src_audit,
                tgt_audit,
                nrm_audit,
                init_transform=T_cur_l,
                max_iterations=1,
                max_correspondence_dist=max_corr_audit,
                damping=1e-6,
                use_huber=False,
                huber_delta=0.1,
                trans_eps=1e-12,
                rot_eps=1e-12,
            )
            T_cur_h = np.asarray(step_h.transform, dtype=np.float64)
            T_cur_l = np.asarray(step_l.transform, dtype=np.float64)
        else:
            step_h_np = point_to_plane_icp_fast_numpy(
                src_audit,
                tgt_audit,
                nrm_audit,
                T_cur_h,
                max_iterations=1,
                max_correspondence_dist=max_corr_audit,
                damping=1e-6,
                use_huber=True,
                huber_delta=huber_delta_audit,
                trans_eps=1e-12,
                rot_eps=1e-12,
            )
            step_l_np = point_to_plane_icp_fast_numpy(
                src_audit,
                tgt_audit,
                nrm_audit,
                T_cur_l,
                max_iterations=1,
                max_correspondence_dist=max_corr_audit,
                damping=1e-6,
                use_huber=False,
                huber_delta=0.1,
                trans_eps=1e-12,
                rot_eps=1e-12,
            )
            T_cur_h = step_h_np["transform"]
            T_cur_l = step_l_np["transform"]

    audit_d_pass = (
        huber_rot_err < 1e-4
        and huber_trans_err < 1e-4
        and l2_trans_err > 0.05
    )

    all_passed = bool(audit_a_pass and audit_b_pass and audit_c_pass and audit_d_pass)
    audit_report = {
        "all_passed": all_passed,
        "voxel_downsampling": {
            "passed": audit_a_pass,
            "n_input_points": int(pts_1m.shape[0]),
            "n_occupied_voxels": int(cpp_vox_mt.points.shape[0]),
            "centroid_max_abs_error_m": centroid_max_err,
            "intensity_max_abs_error": intensity_max_err,
            "raw_to_voxel_roundtrip_rate": roundtrip_match_rate,
            "single_vs_multithread_bitwise_identical": mt_1t_bitwise_identical,
            "zero_copy_buffer_verified": zero_copy_ok,
        },
        "neighborhood_normals_and_sor": {
            "passed": audit_b_pass,
            "normal_max_l2_error_local": normal_l2_err_local,
            "normal_max_l2_error_utm_1e6": normal_l2_err_utm,
            "normal_max_angular_error_utm_rad": normal_ang_err_utm_rad,
            "utm_offset_xyz_m": utm_offset.tolist(),
            "utm_mean_planarity": round(planarity_utm_mean, 6),
            "sor_knn_mean_dist_max_abs_error_m": sor_max_dist_diff,
            "sor_inlier_mask_exact_match": sor_mask_exact,
        },
        "csf_and_idw_dem": {
            "passed": audit_c_pass,
            "ground_f1_strict_terrain": round(csf_f1_strict, 6),
            "ground_accuracy_strict_terrain": round(csf_acc_strict, 6),
            "ground_f1_trackbed_surface": round(csf_f1_surface, 6),
            "ground_accuracy_trackbed_surface": round(csf_acc_surface, 6),
            "idw_dem_rmse_vs_analytical_m": round(dem_rmse_m, 6),
            "idw_dem_mae_vs_analytical_m": round(dem_mae_m, 6),
            "dem_shape": [int(dem_elev.shape[0]), int(dem_elev.shape[1])],
        },
        "point_to_plane_huber_icp": {
            "passed": audit_d_pass,
            "outlier_corruption_ratio": 0.20,
            "huber_delta": huber_delta_audit,
            "huber_rotation_error_rad": huber_rot_err,
            "huber_translation_error_m": huber_trans_err,
            "unweighted_l2_rotation_error_rad": l2_rot_err,
            "unweighted_l2_translation_error_m": l2_trans_err,
            "huber_vs_l2_translation_improvement_factor": round(
                l2_trans_err / max(huber_trans_err, 1e-12), 1
            ),
            "convergence_trace": trace_curves,
        },
    }

    if not all_passed:
        raise RuntimeError(
            "Accuracy audit failed one or more thresholds:\n"
            + json.dumps(audit_report, indent=2)
        )

    # Extract Panel (a) longitudinal corridor visualization bundle (lightweight arrays)
    u_lat = pts_1m[:, 1] - corridor_center_y(pts_1m[:, 0])
    # Select representative corridor longitudinal band capturing track/wires + south/north buildings & trees
    band_track = np.abs(u_lat) <= 3.6
    band_side = (np.abs(u_lat) >= 16.0) & (np.abs(u_lat) <= 26.0)
    slice_mask = (np.abs(pts_1m[:, 0]) <= 185.0) & (band_track | band_side)
    slice_idx = np.flatnonzero(slice_mask)
    rng_vis = np.random.default_rng(seed + 303)
    if slice_idx.size > 38_000:
        slice_idx = rng_vis.choice(slice_idx, size=38_000, replace=False)

    # Cloth longitudinal profile along side-bench u = +20.8 m (passes directly beneath buildings & trees!)
    prof_x = np.linspace(-185.0, 185.0, 420, dtype=np.float64)
    prof_y_bench = corridor_center_y(prof_x) + 20.8
    prof_z_gt = analytical_ground_z(prof_x, prof_y_bench)

    # Sample CSF cloth along (prof_x, prof_y_bench)
    side_pts = np.abs(u_lat - 20.8) <= 2.2
    sx_b = pts_1m[side_pts, 0]
    sc_b = cloth_heights[side_pts]
    bins = np.linspace(-185.0, 185.0, 186)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_id = np.clip(np.digitize(sx_b, bins) - 1, 0, len(bin_centers) - 1)
    cloth_prof_z = np.empty_like(bin_centers)
    for b_k in range(len(bin_centers)):
        vals = sc_b[bin_id == b_k]
        cloth_prof_z[b_k] = (
            float(np.median(vals))
            if vals.size > 0
            else float(
                analytical_ground_z(
                    np.array([bin_centers[b_k]]),
                    np.array([corridor_center_y(bin_centers[b_k]) + 20.8]),
                )[0]
            )
        )

    vis_bundle = {
        "slice_x": pts_1m[slice_idx, 0],
        "slice_z_rel": pts_1m[slice_idx, 2] - trackbed_z(pts_1m[slice_idx, 0]),
        "slice_labels": lbl_1m[slice_idx],
        "slice_pred_ground": pred_ground[slice_idx],
        "cloth_bin_x": bin_centers,
        "cloth_prof_z_rel": cloth_prof_z - trackbed_z(bin_centers),
        "bench_gt_x": prof_x,
        "bench_gt_z_rel": prof_z_gt - trackbed_z(prof_x),
        "dem_elev": dem_elev,
        "dem_xc": dem_xc,
        "dem_yc": dem_yc,
    }
    return audit_report, vis_bundle


# ==============================================================================
# Multi-Scale Benchmark Orchestrator (1,000,000 & 5,000,000 Points)
# ==============================================================================
def _prepare_icp_pair(
    points: np.ndarray,
    seed: int,
    self_test: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build realistic repeat-pass corridor ICP pair (source, target, target_normals, init_T)."""
    se3_exp_numpy = _load_numpy_baseline().se3_exp_numpy

    tgt = points
    if not self_test:
        import pc_geo_ops as pgo

        feat = pgo.compute_geometric_features(tgt, radius=0.50, max_nn=30, num_threads=0)
        nrm = np.asarray(feat.normals, dtype=np.float64).copy()
    else:
        nrm = analytical_ground_normals(tgt[:, 0], tgt[:, 1])

    # Ensure every target point has a valid unit normal for Open3D PointToPlane ICP
    norms = np.linalg.norm(nrm, axis=1)
    bad = norms < 1e-6
    if np.any(bad):
        nrm[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nrm = np.ascontiguousarray(nrm, dtype=np.float64)

    rng = np.random.default_rng(seed + 505)
    xi_bench = np.array([0.015, -0.012, 0.020, 0.22, -0.18, 0.14], dtype=np.float64)
    T_gt = se3_exp_numpy(xi_bench)
    T_inv = np.linalg.inv(T_gt)

    src = (tgt @ T_inv[:3, :3].T) + T_inv[:3, 3]
    # Add realistic 5% dynamic/multipath outlier perturbation + 4 mm LiDAR range jitter
    src += rng.normal(0.0, 0.004, size=src.shape)
    n_out = int(0.05 * src.shape[0])
    out_i = rng.choice(src.shape[0], size=n_out, replace=False)
    src[out_i] += rng.normal(0.0, 0.35, size=(n_out, 3))
    src = np.ascontiguousarray(src, dtype=np.float64)
    init_T = np.eye(4, dtype=np.float64)
    return src, tgt, nrm, init_T


def _numpy_calibrated_n(operator: str, target_scale_n: int) -> int:
    """Return exact un-extrapolated point count N for Pure Python / NumPy baselines."""
    if operator in ("voxel_downsample", "csf_filter_and_dem"):
        return target_scale_n
    if operator == "compute_geometric_features":
        return min(target_scale_n, 1_000_000)
    # SOR (k=20) & iterative 15-step ICP use calibrated 200,000 points in pure NumPy
    return min(target_scale_n, 200_000)


def run_benchmark_scale(
    scale_label: str,
    scale_n: int,
    dataset: dict[str, np.ndarray],
    omp_threads: int,
    warmup: int,
    repeats: int,
    seed: int,
    self_test: bool = False,
    icp_max_iters: int = 15,
) -> dict[str, Any]:
    """Benchmark all 5 operators x 4 comparison groups at `scale_n` in isolated subprocesses."""
    pts = dataset["points"]
    inten = dataset["intensities"]
    print(f"\n[Benchmark {scale_label}] Preparing ICP normals & binary buffers (N = {scale_n:,})...")
    icp_src, icp_tgt, icp_nrm, icp_init = _prepare_icp_pair(pts, seed=seed, self_test=self_test)

    needed_sizes = sorted(
        {
            scale_n,
            _numpy_calibrated_n("compute_geometric_features", scale_n),
            _numpy_calibrated_n("statistical_outlier_removal", scale_n),
        }
    )

    scale_results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix=f"pc_geo_ops_{scale_label}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        np.save(tmp_dir / "icp_init.npy", icp_init)
        for sz in needed_sizes:
            np.save(tmp_dir / f"n{sz}_points.npy", np.ascontiguousarray(pts[:sz]))
            np.save(tmp_dir / f"n{sz}_intensities.npy", np.ascontiguousarray(inten[:sz]))
            np.save(tmp_dir / f"n{sz}_icp_src.npy", np.ascontiguousarray(icp_src[:sz]))
            np.save(tmp_dir / f"n{sz}_icp_tgt.npy", np.ascontiguousarray(icp_tgt[:sz]))
            np.save(tmp_dir / f"n{sz}_icp_nrm.npy", np.ascontiguousarray(icp_nrm[:sz]))

        # Free parent ICP temporaries before spawning 5M subprocesses
        del icp_src, icp_tgt, icp_nrm
        gc.collect()

        for op_key, _ in OPERATORS:
            scale_results[op_key] = {"backends": {}, "speedups": {}}
            for be_key, be_title in BACKENDS:
                eff_n = (
                    _numpy_calibrated_n(op_key, scale_n)
                    if be_key == "pure_numpy"
                    else scale_n
                )
                # Keep multi-second Pure NumPy repeats lean while C++ gets full repeats
                eff_warmup = (
                    0
                    if (be_key == "pure_numpy" and op_key != "voxel_downsample")
                    else warmup
                )
                eff_repeats = (
                    min(repeats, 2)
                    if (be_key == "pure_numpy" and op_key != "voxel_downsample")
                    else repeats
                )

                spec = {
                    "scale_label": scale_label,
                    "operator": op_key,
                    "backend": be_key,
                    "data_dir": str(tmp_dir),
                    "n_points": eff_n,
                    "warmup": eff_warmup,
                    "repeats": eff_repeats,
                    "omp_threads": omp_threads,
                    "self_test": self_test,
                    "icp_max_iters": icp_max_iters,
                }
                res = _invoke_single_case(spec)
                scale_results[op_key]["backends"][be_key] = res

                if res["supported"]:
                    print(
                        f"  {scale_label} | {op_key:<28s} | {be_title:<29s} | "
                        f"N={res['n_points']:>9,d} | {res['median_latency_ms']:>8.2f} ms | "
                        f"RSS +{res['peak_rss_delta_mb']:>6.1f} MB"
                    )
                else:
                    print(
                        f"  {scale_label} | {op_key:<28s} | {be_title:<29s} | {res['status']}"
                    )

            # Compute exact same-N speedups & measured throughput speedups
            b_map = scale_results[op_key]["backends"]
            mt = b_map["pc_geo_ops_mt"]
            st = b_map["pc_geo_ops_1t"]
            o3d_r = b_map["open3d"]
            np_r = b_map["pure_numpy"]

            mt_vs_1t = (
                round(st["median_latency_ms"] / max(mt["median_latency_ms"], 1e-6), 3)
                if (mt["supported"] and st["supported"])
                else None
            )
            mt_vs_o3d = (
                round(o3d_r["median_latency_ms"] / max(mt["median_latency_ms"], 1e-6), 3)
                if (mt["supported"] and o3d_r["supported"])
                else None
            )
            same_n_vs_numpy = (
                round(np_r["median_latency_ms"] / max(mt["median_latency_ms"], 1e-6), 3)
                if (
                    mt["supported"]
                    and np_r["supported"]
                    and np_r["n_points"] == mt["n_points"]
                )
                else None
            )
            tput_vs_numpy = (
                round(
                    mt["throughput_mpts_per_sec"]
                    / max(np_r["throughput_mpts_per_sec"], 1e-9),
                    3,
                )
                if (mt["supported"] and np_r["supported"])
                else None
            )
            parallel_eff_pct = (
                round(100.0 * mt_vs_1t / max(omp_threads, 1), 1)
                if mt_vs_1t is not None
                else None
            )

            scale_results[op_key]["speedups"] = {
                "mt_vs_1t_same_n": mt_vs_1t,
                "openmp_parallel_efficiency_pct": parallel_eff_pct,
                "mt_vs_open3d_same_n": mt_vs_o3d,
                "mt_vs_numpy_same_n": same_n_vs_numpy,
                "mt_vs_numpy_throughput_ratio": tput_vs_numpy,
            }

    return {
        "target_n_points": scale_n,
        "operators": scale_results,
    }


# ==============================================================================
# Publication-Grade 300 DPI 2x2 Multi-Panel Visualization Renderer
# ==============================================================================
def render_benchmark_figure(
    report: dict[str, Any],
    vis_bundle: dict[str, Any],
    out_fig: Path,
) -> None:
    """Render a crisp 300 DPI 2x2 showcase figure with zero text overlap or clipping."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
        }
    )

    fig = plt.figure(figsize=(15.5, 10.5), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.955,
        top=0.910,
        bottom=0.075,
        hspace=0.33,
        wspace=0.23,
    )

    prov = report["provenance"]
    audit = report["accuracy_audit"]
    omp_t = int(prov.get("omp_max_threads", 1))
    cpu_short = str(prov.get("cpu_model", "Linux x86_64"))
    if len(cpu_short) > 34:
        cpu_short = cpu_short[:31] + "..."

    fig.suptitle(
        f"pc-geo-ops — C++17 / OpenMP / Eigen 3D LiDAR Geometry Engine Benchmark & Audit "
        f"({cpu_short}, {omp_t} OMP Threads)",
        fontsize=11.6,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )

    # --------------------------------------------------------------------------
    # Panel (a): CSF Ground vs Off-Ground Separation Profile + IDW DEM Inset
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sx = vis_bundle["slice_x"]
    sz = vis_bundle["slice_z_rel"]
    slbl = vis_bundle["slice_labels"]
    spred = vis_bundle["slice_pred_ground"]

    m_gnd = spred == 1
    m_bldg = (spred == 0) & (slbl == CLASS_BUILDING)
    m_tree = (spred == 0) & (slbl == CLASS_TREE)
    m_rail_wire = (spred == 0) & ((slbl == CLASS_CATENARY_MAST) | (slbl == CLASS_RAIL))
    m_out = (spred == 0) & (slbl == CLASS_OUTLIER)

    ax_a.scatter(
        sx[m_gnd],
        sz[m_gnd],
        s=0.9,
        c="#0D9488",
        alpha=0.50,
        label="CSF Classified Ground",
        rasterized=True,
    )
    ax_a.scatter(
        sx[m_tree],
        sz[m_tree],
        s=1.1,
        c="#16A34A",
        alpha=0.65,
        label="Off-Ground: Tree Canopies",
        rasterized=True,
    )
    ax_a.scatter(
        sx[m_bldg],
        sz[m_bldg],
        s=1.5,
        c="#DC2626",
        alpha=0.82,
        label="Off-Ground: Buildings",
        rasterized=True,
    )
    ax_a.scatter(
        sx[m_rail_wire],
        sz[m_rail_wire],
        s=1.3,
        c="#2563EB",
        alpha=0.82,
        label="Off-Ground: Wires & Masts",
        rasterized=True,
    )
    if np.any(m_out):
        ax_a.scatter(
            sx[m_out],
            sz[m_out],
            s=6.0,
            marker="x",
            linewidths=0.6,
            c="#9333EA",
            alpha=0.75,
            label="Aerial Sensor Outliers",
            rasterized=True,
        )

    cx = vis_bundle["cloth_bin_x"]
    cz = vis_bundle["cloth_prof_z_rel"]
    ax_a.fill_between(
        cx,
        cz - 0.48,
        cz + 0.48,
        color="#F59E0B",
        alpha=0.18,
        zorder=4,
    )
    ax_a.plot(
        cx,
        cz,
        color="#B45309",
        linewidth=2.1,
        zorder=5,
        label="Draped CSF Cloth",
    )

    csf_metrics = audit["csf_and_idw_dem"]
    ax_a.set_title(
        f"(a) CSF Ground Separation & 0.5 m IDW DEM "
        f"(F1 = {csf_metrics['ground_f1_strict_terrain']*100:.2f}%, "
        f"DEM RMSE = {csf_metrics['idw_dem_rmse_vs_analytical_m']*100:.2f} cm)",
        fontsize=10.3,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=7,
    )
    ax_a.set_xlabel("Corridor Longitudinal Station X (m)", fontsize=9.2, color="#1E293B")
    ax_a.set_ylabel("Height Rel. to Trackbed (m)", fontsize=9.2, color="#1E293B")
    ax_a.set_xlim(-186.0, 186.0)
    ax_a.set_ylim(-5.6, 20.5)
    ax_a.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)
    ax_a.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.1,
        markerscale=3.0,
        handletextpad=0.35,
        columnspacing=0.75,
        framealpha=0.95,
        edgecolor="#CBD5E1",
    )

    # Soft white backing card behind top-right DEM inset so inset ticks never collide with points
    ax_bg = ax_a.inset_axes([0.585, 0.595, 0.405, 0.390])
    ax_bg.set_facecolor("white")
    ax_bg.patch.set_alpha(0.92)
    ax_bg.set_xticks([])
    ax_bg.set_yticks([])
    for sp_side in ax_bg.spines.values():
        sp_side.set_edgecolor("#CBD5E1")
        sp_side.set_linewidth(0.7)

    # Embedded 2D IDW DEM Plan-View Raster Inset in open upper-right sky region
    ax_ins = ax_a.inset_axes([0.640, 0.675, 0.330, 0.270])
    dem_elev = vis_bundle["dem_elev"]
    d_xc = vis_bundle["dem_xc"]
    d_yc = vis_bundle["dem_yc"]
    im = ax_ins.imshow(
        dem_elev,
        origin="lower",
        extent=[float(d_xc[0]), float(d_xc[-1]), float(d_yc[0]), float(d_yc[-1])],
        aspect="auto",
        cmap="terrain",
        interpolation="nearest",
    )
    ax_ins.set_title(
        "IDW DEM Plan View (Z, m)",
        fontsize=7.3,
        fontweight="bold",
        color="#0F172A",
        pad=2.5,
    )
    ax_ins.tick_params(labelsize=6.3, length=2, pad=1.5)
    cbar = fig.colorbar(im, ax=ax_ins, fraction=0.045, pad=0.025)
    cbar.ax.tick_params(labelsize=6.0, length=2)

    # --------------------------------------------------------------------------
    # Panel (b): Point-to-Plane ICP Convergence Curve (20% Gross Outliers, Log Scale)
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    icp_audit = audit["point_to_plane_huber_icp"]
    trace = icp_audit["convergence_trace"]
    iters = np.arange(len(trace["huber_trans_err_m"]))

    ax_b.axhspan(1e-8, 1e-4, color="#DCFCE7", alpha=0.45, zorder=0)
    ax_b.axhline(
        1e-4,
        color="#15803D",
        linestyle="--",
        linewidth=1.1,
        zorder=1,
        label="Audit Target (< 1e-4 m / rad)",
    )

    ax_b.semilogy(
        iters,
        trace["huber_trans_err_m"],
        "-o",
        color="#0284C7",
        linewidth=2.1,
        markersize=4.5,
        label="Huber se(3): Pose ||Δt||₂ (m)",
    )
    ax_b.semilogy(
        iters,
        trace["huber_rot_err_rad"],
        "--s",
        color="#0D9488",
        linewidth=1.8,
        markersize=4.0,
        label="Huber se(3): Rotation Δθ (rad)",
    )
    ax_b.semilogy(
        iters,
        trace["huber_inlier_rmse_m"],
        ":^",
        color="#1D4ED8",
        linewidth=1.7,
        markersize=4.2,
        label="Huber se(3): True-Inlier RMSE (m)",
    )
    ax_b.semilogy(
        iters,
        trace["l2_trans_err_m"],
        "-D",
        color="#DC2626",
        linewidth=2.0,
        markersize=4.2,
        label="Unweighted L2: Pose ||Δt||₂ (m)",
    )
    ax_b.semilogy(
        iters,
        trace["l2_inlier_rmse_m"],
        "--v",
        color="#EA580C",
        linewidth=1.7,
        markersize=4.0,
        label="Unweighted L2: True-Inlier RMSE (m)",
    )

    ax_b.set_title(
        "(b) Point-to-Plane se(3) ICP Convergence Under 20% Gross Outliers",
        fontsize=10.3,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=7,
    )
    ax_b.set_xlabel("Gauss-Newton / IRLS Iteration k", fontsize=9.2, color="#1E293B")
    ax_b.set_ylabel("Pose Error & Surface RMSE (log scale)", fontsize=9.2, color="#1E293B")
    ax_b.set_xlim(-0.3, float(iters[-1]) + 0.4)
    ax_b.set_ylim(3e-8, 2.5e0)
    ax_b.set_xticks(iters)
    ax_b.grid(True, which="both", linestyle="--", linewidth=0.45, alpha=0.45)
    ax_b.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.56),
        fontsize=7.7,
        framealpha=0.94,
        edgecolor="#CBD5E1",
    )

    summary_txt = (
        f"Converged Huber IRLS:\n"
        f"  ||Δt||₂ = {icp_audit['huber_translation_error_m']:.2e} m\n"
        f"  Δθ     = {icp_audit['huber_rotation_error_rad']:.2e} rad\n"
        f"Unweighted L2 Stalled:\n"
        f"  ||Δt||₂ = {icp_audit['unweighted_l2_translation_error_m']:.3f} m "
        f"({icp_audit['huber_vs_l2_translation_improvement_factor']:.0f}× worse)"
    )
    ax_b.text(
        0.03,
        0.05,
        summary_txt,
        transform=ax_b.transAxes,
        fontsize=7.5,
        verticalalignment="bottom",
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#F8FAFC",
            "edgecolor": "#94A3B8",
            "alpha": 0.94,
        },
    )

    # --------------------------------------------------------------------------
    # Panel (c): 5,000,000-Point (& 1,000,000-Point) Operator Latency & Speedup
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ops_5m = report["benchmarks"]["scale_5m"]["operators"]
    ops_1m = report["benchmarks"]["scale_1m"]["operators"]
    target_5m_n = int(report["benchmarks"]["scale_5m"].get("target_n_points", 5_000_000))
    target_1m_n = int(report["benchmarks"]["scale_1m"].get("target_n_points", 1_000_000))

    x_centers = np.arange(len(OPERATORS), dtype=np.float64)
    bar_w = 0.19
    offsets_4 = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64) * bar_w
    be_colors = {
        "pure_numpy": "#94A3B8",
        "open3d": "#F59E0B",
        "pc_geo_ops_1t": "#3B82F6",
        "pc_geo_ops_mt": "#0F766E",
    }

    max_ms = 100.0
    min_ms = 1e9
    na_positions_c: list[float] = []
    for b_idx, (be_key, be_label) in enumerate(BACKENDS):
        vals_5m: list[float] = []
        pos_list: list[float] = []
        hatches: list[str] = []
        sub_tags: list[tuple[float, float, str]] = []
        pts_1m_x: list[float] = []
        pts_1m_y: list[float] = []

        for op_i, (op_key, _) in enumerate(OPERATORS):
            xpos = float(x_centers[op_i] + offsets_4[b_idx])
            entry_5 = ops_5m[op_key]["backends"][be_key]
            entry_1 = ops_1m[op_key]["backends"][be_key]

            if not entry_5["supported"]:
                na_positions_c.append(xpos)
                continue

            v5 = float(entry_5["median_latency_ms"])
            n5 = int(entry_5["n_points"])
            max_ms = max(max_ms, v5)
            min_ms = min(min_ms, v5)
            vals_5m.append(v5)
            pos_list.append(xpos)

            if n5 < target_5m_n:
                hatches.append("///")
                tag_n = "@1M" if n5 == 1_000_000 else f"@{n5 // 1000}k"
                sub_tags.append((xpos, v5, tag_n))
            else:
                hatches.append("")

            if entry_1["supported"] and int(entry_1["n_points"]) == target_1m_n and n5 == target_5m_n:
                v1 = float(entry_1["median_latency_ms"])
                min_ms = min(min_ms, v1)
                pts_1m_x.append(xpos)
                pts_1m_y.append(v1)

        bars = ax_c.bar(
            pos_list,
            vals_5m,
            width=bar_w * 0.92,
            color=be_colors[be_key],
            edgecolor="#1E293B",
            linewidth=0.65,
            label=be_label,
            zorder=3,
        )
        for bar_patch, h_pat in zip(bars, hatches):
            if h_pat:
                bar_patch.set_hatch(h_pat)

        for tx, ty, t_lbl in sub_tags:
            ax_c.text(
                tx - 0.015,
                ty * 1.15,
                t_lbl,
                ha="center",
                va="bottom",
                fontsize=6.0,
                fontweight="bold",
                color="#334155",
                zorder=7,
                bbox={
                    "boxstyle": "round,pad=0.10",
                    "facecolor": "white",
                    "edgecolor": "#CBD5E1",
                    "alpha": 0.94,
                },
            )

        if pts_1m_x:
            ax_c.scatter(
                pts_1m_x,
                pts_1m_y,
                s=22,
                 facecolors="white",
                edgecolors="#0F172A",
                marker="D",
                linewidths=0.9,
                zorder=5,
                label="◇ = 1M-pt Latency" if b_idx == 3 else None,
            )

    # Annotate exact speedup badges above pc_geo_ops (OpenMP MT) bars
    for op_i, (op_key, _) in enumerate(OPERATORS):
        sp = ops_5m[op_key]["speedups"]
        mt_e = ops_5m[op_key]["backends"]["pc_geo_ops_mt"]
        if not mt_e["supported"]:
            continue
        xpos_mt = float(x_centers[op_i] + offsets_4[3])
        y_mt = float(mt_e["median_latency_ms"])

        if sp["mt_vs_open3d_same_n"] is not None:
            badge = f"{sp['mt_vs_open3d_same_n']:.1f}×\nvs O3D"
        elif sp["mt_vs_numpy_same_n"] is not None:
            badge = f"{sp['mt_vs_numpy_same_n']:.1f}×\nvs NumPy"
        elif sp["mt_vs_numpy_throughput_ratio"] is not None:
            badge = f"{sp['mt_vs_numpy_throughput_ratio']:.0f}×\npts/s"
        else:
            badge = ""

        if badge:
            ax_c.text(
                xpos_mt + 0.015,
                y_mt * 1.18,
                badge,
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold",
                color="#0F766E",
                linespacing=0.95,
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": "white",
                    "edgecolor": "#99F6E4",
                    "alpha": 0.92,
                },
            )

    y_min_c = max(1.0, min_ms * 0.45)
    for xpos_na in na_positions_c:
        ax_c.text(
            xpos_na,
            y_min_c * 1.22,
            "N/A (No O3D)",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#B45309",
            rotation=90,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#FFFBEB",
                "edgecolor": "#FDE68A",
                "alpha": 0.94,
            },
        )

    ax_c.set_yscale("log")
    ax_c.set_ylim(y_min_c, max_ms * 20.0)
    ax_c.set_xticks(x_centers)
    ax_c.set_xticklabels([lbl for _, lbl in OPERATORS], fontsize=8.4)
    ax_c.set_ylabel("Median Wall-Clock Latency (ms, log scale)", fontsize=9.2, color="#1E293B")
    ax_c.set_title(
        "(c) 5,000,000-Point (& 1M ◇) Latency & Speedup (hatched = calibrated sub-5M NumPy N)",
        fontsize=10.1,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=7,
    )
    ax_c.grid(True, axis="y", which="both", linestyle="--", linewidth=0.45, alpha=0.5, zorder=0)
    ax_c.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.3,
        framealpha=0.93,
        edgecolor="#CBD5E1",
    )

    # --------------------------------------------------------------------------
    # Panel (d): Peak Physical RSS Memory Overhead (MB) & Multi-Core Scaling
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d2 = ax_d.twinx()

    max_rss = 150.0
    for b_idx, (be_key, be_label) in enumerate(BACKENDS):
        rss_vals: list[float] = []
        rss_pos: list[float] = []
        rss_hatches: list[str] = []

        for op_i, (op_key, _) in enumerate(OPERATORS):
            xpos = float(x_centers[op_i] + offsets_4[b_idx])
            entry_5 = ops_5m[op_key]["backends"][be_key]
            if not entry_5["supported"] or entry_5["peak_rss_delta_mb"] is None:
                ax_d.text(
                    xpos,
                    4.0,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color="#B45309",
                    rotation=90,
                )
                continue
            r_mb = max(float(entry_5["peak_rss_delta_mb"]), 1.0)
            max_rss = max(max_rss, r_mb)
            rss_vals.append(r_mb)
            rss_pos.append(xpos)
            rss_hatches.append("///" if int(entry_5["n_points"]) < target_5m_n else "")

        bars_d = ax_d.bar(
            rss_pos,
            rss_vals,
            width=bar_w * 0.92,
            color=be_colors[be_key],
            edgecolor="#1E293B",
            linewidth=0.65,
            alpha=0.88,
            zorder=2,
        )
        for bp, hp in zip(bars_d, rss_hatches):
            if hp:
                bp.set_hatch(hp)

    # Raw 5M (N, 3) float64 point array reference (5e6 * 24 / 1024^2 = 114.44 MiB)
    ax_d.axhline(
        114.44,
        color="#475569",
        linestyle=":",
        linewidth=1.15,
        zorder=4,
    )
    ax_d.text(
        4.42,
        114.44,
        "Raw 5M XYZ (114 MB)",
        ha="right",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#334155",
        zorder=5,
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.93,
        },
    )

    # Multi-core parallel speedup curve (1T / OpenMP MT) on secondary axis
    sp_vals: list[float] = []
    eff_vals: list[float] = []
    for op_key, _ in OPERATORS:
        sp = ops_5m[op_key]["speedups"]
        s_v = float(sp["mt_vs_1t_same_n"] or 1.0)
        e_v = float(sp["openmp_parallel_efficiency_pct"] or 100.0)
        sp_vals.append(s_v)
        eff_vals.append(e_v)

    line_sp = ax_d2.plot(
        x_centers,
        sp_vals,
        "-o",
        color="#BE123C",
        linewidth=2.2,
        markersize=6.0,
        markerfacecolor="white",
        markeredgewidth=1.8,
        zorder=6,
        label=f"OpenMP Speedup 1T→{omp_t}T (×)",
    )
    for xi, sv, ev in zip(x_centers, sp_vals, eff_vals):
        ax_d2.annotate(
            f"{sv:.2f}× ({ev:.0f}%)",
            xy=(xi, sv),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#9F1239",
            zorder=8,
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "#FECDD3",
                "alpha": 0.95,
            },
        )

    ax_d.set_ylim(0.0, max_rss * 1.38)
    ax_d2.set_ylim(0.0, max(max(sp_vals) * 1.45, float(omp_t) * 1.18, 2.2))
    ax_d.set_xticks(x_centers)
    ax_d.set_xticklabels([lbl for _, lbl in OPERATORS], fontsize=8.4)
    ax_d.set_ylabel("Isolated Subprocess Peak RSS Overhead (MB)", fontsize=9.2, color="#1E293B")
    ax_d2.set_ylabel(
        f"OpenMP Multi-Core Speedup (1T → {omp_t}T, ×)",
        fontsize=9.2,
        color="#9F1239",
    )
    ax_d2.tick_params(axis="y", colors="#9F1239")
    ax_d.set_title(
        f"(d) Isolated Peak Physical RSS Overhead (VmHWM Δ) & {omp_t}-Thread Scaling",
        fontsize=10.1,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=7,
    )
    ax_d.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.5, zorder=0)

    legend_handles = [
        Patch(facecolor=be_colors["pure_numpy"], edgecolor="#1E293B", label="Pure Python / NumPy"),
        Patch(facecolor=be_colors["open3d"], edgecolor="#1E293B", label="Open3D (C++)"),
        Patch(facecolor=be_colors["pc_geo_ops_1t"], edgecolor="#1E293B", label="pc_geo_ops (1T)"),
        Patch(facecolor=be_colors["pc_geo_ops_mt"], edgecolor="#1E293B", label="pc_geo_ops (OpenMP MT)"),
        line_sp[0],
    ]
    ax_d.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        fontsize=7.2,
        framealpha=0.93,
        edgecolor="#CBD5E1",
    )

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"\n[Figure Saved] {out_fig} ({out_fig.stat().st_size // 1024} KB, 300 DPI)")


# ==============================================================================
# Main CLI Entry Point
# ==============================================================================
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Colab 1M-5M 3D LiDAR benchmark harness & 300 DPI figure generator."
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default="benchmarks/colab_5m_benchmark.json",
        help="Output benchmark & provenance JSON path.",
    )
    ap.add_argument(
        "--out-fig",
        type=str,
        default="assets/pc_geo_ops_benchmarks.png",
        help="Output 300 DPI 2x2 showcase PNG path.",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup runs per operator.")
    ap.add_argument("--repeats-1m", type=int, default=3, help="Timed repeats at 1M scale.")
    ap.add_argument("--repeats-5m", type=int, default=3, help="Timed repeats at 5M scale.")
    ap.add_argument(
        "--replot-from-json",
        type=str,
        default="",
        help="Optional existing benchmark JSON to re-render the 300 DPI figure.",
    )
    ap.add_argument(
        "--refresh-memory-from-json",
        type=str,
        default="",
        help="Re-measure isolated VmHWM RSS deltas (1 pass) into existing JSON and re-render.",
    )
    ap.add_argument(
        "--self-test-render",
        action="store_true",
        help="Local pure-NumPy dry-run mode (for verifying plot layout without C++ build).",
    )
    ap.add_argument(
        "--single-case",
        type=str,
        default="",
        help=argparse.SUPPRESS,
    )
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.single_case:
        return _execute_single_case_worker(args.single_case)

    out_json = Path(args.out_json)
    out_fig = Path(args.out_fig)

    if args.refresh_memory_from_json:
        report = json.loads(Path(args.refresh_memory_from_json).read_text(encoding="utf-8"))
        omp_threads = int(report["provenance"]["omp_max_threads"])
        for scale_key, scale_label, scale_n in (
            ("scale_1m", "1M", 1_000_000),
            ("scale_5m", "5M", 5_000_000),
        ):
            print(f"\n[VmHWM Memory Audit] Synthesizing {scale_n:,} points...")
            ds = synthesize_railway_corridor(scale_n, seed=int(args.seed))
            mem_res = run_benchmark_scale(
                scale_label=scale_label,
                scale_n=scale_n,
                dataset=ds,
                omp_threads=omp_threads,
                warmup=0,
                repeats=1,
                seed=int(args.seed),
                self_test=bool(args.self_test_render),
                icp_max_iters=2,
            )
            for op_key, _ in OPERATORS:
                for be_key, _ in BACKENDS:
                    fresh = mem_res["operators"][op_key]["backends"][be_key]
                    existing = report["benchmarks"][scale_key]["operators"][op_key]["backends"][be_key]
                    if fresh["supported"] and existing["supported"]:
                        for k_mem in (
                            "peak_rss_delta_mb",
                            "vmhwm_strict_delta_mb",
                            "vmhwm_before_mb",
                            "vmhwm_after_mb",
                            "vmrss_before_mb",
                        ):
                            existing[k_mem] = fresh[k_mem]
            del ds
            gc.collect()

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[JSON Updated with VmHWM] {out_json}")
        corridor_1m = synthesize_railway_corridor(1_000_000, seed=int(args.seed))
        _, vis_bundle = run_accuracy_audit(
            corridor_1m,
            seed=int(args.seed),
            self_test=bool(args.self_test_render),
        )
        render_benchmark_figure(report, vis_bundle, out_fig)
        return 0

    if args.replot_from_json:
        report = json.loads(Path(args.replot_from_json).read_text(encoding="utf-8"))
        corridor_1m = synthesize_railway_corridor(1_000_000, seed=int(args.seed))
        _, vis_bundle = run_accuracy_audit(
            corridor_1m,
            seed=int(args.seed),
            self_test=bool(args.self_test_render),
        )
        render_benchmark_figure(report, vis_bundle, out_fig)
        return 0

    t_start = time.perf_counter()
    prov = collect_provenance(self_test=bool(args.self_test_render))
    omp_threads = int(prov["omp_max_threads"])
    print("[Provenance]", json.dumps(prov, indent=2))

    print(f"\n[Dataset] Synthesizing 1,000,000-point curved mountain-railway corridor (seed={args.seed})...")
    corridor_1m = synthesize_railway_corridor(1_000_000, seed=int(args.seed))

    print("[Audit] Running mathematical & geometric accuracy audit suite...")
    audit_report, vis_bundle = run_accuracy_audit(
        corridor_1m,
        seed=int(args.seed),
        self_test=bool(args.self_test_render),
    )
    print("  -> All accuracy audit invariants PASSED!")

    bench_1m = run_benchmark_scale(
        scale_label="1M",
        scale_n=1_000_000,
        dataset=corridor_1m,
        omp_threads=omp_threads,
        warmup=int(args.warmup),
        repeats=int(args.repeats_1m),
        seed=int(args.seed),
        self_test=bool(args.self_test_render),
    )
    del corridor_1m
    gc.collect()

    n_5m = 250_000 if args.self_test_render else 5_000_000
    print(f"\n[Dataset] Synthesizing {n_5m:,}-point curved mountain-railway corridor (seed={args.seed})...")
    corridor_5m = synthesize_railway_corridor(n_5m, seed=int(args.seed))

    bench_5m = run_benchmark_scale(
        scale_label="5M",
        scale_n=n_5m,
        dataset=corridor_5m,
        omp_threads=omp_threads,
        warmup=int(args.warmup),
        repeats=int(args.repeats_5m),
        seed=int(args.seed),
        self_test=bool(args.self_test_render),
    )
    del corridor_5m
    gc.collect()

    report = {
        "benchmark_suite": "pc_geo_ops_colab_1m_5m",
        "seed": int(args.seed),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "provenance": prov,
        "dataset_description": {
            "scene": "400 m curved mountain-railway corridor",
            "components": [
                "Undulating mountain terrain & 1:2 railway embankment slopes (68.0%, roof-occluded)",
                "Double-track 4 steel rail profiles (1.0%)",
                "Overhead contact & catenary messenger wires, droppers, and traction masts (4.5%)",
                "6 trackside buildings with gabled roofs & perimeter walls (9.5%)",
                "44 multi-crown volumetric mountain tree clusters (15.5%)",
                "Aerial multipath & 3D sensor noise outliers (1.5%)",
            ],
            "scales_points": [1_000_000, n_5m],
        },
        "accuracy_audit": audit_report,
        "benchmarks": {
            "scale_1m": bench_1m,
            "scale_5m": bench_5m,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[JSON Saved] {out_json} ({out_json.stat().st_size // 1024} KB)")

    render_benchmark_figure(report, vis_bundle, out_fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
