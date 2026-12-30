#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pc_geo_ops/csf_dem.hpp"
#include "pc_geo_ops/icp.hpp"
#include "pc_geo_ops/neighborhood.hpp"
#include "pc_geo_ops/types.hpp"
#include "pc_geo_ops/voxel_hash.hpp"

namespace py = pybind11;

namespace {

py::dict attrs_to_dict(const py::object& self_obj, std::initializer_list<const char*> names) {
    py::dict out;
    for (const char* name : names) {
        out[py::str(name)] = self_obj.attr(name);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_pc_geo_ops, m) {
    using namespace pc_geo_ops;

    m.doc() = "C++17 / OpenMP / Eigen zero-copy 3D point cloud geometry operators.";
    m.attr("__version__") = "0.1.0";

    m.attr("VOXEL_AXIS_BITS") = kVoxelAxisBits;
    m.attr("VOXEL_MAX_SPAN") = kVoxelMaxSpan;
    m.attr("VOXEL_AXIS_MASK") = kVoxelAxisMask;

    // --------------------------------------------------------------------------
    // Runtime Threading & Zero-Copy Introspection Helpers
    // --------------------------------------------------------------------------
    m.def("has_openmp", &has_openmp, "Return True if compiled with OpenMP multi-threading.");
    m.def("max_threads", &max_threads, "Return maximum OpenMP hardware thread count.");
    m.def(
        "resolve_num_threads",
        &resolve_num_threads,
        py::arg("requested") = 0,
        "Resolve effective OpenMP thread count for a requested value (<= 0 uses max_threads)."
    );

    m.def(
        "_points_data_address",
        [](const ConstPointsRef& points) -> std::uintptr_t {
            return reinterpret_cast<std::uintptr_t>(points.data());
        },
        py::arg("points"),
        "Return the data pointer seen by Eigen::Ref<const MatrixX3dRM>."
    );

    m.def(
        "_points_data_address_noconvert",
        [](const ConstPointsRef& points) -> std::uintptr_t {
            return reinterpret_cast<std::uintptr_t>(points.data());
        },
        py::arg("points").noconvert(),
        "Return zero-copy data pointer for C-contiguous float64 (N, 3) ndarray without conversion."
    );

    m.def(
        "pack_voxel_key_64",
        &pack_voxel_key_64,
        py::arg("ux"),
        py::arg("uy"),
        py::arg("uz"),
        "Pack shifted 21-bit non-negative integer coordinates into a 64-bit spatial key."
    );

    m.def(
        "unpack_voxel_key_64",
        [](std::uint64_t key) {
            std::uint64_t ux = 0;
            std::uint64_t uy = 0;
            std::uint64_t uz = 0;
            unpack_voxel_key_64(key, ux, uy, uz);
            return py::make_tuple(ux, uy, uz);
        },
        py::arg("key"),
        "Unpack a 64-bit spatial voxel key into (ux, uy, uz)."
    );

    // --------------------------------------------------------------------------
    // Operator 1: VoxelDownsampleResult & voxel_downsample
    // --------------------------------------------------------------------------
    py::class_<VoxelDownsampleResult>(m, "VoxelDownsampleResult")
        .def(py::init<>())
        .def_readonly("points", &VoxelDownsampleResult::points)
        .def_readonly("intensities", &VoxelDownsampleResult::intensities)
        .def_readonly("voxel_coords", &VoxelDownsampleResult::voxel_coords)
        .def_readonly("counts", &VoxelDownsampleResult::counts)
        .def_readonly("raw_to_voxel", &VoxelDownsampleResult::raw_to_voxel)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {"points", "intensities", "voxel_coords", "counts", "raw_to_voxel"}
            );
        })
        .def("__repr__", [](const VoxelDownsampleResult& r) {
            std::ostringstream oss;
            oss << "<VoxelDownsampleResult num_voxels=" << r.points.rows()
                << " raw_points=" << r.raw_to_voxel.size()
                << " has_intensities=" << (r.intensities.size() > 0 ? "True" : "False") << ">";
            return oss.str();
        });

    m.def(
        "voxel_downsample",
        &voxel_downsample,
        py::arg("points"),
        py::arg("voxel_size"),
        py::arg("intensities") = VectorXd(),
        py::arg("num_threads") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "Collision-free 64-bit spatial voxel hashing downsampling with inverse mapping."
    );

    m.def(
        "voxel_downsample",
        [](const ConstPointsRef& points, double voxel_size, py::none, int num_threads) {
            py::gil_scoped_release release;
            return voxel_downsample(points, voxel_size, VectorXd(), num_threads);
        },
        py::arg("points"),
        py::arg("voxel_size"),
        py::arg("intensities"),
        py::arg("num_threads") = 0,
        "Collision-free 64-bit spatial voxel hashing downsampling (intensities=None)."
    );

    // --------------------------------------------------------------------------
    // Operator 2: SORResult, GeometricFeaturesResult, neighborhood operators
    // --------------------------------------------------------------------------
    py::class_<SORResult>(m, "SORResult")
        .def(py::init<>())
        .def_readonly("filtered_points", &SORResult::filtered_points)
        .def_readonly("inlier_mask", &SORResult::inlier_mask)
        .def_readonly("inlier_indices", &SORResult::inlier_indices)
        .def_readonly("mean_distances", &SORResult::mean_distances)
        .def_readonly("global_mean", &SORResult::global_mean)
        .def_readonly("global_std", &SORResult::global_std)
        .def_readonly("distance_threshold", &SORResult::distance_threshold)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "filtered_points",
                    "inlier_mask",
                    "inlier_indices",
                    "mean_distances",
                    "global_mean",
                    "global_std",
                    "distance_threshold",
                }
            );
        })
        .def("__repr__", [](const SORResult& r) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4)
                << "<SORResult inliers=" << r.filtered_points.rows() << "/"
                << r.inlier_mask.size() << " mean=" << r.global_mean
                << " std=" << r.global_std << " threshold=" << r.distance_threshold << ">";
            return oss.str();
        });

    py::class_<GeometricFeaturesResult>(m, "GeometricFeaturesResult")
        .def(py::init<>())
        .def_readonly("normals", &GeometricFeaturesResult::normals)
        .def_readonly("linearity", &GeometricFeaturesResult::linearity)
        .def_readonly("planarity", &GeometricFeaturesResult::planarity)
        .def_readonly("sphericity", &GeometricFeaturesResult::sphericity)
        .def_readonly("verticality", &GeometricFeaturesResult::verticality)
        .def_readonly("neighbor_counts", &GeometricFeaturesResult::neighbor_counts)
        .def_readonly("valid_mask", &GeometricFeaturesResult::valid_mask)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "normals",
                    "linearity",
                    "planarity",
                    "sphericity",
                    "verticality",
                    "neighbor_counts",
                    "valid_mask",
                }
            );
        })
        .def("__repr__", [](const GeometricFeaturesResult& r) {
            std::int64_t valid_cnt = 0;
            for (Eigen::Index i = 0; i < r.valid_mask.size(); ++i) {
                valid_cnt += (r.valid_mask[i] != 0) ? 1 : 0;
            }
            std::ostringstream oss;
            oss << "<GeometricFeaturesResult points=" << r.normals.rows()
                << " valid=" << valid_cnt << ">";
            return oss.str();
        });

    m.def(
        "statistical_outlier_removal",
        &statistical_outlier_removal,
        py::arg("points"),
        py::arg("k_neighbors") = 20,
        py::arg("std_multiplier") = 2.0,
        py::arg("num_threads") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "OpenMP multi-threaded Statistical Outlier Removal (SOR) on a flattened 3D CSR grid."
    );

    m.def(
        "compute_geometric_features",
        &compute_geometric_features,
        py::arg("points"),
        py::arg("radius"),
        py::arg("max_nn") = 0,
        py::arg("num_threads") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "OpenMP multi-threaded local PCA geometric descriptors and oriented surface normals."
    );

    // --------------------------------------------------------------------------
    // Operator 3: CSFParams, CSFResult, DEMParams, DEMResult, CSFDEMResult
    // --------------------------------------------------------------------------
    py::class_<CSFParams>(m, "CSFParams")
        .def(
            py::init([](double cloth_resolution,
                        double class_threshold,
                        int rigidness,
                        int max_iterations,
                        double time_step,
                        double convergence_threshold,
                        bool slope_smooth,
                        int num_threads) {
                CSFParams p{};
                p.cloth_resolution = cloth_resolution;
                p.class_threshold = class_threshold;
                p.rigidness = rigidness;
                p.max_iterations = max_iterations;
                p.time_step = time_step;
                p.convergence_threshold = convergence_threshold;
                p.slope_smooth = slope_smooth;
                p.num_threads = num_threads;
                return p;
            }),
            py::arg("cloth_resolution") = 1.0,
            py::arg("class_threshold") = 0.5,
            py::arg("rigidness") = 2,
            py::arg("max_iterations") = 500,
            py::arg("time_step") = 0.65,
            py::arg("convergence_threshold") = 1e-4,
            py::arg("slope_smooth") = true,
            py::arg("num_threads") = 0
        )
        .def_readwrite("cloth_resolution", &CSFParams::cloth_resolution)
        .def_readwrite("class_threshold", &CSFParams::class_threshold)
        .def_readwrite("rigidness", &CSFParams::rigidness)
        .def_readwrite("max_iterations", &CSFParams::max_iterations)
        .def_readwrite("time_step", &CSFParams::time_step)
        .def_readwrite("convergence_threshold", &CSFParams::convergence_threshold)
        .def_readwrite("slope_smooth", &CSFParams::slope_smooth)
        .def_readwrite("num_threads", &CSFParams::num_threads)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "cloth_resolution",
                    "class_threshold",
                    "rigidness",
                    "max_iterations",
                    "time_step",
                    "convergence_threshold",
                    "slope_smooth",
                    "num_threads",
                }
            );
        })
        .def("__repr__", [](const CSFParams& p) {
            std::ostringstream oss;
            oss << "CSFParams(cloth_resolution=" << p.cloth_resolution
                << ", class_threshold=" << p.class_threshold
                << ", rigidness=" << p.rigidness
                << ", max_iterations=" << p.max_iterations
                << ", time_step=" << p.time_step
                << ", convergence_threshold=" << p.convergence_threshold
                << ", slope_smooth=" << (p.slope_smooth ? "True" : "False")
                << ", num_threads=" << p.num_threads << ")";
            return oss.str();
        });

    py::class_<CSFResult>(m, "CSFResult")
        .def(py::init<>())
        .def_readonly("ground_indices", &CSFResult::ground_indices)
        .def_readonly("non_ground_indices", &CSFResult::non_ground_indices)
        .def_readonly("ground_mask", &CSFResult::ground_mask)
        .def_readonly("cloth_heights", &CSFResult::cloth_heights)
        .def_readonly("cloth_grid", &CSFResult::cloth_grid)
        .def_readonly("cloth_x_origin", &CSFResult::cloth_x_origin)
        .def_readonly("cloth_y_origin", &CSFResult::cloth_y_origin)
        .def_readonly("cloth_resolution", &CSFResult::cloth_resolution)
        .def_readonly("iterations_run", &CSFResult::iterations_run)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "ground_indices",
                    "non_ground_indices",
                    "ground_mask",
                    "cloth_heights",
                    "cloth_grid",
                    "cloth_x_origin",
                    "cloth_y_origin",
                    "cloth_resolution",
                    "iterations_run",
                }
            );
        })
        .def("__repr__", [](const CSFResult& r) {
            std::ostringstream oss;
            oss << "<CSFResult ground=" << r.ground_indices.size()
                << " non_ground=" << r.non_ground_indices.size()
                << " cloth_grid=(" << r.cloth_grid.rows() << "x" << r.cloth_grid.cols()
                << ") iterations=" << r.iterations_run << ">";
            return oss.str();
        });

    py::class_<DEMParams>(m, "DEMParams")
        .def(
            py::init([](double resolution,
                        double power,
                        double search_radius,
                        int min_neighbors,
                        double nodata_value,
                        int num_threads) {
                DEMParams p{};
                p.resolution = resolution;
                p.power = power;
                p.search_radius = search_radius;
                p.min_neighbors = min_neighbors;
                p.nodata_value = nodata_value;
                p.num_threads = num_threads;
                return p;
            }),
            py::arg("resolution") = 0.5,
            py::arg("power") = 2.0,
            py::arg("search_radius") = 1.5,
            py::arg("min_neighbors") = 1,
            py::arg("nodata_value") = std::numeric_limits<double>::quiet_NaN(),
            py::arg("num_threads") = 0
        )
        .def_readwrite("resolution", &DEMParams::resolution)
        .def_readwrite("power", &DEMParams::power)
        .def_readwrite("search_radius", &DEMParams::search_radius)
        .def_readwrite("min_neighbors", &DEMParams::min_neighbors)
        .def_readwrite("nodata_value", &DEMParams::nodata_value)
        .def_readwrite("num_threads", &DEMParams::num_threads)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "resolution",
                    "power",
                    "search_radius",
                    "min_neighbors",
                    "nodata_value",
                    "num_threads",
                }
            );
        })
        .def("__repr__", [](const DEMParams& p) {
            std::ostringstream oss;
            oss << "DEMParams(resolution=" << p.resolution
                << ", power=" << p.power
                << ", search_radius=" << p.search_radius
                << ", min_neighbors=" << p.min_neighbors
                << ", nodata_value=" << p.nodata_value
                << ", num_threads=" << p.num_threads << ")";
            return oss.str();
        });

    py::class_<DEMResult>(m, "DEMResult")
        .def(py::init<>())
        .def_readonly("elevation", &DEMResult::elevation)
        .def_readonly("valid_mask", &DEMResult::valid_mask)
        .def_readonly("x_coords", &DEMResult::x_coords)
        .def_readonly("y_coords", &DEMResult::y_coords)
        .def_readonly("x_origin", &DEMResult::x_origin)
        .def_readonly("y_origin", &DEMResult::y_origin)
        .def_readonly("resolution", &DEMResult::resolution)
        .def_readonly("rows", &DEMResult::rows)
        .def_readonly("cols", &DEMResult::cols)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "elevation",
                    "valid_mask",
                    "x_coords",
                    "y_coords",
                    "x_origin",
                    "y_origin",
                    "resolution",
                    "rows",
                    "cols",
                }
            );
        })
        .def("__repr__", [](const DEMResult& r) {
            std::ostringstream oss;
            oss << "<DEMResult shape=(" << r.rows << ", " << r.cols
                << ") resolution=" << r.resolution << ">";
            return oss.str();
        });

    py::class_<CSFDEMResult>(m, "CSFDEMResult")
        .def(py::init<>())
        .def_readonly("csf", &CSFDEMResult::csf)
        .def_readonly("dem", &CSFDEMResult::dem)
        .def("to_dict", [](py::object self_obj) {
            py::dict out;
            out["csf"] = self_obj.attr("csf").attr("to_dict")();
            out["dem"] = self_obj.attr("dem").attr("to_dict")();
            return out;
        })
        .def("__repr__", [](const CSFDEMResult& r) {
            std::ostringstream oss;
            oss << "<CSFDEMResult ground=" << r.csf.ground_indices.size()
                << " dem_shape=(" << r.dem.rows << ", " << r.dem.cols << ")>";
            return oss.str();
        });

    m.def(
        "csf_ground_filter",
        &csf_ground_filter,
        py::arg("points"),
        py::arg("params") = CSFParams{},
        py::call_guard<py::gil_scoped_release>(),
        "Cloth Simulation Filtering (CSF) ground / off-ground point cloud separation."
    );

    m.def(
        "build_idw_dem",
        &build_idw_dem,
        py::arg("ground_points"),
        py::arg("params") = DEMParams{},
        py::call_guard<py::gil_scoped_release>(),
        "OpenMP 2D spatial-grid accelerated Inverse Distance Weighting (IDW) DEM builder."
    );

    m.def(
        "csf_filter_and_dem",
        &csf_filter_and_dem,
        py::arg("points"),
        py::arg("csf_params") = CSFParams{},
        py::arg("dem_params") = DEMParams{},
        py::call_guard<py::gil_scoped_release>(),
        "End-to-end CSF ground filtering followed by IDW regular-grid DEM generation."
    );

    // --------------------------------------------------------------------------
    // Operator 4: ICPParams, ICPResult, se3_exp, point_to_plane_icp
    // --------------------------------------------------------------------------
    py::class_<ICPParams>(m, "ICPParams")
        .def(
            py::init([](int max_iterations,
                        double max_correspondence_dist,
                        double damping,
                        bool use_huber,
                        double huber_delta,
                        double trans_eps,
                        double rot_eps,
                        int num_threads) {
                ICPParams p{};
                p.max_iterations = max_iterations;
                p.max_correspondence_dist = max_correspondence_dist;
                p.damping = damping;
                p.use_huber = use_huber;
                p.huber_delta = huber_delta;
                p.trans_eps = trans_eps;
                p.rot_eps = rot_eps;
                p.num_threads = num_threads;
                return p;
            }),
            py::arg("max_iterations") = 50,
            py::arg("max_correspondence_dist") = 1.0,
            py::arg("damping") = 1e-6,
            py::arg("use_huber") = true,
            py::arg("huber_delta") = 0.1,
            py::arg("trans_eps") = 1e-7,
            py::arg("rot_eps") = 1e-7,
            py::arg("num_threads") = 0
        )
        .def_readwrite("max_iterations", &ICPParams::max_iterations)
        .def_readwrite("max_correspondence_dist", &ICPParams::max_correspondence_dist)
        .def_readwrite("damping", &ICPParams::damping)
        .def_readwrite("use_huber", &ICPParams::use_huber)
        .def_readwrite("huber_delta", &ICPParams::huber_delta)
        .def_readwrite("trans_eps", &ICPParams::trans_eps)
        .def_readwrite("rot_eps", &ICPParams::rot_eps)
        .def_readwrite("num_threads", &ICPParams::num_threads)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "max_iterations",
                    "max_correspondence_dist",
                    "damping",
                    "use_huber",
                    "huber_delta",
                    "trans_eps",
                    "rot_eps",
                    "num_threads",
                }
            );
        })
        .def("__repr__", [](const ICPParams& p) {
            std::ostringstream oss;
            oss << "ICPParams(max_iterations=" << p.max_iterations
                << ", max_correspondence_dist=" << p.max_correspondence_dist
                << ", damping=" << p.damping
                << ", use_huber=" << (p.use_huber ? "True" : "False")
                << ", huber_delta=" << p.huber_delta
                << ", trans_eps=" << p.trans_eps
                << ", rot_eps=" << p.rot_eps
                << ", num_threads=" << p.num_threads << ")";
            return oss.str();
        });

    py::class_<ICPResult>(m, "ICPResult")
        .def(py::init<>())
        .def_readonly("transform", &ICPResult::transform)
        .def_readonly("converged", &ICPResult::converged)
        .def_readonly("iterations", &ICPResult::iterations)
        .def_readonly("final_rmse", &ICPResult::final_rmse)
        .def_readonly("fitness", &ICPResult::fitness)
        .def_readonly("inlier_count", &ICPResult::inlier_count)
        .def_readonly("rmse_history", &ICPResult::rmse_history)
        .def_readonly("step_norm_history", &ICPResult::step_norm_history)
        .def("to_dict", [](py::object self_obj) {
            return attrs_to_dict(
                self_obj,
                {
                    "transform",
                    "converged",
                    "iterations",
                    "final_rmse",
                    "fitness",
                    "inlier_count",
                    "rmse_history",
                    "step_norm_history",
                }
            );
        })
        .def("__repr__", [](const ICPResult& r) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(6)
                << "<ICPResult converged=" << (r.converged ? "True" : "False")
                << " iterations=" << r.iterations
                << " final_rmse=" << r.final_rmse
                << " fitness=" << r.fitness
                << " inliers=" << r.inlier_count << ">";
            return oss.str();
        });

    m.def(
        "se3_exp",
        &se3_exp,
        py::arg("xi"),
        "Lie algebra se(3) exponential map: xi = [wx, wy, wz, vx, vy, vz]^T -> 4x4 SE(3) matrix."
    );

    m.def(
        "point_to_plane_icp",
        &point_to_plane_icp,
        py::arg("source"),
        py::arg("target"),
        py::arg("target_normals"),
        py::arg("init_transform") = Matrix4dRM::Identity(),
        py::arg("params") = ICPParams{},
        py::call_guard<py::gil_scoped_release>(),
        "OpenMP multi-threaded damped Huber-IRLS Point-to-Plane ICP registration."
    );
}
