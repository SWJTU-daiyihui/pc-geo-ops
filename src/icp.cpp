#include "pc_geo_ops/icp.hpp"
#include "pc_geo_ops/voxel_hash.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pc_geo_ops {

namespace {

struct TargetPointNormal {
    double qx;
    double qy;
    double qz;
    double nx;
    double ny;
    double nz;
    std::int64_t orig_idx;
};

struct KeyIndexPair {
    std::uint64_t key;
    std::int64_t valid_idx;
};

struct TargetCSRGrid {
    static constexpr std::uint64_t kEmptyKey = std::numeric_limits<std::uint64_t>::max();
    static constexpr std::uint64_t kFibMult  = 11400714819323198485ULL;

    double min_x = 0.0;
    double min_y = 0.0;
    double min_z = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
    double max_z = 0.0;
    double cell_size = 1.0;
    double inv_cell_size = 1.0;

    std::int64_t span_x = 0;
    std::int64_t span_y = 0;
    std::int64_t span_z = 0;

    std::uint64_t table_mask = 0;
    int hash_shift = 63;
    std::vector<std::uint64_t> table_keys;
    std::vector<std::int64_t> table_cell_ids;

    std::vector<std::int64_t> cell_offsets;
    std::vector<TargetPointNormal> points;

    std::int64_t find_cell(std::uint64_t key) const noexcept {
        if (table_keys.empty()) {
            return -1;
        }
        std::uint64_t slot = (key * kFibMult) >> hash_shift;
        while (true) {
            const std::uint64_t k = table_keys[static_cast<std::size_t>(slot)];
            if (k == key) {
                return table_cell_ids[static_cast<std::size_t>(slot)];
            }
            if (k == kEmptyKey) {
                return -1;
            }
            slot = (slot + 1ULL) & table_mask;
        }
    }

    bool find_nearest_within(
        double px,
        double py,
        double pz,
        double max_dist,
        double max_dist_sq,
        const TargetPointNormal*& out_best
    ) const noexcept {
        if (points.empty()) {
            return false;
        }

        // Fast O(1) target AABB rejection for distant outliers.
        if (px < min_x - max_dist || px > max_x + max_dist ||
            py < min_y - max_dist || py > max_y + max_dist ||
            pz < min_z - max_dist || pz > max_z + max_dist) {
            return false;
        }

        const double s = cell_size;
        const double safety_eps = 1e-12 * s;
        const double safety_eps_sq = safety_eps * safety_eps;

        const std::int64_t ix = static_cast<std::int64_t>(std::floor((px - min_x) * inv_cell_size));
        const std::int64_t iy = static_cast<std::int64_t>(std::floor((py - min_y) * inv_cell_size));
        const std::int64_t iz = static_cast<std::int64_t>(std::floor((pz - min_z) * inv_cell_size));

        // First Chebyshev shell that intersects [0, span_x - 1] x [0, span_y - 1] x [0, span_z - 1].
        std::int64_t r_start = 0;
        if (ix < 0) r_start = std::max(r_start, -ix);
        if (ix >= span_x) r_start = std::max(r_start, ix - (span_x - 1));
        if (iy < 0) r_start = std::max(r_start, -iy);
        if (iy >= span_y) r_start = std::max(r_start, iy - (span_y - 1));
        if (iz < 0) r_start = std::max(r_start, -iz);
        if (iz >= span_z) r_start = std::max(r_start, iz - (span_z - 1));

        // Last Chebyshev shell that could possibly intersect either the grid or max_dist ball.
        const std::int64_t max_grid_r = std::max({
            std::max(ix, (span_x - 1) - ix),
            std::max(iy, (span_y - 1) - iy),
            std::max(iz, (span_z - 1) - iz)
        });
        const std::int64_t max_ball_r =
            static_cast<std::int64_t>(std::ceil(max_dist * inv_cell_size)) + 1;
        const std::int64_t r_end = std::min(max_grid_r, max_ball_r);

        double best_dist_sq = max_dist_sq;
        const TargetPointNormal* best_pt = nullptr;

        auto inspect_cell = [&](std::int64_t cx, std::int64_t cy, std::int64_t cz) noexcept {
            // Exact 3D point-to-voxel-AABB lower bound pruning before probing hash table.
            const double cx_lo = min_x + static_cast<double>(cx) * s;
            const double cy_lo = min_y + static_cast<double>(cy) * s;
            const double cz_lo = min_z + static_cast<double>(cz) * s;

            const double dx_box =
                (px < cx_lo) ? (cx_lo - px) : ((px > cx_lo + s) ? (px - (cx_lo + s)) : 0.0);
            const double dy_box =
                (py < cy_lo) ? (cy_lo - py) : ((py > cy_lo + s) ? (py - (cy_lo + s)) : 0.0);
            const double dz_box =
                (pz < cz_lo) ? (cz_lo - pz) : ((pz > cz_lo + s) ? (pz - (cz_lo + s)) : 0.0);

            const double box_dist_sq = dx_box * dx_box + dy_box * dy_box + dz_box * dz_box;
            if (box_dist_sq > best_dist_sq + safety_eps_sq) {
                return;
            }

            const std::uint64_t key = pack_voxel_key_64(
                static_cast<std::uint64_t>(cx),
                static_cast<std::uint64_t>(cy),
                static_cast<std::uint64_t>(cz)
            );
            const std::int64_t cell_id = find_cell(key);
            if (cell_id < 0) {
                return;
            }

            const std::int64_t start = cell_offsets[static_cast<std::size_t>(cell_id)];
            const std::int64_t end = cell_offsets[static_cast<std::size_t>(cell_id + 1)];
            for (std::int64_t p_idx = start; p_idx < end; ++p_idx) {
                const TargetPointNormal& cand = points[static_cast<std::size_t>(p_idx)];
                const double dx = px - cand.qx;
                const double dy = py - cand.qy;
                const double dz = pz - cand.qz;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_dist_sq ||
                    (d2 <= best_dist_sq &&
                     (best_pt == nullptr ||
                      (d2 == best_dist_sq && cand.orig_idx < best_pt->orig_idx)))) {
                    best_dist_sq = d2;
                    best_pt = &cand;
                }
            }
        };

        for (std::int64_t r = r_start; r <= r_end; ++r) {
            if (r == 0) {
                if (ix >= 0 && ix < span_x &&
                    iy >= 0 && iy < span_y &&
                    iz >= 0 && iz < span_z) {
                    inspect_cell(ix, iy, iz);
                }
            } else {
                const std::int64_t x0 = std::max<std::int64_t>(0, ix - r);
                const std::int64_t x1 = std::min<std::int64_t>(span_x - 1, ix + r);
                const std::int64_t y0 = std::max<std::int64_t>(0, iy - r);
                const std::int64_t y1 = std::min<std::int64_t>(span_y - 1, iy + r);
                const std::int64_t z0 = std::max<std::int64_t>(0, iz - r);
                const std::int64_t z1 = std::min<std::int64_t>(span_z - 1, iz + r);

                for (std::int64_t cx = x0; cx <= x1; ++cx) {
                    const bool on_x = (cx == ix - r) || (cx == ix + r);
                    for (std::int64_t cy = y0; cy <= y1; ++cy) {
                        const bool on_xy = on_x || (cy == iy - r) || (cy == iy + r);
                        if (on_xy) {
                            for (std::int64_t cz = z0; cz <= z1; ++cz) {
                                inspect_cell(cx, cy, cz);
                            }
                        } else {
                            const std::int64_t cz_lo = iz - r;
                            const std::int64_t cz_hi = iz + r;
                            if (cz_lo >= 0 && cz_lo < span_z) {
                                inspect_cell(cx, cy, cz_lo);
                            }
                            if (cz_hi >= 0 && cz_hi < span_z) {
                                inspect_cell(cx, cy, cz_hi);
                            }
                        }
                    }
                }
            }

            // Minimum distance from query point p (strictly inside searched box B_r)
            // to the exterior boundary of B_r = [ix - r, ix + r + 1] x ...
            const double x_lo = min_x + static_cast<double>(ix - r) * s;
            const double x_hi = min_x + static_cast<double>(ix + r + 1) * s;
            const double y_lo = min_y + static_cast<double>(iy - r) * s;
            const double y_hi = min_y + static_cast<double>(iy + r + 1) * s;
            const double z_lo = min_z + static_cast<double>(iz - r) * s;
            const double z_hi = min_z + static_cast<double>(iz + r + 1) * s;

            const double min_face_dist = std::min({
                px - x_lo, x_hi - px,
                py - y_lo, y_hi - py,
                pz - z_lo, z_hi - pz
            });
            const double safe_face_dist = std::max(0.0, min_face_dist - safety_eps);
            if (safe_face_dist * safe_face_dist > best_dist_sq) {
                break;
            }
        }

        if (best_pt != nullptr) {
            out_best = best_pt;
            return true;
        }
        return false;
    }
};

TargetCSRGrid build_target_csr_grid(
    const ConstPointsRef& target,
    const ConstPointsRef& target_normals,
    double max_correspondence_dist,
    int num_threads
) {
    const std::int64_t n_tgt = static_cast<std::int64_t>(target.rows());
    TargetCSRGrid grid;
    if (n_tgt == 0) {
        return grid;
    }

    // Filter valid normals (||n|| >= 1e-6), normalize them, and compute AABB.
    std::vector<TargetPointNormal> valid_pts;
    valid_pts.reserve(static_cast<std::size_t>(n_tgt));

    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double min_z = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    double max_z = -std::numeric_limits<double>::infinity();

    for (std::int64_t j = 0; j < n_tgt; ++j) {
        const double qx = target(j, 0);
        const double qy = target(j, 1);
        const double qz = target(j, 2);
        const double rnx = target_normals(j, 0);
        const double rny = target_normals(j, 1);
        const double rnz = target_normals(j, 2);

        const double n_norm_sq = rnx * rnx + rny * rny + rnz * rnz;
        if (n_norm_sq < 1e-12) {  // ||n|| < 1e-6
            continue;
        }
        const double inv_norm = 1.0 / std::sqrt(n_norm_sq);

        if (qx < min_x) min_x = qx;
        if (qx > max_x) max_x = qx;
        if (qy < min_y) min_y = qy;
        if (qy > max_y) max_y = qy;
        if (qz < min_z) min_z = qz;
        if (qz > max_z) max_z = qz;

        valid_pts.push_back(TargetPointNormal{
            qx, qy, qz,
            rnx * inv_norm,
            rny * inv_norm,
            rnz * inv_norm,
            j
        });
    }

    const std::int64_t n_valid = static_cast<std::int64_t>(valid_pts.size());
    if (n_valid == 0) {
        return grid;
    }

    grid.min_x = min_x;
    grid.min_y = min_y;
    grid.min_z = min_z;
    grid.max_x = max_x;
    grid.max_y = max_y;
    grid.max_z = max_z;

    double extents[3] = {max_x - min_x, max_y - min_y, max_z - min_z};
    std::sort(extents, extents + 3);
    const double max_extent = extents[2];

    // Surface-density heuristic targeting ~16 points per cell, clamped relative to
    // max_correspondence_dist and 21-bit collision-free voxel span.
    const double area_est = std::max(extents[1] * extents[2], 1e-9);
    const double s_density = std::sqrt(area_est * 16.0 / static_cast<double>(n_valid));

    const double eff_radius =
        (max_extent > 0.0) ? std::min(max_correspondence_dist, max_extent) : max_correspondence_dist;
    const double min_cell = std::max({
        eff_radius * 0.2,
        max_extent / 1000000.0,
        1e-6
    });
    const double max_cell = std::max(min_cell, std::min(max_correspondence_dist, std::max(eff_radius, min_cell)));
    const double cell_size = std::clamp(s_density, min_cell, max_cell);
    const double inv_cs = 1.0 / cell_size;

    grid.cell_size = cell_size;
    grid.inv_cell_size = inv_cs;
    grid.span_x = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((max_x - min_x) * inv_cs)) + 1);
    grid.span_y = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((max_y - min_y) * inv_cs)) + 1);
    grid.span_z = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((max_z - min_z) * inv_cs)) + 1);

    std::vector<KeyIndexPair> pairs(static_cast<std::size_t>(n_valid));
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t i = 0; i < n_valid; ++i) {
        const TargetPointNormal& pt = valid_pts[static_cast<std::size_t>(i)];
        std::int64_t cx = static_cast<std::int64_t>(std::floor((pt.qx - min_x) * inv_cs));
        std::int64_t cy = static_cast<std::int64_t>(std::floor((pt.qy - min_y) * inv_cs));
        std::int64_t cz = static_cast<std::int64_t>(std::floor((pt.qz - min_z) * inv_cs));
        cx = std::clamp<std::int64_t>(cx, 0, grid.span_x - 1);
        cy = std::clamp<std::int64_t>(cy, 0, grid.span_y - 1);
        cz = std::clamp<std::int64_t>(cz, 0, grid.span_z - 1);

        const std::uint64_t key = pack_voxel_key_64(
            static_cast<std::uint64_t>(cx),
            static_cast<std::uint64_t>(cy),
            static_cast<std::uint64_t>(cz)
        );
        pairs[static_cast<std::size_t>(i)] = KeyIndexPair{key, i};
    }

    std::sort(
        pairs.begin(),
        pairs.end(),
        [](const KeyIndexPair& a, const KeyIndexPair& b) noexcept {
            if (a.key != b.key) return a.key < b.key;
            return a.valid_idx < b.valid_idx;
        }
    );

    // Reorder target points contiguously per cell and build CSR cell_offsets + unique cell keys.
    grid.points.resize(static_cast<std::size_t>(n_valid));
    std::vector<std::uint64_t> unique_keys;
    unique_keys.reserve(static_cast<std::size_t>(n_valid / 8 + 16));
    grid.cell_offsets.reserve(static_cast<std::size_t>(n_valid / 8 + 17));
    grid.cell_offsets.push_back(0);

    for (std::int64_t i = 0; i < n_valid; ++i) {
        const KeyIndexPair& kv = pairs[static_cast<std::size_t>(i)];
        grid.points[static_cast<std::size_t>(i)] =
            valid_pts[static_cast<std::size_t>(kv.valid_idx)];
        if (i == 0) {
            unique_keys.push_back(kv.key);
        } else if (kv.key != pairs[static_cast<std::size_t>(i - 1)].key) {
            grid.cell_offsets.push_back(i);
            unique_keys.push_back(kv.key);
        }
    }
    grid.cell_offsets.push_back(n_valid);

    // Build flat power-of-two open-addressing hash table (load factor <= 0.5).
    const std::size_t num_cells = unique_keys.size();
    std::uint64_t cap = 16ULL;
    int bits = 4;
    while (cap < static_cast<std::uint64_t>(num_cells) * 2ULL) {
        cap <<= 1ULL;
        ++bits;
    }

    grid.table_mask = cap - 1ULL;
    grid.hash_shift = 64 - bits;
    grid.table_keys.assign(static_cast<std::size_t>(cap), TargetCSRGrid::kEmptyKey);
    grid.table_cell_ids.assign(static_cast<std::size_t>(cap), -1);

    for (std::size_t cid = 0; cid < num_cells; ++cid) {
        const std::uint64_t key = unique_keys[cid];
        std::uint64_t slot = (key * TargetCSRGrid::kFibMult) >> grid.hash_shift;
        while (grid.table_keys[static_cast<std::size_t>(slot)] != TargetCSRGrid::kEmptyKey) {
            slot = (slot + 1ULL) & grid.table_mask;
        }
        grid.table_keys[static_cast<std::size_t>(slot)] = key;
        grid.table_cell_ids[static_cast<std::size_t>(slot)] = static_cast<std::int64_t>(cid);
    }

    return grid;
}

// Padded to 384 bytes (6 * 64B cache lines) to prevent false sharing without requiring
// over-aligned std::vector allocation for fixed-size Eigen types on older toolchains.
struct ICPChunkAccum {
    double H[36];
    double b[6];
    double sq_err = 0.0;
    std::int64_t count = 0;
    double pad[4];
};

void validate_finite_matrix(const ConstPointsRef& mat, const char* name, int num_threads) {
    const std::int64_t n = static_cast<std::int64_t>(mat.rows());
    if (n == 0) {
        return;
    }
    std::vector<std::uint8_t> bad(static_cast<std::size_t>(num_threads), 0);
    #pragma omp parallel num_threads(num_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::uint8_t local_bad = 0;
        #pragma omp for schedule(static)
        for (std::int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(mat(i, 0)) ||
                !std::isfinite(mat(i, 1)) ||
                !std::isfinite(mat(i, 2))) {
                local_bad = 1;
            }
        }
        bad[static_cast<std::size_t>(tid)] = local_bad;
    }
    for (int t = 0; t < num_threads; ++t) {
        if (bad[static_cast<std::size_t>(t)] != 0) {
            throw std::invalid_argument(
                std::string("point_to_plane_icp: ") + name + " contains NaN or Inf values."
            );
        }
    }
}

void project_to_so3(Matrix4dRM& T) {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        T.block<3, 3>(0, 0),
        Eigen::ComputeFullU | Eigen::ComputeFullV
    );
    Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d R_proj = U * V.transpose();
    if (R_proj.determinant() < 0.0) {
        U.col(2) *= -1.0;
        R_proj = U * V.transpose();
    }
    T.block<3, 3>(0, 0) = R_proj;
    T(3, 0) = 0.0;
    T(3, 1) = 0.0;
    T(3, 2) = 0.0;
    T(3, 3) = 1.0;
}

}  // namespace

Matrix4dRM se3_exp(const Eigen::Matrix<double, 6, 1>& xi) {
    if (!xi.allFinite()) {
        throw std::invalid_argument("se3_exp: input twist xi contains NaN or Inf values.");
    }

    const Eigen::Vector3d w = xi.head<3>();
    const Eigen::Vector3d v = xi.tail<3>();

    const double theta_sq = w.squaredNorm();
    const double theta = std::sqrt(theta_sq);

    Eigen::Matrix3d W;
    W <<  0.0,   -w.z(),  w.y(),
          w.z(),  0.0,   -w.x(),
         -w.y(),  w.x(),  0.0;
    const Eigen::Matrix3d W2 = W * W;

    // 6th-order Horner Taylor expansion for small angles (theta < 1e-2, covering theta < 1e-8)
    // eliminates catastrophic floating-point cancellation in (1 - cos(theta))/theta^2 and
    // (theta - sin(theta))/theta^3 to full IEEE-754 double precision (< 1e-16 error).
    double A = 0.0;
    double B = 0.0;
    double C = 0.0;
    if (theta < 1e-2) {
        A = 1.0 - (theta_sq / 6.0) * (1.0 - (theta_sq / 20.0) * (1.0 - theta_sq / 42.0));
        B = 0.5 - (theta_sq / 24.0) * (1.0 - (theta_sq / 30.0) * (1.0 - theta_sq / 56.0));
        C = (1.0 / 6.0) - (theta_sq / 120.0) * (1.0 - (theta_sq / 42.0) * (1.0 - theta_sq / 72.0));
    } else {
        A = std::sin(theta) / theta;
        const double sin_half = std::sin(0.5 * theta);
        B = 2.0 * (sin_half * sin_half) / theta_sq;
        C = (1.0 - A) / theta_sq;
    }

    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d R = I3 + A * W + B * W2;
    const Eigen::Matrix3d V_jac = I3 + B * W + C * W2;

    Matrix4dRM T = Matrix4dRM::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = V_jac * v;
    return T;
}

ICPResult point_to_plane_icp(
    const ConstPointsRef& source,
    const ConstPointsRef& target,
    const ConstPointsRef& target_normals,
    const Matrix4dRM& init_transform,
    const ICPParams& params
) {
    if (source.cols() != 3 || target.cols() != 3 || target_normals.cols() != 3) {
        throw std::invalid_argument(
            "point_to_plane_icp: source, target, and target_normals must have 3 columns."
        );
    }
    if (target.rows() != target_normals.rows()) {
        throw std::invalid_argument(
            "point_to_plane_icp: target and target_normals must have the same number of rows."
        );
    }
    if (!init_transform.allFinite()) {
        throw std::invalid_argument(
            "point_to_plane_icp: init_transform contains NaN or Inf values."
        );
    }
    if (params.max_iterations < 1) {
        throw std::invalid_argument("point_to_plane_icp: max_iterations must be >= 1.");
    }
    if (!std::isfinite(params.max_correspondence_dist) || params.max_correspondence_dist <= 0.0) {
        throw std::invalid_argument(
            "point_to_plane_icp: max_correspondence_dist must be finite and > 0."
        );
    }
    if (!std::isfinite(params.damping) || params.damping < 0.0) {
        throw std::invalid_argument("point_to_plane_icp: damping must be finite and >= 0.");
    }
    if (params.use_huber &&
        (!std::isfinite(params.huber_delta) || params.huber_delta <= 0.0)) {
        throw std::invalid_argument(
            "point_to_plane_icp: huber_delta must be finite and > 0 when use_huber is true."
        );
    }
    if (!std::isfinite(params.trans_eps) || params.trans_eps < 0.0) {
        throw std::invalid_argument("point_to_plane_icp: trans_eps must be finite and >= 0.");
    }
    if (!std::isfinite(params.rot_eps) || params.rot_eps < 0.0) {
        throw std::invalid_argument("point_to_plane_icp: rot_eps must be finite and >= 0.");
    }

    const int num_threads = resolve_num_threads(params.num_threads);
    validate_finite_matrix(source, "source", num_threads);
    validate_finite_matrix(target, "target", num_threads);
    validate_finite_matrix(target_normals, "target_normals", num_threads);

    ICPResult result;
    result.transform = init_transform;

    const std::int64_t n_src = static_cast<std::int64_t>(source.rows());
    const std::int64_t n_tgt = static_cast<std::int64_t>(target.rows());
    if (n_src == 0 || n_tgt == 0) {
        return result;
    }

    // Build flattened 3D CSR spatial voxel grid over valid target (point, unit_normal) pairs.
    const TargetCSRGrid grid = build_target_csr_grid(
        target,
        target_normals,
        params.max_correspondence_dist,
        num_threads
    );
    if (grid.points.empty()) {
        return result;
    }

    result.rmse_history.reserve(static_cast<std::size_t>(params.max_iterations));
    result.step_norm_history.reserve(static_cast<std::size_t>(params.max_iterations));

    Matrix4dRM T = init_transform;
    project_to_so3(T);

    const double max_dist = params.max_correspondence_dist;
    const double max_dist_sq = max_dist * max_dist;
    const bool use_huber = params.use_huber;
    const double huber_delta = params.huber_delta;

    // Partition source points into a fixed deterministic chunk count (<= 64) so reductions
    // are 100% bitwise identical regardless of OpenMP thread count.
    const std::int64_t num_chunks = std::min<std::int64_t>(64, n_src);
    std::vector<ICPChunkAccum> chunks(static_cast<std::size_t>(num_chunks));

    bool pose_updated = false;

    for (int iter = 0; iter < params.max_iterations; ++iter) {
        const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
        const Eigen::Vector3d t = T.block<3, 1>(0, 3);

        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
            const std::int64_t start = (ch * n_src) / num_chunks;
            const std::int64_t end = ((ch + 1) * n_src) / num_chunks;

            Eigen::Matrix<double, 6, 6> H_loc = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> b_loc = Eigen::Matrix<double, 6, 1>::Zero();
            double sq_err_loc = 0.0;
            std::int64_t count_loc = 0;

            for (std::int64_t i = start; i < end; ++i) {
                const Eigen::Vector3d p_src(source(i, 0), source(i, 1), source(i, 2));
                const Eigen::Vector3d p_trans = R * p_src + t;

                const TargetPointNormal* match = nullptr;
                if (!grid.find_nearest_within(
                        p_trans.x(),
                        p_trans.y(),
                        p_trans.z(),
                        max_dist,
                        max_dist_sq,
                        match)) {
                    continue;
                }

                const Eigen::Vector3d q(match->qx, match->qy, match->qz);
                const Eigen::Vector3d n(match->nx, match->ny, match->nz);

                const double r_i = n.dot(p_trans - q);
                const double abs_r = std::abs(r_i);
                const double w_i =
                    (!use_huber || abs_r <= huber_delta) ? 1.0 : (huber_delta / abs_r);

                Eigen::Matrix<double, 6, 1> J_T;
                J_T.head<3>() = p_trans.cross(n);
                J_T.tail<3>() = n;

                H_loc.noalias() += (w_i * J_T) * J_T.transpose();
                b_loc.noalias() += (w_i * r_i) * J_T;
                sq_err_loc += r_i * r_i;
                ++count_loc;
            }

            ICPChunkAccum& dst = chunks[static_cast<std::size_t>(ch)];
            Eigen::Map<Eigen::Matrix<double, 6, 6>>(dst.H) = H_loc;
            Eigen::Map<Eigen::Matrix<double, 6, 1>>(dst.b) = b_loc;
            dst.sq_err = sq_err_loc;
            dst.count = count_loc;
        }

        // Deterministic chunk-index reduction 0 .. num_chunks - 1.
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
        double total_sq_err = 0.0;
        std::int64_t inlier_count = 0;

        for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
            const ICPChunkAccum& acc = chunks[static_cast<std::size_t>(ch)];
            H.noalias() += Eigen::Map<const Eigen::Matrix<double, 6, 6>>(acc.H);
            b.noalias() += Eigen::Map<const Eigen::Matrix<double, 6, 1>>(acc.b);
            total_sq_err += acc.sq_err;
            inlier_count += acc.count;
        }

        result.inlier_count = inlier_count;
        result.fitness = static_cast<double>(inlier_count) / static_cast<double>(n_src);
        result.final_rmse = (inlier_count > 0)
            ? std::sqrt(total_sq_err / static_cast<double>(inlier_count))
            : 0.0;

        if (inlier_count < 6) {
            pose_updated = false;
            break;
        }

        const double inv_count = 1.0 / static_cast<double>(inlier_count);
        H *= inv_count;
        b *= inv_count;

        Eigen::Matrix<double, 6, 6> H_damped = H;
        H_damped.diagonal().array() += params.damping;

        const Eigen::Matrix<double, 6, 1> dx = H_damped.ldlt().solve(-b);
        if (!dx.allFinite()) {
            pose_updated = false;
            break;
        }

        result.iterations = iter + 1;
        result.rmse_history.push_back(result.final_rmse);
        result.step_norm_history.push_back(dx.norm());

        T = se3_exp(dx) * T;
        project_to_so3(T);
        result.transform = T;
        pose_updated = true;

        if (dx.head<3>().norm() <= params.rot_eps &&
            dx.tail<3>().norm() <= params.trans_eps) {
            result.converged = true;
            break;
        }
    }

    // Evaluate final point-to-plane RMSE, inlier_count, and fitness at the final pose T.
    if (pose_updated) {
        const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
        const Eigen::Vector3d t = T.block<3, 1>(0, 3);

        std::vector<double> ch_sq_err(static_cast<std::size_t>(num_chunks), 0.0);
        std::vector<std::int64_t> ch_count(static_cast<std::size_t>(num_chunks), 0);

        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
            const std::int64_t start = (ch * n_src) / num_chunks;
            const std::int64_t end = ((ch + 1) * n_src) / num_chunks;

            double sq_err_loc = 0.0;
            std::int64_t count_loc = 0;

            for (std::int64_t i = start; i < end; ++i) {
                const Eigen::Vector3d p_src(source(i, 0), source(i, 1), source(i, 2));
                const Eigen::Vector3d p_trans = R * p_src + t;

                const TargetPointNormal* match = nullptr;
                if (!grid.find_nearest_within(
                        p_trans.x(),
                        p_trans.y(),
                        p_trans.z(),
                        max_dist,
                        max_dist_sq,
                        match)) {
                    continue;
                }

                const Eigen::Vector3d q(match->qx, match->qy, match->qz);
                const Eigen::Vector3d n(match->nx, match->ny, match->nz);
                const double r_i = n.dot(p_trans - q);
                sq_err_loc += r_i * r_i;
                ++count_loc;
            }

            ch_sq_err[static_cast<std::size_t>(ch)] = sq_err_loc;
            ch_count[static_cast<std::size_t>(ch)] = count_loc;
        }

        double final_sq_err = 0.0;
        std::int64_t final_count = 0;
        for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
            final_sq_err += ch_sq_err[static_cast<std::size_t>(ch)];
            final_count += ch_count[static_cast<std::size_t>(ch)];
        }

        result.inlier_count = final_count;
        result.fitness = static_cast<double>(final_count) / static_cast<double>(n_src);
        result.final_rmse = (final_count > 0)
            ? std::sqrt(final_sq_err / static_cast<double>(final_count))
            : 0.0;
    }

    return result;
}

}  // namespace pc_geo_ops
