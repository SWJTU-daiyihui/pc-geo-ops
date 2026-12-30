#include "pc_geo_ops/csf_dem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pc_geo_ops {

namespace {

struct CellSample {
    std::int64_t cell_idx;
    double inv_z;
};

struct Point2DZ {
    double x;
    double y;
    double z;
};

}  // namespace

CSFResult csf_ground_filter(
    const ConstPointsRef& points,
    const CSFParams& params
) {
    if (points.cols() != 3) {
        throw std::invalid_argument("csf_ground_filter: points must have shape (N, 3).");
    }
    if (!std::isfinite(params.cloth_resolution) || params.cloth_resolution <= 0.0) {
        throw std::invalid_argument("csf_ground_filter: cloth_resolution must be finite and > 0.");
    }
    if (!std::isfinite(params.class_threshold) || params.class_threshold < 0.0) {
        throw std::invalid_argument("csf_ground_filter: class_threshold must be finite and >= 0.");
    }
    if (params.rigidness < 1) {
        throw std::invalid_argument("csf_ground_filter: rigidness must be >= 1.");
    }
    if (params.max_iterations < 1) {
        throw std::invalid_argument("csf_ground_filter: max_iterations must be >= 1.");
    }
    if (!std::isfinite(params.time_step) || params.time_step <= 0.0) {
        throw std::invalid_argument("csf_ground_filter: time_step must be finite and > 0.");
    }
    if (!std::isfinite(params.convergence_threshold) || params.convergence_threshold < 0.0) {
        throw std::invalid_argument(
            "csf_ground_filter: convergence_threshold must be finite and >= 0."
        );
    }

    const std::int64_t n_pts = static_cast<std::int64_t>(points.rows());
    CSFResult result;
    result.cloth_resolution = params.cloth_resolution;

    if (n_pts == 0) {
        result.ground_indices.resize(0);
        result.non_ground_indices.resize(0);
        result.ground_mask.resize(0);
        result.cloth_heights.resize(0);
        result.cloth_grid.resize(0, 0);
        result.cloth_x_origin = 0.0;
        result.cloth_y_origin = 0.0;
        result.iterations_run = 0;
        return result;
    }

    const int num_threads = resolve_num_threads(params.num_threads);

    // Step 1: Parallel finiteness check and XY bounding box reduction.
    const double pos_inf = std::numeric_limits<double>::infinity();
    const double neg_inf = -std::numeric_limits<double>::infinity();

    std::vector<double> t_min_x(static_cast<std::size_t>(num_threads), pos_inf);
    std::vector<double> t_max_x(static_cast<std::size_t>(num_threads), neg_inf);
    std::vector<double> t_min_y(static_cast<std::size_t>(num_threads), pos_inf);
    std::vector<double> t_max_y(static_cast<std::size_t>(num_threads), neg_inf);
    std::vector<std::uint8_t> t_invalid(static_cast<std::size_t>(num_threads), 0);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double lx_min = pos_inf;
        double lx_max = neg_inf;
        double ly_min = pos_inf;
        double ly_max = neg_inf;
        std::uint8_t local_bad = 0;

        #pragma omp for schedule(static)
        for (std::int64_t i = 0; i < n_pts; ++i) {
            const double x = points(i, 0);
            const double y = points(i, 1);
            const double z = points(i, 2);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                local_bad = 1;
                continue;
            }
            if (x < lx_min) lx_min = x;
            if (x > lx_max) lx_max = x;
            if (y < ly_min) ly_min = y;
            if (y > ly_max) ly_max = y;
        }

        t_min_x[static_cast<std::size_t>(tid)] = lx_min;
        t_max_x[static_cast<std::size_t>(tid)] = lx_max;
        t_min_y[static_cast<std::size_t>(tid)] = ly_min;
        t_max_y[static_cast<std::size_t>(tid)] = ly_max;
        t_invalid[static_cast<std::size_t>(tid)] = local_bad;
    }

    for (int t = 0; t < num_threads; ++t) {
        if (t_invalid[static_cast<std::size_t>(t)] != 0) {
            throw std::invalid_argument(
                "csf_ground_filter: input points contain NaN or Inf coordinates."
            );
        }
    }

    double min_x = pos_inf;
    double max_x = neg_inf;
    double min_y = pos_inf;
    double max_y = neg_inf;
    for (int t = 0; t < num_threads; ++t) {
        min_x = std::min(min_x, t_min_x[static_cast<std::size_t>(t)]);
        max_x = std::max(max_x, t_max_x[static_cast<std::size_t>(t)]);
        min_y = std::min(min_y, t_min_y[static_cast<std::size_t>(t)]);
        max_y = std::max(max_y, t_max_y[static_cast<std::size_t>(t)]);
    }

    const double res = params.cloth_resolution;
    const double inv_res = 1.0 / res;
    const double cloth_x_origin = min_x - res;
    const double cloth_y_origin = min_y - res;

    // Include a 1-cell margin around [min_x, max_x] x [min_y, max_y].
    const double cols_d = std::floor((max_x - cloth_x_origin) * inv_res) + 2.0;
    const double rows_d = std::floor((max_y - cloth_y_origin) * inv_res) + 2.0;

    constexpr double kMaxClothParticles = 50000000.0;
    if (!std::isfinite(cols_d) || !std::isfinite(rows_d) ||
        cols_d > kMaxClothParticles || rows_d > kMaxClothParticles ||
        (cols_d * rows_d) > kMaxClothParticles) {
        throw std::invalid_argument(
            "csf_ground_filter: cloth grid exceeds 50,000,000 particles; increase cloth_resolution."
        );
    }

    const std::int64_t cols = std::max<std::int64_t>(2, static_cast<std::int64_t>(cols_d));
    const std::int64_t rows = std::max<std::int64_t>(2, static_cast<std::int64_t>(rows_d));
    const std::int64_t num_cells = rows * cols;

    // Step 2: Project points to nearest cloth particle (r, c) in inverted space (z_inv = -z).
    // Track both maximum and second-maximum (-z) per cell to guard against isolated deep
    // underground noise spikes while keeping clean terrain 100% unchanged.
    std::vector<double> terrain_inv_z(static_cast<std::size_t>(num_cells), neg_inf);
    std::vector<double> second_inv_z(static_cast<std::size_t>(num_cells), neg_inf);

    if (num_threads == 1 || n_pts < 16384) {
        for (std::int64_t i = 0; i < n_pts; ++i) {
            const double x = points(i, 0);
            const double y = points(i, 1);
            const double iz = -points(i, 2);

            std::int64_t c = static_cast<std::int64_t>(
                std::floor((x - cloth_x_origin) * inv_res + 0.5)
            );
            std::int64_t r = static_cast<std::int64_t>(
                std::floor((y - cloth_y_origin) * inv_res + 0.5)
            );
            c = std::clamp<std::int64_t>(c, 0, cols - 1);
            r = std::clamp<std::int64_t>(r, 0, rows - 1);

            const std::size_t idx = static_cast<std::size_t>(r * cols + c);
            if (iz > terrain_inv_z[idx]) {
                second_inv_z[idx] = terrain_inv_z[idx];
                terrain_inv_z[idx] = iz;
            } else if (iz > second_inv_z[idx]) {
                second_inv_z[idx] = iz;
            }
        }
    } else {
        // Cache-line-aligned contiguous block stripes for lock-free, false-sharing-free reduction.
        constexpr std::int64_t kNumStripes = 64;
        const std::int64_t raw_block = (num_cells + kNumStripes - 1) / kNumStripes;
        const std::int64_t block_size = std::max<std::int64_t>(8, (raw_block + 7) & ~7LL);
        const std::int64_t actual_stripes = (num_cells + block_size - 1) / block_size;

        std::vector<std::vector<CellSample>> buckets(
            static_cast<std::size_t>(num_threads * actual_stripes)
        );

        #pragma omp parallel num_threads(num_threads)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const std::int64_t base_b = static_cast<std::int64_t>(tid) * actual_stripes;
            const std::int64_t est_per_bucket =
                std::max<std::int64_t>(16, n_pts / (num_threads * actual_stripes));
            for (std::int64_t s = 0; s < actual_stripes; ++s) {
                buckets[static_cast<std::size_t>(base_b + s)].reserve(
                    static_cast<std::size_t>(est_per_bucket)
                );
            }

            #pragma omp for schedule(static)
            for (std::int64_t i = 0; i < n_pts; ++i) {
                const double x = points(i, 0);
                const double y = points(i, 1);
                const double iz = -points(i, 2);

                std::int64_t c = static_cast<std::int64_t>(
                    std::floor((x - cloth_x_origin) * inv_res + 0.5)
                );
                std::int64_t r = static_cast<std::int64_t>(
                    std::floor((y - cloth_y_origin) * inv_res + 0.5)
                );
                c = std::clamp<std::int64_t>(c, 0, cols - 1);
                r = std::clamp<std::int64_t>(r, 0, rows - 1);

                const std::int64_t cell_idx = r * cols + c;
                const std::int64_t stripe = cell_idx / block_size;
                buckets[static_cast<std::size_t>(base_b + stripe)].push_back(
                    CellSample{cell_idx, iz}
                );
            }
        }

        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
        for (std::int64_t s = 0; s < actual_stripes; ++s) {
            for (int t = 0; t < num_threads; ++t) {
                const auto& vec = buckets[static_cast<std::size_t>(
                    static_cast<std::int64_t>(t) * actual_stripes + s
                )];
                for (const CellSample& sample : vec) {
                    const std::size_t idx = static_cast<std::size_t>(sample.cell_idx);
                    if (sample.inv_z > terrain_inv_z[idx]) {
                        second_inv_z[idx] = terrain_inv_z[idx];
                        terrain_inv_z[idx] = sample.inv_z;
                    } else if (sample.inv_z > second_inv_z[idx]) {
                        second_inv_z[idx] = sample.inv_z;
                    }
                }
            }
        }
    }

    // Despike isolated deep underground outliers among occupied cells prior to empty-cell fill.
    // Smooth/sloped terrain, buildings, and trees never form isolated positive needles in (-z),
    // so clean clouds remain bitwise identical while isolated underground noise spikes cannot
    // tent-pin the cloth underground.
    if (num_cells >= 16) {
        const double spike_margin = std::max(
            2.5 * res,
            std::max(3.5 * params.class_threshold, 1.5)
        );
        std::vector<double> despiked = terrain_inv_z;
        for (int pass = 0; pass < 2; ++pass) {
            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (std::int64_t r = 0; r < rows; ++r) {
                double nbr_vals[24];
                for (std::int64_t c = 0; c < cols; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r * cols + c);
                    const double cur = terrain_inv_z[idx];
                    if (!std::isfinite(cur)) {
                        despiked[idx] = cur;
                        continue;
                    }

                    int cnt = 0;
                    const std::int64_t r_lo = std::max<std::int64_t>(0, r - 2);
                    const std::int64_t r_hi = std::min<std::int64_t>(rows - 1, r + 2);
                    const std::int64_t c_lo = std::max<std::int64_t>(0, c - 2);
                    const std::int64_t c_hi = std::min<std::int64_t>(cols - 1, c + 2);

                    for (std::int64_t nr = r_lo; nr <= r_hi; ++nr) {
                        for (std::int64_t nc = c_lo; nc <= c_hi; ++nc) {
                            if (nr == r && nc == c) continue;
                            const double v = terrain_inv_z[static_cast<std::size_t>(nr * cols + nc)];
                            if (std::isfinite(v)) {
                                nbr_vals[cnt++] = v;
                            }
                        }
                    }

                    if (cnt >= 4) {
                        std::sort(nbr_vals, nbr_vals + cnt);
                        const int hi_idx = std::min(cnt - 1, static_cast<int>(0.85 * cnt));
                        const double ref_hi = nbr_vals[hi_idx];
                        const double ref_med = nbr_vals[cnt / 2];
                        if (cur > ref_hi + spike_margin) {
                            const double sec = second_inv_z[idx];
                            if (std::isfinite(sec) && sec <= ref_hi + spike_margin) {
                                despiked[idx] = sec;
                            } else {
                                despiked[idx] = ref_med;
                            }
                        } else {
                            despiked[idx] = cur;
                        }
                    } else {
                        despiked[idx] = cur;
                    }
                }
            }
            terrain_inv_z.swap(despiked);
        }
    }
    {
        std::vector<double>().swap(second_inv_z);
    }

    // Step 3: Fill empty particles via level-synchronous multi-source 8-neighbor wavefront BFS.
    std::vector<std::int32_t> wave_level(static_cast<std::size_t>(num_cells), -1);
    std::vector<std::int64_t> frontier;
    frontier.reserve(static_cast<std::size_t>(num_cells / 4 + 16));

    std::int64_t empty_remaining = 0;
    for (std::int64_t idx = 0; idx < num_cells; ++idx) {
        if (std::isfinite(terrain_inv_z[static_cast<std::size_t>(idx)])) {
            wave_level[static_cast<std::size_t>(idx)] = 0;
        } else {
            ++empty_remaining;
        }
    }

    if (empty_remaining > 0 && empty_remaining < num_cells) {
        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t c = 0; c < cols; ++c) {
                const std::int64_t idx = r * cols + c;
                if (wave_level[static_cast<std::size_t>(idx)] != 0) continue;

                bool borders_empty = false;
                for (std::int64_t dr = -1; dr <= 1 && !borders_empty; ++dr) {
                    const std::int64_t nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    for (std::int64_t dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const std::int64_t nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        if (wave_level[static_cast<std::size_t>(nr * cols + nc)] < 0) {
                            borders_empty = true;
                            break;
                        }
                    }
                }
                if (borders_empty) {
                    frontier.push_back(idx);
                }
            }
        }

        std::vector<std::int64_t> next_frontier;
        std::int32_t current_level = 0;

        while (!frontier.empty() && empty_remaining > 0) {
            next_frontier.clear();
            const std::int32_t next_level = current_level + 1;

            for (std::int64_t u_idx : frontier) {
                const std::int64_t ur = u_idx / cols;
                const std::int64_t uc = u_idx % cols;
                for (std::int64_t dr = -1; dr <= 1; ++dr) {
                    const std::int64_t nr = ur + dr;
                    if (nr < 0 || nr >= rows) continue;
                    for (std::int64_t dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const std::int64_t nc = uc + dc;
                        if (nc < 0 || nc >= cols) continue;
                        const std::int64_t v_idx = nr * cols + nc;
                        if (wave_level[static_cast<std::size_t>(v_idx)] == -1) {
                            wave_level[static_cast<std::size_t>(v_idx)] = -2;  // queued for next_level
                            next_frontier.push_back(v_idx);
                        }
                    }
                }
            }

            for (std::int64_t v_idx : next_frontier) {
                const std::int64_t vr = v_idx / cols;
                const std::int64_t vc = v_idx % cols;
                double sum_val = 0.0;
                int cnt_val = 0;
                for (std::int64_t dr = -1; dr <= 1; ++dr) {
                    const std::int64_t nr = vr + dr;
                    if (nr < 0 || nr >= rows) continue;
                    for (std::int64_t dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const std::int64_t nc = vc + dc;
                        if (nc < 0 || nc >= cols) continue;
                        const std::int64_t n_idx = nr * cols + nc;
                        const std::int32_t nl = wave_level[static_cast<std::size_t>(n_idx)];
                        if (nl >= 0 && nl <= current_level) {
                            sum_val += terrain_inv_z[static_cast<std::size_t>(n_idx)];
                            ++cnt_val;
                        }
                    }
                }
                terrain_inv_z[static_cast<std::size_t>(v_idx)] =
                    (cnt_val > 0) ? (sum_val / static_cast<double>(cnt_val)) : 0.0;
                wave_level[static_cast<std::size_t>(v_idx)] = next_level;
                --empty_remaining;
            }

            frontier.swap(next_frontier);
            current_level = next_level;
        }
    }
    {
        std::vector<std::int32_t>().swap(wave_level);
    }

    // Step 4: Initialize cloth particles slightly above highest inverted terrain peak.
    double max_terrain_inv = neg_inf;
    for (std::int64_t idx = 0; idx < num_cells; ++idx) {
        const double v = terrain_inv_z[static_cast<std::size_t>(idx)];
        if (v > max_terrain_inv) {
            max_terrain_inv = v;
        }
    }
    if (!std::isfinite(max_terrain_inv)) {
        max_terrain_inv = 0.0;
    }

    const double init_height = max_terrain_inv + 0.05;
    std::vector<double> pos(static_cast<std::size_t>(num_cells), init_height);
    std::vector<double> prev_pos(static_cast<std::size_t>(num_cells), init_height);
    std::vector<std::uint8_t> movable(static_cast<std::size_t>(num_cells), 1);

    // Step 5: Verlet gravity integration + race-free Red-Black spring relaxation + collision.
    constexpr double kVerletDamping = 0.01;
    const double g_step = params.time_step * params.time_step * 0.2;
    const int rigidness = std::min(params.rigidness, 3);
    const int sim_threads = (num_cells >= 4096) ? num_threads : 1;

    auto relax_pair = [&](std::int64_t idx1, std::int64_t idx2) noexcept {
        const std::uint8_t m1 = movable[static_cast<std::size_t>(idx1)];
        const std::uint8_t m2 = movable[static_cast<std::size_t>(idx2)];
        if ((m1 | m2) == 0) {
            return;
        }
        const double diff =
            pos[static_cast<std::size_t>(idx2)] - pos[static_cast<std::size_t>(idx1)];
        if (m1 != 0 && m2 != 0) {
            const double delta = 0.5 * diff;
            pos[static_cast<std::size_t>(idx1)] += delta;
            pos[static_cast<std::size_t>(idx2)] -= delta;
        } else if (m1 != 0) {
            pos[static_cast<std::size_t>(idx1)] += 0.875 * diff;
        } else {
            pos[static_cast<std::size_t>(idx2)] -= 0.875 * diff;
        }
    };

    const std::int64_t even_vert_pairs = rows / 2;
    const std::int64_t odd_vert_pairs = (rows - 1) / 2;
    const int warmup_iters = std::min(params.max_iterations, 10);

    std::vector<double> thread_max_disp(static_cast<std::size_t>(sim_threads), 0.0);
    std::vector<std::uint8_t> thread_any_mov(static_cast<std::size_t>(sim_threads), 0);
    int iterations_run = 0;
    bool stop_sim = false;

    #pragma omp parallel num_threads(sim_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        for (int iter = 0; iter < params.max_iterations; ++iter) {
            // (a) Verlet gravity step on movable particles.
            #pragma omp for schedule(static)
            for (std::int64_t idx = 0; idx < num_cells; ++idx) {
                const std::size_t u = static_cast<std::size_t>(idx);
                if (movable[u] != 0) {
                    const double cur = pos[u];
                    const double next =
                        cur + (cur - prev_pos[u]) * (1.0 - kVerletDamping) - g_step;
                    prev_pos[u] = cur;
                    pos[u] = next;
                }
            }

            // (b) Internal 1-hop spring constraints repeated `rigidness` times.
            for (int rig = 0; rig < rigidness; ++rig) {
                // Horizontal even & odd sweeps (row-independent, zero cross-row sharing).
                #pragma omp for schedule(static)
                for (std::int64_t r = 0; r < rows; ++r) {
                    const std::int64_t row_base = r * cols;
                    for (std::int64_t c = 0; c + 1 < cols; c += 2) {
                        relax_pair(row_base + c, row_base + c + 1);
                    }
                    for (std::int64_t c = 1; c + 1 < cols; c += 2) {
                        relax_pair(row_base + c, row_base + c + 1);
                    }
                }

                // Vertical even pairs: (2k, c) <-> (2k + 1, c).
                #pragma omp for schedule(static)
                for (std::int64_t k = 0; k < even_vert_pairs; ++k) {
                    const std::int64_t r0 = (2 * k) * cols;
                    const std::int64_t r1 = r0 + cols;
                    for (std::int64_t c = 0; c < cols; ++c) {
                        relax_pair(r0 + c, r1 + c);
                    }
                }

                // Vertical odd pairs: (2k + 1, c) <-> (2k + 2, c).
                #pragma omp for schedule(static)
                for (std::int64_t k = 0; k < odd_vert_pairs; ++k) {
                    const std::int64_t r0 = (2 * k + 1) * cols;
                    const std::int64_t r1 = r0 + cols;
                    for (std::int64_t c = 0; c < cols; ++c) {
                        relax_pair(r0 + c, r1 + c);
                    }
                }
            }

            // (c) Terrain collision check & (d) track net step displacement of movable particles.
            double local_max_disp = 0.0;
            std::uint8_t local_any_mov = 0;

            #pragma omp for schedule(static)
            for (std::int64_t idx = 0; idx < num_cells; ++idx) {
                const std::size_t u = static_cast<std::size_t>(idx);
                if (movable[u] == 0) {
                    continue;
                }
                const double tz = terrain_inv_z[u];
                if (pos[u] <= tz) {
                    pos[u] = tz;
                    prev_pos[u] = tz;
                    movable[u] = 0;
                } else {
                    local_any_mov = 1;
                    const double disp = std::abs(pos[u] - prev_pos[u]);
                    if (disp > local_max_disp) {
                        local_max_disp = disp;
                    }
                }
            }

            thread_max_disp[static_cast<std::size_t>(tid)] = local_max_disp;
            thread_any_mov[static_cast<std::size_t>(tid)] = local_any_mov;

            #pragma omp barrier
            #pragma omp single
            {
                iterations_run = iter + 1;
                double global_max_disp = 0.0;
                bool any_mov = false;
                for (int t = 0; t < sim_threads; ++t) {
                    const std::size_t st = static_cast<std::size_t>(t);
                    if (thread_any_mov[st] != 0) {
                        any_mov = true;
                    }
                    if (thread_max_disp[st] > global_max_disp) {
                        global_max_disp = thread_max_disp[st];
                    }
                }
                if (!any_mov ||
                    (iterations_run >= warmup_iters &&
                     global_max_disp < params.convergence_threshold)) {
                    stop_sim = true;
                }
            }  // implicit barrier at end of omp single

            if (stop_sim) {
                break;
            }
        }
    }

    // Step 6: Optional steep-slope margin post-processing (Zhang et al., 2016 Section 2.4).
    // Propagates pinned terrain contact into adjacent movable particles along continuous slopes
    // (eliminating embankment crest/toe lag without climbing vertical building/tree jumps),
    // followed by gentle Red-Black Gauss-Seidel seam relaxation on remaining movable particles.
    if (params.slope_smooth) {
        const double max_slope_step = 1.35 * res;  // ~53.5 deg max continuous terrain slope
        std::vector<std::int64_t> queue;
        queue.reserve(static_cast<std::size_t>(num_cells / 4 + 16));

        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t c = 0; c < cols; ++c) {
                const std::int64_t idx = r * cols + c;
                if (movable[static_cast<std::size_t>(idx)] != 0) continue;

                const bool has_mov_nbr =
                    (r > 0 && movable[static_cast<std::size_t>((r - 1) * cols + c)] != 0) ||
                    (r + 1 < rows && movable[static_cast<std::size_t>((r + 1) * cols + c)] != 0) ||
                    (c > 0 && movable[static_cast<std::size_t>(r * cols + (c - 1))] != 0) ||
                    (c + 1 < cols && movable[static_cast<std::size_t>(r * cols + (c + 1))] != 0);
                if (has_mov_nbr) {
                    queue.push_back(idx);
                }
            }
        }

        std::size_t head = 0;
        const std::int64_t dr4[4] = {-1, 1, 0, 0};
        const std::int64_t dc4[4] = {0, 0, -1, 1};

        while (head < queue.size()) {
            const std::int64_t u_idx = queue[head++];
            const std::int64_t ur = u_idx / cols;
            const std::int64_t uc = u_idx % cols;
            const double u_tz = terrain_inv_z[static_cast<std::size_t>(u_idx)];

            for (int d = 0; d < 4; ++d) {
                const std::int64_t nr = ur + dr4[d];
                const std::int64_t nc = uc + dc4[d];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;

                const std::int64_t v_idx = nr * cols + nc;
                const std::size_t sv = static_cast<std::size_t>(v_idx);
                if (movable[sv] == 0) continue;

                const double v_tz = terrain_inv_z[sv];
                if (std::abs(v_tz - u_tz) <= max_slope_step) {
                    pos[sv] = v_tz;
                    movable[sv] = 0;
                    queue.push_back(v_idx);
                }
            }
        }

        // Smooth remaining unpinned particles via Red-Black Gauss-Seidel (clamped >= terrain_inv_z).
        for (int pass = 0; pass < 4; ++pass) {
            for (int color = 0; color < 2; ++color) {
                #pragma omp parallel for schedule(static) num_threads(sim_threads)
                for (std::int64_t r = 0; r < rows; ++r) {
                    const std::int64_t c_start = (r + color) & 1;
                    for (std::int64_t c = c_start; c < cols; c += 2) {
                        const std::size_t idx = static_cast<std::size_t>(r * cols + c);
                        if (movable[idx] == 0) continue;

                        double sum_p = 0.0;
                        int cnt_p = 0;
                        if (r > 0) {
                            sum_p += pos[static_cast<std::size_t>((r - 1) * cols + c)];
                            ++cnt_p;
                        }
                        if (r + 1 < rows) {
                            sum_p += pos[static_cast<std::size_t>((r + 1) * cols + c)];
                            ++cnt_p;
                        }
                        if (c > 0) {
                            sum_p += pos[static_cast<std::size_t>(r * cols + (c - 1))];
                            ++cnt_p;
                        }
                        if (c + 1 < cols) {
                            sum_p += pos[static_cast<std::size_t>(r * cols + (c + 1))];
                            ++cnt_p;
                        }
                        if (cnt_p > 0) {
                            const double avg = sum_p / static_cast<double>(cnt_p);
                            pos[idx] = std::max(terrain_inv_z[idx], 0.5 * (pos[idx] + avg));
                        }
                    }
                }
            }
        }
    }

    // Step 7: Convert simulated cloth back to real elevation Z.
    result.cloth_grid.resize(rows, cols);
    #pragma omp parallel for schedule(static) num_threads(sim_threads)
    for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t row_base = r * cols;
        for (std::int64_t c = 0; c < cols; ++c) {
            result.cloth_grid(r, c) = -pos[static_cast<std::size_t>(row_base + c)];
        }
    }

    result.cloth_x_origin = cloth_x_origin;
    result.cloth_y_origin = cloth_y_origin;
    result.iterations_run = iterations_run;

    // Step 8: Bilinear interpolation & ground mask classification over all N points.
    result.cloth_heights.resize(n_pts);
    result.ground_mask.resize(n_pts);

    const double max_fx = static_cast<double>(cols - 1);
    const double max_fy = static_cast<double>(rows - 1);
    const double thresh = params.class_threshold;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const double x = points(i, 0);
        const double y = points(i, 1);
        const double z = points(i, 2);

        const double fx = std::clamp((x - cloth_x_origin) * inv_res, 0.0, max_fx);
        const double fy = std::clamp((y - cloth_y_origin) * inv_res, 0.0, max_fy);

        std::int64_t c0 = static_cast<std::int64_t>(std::floor(fx));
        std::int64_t r0 = static_cast<std::int64_t>(std::floor(fy));
        if (c0 >= cols - 1) c0 = cols - 2;
        if (c0 < 0) c0 = 0;
        if (r0 >= rows - 1) r0 = rows - 2;
        if (r0 < 0) r0 = 0;

        const double tx = std::clamp(fx - static_cast<double>(c0), 0.0, 1.0);
        const double ty = std::clamp(fy - static_cast<double>(r0), 0.0, 1.0);

        const double z00 = result.cloth_grid(r0, c0);
        const double z10 = result.cloth_grid(r0, c0 + 1);
        const double z01 = result.cloth_grid(r0 + 1, c0);
        const double z11 = result.cloth_grid(r0 + 1, c0 + 1);

        const double z_cloth =
            (1.0 - ty) * ((1.0 - tx) * z00 + tx * z10) +
            ty * ((1.0 - tx) * z01 + tx * z11);

        result.cloth_heights[i] = z_cloth;
        result.ground_mask[i] =
            (std::abs(z - z_cloth) <= thresh)
                ? static_cast<std::uint8_t>(1)
                : static_cast<std::uint8_t>(0);
    }

    // Step 9: Deterministic parallel prefix-sum compaction preserving ascending point order.
    const std::int64_t num_chunks = std::min<std::int64_t>(
        static_cast<std::int64_t>(num_threads),
        n_pts
    );
    std::vector<std::int64_t> g_counts(static_cast<std::size_t>(num_chunks), 0);

    #pragma omp parallel for schedule(static, 1) num_threads(static_cast<int>(num_chunks))
    for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
        const std::int64_t start = (ch * n_pts) / num_chunks;
        const std::int64_t end = ((ch + 1) * n_pts) / num_chunks;
        std::int64_t cnt = 0;
        for (std::int64_t i = start; i < end; ++i) {
            cnt += static_cast<std::int64_t>(result.ground_mask[i] != 0);
        }
        g_counts[static_cast<std::size_t>(ch)] = cnt;
    }

    std::vector<std::int64_t> g_offsets(static_cast<std::size_t>(num_chunks), 0);
    std::vector<std::int64_t> ng_offsets(static_cast<std::size_t>(num_chunks), 0);
    std::int64_t total_g = 0;
    std::int64_t total_ng = 0;

    for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
        const std::int64_t start = (ch * n_pts) / num_chunks;
        const std::int64_t end = ((ch + 1) * n_pts) / num_chunks;
        const std::int64_t gc = g_counts[static_cast<std::size_t>(ch)];
        const std::int64_t ngc = (end - start) - gc;
        g_offsets[static_cast<std::size_t>(ch)] = total_g;
        ng_offsets[static_cast<std::size_t>(ch)] = total_ng;
        total_g += gc;
        total_ng += ngc;
    }

    result.ground_indices.resize(total_g);
    result.non_ground_indices.resize(total_ng);

    #pragma omp parallel for schedule(static, 1) num_threads(static_cast<int>(num_chunks))
    for (std::int64_t ch = 0; ch < num_chunks; ++ch) {
        const std::int64_t start = (ch * n_pts) / num_chunks;
        const std::int64_t end = ((ch + 1) * n_pts) / num_chunks;
        std::int64_t gp = g_offsets[static_cast<std::size_t>(ch)];
        std::int64_t ngp = ng_offsets[static_cast<std::size_t>(ch)];
        for (std::int64_t i = start; i < end; ++i) {
            if (result.ground_mask[i] != 0) {
                result.ground_indices[gp++] = i;
            } else {
                result.non_ground_indices[ngp++] = i;
            }
        }
    }

    return result;
}

DEMResult build_idw_dem(
    const ConstPointsRef& ground_points,
    const DEMParams& params
) {
    if (ground_points.cols() != 3) {
        throw std::invalid_argument("build_idw_dem: ground_points must have shape (N, 3).");
    }
    if (!std::isfinite(params.resolution) || params.resolution <= 0.0) {
        throw std::invalid_argument("build_idw_dem: resolution must be finite and > 0.");
    }
    if (!std::isfinite(params.power) || params.power <= 0.0) {
        throw std::invalid_argument("build_idw_dem: power must be finite and > 0.");
    }
    if (!std::isfinite(params.search_radius)) {
        throw std::invalid_argument("build_idw_dem: search_radius must be finite.");
    }
    if (params.min_neighbors < 1) {
        throw std::invalid_argument("build_idw_dem: min_neighbors must be >= 1.");
    }

    const std::int64_t n_pts = static_cast<std::int64_t>(ground_points.rows());
    DEMResult dem;
    dem.resolution = params.resolution;

    if (n_pts == 0) {
        dem.elevation.resize(0, 0);
        dem.valid_mask.resize(0, 0);
        dem.x_coords.resize(0);
        dem.y_coords.resize(0);
        dem.x_origin = 0.0;
        dem.y_origin = 0.0;
        dem.rows = 0;
        dem.cols = 0;
        return dem;
    }

    const int num_threads = resolve_num_threads(params.num_threads);
    const double search_radius =
        (params.search_radius > 0.0) ? params.search_radius : (2.5 * params.resolution);
    const double radius_sq = search_radius * search_radius;

    // Step 1: Parallel finiteness check and XY bounding box reduction.
    const double pos_inf = std::numeric_limits<double>::infinity();
    const double neg_inf = -std::numeric_limits<double>::infinity();

    std::vector<double> t_min_x(static_cast<std::size_t>(num_threads), pos_inf);
    std::vector<double> t_max_x(static_cast<std::size_t>(num_threads), neg_inf);
    std::vector<double> t_min_y(static_cast<std::size_t>(num_threads), pos_inf);
    std::vector<double> t_max_y(static_cast<std::size_t>(num_threads), neg_inf);
    std::vector<std::uint8_t> t_invalid(static_cast<std::size_t>(num_threads), 0);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double lx_min = pos_inf;
        double lx_max = neg_inf;
        double ly_min = pos_inf;
        double ly_max = neg_inf;
        std::uint8_t local_bad = 0;

        #pragma omp for schedule(static)
        for (std::int64_t i = 0; i < n_pts; ++i) {
            const double x = ground_points(i, 0);
            const double y = ground_points(i, 1);
            const double z = ground_points(i, 2);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                local_bad = 1;
                continue;
            }
            if (x < lx_min) lx_min = x;
            if (x > lx_max) lx_max = x;
            if (y < ly_min) ly_min = y;
            if (y > ly_max) ly_max = y;
        }

        t_min_x[static_cast<std::size_t>(tid)] = lx_min;
        t_max_x[static_cast<std::size_t>(tid)] = lx_max;
        t_min_y[static_cast<std::size_t>(tid)] = ly_min;
        t_max_y[static_cast<std::size_t>(tid)] = ly_max;
        t_invalid[static_cast<std::size_t>(tid)] = local_bad;
    }

    for (int t = 0; t < num_threads; ++t) {
        if (t_invalid[static_cast<std::size_t>(t)] != 0) {
            throw std::invalid_argument(
                "build_idw_dem: ground_points contain NaN or Inf coordinates."
            );
        }
    }

    double min_x = pos_inf;
    double max_x = neg_inf;
    double min_y = pos_inf;
    double max_y = neg_inf;
    for (int t = 0; t < num_threads; ++t) {
        min_x = std::min(min_x, t_min_x[static_cast<std::size_t>(t)]);
        max_x = std::max(max_x, t_max_x[static_cast<std::size_t>(t)]);
        min_y = std::min(min_y, t_min_y[static_cast<std::size_t>(t)]);
        max_y = std::max(max_y, t_max_y[static_cast<std::size_t>(t)]);
    }

    const double res = params.resolution;
    const double cols_d = std::floor((max_x - min_x) / res) + 1.0;
    const double rows_d = std::floor((max_y - min_y) / res) + 1.0;

    constexpr double kMaxDemCells = 50000000.0;
    if (!std::isfinite(cols_d) || !std::isfinite(rows_d) ||
        cols_d > kMaxDemCells || rows_d > kMaxDemCells ||
        (cols_d * rows_d) > kMaxDemCells) {
        throw std::invalid_argument(
            "build_idw_dem: DEM grid exceeds 50,000,000 cells; increase resolution."
        );
    }

    const int cols = std::max(1, static_cast<int>(cols_d));
    const int rows = std::max(1, static_cast<int>(rows_d));

    dem.x_origin = min_x;
    dem.y_origin = min_y;
    dem.rows = rows;
    dem.cols = cols;
    dem.x_coords.resize(cols);
    dem.y_coords.resize(rows);

    for (int c = 0; c < cols; ++c) {
        dem.x_coords[c] = min_x + (static_cast<double>(c) + 0.5) * res;
    }
    for (int r = 0; r < rows; ++r) {
        dem.y_coords[r] = min_y + (static_cast<double>(r) + 0.5) * res;
    }

    // Step 2: Build flattened 2D CSR spatial grid over (x, y).
    // Choosing bucket_size = max(resolution, search_radius) bounds total buckets <= rows * cols
    // and guarantees every radial query inspects at most a 3x3 neighborhood of buckets.
    const double bucket_size = std::max(res, search_radius);
    const double inv_bucket = 1.0 / bucket_size;
    const std::int64_t b_cols =
        std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((max_x - min_x) * inv_bucket)) + 1);
    const std::int64_t b_rows =
        std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((max_y - min_y) * inv_bucket)) + 1);
    const std::int64_t num_buckets = b_rows * b_cols;

    std::vector<std::int64_t> pt_bucket(static_cast<std::size_t>(n_pts));
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t i = 0; i < n_pts; ++i) {
        std::int64_t bc = static_cast<std::int64_t>(
            std::floor((ground_points(i, 0) - min_x) * inv_bucket)
        );
        std::int64_t br = static_cast<std::int64_t>(
            std::floor((ground_points(i, 1) - min_y) * inv_bucket)
        );
        bc = std::clamp<std::int64_t>(bc, 0, b_cols - 1);
        br = std::clamp<std::int64_t>(br, 0, b_rows - 1);
        pt_bucket[static_cast<std::size_t>(i)] = br * b_cols + bc;
    }

    std::vector<std::int64_t> bucket_offsets(static_cast<std::size_t>(num_buckets + 1), 0);
    for (std::int64_t i = 0; i < n_pts; ++i) {
        ++bucket_offsets[static_cast<std::size_t>(pt_bucket[static_cast<std::size_t>(i)] + 1)];
    }
    for (std::int64_t b = 0; b < num_buckets; ++b) {
        bucket_offsets[static_cast<std::size_t>(b + 1)] +=
            bucket_offsets[static_cast<std::size_t>(b)];
    }

    std::vector<std::int64_t> write_cursor = bucket_offsets;
    std::vector<Point2DZ> sorted_pts(static_cast<std::size_t>(n_pts));
    for (std::int64_t i = 0; i < n_pts; ++i) {
        const std::int64_t b = pt_bucket[static_cast<std::size_t>(i)];
        const std::int64_t dst = write_cursor[static_cast<std::size_t>(b)]++;
        sorted_pts[static_cast<std::size_t>(dst)] = Point2DZ{
            ground_points(i, 0),
            ground_points(i, 1),
            ground_points(i, 2)
        };
    }
    {
        std::vector<std::int64_t>().swap(write_cursor);
        std::vector<std::int64_t>().swap(pt_bucket);
    }

    // Step 3: Parallel IDW interpolation over all DEM raster cells.
    dem.elevation.resize(rows, cols);
    dem.valid_mask.resize(rows, cols);

    const std::int64_t total_dem_cells =
        static_cast<std::int64_t>(rows) * static_cast<std::int64_t>(cols);
    const std::int64_t cols_i64 = static_cast<std::int64_t>(cols);
    const bool power_is_two = (std::abs(params.power - 2.0) < 1e-12);
    const bool power_is_one = (std::abs(params.power - 1.0) < 1e-12);
    const double half_power = 0.5 * params.power;
    const int min_nbrs = params.min_neighbors;
    const double nodata = params.nodata_value;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t cell_idx = 0; cell_idx < total_dem_cells; ++cell_idx) {
        const std::int64_t r = cell_idx / cols_i64;
        const std::int64_t c = cell_idx % cols_i64;
        const double cx = dem.x_coords[c];
        const double cy = dem.y_coords[r];

        const std::int64_t bc_min = std::max<std::int64_t>(
            0,
            static_cast<std::int64_t>(std::floor((cx - search_radius - min_x) * inv_bucket))
        );
        const std::int64_t bc_max = std::min<std::int64_t>(
            b_cols - 1,
            static_cast<std::int64_t>(std::floor((cx + search_radius - min_x) * inv_bucket))
        );
        const std::int64_t br_min = std::max<std::int64_t>(
            0,
            static_cast<std::int64_t>(std::floor((cy - search_radius - min_y) * inv_bucket))
        );
        const std::int64_t br_max = std::min<std::int64_t>(
            b_rows - 1,
            static_cast<std::int64_t>(std::floor((cy + search_radius - min_y) * inv_bucket))
        );

        double sum_wz = 0.0;
        double sum_w = 0.0;
        double exact_sum_z = 0.0;
        int exact_count = 0;
        int neighbor_count = 0;

        for (std::int64_t br = br_min; br <= br_max; ++br) {
            const std::int64_t row_off = br * b_cols;
            for (std::int64_t bc = bc_min; bc <= bc_max; ++bc) {
                const std::int64_t b_idx = row_off + bc;
                const std::int64_t start = bucket_offsets[static_cast<std::size_t>(b_idx)];
                const std::int64_t end = bucket_offsets[static_cast<std::size_t>(b_idx + 1)];

                for (std::int64_t p_idx = start; p_idx < end; ++p_idx) {
                    const Point2DZ& pt = sorted_pts[static_cast<std::size_t>(p_idx)];
                    const double dx = pt.x - cx;
                    const double dy = pt.y - cy;
                    const double dist_sq = dx * dx + dy * dy;
                    if (dist_sq > radius_sq) {
                        continue;
                    }

                    ++neighbor_count;
                    if (dist_sq < 1e-18) {  // dist_2d < 1e-9
                        exact_sum_z += pt.z;
                        ++exact_count;
                    } else if (exact_count == 0) {
                        double w = 0.0;
                        if (power_is_two) {
                            w = 1.0 / dist_sq;
                        } else if (power_is_one) {
                            w = 1.0 / std::sqrt(dist_sq);
                        } else {
                            w = 1.0 / std::pow(dist_sq, half_power);
                        }
                        sum_wz += w * pt.z;
                        sum_w += w;
                    }
                }
            }
        }

        if (neighbor_count >= min_nbrs) {
            if (exact_count > 0) {
                dem.elevation(r, c) = exact_sum_z / static_cast<double>(exact_count);
            } else {
                dem.elevation(r, c) = sum_wz / sum_w;
            }
            dem.valid_mask(r, c) = static_cast<std::uint8_t>(1);
        } else {
            dem.elevation(r, c) = nodata;
            dem.valid_mask(r, c) = static_cast<std::uint8_t>(0);
        }
    }

    return dem;
}

CSFDEMResult csf_filter_and_dem(
    const ConstPointsRef& points,
    const CSFParams& csf_params,
    const DEMParams& dem_params
) {
    CSFDEMResult out;
    out.csf = csf_ground_filter(points, csf_params);

    const std::int64_t n_ground = static_cast<std::int64_t>(out.csf.ground_indices.size());
    MatrixX3dRM ground_points(n_ground, 3);

    const int num_threads = resolve_num_threads(
        (csf_params.num_threads > 0) ? csf_params.num_threads : dem_params.num_threads
    );

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t k = 0; k < n_ground; ++k) {
        const std::int64_t src_idx = out.csf.ground_indices[k];
        ground_points(k, 0) = points(src_idx, 0);
        ground_points(k, 1) = points(src_idx, 1);
        ground_points(k, 2) = points(src_idx, 2);
    }

    out.dem = build_idw_dem(ground_points, dem_params);
    return out;
}

}  // namespace pc_geo_ops
