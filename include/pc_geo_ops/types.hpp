#pragma once

#include <cstdint>
#include <Eigen/Core>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pc_geo_ops {

// Row-major Eigen types for zero-copy C-contiguous NumPy interoperability.
using MatrixX3dRM   = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using MatrixX3i64RM = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 3, Eigen::RowMajor>;
using MatrixXdRM    = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixXu8RM   = Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Matrix4dRM    = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

using VectorXd   = Eigen::VectorXd;
using VectorXi64 = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
using VectorXu8  = Eigen::Matrix<std::uint8_t, Eigen::Dynamic, 1>;

using ConstPointsRef = Eigen::Ref<const MatrixX3dRM>;
using ConstVecRef    = Eigen::Ref<const VectorXd>;

inline bool has_openmp() noexcept {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

inline int max_threads() noexcept {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int resolve_num_threads(int requested) noexcept {
#ifdef _OPENMP
    const int hw = omp_get_max_threads();
    if (requested <= 0) {
        return hw > 0 ? hw : 1;
    }
    return requested;
#else
    (void)requested;
    return 1;
#endif
}

}  // namespace pc_geo_ops
