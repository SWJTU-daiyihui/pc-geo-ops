# pc-geo-ops

面向三维激光雷达（Airborne / Mobile / Automotive LiDAR）与 GIS 点云底层几何处理的 **C++17 + Eigen3 + OpenMP + PyBind11** 零 PCL 依赖算子库，提供行主序零拷贝 NumPy 接口、64 位无碰撞体素哈希及逆映射、扁平化三维 CSR 体素网格邻域滤波与局部协方差特征、布料模拟地面滤波（CSF）与反距离加权（IDW）规则格网 DEM，以及基于 `se(3)` 李代数与 Huber 鲁棒核函数的多线程阻尼 Point-to-Plane ICP。

![Benchmark and Audit Overview](assets/pc_geo_ops_benchmarks.png)

---

## 一、核心算子与底层工程设计

1. **64 位无碰撞空间体素哈希下采样（`voxel_downsample`）**
   - 对输入点量化坐标平移至非负局部网格后，以每轴 `21-bit`（单轴跨度上限 `2,097,151` 体素，`5 cm` 分辨率下覆盖 `> 104 km`）编码为无碰撞 64 位整数键值。
   - 采用 **64 分片 Fibonacci 开放寻址平坦哈希表**（消除 `std::unordered_map` 逐节点堆分配与多线程原子竞争）加 **4 趟 16-bit 基数排序**，同步输出聚合质心、平均强度、体素整数坐标、点数统计与 **`raw_to_voxel` 确定性逆映射索引**（单线程与多线程逐位一致，可直接作为三维稀疏卷积 / 点云深度学习管线的前端体素化层）。

2. **扁平化三维 CSR 体素网格加速的统计离群点剔除与几何特征（`statistical_outlier_removal` / `compute_geometric_features`）**
   - 将点云按空间体素键重排为连续内存布局的压缩稀疏行（CSR）网格，使邻域扫描命中连续缓存行。
   - **统计离群点剔除（SOR）**：基于分位数自适应体素尺度、固定容量最大堆 Chebyshev 壳层精确边界终止判据（$d_{\max}^2 \le d_{\text{boundary}}^2$）与二级宏块 AABB 剪枝回退，保证远距孤立噪点的精确 $k$-NN 均距计算。
   - **局部协方差特征值描述子**：以查询点为中心做局部去均值（消除百万米级 UTM 大坐标灾难性抵消），通过 `Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>`（$\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$）计算定向单位法向（$n_z \ge 0$）及 **Linearity** $(\lambda_1-\lambda_2)/\lambda_1$、**Planarity** $(\lambda_2-\lambda_3)/\lambda_1$、**Sphericity** $\lambda_3/\lambda_1$、**Verticality** $1-|n_z|$。

3. **布料模拟地面滤波与二维网格加速 IDW DEM（`csf_ground_filter` / `build_idw_dem` / `csf_filter_and_dem`）**
   - **CSF 地面分离**（Zhang et al., 2016）：反转点云高程（$z_{\text{inv}} = -z$）构建最低地形约束面，通过多源层同步 8 邻域波前 BFS 填充空洞粒子；在 OpenMP 持久线程组内执行 Verlet 重力步进、**红黑奇偶无竞争弹簧约束扫描**（双可动粒子权重 `0.5`，单端锚定粒子权重 `0.875`）、地形碰撞钉扎、陡坡边缘平滑及双线性插值地面/非地面分类。
   - **规则格网 IDW DEM**：基于二维扁平化 CSR 空间桶索引加速半径搜索，支持任意幂指数 $p > 0$（内置 $p=1, 2$ 快速路径）、最小邻域点数掩膜与 `NaN` 无数据标记。

4. **多线程阻尼鲁棒 Point-to-Plane ICP（`se3_exp` / `point_to_plane_icp`）**
   - 目标点与单位法向打包存储于扁平化三维 CSR 网格，在 `max_correspondence_dist` 球域内执行精确最近邻匹配。
   - 每个 OpenMP 分块独立累加局部栈上 `6×6` 正规方程 $H = \frac{1}{M}\sum w_i J_i^\top J_i$ 与 $b = \frac{1}{M}\sum w_i r_i J_i^\top$（其中 $r_i = n_j^\top(p'_i - q_j)$，$J_i = [(p'_i \times n_j)^\top,\; n_j^\top]$，Huber IRLS 权重 $w_i = \min(1, \delta / |r_i|)$），经确定性归约后通过阻尼 `LDLT` 求解 $(H + \lambda I_6)\,\delta\xi = -b$。
   - 通过手写 `se(3)` 指数映射（小角度采用 6 阶 Horner 泰勒展开防除零，常规角度采用 Rodrigues 旋转与 $SO(3)$ 左雅可比）左乘更新位姿 $T \leftarrow \exp(\delta\xi^\wedge)T$，并以 `JacobiSVD` 极分解保持旋转矩阵严格正交（$\det R = +1$）。

5. **零拷贝行主序 PyBind11 接口与双平台 CI**
   - C++ 核心统一采用 `Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>` 与 `Eigen::Ref<const MatrixX3dRM>`，对 C 连续 `float64 (N, 3)` NumPy 数组实现**零内存拷贝直传**（非连续或 `float32` 输入自动安全转换），并在全部重计算算子释放 Python GIL（`py::gil_scoped_release`）。
   - 全程使用带符号 `std::int64_t` OpenMP 循环索引与三级 `Eigen3` 解析策略，通过 `.github/workflows/ci.yml` 覆盖 `ubuntu-latest`（GCC）与 `windows-latest`（MSVC）× Python `3.10 / 3.12` 的 C++ GoogleTest 与 `pytest` 回归矩阵。

---

## 二、算子管线示意

```mermaid
flowchart LR
    A["C 连续 NumPy 点云 (N, 3)<br/>Eigen::Ref 零拷贝直传"] --> B["64-bit 分片平坦体素哈希<br/>质心 / 强度聚合 + raw_to_voxel 逆映射"]
    B --> C["扁平三维 CSR 体素网格<br/>精确 k-NN SOR 滤波 & 去均值局部 PCA 描述子"]
    C --> D["红黑无竞争 CSF 布料模拟<br/>地面 / 非地面剥离 + 2D CSR IDW DEM"]
    C --> E["6x6 阻尼 Huber-IRLS 正规方程<br/>se(3) 指数映射 Point-to-Plane ICP"]
```

---

## 三、Colab Linux 编译实测结果

全部数值均直接溯源于 [benchmarks/colab_5m_benchmark.json](benchmarks/colab_5m_benchmark.json)。

- **实测硬件与工具链环境**：Google Colab Linux（`Linux-6.6.159+-x86_64-with-glibc2.39`），`Intel(R) Xeon(R) CPU @ 2.20GHz`（`1` 物理核 / `2` SMT 超线程逻辑核，`12.67 GB` 内存），`g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`（`-O3 -march=native -fopenmp`，OpenMP `4.5`），Python `3.13.18`，NumPy `2.4.6`，Open3D `0.20.0`。
- **测试场景**：`seed=2026` 合成 `400 m` 弯曲山地铁路走廊多尺度点云（`1,000,000` 点与 `5,000,000` 点），包含连续起伏山体与 `1:2` 路基边坡（`68.0%`，含建筑物屋顶激光遮挡盲区）、双线 4 根钢轨（`1.0%`）、接触网/承力索/吊弦与支柱（`4.5%`）、6 栋双坡屋顶附属建筑（`9.5%`）、44 簇多层树冠植被（`15.5%`）及空中多路径离群噪点（`1.5%`）。
- **内存统计口径**：每个 `(规模, 算子, 后端)` 均在独立 `execve` 子进程中预加载 `.npy` 输入后读取 Linux 内核 `/proc/self/status` 的 `VmHWM - VmRSS_before`（`peak_rss_delta_mb`），完全隔离父进程历史水位与第三方库导入基线。

### 3.1 数值与几何精度核验（`N = 1,000,000`）

| 核验维度 | 核验配置 | 实测指标 | 阈值要求 | 结果 |
| :--- | :--- | :--- | :---: | :---: |
| 体素哈希质心/强度与逆映射 | `voxel_size = 0.20 m`（`653,245` 体素） | 质心与强度最大绝对误差 `0.0`；`raw_to_voxel` 往返一致率 `100.0%`；`1T` 与 `2T` 逐位一致 | `< 1e-12` | 通过 |
| 大坐标 UTM 法向与精确 SOR | 倾斜平面平移至 `[5e5, 4.2e6, 1250] m`；`k = 20` | 本地面法向最大 $L_2$ 误差 `6.34e-16`；UTM 大坐标法向最大 $L_2$ 误差 **`2.47e-10`**（角度误差 `0.0 rad`）；SOR 均距最大偏差 `7.11e-15 m` | `< 1e-4` | 通过 |
| CSF 地面剥离与 `0.5 m` IDW DEM | `cloth = 1.0 m`，`threshold = 0.48 m`，`234×800` DEM | 严格地形地面点 **`F1 = 98.75%`**（`OA = 98.30%`）；道床表面 `F1 = 99.49%`；DEM 相对解析地形 **`RMSE = 0.0375 m`**（`MAE = 0.0114 m`） | `F1 > 97%`, `RMSE < 0.08 m` | 通过 |
| `20%` 粗差外点下 Point-to-Plane ICP | `20%` 非对称外点污染，Huber $\delta = 8\times 10^{-5}$ | Huber `se(3)` 旋转误差 **`2.38e-7 rad`**，平移误差 **`3.27e-5 m`**；无权 $L_2$ ICP 平移误差停滞于 `0.1835 m`（误差降低 **`5614.7×`**） | `< 1e-4 rad / m` | 通过 |

### 3.2 五百万点（`N = 5,000,000`）四组耗时与物理内存增量对比

> 注：纯 Python/NumPy 组在不做任何线性外推的前提下，对体素哈希与 CSF+IDW DEM 直接运行全量 `5,000,000` 点；对邻域 PCA 法向与迭代 SOR / ICP 分别运行实测可完成的 `1,000,000` 点（`@1M`）与 `200,000` 点（`@200k`），并在表中显式标注实际点数 $N$ 与吞吐率（`Mpts/s`）。Open3D 的耗时仅统计其纯 C++ 算子执行时间（不含 `Vector3dVector` 容器拷贝耗时 `143~750 ms`），但其容器拷贝开销已如实计入子进程 `VmHWM` 内存增量。

| 算子 | Pure Python / NumPy<br/>中位耗时 / 吞吐 / `VmHWM Δ` | Open3D `0.20.0` (`N=5M`)<br/>中位耗时 / 吞吐 / `VmHWM Δ` | `pc_geo_ops` (`C++17, 1T`, `N=5M`)<br/>中位耗时 / 吞吐 / `VmHWM Δ` | `pc_geo_ops` (`OpenMP 2T`, `N=5M`)<br/>中位耗时 / 吞吐 / `VmHWM Δ` | `OpenMP 2T` 相对加速比与内存对比 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `voxel_downsample`<br/>(`0.20 m` + 强度 + `raw_to_voxel`) | `2,683.76 ms` (`N=5M`)<br/>`1.8631 Mpts/s` / `+499.38 MB` | `3,973.69 ms`<br/>`1.2583 Mpts/s` / `+481.25 MB` | **`966.65 ms`**<br/>`5.1725 Mpts/s` / **`+467.79 MB`** | `1,015.16 ms` (min `832.79 ms`)<br/>`4.9254 Mpts/s` / `+469.34 MB` | **`3.91×` vs Open3D**（`1T` 达 `4.11×`），`2.64×` vs NumPy；单物理核双超线程受内存带宽饱和约束 |
| `statistical_outlier_removal`<br/>(`k = 20, std = 2.0`) | `11,119.03 ms` (`@200k`)<br/>`0.0180 Mpts/s` / `+51.48 MB` | `50,951.81 ms`<br/>`0.0981 Mpts/s` / `+612.53 MB` | `34,589.22 ms`<br/>`0.1446 Mpts/s` / `+381.98 MB` | **`25,269.04 ms`**<br/>`0.1979 Mpts/s` / **`+381.75 MB`** | **`2.02×` vs Open3D**，`1.37×` vs `1T`，吞吐 **`10.99×` vs NumPy**；峰值内存比 Open3D 低 **`37.7%`** |
| `compute_geometric_features`<br/>(`r = 0.45 m, max_nn = 30`) | `13,394.78 ms` (`@1M`)<br/>`0.0747 Mpts/s` / `+535.31 MB` | `73,793.71 ms`<br/>`0.0678 Mpts/s` / `+777.99 MB` | `50,668.94 ms`<br/>`0.0987 Mpts/s` / `+700.41 MB` | **`36,625.92 ms`**<br/>`0.1365 Mpts/s` / **`+700.29 MB`** | **`2.01×` vs Open3D**，`1.38×` vs `1T`，吞吐 `1.83×` vs NumPy；内存比 Open3D 低 **`10.0%`**（且额外输出 4 项特征值描述子） |
| `csf_filter_and_dem`<br/>(`cloth = 1.0 m, DEM = 0.5 m`) | `19,184.16 ms` (`N=5M`)<br/>`0.2606 Mpts/s` / `+733.56 MB` | `N/A`<br/>（Open3D 原生不支持） | `2,471.50 ms`<br/>`2.0231 Mpts/s` / **`+263.45 MB`** | **`1,777.40 ms`**<br/>`2.8131 Mpts/s` / `+263.99 MB` | **`10.79×` vs NumPy**，`1.39×` vs `1T`；峰值内存仅为 NumPy 的 **`36.0%`**（低 `2.78×`） |
| `point_to_plane_icp`<br/>(`15 iters, Huber δ = 0.10 m`) | `30,712.42 ms` (`@200k`)<br/>`0.0065 Mpts/s` / `+53.05 MB` | `572,122.72 ms`<br/>`0.0087 Mpts/s` / `+738.95 MB` | `381,756.15 ms`<br/>`0.0131 Mpts/s` / **`+633.74 MB`** | **`263,296.26 ms`**<br/>`0.0190 Mpts/s` / `+633.82 MB` | **`2.17×` vs Open3D**，`1.45×` vs `1T`（双超线程并行效率 `72.5%`），吞吐 `2.92×` vs NumPy；内存比 Open3D 低 **`14.2%`** |

### 3.3 一百万点（`N = 1,000,000`）四组中位耗时汇总

| 算子（`N = 1,000,000`） | Pure Python / NumPy | Open3D `0.20.0` | `pc_geo_ops` (`1T`) | `pc_geo_ops` (`OpenMP 2T`) | `OpenMP 2T` 加速比 / `VmHWM Δ` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `voxel_downsample` (`0.20 m`) | `292.35 ms` | `1,181.95 ms` | `234.74 ms` | **`197.07 ms`** | **`6.00×` vs Open3D**，`1.48×` vs NumPy（`+139.07 MB` vs Open3D `+187.17 MB`） |
| `statistical_outlier_removal` (`k = 20`) | `10,663.73 ms` (`@200k`) | `8,300.29 ms` | `5,295.85 ms` | **`3,609.01 ms`** | **`2.30×` vs Open3D**，`1.47×` vs `1T`，吞吐 **`14.74×` vs NumPy**（`+76.84 MB` vs Open3D `+158.23 MB`） |
| `compute_geometric_features` (`r = 0.45 m`) | `13,488.84 ms` | `11,255.59 ms` | `4,339.22 ms` | **`3,268.18 ms`** | **`3.44×` vs Open3D**，**`4.13×` vs NumPy**（`+170.55 MB` vs NumPy `+549.72 MB`） |
| `csf_filter_and_dem` (`1.0 m / 0.5 m`) | `4,578.97 ms` | `N/A` | `608.45 ms` | **`510.59 ms`** | **`8.97×` vs NumPy**，`1.19×` vs `1T`（`+54.02 MB` vs NumPy `+149.97 MB`） |
| `point_to_plane_icp` (`15 iters, Huber`) | `31,706.99 ms` (`@200k`) | `54,673.85 ms` | `25,521.22 ms` | **`18,920.78 ms`** | **`2.89×` vs Open3D**，`1.35×` vs `1T`，吞吐 **`8.40×` vs NumPy**（`+127.72 MB` vs Open3D `+148.96 MB`） |

---

## 四、快速开始

### 1. 编译与安装

需要支持 C++17 与 OpenMP 的编译器（Linux `GCC >= 9` / `Clang >= 12`，Windows `MSVC 2019+`）及 Python `>= 3.10`（若系统未预装 `Eigen3`，CMake 将在构建期自动拉取头文件版 `Eigen 3.4.0`）：

```bash
pip install .
# 如需在本地基准机器上启用 -march=native 指令集优化：
SKBUILD_CMAKE_DEFINE="PC_GEO_OPS_MARCH_NATIVE=ON" pip install .
```

### 2. 免数据集 5 秒端到端演示

无需外部点云文件，直接生成约 8 万点弯曲坡道走廊场景（地形、钢轨、接触线、建筑物、植被与噪点），串联执行全部 4 类 C++17 算子并校验 DEM 与 `SE(3)` 配准精度（Colab 实测总耗时 `0.30 s`）：

```bash
python demo.py
```

### 3. Python 零拷贝调用示例

```python
import numpy as np
import pc_geo_ops as pgo

# C 连续 float64 (N, 3) 数组通过 Eigen::Ref<const MatrixX3dRM> 零拷贝传入 C++17
xyz = np.ascontiguousarray(raw_xyz, dtype=np.float64)
intensity = np.ascontiguousarray(raw_intensity, dtype=np.float64)

# 1. 64 位无碰撞体素哈希下采样 + 深度学习原始点逆映射
vox = pgo.voxel_downsample(xyz, voxel_size=0.20, intensities=intensity)
per_point_voxel_centroids = vox.points[vox.raw_to_voxel]  # (N, 3) 100% 逆映射回投

# 2. 扁平化 CSR 网格 SOR 去噪与局部 PCA 几何特征 / 定向法向
sor = pgo.statistical_outlier_removal(vox.points, k_neighbors=20, std_multiplier=2.0)
feat = pgo.compute_geometric_features(sor.filtered_points, radius=0.45, max_nn=30)

# 3. CSF 布料模拟地面分离与 0.5 m 规则格网 IDW DEM
csf_dem = pgo.csf_filter_and_dem(
    sor.filtered_points,
    cloth_resolution=1.0,
    class_threshold=0.45,
    dem_resolution=0.5,
    dem_power=2.0,
)

# 4. OpenMP 多线程阻尼 Huber-IRLS Point-to-Plane se(3) ICP
icp = pgo.point_to_plane_icp(
    source_xyz,
    sor.filtered_points,
    feat.normals,
    max_correspondence_dist=0.75,
    use_huber=True,
    huber_delta=0.10,
)
print(icp.transform, icp.final_rmse, icp.converged)
```

### 4. 运行 C++17 GoogleTest 与 Python 回归测试

```bash
# C++17 原生 GoogleTest（19 项算子数值、边界与多线程一致性核验）
cmake -B build_cpp -DCMAKE_BUILD_TYPE=Release -DPC_GEO_OPS_BUILD_PYTHON=OFF -DPC_GEO_OPS_BUILD_TESTS=ON
cmake --build build_cpp --config Release -j
ctest --test-dir build_cpp -C Release --output-on-failure

# Python PyBind11 回归测试（21 项零拷贝指针、GIL 并发、UTM 大坐标与基准对齐测试）
pytest -v
```

---

## 五、目录结构

```text
pc-geo-ops/
├── include/pc_geo_ops/
│   ├── types.hpp                # 行主序 Eigen 零拷贝类型别名与 OpenMP 线程解析
│   ├── voxel_hash.hpp           # 算子 1：64 位无碰撞空间体素哈希与 raw_to_voxel 接口
│   ├── neighborhood.hpp         # 算子 2：扁平三维 CSR 网格 SOR 与局部 PCA 几何描述子接口
│   ├── csf_dem.hpp              # 算子 3：CSF 布料模拟地面滤波与二维网格 IDW DEM 接口
│   └── icp.hpp                  # 算子 4：se(3) 指数映射与阻尼 Huber Point-to-Plane ICP 接口
├── src/
│   ├── voxel_hash.cpp           # 64 分片开放寻址平坦哈希表 + 4 趟 16-bit 基数排序实现
│   ├── neighborhood.cpp         # 扁平 CSR 体素网格、Chebyshev/宏块精确 k-NN 与去均值协方差实现
│   ├── csf_dem.cpp              # 反转地形投影、红黑无竞争弹簧松弛、陡坡修正与 2D CSR IDW 实现
│   └── icp.cpp                  # 目标点-法向紧致 CSR 网格、64 分块确定性正规方程归约与 LDLT 求解
├── python/
│   ├── bindings.cpp             # PyBind11 行主序零拷贝绑定与 GIL 释放封装
│   └── pc_geo_ops/
│       ├── __init__.py          # Python 类型安全包装与零拷贝校验工具
│       └── numpy_baseline.py    # 纯 Python/NumPy 参考实现（供精度对齐与基准对照）
├── tests/
│   ├── cpp/test_ops.cpp         # 19 项 C++17 GoogleTest 单元测试
│   └── test_pc_geo_ops.py       # 21 项 Python / PyBind11 单元与并发集成测试
├── scripts/
│   └── run_benchmarks_and_plots.py  # 1M/5M 四组独立子进程耗时/VmHWM 内存基准与 300 DPI 绘图脚本
├── benchmarks/
│   ├── colab_5m_benchmark.json  # Colab Linux 实测原始指标与硬件溯源记录
│   └── README.md                # 基准复现说明
├── assets/
│   └── pc_geo_ops_benchmarks.png    # 300 DPI 四子图实测可视化
├── .github/workflows/ci.yml     # Linux (GCC) + Windows (MSVC) 双平台自动编译与测试矩阵
├── CMakeLists.txt               # 零 PCL 依赖 CMake 构建脚本
├── pyproject.toml               # scikit-build-core PEP 517 打包配置
└── demo.py                      # 免数据集 < 5 秒端到端演示脚本
```

## 六、开源许可

本项目采用 [MIT License](LICENSE) 开源。
