# Benchmarks & Provenance (`pc-geo-ops`)

- [`colab_5m_benchmark.json`](colab_5m_benchmark.json): Full hardware/compiler provenance, 4-operator numerical & geometric accuracy audit (`N = 1,000,000`), and 4-backend wall-clock latency & isolated child-process `/proc/self/status` `VmHWM` physical RSS overhead measurements across `N = 1,000,000` and `N = 5,000,000` points on Google Colab Linux (`Intel(R) Xeon(R) CPU @ 2.20GHz`, `1` physical core / `2` SMT threads, `12.67 GB` RAM, `GCC 13.3.0`, `-O3 -march=native -fopenmp`, `Open3D 0.20.0`, `NumPy 2.4.6`).

## Reproduction on Linux / Google Colab

```bash
pip install .
pip install open3d scipy matplotlib
python scripts/run_benchmarks_and_plots.py \
  --out-json benchmarks/colab_5m_benchmark.json \
  --out-fig assets/pc_geo_ops_benchmarks.png
```
