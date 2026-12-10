# CUDA-Warp-Shuffles-and-ReadOnly-Cache
CUDA C++ benchmarks comparing register-level warp shuffle reductions (__shfl_down_sync) against global atomicAdd (~20.4x speedup), and evaluating Read-Only Cache (__ldg()) matrix multiplication on an NVIDIA Tesla T4.
