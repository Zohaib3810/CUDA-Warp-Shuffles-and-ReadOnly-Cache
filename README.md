# CUDA Advanced Optimizations: Warp Shuffles & Read-Only Cache

This repository contains CUDA C++ implementations and performance benchmarks for **Lab #13 (Parallel and Distributed Computing)**, demonstrating low-level GPU optimization techniques on an NVIDIA Tesla T4 (`sm_75`).

---

## Overview

1. **Task 1 — Parallel Reduction (`task1.cu`):** Compares a naive global memory `atomicAdd` reduction against a two-stage register-level warp shuffle reduction (`__shfl_down_sync`) combined with shared memory over an array of $10,000,000$ integers.
2. **Task 2 — Matrix Multiplication (`task2.cu`):** Evaluates the impact of routing immutable matrix reads through the GPU's Read-Only Data Cache using the `__ldg()` intrinsic versus standard global memory reads on $1024 \times 1024$ single-precision floating-point matrices.

---

## Prerequisites & Environment

- **Hardware:** NVIDIA GPU (tested on Google Colab Tesla T4, Compute Capability 7.5)
- **Software:** NVIDIA CUDA Toolkit (`nvcc` 13.0+), C++11 or later
- **Optional (Visualization):** Python 3 with `matplotlib`

---

## Compilation & Execution

Compile each kernel with `-O3` optimization targeting your GPU's compute architecture:

```bash
# Detect compute capability automatically and compile Task 1
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.')
nvcc -O3 -arch=sm_$ARCH task1.cu -o task1
./task1

# Compile and run Task 2
nvcc -O3 -arch=sm_$ARCH task2.cu -o task2
./task2
