# Parallel Image Convolution using OpenMP, MPI & Hybrid (MPI+OpenMP)

**Course:** Parallel & Distributed Computing (CY426) - Air University, Islamabad (Spring 2026)  
**Instructor:** Mr. Ahmed Nawaz  
**Group Members:**
- **Hassan Shahid** (241494) - Team Lead
- **Rahemeen Khan** (241556)
- **Kashaf Zahra** (241538)

**Release Tag:** v0.4-milestone4 (Sequential + OpenMP + Pure MPI + Hybrid MPI+OpenMP)

## Project Overview
2-D RGB Image Convolution Engine implemented across four C++17 paradigms:
1. **Sequential Baseline (src/sequential.cpp):** Single-threaded row-major reference (seq_conv).
2. **Shared-Memory OpenMP (src/parallel_omp.cpp):** Multi-threaded engine (omp_conv) with rows, collapse, and tiles decompositions.
3. **Distributed-Memory MPI (src/parallel_mpi.cpp):** Process-parallel engine (mpi_conv) using 1-D row slabs and non-blocking halo exchange.
4. **Hybrid MPI + OpenMP (src/parallel_hybrid.cpp):** Hierarchical engine (hybrid_conv) combining inter-rank MPI distribution with intra-rank OpenMP threads.

## Supported Filters
- blur (3x3), sharpen (3x3), edge (3x3), emboss (3x3), blur5 (5x5), blur9 (9x9)

## Peak Strong Scaling Summary (12 MP Image, P = 4 Workers)
| Kernel | Sequential | OpenMP (1x4) | Pure MPI (4x1) | Hybrid (2x2 / 4x1) |
| :--- | :---: | :---: | :---: | :---: |
| 3x3 (blur) | 4102.72 ms | 2739.17 ms (1.50x) | 1667.57 ms (2.46x) | 1799.88 ms (2.28x) |
| 5x5 (blur5) | 7767.94 ms | 5063.55 ms (1.53x) | 3917.84 ms (1.98x) | 4718.22 ms (1.65x) |
| 9x9 (blur9) | 23594.00 ms | 11017.20 ms (2.14x) | 10956.30 ms (2.15x) | 11122.50 ms (2.12x) |
