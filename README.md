# Parallel Image Convolution using OpenMP, MPI & Hybrid (MPI+OpenMP)

![C++17](https://img.shields.io/badge/C++-17-blue.svg) ![OpenMP](https://img.shields.io/badge/OpenMP-Shared%20Memory-green.svg) ![MPI](https://img.shields.io/badge/OpenMPI-Distributed%20Memory-orange.svg) ![Hybrid](https://img.shields.io/badge/Hybrid-MPI%2BOpenMP-purple.svg) ![Release](https://img.shields.io/badge/Release-v0.4--milestone4-brightgreen.svg)

**Course:** Parallel & Distributed Computing (CY426) — Department of Cyber Security, Air University, Islamabad (Spring 2026)  
**Instructor:** Mr. Ahmed Nawaz  

| Group Member | Roll Number | Role |
| :--- | :---: | :--- |
| **Hassan Shahid** | 241494 | Team Lead — Architecture, OpenMP & Hybrid Integration |
| **Rahemeen Khan** | 241556 | MPI Halo Exchange, Verification & Benchmarking |
| **Kashaf Zahra** | 241538 | Kernel Design, Scaling Analysis & Documentation |

---

## Why Parallelize 2-D Image Convolution?
2-D stencil convolution is a core operation in computer vision, medical imaging, and CNNs. Applying a $k \times k$ kernel across a 12-megapixel RGB image requires **$3 \times 12\times 10^6 \times k^2$** multiply-accumulate operations (nearly **3 billion MACs** for a $9\times 9$ filter), taking **23.59 seconds** sequentially. This repository implements, verifies, and benchmarks four C++17 execution paradigms to eliminate that bottleneck.

## Four Execution Paradigms
1. **Sequential Baseline (src/sequential.cpp):** Single-threaded row-major reference engine (seq_conv).
2. **Shared-Memory OpenMP (src/parallel_omp.cpp):** Multi-threaded engine (omp_conv) supporting rows, collapse(2), and 2-D cache-blocked tiles decompositions.
3. **Distributed-Memory Pure MPI (src/parallel_mpi.cpp):** Process-parallel engine (mpi_conv) using 1-D horizontal slab partitioning (MPI_Scatterv / MPI_Gatherv) and non-blocking point-to-point halo exchange (MPI_Irecv / MPI_Isend).
4. **Hybrid MPI + OpenMP (src/parallel_hybrid.cpp):** Hierarchical two-level parallel engine (hybrid_conv) combining inter-rank MPI slab distribution (MPI_THREAD_FUNNELED) with intra-rank OpenMP thread teams.

## Quick Build & Run
    mkdir -p build
    g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
    g++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_omp.cpp -o build/omp_conv
    mpic++ -O3 -std=c++17 -Iinclude src/parallel_mpi.cpp -o build/mpi_conv
    mpic++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_hybrid.cpp -o build/hybrid_conv

    ./build/omp_conv tests/large_12mp.png build/out_omp.png blur5 4 5 rows
    mpirun --oversubscribe -np 4 ./build/mpi_conv tests/large_12mp.png build/out_mpi.png blur5 5
    mpirun --oversubscribe -np 2 ./build/hybrid_conv tests/large_12mp.png build/out_hyb.png blur5 2 5

## Experimental Results & Scaling Charts
All 54/54 MPI and Hybrid output checks are byte-identical to the sequential reference (max|diff| == 0). Across a 78-configuration campaign (benchmarks/m4_campaign.csv):
- **Large Workloads (12 MP):** Pure MPI (4x1) achieves **2.46x** speedup on 3x3, **1.98x** on 5x5, and **2.15x** on 9x9 by isolating process caches.
- **Hybrid Advantage:** Hybrid (2x2) matches Pure MPI on compute-heavy 9x9 (**2.00x**) while cutting MPI halo communication overhead by **12x** (79.7 ms vs. 958.7 ms).

![Strong Scaling Curves](docs/strong_scaling.png)

![Weak Scaling Efficiency](docs/weak_scaling.png)


- Contributor: kashafzahra98765-code
