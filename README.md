# Parallel Image Convolution using OpenMP

**Course:** Parallel & Distributed Computing (CY426), Air University, Islamabad - Spring 2026  
**Team:** Rahemeen Khan (241556), Hassan Shahid (241494, lead), Kashaf Zahra (241538)  
**Instructor:** Mr. Ahmed Nawaz  
**Current milestone:** OpenMP parallel implementation + correctness verification + speedup benchmarks (tag `v0.3-openmp`)

A 2-D RGB image convolution engine (`blur`, `sharpen`, `edge`, `emboss`, `blur5`, `blur9`) comparing a single-thread C++17 sequential baseline (`seq_conv`) against a multi-threaded OpenMP implementation (`omp_conv`) across three decomposition variants (`rows`, `collapse`, `tiles`).

## Build & Run
```bash
mkdir -p build
g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
g++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_omp.cpp -o build/omp_conv
./build/seq_conv --gen-tests dummy dummy
./build/omp_conv tests/large_12mp.png build/out_omp.png blur5 4 5 rows
```

## Verify Correctness & Reproduce Benchmarks
```bash
python3 tests/verify_parallel.py
./benchmarks/run_parallel.sh
```
