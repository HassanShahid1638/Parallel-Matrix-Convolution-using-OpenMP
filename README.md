# Parallel Image Convolution using OpenMP, MPI & Hybrid (MPI+OpenMP)

**Course:** Parallel & Distributed Computing (CY426), Air University, Islamabad - Spring 2026  
**Team:** Rahemeen Khan (241556), Hassan Shahid (241494, lead), Kashaf Zahra (241538)  
**Instructor:** Mr. Ahmed Nawaz  
**Current milestone:** Complete Multi-Paradigm Implementations (OpenMP, Pure MPI, Hybrid MPI+OpenMP) + Strong & Weak Scaling Campaign (tag `v0.4-milestone4`)

## Build All 4 Engines
```bash
mkdir -p build
g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
g++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_omp.cpp -o build/omp_conv
mpic++ -O3 -std=c++17 -Iinclude src/parallel_mpi.cpp -o build/mpi_conv
mpic++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_hybrid.cpp -o build/hybrid_conv
```

## Run & Verify
```bash
./build/omp_conv tests/large_12mp.png build/out_omp.png blur5 4 5 rows
mpirun --oversubscribe -np 4 ./build/mpi_conv tests/large_12mp.png build/out_mpi.png blur5 5
mpirun --oversubscribe -np 2 ./build/hybrid_conv tests/large_12mp.png build/out_hyb.png blur5 2 5
python3 tests/verify_m4.py
./benchmarks/run_m4_campaign.sh
```
