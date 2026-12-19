# Parallel 2D RGB Image Convolution

High-performance comparison of **Sequential**, **OpenMP**, **Pure MPI**, and **Hybrid MPI+OpenMP** 2D RGB image convolution (`3x3` blur/sharpen/edge, `5x5` blur) with an **animated drag-and-drop Flask Web GUI** and bit-exact verification (`max|diff| == 0`).

## Team Members
- **HassanShahid1638** (Maintainer)
- **rahemeenkhann**
- **kashafzahra98765-code** (`kashafzahra98765@gmail.com`)

## Architecture
| Phase | Paradigm | Binary | Decomposition |
| :--- | :--- | :--- | :--- |
| Phase 1 | Sequential | `build/seq_conv` | Single-threaded reference verified vs NumPy |
| Phase 2 | OpenMP | `build/omp_conv` | Shared-memory `rows`, `collapse`, `tiles` |
| Phase 3a | Pure MPI | `build/mpi_conv` | Row-block scatter/gather + halo exchange |
| Phase 3b | Hybrid | `build/hybrid_conv` | `MPI_THREAD_FUNNELED` (ranks x threads) |

## Setup & Build (Ubuntu / Kali)
```bash
sudo apt-get update && sudo apt-get install -y build-essential git openmpi-bin libopenmpi-dev python3-numpy python3-pil python3-flask
mkdir -p build
g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
g++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_omp.cpp -o build/omp_conv
mpic++ -O3 -std=c++17 -Iinclude src/parallel_mpi.cpp -o build/mpi_conv
mpic++ -O3 -std=c++17 -fopenmp -Iinclude src/parallel_hybrid.cpp -o build/hybrid_conv
```

## Run Animated Live Web GUI
```bash
python3 web/app.py
```
Auto-opens `[http://127.0.0.1:5000](http://127.0.0.1:5000)` with drag-and-drop image upload, live speedup bars, and `max|diff| == 0` verification.

## Verification
```bash
python3 tests/verify_sequential.py
```
