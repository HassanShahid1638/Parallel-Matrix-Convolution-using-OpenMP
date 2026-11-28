# Parallel Image Convolution using OpenMP

**Course:** Parallel & Distributed Computing (CY426), Air University, Islamabad - Spring 2026
**Team:** Rahemeen Khan (241556), Hassan Shahid (241494, lead), Kashaf Zahra (241538)
**Instructor:** Mr. Ahmed Nawaz
**Current milestone:** sequential baseline + initial timing results (tag `v0.2-sequential`)

A 2-D image convolution (blur, sharpen, edge detection) with a single-thread sequential baseline.
The OpenMP versions and the web interface are built in later milestones (see `docs/`).

## Requirements
- Linux (developed on Kali Linux), `g++` with C++17, `git`, `curl`
- Optional (for the correctness test): Python 3 with `numpy` and `Pillow`
- Image I/O uses the single-header `stb_image.h` / `stb_image_write.h` libraries (public domain / MIT, by Sean Barrett) - no other dependencies.

## Setup
```bash
sudo apt update && sudo apt install -y build-essential git curl
git clone https://github.com/HassanShahid1638/Parallel-Matrix-Convolution-using-OpenMP.git
cd Parallel-Matrix-Convolution-using-OpenMP
git checkout feature/sequential-baseline      # milestone code (also on main once merged)
mkdir -p build
```
The stb headers are already in `include/`. If they are missing:
```bash
curl -L https://raw.githubusercontent.com/nothings/stb/master/stb_image.h       -o include/stb_image.h
curl -L https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h -o include/stb_image_write.h
```

## Build
```bash
g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
```

## Run
```bash
./build/seq_conv --gen-tests dummy dummy          # creates 3 synthetic test images in tests/
./build/seq_conv <input.png> <output.png> <filter> [runs]
#   filter: blur (3x3) | sharpen (3x3) | edge (3x3) | blur5 (5x5)      runs: default 5
./build/seq_conv tests/large_12mp.png build/out_large.png blur 5
```
The program prints every run time (ms), the **median** time and the throughput (MP/s). Only the
convolution itself is timed; image decode/encode is excluded.

Test images: `small_0.25mp.png` (512x512), `medium_2mp.png` (1600x1250), `large_12mp.png` (4000x3000).

## Reproduce the baseline
```bash
./benchmarks/run_baseline.sh      # builds, runs 4 configs x 5 runs, saves machine info + results
```
Results from our machine are in `benchmarks/baseline_results.csv` and the milestone report.

## Benchmark results (sequential baseline)
Machine: Intel Core i5-3210M @ 2.50 GHz (4 CPUs visible to the OS), Kali Linux, g++ 15.3.0, `-O3 -std=c++17`.
Median of 5 runs, convolution only (no image I/O):

| Image | Kernel | Median time | Throughput |
|---|---|---|---|
| 512x512 (0.26 MP) | 3x3 blur | 103.3 ms | 2.54 MP/s |
| 1600x1250 (2 MP) | 3x3 blur | 669.1 ms | 2.99 MP/s |
| 4000x3000 (12 MP) | 3x3 blur | 3417.3 ms | 3.51 MP/s |
| 4000x3000 (12 MP) | 5x5 blur | 6585.9 ms | 1.82 MP/s |

Timings vary run to run (up to about 20% on the 12 MP blur), so the median is reported. Parallel
(OpenMP) results will be added in `v0.4-benchmarks`.

## Verify correctness
```bash
python3 tests/verify_sequential.py
```
Compares the program's output with an independent NumPy reference (clamp-to-edge border, same kernels)
on several image sizes (including 1x1 and non-square), plus two sanity properties.

## Behaviour notes
- Border policy: **clamp-to-edge** (out-of-range coordinates use the nearest edge pixel).
- The kernel is applied as correlation (not flipped); all provided kernels are symmetric, so this is identical to convolution.
- Output = round(sum), clipped to [0, 255]; RGB images, 8 bits per channel.

## Origin of the repository
This repository was started from the reference project `HEXMAN-12/Parallel-Matrix-Convolution-using-OpenMP`
(MIT licence). Its original files (`source/`, `documentation/`, `LICENSE`) belong to the original author.
Everything in `src/`, `include/` (except the third-party stb headers), `tests/` and `benchmarks/` was added by the team.

## Layout
```
src/         sequential.cpp (OpenMP versions arrive in v0.3)
include/     stb_image.h, stb_image_write.h
tests/       generated images, verify_sequential.py
benchmarks/  run_baseline.sh, baseline_results.csv, baseline_runs.csv
docs/        milestone report, parallelization plan (documentation/ and source/ are inherited from the reference project)
build/       compiled binaries (not committed)
```

## Branches and tags
`main` (stable) <- `develop` <- `feature/*`, merged by pull request with one reviewer.
Tags: `v0.1-scope`, `v0.2-sequential` (this milestone), `v0.3-openmp`, `v0.4-benchmarks`, `v1.0-final`.
