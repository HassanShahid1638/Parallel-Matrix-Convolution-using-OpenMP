#!/usr/bin/env bash
# Reproduces the sequential baseline measurements. Run from the repository root.
set -e
mkdir -p build tests benchmarks
g++ -O3 -std=c++17 -Iinclude src/sequential.cpp -o build/seq_conv
[ -f tests/large_12mp.png ] || ./build/seq_conv --gen-tests dummy dummy
OUT=benchmarks/baseline_$(date +%Y%%m%d_%H%M%S).txt
{
  echo "== Machine =="; lscpu | grep -E "Model name|Socket|Thread|Core|CPU\(s\)"
  echo "== Compiler =="; g++ --version | head -n 1
  echo "== Flags ==";    echo "-O3 -std=c++17 (sequential, no -fopenmp)"
  echo "== Runs (5 per config, median reported) =="
  ./build/seq_conv tests/small_0.25mp.png build/out_small.png blur  5
  ./build/seq_conv tests/medium_2mp.png   build/out_med.png   blur  5
  ./build/seq_conv tests/large_12mp.png   build/out_large.png blur  5
  ./build/seq_conv tests/large_12mp.png   build/out_large_5x5.png blur5 5
} | tee "$OUT"
echo "Saved to $OUT"
