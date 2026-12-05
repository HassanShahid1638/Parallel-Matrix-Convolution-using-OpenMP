#!/usr/bin/env python3
import subprocess, re, csv, statistics, os

os.makedirs("benchmarks", exist_ok=True)
os.makedirs("build", exist_ok=True)

# Ensure binaries and test images exist
subprocess.run(["g++", "-O3", "-std=c++17", "-Iinclude", "src/sequential.cpp", "-o", "build/seq_conv"], check=True)
subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "-Iinclude", "src/parallel_omp.cpp", "-o", "build/omp_conv"], check=True)
if not os.path.exists("tests/large_12mp.png"):
    subprocess.run(["./build/seq_conv", "--gen-tests", "dummy", "dummy"], check=True)

CONFIGS = [
    ("small_0.25mp.png", "512x512 (0.26 MP)",   "blur",  "3x3"),
    ("medium_2mp.png",   "1600x1250 (2 MP)",    "blur",  "3x3"),
    ("large_12mp.png",   "4000x3000 (12 MP)",   "blur",  "3x3"),
    ("large_12mp.png",   "4000x3000 (12 MP)",   "blur5", "5x5"),
    ("large_12mp.png",   "4000x3000 (12 MP)",   "blur9", "9x9"),
]

THREADS = [1, 2, 4, 8]
RUNS = 5

def parse_output(out):
    runs = [float(m) for m in re.findall(r"Run \d+:\s+([0-9.]+)\s+ms", out)]
    med = float(re.search(r"Median Time:\s+([0-9.]+)\s+ms", out).group(1))
    mp_s = float(re.search(r"Throughput:\s+([0-9.]+)\s+MP/s", out).group(1))
    return runs, med, mp_s

summary_rows = []
raw_rows = []

print("=== 1. THREAD SCALING (Variant: rows, schedule: static) ===")
for img_file, label, flt, k_label in CONFIGS:
    img_path = f"tests/{img_file}"
    env = os.environ.copy()
    env["OMP_SCHEDULE"] = "static"
    t_seq = None

    for p in THREADS:
        res = subprocess.run(
            ["./build/omp_conv", img_path, "build/out_tmp.png", flt, str(p), str(RUNS), "rows"],
            capture_output=True, text=True, check=True, env=env
        )
        runs, med, mp_s = parse_output(res.stdout)
        if p == 1:
            t_seq = med
        speedup = t_seq / med
        eff = (speedup / p) * 100.0
        print(f"{label:18s} | {k_label} | P={p} | Median={med:8.2f} ms | Speedup={speedup:5.2f}x | Eff={eff:6.1f}% | {mp_s:6.2f} MP/s")
        summary_rows.append([label, k_label, "rows_static", p, round(min(runs), 2), round(med, 2), round(max(runs), 2), round(speedup, 3), round(eff, 1), round(mp_s, 2)])
        raw_rows.append([label, k_label, "rows_static", p] + [round(r, 2) for r in runs] + [round(med, 2)])

print("\n=== 2. DECOMPOSITION & SCHEDULE COMPARISON (12 MP, 5x5 blur, P=4) ===")
variants_to_test = [
    ("rows",     "static",    64),
    ("rows",     "dynamic,4", 64),
    ("rows",     "guided",    64),
    ("collapse", "static",    64),
    ("tiles",    "static",    32),
    ("tiles",    "static",    64),
    ("tiles",    "static",    128),
]

# Get P=1 baseline for 12 MP 5x5
env = os.environ.copy()
env["OMP_SCHEDULE"] = "static"
res1 = subprocess.run(["./build/omp_conv", "tests/large_12mp.png", "build/out_tmp.png", "blur5", "1", str(RUNS), "rows"],
                      capture_output=True, text=True, check=True, env=env)
_, t_seq_12mp_5x5, _ = parse_output(res1.stdout)

for var, sched, tile in variants_to_test:
    env["OMP_SCHEDULE"] = sched
    tag = f"{var}_{sched}" if var != "tiles" else f"tiles_{tile}"
    res = subprocess.run(["./build/omp_conv", "tests/large_12mp.png", "build/out_tmp.png", "blur5", "4", str(RUNS), var, str(tile)],
                          capture_output=True, text=True, check=True, env=env)
    runs, med, mp_s = parse_output(res.stdout)
    speedup = t_seq_12mp_5x5 / med
    eff = (speedup / 4.0) * 100.0
    print(f"12 MP 5x5 | {tag:16s} | P=4 | Median={med:8.2f} ms | Speedup={speedup:5.2f}x | Eff={eff:6.1f}% | {mp_s:6.2f} MP/s")
    summary_rows.append(["4000x3000 (12 MP)", "5x5", tag, 4, round(min(runs), 2), round(med, 2), round(max(runs), 2), round(speedup, 3), round(eff, 1), round(mp_s, 2)])
    raw_rows.append(["4000x3000 (12 MP)", "5x5", tag, 4] + [round(r, 2) for r in runs] + [round(med, 2)])

with open("benchmarks/parallel_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "kernel", "variant", "threads", "min_ms", "median_ms", "max_ms", "speedup", "efficiency_pct", "throughput_mp_per_sec"])
    w.writerows(summary_rows)

with open("benchmarks/parallel_runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "kernel", "variant", "threads", "run1_ms", "run2_ms", "run3_ms", "run4_ms", "run5_ms", "median_ms"])
    w.writerows(raw_rows)

print("\nSaved benchmarks/parallel_results.csv and benchmarks/parallel_runs.csv!")
