#!/usr/bin/env python3
import subprocess, re, csv, os, numpy as np
from PIL import Image

os.makedirs("benchmarks", exist_ok=True)
os.makedirs("tests", exist_ok=True)

rng = np.random.default_rng(99)
for name, (w, h) in [("weak_p1.png", (500, 500)), ("weak_p2.png", (1000, 500)), ("weak_p4.png", (1000, 1000))]:
    p = os.path.join("tests", name)
    if not os.path.exists(p):
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(p)

def parse_seq_or_omp(out):
    m = re.search(r"Median Time:\s*([0-9.]+)\s*ms", out)
    return float(m.group(1)) if m else 0.0

def parse_mpi(out):
    m = re.search(r"Median Total:\s*([0-9.]+)\s*ms\s*\(Comp:\s*([0-9.]+)\s*ms,\s*Comm:\s*([0-9.]+)\s*ms\)", out)
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (0.0, 0.0, 0.0)

rows = []

print("=== 1. SAME-SESSION SEQUENTIAL MATRIX (3 sizes x 3 kernels) ===")
seq_base = {}
images = [("0.26 MP", "tests/small_0.25mp.png", 0.262144),
          ("2 MP",    "tests/medium_2mp.png",   2.0),
          ("12 MP",   "tests/large_12mp.png",   12.0)]
kernels = [("3x3", "blur"), ("5x5", "blur5"), ("9x9", "blur9")]

for ilbl, ipath, mp in images:
    for klbl, flt in kernels:
        r = subprocess.run(["./build/seq_conv", ipath, "build/_tmp.png", flt, "3"], capture_output=True, text=True, check=True)
        t_seq = parse_seq_or_omp(r.stdout)
        seq_base[(ilbl, klbl)] = t_seq
        rows.append(["matrix_seq", "Sequential", ilbl, klbl, "1x1", 1, round(t_seq,2), round(t_seq,2), 0.0, 1.0, 100.0, round(mp/(t_seq/1000),2)])
        print(f"SEQ | {ilbl:7s} | {klbl} | Median={t_seq:8.2f} ms | {mp/(t_seq/1000):.2f} MP/s")

print("\n=== 2. STRONG SCALING: OpenMP vs Pure MPI vs Hybrid (2 MP & 12 MP) ===")
for ilbl, ipath, mp in [("2 MP", "tests/medium_2mp.png", 2.0), ("12 MP", "tests/large_12mp.png", 12.0)]:
    for klbl, flt in [("3x3", "blur"), ("5x5", "blur5"), ("9x9", "blur9")]:
        t_seq = seq_base[(ilbl, klbl)]
        for p in [2, 4, 8]:
            r = subprocess.run(["./build/omp_conv", ipath, "build/_tmp.png", flt, str(p), "3", "rows"], capture_output=True, text=True, check=True)
            t = parse_seq_or_omp(r.stdout)
            s = t_seq / t; e_raw = (s / p) * 100.0
            rows.append(["strong", "OpenMP", ilbl, klbl, f"1x{p}", p, round(t,2), round(t,2), 0.0, round(s,2), round(e_raw,1), round(mp/(t/1000),2)])
            print(f"OMP    | {ilbl:5s} | {klbl} | P={p}   | Total={t:8.2f} ms | S={s:.2f}x | E={e_raw:5.1f}%")

        for np_cnt in [1, 2, 4]:
            r = subprocess.run(["mpirun", "--oversubscribe", "-np", str(np_cnt), "./build/mpi_conv", ipath, "build/_tmp.png", flt, "3"], capture_output=True, text=True, check=True)
            tot, comp, comm = parse_mpi(r.stdout)
            s = t_seq / tot; e_raw = (s / np_cnt) * 100.0
            rows.append(["strong", "MPI", ilbl, klbl, f"{np_cnt}x1", np_cnt, round(tot,2), round(comp,2), round(comm,2), round(s,2), round(e_raw,1), round(mp/(tot/1000),2)])
            print(f"MPI    | {ilbl:5s} | {klbl} | NP={np_cnt}  | Total={tot:8.2f} ms (Comp={comp:7.2f}, Comm={comm:6.2f}) | S={s:.2f}x | E={e_raw:5.1f}%")

        for (np_cnt, omp_t) in [(2, 2), (4, 1), (1, 4), (2, 4)]:
            tot_p = np_cnt * omp_t
            r = subprocess.run(["mpirun", "--oversubscribe", "-np", str(np_cnt), "./build/hybrid_conv", ipath, "build/_tmp.png", flt, str(omp_t), "3"], capture_output=True, text=True, check=True)
            tot, comp, comm = parse_mpi(r.stdout)
            s = t_seq / tot; e_raw = (s / tot_p) * 100.0
            rows.append(["strong", "Hybrid", ilbl, klbl, f"{np_cnt}x{omp_t}", tot_p, round(tot,2), round(comp,2), round(comm,2), round(s,2), round(e_raw,1), round(mp/(tot/1000),2)])
            print(f"HYBRID | {ilbl:5s} | {klbl} | {np_cnt}x{omp_t}   | Total={tot:8.2f} ms (Comp={comp:7.2f}, Comm={comm:6.2f}) | S={s:.2f}x | E={e_raw:5.1f}%")

print("\n=== 3. WEAK SCALING (0.25 MP per worker, 5x5 blur) ===")
weak_cases = [(1, "tests/weak_p1.png", 0.25), (2, "tests/weak_p2.png", 0.50), (4, "tests/weak_p4.png", 1.00)]
t1_omp_w = t1_mpi_w = t1_hyb_w = 0.0
for p, wpath, mp in weak_cases:
    r = subprocess.run(["./build/omp_conv", wpath, "build/_tmp.png", "blur5", str(p), "5", "rows"], capture_output=True, text=True, check=True)
    t_o = parse_seq_or_omp(r.stdout)
    if p == 1: t1_omp_w = t_o
    we_o = (t1_omp_w / t_o) * 100.0
    rows.append(["weak", "OpenMP", f"{mp:.2f} MP", "5x5", f"1x{p}", p, round(t_o,2), round(t_o,2), 0.0, round(p*(t1_omp_w/t_o),2), round(we_o,1), round(mp/(t_o/1000),2)])

    r = subprocess.run(["mpirun", "--oversubscribe", "-np", str(p), "./build/mpi_conv", wpath, "build/_tmp.png", "blur5", "5"], capture_output=True, text=True, check=True)
    tot_m, comp_m, comm_m = parse_mpi(r.stdout)
    if p == 1: t1_mpi_w = tot_m
    we_m = (t1_mpi_w / tot_m) * 100.0
    rows.append(["weak", "MPI", f"{mp:.2f} MP", "5x5", f"{p}x1", p, round(tot_m,2), round(comp_m,2), round(comm_m,2), round(p*(t1_mpi_w/tot_m),2), round(we_m,1), round(mp/(tot_m/1000),2)])

    h_np, h_th = (1, 1) if p == 1 else ((2, 1) if p == 2 else (2, 2))
    r = subprocess.run(["mpirun", "--oversubscribe", "-np", str(h_np), "./build/hybrid_conv", wpath, "build/_tmp.png", "blur5", str(h_th), "5"], capture_output=True, text=True, check=True)
    tot_h, comp_h, comm_h = parse_mpi(r.stdout)
    if p == 1: t1_hyb_w = tot_h
    we_h = (t1_hyb_w / tot_h) * 100.0
    rows.append(["weak", "Hybrid", f"{mp:.2f} MP", "5x5", f"{h_np}x{h_th}", p, round(tot_h,2), round(comp_h,2), round(comm_h,2), round(p*(t1_hyb_w/tot_h),2), round(we_h,1), round(mp/(tot_h/1000),2)])
    print(f"WEAK P={p} ({mp:.2f} MP) | OMP={t_o:6.2f} ms (Eff={we_o:5.1f}%) | MPI={tot_m:6.2f} ms (Comm={comm_m:5.2f}, Eff={we_m:5.1f}%) | HYB={tot_h:6.2f} ms (Eff={we_h:5.1f}%)")

with open("benchmarks/m4_campaign.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["study","paradigm","image","kernel","topology","total_workers","total_ms","comp_ms","comm_ms","speedup","efficiency_pct","throughput_mps"])
    w.writerows(rows)
print("\nSaved benchmarks/m4_campaign.csv successfully!")
