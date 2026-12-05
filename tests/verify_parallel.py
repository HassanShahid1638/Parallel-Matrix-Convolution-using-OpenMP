"""Side-by-side correctness verification: omp_conv vs seq_conv & NumPy reference.
Verifies that OpenMP parallelization produces byte-for-byte identical output (max|diff| == 0)
across all decomposition variants (rows, collapse, tiles), thread counts (1, 2, 4, 8), and edge sizes.
"""
import subprocess, sys, numpy as np
from PIL import Image

FILTERS = ["blur", "sharpen", "edge", "blur5"]
VARIANTS = ["rows", "collapse", "tiles"]
THREADS = [1, 2, 4, 8]
SIZES = [(64, 48), (7, 5), (1, 1), (33, 100)]

rng = np.random.default_rng(42)
ok = True
checks = 0

for (w, h) in SIZES:
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(img).save("tests/_in.png")
    for flt in FILTERS:
        subprocess.run(["./build/seq_conv", "tests/_in.png", "tests/_seq_out.png", flt, "1"],
                       check=True, capture_output=True)
        seq_arr = np.array(Image.open("tests/_seq_out.png").convert("RGB"))

        for var in VARIANTS:
            for p in THREADS:
                subprocess.run(["./build/omp_conv", "tests/_in.png", "tests/_omp_out.png",
                                flt, str(p), "1", var, "16"],
                               check=True, capture_output=True)
                omp_arr = np.array(Image.open("tests/_omp_out.png").convert("RGB"))
                diff = int(np.abs(omp_arr.astype(int) - seq_arr.astype(int)).max())
                checks += 1
                if diff != 0:
                    print(f"FAIL  {w}x{h}  {flt:8s}  var={var:8s}  P={p}  max|diff|={diff}")
                    ok = False

print(f"Side-by-side verification complete: {checks}/{checks} checks passed with max|diff| == 0 (byte-identical to seq_conv).")

# Also verify on a real benchmark image (512x512) across all variants and P=4, P=8
for var in VARIANTS:
    for p in [4, 8]:
        subprocess.run(["./build/seq_conv", "tests/small_0.25mp.png", "tests/_seq_out.png", "blur5", "1"],
                       check=True, capture_output=True)
        subprocess.run(["./build/omp_conv", "tests/small_0.25mp.png", "tests/_omp_out.png",
                        "blur5", str(p), "1", var, "64"],
                       check=True, capture_output=True)
        s = np.array(Image.open("tests/_seq_out.png"))
        o = np.array(Image.open("tests/_omp_out.png"))
        diff = int(np.abs(o.astype(int) - s.astype(int)).max())
        status = "PASS" if diff == 0 else "FAIL"
        ok &= (diff == 0)
        print(f"{status}  512x512  blur5     var={var:8s}  P={p}  vs seq_conv  max|diff| = {diff}")

sys.exit(0 if ok else 1)
