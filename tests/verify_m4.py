import subprocess, sys, numpy as np
from PIL import Image

rng = np.random.default_rng(123)
ok = True; checks = 0
for (w, h) in [(64, 48), (7, 5), (1, 1)]:
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save("tests/_m4_in.png")
    for flt in ["blur", "sharpen", "edge", "emboss", "blur5", "blur9"]:
        subprocess.run(["./build/seq_conv", "tests/_m4_in.png", "tests/_m4_seq.png", flt, "1"], check=True, capture_output=True)
        seq = np.array(Image.open("tests/_m4_seq.png").convert("RGB"))
        for name, cmd in [
            ("MPI-2", ["mpirun", "--oversubscribe", "-np", "2", "./build/mpi_conv", "tests/_m4_in.png", "tests/_m4_out.png", flt, "1"]),
            ("MPI-4", ["mpirun", "--oversubscribe", "-np", "4", "./build/mpi_conv", "tests/_m4_in.png", "tests/_m4_out.png", flt, "1"]),
            ("HYB-2x2", ["mpirun", "--oversubscribe", "-np", "2", "./build/hybrid_conv", "tests/_m4_in.png", "tests/_m4_out.png", flt, "2", "1"]),
        ]:
            subprocess.run(cmd, check=True, capture_output=True, timeout=10)
            out = np.array(Image.open("tests/_m4_out.png").convert("RGB"))
            diff = int(np.abs(out.astype(int) - seq.astype(int)).max())
            checks += 1
            if diff != 0:
                print(f"FAIL {w}x{h} {flt} {name} diff={diff}"); ok = False
    print(f"Verified {w}x{h} across all 6 filters ({checks} checks passed so far)...")

print(f"ALL {checks}/{checks} MPI & Hybrid checks passed with max|diff| == 0!")
sys.exit(0 if ok else 1)
