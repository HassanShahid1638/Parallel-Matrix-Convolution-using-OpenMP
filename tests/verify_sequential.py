"""Correctness check: compare seq_conv output with an independent NumPy reference.
Border policy: clamp-to-edge. Kernel is applied as correlation (no flip), as in the C++ code.
Run from the repository root:  python3 tests/verify_sequential.py
"""
import subprocess, sys, numpy as np
from PIL import Image

KERNELS = {
    "blur":    np.full((3, 3), 1/9, np.float32),
    "sharpen": np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], np.float32),
    "edge":    np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], np.float32),
    "blur5":   np.full((5, 5), 1/25, np.float32),
}

def reference(img, k):
    p = k.shape[0] // 2
    h, w, _ = img.shape
    pad = np.pad(img.astype(np.float32), ((p,p),(p,p),(0,0)), mode="edge")
    out = np.zeros((h, w, 3), np.float32)
    for ky in range(k.shape[0]):
        for kx in range(k.shape[1]):
            out += pad[ky:ky+h, kx:kx+w, :] * k[ky, kx]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

rng = np.random.default_rng(42)
ok = True
for (w, h) in [(64, 48), (7, 5), (1, 1), (33, 100)]:
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(img).save("tests/_in.png")
    for name, k in KERNELS.items():
        subprocess.run(["./build/seq_conv", "tests/_in.png", "tests/_out.png", name, "1"],
                       check=True, capture_output=True)
        got = np.array(Image.open("tests/_out.png").convert("RGB"))
        diff = int(np.abs(got.astype(int) - reference(img, k).astype(int)).max())
        status = "PASS" if diff <= 1 else "FAIL"
        ok &= diff <= 1
        print(f"{status}  {w}x{h}  {name:8s} max|diff| = {diff}")

Image.fromarray(np.full((20, 20, 3), 123, np.uint8)).save("tests/_in.png")
subprocess.run(["./build/seq_conv","tests/_in.png","tests/_out.png","blur","1"], check=True, capture_output=True)
c = np.array(Image.open("tests/_out.png"))
print("PASS" if (c == 123).all() else "FAIL", " constant image stays constant under blur")
subprocess.run(["./build/seq_conv","tests/_in.png","tests/_out.png","edge","1"], check=True, capture_output=True)
e = np.array(Image.open("tests/_out.png"))
print("PASS" if (e == 0).all() else "FAIL", " constant image gives zero response under edge")
sys.exit(0 if ok else 1)
