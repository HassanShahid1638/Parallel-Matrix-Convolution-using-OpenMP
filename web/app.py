import os, re, subprocess, time, threading, webbrowser
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD_DIR = os.path.join(BASE_DIR, "build")
TEST_DIR = os.path.join(BASE_DIR, "tests")
UPLOAD_DIR = os.path.join(BUILD_DIR, "uploads")
OUT_DIR = os.path.join(BUILD_DIR, "web_out")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

def run_engine(cmd):
    out = subprocess.check_output(cmd, text=True, cwd=BASE_DIR, stderr=subprocess.STDOUT)
    m_time = re.search(r"Median Time:\s*([0-9.]+)", out)
    m_tp = re.search(r"Throughput:\s*([0-9.]+)", out)
    return (float(m_time.group(1)) if m_time else 0.0, float(m_tp.group(1)) if m_tp else 0.0)

def make_preview(src_path, dst_path, max_dim=1200):
    img = Image.open(src_path).convert("RGB")
    img.thumbnail((max_dim, max_dim))
    img.save(dst_path, format="JPEG", quality=88)

@app.route("/")
def index():
    imgs = [f for f in os.listdir(TEST_DIR) if f.endswith(".png") and not f.startswith("_")]
    imgs.sort()
    return render_template("index.html", images=imgs)

@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUT_DIR, filename)

@app.route("/api/run", methods=["POST"])
def api_run():
    # Support both drag-and-drop file upload and dropdown selection
    if request.content_type and "multipart/form-data" in request.content_type:
        flt = request.form.get("filter", "blur5")
        runs = str(request.form.get("runs", "1"))
        threads = str(request.form.get("threads", "4"))
        np_mpi = str(request.form.get("np", "4"))
        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            safe = secure_filename(f.filename)
            raw_path = os.path.join(UPLOAD_DIR, safe)
            f.save(raw_path)
            # Convert any uploaded image (JPG/PNG/WEBP) to PNG for the C++ binaries
            img_path = os.path.join(UPLOAD_DIR, "active_input.png")
            im = Image.open(raw_path).convert("RGB")
            im.save(img_path, format="PNG")
        else:
            img_path = os.path.join(TEST_DIR, request.form.get("image", "large_12mp.png"))
    else:
        data = request.json or {}
        flt = data.get("filter", "blur5")
        runs = str(data.get("runs", 1))
        threads = str(data.get("threads", 4))
        np_mpi = str(data.get("np", 4))
        img_path = os.path.join(TEST_DIR, data.get("image", "large_12mp.png"))

    seq_out = os.path.join(OUT_DIR, "seq_out.png")
    omp_out = os.path.join(OUT_DIR, "omp_out.png")
    mpi_out = os.path.join(OUT_DIR, "mpi_out.png")
    hyb_out = os.path.join(OUT_DIR, "hyb_out.png")

    t_seq, tp_seq = run_engine([f"{BUILD_DIR}/seq_conv", img_path, seq_out, flt, runs])
    s_arr = np.array(Image.open(seq_out), dtype=int)

    engines = [
        ("OpenMP", f"1x{threads} (rows)", int(threads),
         [f"{BUILD_DIR}/omp_conv", img_path, omp_out, flt, threads, runs, "rows"], omp_out),
        ("Pure MPI", f"{np_mpi}x1 (Halo)", int(np_mpi),
         ["mpirun", "--oversubscribe", "-np", np_mpi, f"{BUILD_DIR}/mpi_conv", img_path, mpi_out, flt, runs], mpi_out),
        ("Hybrid MPI+OMP", "2x2 (Funneled)", 4,
         ["mpirun", "--oversubscribe", "-np", "2", f"{BUILD_DIR}/hybrid_conv", img_path, hyb_out, flt, "2", runs], hyb_out),
    ]

    results = [{
        "name": "Sequential", "config": "1x1 Baseline", "ms": round(t_seq, 2),
        "tp": round(tp_seq, 2), "speedup": 1.0, "eff": 100.0, "diff": 0
    }]

    for name, cfg, p, cmd, out_file in engines:
        ms, tp = run_engine(cmd)
        diff = int(np.abs(np.array(Image.open(out_file), dtype=int) - s_arr).max())
        sp = t_seq / ms if ms > 0 else 0
        eff = (sp / p) * 100 if p > 0 else 0
        results.append({
            "name": name, "config": cfg, "ms": round(ms, 2),
            "tp": round(tp, 2), "speedup": round(sp, 2), "eff": round(eff, 1), "diff": diff
        })

    # Fast lightweight previews for instant browser rendering
    make_preview(img_path, os.path.join(OUT_DIR, "preview_in.jpg"))
    make_preview(omp_out, os.path.join(OUT_DIR, "preview_out.jpg"))

    ts = int(time.time() * 1000)
    return jsonify({
        "results": results,
        "input_url": f"/outputs/preview_in.jpg?t={ts}",
        "output_url": f"/outputs/preview_out.jpg?t={ts}",
        "verified": all(r["diff"] == 0 for r in results)
    })

if __name__ == "__main__":
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
