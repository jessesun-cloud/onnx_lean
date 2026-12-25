#!/usr/bin/env python3
# bench.py - reproduce the four-tool comparison in README.md ("Measured comparison").
#
# Downloads the 30 ONNX model-zoo graphs from their original URLs (size-checked),
# runs each tool with its default settings, and reports, per model x tool:
# exit code, wall seconds, output node count, output bytes (whole output dir),
# and the ONNX Runtime max-abs-diff of the output vs the source on ONE shared,
# seeded feed (only where the source itself runs in ORT).
#
# Versions used for the published table (pip):
#   onnx 1.17.0, onnxruntime 1.19.2, onnxsim 0.4.36, onnxslim 0.1.99,
#   polygraphy 0.53.6, onnx-graphsurgeon 0.6.1 (polygraphy's lazy dependency)
# Tool invocations (all defaults, exactly as measured):
#   onnx_lean : python3 onnx_lean.py <src> <out>          (this repo's file)
#   onnxsim   : python3 -m onnxsim <src> <out>
#   onnxslim  : python3 -m onnxslim <src> <out>
#   Polygraphy: polygraphy surgeon sanitize <src> -o <out> --fold-constants
#
# Node counts include nodes inside subgraphs (If/Loop bodies), recursively.
# Node counts and ORT diffs are deterministic; wall times are not part of the
# comparison. The published table was measured with default settings;
# enabling the opt-in --const-eval / --shape-algebra passes changes no node
# count on these 30 graphs (verified).
#
# Usage:  python3 bench.py [--tools lean,sim,slim,poly] [--work DIR]
# Models and outputs land under <work>/ (default ./bench_work, ~3 GB of models).
import argparse, json, os, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = os.path.join(HERE, "onnx_lean.py")

# (display name, original URL, size in bytes)
MODELS = [
 ("tinyyolov2-8", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx", 63480982),
 ("mobilenetv2-7", "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx", 14246826),
 ("resnet50-v2-7", "https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v2-7.onnx", 102442452),
 ("squeezenet1.1-7", "https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx", 4956208),
 ("FasterRCNN-12", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/faster-rcnn/model/FasterRCNN-12.onnx", 176713194),
 ("shufflenet-v2-12", "https://github.com/onnx/models/raw/main/validated/vision/classification/shufflenet/model/shufflenet-v2-12.onnx", 9218556),
 ("mnist-8", "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-8.onnx", 26454),
 ("ssd-12", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd/model/ssd-12.onnx", 80366315),
 ("resnet101-v2-7", "https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet101-v2-7.onnx", 178682301),
 ("bvlcalexnet-9", "https://github.com/onnx/models/raw/main/validated/vision/classification/alexnet/model/bvlcalexnet-9.onnx", 243863542),
 ("vgg16-12", "https://github.com/onnx/models/raw/main/validated/vision/classification/vgg/model/vgg16-12.onnx", 553437752),
 ("resnet18-v2-7", "https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v2-7.onnx", 46806737),
 ("densenet-12", "https://github.com/onnx/models/raw/main/validated/vision/classification/densenet-121/model/densenet-12.onnx", 32726877),
 ("googlenet-12", "https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx", 28021836),
 ("inception-v2-9", "https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/inception_v2/model/inception-v2-9.onnx", 45042799),
 ("efficientnet-lite4-11", "https://github.com/onnx/models/raw/main/validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx", 51946641),
 ("super-resolution-10", "https://github.com/onnx/models/raw/main/validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx", 240078),
 ("yolov3-12", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov3/model/yolov3-12.onnx", 247942267),
 ("MaskRCNN-12", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/mask-rcnn/model/MaskRCNN-12.onnx", 177970010),
 ("fcn-resnet50-12", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/fcn/model/fcn-resnet50-12.onnx", 141193555),
 ("squeezenet1.0-12-int8", "https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.0-12-int8.onnx", 1293388),
 ("shufflenet-3", "https://github.com/onnx/models/raw/main/validated/vision/classification/shufflenet/model/shufflenet-3.onnx", 5723516),
 ("zfnet512-12-int8", "https://github.com/onnx/models/raw/main/validated/vision/classification/zfnet-512/model/zfnet512-12-int8.onnx", 87274426),
 ("yolov4", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov4/model/yolov4.onnx", 257470589),
 ("ssd_mobilenet_v1_10", "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_10.onnx", 29275103),
 ("emotion-ferplus-12-int8", "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-12-int8.onnx", 19300656),
 ("version-RFB-320-int8", "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-320-int8.onnx", 458144),
 ("arcfaceresnet100-11-int8", "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcfaceresnet100-11-int8.onnx", 65764892),
 ("caffenet-12-int8", "https://github.com/onnx/models/raw/main/validated/vision/classification/caffenet/model/caffenet-12-int8.onnx", 60984071),
 ("rcnn-ilsvrc13-3", "https://github.com/onnx/models/raw/main/validated/vision/classification/rcnn_ilsvrc13/model/rcnn-ilsvrc13-3.onnx", 230753133),
]

WORK = os.environ.get("BENCH_WORK", os.path.join(HERE, "bench_work"))
TOOLS = ("lean", "sim", "slim", "poly")

def count_nodes(path):
    import onnx
    m = onnx.load(path, load_external_data=False)
    def walk(g):
        n = len(g.node)
        for node in g.node:
            for a in node.attribute:
                if a.HasField("g"):
                    n += walk(a.g)
                for gg in a.graphs:
                    n += walk(gg)
        return n
    return walk(m.graph)

def dir_bytes(d):
    t = 0
    for f in os.listdir(d):
        t += os.path.getsize(os.path.join(d, f))
    return t

def run_tool(tool, src, outdir):
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "out.onnx")
    if tool == "lean":
        cmd = [sys.executable, LEAN, src, out]
    elif tool == "sim":
        cmd = [sys.executable, "-m", "onnxsim", src, out]
    elif tool == "slim":
        cmd = [sys.executable, "-m", "onnxslim", src, out]
    else:  # poly
        cmd = ["polygraphy", "surgeon", "sanitize", src, "-o", out, "--fold-constants"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        rc, err = p.returncode, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return {"rc": "TIMEOUT", "wall": 1800.0, "nodes": None, "bytes": None, "err": "timeout"}
    except FileNotFoundError as e:
        return {"rc": "MISSING", "wall": 0.0, "nodes": None, "bytes": None, "err": str(e)[:200]}
    wall = time.time() - t0
    if rc != 0 or not os.path.exists(out):
        return {"rc": rc, "wall": round(wall, 1), "nodes": None, "bytes": None,
                "err": err.replace("\n", " ")[-200:]}
    try:
        nodes = count_nodes(out)
    except Exception as e:
        nodes = "count-err:" + type(e).__name__
    return {"rc": rc, "wall": round(wall, 1), "nodes": nodes,
            "bytes": dir_bytes(outdir), "err": ""}

def make_feed(src):
    import onnx, numpy as np
    from onnx import numpy_helper
    m = onnx.load(src, load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    rng = np.random.default_rng(0)
    feed = {}
    for inp in m.graph.input:
        if inp.name in inits:
            continue
        tt = inp.type.tensor_type
        if not tt.HasField("shape"):
            return None
        dims = []
        for d in tt.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else 1)
        et = tt.elem_type
        try:
            dt = numpy_helper.to_array(onnx.TensorProto(elem_type=et)).dtype if et else np.float32
        except Exception:
            dt = np.float32
        dt = np.dtype(dt)
        if dt == np.float32 or dt == np.float64 or str(dt) == "float16":
            feed[inp.name] = rng.standard_normal(dims).astype(dt)
        elif dt == np.uint8 or dt == np.int8:
            feed[inp.name] = rng.integers(0, 127, dims).astype(dt)
        elif dt == np.bool_:
            feed[inp.name] = np.zeros(dims, dtype=dt)
        else:
            feed[inp.name] = np.zeros(dims, dtype=dt)
    return feed

def ort_diff(src, out):
    # returns float maxdiff, or a string tag when not measurable
    import numpy as np, onnxruntime as ort
    feed_full = make_feed(src)
    if feed_full is None:
        return "no-feed"
    so = ort.SessionOptions()
    so.log_severity_level = 3
    try:
        s_src = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    except Exception as e:
        return "src-ERR:" + type(e).__name__
    names = [i.name for i in s_src.get_inputs()]
    feed = {k: v for k, v in feed_full.items() if k in names}
    if len(feed) != len(names):
        return "feed-mismatch"
    try:
        ref = s_src.run(None, feed)
    except Exception as e:
        return "src-run-ERR:" + type(e).__name__
    try:
        s_out = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
        got = s_out.run(None, feed)
    except Exception as e:
        return "out-ERR:" + type(e).__name__
    if len(got) != len(ref):
        return "outcount-diff"
    md = 0.0
    for a, b in zip(ref, got):
        a = np.asarray(a); b = np.asarray(b)
        if a.shape != b.shape:
            return "shape-diff"
        if a.dtype.kind == "f":
            d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
            md = max(md, d)
        else:
            if not np.array_equal(a, b):
                return "exact-diff"
    return md

def bench_one(item):
    name = item[0]
    src = os.path.join(WORK, "models", name + ".onnx")
    row = {"name": name, "src": src}
    if not os.path.exists(src):
        row["error"] = "source-missing"
        return row
    row["src_bytes"] = os.path.getsize(src)
    try:
        row["src_nodes"] = count_nodes(src)
    except Exception as e:
        row["src_nodes"] = "count-err:" + type(e).__name__
    for tool in TOOLS:
        outdir = os.path.join(WORK, "out", name, tool)
        r = run_tool(tool, src, outdir)
        if r["rc"] == 0 and isinstance(r["nodes"], int):
            r["ort"] = ort_diff(src, os.path.join(outdir, "out.onnx"))
        else:
            r["ort"] = None
        row[tool] = r
    return row

def main():
    global TOOLS, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", default="lean,sim,slim,poly",
                    help="comma-separated subset of lean,sim,slim,poly")
    ap.add_argument("--work", default=WORK, help="work directory (models, outputs, results.json)")
    a = ap.parse_args()
    TOOLS = tuple(t.strip() for t in a.tools.split(",") if t.strip())
    WORK = a.work
    mdir = os.path.join(WORK, "models")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(os.path.join(WORK, "out"), exist_ok=True)
    print("== downloads ==", flush=True)
    for name, url, size in MODELS:
        dst = os.path.join(mdir, name + ".onnx")
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            print("cached %s" % name, flush=True)
            continue
        p = subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", dst, url],
                           capture_output=True, text=True)
        ok = os.path.exists(dst) and os.path.getsize(dst) == size
        print("dl %s rc=%d size-ok=%s" % (name, p.returncode, ok), flush=True)
    print("== bench (Pool 4) ==", flush=True)
    with Pool(4) as pool:
        rows = pool.map(bench_one, MODELS)
    with open(os.path.join(WORK, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print("== results ==", flush=True)
    for r in rows:
        if "error" in r:
            print("%-26s %s" % (r["name"], r["error"]), flush=True)
            continue
        line = "%-26s src %7s nodes %10d B" % (r["name"], r["src_nodes"], r["src_bytes"])
        for tool in TOOLS:
            t = r[tool]
            if t["nodes"] is None:
                line += " | %s FAIL(%s)" % (tool, t["rc"])
            else:
                line += " | %s %s n %d B ort=%s %.0fs" % (
                    tool, t["nodes"], t["bytes"], t["ort"], t["wall"])
        print(line, flush=True)
    print("== totals ==", flush=True)
    for tool in TOOLS:
        ok = [r for r in rows if "error" not in r and isinstance(r[tool]["nodes"], int)]
        fails = [r["name"] for r in rows if "error" not in r and not isinstance(r[tool]["nodes"], int)]
        sn = sum(r["src_nodes"] for r in ok if isinstance(r["src_nodes"], int))
        on = sum(r[tool]["nodes"] for r in ok)
        sb = sum(r["src_bytes"] for r in ok)
        ob = sum(r[tool]["bytes"] for r in ok)
        print("%s: ok %d/30, fail %s, nodes %d -> %d, bytes %d -> %d" %
              (tool, len(ok), fails, sn, on, sb, ob), flush=True)
    for i, a in enumerate(TOOLS):
        for b in TOOLS[i + 1:]:
            both = [r for r in rows if "error" not in r and isinstance(r[a]["nodes"], int) and isinstance(r[b]["nodes"], int)]
            wa = sum(1 for r in both if r[a]["nodes"] < r[b]["nodes"])
            wb = sum(1 for r in both if r[b]["nodes"] < r[a]["nodes"])
            tie = len(both) - wa - wb
            print("nodes %s vs %s over %d both-ok: %s wins %d, %s wins %d, ties %d" %
                  (a, b, len(both), a, wa, b, wb, tie), flush=True)
    print("== bench done ==", flush=True)

if __name__ == "__main__":
    main()
