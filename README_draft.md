# onnx_lean

A semantics-preserving ONNX graph rewriter that prepares neural-network
models for restricted / safety-certified TensorRT builds.

Safety-scoped TensorRT catalogues cannot consume dynamic `Shape` subgraphs
and several other constructs that standard exporters emit. `onnx_lean`
rewrites a model into an equivalent graph that stays inside the restricted
catalogue: every `Shape` node is folded away, dynamic shape arithmetic is
resolved statically wherever the graph determines it, and a suite of
exact rewrite passes removes the redundancy that exporters leave behind —
without changing the model's numerics.

## Highlights

- **Shape elimination** — static shape inference plus a symbolic shape
  algebra evaluate `Shape → Gather / Slice / Concat → Reshape` chains at
  graph time, so the output graph contains no `Shape` nodes.
- **Constant evaluation engine** — a sandboxed partial evaluator folds
  constant subgraphs (including inside plugin-free regions), with region
  reporting so every fold is attributable.
- **~50 exact rewrite passes**, among them:
  - BatchNorm folding (static and training-mode), Conv affine collapsing
  - constant folding with a fixpoint dedup loop
  - MatMul+Add → Gemm, Expand → MatMul, MatMul → Conv rewrites,
    parallel-MatMul merging
  - transpose / reshape / unsqueeze / slice chain collapsing
  - cast round-trip and layout-chain elimination, CSE, dead-node removal
  - initializer deduplication and external-data (lazy) handling for
    large models
- **Oversized-dimension splitting** — dimensions above the target
  catalogue's limit are split (`Slice → op → Concat`, halo-aware) instead
  of being rejected.
- **Byte-stable output** — the rewriter is deterministic; identical input
  produces identical output bytes, which makes regressions diffable.

## Measured comparison

Node counts on 30 models from the ONNX Model Zoo (validated set), each
tool run with its standard settings: onnx_lean (this tool, default flags),
[onnxsim](https://github.com/daquexian/onnx-simplifier) 0.4.36, [onnxslim](https://github.com/inisis/OnnxSlim) 0.1.99, [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/polygraphy) 0.53.6
(`surgeon sanitize --fold-constants`). Equivalence of every output was
checked with ONNX Runtime on one shared random feed per model; all
onnx_lean outputs that could be measured match the source to ≤1e-5
max-abs-diff (most are exactly 0). Four source models cannot be executed
by ONNX Runtime at all, for every tool alike.

| Model | Source | onnx_lean | [onnxsim](https://github.com/daquexian/onnx-simplifier) | [onnxslim](https://github.com/inisis/OnnxSlim) | [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/polygraphy) |
|---|---:|---:|---:|---:|---:|
| [tinyyolov2-8](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx) | 33 | **23** | 24 | 24 | 33 |
| [mobilenetv2-7](https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx) | 155 | **102** | 155 | **102** | 155 |
| [resnet50-v2-7](https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v2-7.onnx) | 174 | **141** | 174 | **141** | 174 |
| [squeezenet1.1-7](https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx) | 66 | **65** | 66 | **65** | 66 |
| [FasterRCNN-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/faster-rcnn/model/FasterRCNN-12.onnx) | 2770 | **2517** | 2511 † | 2626 † | 2747 |
| [shufflenet-v2-12](https://github.com/onnx/models/raw/main/validated/vision/classification/shufflenet/model/shufflenet-v2-12.onnx) | 261 | **173** | **173** | **173** | 229 |
| [mnist-8](https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-8.onnx) | 12 | **8** | **8** | 10 | 12 |
| [ssd-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd/model/ssd-12.onnx) | 515 | **171** | 175 | 239 | 292 |
| [resnet101-v2-7](https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet101-v2-7.onnx) | 344 | **277** | 344 | **277** | 344 |
| [bvlcalexnet-9](https://github.com/onnx/models/raw/main/validated/vision/classification/alexnet/model/bvlcalexnet-9.onnx) | 24 | **22** | 24 | **22** | 24 |
| [vgg16-12](https://github.com/onnx/models/raw/main/validated/vision/classification/vgg/model/vgg16-12.onnx) | 41 | **37** | 39 | 39 | 41 |
| [resnet18-v2-7](https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v2-7.onnx) | 69 | **60** | 69 | **60** | 69 |
| [densenet-12](https://github.com/onnx/models/raw/main/validated/vision/classification/densenet-121/model/densenet-12.onnx) | 910 | **491** | 609 | 851 | 910 |
| [googlenet-12](https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx) | 143 | **142** | 143 | **142** | 143 |
| [inception-v2-9](https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/inception_v2/model/inception-v2-9.onnx) | 509 | **164** | 371 | 440 | 509 |
| [efficientnet-lite4-11](https://github.com/onnx/models/raw/main/validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx) | 188 | **180** | **180** | **180** | 188 |
| [super-resolution-10](https://github.com/onnx/models/raw/main/validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx) | 12 | **10** | **10** | **10** | **10** |
| [yolov3-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov3/model/yolov3-12.onnx) | 489 | **388** | 403 | 403 | 487 |
| [MaskRCNN-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/mask-rcnn/model/MaskRCNN-12.onnx) | 3886 | **2869** | fail | 3089 † | 3820 |
| [fcn-resnet50-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/fcn/model/fcn-resnet50-12.onnx) | 157 | 139 | **138** | **138** | 145 |
| [squeezenet1.0-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.0-12-int8.onnx) | 65 | **65** | **65** | **65** | **65** |
| [shufflenet-3](https://github.com/onnx/models/raw/main/validated/vision/classification/shufflenet/model/shufflenet-3.onnx) | 202 | **153** | 202 | **153** | 202 |
| [zfnet512-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/zfnet-512/model/zfnet512-12-int8.onnx) | 26 | **26** | **26** | **26** | **26** |
| [yolov4](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov4/model/yolov4.onnx) | 590 | **589** | **589** | **589** | 590 |
| [ssd_mobilenet_v1_10](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_10.onnx) | 6178 | 6175 | 6124 | **4988** | 5983 |
| [emotion-ferplus-12-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-12-int8.onnx) | 41 | **41** | **41** | 41 † | **41** |
| [version-RFB-320-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-320-int8.onnx) | 91 | **91** | **91** | **91** | **91** |
| [arcfaceresnet100-11-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcfaceresnet100-11-int8.onnx) | 459 | **459** | **459** | 459 † | **459** |
| [caffenet-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/caffenet/model/caffenet-12-int8.onnx) | 26 | **26** | **26** | **26** | **26** |
| [rcnn-ilsvrc13-3](https://github.com/onnx/models/raw/main/validated/vision/classification/rcnn_ilsvrc13/model/rcnn-ilsvrc13-3.onnx) | 22 | **20** | 22 | **20** | 22 |
| **Total** | **18458** | **15624** | — ‡ | **15489** | **17903** |

Bold marks the lowest node count among outputs ONNX Runtime could
load and execute. † the tool's output for this model could not be
loaded/executed by ONNX Runtime. ‡ onnxsim fails on MaskRCNN-12, so it has no 30-model
total; over the 29 models it completes, its total is 13261.

Head-to-head on node count (same model, both tools succeeded):
onnx_lean beats onnxsim 15–3 (11 ties), onnxslim 9–2 (19 ties),
Polygraphy 22–1 (7 ties). onnxslim's lower grand total comes from a
single model (ssd_mobilenet_v1_10, −1187 nodes vs onnx_lean there);
onnx_lean is the only tool whose outputs all stayed loadable and
numerically clean.

## Companion tool: onnx_shape.py

`onnx_shape.py` is the shape-inference core, usable standalone:

```
python3 onnx_shape.py in.onnx out.onnx
```

It runs the same merged (concrete + symbolic) shape inference and writes
the resolved shapes back into the graph as `value_info`.

## Usage

```
python3 onnx_lean.py in.onnx out.onnx [options]
```

Useful options:

| Option | Effect |
|---|---|
| `--shape-algebra` | enable the symbolic shape-algebra evaluator |
| `--const-eval` | enable the constant-evaluation engine |
| `--constelim` | check/eliminate constant residue after folding |
| `--site-list FILE` | write the list of rewrite sites that fired |
| `--fold-list FILE` | write the list of folds performed |
| `--force-lazy-extdata` | keep large tensors as external data |

## Requirements

- Python 3.9+
- `onnx`, `numpy`
- (`onnxruntime` only if you want to verify equivalence yourself)

### Reproducing this comparison

`bench.py` in this repository is the exact harness behind the table above.
It downloads the 30 models from the URLs linked in the table (size-checked),
runs each tool with default settings, counts nodes (subgraphs included),
and checks each output in ONNX Runtime against the source on one shared,
seeded feed (`numpy.random.default_rng(0)`).

```
pip install onnx==1.17.0 onnxruntime==1.19.2 onnxsim==0.4.36 \
            onnxslim==0.1.99 polygraphy==0.53.6 onnx-graphsurgeon==0.6.1
python3 bench.py            # ~3 GB of models; results in bench_work/results.json
```

Node counts and ORT diffs are deterministic; wall times are reported but are
not part of the comparison. The table was measured with the onnx_lean release
with default settings. Enabling the opt-in `--const-eval` / `--shape-algebra`
passes changes no node count on these 30 graphs (verified).

## Design principles

- **Equivalence first.** Every pass must preserve the model's input/output
  semantics; a pass that cannot prove its preconditions declines the site
  instead of guessing.
- **One file, no build step.** `onnx_lean.py` + `onnx_shape.py` are the
  whole tool — copy them next to each other and run.
- **No vendor or plugin specifics.** The tool is generic ONNX; it knows
  nothing about any particular deployment stack.
