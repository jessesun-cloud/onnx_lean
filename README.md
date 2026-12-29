# onnx_lean

A semantics-preserving ONNX graph optimiser. Its purpose is speed:
it rewrites exported models into smaller, fully static graphs that
inference engines execute faster — without changing the model's
numerics.

Exporters leave behind dynamic `Shape` subgraphs, shape arithmetic,
cast round-trips and other redundancy. `onnx_lean` folds every `Shape`
node away, resolves dynamic shape arithmetic statically wherever the
graph determines it, and applies a suite of exact rewrite passes that
remove what the exporter left behind — the output computes the same
function with a smaller, fully static graph.

![A typical exporter subgraph before and after onnx_lean: cast round-trips, a
standalone BatchNorm, a transpose pair and a dynamic shape chain are rewritten
away, 12 nodes to 4](before_after.svg)

## Highlights

- **Shape elimination** — static shape inference plus a symbolic shape
  algebra evaluate `Shape → Gather / Slice / Concat → Reshape` chains at
  graph time, so the output graph contains no `Shape` nodes.
- **Constant evaluation engine** — a sandboxed partial evaluator folds
  constant subgraphs (including inside plugin-free regions), with region
  reporting so every fold is attributable.
- **83 registered pass entries (72 distinct passes) in three stages**
  (early / fold / late), exact rewrites, among them:
  - BatchNorm folding (static and training-mode), Conv affine collapsing,
    affine folding through ReLU
  - constant folding with a fixpoint dedup loop
  - MatMul+Add → Gemm, Expand → MatMul, parallel-MatMul merging
  - transpose / reshape / unsqueeze / slice chain collapsing
  - cast round-trip and layout-chain elimination, CSE, dead-node removal
  - initializer deduplication and external-data (lazy) handling for
    large models
- **Oversized-dimension splitting** — dimensions above the target
  catalogue's limit are split (`Slice → op → Concat`, halo-aware) instead
  of being rejected.
- **Byte-stable output** — the rewriter is deterministic; identical input
  produces identical output bytes, which makes regressions diffable.
- **Contract-preserving output (0.1.5)** — graph output names are
  restored exactly as exported (the external contract includes the
  names), inferred shapes are written into the output as `value_info`,
  and every run closes with a cost summary: recursive node counts and
  static FLOPs before → after, with coverage reported.

## Measured comparison

Node counts on 60 models from the ONNX Model Zoo (validated set), each
tool run with its standard settings: onnx_lean 0.1.4 (this tool, default flags),
[onnxsim](https://github.com/daquexian/onnx-simplifier) 0.4.36, [onnxslim](https://github.com/inisis/OnnxSlim) 0.1.99, [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/polygraphy) 0.53.6
(`surgeon sanitize --fold-constants`). Equivalence of every output was
checked with ONNX Runtime on one shared random feed per model; all
onnx_lean outputs that could be measured match the source to ≤1e-5
max-abs-diff (most are exactly 0). Six source models cannot be executed
by ONNX Runtime at all, for every tool alike; for 13 further models (the
BERT / GPT-2 / T5 / BiDAF text models) the synthetic bench feed cannot
execute the source, again for every tool alike — those rows compare node
counts only.

![Node counts per model: source (grey) vs onnx_lean (green), onnxsim as a
blue dot](bench_nodes.svg)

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
| [densenet-12](https://github.com/onnx/models/raw/main/validated/vision/classification/densenet-121/model/densenet-12.onnx) | 910 | **443** | 609 | 851 | 910 |
| [googlenet-12](https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx) | 143 | **142** | 143 | **142** | 143 |
| [inception-v2-9](https://github.com/onnx/models/raw/main/validated/vision/classification/inception_and_googlenet/inception_v2/model/inception-v2-9.onnx) | 509 | **164** | 371 | 440 | 509 |
| [efficientnet-lite4-11](https://github.com/onnx/models/raw/main/validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx) | 188 | **180** | **180** | **180** | 188 |
| [super-resolution-10](https://github.com/onnx/models/raw/main/validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx) | 12 | **10** | **10** | **10** | **10** |
| [yolov3-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov3/model/yolov3-12.onnx) | 489 | **388** | 403 | 403 | 487 |
| [MaskRCNN-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/mask-rcnn/model/MaskRCNN-12.onnx) | 3886 | **2868** | fail | 3089 † | 3820 |
| [fcn-resnet50-12](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/fcn/model/fcn-resnet50-12.onnx) | 157 | 139 | **138** | **138** | 145 |
| [squeezenet1.0-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.0-12-int8.onnx) | 65 | **65** | **65** | **65** | **65** |
| [shufflenet-3](https://github.com/onnx/models/raw/main/validated/vision/classification/shufflenet/model/shufflenet-3.onnx) | 202 | **153** | 202 | **153** | 202 |
| [zfnet512-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/zfnet-512/model/zfnet512-12-int8.onnx) | 26 | **26** | **26** | **26** | **26** |
| [yolov4](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/yolov4/model/yolov4.onnx) | 590 | **589** | **589** | **589** | 590 |
| [ssd_mobilenet_v1_10](https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_10.onnx) | 6178 | 6175 | 6124 | **4988** | 5983 |
| [emotion-ferplus-12-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-12-int8.onnx) | 41 | **41** | **41** | 41 † | **41** |
| [version-RFB-320-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-320-int8.onnx) | 91 | **89** | 91 | 91 | 91 |
| [arcfaceresnet100-11-int8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcfaceresnet100-11-int8.onnx) | 459 | **459** | **459** | 459 † | **459** |
| [caffenet-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/caffenet/model/caffenet-12-int8.onnx) | 26 | **26** | **26** | **26** | **26** |
| [rcnn-ilsvrc13-3](https://github.com/onnx/models/raw/main/validated/vision/classification/rcnn_ilsvrc13/model/rcnn-ilsvrc13-3.onnx) | 22 | **20** | 22 | **20** | 22 |
| [bertsquad-8](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-8.onnx) | 1166 | **741** | 753 | 1009 | 1166 |
| [bertsquad-10](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-10.onnx) | 1167 | **741** | 753 | 1011 | 1167 |
| [bertsquad-12](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-12.onnx) | 1167 | **705** | 753 | 1011 | 1167 |
| [bertsquad-12-int8](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-12-int8.onnx) | 1260 | **1079** | 1091 | 1113 | 1260 |
| [bidaf-9](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bidirectional_attention_flow/model/bidaf-9.onnx) | 205 | 181 | 180 | **174** | 205 |
| [bidaf-11-int8](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bidirectional_attention_flow/model/bidaf-11-int8.onnx) | 250 | 235 | 241 | **230** | 250 |
| [gpt2-10](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/gpt-2/model/gpt2-10.onnx) | 2581 | **1146** | 1748 | 1728 | 2047 |
| [gpt2-lm-head-10](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/gpt-2/model/gpt2-lm-head-10.onnx) | 2534 | **1123** | 1725 | 1713 | 2024 |
| [gpt2-lm-head-bs-12](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/gpt2-bs/model/gpt2-lm-head-bs-12.onnx) | 1553 | 1553 | 1598 | **1538** | 1553 |
| [roberta-base-11](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/roberta/model/roberta-base-11.onnx) | 1181 | **587** | 923 | 918 | 979 |
| [roberta-sequence-classification-9](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/roberta/model/roberta-sequence-classification-9.onnx) | 1180 | **638** | 925 | 925 | 980 |
| [t5-decoder-with-lm-head-12](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/t5/model/t5-decoder-with-lm-head-12.onnx) | 1219 | 882 | 932 | **880** | 1088 |
| [t5-encoder-12](https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/t5/model/t5-encoder-12.onnx) | 689 | 502 | 527 | **495** | 610 |
| [age_googlenet](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/age_googlenet.onnx) | 143 | **142** | 143 | **142** | 143 |
| [gender_googlenet](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/gender_googlenet.onnx) | 143 | **142** | 143 | **142** | 143 |
| [arcfaceresnet100-8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/arcface/model/arcfaceresnet100-8.onnx) | 412 | **256** | 361 | 307 | 412 |
| [emotion-ferplus-2](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-2.onnx) | 80 | **33** | fail | fail | 52 |
| [emotion-ferplus-7](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-7.onnx) | 52 | **32** | 38 | 34 | 52 |
| [version-RFB-320](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-320.onnx) | 242 | **125** | **125** | 165 | 195 |
| [version-RFB-640](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-640.onnx) | 242 | **125** | **125** | 165 | 195 |
| [vgg_ilsvrc_16_age_chalearn_iccv2015](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/vgg_ilsvrc_16_age_chalearn_iccv2015.onnx) | 42 | **38** | 40 | **38** | 42 |
| [vgg_ilsvrc_16_age_imdb_wiki](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/vgg_ilsvrc_16_age_imdb_wiki.onnx) | 42 | **38** | 40 | **38** | 42 |
| [emotion-ferplus-8](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx) | 52 | **32** | 38 | 34 | 52 |
| [bvlcalexnet-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/alexnet/model/bvlcalexnet-12-int8.onnx) | 26 | **26** | **26** | **26** | **26** |
| [bvlcalexnet-12-qdq](https://github.com/onnx/models/raw/main/validated/vision/classification/alexnet/model/bvlcalexnet-12-qdq.onnx) | 63 | **63** | **63** | **63** | **63** |
| [caffenet-12-qdq](https://github.com/onnx/models/raw/main/validated/vision/classification/caffenet/model/caffenet-12-qdq.onnx) | 67 | **67** | **67** | **67** | **67** |
| [caffenet-12](https://github.com/onnx/models/raw/main/validated/vision/classification/caffenet/model/caffenet-12.onnx) | 24 | **22** | 24 | **22** | 24 |
| [densenet-12-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/densenet-121/model/densenet-12-int8.onnx) | 495 | **495** | **495** | **495** | **495** |
| [densenet-3](https://github.com/onnx/models/raw/main/validated/vision/classification/densenet-121/model/densenet-3.onnx) | 668 | **443** | 668 | 550 | 668 |
| [efficientnet-lite4-11-int8](https://github.com/onnx/models/raw/main/validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11-int8.onnx) | 122 | **122** | **122** | **122** | **122** |
| **Total** | **37525** | **27887** | — ‡ | — ‡ | **35192** |

Bold marks the lowest node count among outputs ONNX Runtime could
load and execute. † the tool's output for this model could not be
loaded/executed by ONNX Runtime. ‡ onnxsim fails on MaskRCNN-12 and
emotion-ferplus-2, and onnxslim fails on emotion-ferplus-2, so neither
has a 60-model total; over the models each completes — 58 for
onnxsim, 59 for onnxslim — onnxsim totals 27928 and onnxslim 30644.

Head-to-head on node count (same model, both tools succeeded):
onnx_lean beats onnxsim 37–4 (17 ties), onnxslim 24–7 (28 ties),
Polygraphy 47–1 (12 ties). onnx_lean has the lowest total of the tools
that complete all 60 models, and is the only tool that completes all 60
with every measurable output numerically clean. The 0.1.1 folding
passes — affine-through-activation folding and the legacy-broadcast
affine folds — account for the largest single-model gains
(densenet-3 609 → 443, densenet-12 491 → 443, emotion-ferplus-2
43 → 33); densenet-3 and emotion-ferplus-2 are legacy-opset graphs
whose sources ONNX Runtime cannot execute. The 0.1.3 shape-chain
folding (Gather(Shape) terminals in Reshape targets) adds
MaskRCNN-12 2869 → 2868; 0.1.2/0.1.3 also fixed a shape-algebra
evaluation defect on float division chains (no node-count change
on this set).

## Companion tool: onnx_shape.py

`onnx_shape.py` is the shape-inference core, usable standalone:

```
python3 onnx_shape.py in.onnx out.onnx
```

It runs the same merged (concrete + symbolic) shape inference and writes
the resolved shapes back into the graph as `value_info`.

## Usage

```
python3 onnx_lean.py in.onnx [out.onnx] [options]
```

The output path is optional: by default the result is written next to
the input, with `.lean` inserted before the extension. Every run ends
with a per-pass summary table (nodes in / out / delta per pass). All
rewrite passes are on by default; they can be switched off by category:

| Option | Effect |
|---|---|
| `--no-<category>` | disable every pass in that category (20 categories, listed below) |
| `--only CAT[,CAT...]` | enable only the listed categories; all others are off |
| `--disable all` | disable all 20 categories |
| `--list-passes` | print the pass registry (add `--json` for machine-readable output) |
| `--debug-log FILE` | opt-in debug log (regions, rewrite sites and folds); nothing is written by default |
| `--force-lazy-extdata` | keep large tensors as external data |

The 20 categories, in registry order: `castelim`, `fold-batchnorm`,
`fold-attn-mask`, `collapse-transposes`, `broadcast-concat`,
`collapse-layout-chains`, `project-points-direct`, `drop-identity`,
`merge-parallel-matmul`, `cse-before-merge`, `arith-identities`,
`fold-softmax-consumer`, `fold-shape-reshape`, `constelim`,
`merge-slices`, `fold-conv-mul`, `collapse-reshapes`, `shape-algebra`,
`safety-rewrites`, `const-eval`.

The pass registry is the single source of truth for the pass list: the
same table drives `--list-passes`, the category switches and this README.

## Requirements

- Python 3.9+
- `onnx`, `numpy`
- (`onnxruntime` only if you want to verify equivalence yourself)

### Reproducing this comparison

`bench.py` in this repository is the exact harness behind the table above.
It downloads the 60 models from the URLs linked in the table (size-checked),
runs each tool with default settings, counts nodes (subgraphs included),
and checks each output in ONNX Runtime against the source on one shared,
seeded feed (`numpy.random.default_rng(0)`).

```
pip install onnx==1.17.0 onnxruntime==1.19.2 onnxsim==0.4.36 \
            onnxslim==0.1.99 polygraphy==0.53.6 onnx-graphsurgeon==0.6.1
python3 bench.py            # ~12 GB of models; results in bench_work/results.json
```

Node counts and ORT diffs are deterministic; wall times are reported but are
not part of the comparison. The table was measured with onnx_lean 0.1.4 at
its default settings; the constant-evaluation engine and the shape
algebra are on by default.

## Design principles

- **Equivalence first.** Every pass must preserve the model's input/output
  semantics; a pass that cannot prove its preconditions declines the site
  instead of guessing.
- **One file, no build step.** `onnx_lean.py` + `onnx_shape.py` are the
  whole tool — copy them next to each other and run.
- **No vendor or plugin specifics.** The tool is generic ONNX; it knows
  nothing about any particular deployment stack.
