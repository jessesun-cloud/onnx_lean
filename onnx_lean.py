#!/usr/bin/env python3
"""Rewrite an ONNX graph for faster TensorRT execution.

Always applied (each can be disabled, except the first):
eliminate-dropout      (disable with --no-eliminate-dropout) Dropout in inference form (mask output unused, training_mode absent or a
                       constant false) is removed. Skipped when the output is a graph output, read in a subgraph or _pinned.
add-sub-zero           (disable with --no-add-sub-zero) Add(x, zeros), Add(zeros, x), Sub(x, zeros) with an all-zero constant whose
                       broadcast provably keeps x's shape (scalar only when x's rank is unknown) are removed; same skip rule. Bit-exact
                       except that x = -0.0 stays -0.0 (x + 0.0 would give +0.0).
nop-concat-expand-pad  (disable with --no-nop-concat-expand-pad) Single-input Concat, Expand to a constant shape that keeps the input
                       unchanged (never one that broadcasts, so expand-to-matmul is unaffected) and constant-mode Pad with all-zero
                       pads are removed; same skip rule.
fold-reshape-zero-copy (disable with --no-reshape-zero-copy) Reshape(x, Concat(...)) whose elements copy x's own dims (Unsqueeze(Gather(Shape(x), j)) at position j)
                       -> the 0 placeholder for those elements (allowzero=0 copies input dim j); the Shape chain then goes dead. Bit-exact.
merge-parallel-matmul  (opt-in: --merge-parallel-matmul) MatMul(x, W_i) + Add(b_i) groups sharing x with 2-D constant W_i
                       -> one MatMul + Add + Split (outputs keep their names). Not bit-exact; ViT micro 94 -> 81 us.
fold-static-gather      (disable with --no-static-gather) Gather(Shape(x), const indices) whose selected dims are static ints in
                       ONNX Runtime's symbolic shape inference (batch and other dynamic dims are never folded) -> the constant.
softmax-last-axis       (disable with --no-softmax-last-axis) Rank-4 Softmax over axis 2/-2 -> Transpose(0,1,3,2) -> Softmax(axis -1)
                       -> Transpose(0,1,3,2). Exact. The reduce axis becomes contiguous: 1.77 ms -> 0.06 ms per site on the
                       20261201 map attention ([1,100,2400,8]).
fold-softmax-consumer   (disable with --no-fold-softmax-consumer) The output Transpose above and the consumer's
                       Reshape[1,Q,2,4,300,H] -> Transpose[0,2,1,5,3,4] become Reshape[1,Q,H,2,4,300] -> Transpose[0,3,1,2,4,5]
                       (exact; matched only on that pattern). Removes one Transpose per site.
fold-shape-reshape      (disable with --no-fold-shape-reshape) Reshape(x, Concat(Slice(Shape(y), const), const)) -> one
                       constant target; the one dynamic dim (not static in ORT symbolic inference) is written as -1.
                       Exact. 24 sites on the 1.98 GB family (qwen/owlv2 family A), 0 on the others.
fold-transpose-sandwich (disable with --no-fold-transpose-sandwich) Transpose(x, p) -> elementwise op -> Transpose(., inverse(p))
                       -> one elementwise op on x; other inputs must be scalars or full-rank constants (transposed by p). Bit-exact.
fold-cast-roundtrip     (disable with --no-fold-cast-roundtrip) Cast(Cast(x, FLOAT), HALF) with x of type HALF -> x (FP16 values
                       are exact in FP32, so the round trip is the identity; the reverse FLOAT -> HALF -> FLOAT rounds and is kept);
                       same skip rule. Bit-exact.
merge-slices           (disable with --no-merge-slices) Slice(Slice(x)) with constant starts/ends/axes, steps 1, a single-consumer
                       first Slice, the same or disjoint axes and a fully static x shape -> one Slice (bit-exact).
Opt-in (default off): --slices-to-split (>= 3 Slices that exactly tile one axis -> one Split, outputs keep their names),
--fold-pad-into-conv (constant zero Pad -> pads of the following Conv/AveragePool(count_include_pad=1)/MaxPool(-inf pad, or 0 pad
of a Relu/Sigmoid/Abs result); one consumer), --fold-conv-mul (Conv -> per-channel constant Mul -> scaled weight and bias in new
initializers, FP16 computed in FP32; not bit-exact). All run before fold-conv-add in the order of the --site-list help.
transpose-to-reshape   (disable with --no-transpose-to-reshape) Transpose whose input shape is fully static and whose non-1 dims keep
                       their relative order under perm (it moves no data) -> Reshape to the permuted static shape (int64 constant, output
                       name kept). Skipped when the output is read in a subgraph, is _pinned or feeds a plugin node.
collapse-layout-chains (disable with --no-collapse-layout-chains) Chain of >= 2 Reshape/Squeeze/Unsqueeze/Flatten nodes whose intermediates
                       have one consumer, are not graph outputs/subgraph reads/_pinned and whose chain input and output shapes are fully
                       static -> one Reshape(x, static output shape) (last output name kept, intermediates removed); the chain is dropped
                       when input and output shapes are equal. Runs after transpose-to-reshape, before collapse-reshapes.
collapse-reshapes      (disable with --no-collapse-reshapes) Reshape(Reshape(x, s1), s2) -> Reshape(x, s2) when the first output has
                       one consumer, is not a graph output and s2 is constant without 0 entries (unless allowzero=1).
collapse-transposes    (disable with --no-collapse-transposes) Transpose(Transpose(x, p1), p2) -> Transpose(x, p1[p2]) with a single
                       consumer; an identity composition removes both (an Identity keeps a graph-output name).
fold-conv-add          (disable with --no-fold-conv-add) Conv whose only consumer is an Add of a per-output-channel constant
                       -> Conv with the constant added to the bias. These five run before CSE;
                       --site-list FILE writes the rewritten sites.
no-op casts            Remove Casts whose source and target types match (FLOAT->FLOAT), so the patterns below match.
fold-batchnorm         Fold inference BatchNormalization into the preceding constant-weight Conv.

                       Move FLOAT->HALF casts above Concat/Slice/layout ops so the
                       region runs in FP16; exact, since each value is still rounded once. Cancels HALF->FLOAT casts.
expand-to-matmul       (disable with --no-expand-to-matmul; --expand-to-matmul is still accepted and does nothing)
                       Broadcast Expand of a run of size-1 axes (the map kps_generator z value) becomes
                       Reshape -> MatMul(ones) -> Reshape. The safety builder rejects Expand but accepts MatMul.
broadcast Concat       (disable with --no-broadcast-concat) Concat(x, x, ..., x) of one tensor that has size 1 on the concat axis (the form Expand/Tile
                       take in the safety-scope ONNX) becomes Mul(x, ones). The safety runtime otherwise launches
                       one copy kernel per Concat input, ~1,900 of them in the full model.
rescale projection GEMMs  (no flag, not disableable) Mul(x, 0.25) on the x input of every /MatMul_1_direct GEMM that
                       --project-points-direct creates (12). Its FP32 output reaches 108,555 > 65,504 (FP16 max), which
                       an FP16 build overflows; the Div by the (equally scaled) depth cancels the factor.
common-subexpression elimination  (no flag, not disableable) Runs last, each pass to its fixed point: (1) duplicate pure
                       layout nodes (Slice, Reshape, Squeeze, Unsqueeze, Transpose, Constant, Cast with identical
                       attributes and identical operand content, small initializers compared by content) are merged;
                       (2) the same key over the closed allowlist Add, Mul, Sub, MatMul, Concat, Relu together with the
                       layout ops, so cascades through compute ops are collected;
                       (3) nop elimination: Reshape with provably identical (static) input/output shape and Slice that
                       provably selects the full extent of every axis are bypassed. Graph outputs are never touched.
arith identities       (--arith-identities, default off) After constant folding, Mul(x, ones), Mul(ones, x) and Div(x, ones) with an
                       all-ones initializer/Constant operand are bypassed when the broadcast provably keeps x's shape.
                       Graph outputs, pinned/subgraph-referenced tensors, shape-gated constant subgraphs and the Muls
                       made by broadcast Concat are never touched. Float16/32/64 and int32/int64 only.

Usage: onnx_lean.py in.onnx out.onnx [--no-expand-to-matmul]
                                          [--no-broadcast-concat]
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper, numpy_helper

# Shape-inference core lives in onnx_shape.py - one implementation,
# shared with the standalone tool. Do not re-add local copies.
from onnx_shape import (
    _arith_dims, _arith_shapes, _concrete_shapes, _constant_tensor, _ext_info, _ext_nbytes,
    _infer_shapes_light, _inference_copy, _is_ext, _merge_dims, _merged_shapes, _onnx_dims,
    _sa_axes, _sa_broadcast, _sa_concrete_list, _sa_enrich, _sa_eval, _sa_eval_node, _sa_eval_sym,
    _sa_inputs, _sa_matmul_dims, _sa_propagate, _sa_reshape_dims, _sa_spatial_out, _sa_sym_inputs,
    _sa_sym_map, _sa_sym_map_from, _sa_sym_node, _sa_sym_scalar, _ssi_in_tempdir, _static_shapes,
    _symbolic_shapes, _with_time_limit, attr)
from onnx_shape import (  # module state shared with the core
    INFER_INLINE_BYTES, SSI_SLOW_FAIL, SSI_TIME_LIMIT, _SA_MAX_ELEMS, _SA_STATE, _SA_SYM)
from onnx_shape import infer_shapes as _write_shapes

__version__ = "0.1.9"


LAYOUT_OPS = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Identity"}
ONNX_TYPE = {TP.FLOAT: "FLOAT", TP.FLOAT16: "HALF"}


LAZY_THRESHOLD_BYTES = 1 << 30      # estimated inlined size above which external data stays on disk
SIDECAR_MIN_BYTES = 1 << 20         # lazy path: pass-created tensors above this go to a sidecar data file
LAZY_FOLD_MAX_TENSOR = 256 << 20    # lazy path: largest external tensor a constant fold may pull into memory
LAZY_FOLD_TOTAL = 1 << 30
FOLD_MAX_TENSOR_BYTES = 32 << 20    # standard fold: largest root value that may be materialised as an initializer           # lazy path: external bytes one constant-fold session may pull into memory
_MMAP_TYPES = {TP.FLOAT, TP.FLOAT16, TP.DOUBLE, TP.INT8, TP.INT16, TP.INT32, TP.INT64,
               TP.UINT8, TP.UINT16, TP.UINT32, TP.UINT64, TP.BOOL}






def _t_numel(t):
    n = 1
    for d in t.dims:
        n *= d
    return n




def _all_tensors(g):
    yield from g.initializer
    for n in g.node:
        for a in n.attribute:
            if a.HasField("t"):
                yield a.t
            yield from a.tensors
            if a.HasField("g"):
                yield from _all_tensors(a.g)
            for sg in a.graphs:
                yield from _all_tensors(sg)


def estimate_inlined_size(model, src_bytes):
    """Size the model would have with every external tensor inlined: proto file size + referenced external bytes."""
    ext = [t for t in _all_tensors(model.graph) if _is_ext(t)]
    return src_bytes + sum(_ext_nbytes(t) for t in ext), len(ext)


class Graph:
    def __init__(self, model, base_dir=None, lazy=False):
        self.model = model
        self.base_dir = base_dir
        self.lazy = lazy
        self.sidecar = {}
        self.sidecar_name = None
        self.stats = collections.Counter()
        self.fetched = set()
        self.fetch_errors = {}
        self.fold_blocked = set()
        self.fold_skipped = set()
        self.sf_guard = False       # --shapefold: large-tensor guard on folds that A newly enables
        self.sf_taint = set()       # tensors derived from A-created initializers
        self.sf_deferred = False
        self.rangefold = False      # --rangefold: Range fold (placement O) with the integer-Range fences
        self.rangefold_skips = collections.Counter()
        self.b3a = False            # --constelim: reference-evaluator fallback for the two named fold-decline classes
        self.g = model.graph
        self.orig_outputs = [o.name for o in self.g.output]
        self.nodes = list(self.g.node)
        self.init = {i.name: i for i in self.g.initializer}
        self.vi = {v.name: v for v in list(self.g.value_info) + list(self.g.input) + list(self.g.output)}
        self.graph_inputs = {i.name for i in self.g.input}
        self._names = None
        self._gen = 0            # graph generation: bumped by reindex() and add_initializer()
        self._ssi_cache = None   # (gen, dims) memo for _symbolic_shapes
        self._onnx_cache = None  # (gen, dims) memo for _onnx_dims
        self._merged_cache = None  # (gen, dims) memo for _merged_shapes
        self.ssi_dead = 0          # node count at the last slow symbolic-inference failure (see _symbolic_shapes)
        self.reindex()

    def reindex(self):
        self._gen = getattr(self, "_gen", 0) + 1
        self._names = None
        self.prod = {o: n for n in self.nodes for o in n.output}
        self.cons = collections.defaultdict(list)
        for n in self.nodes:
            for i in n.input:
                self.cons[i].append(n)
        self.const = {}
        for n in self.nodes:
            if n.op_type == "Constant":
                v = self.tensor_array(n.attribute[0].t)
                if v is not None:
                    self.const[n.output[0]] = v

    def tensor_array(self, t):
        """numpy value of a TensorProto. External tensors are read on demand from their location (a read-only memory
        map, nothing is copied into the proto); a tensor that cannot be fetched or has no element type returns None."""
        if not _is_ext(t):
            if t.data_type == onnx.TensorProto.UNDEFINED:
                return None
            try:
                return numpy_helper.to_array(t)
            except TypeError:
                return None
        if t.name in self.sidecar:
            return self.sidecar[t.name]
        try:
            info = _ext_info(t)
            path = os.path.join(self.base_dir, info["location"])
            n = _ext_nbytes(t)
            offset = int(info.get("offset", 0))
            if t.data_type in _MMAP_TYPES:
                arr = np.memmap(path, dtype=helper.tensor_dtype_to_np_dtype(t.data_type), mode="r", offset=offset,
                                shape=tuple(t.dims) if t.dims else (1,))
                if not t.dims:
                    arr = arr.reshape(())
                if arr.nbytes != n:
                    raise ValueError("length %d does not match the tensor (%d bytes)" % (n, arr.nbytes))
            else:
                tmp = onnx.TensorProto()
                tmp.CopyFrom(t)
                onnx.external_data_helper.load_external_data_for_tensor(tmp, self.base_dir)
                arr = numpy_helper.to_array(tmp)
            self.fetched.add(t.name)
            return arr
        except Exception as e:
            self.fetch_errors[t.name] = "%s: %s" % (type(e).__name__, e)
            return None

    def tensor_bytes(self, t):
        return _ext_nbytes(t) if _is_ext(t) else t.ByteSize()

    def value(self, t):
        if t in self.init:
            return self.tensor_array(self.init[t])
        return self.const.get(t)

    def shape(self, t):
        if t in self.init:
            return list(self.init[t].dims)
        v = self.vi.get(t)
        return None if v is None else [d.dim_value for d in v.type.tensor_type.shape.dim]

    def dtype(self, t):
        v = self.vi.get(t)
        return None if v is None else ONNX_TYPE.get(v.type.tensor_type.elem_type)

    def strip_layout(self, t):
        while t in self.prod and self.prod[t].op_type in LAYOUT_OPS:
            t = self.prod[t].input[0]
        return t

    def ancestor(self, t, pred):
        stack, seen = [t], set()
        while stack:
            x = stack.pop()
            p = self.prod.get(x)
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            if pred(p):
                return p
            stack.extend(p.input)
        return None

    def replace_uses(self, old, new):
        for n in self.nodes:
            if old in n.input:  # C-level membership test first: most nodes do not read `old`
                for k, i in enumerate(n.input):
                    if i == old:
                        n.input[k] = new

    def unique(self, n, *suffixes):
        """Base string for names derived from node n (each derived name is base + suffix; no suffix = the base itself).
        Returns n.name unchanged when it is non-empty and no derived name collides with an initializer, node or tensor
        name; otherwise derives from n.output[0] and appends _1, _2, ... until nothing collides. Every derived name is
        registered. A pure function of graph structure and traversal order."""
        if self._names is None:
            names = collections.Counter(x.name for x in self.nodes)
            names.update(self.init.keys())
            tensors = {o for x in self.nodes for o in list(x.input) + list(x.output) if o}
            tensors.update(v for v in self.vi)
            names.update(tensors)
            self._names = names
        names = self._names
        own = collections.Counter(o for o in n.output if o)
        own[n.name] += 1

        def free(base):
            for s in suffixes or ("",):
                nm = base + s
                if names.get(nm, 0) - (own.get(nm, 0) if not s else 0) > 0:
                    return False
            return True

        if n.name and free(n.name):
            base = n.name
        else:
            root = next((o for o in n.output if o), "node")
            base, k = root, 0
            while not free(base):
                k += 1
                base = "%s_%d" % (root, k)
        for s in suffixes or ("",):
            names[base + s] += 1
        return base

    def add_initializer(self, name, array):
        self._gen = getattr(self, "_gen", 0) + 1
        if self._names is not None:
            self._names[name] += 1
        if self.lazy and array.nbytes > SIDECAR_MIN_BYTES:
            array = np.ascontiguousarray(array)
            t = onnx.TensorProto()
            t.name = name
            t.data_type = helper.np_dtype_to_tensor_dtype(array.dtype)
            t.dims.extend(array.shape)
            t.data_location = TP.EXTERNAL
            for k, v in (("location", self.sidecar_name), ("length", str(array.nbytes))):
                e = t.external_data.add()
                e.key, e.value = k, v
            self.sidecar[name] = array
        else:
            t = numpy_helper.from_array(array, name)
        self.init[name] = t
        self.g.initializer.append(t)
        return name


class PatternSkip(Exception):
    """A pass candidate does not match the expected pattern; the pass leaves it unchanged and moves on."""


def subgraph_refs(gr):
    """Every tensor name consumed inside any subgraph (If/Loop/Scan bodies, recursively). Subgraphs may read
    main-graph tensors by name, so such tensors are live although no main-graph node lists them as an input."""
    refs = set()

    def walk(g):
        for n in g.node:
            refs.update(i for i in n.input if i)
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        walk(sub)

    for n in gr.nodes:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                walk(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for sub in a.graphs:
                    walk(sub)
    return refs




def cast_types(gr, n):
    """(src, dst) as 'FLOAT'/'HALF' for a cast node, or None."""
    if n.op_type == "Cast":
        return gr.dtype(n.input[0]), ONNX_TYPE.get(attr(n, "to"))
    return None


def _inferred_elem_types(gr):
    """tensor name -> ONNX element type from ONNX type inference on the current graph (intermediates often have no
    value_info, so gr.dtype cannot see them). Empty dict when inference fails."""
    try:
        inf = onnx.shape_inference.infer_shapes(_inference_copy(gr))
    except Exception:
        return {}
    out = {}
    for v in list(inf.graph.input) + list(inf.graph.output) + list(inf.graph.value_info):
        if v.type.HasField("tensor_type") and v.type.tensor_type.elem_type:
            out[v.name] = v.type.tensor_type.elem_type
    return out


def drop_noop_casts(gr):
    """Remove Casts whose source and target types are the same (e.g. FLOAT->FLOAT in the 960x640 export). A Cast whose
    source type is unknown to the graph's value_info is judged by ONNX type inference (TinyLLM: 64 such Casts)."""
    outputs = {o.name for o in gr.g.output} | subgraph_refs(gr)
    removed = 0
    inferred = None
    for n in [n for n in gr.nodes if n.op_type == "Cast"]:
        if n.output[0] in outputs:
            continue
        if n.op_type == "Cast" and n.domain in ("", "ai.onnx") and attr(n, "to") is not None and len(n.input) == 1:
            if inferred is None:
                inferred = _inferred_elem_types(gr)
            if inferred.get(n.input[0]) == attr(n, "to"):
                gr.replace_uses(n.output[0], n.input[0])
                gr.nodes.remove(n)
                removed += 1
                continue
        types = cast_types(gr, n)
        if not types or types[0] is None or types[0] != types[1]:
            continue
        gr.replace_uses(n.output[0], n.input[0])
        gr.nodes.remove(n)
        removed += 1
    gr.reindex()
    return removed


def drop_relu_before_clip(gr):
    """Clip(Relu(x), lo, hi) -> Clip(x, lo, hi) when lo >= 0 (a constant lower bound, input or attribute): max(x, 0) is
    clipped to lo anyway. Exact. The Relu must have the Clip as its only reader and must not be protected. (petr_704:
    16 sites from the hard-sigmoid blocks.) Returns sites."""
    protected = _fold_protected(gr)
    drop, sites = set(), []
    for r in gr.nodes:
        if r.op_type != "Relu" or r.domain not in ("", "ai.onnx") or len(r.input) != 1 or not r.output[0] \
                or r.output[0] in protected:
            continue
        readers = gr.cons.get(r.output[0], [])
        if len(readers) != 1 or readers[0].op_type != "Clip" or readers[0].domain not in ("", "ai.onnx") \
                or readers[0].input[0] != r.output[0]:
            continue
        cl = readers[0]
        if len(cl.input) > 1 and cl.input[1]:
            lo = gr.value(cl.input[1])
            lo = None if lo is None or np.asarray(lo).size != 1 else float(np.asarray(lo).reshape(-1)[0])
        else:
            lo = attr(cl, "min")
        if lo is None or lo < 0:
            continue
        cl.input[0] = r.input[0]
        drop.add(id(r))
        sites.append("%s: Clip(Relu(x), min=%g) -> Clip(x)" % (_node_label(cl), lo))
    if drop:
        gr.nodes = [n for n in gr.nodes if id(n) not in drop]
        gr.reindex()
    return sites


def constants_to_initializers(gr):
    """Constant nodes holding a dense tensor -> initializers under the same name (ORT's constant inlining). Same values;
    a graph output or a protected name stays a node. Returns sites."""
    protected = _fold_protected(gr)
    drop, sites = set(), []
    for n in gr.nodes:
        if n.op_type != "Constant" or n.domain not in ("", "ai.onnx") or len(n.output) != 1 or not n.output[0] \
                or n.output[0] in protected or len(n.attribute) != 1 or n.attribute[0].name != "value":
            continue
        arr = gr.tensor_array(n.attribute[0].t)    # a Constant may carry an external tensor
        if arr is None or arr.dtype.kind not in "fiub":
            continue
        gr.add_initializer(n.output[0], np.asarray(arr))
        drop.add(id(n))
        sites.append("%s: Constant -> initializer %s" % (_node_label(n), list(arr.shape)))
    if drop:
        gr.nodes = [n for n in gr.nodes if id(n) not in drop]
        gr.reindex()
    return sites


UNARY_ELEMENTWISE = {"Relu", "Gelu", "Sigmoid", "Tanh", "Erf", "Neg", "Abs"}


def transpose_through_unary(gr, max_chain=4):
    """Transpose(p) -> unary elementwise op(s) -> Transpose(q) with q = p^-1 is the identity on the data: the unary ops
    apply to the same values in either layout. Remove both Transposes and run the chain on the original tensor.
    Only single-consumer chains that are not graph outputs (or subgraph references) are rewritten. Exact."""
    protected = {o.name for o in gr.g.output} | subgraph_refs(gr)
    done = 0
    for t1 in list(gr.nodes):
        if t1.op_type != "Transpose" or t1.output[0] in protected:
            continue
        p = list(attr(t1, "perm") or [])
        if not p:
            continue
        chain, cur = [], t1.output[0]
        t2 = None
        while len(chain) < max_chain:
            users = gr.cons[cur]
            if len(users) != 1 or cur in protected:
                break
            u = users[0]
            if u.op_type == "Transpose":
                t2 = u
                break
            if u.op_type not in UNARY_ELEMENTWISE or len(u.input) != 1 or u.input[0] != cur:
                break
            chain.append(u)
            cur = u.output[0]
        if t2 is None:
            continue
        q = list(attr(t2, "perm") or [])
        if len(q) != len(p) or any(p[q[i]] != i for i in range(len(p))):
            continue
        if t2.output[0] in protected:
            continue
        src = t1.input[0]
        for u in chain:
            u.input[0] = src
            for name in u.output:
                gr.vi.pop(name, None)
            src = u.output[0]
        gr.replace_uses(t2.output[0], src if chain else t1.input[0])
        gr.vi.pop(t1.output[0], None)
        for n in (t1, t2):
            gr.nodes.remove(n)
        gr.reindex()
        done += 1
    if done:
        _topo_sort(gr)
    return done


def fold_training_batchnorm(gr):
    """BatchNormalization in training mode (training_mode=1) whose data input is a constant, with scale all 1 and bias all 0
    (the form a normalisation written with ReduceMean and BatchNormalization takes): the node computes
    (x - mean) / sqrt(var + eps) with the batch statistics over every axis but the channel axis, which depends on x only.
    That output is evaluated here and becomes an initializer, so the ReduceMean chain that fed the (unused) mean and var
    inputs goes dead. Only output 0 may be read. Exact up to float rounding (onnxslim folds the same chain). Returns sites."""
    protected = _fold_protected(gr)
    sites = []
    for n in list(gr.nodes):
        if n.op_type != "BatchNormalization" or n.domain not in ("", "ai.onnx") or len(n.input) < 5 or not n.output:
            continue
        if attr(n, "training_mode") != 1 or n.output[0] in protected:
            continue
        # the running-statistics outputs may be named but unused: they must have no reader and not be graph outputs
        gouts = {o.name for o in gr.g.output}
        if any(o in gouts or gr.cons.get(o) for o in n.output[1:] if o):
            continue

        def cval(name):
            v = gr.value(name)
            if v is None and name in gr.prod and gr.prod[name].op_type == "Constant" and gr.prod[name].domain in ("", "ai.onnx"):
                t = [a.t for a in gr.prod[name].attribute if a.name == "value"]
                v = numpy_helper.to_array(t[0]) if t else None
            return v
        x, sc, bi = cval(n.input[0]), cval(n.input[1]), cval(n.input[2])
        if x is None or sc is None or bi is None or x.ndim < 2 or x.dtype not in (np.float16, np.float32, np.float64):
            continue
        if not (np.all(sc == 1) and np.all(bi == 0)):
            continue
        eps = attr(n, "epsilon")
        eps = 1e-5 if eps is None else float(eps)
        axes = tuple(i for i in range(x.ndim) if i != 1)
        xd = np.asarray(x, np.float64)
        y = (xd - xd.mean(axis=axes, keepdims=True)) / np.sqrt(xd.var(axis=axes, keepdims=True) + eps)
        name = gr.add_initializer(gr.unique(n, "_tbn"), y.astype(x.dtype))
        gr.replace_uses(n.output[0], name)
        gr.nodes.remove(n)
        gr.reindex()
        sites.append("%s: training-mode BatchNormalization with constant input folded" % _node_label(n))
    if sites:
        eliminate_dead(gr)
    return sites


def _random_maxes(gr, names):
    """max |value| of each tensor in `names`, from one ONNX Runtime run of the current graph with random float inputs
    (integer inputs zero). Used by the scalar-Mul fold when it scales a value up. {} when the graph cannot run (plugin
    ops, missing external data): the caller then skips the fold."""
    names = [n for n in dict.fromkeys(names) if n]
    if not names:
        return {}
    try:
        import onnxruntime as ort
        m = onnx.ModelProto()
        m.CopyFrom(gr.model)
        del m.graph.node[:]
        m.graph.node.extend(gr.nodes)
        del m.graph.output[:]
        del m.graph.value_info[:]
        m.graph.output.extend(helper.make_empty_tensor_value_info(n) for n in names)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.log_severity_level = 4
        sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    except Exception:
        return {}
    rng = np.random.default_rng(0)
    feed = {}
    try:
        for i in sess.get_inputs():
            shp = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
            if "float16" in i.type:
                feed[i.name] = rng.random(shp).astype(np.float16)
            elif "double" in i.type:
                feed[i.name] = rng.random(shp)
            elif "float" in i.type:
                feed[i.name] = rng.random(shp).astype(np.float32)
            elif "int64" in i.type:
                feed[i.name] = np.zeros(shp, np.int64)
            elif "int32" in i.type:
                feed[i.name] = np.zeros(shp, np.int32)
            elif "bool" in i.type:
                feed[i.name] = np.zeros(shp, bool)
            else:
                return {}
        outs = sess.run(names, feed)
    except Exception:
        return {}
    return {n: (float(np.max(np.abs(np.asarray(o, np.float64)))) if np.size(o) else 0.0) for n, o in zip(names, outs)}


FP16_MAX = 65504.0
FP16_MARGIN = 10.0  # the random-input maximum is multiplied by this before the FP16 check (inputs may differ from the random feed)


def fold_scalar_mul_into_weight(gr):
    """A Mul by a scalar constant commutes with the linear layers: Conv, MatMul and Gemm with a constant weight.
    (a) Mul(x, s) feeding one Conv/MatMul/Gemm (x on input 0, weight constant): the weight (Gemm: B; Conv: W) is scaled by s.
    (b) a Conv/MatMul/Gemm with a constant weight, whose single-use output goes through Reshape/Transpose to a Mul by s:
        the weight is scaled by s (Conv: bias too; Gemm: C too when constant), and the Mul is removed.
    The scaled weights are new initializers; shared originals are untouched. Exact up to float rounding. Returns sites."""
    protected = {o.name for o in gr.g.output} | subgraph_refs(gr)
    sites = []

    def scalar_of(n):
        cidx = [i for i, x in enumerate(n.input) if x and gr.value(x) is not None and np.size(gr.value(x)) == 1]
        if len(cidx) != 1 or len(n.input) != 2:
            return None, None
        return cidx[0], float(np.asarray(gr.value(n.input[cidx[0]])).reshape(-1)[0])

    def scaled(name, s):
        v = gr.value(name)
        nm, k = name + "_smul", 0
        while nm in gr.init or nm in gr.const or nm in gr.prod:
            nm, k = "%s_smul%d" % (name, k), k + 1
        return gr.add_initializer(nm, (np.asarray(v, np.float64) * s).astype(v.dtype))

    def is_rescale(mul, out):
        # the 0.25 on the input of a keypoint-projection GEMM is there to keep the FP16 product below 65504: it must stay in
        # front of that GEMM. rescale_projection_gemms (both rewriters) makes it with the scalar initializer "resc_s" and the
        # node name ending "_resc_mul_x"; the GEMM name is not used (renaming passes change it, e.g. "_dupK")
        return (mul.name or "").endswith("_resc_mul_x") or any((i or "").startswith("resc_s") for i in mul.input)

    # scale-up (s > 1) folds: the value that gets scaled must stay inside FP16 (random-input maximum x FP16_MARGIN x s)
    up_names = []
    for mul in gr.nodes:
        if mul.op_type != "Mul" or mul.domain not in ("", "ai.onnx"):
            continue
        ci, s = scalar_of(mul)
        if ci is None or s is None or s <= 1.0:
            continue
        cur = mul.input[1 - ci]
        while cur in gr.prod and gr.prod[cur].op_type in ("Reshape", "Transpose") and len(gr.cons[cur]) == 1:
            cur = gr.prod[cur].input[0]
        if cur in gr.prod and gr.prod[cur].op_type in ("Conv", "MatMul", "Gemm"):
            up_names.append(cur)
    maxes = _random_maxes(gr, up_names) if up_names else {}

    for mul in list(gr.nodes):
        if mul.op_type != "Mul" or mul.domain not in ("", "ai.onnx") or mul.output[0] in protected:
            continue
        if is_rescale(mul, mul.output[0]):
            continue
        ci, s = scalar_of(mul)
        if ci is None or s == 0.0:
            continue
        if s > 1.0:
            # scaling up: (b) the linear output is multiplied by s; the check uses the random-input maximum
            cur = mul.input[1 - ci]
            while cur in gr.prod and gr.prod[cur].op_type in ("Reshape", "Transpose") and len(gr.cons[cur]) == 1:
                cur = gr.prod[cur].input[0]
            lin_up = gr.prod.get(cur)
            if lin_up is not None and lin_up.op_type in ("Conv", "MatMul", "Gemm") and not (
                    len(gr.cons[mul.output[0]]) and all(c.op_type in ("Conv", "MatMul", "Gemm") for c in gr.cons[mul.output[0]])):
                mx = maxes.get(cur)
                if mx is None or FP16_MARGIN * mx * s > FP16_MAX:
                    gr.stats["scalar-mul fold skipped: scale-up would leave FP16 range"] += 1
                    continue
        xi = mul.input[1 - ci]
        out = mul.output[0]
        users = gr.cons[out]
        # (a) the Mul feeds one linear layer
        if users and out not in protected and all(
                c.op_type in ("Conv", "MatMul", "Gemm") and c.domain in ("", "ai.onnx") and c.input[0] == out
                and len(c.input) >= 2 and gr.value(c.input[1]) is not None for c in users):
            if s > 1.0 and any(FP16_MARGIN * float(np.max(np.abs(np.asarray(gr.value(c.input[1]), np.float64)))) * s > FP16_MAX
                               for c in users):
                gr.stats["scalar-mul fold skipped: scaled weight would leave FP16 range"] += 1
                continue
            # every consumer gets its own scaled copy of its weight (shared weights are never changed)
            for c in users:
                c.input[1] = scaled(c.input[1], s)
                c.input[0] = xi
            gr.nodes.remove(mul)
            gr.reindex()
            sites.append("%s: Mul(%g) folded into %d linear-layer weight(s)" % (_node_label(mul), s, len(users)))
            continue
        # (b) the Mul reads the output of a linear layer, through single-use Reshape/Transpose only
        chain, cur = [], xi
        while True:
            pn = gr.prod.get(cur)
            if pn is None or cur in protected or len(gr.cons[cur]) != 1:
                break
            if pn.op_type in ("Reshape", "Transpose") and pn.domain in ("", "ai.onnx") and pn.input[0]:
                chain.append(pn)
                cur = pn.input[0]
                continue
            break
        lin = gr.prod.get(cur)
        if lin is None or lin.op_type not in ("Conv", "MatMul", "Gemm") or lin.domain not in ("", "ai.onnx"):
            continue
        if cur in protected or len(gr.cons[cur]) != 1 or len(lin.input) < 2 or gr.value(lin.input[1]) is None:
            continue
        if lin.op_type == "Conv":
            lin.input[1] = scaled(lin.input[1], s)
            if len(lin.input) > 2 and lin.input[2] and gr.value(lin.input[2]) is not None:
                lin.input[2] = scaled(lin.input[2], s)
        else:
            lin.input[1] = scaled(lin.input[1], s)
            if lin.op_type == "Gemm" and len(lin.input) > 2 and lin.input[2] and gr.value(lin.input[2]) is not None:
                lin.input[2] = scaled(lin.input[2], s)
        gr.replace_uses(out, xi)
        gr.nodes.remove(mul)
        gr.reindex()
        sites.append("%s: Mul(%g) folded into the output side of %s" % (_node_label(mul), s, lin.op_type))
    if sites:
        eliminate_dead(gr)
    return sites


def pow_to_square(gr):
    """Pow(x, 2) -> Mul(x, x). TensorRT safety restricted mode lists no kPOW (IElementWiseLayer takes kSUM, kPROD, kMAX,
    kSUB, kMIN), but kPROD is listed. Only exponent 2 (a constant scalar) is rewritten; other exponents are left alone.
    Returns the number of rewritten nodes."""
    done = 0
    for n in list(gr.nodes):
        if n.op_type != "Pow" or n.domain not in ("", "ai.onnx") or len(n.input) != 2 or len(n.output) != 1:
            continue
        e = gr.value(n.input[1])
        if e is None or np.size(e) != 1 or float(np.asarray(e).reshape(-1)[0]) != 2.0:
            continue
        mul = helper.make_node("Mul", [n.input[0], n.input[0]], [n.output[0]], name=(n.name or n.output[0]) + "_sq")
        gr.nodes.insert(gr.nodes.index(n), mul)
        gr.nodes.remove(n)
        done += 1
    if done:
        gr.reindex()
    return done


def pow_const_int(gr):
    """Pow(x, n) -> a Mul chain when the exponent is a constant integer held in a one-element tensor, generalising
    pow_to_square (which takes n == 2 earlier in the same run, so this pass normally sees the other exponents).
    n == 1 drops the node (an Identity keeps the output name when it is a graph output or is read inside a
    subgraph); n == 0 replaces the output by a ones initializer of x's dtype when x's shape is fully static
    (IEEE: pow(x, 0) == 1 for every x, NaN and inf included); n >= 2 uses a binary square-and-multiply chain --
    one squaring per exponent bit plus one Mul per set bit -- so each output element is a product of O(log n)
    rounded factors and the deviation from a libm pow stays in the few-ulp class. Signs are exact: Mul's sign is
    the xor of the operand signs, so a negative base keeps the parity of n. Negative exponents are left alone:
    their emission needs a reciprocal, a Div-class op this fold family exists to remove. Non-integer or
    multi-element exponents are left alone. Returns the number of rewritten nodes."""
    done = 0
    graph_outs = {o.name for o in gr.g.output}
    sub_refs = None
    for n in list(gr.nodes):
        if n.op_type != "Pow" or n.domain not in ("", "ai.onnx") or len(n.input) != 2 or len(n.output) != 1:
            continue
        e = gr.value(n.input[1])
        if e is None or np.size(e) != 1:
            continue
        v = float(np.asarray(e).reshape(-1)[0])
        if not np.isfinite(v) or v != int(v):
            continue
        k = int(v)
        if k < 0 or k.bit_length() > 128:
            continue
        x, out = n.input[0], n.output[0]
        base = n.name or out
        if k == 0:
            dims = _merged_shapes(gr).get(x)
            if not dims or any(type(d) is not int or d <= 0 for d in dims):
                continue
            dt = None
            xv = gr.value(x)
            if xv is not None:
                dt = xv.dtype
            else:
                for t in (x, out):
                    vi = gr.vi.get(t)
                    if vi is not None and vi.type.tensor_type.elem_type:
                        dt = helper.tensor_dtype_to_np_dtype(vi.type.tensor_type.elem_type)
                        break
            if dt is None or dt.kind not in "fiub":
                continue
            gr.add_initializer(out, np.ones(dims, dtype=dt))
            gr.nodes.remove(n)
        elif k == 1:
            if sub_refs is None:
                sub_refs = subgraph_refs(gr)
            if out in graph_outs or out in sub_refs:
                idn = helper.make_node("Identity", [x], [out], name=base + "_pow1")
                gr.nodes.insert(gr.nodes.index(n), idn)
            else:
                gr.replace_uses(out, x)
            gr.nodes.remove(n)
        else:
            used = set(gr.prod) | set(gr.init)
            used.update(i for nd in gr.nodes for i in nd.input if i)
            used.update(o for nd in gr.nodes for o in nd.output if o)

            def fresh(tag):
                nm, j = "%s_%s" % (base, tag), 0
                while nm in used:
                    j += 1
                    nm = "%s_%s%d" % (base, tag, j)
                used.add(nm)
                return nm

            bits = bin(k)[2:]
            acc, chain = x, []
            last = len(bits) - 1  # steps run 1..last; the op at the last step writes `out`
            for step in range(1, len(bits)):
                b = bits[step]
                nxt = out if (step == last and b == "0") else fresh("sq%d" % step)
                chain.append(helper.make_node("Mul", [acc, acc], [nxt],
                                              name="%s_sq%d" % (base, step)))
                acc = nxt
                if b == "1":
                    nxt2 = out if step == last else fresh("acc%d" % step)
                    chain.append(helper.make_node("Mul", [acc, x], [nxt2],
                                                  name="%s_acc%d" % (base, step)))
                    acc = nxt2
            at = gr.nodes.index(n)
            gr.nodes[at:at + 1] = chain
        done += 1
    if done:
        gr.reindex()
    return done


def materialize_auto_pad(gr, st):
    """Conv / MaxPool with auto_pad SAME_UPPER / SAME_LOWER -> explicit `pads`, auto_pad removed (main graph and every
    subgraph body). Per spatial axis: out = ceil(in / stride), total = max(0, (out - 1) * stride + (kernel - 1) *
    dilation + 1 - in); SAME_UPPER puts total // 2 at the begin side, SAME_LOWER the remainder. Skipped (counted in st)
    when pads already exists, when kernel_shape is neither an attribute nor (Conv) derivable from an initializer
    weight, or when an input spatial dim is not statically known. Input dims: merged shape map for the main graph;
    declared body input / value_info / initializer dims for subgraphs. Returns the number of rewritten nodes."""
    sym = None
    done = 0

    def walk(g, main):
        nonlocal sym, done
        local = {}
        if not main:
            for v in list(g.input) + list(g.value_info):
                tt = v.type.tensor_type
                if tt.HasField("shape"):
                    local[v.name] = [d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim]
            for t in g.initializer:
                local[t.name] = list(t.dims)
        for n in (gr.nodes if main else g.node):
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g, False)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        walk(sub, False)
            if n.op_type not in ("Conv", "MaxPool") or n.domain not in ("", "ai.onnx"):
                continue
            ap = attr(n, "auto_pad")
            ap = ap.decode() if isinstance(ap, bytes) else ap
            if ap not in ("SAME_UPPER", "SAME_LOWER"):
                continue
            if any(a.name == "pads" for a in n.attribute):
                st["auto_pad skipped (pads attribute already present)"] += 1
                continue
            ks = attr(n, "kernel_shape")
            if ks is None and n.op_type == "Conv" and len(n.input) > 1:
                w = gr.init.get(n.input[1]) if main else None
                if w is not None:
                    ks = list(w.dims[2:])
                elif not main and n.input[1] in local:
                    ks = list(local[n.input[1]][2:])
            if not ks or any(not isinstance(k, int) or k <= 0 for k in ks):
                st["auto_pad skipped (kernel_shape unknown)"] += 1
                continue
            ks = list(ks)
            if main:
                if sym is None:
                    sym = _merged_shapes(gr)
                dims = sym.get(n.input[0])
            else:
                dims = local.get(n.input[0])
            k = len(ks)
            if not dims or len(dims) != k + 2:
                st["auto_pad skipped (input spatial dims not static)"] += 1
                continue
            sp = list(dims[2:])
            if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in sp):
                st["auto_pad skipped (input spatial dims not static)"] += 1
                continue
            strides = attr(n, "strides") or [1] * k
            dil = attr(n, "dilations") or [1] * k
            strides, dil = list(strides), list(dil)
            if len(strides) != k or len(dil) != k:
                st["auto_pad skipped (strides/dilations rank mismatch)"] += 1
                continue
            beg, end = [], []
            for i in range(k):
                out = -(-sp[i] // strides[i])
                tot = max(0, (out - 1) * strides[i] + (ks[i] - 1) * dil[i] + 1 - sp[i])
                if ap == "SAME_UPPER":
                    b = tot // 2
                else:
                    b = tot - tot // 2
                beg.append(b)
                end.append(tot - b)
            keep = [a for a in n.attribute if a.name != "auto_pad"]
            del n.attribute[:]
            n.attribute.extend(keep)
            n.attribute.append(helper.make_attribute("pads", beg + end))
            st["auto_pad rewritten to explicit pads"] += 1
            done += 1

    walk(gr.g, True)
    return done


def _x_auto_pad(gr, a, st, row):
    _st = collections.Counter()
    n = materialize_auto_pad(gr, _st)
    print("materialize-auto-pad: rewrote %d nodes %s" % (n, dict(sorted(_st.items()))))


def upsample_to_resize(gr):
    """Upsample -> Resize. Table 2 of the safety supplement has IResizeLayer (kLINEAR, kNEAREST, spatial only) and no
    Upsample. Only opset 10 is rewritten (Upsample-10 is the last opset with Upsample; Resize-10 is Resize(X, scales)),
    and only when the scales are a constant input. Only mode nearest is rewritten. nearest uses coordinate_transformation_mode=asymmetric and
    Returns the number of rewritten nodes."""
    if _layout_opset(gr) != 10:
        return 0  # Upsample exists in opset 10 only (deprecated since); Resize-10 takes (X, scales)
    done = 0
    for n in list(gr.nodes):
        if n.op_type != "Upsample" or n.domain not in ("", "ai.onnx") or len(n.output) != 1:
            continue
        mode = attr(n, "mode") or "nearest"
        if isinstance(mode, bytes):
            mode = mode.decode()
        if mode != "nearest":
            continue  # linear: the Upsample-10 coordinate convention could not be checked against a runnable reference
        if len(n.input) != 2 or not n.input[1]:
            continue
        sc = gr.value(n.input[1])
        if sc is None or np.size(sc) == 0:
            continue
        sc32 = np.asarray(sc, np.float32)
        scales_name = gr.add_initializer(n.name + "_resize_scales", sc32)
        inputs = [n.input[0], scales_name]
        # Resize-10 has no coordinate_transformation_mode / nearest_mode (opset 11): its nearest is asymmetric and floor
        res = helper.make_node("Resize", inputs, [n.output[0]], name=n.name + "_resize", mode=mode)
        gr.nodes.insert(gr.nodes.index(n), res)
        gr.nodes.remove(n)
        done += 1
    if done:
        gr.reindex()
    return done



def _bn_affine(gr, bn):
    """Per-channel float64 (k, c) of an inference BatchNormalization y = k * x + c, or None when the
    parameters are not all constant or the node is not a plain 5-input inference BN."""
    if bn.domain not in ("", "ai.onnx") or len(bn.input) < 5 or not bn.output:
        return None
    if attr(bn, "training_mode") == 1 or any(bn.output[1:]):
        return None
    params = [gr.value(i) for i in bn.input[1:5]]
    if any(p is None for p in params):
        return None
    scale, shift, mean, var = (np.asarray(p, dtype=np.float64).reshape(-1) for p in params)
    if scale.size == 0 or any(v.size != scale.size for v in (shift, mean, var)):
        return None
    eps = attr(bn, "epsilon")
    k = scale / np.sqrt(var + (1e-5 if eps is None else float(eps)))
    return k, shift - mean * k


def _bn_fold_forward(gr, bn, k, c, protected):
    """Fold an inference BN into EVERY consumer of its output when each consumer is a group-1 Conv
    with a constant weight: Conv(BN(x)) with BN(x) = k*x + c per input channel is the same Conv with
    W'[o, i] = W[o, i] * k[i] and b'[o] = b[o] + sum_i W[o, i] * c[i] (summed over the kernel extent),
    each consumer receiving its own folded initializer copy. The BN is removed only when every
    consumer absorbs it; otherwise the BN stays and the reason is recorded in gr.stats."""
    out = bn.output[0]
    if out in protected:
        gr.stats["bnfold-multi skipped: BN output is a graph output or read in a subgraph"] += 1
        return False
    consumers = list(gr.cons.get(out, []))
    if not consumers:
        gr.stats["bnfold-multi skipped: BN output has no consumer"] += 1
        return False
    plan, seen = [], set()
    for conv in consumers:
        if id(conv) in seen:
            continue
        seen.add(id(conv))
        if conv.op_type != "Conv" or conv.domain not in ("", "ai.onnx") or len(conv.input) < 2 \
                or conv.input[0] != out:
            gr.stats["bnfold-multi skipped: consumer %s cannot absorb an affine" % conv.op_type] += 1
            return False
        if (attr(conv, "group") or 1) != 1:
            gr.stats["bnfold-multi skipped: grouped consumer Conv"] += 1
            return False
        pads = attr(conv, "pads")
        auto_pad = attr(conv, "auto_pad")
        if (pads is not None and any(pads)) or (auto_pad not in (None, "NOTSET", "VALID")):
            # The Conv zero-pads its input; padded positions would miss the
            # BN shift (BN(0) = c, not 0), so the forward fold is not exact.
            gr.stats["bnfold-multi skipped: consumer Conv pads its input (fold not exact)"] += 1
            return False
        w = gr.value(conv.input[1])
        if w is None or w.ndim < 3 or w.shape[1] != k.size or w.dtype not in (np.float16, np.float32, np.float64):
            gr.stats["bnfold-multi skipped: consumer Conv weight not a usable constant"] += 1
            return False
        b = gr.value(conv.input[2]) if len(conv.input) > 2 and conv.input[2] else None
        if len(conv.input) > 2 and conv.input[2] and b is None:
            gr.stats["bnfold-multi skipped: consumer Conv bias not constant"] += 1
            return False
        plan.append((conv, w, b))
    for conv, w, b in plan:
        w64 = w.astype(np.float64)
        w_new = (w64 * k.reshape(1, -1, *([1] * (w.ndim - 2)))).astype(w.dtype)
        b_old = b.astype(np.float64) if b is not None else np.zeros(w.shape[0], np.float64)
        b_new = (b_old + (w64 * c.reshape(1, -1, *([1] * (w.ndim - 2))))
                 .sum(axis=tuple(range(1, w.ndim)))).astype(w.dtype)
        base = gr.unique(conv, "_bnfwd_w", "_bnfwd_b")
        conv.input[1] = gr.add_initializer(base + "_bnfwd_w", w_new)
        if len(conv.input) > 2:
            conv.input[2] = gr.add_initializer(base + "_bnfwd_b", b_new)
        else:
            conv.input.append(gr.add_initializer(base + "_bnfwd_b", b_new))
        conv.input[0] = bn.input[0]
    gr.nodes.remove(bn)
    gr.stats["bnfold-multi: forward folds"] += 1
    return True


def _fold_out_affine_into_conv(gr, conv, ks, cs):
    """Rewrite conv so it computes ks * conv(z) + cs per output channel, folding the affine into its
    constant weight and bias (the classic fold_batchnorm math with mean 0). Returns True on success."""
    if len(conv.input) < 2:
        return False
    w = gr.value(conv.input[1])
    if w is None or (len(conv.input) > 2 and conv.input[2] and gr.value(conv.input[2]) is None):
        return False
    transposed = conv.op_type == "ConvTranspose"
    if transposed and (attr(conv, "group") or 1) != 1:
        return False
    n_out = w.shape[1] if transposed else w.shape[0]
    if n_out != ks.size:
        return False
    b = gr.value(conv.input[2]).astype(np.float64) if len(conv.input) > 2 and conv.input[2] \
        else np.zeros(n_out, np.float64)
    if transposed:
        w_new = (w.astype(np.float64) * ks.reshape(1, -1, *([1] * (w.ndim - 2)))).astype(w.dtype)
    else:
        w_new = (w.astype(np.float64) * ks.reshape(-1, *([1] * (w.ndim - 1)))).astype(w.dtype)
    b_new = (b * ks + cs).astype(w.dtype)
    base = gr.unique(conv, "_bndist_w", "_bndist_b")
    conv.input[1] = gr.add_initializer(base + "_bndist_w", w_new)
    if len(conv.input) > 2:
        conv.input[2] = gr.add_initializer(base + "_bndist_b", b_new)
    else:
        conv.input.append(gr.add_initializer(base + "_bndist_b", b_new))
    return True


def _tensor_channels(gr, t, depth=0, seen=frozenset()):
    """(channels, rank) of tensor t along the channel axis 1, derived structurally:
    a Conv / ConvTranspose producer reports its weight shape, a Concat producer sums
    its branches, shape-preserving producers (pools, elementwise activations, Add)
    are chased to their input, and anything else falls back to the declared shape
    (graph inputs carry one even when the graph has no value_info). None when the
    width cannot be proven — the caller records a skip rather than guess. The chase
    follows arbitrarily deep carry chains (a DenseNet Concat nests one Concat per
    block); `seen` breaks producer cycles on malformed graphs."""
    if depth > 512 or t in seen:
        return None
    seen = seen | {t}
    prod = gr.prod.get(t)
    if prod is not None:
        if prod.op_type == "Conv" and len(prod.input) >= 2:
            w = gr.value(prod.input[1])
            if w is not None:
                return int(w.shape[0]), w.ndim
            return None
        if prod.op_type == "ConvTranspose" and len(prod.input) >= 2:
            w = gr.value(prod.input[1])
            if w is not None:
                return int(w.shape[1]), w.ndim
            return None
        if prod.op_type == "Concat" and (attr(prod, "axis") or 1) == 1:
            tot, rank = 0, None
            for b in prod.input:
                r = _tensor_channels(gr, b, depth + 1, seen)
                if r is None:
                    return None
                tot += r[0]
                rank = r[1]
            return tot, rank
        if prod.op_type in ("MaxPool", "AveragePool", "GlobalAveragePool", "Relu",
                            "LeakyRelu", "Elu", "Clip", "Identity", "Dropout",
                            "Sigmoid", "Tanh", "Softplus", "PRelu") and prod.input:
            return _tensor_channels(gr, prod.input[0], depth + 1, seen)
        if prod.op_type == "Add" and len(prod.input) == 2:
            return _tensor_channels(gr, prod.input[0], depth + 1, seen) \
                or _tensor_channels(gr, prod.input[1], depth + 1, seen)
    s = gr.shape(t)
    if s and len(s) >= 2 and s[1]:
        return int(s[1]), len(s)
    return None


def _bn_distribute_concat(gr, bn, k, c, protected):
    """Distribute an inference BN over the inputs of its producer Concat (axis 1). An optional
    single-consumer constant Mul / Add tail behind the BN is first composed into the same per-channel
    affine (the Caffe BN + Scale form). Each Concat branch then carries its channel slice of the
    affine: folded into the branch's Conv when that Conv's output feeds only this Concat, else
    carried by an explicit Mul + Add pair inserted on the branch. The distribution applies only
    when the Concat output feeds this BN alone: the Concat is then kept, rewired to the carried
    branches, and renamed to produce the tail's output tensor, and the BN (plus any absorbed tail
    nodes) is removed. When the Concat output has other consumers (a DenseNet carry), folding a
    branch would corrupt the tensor those consumers read, and materializing every branch
    separately is node-negative, so the BN stays. At least one branch must fold into a Conv;
    otherwise, and on any failed fence, the BN stays and the reason is recorded in gr.stats."""
    src = bn.input[0]
    cat = gr.prod.get(src)
    if cat is None or cat.op_type != "Concat" or cat.domain not in ("", "ai.onnx"):
        return False
    if (attr(cat, "axis") or 1) != 1:
        gr.stats["bnfold-multi skipped: Concat axis is not the channel axis"] += 1
        return False
    K, C = k.copy(), c.copy()
    chain, cur = [], bn.output[0]
    while True:
        cons = list(gr.cons.get(cur, []))
        if len(cons) != 1 or cur in protected:
            break
        n = cons[0]
        if n.op_type not in ("Mul", "Add") or n.domain not in ("", "ai.onnx") \
                or len(n.input) != 2 or len(n.output) != 1 or n.input[0] == n.input[1]:
            break
        other = n.input[1] if n.input[0] == cur else n.input[0]
        vec = _affine_vec(gr, gr.value(other), n, K.size)
        if vec is None:
            break
        if n.op_type == "Mul":
            K, C = K * vec, C * vec
        else:
            C = C + vec
        chain.append(n)
        cur = n.output[0]
    final = cur
    branches, pos, rank = [], 0, None
    for t in cat.input:
        r = _tensor_channels(gr, t)
        if r is None:
            gr.stats["bnfold-multi skipped: Concat branch channels unproven"] += 1
            return False
        if rank is None:
            rank = r[1]
        elif r[1] != rank:
            gr.stats["bnfold-multi skipped: Concat branch ranks differ"] += 1
            return False
        branches.append((t, pos, r[0]))
        pos += r[0]
    if pos != K.size or rank is None or rank < 2:
        gr.stats["bnfold-multi skipped: Concat branch channels do not add up to the BN width"] += 1
        return False
    if list(gr.cons.get(src, [])) != [bn] or src in protected:
        # The Concat output feeds other consumers besides this BN (the DenseNet
        # carry into the next block's Concat is the common case). Folding a
        # branch's slice into its producer Conv would change the tensor those
        # consumers read while the BN still applies the same affine on this
        # path, and materializing every branch separately (a new Concat plus
        # a Mul+Add pair per branch) is node-negative against the BN and its
        # tail — so the BN stays and the skip is recorded. This fence must run
        # before the branch loop below: the loop mutates branch Convs, and a
        # fence that fires after a mutation leaves an orphan fold behind.
        gr.stats["bnfold-multi skipped: Concat output has other consumers besides the BN"] += 1
        return False
    new_inputs, insert_nodes, folded_branches = [], [], 0
    for t, s0, ct in branches:
        ks, cs = K[s0:s0 + ct], C[s0:s0 + ct]
        prod = gr.prod.get(t)
        if prod is not None and prod.op_type in ("Conv", "ConvTranspose") \
                and list(gr.cons.get(t, [])) == [cat] and t not in protected \
                and _fold_out_affine_into_conv(gr, prod, ks, cs):
            folded_branches += 1
            new_inputs.append(t)
            continue
        dt = np.float32
        if gr.dtype(t) == "FLOAT16":
            dt = np.float16
        elif prod is not None and prod.op_type in ("Conv", "ConvTranspose") \
                and len(prod.input) >= 2:
            w = gr.value(prod.input[1])
            if w is not None and w.dtype == np.float16:
                dt = np.float16
        pair_shape = (ct,) + (1,) * (rank - 2)
        base = gr.unique(cat, "_bndk", "_bndc", "_bndt", "_bndat", "_bndm", "_bnda")
        kname = gr.add_initializer(base + "_bndk", ks.astype(dt).reshape(pair_shape))
        cname = gr.add_initializer(base + "_bndc", cs.astype(dt).reshape(pair_shape))
        insert_nodes.append(helper.make_node("Mul", [t, kname], [base + "_bndt"], name=base + "_bndm"))
        insert_nodes.append(helper.make_node("Add", [base + "_bndt", cname], [base + "_bndat"],
                                             name=base + "_bnda"))
        new_inputs.append(base + "_bndat")
    if not folded_branches:
        gr.stats["bnfold-multi skipped: no Concat branch Conv absorbs its slice"] += 1
        return False
    idx = gr.nodes.index(cat)
    for j, n in enumerate(insert_nodes):
        gr.nodes.insert(idx + j, n)
    del cat.input[:]
    cat.input.extend(new_inputs)
    cat.output[0] = final
    for n in chain:
        gr.nodes.remove(n)
    gr.nodes.remove(bn)
    gr.stats["bnfold-multi: concat distributions"] += 1
    return True


def fold_batchnorm(gr):
    """Fold inference BatchNormalization into the preceding constant-weight Conv (960x640 export leaves 53 unfolded),
    or into a ConvTranspose with group 1 (its output channel is weight axis 1)."""
    folded = 0
    protected = {o.name for o in gr.g.output} | subgraph_refs(gr)
    for bn in [n for n in gr.nodes if n.op_type == "BatchNormalization"]:
        if bn.input[0] in protected or attr(bn, "training_mode") == 1 or any(bn.output[1:]):
            continue
        conv = gr.prod.get(bn.input[0])
        params = [gr.value(i) for i in bn.input[1:5]]
        if (conv is None or conv.op_type not in ("Conv", "ConvTranspose") or len(gr.cons[bn.input[0]]) != 1
                or any(p is None for p in params)
                or gr.value(conv.input[1]) is None or (len(conv.input) > 2 and gr.value(conv.input[2]) is None)):
            aff = _bn_affine(gr, bn)
            if aff is not None:
                if conv is not None and conv.op_type == "Concat":
                    done = _bn_distribute_concat(gr, bn, aff[0], aff[1], protected) \
                        or _bn_fold_forward(gr, bn, aff[0], aff[1], protected)
                else:
                    done = _bn_fold_forward(gr, bn, aff[0], aff[1], protected) \
                        or _bn_distribute_concat(gr, bn, aff[0], aff[1], protected)
                if done:
                    folded += 1
                    gr.reindex()
            continue
        transposed = conv.op_type == "ConvTranspose"
        if transposed and (attr(conv, "group") or 1) != 1:
            continue  # grouped ConvTranspose: the output channel index is not a plain axis-1 index
        scale, shift, mean, var = (p.astype(np.float64) for p in params)
        eps = attr(bn, "epsilon")
        if eps is None:
            eps = 1e-5
        w = gr.value(conv.input[1])
        # Conv weight [C_out, C_in, ...]: the output channel is axis 0. ConvTranspose weight [C_in, C_out, ...]: axis 1.
        n_out = w.shape[1] if transposed else w.shape[0]
        b = gr.value(conv.input[2]).astype(np.float64) if len(conv.input) > 2 and conv.input[2] else np.zeros(n_out)
        k = scale / np.sqrt(var + eps)
        if transposed:
            w_new = (w.astype(np.float64) * k.reshape(1, -1, *([1] * (w.ndim - 2)))).astype(w.dtype)
        else:
            w_new = (w.astype(np.float64) * k.reshape(-1, *([1] * (w.ndim - 1)))).astype(w.dtype)
        b_new = ((b - mean) * k + shift).astype(w.dtype)
        base = gr.unique(conv, "_bnfold_w", "_bnfold_b")
        conv.input[1] = gr.add_initializer(base + "_bnfold_w", w_new)
        if len(conv.input) > 2:
            conv.input[2] = gr.add_initializer(base + "_bnfold_b", b_new)
        else:
            conv.input.append(gr.add_initializer(base + "_bnfold_b", b_new))
        conv.output[0] = bn.output[0]
        gr.nodes.remove(bn)
        folded += 1
    gr.reindex()
    return folded


def drop_feature_casts(gr, min_elems):
    """Remove c1 (HALF->FLOAT) ... layout ops ... c2 (FLOAT->HALF) on large tensors."""
    removed = 0
    skipped = []
    dead = set()
    retyped = set()
    for c1 in list(gr.nodes):
        if id(c1) in dead or cast_types(gr, c1) != ("HALF", "FLOAT"):
            continue
        shape = gr.shape(c1.output[0])
        if not shape or int(np.prod(shape)) < min_elems:
            continue
        chain, t, c2 = [], c1.output[0], None
        while True:
            users = gr.cons[t]
            if len(users) != 1:
                break
            u = users[0]
            if cast_types(gr, u) == ("FLOAT", "HALF"):
                c2 = u
                break
            if u.op_type not in LAYOUT_OPS or len(u.output) != 1:
                break
            chain.append(u)
            t = u.output[0]
        if c2 is None:
            skipped.append(c1.name)
            continue
        # c1 is HALF->FLOAT and c2 is FLOAT->HALF, so the tensor feeding c1 and the one
        # leaving c2 have the same type; splice the layout ops directly between them.
        if chain:
            chain[0].input[0] = c1.input[0]
            gr.replace_uses(c2.output[0], chain[-1].output[0])
            retyped.update(o for n in chain for o in n.output)
        else:
            gr.replace_uses(c2.output[0], c1.input[0])
        dead.update({id(c1), id(c2)})
        removed += 2
        gr.nodes = [n for n in gr.nodes if id(n) not in dead]
        gr.reindex()
    for name in retyped:
        v = gr.vi.get(name)
        if v is not None and v.type.tensor_type.elem_type == TP.FLOAT:
            v.type.tensor_type.elem_type = TP.FLOAT16
    return removed, skipped




EXACT_OPS = LAYOUT_OPS | {"Concat", "Slice", "Split"}


def _exact_data_inputs(n):
    """Inputs of an exact (value-preserving) op that carry data rather than shapes/indices."""
    return list(n.input) if n.op_type == "Concat" else [n.input[0]]









def fold_attn_mask(gr, pad=8):
    """Replace Add(Mul(MatMul(Q, K^T), s), mask) -> Softmax with one augmented MatMul -> Softmax."""
    folded = 0
    for add in [n for n in gr.nodes if n.op_type == "Add" and "/temporal_aggregator/agent/Add_3" in n.name]:
        try:
            mul = gr.prod.get(add.input[0])
            if mul is None or mul.op_type != "Mul":
                raise PatternSkip("%s: expected Mul before the mask Add" % add.name)
            matmul = gr.prod.get(mul.input[0])
            if matmul is None or matmul.op_type != "MatMul":
                raise PatternSkip("%s: expected MatMul before the scale Mul" % add.name)
            scale_t = mul.input[1]
            scale = gr.value(scale_t)
            if scale is None or scale.size != 1:
                raise PatternSkip("%s: attention scale is not a scalar constant" % add.name)
            users = gr.cons[add.output[0]]
            if len(users) != 1 or users[0].op_type != "Softmax":
                raise PatternSkip("%s: mask Add output must feed only the Softmax" % add.name)
            for t in (matmul.output[0], mul.output[0]):
                if len(gr.cons[t]) != 1:
                    raise PatternSkip("%s: intermediate %s has other consumers" % (add.name, t))
            q, kt, mask = matmul.input[0], matmul.input[1], add.input[1]
            qs, ks, ms = gr.shape(q), gr.shape(kt), gr.shape(mask)
            if not (qs and ks and ms and len(qs) == 4 and qs[3] == 64 and ks[2] == 64 and ms == [1, 1, 1, ks[3]]):
                raise PatternSkip("%s: unexpected shapes q=%s kT=%s mask=%s" % (add.name, qs, ks, ms))
            heads, rows, keys = qs[1], qs[2], ks[3]
            base = add.name
            q_pad = np.zeros((1, heads, rows, pad), np.float32)
            q_pad[..., 0] = 1.0
            m_zero = np.zeros((1, 1, pad - 1, keys), np.float32)
            q_scaled, q_aug = base + "_q_scaled", base + "_q_aug"
            m_row, m_heads, k_aug, scores = base + "_m_row", base + "_m_heads", base + "_k_aug", base + "_scores"
            nodes = [
                helper.make_node("Mul", [q, scale_t], [q_scaled], name=base + "_q_scale"),
                helper.make_node("Concat", [q_scaled, gr.add_initializer(base + "_q_pad", q_pad)], [q_aug],
                                 name=base + "_q_concat", axis=3),
                helper.make_node("Concat", [mask, gr.add_initializer(base + "_m_zero", m_zero)], [m_row],
                                 name=base + "_m_concat", axis=2),
                # Concat instead of Expand: Expand fails DRIVE OS safety scope validation (--restricted).
                helper.make_node("Concat", [m_row] * heads, [m_heads], name=base + "_m_tile", axis=1),
                helper.make_node("Concat", [kt, m_heads], [k_aug], name=base + "_k_concat", axis=2),
                helper.make_node("MatMul", [q_aug, k_aug], [scores], name=base + "_qk_aug"),
            ]
            users[0].input[list(users[0].input).index(add.output[0])] = scores
            idx = gr.nodes.index(add)
            gr.nodes[idx:idx + 1] = nodes
            gr.reindex()
            folded += 1
        except PatternSkip as e:
            print("fold-attn-mask: skipped %s" % (e if add.name in str(e) else "%s: %s" % (add.name, e)))
            continue
    return folded


def _skip_identity(gr, t):
    while t in gr.prod and gr.prod[t].op_type == "Identity":
        t = gr.prod[t].input[0]
    return t


def _expect(gr, t, op, perm=None):
    n = gr.prod.get(_skip_identity(gr, t))
    if n is None or n.op_type != op or (perm is not None and attr(n, "perm") != perm):
        raise PatternSkip("expected %s%s behind %s, got %s" % (op, perm or "", t, n and (n.op_type, n.name)))
    return n


def _head_split_source(gr, t, transposed):
    """Undo Reshape [N,1,H*64] -> [N,1,H,64] -> Transpose(1,2,0,3) [-> Transpose(0,1,3,2)]; return the token-major tensor."""
    if transposed:
        t = _expect(gr, t, "Transpose", [0, 1, 3, 2]).input[0]
    reshape = gr.prod[_expect(gr, t, "Transpose", [1, 2, 0, 3]).input[0]]
    if reshape.op_type != "Reshape":
        raise PatternSkip("%s: expected the head-split Reshape" % reshape.name)
    src, split = reshape.input[0], gr.shape(reshape.output[0])
    src_shape = gr.shape(src)
    if not split or len(split) != 4 or split[1] != 1 or split[3] != 64 or src_shape != [split[0], 1, split[2] * 64]:
        raise PatternSkip("%s: unexpected head split %s -> %s" % (reshape.name, src_shape, split))
    return src, split[0], split[2]







def _layout_chain(gr, src, dst):
    """Layout ops (Reshape/Transpose/Squeeze/Unsqueeze/Identity) leading from tensor src to tensor dst, in order."""
    ops, t = [], dst
    while t != src:
        n = gr.prod.get(t)
        if n is None or n.op_type not in ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Identity"):
            raise PatternSkip("non-layout op %s between %s and %s" % (n and n.op_type, src, dst))
        ops.append(n)
        t = n.input[0]
    return ops[::-1]


def _apply_layout(gr, a, ops):
    """Apply layout ops to a NumPy array (used to trace where every element of a tensor ends up)."""
    for n in ops:
        if n.op_type == "Reshape":
            shape = gr.value(n.input[1])
            if shape is None:
                raise PatternSkip("%s: non-constant shape" % n.name)
            shape = [a.shape[i] if int(v) == 0 else int(v) for i, v in enumerate(shape.ravel())]
            a = a.reshape(shape)
        elif n.op_type == "Transpose":
            a = a.transpose(attr(n, "perm"))
        elif n.op_type in ("Squeeze", "Unsqueeze"):
            axes = attr(n, "axes")
            if axes is None and len(n.input) > 1:
                axes = [int(v) for v in gr.value(n.input[1]).ravel()]
            if n.op_type == "Squeeze":
                a = np.squeeze(a, axis=tuple(axes))
            else:
                for ax in sorted(x % (a.ndim + len(axes)) for x in axes):
                    a = np.expand_dims(a, ax)
    return a




def broadcast_concat(gr, min_inputs):
    """Concat(x, x, ..., x) along an axis where x has size 1 -> Mul(x, ones) with broadcasting.

    ONNX Expand/Tile were replaced by a Concat of N identical inputs for safety scope validation. The safety
    runtime then launches one tiny copy kernel per input (hundreds per Concat); a broadcast Mul is a single kernel
    with the same result (x * 1.0 is exact, including inf)."""
    np_types = {"FLOAT": np.float32, "HALF": np.float16}
    out_names = {o.name for o in gr.g.output}
    count = 0
    for i, n in enumerate(list(gr.nodes)):
        if n.op_type != "Concat" or len(n.input) < min_inputs or len(set(n.input)) != 1:
            continue
        x = n.input[0]
        shape = gr.shape(x)
        v = gr.vi.get(x)
        elem = None if v is None else v.type.tensor_type.elem_type
        axis = attr(n, "axis")
        if not shape or axis is None or elem not in (TP.FLOAT, TP.FLOAT16, TP.DOUBLE):
            continue
        axis %= len(shape)
        if shape[axis] != 1:
            continue
        ones_shape = [1] * len(shape)
        ones_shape[axis] = len(n.input)
        dtype = {TP.FLOAT: np.float32, TP.FLOAT16: np.float16, TP.DOUBLE: np.float64}[elem]
        base = gr.unique(n, "_ones", "_bcast")
        ones = gr.add_initializer(base + "_ones", np.ones(ones_shape, dtype))
        mul = helper.make_node("Mul", [x, ones], list(n.output), name=base + "_bcast")
        gr.nodes[gr.nodes.index(n)] = mul
        count += 1
    gr.reindex()
    return count


def _const_of(gr, t):
    """Constant value of t: directly, or through Reshape nodes whose input is
    constant and whose target shape is constant (0 copies the input dim,
    -1 is inferred from the element count). None when not provably constant."""
    v = gr.value(t)
    if v is not None:
        return np.asarray(v)
    n = gr.prod.get(t)
    if n is None or n.op_type != "Reshape" or len(n.input) < 2:
        return None
    src = _const_of(gr, n.input[0])
    shp = gr.value(n.input[1])
    if src is None or shp is None:
        return None
    tgt = [int(x) for x in np.asarray(shp).reshape(-1).tolist()]
    out = []
    neg = None
    for i, d in enumerate(tgt):
        if d == 0:
            if i >= src.ndim:
                return None
            out.append(int(src.shape[i]))
        elif d == -1:
            if neg is not None:
                return None
            neg = len(out)
            out.append(-1)
        elif d > 0:
            out.append(d)
        else:
            return None
    if neg is not None:
        known = 1
        for d in out:
            if d > 0:
                known *= d
        if known <= 0 or src.size % known != 0:
            return None
        out[neg] = int(src.size // known)
    try:
        return src.reshape(out)
    except Exception:
        return None


def matmul_add_to_gemm(gr):
    """MatMul(x, W) -> Add(., b) with constant 2-D W and constant 1-D b -> Gemm(x, W, b).
    Single pairs only in effect: merge_parallel_matmul runs first and takes the
    parallel groups; this pass fuses what is left (classifier heads)."""
    protected = _fold_protected(gr)
    sites = []
    for mm in list(gr.nodes):
        if mm.op_type != "MatMul" or mm.domain not in ("", "ai.onnx"):
            continue
        if len(mm.input) != 2 or not mm.output[0] or mm.output[0] in protected:
            continue
        w_direct = gr.value(mm.input[1])
        w = _const_of(gr, mm.input[1])
        if w is None:
            continue
        w = np.asarray(w)
        if w.ndim != 2:
            continue
        if w_direct is not None:
            wt = mm.input[1]
        else:
            wt = gr.unique(mm, "_w")
            gr.add_initializer(wt, np.ascontiguousarray(w))
        readers = gr.cons.get(mm.output[0], [])
        if len(readers) != 1 or readers[0].op_type != "Add" or readers[0].domain not in ("", "ai.onnx"):
            continue
        add = readers[0]
        others = [i for i in add.input if i != mm.output[0]]
        if len(others) != 1:
            continue
        b_direct = gr.value(others[0])
        b = _const_of(gr, others[0])
        if b is None:
            continue
        b = np.asarray(b)
        if b.ndim == 1 and b.shape[0] == w.shape[1] and b_direct is not None:
            bt = others[0]
        elif b.ndim == 1 and b.shape[0] == w.shape[1]:
            bt = gr.unique(add, "_b")
            gr.add_initializer(bt, np.ascontiguousarray(b))
        elif b.size == w.shape[1] and all(d == 1 for d in b.shape[:-1]):
            bt = gr.unique(add, "_b1d")
            gr.add_initializer(bt, np.ascontiguousarray(b.reshape(-1)))
        else:
            continue
        if _rank_of(gr, mm.input[0]) != 2:
            continue
        gemm = helper.make_node("Gemm", [mm.input[0], wt, bt],
                                list(add.output), name=add.name + "_gemm")
        gr.nodes[gr.nodes.index(add)] = gemm
        del gr.nodes[gr.nodes.index(mm)]
        sites.append(gemm.name)
        gr.reindex()
    return sites


def _unsqueeze_axes(gr, n):
    """Return (axes list, tensor name or None) for an Unsqueeze node,
    covering the attribute form (opset < 13) and the input form."""
    if len(n.input) > 1 and n.input[1]:
        v = gr.value(n.input[1])
        if v is None:
            return None, None
        return [int(x) for x in np.asarray(v).tolist()], n.input[1]
    for a in n.attribute:
        if a.name == "axes":
            return [int(x) for x in a.ints], None
    return None, None


_RANK_PRESERVING = ("Transpose", "Slice", "Concat", "Conv", "AveragePool", "MaxPool",
                    "GlobalAveragePool", "GlobalMaxPool", "Cast", "Relu", "Sigmoid",
                    "Tanh", "Softmax", "Identity", "Dropout", "Clip", "BatchNormalization",
                    "LayerNormalization", "PRelu", "LeakyRelu", "Elu", "Selu", "HardSigmoid")


def _squeeze_axes(gr, n):
    for a in n.attribute:
        if a.name == "axes":
            return [int(x) for x in a.ints]
    if len(n.input) > 1 and n.input[1]:
        v = gr.value(n.input[1])
        if v is not None:
            return [int(x) for x in np.asarray(v).reshape(-1).tolist()]
    return None


def _rank_of(gr, t):
    """Rank of t: from gr.shape when known, else proven by walking producers up
    through rank-preserving ops, Flatten (=2), constant-target Reshape,
    explicit-axes Squeeze/Unsqueeze, Gather (indices rank + data rank - 1),
    Shape (=1), and binary broadcast ops (output rank = max of the two input
    ranks). None when unprovable (incl. squeeze-all)."""
    s = gr.shape(t)
    if s:
        return len(s)
    sides = []
    adj = 0
    seen = set()
    cur = t
    base = None
    while cur and cur not in seen:
        seen.add(cur)
        s = gr.shape(cur)
        if s:
            base = len(s) - adj
            break
        n = gr.prod.get(cur)
        if n is None:
            return None
        op = n.op_type
        if op == "Flatten":
            base = 2 - adj
            break
        if op == "Shape":
            base = 1 - adj
            break
        if op == "Reshape":
            if len(n.input) > 1:
                v = gr.value(n.input[1])
                if v is not None:
                    base = len(np.asarray(v).reshape(-1)) - adj
                    break
            return None
        if op == "Unsqueeze":
            axes, _a = _unsqueeze_axes(gr, n)
            if axes is None:
                return None
            adj -= len(axes)
            cur = n.input[0]
            continue
        if op == "Squeeze":
            axes = _squeeze_axes(gr, n)
            if axes is None:
                return None
            adj += len(axes)
            cur = n.input[0]
            continue
        if op == "Gather":
            if len(n.input) < 2:
                return None
            rd = _rank_of(gr, n.input[0])
            ri = _rank_of(gr, n.input[1])
            if rd is None or ri is None:
                return None
            return rd + ri - 1 - adj
        if op in _RANK_BINARY:
            if len(n.input) < 2:
                return None
            sides.append((n.input[1], adj))
            cur = n.input[0]
            continue
        if op in _RANK_PRESERVING:
            cur = n.input[0]
            continue
        return None
    if base is None:
        return None
    r = base
    for side, sadj in sides:
        sr = _rank_of(gr, side)
        if sr is None:
            return None
        r = max(r, sr - sadj)
    return r


_RANK_BINARY = ("Add", "Mul", "Sub", "Div", "Pow", "Max", "Min", "And", "Or", "Xor", "PRelu")


def concat_through_unsqueeze(gr):
    """Concat(Unsqueeze(x_i, axes) for i) with identical axes and the concat
    axis not among the inserted axes -> Unsqueeze(Concat(x_i), axes):
    N Unsqueeze + Concat become Concat + Unsqueeze (saves N-1 nodes)."""
    protected = _fold_protected(gr)
    count = 0
    for cat in list(gr.nodes):
        if cat.op_type != "Concat" or cat.domain not in ("", "ai.onnx"):
            continue
        if len(cat.input) < 2 or cat.output[0] in protected:
            continue
        axis = attr(cat, "axis")
        if axis is None:
            continue
        uns = []
        ok = True
        axes0, axt0 = None, None
        for inp in cat.input:
            u = gr.prod.get(inp)
            if u is None or u.op_type != "Unsqueeze" or u.domain not in ("", "ai.onnx"):
                ok = False; break
            if len(gr.cons.get(inp, [])) != 1:
                ok = False; break
            axes, axt = _unsqueeze_axes(gr, u)
            if axes is None:
                ok = False; break
            if axes0 is None:
                axes0, axt0 = axes, axt
            elif axes != axes0:
                ok = False; break
            uns.append(u)
        if not ok or axes0 is None:
            continue
        r_in = _rank_of(gr, uns[0].input[0])
        if r_in is None:
            continue
        r_out = r_in + len(axes0)
        a = axis % r_out
        axset = sorted(x % r_out for x in axes0)
        if a in axset:
            continue
        a_in = a - sum(1 for x in axset if x < a)
        base = gr.unique(cat, "_ctu")
        mid = base + "_cat"
        new_cat = helper.make_node("Concat", [u.input[0] for u in uns], [mid],
                                   name=base + "_cat", axis=a_in)
        if axt0 is not None:
            new_uns = helper.make_node("Unsqueeze", [mid, axt0], list(cat.output),
                                       name=base + "_uns")
        else:
            new_uns = helper.make_node("Unsqueeze", [mid], list(cat.output),
                                       name=base + "_uns", axes=axes0)
        idx = gr.nodes.index(cat)
        gr.nodes[idx:idx + 1] = [new_cat, new_uns]
        for u in uns:
            del gr.nodes[gr.nodes.index(u)]
        count += 1
        gr.reindex()
    return count


def project_points_direct(gr):
    """Keypoint projection in every feature aggregator:
        Transpose(X[1,1,N,4], 0,1,3,2) -> Squeeze/Unsqueeze -> MatMul(P[1,6,3,4], .) -> Transpose(0,1,3,2) -> [1,6,N,3]
    is (P X^T)^T = X P^T: rewrite as MatMul(X, Transpose(P)), dropping two transposes of the N-point tensors
    (N = 30000 map, 11700 agent, 1620 plan) per call. P^T (72 values) is computed once per distinct P."""
    swap = [0, 1, 3, 2]
    pt_cache, rewritten = {}, 0
    for t1 in [n for n in gr.nodes if n.op_type == "Transpose" and attr(n, "perm") == swap]:
        cur = t1.output[0]
        while len(gr.cons[cur]) == 1 and gr.cons[cur][0].op_type in ("Squeeze", "Unsqueeze"):
            cur = gr.cons[cur][0].output[0]
        mm = gr.cons[cur]
        if len(mm) != 1 or mm[0].op_type != "MatMul" or mm[0].input[1] != cur:
            continue
        mm = mm[0]
        t2 = gr.cons[mm.output[0]]
        if len(t2) != 1 or t2[0].op_type != "Transpose" or attr(t2[0], "perm") != swap:
            continue
        t2 = t2[0]
        x, p = t1.input[0], mm.input[0]
        xs, ps = gr.shape(x), gr.shape(p)
        if not xs or not ps or len(xs) != 4 or len(ps) != 4 or xs[3] != ps[3]:
            continue
        if p not in pt_cache:
            name = p + "_T"
            gr.nodes.insert(gr.nodes.index(mm), onnx.helper.make_node("Transpose", [p], [name], name=name, perm=swap))
            pt_cache[p] = name
        y = gr.unique(mm, "_direct") + "_direct"
        gr.nodes.insert(gr.nodes.index(mm), onnx.helper.make_node("MatMul", [x, pt_cache[p]], [y], name=y))
        gr.replace_uses(t2.output[0], y)
        rewritten += 1
        gr.reindex()
    if rewritten:
        _topo_sort(gr)
    return rewritten


def _is_projection_gemm(gr, mm):
    """Structure of the keypoint-projection GEMM made by project_points_direct, found without its name:
        X[..., 4] @ Transpose(P)[..., 4, 3]
    with P of shape [..., 3, 4] (P may be computed, e.g. a Slice of a constant). The 0.25 is only exact because the
    downstream depth Div cancels it, so this shape signature is the one thing the match relies on."""
    if mm.op_type != "MatMul" or mm.domain not in ("", "ai.onnx") or len(mm.input) != 2:
        return False
    rhs = gr.prod.get(mm.input[1])
    if rhs is None or rhs.op_type != "Transpose" or attr(rhs, "perm") != [0, 1, 3, 2] or not rhs.input[0]:
        return False
    ps = gr.shape(rhs.input[0])
    if not ps or len(ps) != 4 or list(ps[-2:]) != [3, 4]:
        return False
    xs = gr.shape(mm.input[0])
    if not xs or len(xs) != 4 or xs[-1] != 4:
        return False
    return True


def rescale_projection_gemms(gr):
    """Mul(x, 0.25) on the x input of every keypoint-projection GEMM (see _is_projection_gemm). The product (u*z, v*z, z)
    reaches 108555 > 65504, the FP16 maximum, and an FP16 build runs the GEMM and the following Slice reformat in FP16.
    2^-2 is exact and needs no compensation: the Div by the depth (also scaled) cancels it. Safe FP16 top-300
    277.25 -> 298.25 (std 299.00). A GEMM whose x input is already produced by the 0.25 Mul is left alone, so a second
    pass changes nothing."""
    scaled = 0
    for mm in [n for n in gr.nodes if _is_projection_gemm(gr, n)]:
        src = gr.prod.get(mm.input[0])
        if src is not None and src.op_type == "Mul" and any((i or "").startswith("resc_s") for i in src.input):
            continue
        if "resc_s" not in gr.init:
            gr.add_initializer("resc_s", np.array(0.25, np.float32))
        xs = mm.input[0] + "_scaled"
        # unique base: the GEMM name can repeat in the source (two GEMMs named alike), and ORT rejects duplicate node names
        gr.nodes.insert(gr.nodes.index(mm), helper.make_node("Mul", [mm.input[0], "resc_s"], [xs],
                                                             name=gr.unique(mm, "_resc_mul_x") + "_resc_mul_x"))
        mm.input[0] = xs
        scaled += 1
    if scaled:
        gr.reindex()
    return scaled


def drop_output_noops(gr):
    """Remove Identity / no-op Cast nodes whose output is a graph output (drop_identity and
    drop_noop_casts both skip output-bound nodes). The producer (or initializer) is renamed to
    the output name - the Case-B rename of eliminate_identity_reshape_flatten - so the external
    name is preserved. A Cast qualifies only under drop_noop_casts' own type proof (ONNX type
    inference on the current graph, or the value_info dtype pair). Guards: the input tensor
    must not itself be a graph output, must not be read inside a subgraph, and the rename
    target must not collide with another tensor."""
    removed = 0
    for _round in range(4):
        outs = {o.name for o in gr.g.output}
        sub = subgraph_refs(gr)
        inferred = None
        hit = False
        for n in [n for n in gr.nodes if n.op_type in ("Identity", "Cast")]:
            if not n.input or not n.input[0] or not n.output or n.output[0] not in outs:
                continue
            if n.domain not in ("", "ai.onnx"):
                continue
            t, y = n.input[0], n.output[0]
            if t == y or t in outs or t in sub:
                continue
            if n.op_type == "Cast":
                if attr(n, "to") is None or len(n.input) != 1:
                    continue
                if inferred is None:
                    inferred = _inferred_elem_types(gr)
                ok = inferred.get(t) == attr(n, "to")
                if not ok:
                    types = cast_types(gr, n)
                    ok = bool(types) and types[0] is not None and types[0] == types[1]
                if not ok:
                    continue
            prod = gr.prod.get(t)
            if prod is not None:
                if y in gr.prod or any(y in c.input for c in gr.cons.get(y, [])):
                    pass
                idx = list(prod.output).index(t)
                prod.output[idx] = y
                for c in gr.cons.get(t, []):
                    for i, inp in enumerate(c.input):
                        if inp == t:
                            c.input[i] = y
                for v in gr.g.value_info:
                    if v.name == t:
                        v.name = y
            elif any(i.name == t for i in gr.g.initializer):
                for init in gr.g.initializer:
                    if init.name == t:
                        init.name = y
                for c in gr.cons.get(t, []):
                    for i, inp in enumerate(c.input):
                        if inp == t:
                            c.input[i] = y
                for v in list(gr.g.input) + list(gr.g.value_info):
                    if v.name == t:
                        v.name = y
            elif any(v.name == t for v in gr.g.input):
                if gr.cons.get(y):
                    continue
                for o in gr.g.output:
                    if o.name == y:
                        o.name = t
            else:
                continue
            gr.nodes.remove(n)
            gr.reindex()
            removed += 1
            hit = True
            break
        if not hit:
            break
    return removed


def drop_identity(gr):
    """Remove Identity nodes (the exporter leaves e.g. /Cast_12../Cast_15 as FP16->FP16 Identity on the FPN features).
    TensorRT runs some of them as full copies (/Cast_12: 35 MB, 0.37 ms) in front of Concat_13."""
    outputs = _fold_protected(gr)  # graph outputs, subgraph reads, _pinned names (plugin inputs keep their tensor names)
    removed = 0
    for n in [n for n in gr.nodes if n.op_type == "Identity"]:
        if n.output[0] in outputs or not n.input or not n.input[0]:
            continue
        gr.replace_uses(n.output[0], n.input[0])
        gr.nodes.remove(n)
        removed += 1
    gr.reindex()
    return removed


def affine_before_transpose(gr):
    """FPN flatten: Conv [N,C,H,W] -> Reshape* -> Transpose(0,1,3,2) -> Mul(gamma[1,N,1,C]) -> Add(beta[1,N,1,C]).
    Apply the per-camera, per-channel affine on the conv output instead (gamma/beta reshaped to [N,C,1,1]) so it can
    fuse into the conv epilogue; the Transpose then feeds the Concat directly. Same elementwise ops, other layout."""
    moved = 0
    for t in [n for n in gr.nodes if n.op_type == "Transpose" and attr(n, "perm") == [0, 1, 3, 2]]:
        mul = gr.cons[t.output[0]]
        if len(mul) != 1 or mul[0].op_type != "Mul":
            continue
        mul = mul[0]
        add = gr.cons[mul.output[0]]
        if len(add) != 1 or add[0].op_type != "Add":
            continue
        add = add[0]
        gamma = mul.input[1] if mul.input[0] == t.output[0] else mul.input[0]
        beta = add.input[1] if add.input[0] == mul.output[0] else add.input[0]
        # Walk back through single-consumer Reshapes to the conv-shaped source.
        first, src = t, t.input[0]
        while src in gr.prod and gr.prod[src].op_type == "Reshape" and len(gr.cons[src]) == 1:
            first, src = gr.prod[src], gr.prod[src].input[0]
        xs, gs, bs = gr.shape(src), gr.shape(gamma), gr.shape(beta)
        if (not xs or len(xs) != 4 or not gs or gs != bs or len(gs) != 4 or gs[0] != 1 or gs[2] != 1
                or [gs[1], gs[3]] != xs[:2] or len(gr.cons[src]) != 1):
            continue
        base = t.name or t.output[0]
        shape = gr.add_initializer(base + "_affine_shape", np.array([xs[0], xs[1], 1, 1], dtype=np.int64))
        g4, b4, y1, y2 = (base + sfx for sfx in ("_gamma_nchw", "_beta_nchw", "_affine_mul", "_affine_add"))
        new = [onnx.helper.make_node("Reshape", [gamma, shape], [g4], name=g4),
               onnx.helper.make_node("Reshape", [beta, shape], [b4], name=b4),
               onnx.helper.make_node("Mul", [src, g4], [y1], name=y1),
               onnx.helper.make_node("Add", [y1, b4], [y2], name=y2)]
        first.input[0] = y2
        gr.replace_uses(add.output[0], t.output[0])
        gr.nodes.remove(mul)
        gr.nodes.remove(add)
        gr.nodes[gr.nodes.index(first):gr.nodes.index(first)] = new
        moved += 1
        gr.reindex()
    if moved:
        _topo_sort(gr)
    return moved




def _numel(shape):
    return int(np.prod(shape)) if shape else 0


def _dtype_through_layout(gr, t):
    """dtype of t, looking through layout ops for tensors that were added without value_info."""
    while gr.dtype(t) is None and t in gr.prod and gr.prod[t].op_type in LAYOUT_OPS:
        t = gr.prod[t].input[0]
    return gr.dtype(t)


def _shape_through_reshape(gr, t):
    """Shape of t, or the constant target shape of the Reshape producing it (tensors added without value_info)."""
    shape = gr.shape(t)
    n = gr.prod.get(t)
    if not shape and n is not None and n.op_type == "Reshape":
        target = gr.value(n.input[1])
        if target is not None and all(int(v) > 0 for v in target.ravel()):
            shape = [int(v) for v in target.ravel()]
    return shape




def expand_to_matmul(gr):
    """Expand of a broadcast run of size-1 axes, e.g. the map kps_generator z value [1,Q,20,1,1,1] -> [1,Q,20,5,3,1],
    becomes Reshape([prefix,1]) -> MatMul(x, ones[1,P]) -> Reshape(target). The DRIVE OS safety scope rejects Expand
    ("kps_generator/Expand failed safety scope validation") but accepts MatMul. Only the case the safety builder
    needs is handled: one contiguous broadcast run, followed only by size-1 axes; anything else is left unchanged."""
    try:
        inferred = _infer_shapes_light(gr.model)
    except Exception:  # annotated shapes that disagree with inference: no rewrite is safer than a wrong one
        return 0
    vi = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.input)}

    def shape_of(t):
        v = vi.get(t)
        if v is None or not v.type.tensor_type.HasField("shape"):
            return gr.shape(t)
        dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
        return dims if all(d > 0 for d in dims) else None

    def np_dtype(t):
        v = vi.get(t)
        et = v.type.tensor_type.elem_type if v is not None else 0
        return {onnx.TensorProto.FLOAT16: np.float16, onnx.TensorProto.FLOAT: np.float32}.get(et)

    done = 0
    for n in [n for n in gr.nodes if n.op_type == "Expand"]:
        x, tgt = n.input[0], gr.value(n.input[1])
        src, dt = shape_of(x), np_dtype(x)
        if src is None or tgt is None or dt is None:
            continue
        tgt = [int(v) for v in tgt.ravel()]
        if len(src) != len(tgt):
            continue
        bc = [i for i, (a, b) in enumerate(zip(src, tgt)) if a == 1 and b > 1]
        if (not bc or bc != list(range(bc[0], bc[-1] + 1)) or any(a != b for a, b in zip(src, tgt) if a != 1 and b != a)
                or any(d != 1 for d in src[bc[-1] + 1:]) or any(d != 1 for d in tgt[bc[-1] + 1:])):
            continue
        prefix, run = tgt[:bc[0]], int(np.prod([tgt[i] for i in bc]))
        base = n.name or n.output[0]
        flat, mm = base + "/flat", base + "/matmul"
        s_flat = gr.add_initializer(base + "/flat_shape", np.array(prefix + [1], dtype=np.int64))
        s_out = gr.add_initializer(base + "/out_shape", np.array(tgt, dtype=np.int64))
        ones = gr.add_initializer(base + "/ones", np.ones((1, run), dtype=dt))
        new = [helper.make_node("Reshape", [x, s_flat], [flat], name=base + "/flat_reshape"),
               helper.make_node("MatMul", [flat, ones], [mm], name=base + "/broadcast_matmul"),
               helper.make_node("Reshape", [mm, s_out], [n.output[0]], name=base + "/restore_reshape")]
        at = gr.nodes.index(n)
        gr.nodes[at:at + 1] = new
        done += 1
    if done:
        gr.reindex()
        _topo_sort(gr)
    return done




def _const_scalar(gr, t):
    v = gr.value(t)
    if v is None or v.size == 0 or not np.all(v == v.reshape(-1)[0]):
        return None
    return float(v.reshape(-1)[0])




def _qdq(gr, x, scale, base, axis=None):
    """Insert QuantizeLinear -> DequantizeLinear on tensor x (symmetric INT8, zero point 0); returns the DQ output.
    scale: per-tensor (stored with shape [1]: safety rejects 0-d tensors) or per-channel along `axis`."""
    scale = np.atleast_1d(np.asarray(scale, dtype=np.float32))
    sn = gr.add_initializer(base + "/scale", scale)
    zn = gr.add_initializer(base + "/zero_point", np.zeros(scale.shape, dtype=np.int8))
    kw = {} if axis is None else {"axis": axis}
    q, dq = base + "/q", base + "/dq"
    return [helper.make_node("QuantizeLinear", [x, sn, zn], [q], name=base + "/Q", **kw),
            helper.make_node("DequantizeLinear", [q, sn, zn], [dq], name=base + "/DQ", **kw)], dq


def qdq_convs(gr, amax, prefix):
    """Explicit INT8 for the Conv nodes named prefix*: activation Q/DQ with amax[input]/127 (per tensor) and INT8 weights
    with per-output-channel scale max|w|/127 behind a DequantizeLinear. TensorRT fuses Q/DQ into INT8 convs; every
    other layer keeps its FP16 precision."""
    done = 0
    for n in [n for n in gr.nodes if n.op_type == "Conv" and n.name.startswith(prefix)]:
        w = gr.value(n.input[1])
        if w is None or n.input[0] not in amax:
            continue
        base = n.name
        new, xdq = _qdq(gr, n.input[0], amax[n.input[0]] / 127.0, base + "/input")
        w = w.astype(np.float32)
        ws = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(1) / 127.0, 1e-8).astype(np.float32)
        wq = np.clip(np.round(w / ws.reshape([-1] + [1] * (w.ndim - 1))), -127, 127).astype(np.int8)
        wn = gr.add_initializer(base + "/weight_int8", wq)
        wsn = gr.add_initializer(base + "/weight_scale", ws)
        wzn = gr.add_initializer(base + "/weight_zero_point", np.zeros(ws.shape, dtype=np.int8))
        new.append(helper.make_node("DequantizeLinear", [wn, wsn, wzn], [base + "/weight_dq"], name=base + "/weight_DQ",
                                    axis=0))
        n.input[0], n.input[1] = xdq, base + "/weight_dq"
        gr.nodes[gr.nodes.index(n):gr.nodes.index(n)] = new
        done += 1
    gr.reindex()
    return done


def qdq_tensor(gr, t, amax, axis):
    """Fake-quantize tensor t (Q/DQ, per channel along axis) for every consumer."""
    users = list(gr.cons[t])
    if not users:
        return 0
    new, dq = _qdq(gr, t, np.asarray(amax, dtype=np.float32) / 127.0, t + "_int8", axis=axis)
    for u in users:
        for k, i in enumerate(u.input):
            if i == t:
                u.input[k] = dq
    at = min(gr.nodes.index(u) for u in users)
    gr.nodes[at:at] = new
    gr.reindex()
    return 1


_ACTIVATIONS = {"Relu", "Clip", "Sigmoid", "LeakyRelu", "HardSigmoid"}


def _fusion_root(gr, t):
    """The node TensorRT fuses into the producer of t: walk up through activations to the conv/pool/plugin."""
    n = gr.prod.get(t)
    while n is not None and n.op_type in _ACTIVATIONS and len(gr.cons[n.input[0]]) == 1:
        n = gr.prod.get(n.input[0])
    return n


def split_osa_concat(gr):
    """VoVNet OSA: y = Conv1x1(Concat(x, l0, l1, l2)) with l(i+1) = conv(l(i)). TensorRT writes a concat input in
    place only if it is not read by the producer of another input of the same concat ("consumed by producer of
    another input"), so x, l0 and l1 are each copied into the concat (0.84 ms apiece on [7,128,160,240]). Split the
    inputs into two groups without such pairs and the 1x1 conv along its input channels:
        Conv(Concat(x, l1), W[:, x|l1], b) + Conv(Concat(l0, l2), W[:, l0|l2])
    Same products, summed in another order; the Add fuses into the second conv."""
    done = 0
    for cat in [n for n in gr.nodes if n.op_type == "Concat"]:
        try:
            ins = list(cat.input)
            users = gr.cons[cat.output[0]]
            if attr(cat, "axis") not in (1, -3) or len(ins) < 3 or len(set(ins)) != len(ins) or len(users) != 1:
                raise PatternSkip("not a channel concat with one consumer")
            conv = users[0]
            w = gr.value(conv.input[1]) if conv.op_type == "Conv" and len(conv.input) > 1 else None
            if (w is None or w.ndim != 4 or w.shape[2:] != (1, 1) or (attr(conv, "group") or 1) != 1
                    or any(attr(conv, "pads") or []) or any(v != 1 for v in (attr(conv, "strides") or []))
                    or any(v != 1 for v in (attr(conv, "dilations") or []))):
                raise PatternSkip("consumer is not a plain 1x1 conv with constant weights")
            chans = []
            for t in ins:
                sh = gr.shape(t)
                if not sh or len(sh) != 4 or sh[1] <= 0:
                    raise PatternSkip("unknown channel count of %s" % t)
                chans.append(sh[1])
            if sum(chans) != w.shape[1]:
                raise PatternSkip("channels %s do not match the conv weight %s" % (chans, list(w.shape)))
            # Conflict graph: input i is read by the fused producer of input j.
            roots = [_fusion_root(gr, t) for t in ins]
            adj = {i: set() for i in range(len(ins))}
            for j, r in enumerate(roots):
                for i, t in enumerate(ins):
                    if i != j and r is not None and t in r.input:
                        adj[i].add(j)
                        adj[j].add(i)
            if not any(adj.values()):
                raise PatternSkip("no input conflicts (TensorRT already writes them in place)")
            color = {}
            for start in range(len(ins)):
                if start in color:
                    continue
                color[start] = 0
                stack = [start]
                while stack:
                    i = stack.pop()
                    for j in adj[i]:
                        if j not in color:
                            color[j] = 1 - color[i]
                            stack.append(j)
                        elif color[j] == color[i]:
                            raise PatternSkip("conflicts are not two-colourable")
            offs = np.cumsum([0] + chans)
            base = cat.name or cat.output[0]
            new, parts = [], []
            for grp in (0, 1):
                idx = [i for i in range(len(ins)) if color[i] == grp]
                if not idx:
                    raise PatternSkip("one group is empty")
                wg = np.concatenate([w[:, offs[i]:offs[i + 1]] for i in idx], axis=1)
                if len(idx) == 1:
                    src = ins[idx[0]]
                else:
                    src = "%s/osa_split_cat%d" % (base, grp)
                    new.append(helper.make_node("Concat", [ins[i] for i in idx], [src], name=src, axis=1))
                y = "%s/osa_split_conv%d" % (base, grp)
                conv_in = [src, gr.add_initializer(y + "/W", wg.astype(w.dtype))]
                if grp == 0 and len(conv.input) > 2 and conv.input[2]:
                    conv_in.append(conv.input[2])
                node = helper.make_node("Conv", conv_in, [y], name=y)
                node.attribute.extend(a for a in conv.attribute)
                new.append(node)
                parts.append(y)
            new.append(helper.make_node("Add", parts, [conv.output[0]], name=base + "/osa_split_add"))
            at = gr.nodes.index(cat)
            gr.nodes.remove(conv)
            gr.nodes[at:at + 1] = new
            gr.reindex()
            done += 1
        except PatternSkip as e:
            if len(cat.input) >= 3 and attr(cat, "axis") in (1, -3):
                print("split-osa-concat: skipped %s: %s" % (cat.name, e))
    if done:
        _topo_sort(gr)
    return done


CSE_OPS = {"Slice", "Reshape", "Squeeze", "Unsqueeze", "Transpose", "Constant", "Cast", "Shape", "ConstantOfShape",
           "Expand", "Gather", "Identity"}
GCSE_OPS = {"ScatterElements", "Add", "Mul", "Sub", "MatMul", "Concat", "Relu", "MaxPool", "AveragePool", "Equal", "Where",
            "BatchNormalization", "Max", "Reciprocal", "Conv",   # Conv: same inputs (incl. weight/bias names) and attrs only
            # pure deterministic ops added 2026-12-14 (batch 9 idx 31: five identical NonZero/Mod pairs were left unmerged)
            "Greater", "Less", "Not", "And", "Or", "Div", "Sqrt", "Sigmoid", "NonZero", "Mod"}
CSE_MAX_INIT_BYTES = 1 << 20

def _pinned(gr):
    """Tensors whose producer wiring must not be changed by CSE or nop elimination.
    No op type pins its inputs in this build."""
    return set()


def _chase(canon, x):
    seen = set()
    while x in canon and x not in seen:
        seen.add(x)
        x = canon[x]
    return x


def _qdq_consumer_names(gr):
    """Names of every tensor read by at least one FOLD_DENY (Q/DQ-family) node, in the main graph and recursively in
    all subgraph bodies."""
    names = set()

    def scan(nodes):
        for n in nodes:
            if n.op_type in FOLD_DENY:
                names.update(n.input)
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    scan(a.g.node)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        scan(sub.node)

    scan(gr.nodes)
    return names


def _qdq_small_init_names(gr):
    """Initializer names that are consumed by at least one FOLD_DENY (Q/DQ-family) node and are <= B2X_QDQ_EXEMPT_BYTES
    logical bytes. Single home of the exemption predicate shared by _cse and initdedup. Size here is
    gr.tensor_bytes(t) (what _cse uses); initdedup applies the same threshold itself with _b2x_nbytes, which can
    also size an unread external tensor without loading it (gr.tensor_bytes may differ for those)."""
    consumed = _qdq_consumer_names(gr)
    return {t.name for t in gr.g.initializer
            if t.name in consumed and gr.tensor_bytes(t) <= B2X_QDQ_EXEMPT_BYTES}


def _cse(gr, ops):
    """One in-order pass of content-addressed CSE over the op types in ops: key = (op_type, domain, input names,
    sorted serialized attributes), first occurrence in node order is kept, consumers of duplicates are rewired. Tensor
    operands must be the same tensor or initializers with identical content (initializers under 1 MiB are deduplicated
    by content). Nodes that produce graph outputs, pinned inputs (_pinned) or have several outputs are never
    merged. Q/DQ-family small tensors (see _qdq_small_init_names) are excluded from initializer canonicalisation
    because sharing them slows ORT CPU quantized kernels (measured). Returns Counter(op_type) of removed nodes."""
    sub = subgraph_refs(gr)
    qdq_exempt = _qdq_small_init_names(gr)
    outputs = {o.name for o in gr.g.output} | _pinned(gr) | sub
    live = {i for n in gr.nodes for i in n.input} | outputs
    canon, init_by_key = {}, {}
    for t in gr.g.initializer:
        if t.name not in live or t.name in sub or gr.tensor_bytes(t) > CSE_MAX_INIT_BYTES:
            continue
        if t.name in qdq_exempt:
            continue
        arr = gr.tensor_array(t)
        if arr is None:
            continue
        key = (t.data_type, tuple(t.dims), hashlib.sha1(arr.tobytes()).hexdigest())
        if key in init_by_key:
            if init_by_key[key] != t.name:
                canon[t.name] = init_by_key[key]
        else:
            init_by_key[key] = t.name
    seen, keep, removed = {}, [], collections.Counter()
    for n in gr.nodes:
        for k, x in enumerate(n.input):
            if x in canon:
                n.input[k] = canon[x]
        if n.op_type in ops and len(n.output) == 1 and n.output[0] not in outputs:
            attrs = tuple(sorted(a.SerializeToString(deterministic=True) for a in n.attribute))
            key = (n.op_type, n.domain, tuple(n.input), attrs)
            if key in seen and seen[key] != n.output[0]:
                canon[n.output[0]] = seen[key]
                removed[n.op_type] += 1
                continue
            seen.setdefault(key, n.output[0])
        keep.append(n)
    for n in keep:
        for k, x in enumerate(n.input):
            n.input[k] = _chase(canon, x)
    gr.nodes = keep
    gr.reindex()
    return removed


def _cse_fixed_point(gr, ops):
    total = collections.Counter()
    while True:
        removed = _cse(gr, ops)
        if not removed:
            return total
        total += removed


def cse_layout(gr):
    """CSE of pure layout ops (CSE_OPS) to a fixed point. Returns Counter(op_type) of removed nodes."""
    return _cse_fixed_point(gr, CSE_OPS)


def cse_generic(gr):
    """CSE over the closed allowlist GCSE_OPS plus the layout ops (CSE_OPS), to a fixed point: a compute merge makes the
    layout ops that consume the merged tensors identical, and those merges in turn expose further compute duplicates.
    Ops outside both sets are never merged."""
    return _cse_fixed_point(gr, GCSE_OPS | CSE_OPS)






def _slice_selects_all(gr, n, shape):
    """True when the Slice n provably keeps the full extent of every axis of an input with the static shape."""
    if shape is None:
        return False
    if any(a.name == "starts" for a in n.attribute):
        starts, ends = attr(n, "starts"), attr(n, "ends")
        axes, steps = attr(n, "axes"), None
    else:
        vals = []
        for k in range(1, 5):
            if k < len(n.input) and n.input[k]:
                v = gr.value(n.input[k])
                if v is None:
                    return False
                vals.append([int(x) for x in np.asarray(v).reshape(-1)])
            else:
                vals.append(None)
        starts, ends, axes, steps = (vals + [None] * 4)[:4]
    if starts is None or ends is None or len(starts) != len(ends):
        return False
    rank = len(shape)
    axes = list(range(len(starts))) if axes is None else [a + rank if a < 0 else a for a in axes]
    steps = [1] * len(starts) if steps is None else steps
    if len(axes) != len(starts) or len(steps) != len(starts) or len(set(axes)) != len(axes):
        return False
    for ax, s, e, st in zip(axes, starts, ends, steps):
        if not 0 <= ax < rank or st != 1:
            return False
        dim = shape[ax]
        s = min(max(s + dim if s < 0 else s, 0), dim)
        e = min(max(e + dim if e < 0 else e, 0), dim)
        if s != 0 or e != dim:
            return False
    return True


def eliminate_nops(gr):
    """Bypass Reshape nodes whose input and output shapes are provably identical and Slice nodes that provably select
    the full extent on every axis (consumers are rewired to the node's input). Shapes must be fully static, from the
    graph's own annotations or ONNX shape inference; anything unproven is left. Graph-output and pinned-input
    producers are never removed. Returns Counter(op_type) of removed nodes."""
    del gr.g.node[:]
    gr.g.node.extend(gr.nodes)
    shapes = _static_shapes(gr.model)
    outputs = {o.name for o in gr.g.output} | _pinned(gr) | subgraph_refs(gr)
    canon, keep, removed = {}, [], collections.Counter()
    for n in gr.nodes:
        for k, x in enumerate(n.input):
            if x in canon:
                n.input[k] = canon[x]
        if n.op_type in ("Reshape", "Slice") and not n.domain and len(n.output) == 1 and n.output[0] not in outputs \
                and n.input[0] and n.input[0] in shapes and shapes.get(n.output[0]) == shapes[n.input[0]]:
            if (n.op_type == "Reshape" or _slice_selects_all(gr, n, shapes[n.input[0]])) and n.output[0] != n.input[0]:
                canon[n.output[0]] = n.input[0]
                removed[n.op_type] += 1
                continue
        keep.append(n)
    for n in keep:
        for k, x in enumerate(n.input):
            n.input[k] = _chase(canon, x)
    gr.nodes = keep
    gr.reindex()
    return removed


def _fold_protected(gr):
    """Tensors the collapse/fold passes never remove or rename: graph outputs, names read inside subgraphs and
    Pinned inputs."""
    return {o.name for o in gr.g.output} | subgraph_refs(gr) | _pinned(gr)


def _drop_node_from_index(gr, n):
    """Keep gr.cons/gr.prod consistent after node n (a single-consumer producer already absorbed by its consumer) is
    removed."""
    gr.nodes.remove(n)
    for o in n.output:
        gr.prod.pop(o, None)
        gr.cons.pop(o, None)


def collapse_unsqueeze_chains(gr):
    """Unsqueeze(Unsqueeze(x, a1), a2) with constant axes -> one Unsqueeze(x, a) (default on; --no-collapse-unsqueeze turns
    it off). Unsqueeze moves no data, so the composition needs only the input rank and the constant axes, not static
    dims (collapse-layout-chains needs static shapes and skips these). The final axes are found by simulating the two
    Unsqueezes on an array whose input dims are all 2 (inserted axes are the size-1 ones). The inner node must have one
    consumer and is not a graph output, subgraph read or _pinned. Opset >= 13 (axes as input). Returns the sites."""
    protected = _fold_protected(gr)
    dims = _onnx_dims(gr)  # ranks from ONNX inference: intermediate tensors often have no value_info
    sites, drop = [], set()
    for u2 in list(gr.nodes):
        if u2.op_type != "Unsqueeze" or u2.domain not in ("", "ai.onnx") or len(u2.input) not in (1, 2) or not u2.input[0]:
            continue
        u1 = gr.prod.get(u2.input[0])
        if u1 is None or u1.op_type != "Unsqueeze" or u1.domain not in ("", "ai.onnx") or len(u1.input) != len(u2.input) \
                or u1 is u2 or id(u1) in drop or u2.input[0] in protected or len(gr.cons.get(u2.input[0], [])) != 1:
            continue
        if len(u2.input) == 2:
            a1 = gr.value(u1.input[1]); a2 = gr.value(u2.input[1])
        else:
            a1 = attr(u1, "axes"); a2 = attr(u2, "axes")
        if a1 is None or a2 is None:
            continue
        r0 = len(dims.get(u1.input[0]) or gr.shape(u1.input[0]) or [])
        a1 = [int(v) for v in np.asarray(a1).reshape(-1)]
        a2 = [int(v) for v in np.asarray(a2).reshape(-1)]
        if not r0:
            # Rank unknown (shape inference cannot rank the input, e.g. a
            # Gather on dynamic indices). For non-negative axes the merged
            # axes are a pure function of (a1, a2) -- inserted positions are
            # absolute -- so simulate on the smallest rank the graph's own
            # validity guarantees: r0 >= max(a1)+1 and r0+len(a1) > max(a2).
            if any(v < 0 for v in a1) or any(v < 0 for v in a2):
                continue
            r0 = max(max(a1) + 1, max(a2) - len(a1) + 1, 1)
        r1 = r0 + len(a1)
        r = r1 + len(a2)
        a1 = [v + r1 if v < 0 else v for v in a1]
        a2 = [v + r if v < 0 else v for v in a2]
        if len(set(a1)) != len(a1) or len(set(a2)) != len(a2) or any(not 0 <= v < r1 for v in a1) \
                or any(not 0 <= v < r for v in a2):
            continue
        # simulate: input dims are 2, so the size-1 dims of the result are exactly the inserted axes
        sim = np.zeros([2] * r0)
        sim = np.expand_dims(sim, sorted(a1))
        sim = np.expand_dims(sim, sorted(a2))
        final = [i for i, d in enumerate(sim.shape) if d == 1]
        if len(final) != len(a1) + len(a2) or sim.ndim != r:
            continue
        u2.input[0] = u1.input[0]
        if len(u2.input) == 2:
            base = gr.unique(u2, "_unsq_axes")
            u2.input[1] = gr.add_initializer(base + "_unsq_axes", np.array(final, dtype=np.int64))
        else:
            keep = [a for a in u2.attribute if a.name != "axes"]
            del u2.attribute[:]
            u2.attribute.extend(keep)
            u2.attribute.append(helper.make_attribute("axes", final))
        gr.cons[u1.output[0]] = []
        gr.prod.pop(u1.output[0], None)
        drop.add(id(u1))
        sites.append("%s <- %s: axes %s" % (_node_label(u2), _node_label(u1), final))
    if drop:
        gr.nodes = [n for n in gr.nodes if id(n) not in drop]
        gr.reindex()
    return sites


def collapse_reshapes(gr):
    """Reshape(Reshape(x, s1), s2) -> Reshape(x, s2). Only when the first Reshape's output has this one consumer and is
    neither a graph output nor read inside a subgraph, and s2 is a constant (initializer or Constant) that stays valid
    against x: a 0 entry copies the *intermediate's* dimension, so a 0 is refused unless allowzero=1 (then 0 is literal);
    -1 is resolved from the element count, which both Reshapes share. The second Reshape keeps its output name. Returns
    the list of site descriptions (second node name <- first node name)."""
    protected = _fold_protected(gr)
    sites = []
    for n2 in list(gr.nodes):
        if n2.op_type != "Reshape" or n2.domain or len(n2.input) != 2 or len(n2.output) != 1:
            continue
        mid = n2.input[0]
        n1 = gr.prod.get(mid)
        if n1 is None or n1.op_type != "Reshape" or n1.domain or len(n1.input) != 2 or n1 is n2:
            continue
        if mid in protected or len(gr.cons[mid]) != 1 or n2.input[1] == mid or n1.input[0] == n2.output[0]:
            continue
        shape = gr.value(n2.input[1])
        if shape is None or shape.dtype != np.int64 or shape.ndim != 1:
            continue
        if not attr(n2, "allowzero") and (shape == 0).any():
            continue
        sites.append("%s <- %s" % (n2.name or n2.output[0], n1.name or n1.output[0]))
        n2.input[0] = n1.input[0]
        gr.cons[n1.input[0]] = [n2 if c is n1 else c for c in gr.cons[n1.input[0]]]
        _drop_node_from_index(gr, n1)
    gr.reindex()
    return sites


def _static_rank(gr, t):
    if t in gr.init:
        return len(gr.init[t].dims)
    v = gr.vi.get(t)
    if v is not None and v.type.tensor_type.HasField("shape"):
        return len(v.type.tensor_type.shape.dim)
    return None


def collapse_transposes(gr):
    """Transpose(Transpose(x, p1), p2) -> Transpose(x, perm) with perm[i] = p1[p2[i]], or, when perm is the identity, both
    are removed (consumers of the second are renamed onto x; a graph-output/subgraph-read/pinned second output keeps its
    name through an Identity node instead). Only when the first Transpose's output has this one consumer and is not a
    graph output. A missing perm is the reversed axis order and needs a known rank (from the other perm or the shape
    info), else the site is skipped. Returns the list of site descriptions."""
    protected = _fold_protected(gr)
    graph_out = {o.name for o in gr.g.output} | subgraph_refs(gr)
    pinned = _pinned(gr)
    sites = []

    def perm_of(n, rank):
        p = attr(n, "perm")
        if p is not None:
            return [int(i) for i in p]
        return None if rank is None else list(range(rank - 1, -1, -1))

    for n2 in list(gr.nodes):
        if n2.op_type != "Transpose" or n2.domain or len(n2.input) != 1 or len(n2.output) != 1:
            continue
        mid = n2.input[0]
        n1 = gr.prod.get(mid)
        if n1 is None or n1.op_type != "Transpose" or n1.domain or len(n1.input) != 1 or n1 is n2:
            continue
        if mid in protected or len(gr.cons[mid]) != 1:
            continue
        rank = next((len(a) for a in (attr(n1, "perm"), attr(n2, "perm")) if a is not None), None)
        if rank is None:
            rank = next((r for r in (_static_rank(gr, t) for t in (n1.input[0], mid, n2.output[0])) if r is not None), None)
        p1, p2 = perm_of(n1, rank), perm_of(n2, rank)
        if p1 is None or p2 is None or len(p1) != len(p2) or sorted(p1) != list(range(len(p1))) \
                or sorted(p2) != list(range(len(p2))):
            continue
        perm = [p1[i] for i in p2]
        x, out = n1.input[0], n2.output[0]
        label = "%s <- %s" % (n2.name or out, n1.name or mid)
        if perm == list(range(len(perm))):
            if out in pinned:
                continue
            if out in graph_out:
                ident = helper.make_node("Identity", [x], [out], name=gr.unique(n2, "_collapsed_identity") + "_collapsed_identity")
                gr.nodes[gr.nodes.index(n2)] = ident
                gr.nodes.remove(n1)
                sites.append(label + " (identity, kept output via Identity)")
                gr.reindex()
                continue
            gr.replace_uses(out, x)
            gr.cons[x] = [c for c in gr.cons[x] if c is not n1] + gr.cons.pop(out, [])
            gr.cons.pop(mid, None)
            gr.nodes.remove(n1)
            gr.nodes.remove(n2)
            gr.prod.pop(mid, None)
            gr.prod.pop(out, None)
            sites.append(label + " (identity, removed)")
            continue
        for a in list(n2.attribute):
            if a.name == "perm":
                n2.attribute.remove(a)
        n2.attribute.append(helper.make_attribute("perm", perm))
        n2.input[0] = x
        gr.cons[x] = [n2 if c is n1 else c for c in gr.cons[x]]
        _drop_node_from_index(gr, n1)
        sites.append(label)
    gr.reindex()
    return sites


def fold_conv_add(gr):
    """Conv + constant Add -> Conv with the constant folded into the bias. The Conv output must be consumed by exactly
    one Add and be neither a graph output nor read in a subgraph; the Add's other input must be a constant (initializer or
    Constant) of the conv weight's dtype (FLOAT or FLOAT16) that, left-padded with ones to the 4-D output rank, is 1
    everywhere except the channel axis (1 or C); the weight must be a 4-D constant and any existing bias constant too.
    The new bias is old + constant (FP16: summed in FP32, rounded once). The Add's output name is kept, the Add is
    removed. Returns the list of site descriptions (conv name -> add name)."""
    protected = _fold_protected(gr)
    pinned = _pinned(gr)
    sites = []
    for conv in list(gr.nodes):
        if conv.op_type != "Conv" or conv.domain or len(conv.output) != 1 or conv.output[0] in protected:
            continue
        cons = gr.cons[conv.output[0]]
        if len(cons) != 1 or cons[0].op_type != "Add" or cons[0].domain or len(cons[0].input) != 2:
            continue
        add = cons[0]
        if add.input[0] == add.input[1] or add.output[0] in pinned:
            continue
        other = add.input[1] if add.input[0] == conv.output[0] else add.input[0]
        c = gr.value(other)
        w = gr.value(conv.input[1])
        if c is None or w is None or other in protected or w.ndim != 4 or c.dtype != w.dtype \
                or w.dtype not in (np.float16, np.float32):
            continue
        has_bias = len(conv.input) > 2 and conv.input[2]
        b = gr.value(conv.input[2]) if has_bias else np.zeros(w.shape[0], w.dtype)
        oc = w.shape[0]
        if b is None or b.shape != (oc,) or b.dtype != w.dtype or c.ndim > 4:
            continue
        if c.ndim == 1 and c.size == oc and _legacy_broadcast_ok(add):
            c = c.reshape((oc,) + (1,) * (w.ndim - 2))
        cs = (1,) * (4 - c.ndim) + tuple(c.shape)
        if cs[0] != 1 or cs[2] != 1 or cs[3] != 1 or cs[1] not in (1, oc):
            continue
        new_b = (b.astype(np.float32) + np.broadcast_to(c.reshape(cs[1]), (oc,)).astype(np.float32)).astype(w.dtype)
        base = gr.unique(conv, "_addfold_b")
        name = gr.add_initializer(base + "_addfold_b", new_b)
        if has_bias:
            conv.input[2] = name
        else:
            conv.input.append(name)
        gr.cons[conv.output[0]] = []
        conv.output[0] = add.output[0]
        gr.prod[add.output[0]] = conv
        gr.nodes.remove(add)
        sites.append("%s -> %s" % (conv.name or conv.output[0], add.name or add.output[0]))
    gr.reindex()
    return sites


def _layout_opset(gr):
    return next((i.version for i in gr.model.opset_import if i.domain in ("", "ai.onnx")), None)


def _layout_shapes(gr):
    """Fully static shapes for the layout passes (see _static_shapes); {} when shape inference fails."""
    del gr.g.node[:]
    gr.g.node.extend(gr.nodes)
    try:
        return _static_shapes(gr.model)
    except Exception:
        return {}


def transpose_to_reshape(gr):
    """Transpose -> Reshape(x, int64 constant of the permuted static shape) when the input shape is fully static (every
    dim > 0) and the dims other than 1 keep their relative order under perm: that Transpose moves no data. A missing
    perm is the reversed axis order. The node's output name is kept and each site gets its own shape initializer. Skipped
    when the output is read inside a subgraph, is _pinned (pinned) or has a consumer in a non-standard
    domain (a plugin). Returns the list of site descriptions."""
    if (_layout_opset(gr) or 0) < 5 or not any(n.op_type == "Transpose" for n in gr.nodes):
        return []
    gr.reindex()
    shapes = _layout_shapes(gr)
    protected = subgraph_refs(gr) | _pinned(gr)
    sites = []
    for k, n in enumerate(list(gr.nodes)):
        if n.op_type != "Transpose" or n.domain or len(n.input) != 1 or len(n.output) != 1 or not n.input[0]:
            continue
        x, out = n.input[0], n.output[0]
        s = shapes.get(x)
        if s is None or any(d <= 0 for d in s) or out in protected:
            continue
        if any(c.domain not in ("", "ai.onnx") for c in gr.cons.get(out, ())):
            continue
        perm = attr(n, "perm")
        perm = list(range(len(s) - 1, -1, -1)) if perm is None else [int(p) for p in perm]
        if sorted(perm) != list(range(len(s))):
            continue
        kept = [p for p in perm if s[p] != 1]
        if kept != sorted(kept):
            continue
        new_shape = [s[p] for p in perm]
        if shapes.get(out, new_shape) != new_shape:
            continue
        base = gr.unique(n, "_to_reshape_shape")
        shape_name = gr.add_initializer(base + "_to_reshape_shape", np.array(new_shape, dtype=np.int64))
        gr.nodes[k] = helper.make_node("Reshape", [x, shape_name], [out], name=n.name)
        sites.append("%s: %s -> %s perm %s" % (n.name or out, s, new_shape, perm))
    gr.reindex()
    return sites


_LAYOUT_CHAIN_OPS = ("Reshape", "Squeeze", "Unsqueeze", "Flatten")


def _layout_chain_node_ok(gr, n, opset):
    """A node the chain pass understands: standard-domain Reshape/Squeeze/Unsqueeze/Flatten with one output; the axes of
    Squeeze/Unsqueeze are an attribute or (opset >= 13) a constant second input."""
    if n.op_type not in _LAYOUT_CHAIN_OPS or n.domain or len(n.output) != 1 or not n.input or not n.input[0]:
        return False
    if n.op_type == "Reshape":
        return len(n.input) == 2 and bool(n.input[1])
    if n.op_type == "Flatten":
        return len(n.input) == 1
    if len(n.input) == 2 and n.input[1]:
        return opset >= 13 and not any(a.name == "axes" for a in n.attribute) and gr.value(n.input[1]) is not None
    if len(n.input) != 1:
        return False
    return n.op_type == "Squeeze" or attr(n, "axes") is not None


def collapse_layout_chains(gr):
    """A chain of >= 2 Reshape/Squeeze/Unsqueeze/Flatten nodes becomes one Reshape(x_in, int64 constant = the static
    output shape; explicit dims, no 0, no -1) when every intermediate output has exactly one consumer (the next link,
    reading it as its data input) and is not a graph output, read inside a subgraph or _pinned, and both the chain input
    and the chain output have fully static shapes (graph annotations plus shape inference, see _static_shapes) with the
    same element count. These ops only reinterpret the row-major buffer, so the result is bit-exact. The last node's
    output name is kept; the other nodes are removed; each site gets its own shape initializer. When input and output
    shapes are equal the whole chain is dropped and its consumers read the chain input, unless the output is a graph
    output, read inside a subgraph or _pinned (then one Reshape stays). A node the pass does not understand (Squeeze/
    Unsqueeze axes that are not constant, a missing Unsqueeze axes) ends the chain. Returns the list of site descriptions."""
    opset = _layout_opset(gr) or 0
    if opset < 5:
        return []
    gr.reindex()
    ok = {id(n): _layout_chain_node_ok(gr, n, opset) for n in gr.nodes}
    protected = _fold_protected(gr)
    nxt, has_prev = {}, set()
    for p in gr.nodes:
        o = p.output[0] if p.output else None
        if not ok[id(p)] or o in protected:
            continue
        cs = gr.cons.get(o, [])
        if len(cs) == 1 and cs[0] is not p and ok.get(id(cs[0])) and cs[0].input[0] == o:
            nxt[id(p)] = cs[0]
            has_prev.add(id(cs[0]))
    chains = []
    for p in gr.nodes:
        if not ok[id(p)] or id(p) not in nxt or id(p) in has_prev:
            continue
        chain = [p]
        while id(chain[-1]) in nxt:
            chain.append(nxt[id(chain[-1])])
        chains.append(chain)
    if not chains:
        return []
    shapes = _layout_shapes(gr)
    sites, drop, replace = [], set(), {}
    for chain in chains:
        first, last = chain[0], chain[-1]
        sx, so = shapes.get(first.input[0]), shapes.get(last.output[0])
        if sx is None or so is None or int(np.prod(sx, dtype=np.int64)) != int(np.prod(so, dtype=np.int64)):
            continue
        out = last.output[0]
        label = "%s <- %s [%s] %s -> %s" % (last.name or out, ">".join(n.name or n.output[0] for n in chain[:-1]),
                                            ">".join(n.op_type for n in chain), sx, so)
        drop.update(id(n) for n in chain)
        if sx == so and out not in protected and first.input[0] != out:
            gr.replace_uses(out, first.input[0])
            sites.append(label + " (identity, chain removed)")
            continue
        base = gr.unique(last, "_chain_shape")
        shape_name = gr.add_initializer(base + "_chain_shape", np.array(so, dtype=np.int64))
        replace[id(last)] = helper.make_node("Reshape", [first.input[0], shape_name], [out], name=last.name)
        sites.append(label)
    gr.nodes = [replace.get(id(n), n) for n in gr.nodes if id(n) not in drop or id(n) in replace]
    gr.reindex()
    return sites


_NOP_DTYPES = (np.float16, np.float32, np.float64, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
               np.uint32, np.uint64)
_NOP_MAX_ELEMS = 1 << 24


def _bypass_nodes(gr, canon, drop):
    """Remove the nodes in `drop` (a set of id(node)) and rewire every reader of a key of `canon` to its value
    (chains of keys are followed). The callers only put in unprotected outputs."""
    if not drop:
        return
    for n in gr.nodes:
        for k, x in enumerate(n.input):
            if x in canon:
                n.input[k] = _chase(canon, x)
    gr.nodes = [n for n in gr.nodes if id(n) not in drop]
    gr.reindex()


def _node_label(n):
    return n.name or (n.output[0] if n.output else n.op_type)


def _const_zero(gr, t):
    """The constant array of tensor t when it is a non-empty, all-zero float/int constant of at most _NOP_MAX_ELEMS elements."""
    if not t:
        return None
    v = gr.value(t)
    if v is None or v.dtype.type not in _NOP_DTYPES or not 0 < v.size <= _NOP_MAX_ELEMS or bool(np.any(v != 0)):
        return None
    return v


def add_sub_zero(gr):
    """Add(x, zeros) / Add(zeros, x) / Sub(x, zeros) with an all-zero constant (initializer or Constant node, float or
    integer) and a non-constant other operand x: the node is removed and its consumers read x. Only when broadcast(zeros,
    x) == x in shape is proven: the constant's rank must be <= x's and every constant dim 1 or equal to the known x dim
    (x's shape from the graph annotations plus ONNX shape inference); when x's rank is unknown only a scalar constant
    qualifies. Sub(zeros, x) is a negation and is left. Skipped when the output is a graph output, read inside a subgraph
    or _pinned. Bit-exact except for the sign of a zero: x + (+0.0) turns x = -0.0 into +0.0, which the rewrite keeps as
    -0.0. Returns the list of site descriptions."""
    protected = _fold_protected(gr)
    cand = []
    for n in gr.nodes:
        if n.op_type not in ("Add", "Sub") or n.domain or len(n.input) != 2 or len(n.output) != 1 or not n.output[0] \
                or n.output[0] in protected or n.input[0] == n.input[1] or not all(n.input):
            continue
        for sl in ((1,) if n.op_type == "Sub" else (0, 1)):
            z, x = n.input[sl], n.input[1 - sl]
            if x != n.output[0] and gr.value(x) is None and _const_zero(gr, z) is not None:
                cand.append((n, z, x))
                break
    if not cand:
        return []
    shapes = _arith_shapes(gr)
    canon, drop, sites = {}, set(), []
    for n, z, x in cand:
        if not _arith_bcast_ok(list(gr.value(z).shape), shapes.get(x)):
            continue
        canon[n.output[0]] = x
        drop.add(id(n))
        sites.append("%s: %s(%s, zeros %s)" % (_node_label(n), n.op_type, x, list(gr.value(z).shape)))
    _bypass_nodes(gr, canon, drop)
    return sites


TRANSPOSE_SANDWICH_OPS = frozenset({"Add", "Sub", "Mul", "Div", "Max", "Min", "Relu", "Sigmoid", "Tanh", "Neg", "Abs",
                                    "Clip", "Erf", "Sqrt", "Exp", "Log"})
















def fold_static_gather(gr):
    """Gather(Shape(x), indices) with constant indices where every selected dim of x is a static int (from
    _symbolic_shapes) -> the int64 constant itself. Dynamic dims (batch) are never folded, so a chain that needs them keeps
    its Shape. Shape start/end attributes and a scalar or 1-D index are handled; axis must be 0. Skipped when the output is
    protected (graph output, subgraph read, _pinned). Bit-exact for every batch size. Returns sites."""
    sym = _merged_shapes(gr)  # ORT symbolic inference, ONNX inference as a fallback
    if not sym:
        return []
    protected = _fold_protected(gr)
    tainted = _plugin_tainted(gr)  # plugin / unknown-op outputs: their shapes are not known to ONNX Runtime either
    declared = _declared_static_names(gr)  # declared in full, or consumer-proven: a graph contract, foldable
    drop, sites = set(), []
    for n in list(gr.nodes):
        if n.op_type != "Gather" or n.domain not in ("", "ai.onnx") or len(n.input) != 2 or len(n.output) != 1 \
                or n.output[0] in protected or attr(n, "axis") not in (None, 0):
            continue
        d = gr.prod.get(n.input[0])
        if d is None or d.op_type != "Shape" or d.domain not in ("", "ai.onnx") or len(d.input) != 1:
            continue
        dims = sym.get(d.input[0])
        idx = gr.value(n.input[1])
        if dims is None or idx is None or (d.input[0] in tainted and d.input[0] not in declared and d.input[0] not in _contract_bound(gr)):
            continue
        rank = len(dims)
        start, end = attr(d, "start"), attr(d, "end")
        start = 0 if start is None else min(max(start + rank if start < 0 else start, 0), rank)
        end = rank if end is None else min(max(end + rank if end < 0 else end, 0), rank)
        sel = dims[start:end]
        idx_arr = np.asarray(idx)
        flat = idx_arr.reshape(-1)
        if not sel or idx_arr.dtype.kind not in "iu":
            continue
        pos = [int(i) + len(sel) if int(i) < 0 else int(i) for i in flat]
        if any(not (0 <= p < len(sel)) for p in pos):
            continue
        if not all(isinstance(sel[p], int) for p in pos):  # only the selected dims have to be static
            continue
        vals = [sel[p] for p in pos]
        gr.add_initializer(n.output[0], np.asarray(vals, dtype=np.int64).reshape(idx_arr.shape))
        drop.add(id(n))
        sites.append("%s: Gather(Shape(%s)) -> %s" % (_node_label(n), d.input[0], vals))
    # Shape(x) whose dims are all static ints: the whole shape vector is a constant (feeds Expand / Slice downstream)
    for n in list(gr.nodes):
        if n.op_type != "Shape" or n.domain not in ("", "ai.onnx") or len(n.input) != 1 or len(n.output) != 1 \
                or n.output[0] in protected or id(n) in drop or (n.input[0] in tainted and n.input[0] not in declared and n.input[0] not in _contract_bound(gr)):
            continue
        dims = sym.get(n.input[0])
        if not dims or not all(isinstance(x, int) for x in dims):
            continue
        rank = len(dims)
        start, end = attr(n, "start"), attr(n, "end")
        start = 0 if start is None else min(max(start + rank if start < 0 else start, 0), rank)
        end = rank if end is None else min(max(end + rank if end < 0 else end, 0), rank)
        vec = dims[start:end]
        if not vec:
            continue
        gr.add_initializer(n.output[0], np.asarray(vec, dtype=np.int64))
        drop.add(id(n))
        sites.append("%s: Shape(%s) -> %s" % (_node_label(n), n.input[0], vec))
    # Slice(Shape(x), starts, ends[, axes, steps]) with constant arguments: the attention head dim in
    # Cast(Slice(Shape)) -> Sqrt chains (res_lane_anchor: 6 Sqrt nodes ORT removes)
    for n in list(gr.nodes):
        if n.op_type != "Slice" or n.domain not in ("", "ai.onnx") or len(n.input) < 3 or len(n.output) != 1 \
                or n.output[0] in protected:
            continue
        d = gr.prod.get(n.input[0])
        if d is None or d.op_type != "Shape" or d.domain not in ("", "ai.onnx") or len(d.input) != 1 \
                or id(n) in drop or (d.input[0] in tainted and d.input[0] not in declared and d.input[0] not in _contract_bound(gr)):
            continue
        dims = sym.get(d.input[0])
        starts, ends = gr.value(n.input[1]), gr.value(n.input[2])
        axes = gr.value(n.input[3]) if len(n.input) > 3 and n.input[3] else np.asarray([0])
        steps = gr.value(n.input[4]) if len(n.input) > 4 and n.input[4] else np.asarray([1])
        if dims is None or starts is None or ends is None or axes is None or steps is None:
            continue
        starts, ends, axes, steps = (np.asarray(v).reshape(-1) for v in (starts, ends, axes, steps))
        rank = len(dims)
        if len(starts) != 1 or len(ends) != 1 or len(axes) != 1 or len(steps) != 1 or int(steps[0]) != 1 \
                or int(axes[0]) not in (0, -1):
            continue
        s = int(starts[0]); e = int(ends[0])
        s = min(max(s + rank if s < 0 else s, 0), rank)
        e = min(max(e + rank if e < 0 else e, 0), rank)
        sel = dims[s:e]
        if not sel or not all(isinstance(x, int) for x in sel):
            continue
        gr.add_initializer(n.output[0], np.asarray(sel, dtype=np.int64))
        drop.add(id(n))
        sites.append("%s: Slice(Shape(%s)) -> %s" % (_node_label(n), d.input[0], sel))
    if not drop:
        return []
    stale = {n.output[0] for n in gr.nodes if id(n) in drop}
    if any(v.name in stale for v in gr.g.value_info):
        keep = [v for v in gr.g.value_info if v.name not in stale]
        del gr.g.value_info[:]
        gr.g.value_info.extend(keep)
    gr.nodes = [n for n in gr.nodes if id(n) not in drop]
    gr.reindex()
    return sites



def _dim_walk(gr, t, axis, y, k, dims, seen=None):
    """Prove dims[axis] of tensor t equals dims[k] of tensor y by walking t's producer chain
    backwards along `axis` through ops that preserve (or predictably move) that axis, until
    the walk reaches y at axis k. Fail-closed: unknown ops, unknown ranks, a summed or
    merged axis, or a branch that does not reach y all return False."""
    if seen is None:
        seen = set()
    if (t, axis) in seen:
        return False
    seen.add((t, axis))
    if t == y:
        return axis == k
    p = gr.prod.get(t)
    if p is None or p.domain not in ("", "ai.onnx"):
        return False
    op = p.op_type
    if op in ("Min", "Max", "Add", "Sub", "Mul", "Div", "Clip", "Cast", "Identity", "Relu", "Sigmoid", "Abs", "Neg", "Floor", "Ceil", "Sqrt"):
        hit = False
        for i in p.input:
            if not i:
                continue
            v = gr.value(i)
            if v is not None:
                if len(v.shape) <= axis or v.shape[axis] == 1:
                    continue
                return False
            d = dims.get(i)
            if d is None:
                return False
            if len(d) <= axis:
                continue
            if not _dim_walk(gr, i, axis, y, k, dims, seen):
                return False
            hit = True
        return hit
    if op == "Slice":
        axes = gr.value(p.input[3]) if len(p.input) > 3 and p.input[3] else None
        if axes is None:
            return False
        d = dims.get(t)
        rank = len(d) if d else 0
        if not rank:
            return False
        axl = [int(a) + rank if int(a) < 0 else int(a) for a in np.asarray(axes).reshape(-1)]
        if axis in axl:
            idx = axl.index(axis)
            st, en = gr.value(p.input[1]), gr.value(p.input[2])
            stp = gr.value(p.input[4]) if len(p.input) > 4 and p.input[4] else None
            if st is None or en is None:
                return False
            s0 = int(np.asarray(st).reshape(-1)[idx]); e0 = int(np.asarray(en).reshape(-1)[idx])
            s1 = int(np.asarray(stp).reshape(-1)[idx]) if stp is not None else 1
            if not (s0 == 0 and s1 == 1 and e0 >= (1 << 62)):
                return False
        return _dim_walk(gr, p.input[0], axis, y, k, dims, seen)
    if op == "Unsqueeze":
        axes = gr.value(p.input[1]) if len(p.input) > 1 and p.input[1] else None
        if axes is None:
            return False
        d = dims.get(t)
        rank = len(d) if d else 0
        if not rank:
            return False
        axl = [int(a) + rank if int(a) < 0 else int(a) for a in np.asarray(axes).reshape(-1)]
        if axis in axl:
            return False
        ia = axis - sum(1 for a in axl if a < axis)
        return _dim_walk(gr, p.input[0], ia, y, k, dims, seen)
    if op == "Squeeze":
        axes = gr.value(p.input[1]) if len(p.input) > 1 and p.input[1] else None
        if axes is None:
            return False
        axl = sorted(int(a) for a in np.asarray(axes).reshape(-1))
        ia = axis
        for a in axl:
            if a <= ia:
                ia += 1
        return _dim_walk(gr, p.input[0], ia, y, k, dims, seen)
    if op == "Concat":
        d = dims.get(t)
        if d is None:
            return False
        ax = attr(p, "axis")
        if ax is None:
            return False
        axn = ax + len(d) if ax < 0 else ax
        if axn == axis:
            return False
        return all(_dim_walk(gr, i, axis, y, k, dims, seen) for i in p.input if i)
    if op == "Flatten":
        ax = attr(p, "axis")
        ax = 1 if ax is None else ax
        if axis < ax:
            return _dim_walk(gr, p.input[0], axis, y, k, dims, seen)
        return False
    if op == "Transpose":
        perm = attr(p, "perm")
        if perm is None:
            return False
        return _dim_walk(gr, p.input[0], int(perm[axis]), y, k, dims, seen)
    return False


def fold_reshape_zero_copy(gr):
    """Reshape(x, Concat(e_0, ..., e_r-1)) where every element is a constant or Unsqueeze(Gather(Shape(x), j)) on the same
    tensor x at its own position j (the batch dim copied into the target): that element becomes the ONNX placeholder 0,
    which copies input dim j (allowzero=0). Constant-only targets are then folded by fold_constants and the Shape/Gather
    chain is dead. Skipped when allowzero=1, the Concat is shared or protected, or any element does not match. Bit-exact."""
    protected = _fold_protected(gr)
    tainted = _plugin_tainted(gr)
    _zd = []

    def _zdims():
        if not _zd:
            _zd.append(_onnx_dims(gr))
        return _zd[0]

    zero, sites = None, []
    for r in list(gr.nodes):
        if r.op_type != "Reshape" or r.domain not in ("", "ai.onnx") or len(r.input) != 2 or not r.input[1]:
            continue
        if attr(r, "allowzero"):
            continue
        c = gr.prod.get(r.input[1])
        if c is None or c.op_type != "Concat" or c.domain not in ("", "ai.onnx") or attr(c, "axis") not in (0, -1) \
                or c.output[0] in protected or len(gr.cons.get(r.input[1], [])) != 1:
            continue
        zero_pos, ok = [], True
        for j, e in enumerate(c.input):
            if gr.value(e) is not None:
                continue
            u = gr.prod.get(e)
            if u is not None and u.op_type == "Unsqueeze" and u.input and gr.value(u.input[0]) is not None:
                continue  # Unsqueeze of a constant (e.g. a dim already folded by fold-static-gather)
            g = gr.prod.get(u.input[0]) if u is not None and u.op_type == "Unsqueeze" and u.input else None
            s = gr.prod.get(g.input[0]) if g is not None and g.op_type == "Gather" and g.input else None
            k = gr.value(g.input[1]) if g is not None and g.op_type == "Gather" and len(g.input) == 2 else None
            if s is None or s.op_type != "Shape" or s.input[0] in tainted or k is None \
                    or (s.input[0] != r.input[0] and not _dim_walk(gr, r.input[0], j, s.input[0], j, _zdims())) \
                    or np.asarray(k).size != 1 \
                    or int(np.asarray(k).reshape(-1)[0]) != j or attr(g, "axis") not in (None, 0):
                ok = False
                break
            zero_pos.append(j)
        if not ok or not zero_pos:
            continue
        if zero is None:
            zero = gr.add_initializer("zero_copy_placeholder", np.zeros([1], dtype=np.int64))
        for j in zero_pos:
            c.input[j] = zero
        sites.append("%s: target dims %s copy input dims" % (_node_label(r), zero_pos))
    if sites:
        gr.reindex()
    return sites


def _mm_reshape_dims(gr, p, dims):
    """Target dims of a Reshape node p applied to a tensor of dims (0 copies the input dim, -1 is inferred; allowzero
    honoured) when its shape input is a small constant int64 initializer; None otherwise."""
    s = p.input[1]
    if s not in gr.init or s in gr.graph_inputs or gr.init[s].data_type != onnx.TensorProto.INT64 or len(gr.init[s].dims) != 1 \
            or gr.init[s].dims[0] > 16:
        return None
    arr = gr.tensor_array(gr.init[s])
    if arr is None:
        return None
    zero = attr(p, "allowzero")
    out, infer = [], None
    for i, d in enumerate(int(v) for v in arr):
        if d == 0 and not zero:
            if i >= len(dims):
                return None
            d = dims[i]
        elif d == -1:
            if infer is not None:
                return None
            infer = i
        elif d < 0:
            return None
        out.append(d)
    total = int(np.prod(dims, dtype=np.int64))
    known = int(np.prod([d for i, d in enumerate(out) if i != infer], dtype=np.int64))
    if infer is not None:
        if known <= 0 or total % known:
            return None
        out[infer] = total // known
    elif known != total:
        return None
    return out

def _mm_weight(gr, w):
    """(initializer name, [Transpose/Cast/Identity/constant-shape Reshape nodes from the initializer outward], effective dtype,
    effective dims) for a weight tensor that is an initializer or a chain of such nodes on one; None otherwise. Reads metadata
    only (plus the small constant shape of a Reshape), nothing is loaded or modified."""
    chain, t = [], w
    while t not in gr.init:
        p = gr.prod.get(t)
        if (p is None or p.op_type not in ("Transpose", "Cast", "Identity", "Reshape") or p.domain not in ("", "ai.onnx")
                or len(p.input) != (2 if p.op_type == "Reshape" else 1) or len(p.output) != 1 or len(chain) >= 16):
            return None
        chain.append(p)
        t = p.input[0]
    if t in gr.graph_inputs:
        return None
    dt, dims = gr.init[t].data_type, list(gr.init[t].dims)
    if dt not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        return None
    for p in reversed(chain):
        if p.op_type == "Identity":
            continue
        if p.op_type == "Cast":
            dt = attr(p, "to")
            if dt not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
                return None
        elif p.op_type == "Reshape":
            dims = _mm_reshape_dims(gr, p, dims)
            if dims is None:
                return None
        else:
            perm = attr(p, "perm")
            perm = list(perm) if perm is not None else list(range(len(dims)))[::-1]
            if sorted(perm) != list(range(len(dims))):
                return None
            dims = [dims[i] for i in perm]
    return t, chain, dt, dims

def _mm_weight_value(gr, w):
    """Effective weight array of _mm_weight (what fold_constants would materialise), or None."""
    src = _mm_weight(gr, w)
    arr = None if src is None else gr.tensor_array(gr.init[src[0]])
    if arr is None:
        return None
    for p in reversed(src[1]):
        if p.op_type == "Identity":
            continue
        if p.op_type == "Cast":
            arr = arr.astype(helper.tensor_dtype_to_np_dtype(attr(p, "to")))
        elif p.op_type == "Reshape":
            dims = _mm_reshape_dims(gr, p, list(arr.shape))
            if dims is None:
                return None
            arr = np.reshape(arr, dims)
        else:
            perm = attr(p, "perm")
            arr = np.transpose(arr, perm if perm is not None else None)
    return arr


def merge_parallel_matmul(gr):
    """Parallel projections of one tensor: MatMul(x, W_i) -> Add(., b_i) for a group sharing x, every W_i a constant whose
    leading dims are all 1 (2-D, or the [1,..,1,K,N] rank-4 form) with the same K and leading
    shape, every MatMul output read only by its Add, every b_i a constant of shape [1,..,1,N_i]. They become one MatMul
    with the concatenated weights, one Add with the concatenated bias (same rank as the members' bias), and a Split on the
    last axis that gives each original Add output back under its own name. Query/key/value style projections. TensorRT does not merge these itself: three 768x768
    projections on ViT (94 -> 81 us micro, 2.86 -> 2.76 ms ViT engine). Not bit-exact (a different GEMM).
    Every merged dimension is kept at or below 4096 (safety TensorRT limit): K above 4096 is skipped, and the N columns are
    split into chunks of at most 4096. Split uses a rank-1 sizes tensor (opset < 18 has no num_outputs for unequal sizes): the safety builder's rank rule
    applies to it; check the safety build before enabling this on a safety graph. Returns sites."""
    protected = _fold_protected(gr)
    opset = max((o.version for o in gr.model.opset_import if o.domain in ("", "ai.onnx")), default=0)
    if opset < 11:  # Split with a negative axis needs opset 11
        return []
    groups = collections.defaultdict(list)
    weights = {}
    for mm in gr.nodes:
        if mm.op_type != "MatMul" or mm.domain not in ("", "ai.onnx") or len(mm.input) != 2 or not mm.output[0] \
                or mm.output[0] in protected:
            continue
        w = gr.value(mm.input[1])
        if w is None:  # constant Transpose/Cast/Identity/constant-shape Reshape chain on an initializer
            w = _mm_weight_value(gr, mm.input[1])
        if w is None or np.asarray(w).ndim < 2:
            continue
        w = np.asarray(w)
        if not all(d == 1 for d in w.shape[:-2]):
            continue
        readers = gr.cons.get(mm.output[0], [])
        if len(readers) != 1 or readers[0].op_type != "Add" or readers[0].domain not in ("", "ai.onnx"):
            continue
        add = readers[0]
        if add.output[0] in protected:
            continue
        others = [i for i in add.input if i != mm.output[0]]
        if len(others) != 1 or gr.value(others[0]) is None:
            continue
        b = np.asarray(gr.value(others[0]))
        if b.ndim < 1 or any(d != 1 for d in b.shape[:-1]) or b.shape[-1] != w.shape[-1]:
            continue
        weights[id(mm)] = w
        groups[(mm.input[0], w.shape[:-1], w.dtype.str, b.ndim, b.dtype.str)].append((mm, add, others[0]))
    # safety TensorRT: no dimension above 4096. K must fit, and the merged N is cut into chunks of at most 4096 columns
    # (members stay in graph order; a chunk of one member is left alone)
    work = []
    for key, members in groups.items():
        if key[1] and key[1][-1] > 4096:
            continue
        chunk, total = [], 0
        for m in members:
            n = weights[id(m[0])].shape[-1]
            if total + n > 4096 and chunk:
                work.append((key, chunk)); chunk, total = [], 0
            chunk.append(m); total += n
        if chunk:
            work.append((key, chunk))
    drop, insert_at, sites = set(), {}, []
    for key, members in work:
        if len(members) < 2:
            continue
        ws = [weights[id(mm)] for mm, _, _ in members]
        bs = [np.asarray(gr.value(b)) for _, _, b in members]
        sizes = [w.shape[-1] for w in ws]
        rank_b = bs[0].ndim
        base = "parallel_mm_%d_%s" % (len(sites), hashlib.md5(key[0].encode()).hexdigest()[:8])
        wc = gr.add_initializer(base + "_W", np.concatenate(ws, axis=-1))
        bc_arr = np.concatenate([b.reshape(-1) for b in bs]).reshape((1,) * (rank_b - 1) + (sum(sizes),))
        bc = gr.add_initializer(base + "_b", bc_arr)
        mmc, addc = base + "_mm", base + "_add"
        node_mm = helper.make_node("MatMul", [key[0], wc], [mmc], name=base + "_mm")
        node_add = helper.make_node("Add", [mmc, bc], [addc], name=base + "_add")
        outs = [add.output[0] for _, add, _ in members]
        if opset >= 13:
            sp = gr.add_initializer(base + "_split", np.asarray(sizes, dtype=np.int64))
            node_split = helper.make_node("Split", [addc, sp], outs, name=base + "_split", axis=-1)
        else:
            node_split = helper.make_node("Split", [addc], outs, name=base + "_split", axis=-1, split=sizes)
        for mm, add, _ in members:
            drop.add(id(mm)); drop.add(id(add))
        insert_at[id(members[0][0])] = [node_mm, node_add, node_split]
        sites.append("group of %d parallel MatMul+Add on %s -> one MatMul %s" % (len(members), key[0], sizes))
    if not sites:
        return []
    new_nodes = []
    for n in gr.nodes:
        if id(n) in insert_at:
            new_nodes.extend(insert_at[id(n)])
        if id(n) not in drop:
            new_nodes.append(n)
    gr.nodes = new_nodes
    gr.reindex()
    return sites


def softmax_last_axis(gr):
    """Run a rank-4 Softmax over axis 2 (a non-contiguous axis with the heads innermost) as a Softmax over the
    last axis: Transpose(0,1,3,2) -> Softmax(axis 3) -> Transpose(0,1,3,2). Exact in real arithmetic and in FP32;
    TensorRT's generic softmax is slow on the strided axis (1.8 ms per site for [1,100,2400,8] on the 1201 graph)."""
    sites = []
    protected = _fold_protected(gr)
    for sm in [n for n in gr.nodes if n.op_type == "Softmax"]:
        if sm.output[0] in protected:
            continue
        axis = attr(sm, "axis")
        if axis not in (2, -2):
            continue
        resh = gr.prod.get(sm.input[0])
        shp = gr.value(resh.input[1]) if resh is not None and resh.op_type == "Reshape" and len(resh.input) > 1 else None
        if shp is None or len(shp) != 4 or any(int(d) <= 0 for d in shp):
            continue
        base = sm.name + "_last"
        pre_in, pre_out, post_in = base + "_in", base + "_pre", base + "_out"
        orig_out = sm.output[0]
        t_in = helper.make_node("Transpose", [sm.input[0]], [pre_in], name=base + "_transpose_in", perm=[0, 1, 3, 2])
        t_out = helper.make_node("Transpose", [pre_out], [orig_out], name=base + "_transpose_out", perm=[0, 1, 3, 2])
        sm.input[0] = pre_in
        sm.output[0] = pre_out
        for a in sm.attribute:
            if a.name == "axis":
                a.i = 3
        idx = gr.nodes.index(sm)
        gr.nodes[idx:idx + 1] = [t_in, sm, t_out]
        sites.append(sm.name)
        gr.reindex()
    return sites


def fold_softmax_consumer(gr):
    """After softmax_last_axis: merge the output Transpose(0,1,3,2) with the consumer chain
    Reshape[1,Q,2,4,300,H] -> Transpose[0,2,1,5,3,4] into one Reshape[1,Q,H,2,4,300] + Transpose[0,3,1,2,4,5].
    Only the exact pattern of the feature-aggregator map sites is matched; anything else is left alone."""
    sites = []
    protected = _fold_protected(gr)
    for t_out in [n for n in gr.nodes if n.op_type == "Transpose" and n.name.endswith("_last_transpose_out")]:
        try:
            if t_out.output[0] in protected or attr(t_out, "perm") != [0, 1, 3, 2]:
                raise PatternSkip("perm")
            pre = t_out.input[0]
            r1 = gr.cons[t_out.output[0]]
            if len(r1) != 1 or r1[0].op_type != "Reshape":
                raise PatternSkip("R1 consumers")
            r1 = r1[0]
            s1 = gr.value(r1.input[1])
            if s1 is None or len(s1) != 6 or int(s1[0]) != 1 or int(s1[2]) != 2 or int(s1[3]) != 4 or int(s1[4]) != 300:
                raise PatternSkip("R1 shape")
            p_ = gr.cons[r1.output[0]]
            if len(p_) != 1 or p_[0].op_type != "Transpose" or attr(p_[0], "perm") != [0, 2, 1, 5, 3, 4]:
                raise PatternSkip("P")
            p_ = p_[0]
            if len(gr.cons[p_.output[0]]) != 1 or gr.cons[p_.output[0]][0].op_type != "Reshape":
                raise PatternSkip("R2")
            q_, h_ = s1[1], s1[5]
            shp = np.array([1, q_, h_, 2, 4, 300], np.int64)
            base = t_out.name + "_fold"
            rs = helper.make_node("Reshape", [pre, gr.add_initializer(base + "_shape", shp)], [base + "_r"], name=base + "_reshape")
            tr = helper.make_node("Transpose", [base + "_r"], [p_.output[0]], name=base + "_transpose", perm=[0, 3, 1, 2, 4, 5])
            idx = gr.nodes.index(t_out)
            drop = {t_out.name, r1.name, p_.name}
            new_nodes = []
            for n in gr.nodes:
                if n.name == t_out.name:
                    new_nodes += [rs, tr]
                elif n.name in drop:
                    continue
                else:
                    new_nodes.append(n)
            gr.nodes = new_nodes
            gr.reindex()
            sites.append(t_out.name)
        except PatternSkip as e:
            print("fold-softmax-consumer: skipped %s (%s)" % (t_out.name[-50:], e))
    return sites


def _fsr_needs_sym(gr, protected, tainted):
    """True when fold_shape_reshape can actually read sym: some Reshape's Concat target has an input that is not a
    constant and is produced by Slice(Shape(y)) or Gather(Shape(y), const) with y untainted — the only branches that read sym. When this is
    False the pass runs with sym = {} and that branch is unreachable, so skipping shape inference is exact.
    The census is a superset of the read condition (it ignores the pass's per-input early breaks), so it can
    only over-trigger inference, never skip a needed one."""
    for r in gr.nodes:
        if r.op_type != "Reshape" or r.domain not in ("", "ai.onnx") or len(r.input) != 2 or len(r.output) != 1 \
                or r.output[0] in protected or attr(r, "allowzero"):
            continue
        c = _fsr_target_concat(gr, r.input[1])
        if c is None or c.op_type != "Concat" or attr(c, "axis") not in (0, -1) or c.output[0] in protected:
            continue
        for t in c.input:
            if gr.value(t) is not None:
                continue
            uw = _fsr_unwrap(gr, t)
            if uw is None or uw[0] not in ("slice", "slice_scaled", "gather"):
                continue
            sl = uw[1][0] if uw[0] in ("slice_scaled", "gather") else uw[1]
            sh = _fsr_shape_of(gr, sl)
            if sh is not None and sh.input \
                    and sh.input[0] not in tainted:
                return True
    return False



def _fsr_target_concat(gr, t):
    """Producer of a Reshape target, seeing through Cast wrappers (a
    TF-converted target often arrives as Cast(Concat(...))). Returns the
    first non-Cast producer node or None."""
    c = gr.prod.get(t)
    hops = 0
    while c is not None and c.op_type == "Cast" and c.domain in ("", "ai.onnx") \
            and len(c.input) == 1 and len(c.output) == 1 and hops < 4:
        c = gr.prod.get(c.input[0])
        hops += 1
    return c


def _fsr_shape_of(gr, sl):
    """The Shape node feeding a Slice, seeing through Cast wrappers
    (TF converters emit Shape -> Cast(float) -> Slice). Returns the
    Shape node or None."""
    if not sl.input:
        return None
    n = gr.prod.get(sl.input[0])
    hops = 0
    while n is not None and n.op_type == "Cast" and n.domain in ("", "ai.onnx") \
            and len(n.input) == 1 and len(n.output) == 1 and hops < 4:
        n = gr.prod.get(n.input[0])
        hops += 1
    if n is not None and n.op_type == "Shape" and n.domain in ("", "ai.onnx") and len(n.input) == 1:
        return n
    return None


def _fsr_unwrap(gr, t):
    """Resolve a fold_shape_reshape Concat input through value-preserving
    wrappers. Returns ("slice", node) when the input is computed by a
    Slice under any stack of Unsqueeze / Squeeze / Cast wrappers,
    ("const", flat int list) when it is a constant under Unsqueeze /
    Squeeze wrappers only, else None (fail-closed). The wrappers never
    change WHICH dim of the Shape vector the Slice selects: Unsqueeze
    and Squeeze only add or remove size-1 axes on a 1-element vector,
    and Cast only changes dtype; the pass reads the selected dims from
    _merged_shapes, never the wrapped value, and writes -1 for a
    dynamic dim, so a Cast in the stack cannot corrupt the result. A
    constant under a Cast is refused (its value would be read after
    the dtype change). A Gather terminal is a one-dim Slice:
    Gather(Shape(y), i) under the same wrappers returns
    ("gather", (node, i)) and the selected dim is read from
    _merged_shapes exactly like the Slice branch."""
    cur, cast_seen = t, False
    for _ in range(8):
        v = gr.value(cur)
        if v is not None:
            if cast_seen:
                return None
            return ("const", [int(x) for x in np.asarray(v).reshape(-1)])
        n = gr.prod.get(cur)
        if n is None or n.domain not in ("", "ai.onnx") or len(n.output) != 1:
            return None
        if n.op_type == "Slice":
            if len(n.input) >= 3:
                return ("slice", n)
            if len(n.input) == 1 and attr(n, "starts") is not None and attr(n, "ends") is not None:
                return ("slice", n)
            return None
        if n.op_type == "Gather":
            if len(n.input) != 2 or attr(n, "axis") not in (None, 0, -1):
                return None
            iv = gr.value(n.input[1])
            if iv is None:
                return None
            ia = np.asarray(iv).reshape(-1)
            if ia.size != 1:
                return None
            try:
                _f = float(ia[0])
            except Exception:
                return None
            if _f != int(_f):
                return None
            return ("gather", (n, int(_f)))
        if n.op_type == "Cast":
            if len(n.input) != 1:
                return None
            cast_seen = True
            cur = n.input[0]
            continue
        if n.op_type == "Unsqueeze":
            axes, _a = _unsqueeze_axes(gr, n)
            if axes is None or len(axes) != 1 or len(n.input) not in (1, 2):
                return None
            cur = n.input[0]
            continue
        if n.op_type == "Squeeze":
            axes = attr(n, "axes")
            if axes is None and len(n.input) > 1 and n.input[1]:
                av = gr.value(n.input[1])
                axes = None if av is None else [int(x) for x in np.asarray(av).reshape(-1)]
            elif axes is not None:
                axes = [int(x) for x in (axes if isinstance(axes, (list, tuple)) else [axes])]
            if axes is None or len(axes) != 1 or len(n.input) < 1:
                return None
            cur = n.input[0]
            continue
        if n.op_type == "Mul":
            if len(n.input) != 2:
                return None
            for _i in (0, 1):
                _kv = gr.value(n.input[_i])
                if _kv is None:
                    continue
                _ka = np.asarray(_kv).reshape(-1)
                if _ka.size != 1:
                    continue
                try:
                    _kf = float(_ka[0])
                except Exception:
                    continue
                if _kf == int(_kf) and _kf > 0:
                    _sub = _fsr_unwrap(gr, n.input[1 - _i])
                    if _sub is not None and _sub[0] == "slice":
                        return ("slice_scaled", (_sub[1], int(_kf)))
            return None
        return None
    return None



def fold_shape_reshape(gr):
    """Reshape(x, Concat(axis 0)(c_i)) where every Concat input is a constant, Slice(Shape(y), const starts/ends), or Gather(Shape(y), const scalar index) (a one-dim Slice) and
    the dims of y that it selects are known from _symbolic_shapes: the target vector becomes a constant. A dim that is
    dynamic (batch, seq) is written as -1 (Reshape infers it from the element count), so only one may be dynamic; a 0 in the
    target (allowzero=0 copies an input dim) or two dynamic dims skip the site. Exact for every size of the dynamic dim.
    If a constant part of the target already carries a literal -1, the roles swap instead: the dynamic dim keeps the -1
    and the literal -1 becomes the static quotient of the data input's element count (the swap requires the data input
    to carry that same single dynamic dim, an unscaled selection, and an exactly divisible static product).
    Default on (--no-fold-shape-reshape disables). Returns sites."""
    protected = _fold_protected(gr)
    tainted = _plugin_tainted(gr)
    declared = _declared_static_names(gr)
    if _fsr_needs_sym(gr, protected, tainted):
        sym = _merged_shapes(gr)
        if not sym:
            return []
    else:
        sym = {}  # no Concat input can reach the Slice(Shape) branch, so sym is never read below
    sites = []
    for r in list(gr.nodes):
        if r.op_type != "Reshape" or r.domain not in ("", "ai.onnx") or len(r.input) != 2 or len(r.output) != 1 \
                or r.output[0] in protected or attr(r, "allowzero"):
            continue
        c = _fsr_target_concat(gr, r.input[1])
        if c is None or c.op_type != "Concat" or attr(c, "axis") not in (0, -1) or c.output[0] in protected:
            continue
        target, dyn, ok = [], 0, True
        lit_neg1, lit_pos, dyn_pos, dyn_sym, dyn_scale = 0, -1, -1, None, 1
        for t in c.input:
            v = gr.value(t)
            if v is not None:
                if np.asarray(v).ndim != 1:
                    ok = False; break
                _vals = [int(x) for x in np.asarray(v).reshape(-1)]
                if _vals.count(-1) == 1:
                    lit_pos = len(target) + _vals.index(-1)
                lit_neg1 += _vals.count(-1)
                target.extend(_vals); continue
            uw = _fsr_unwrap(gr, t)
            if uw is None:
                ok = False; break
            if uw[0] == "const":
                _vals = [int(x) for x in uw[1]]
                if _vals.count(-1) == 1:
                    lit_pos = len(target) + _vals.index(-1)
                lit_neg1 += _vals.count(-1)
                target.extend(_vals); continue
            if uw[0] == "gather":
                gn, gidx = uw[1]
                sh = _fsr_shape_of(gr, gn)
                if sh is None or sh.op_type != "Shape" or sh.domain not in ("", "ai.onnx") or (sh.input[0] in tainted and sh.input[0] not in declared and sh.input[0] not in _contract_bound(gr)):
                    ok = False; break
                dims = sym.get(sh.input[0])
                if dims is None:
                    ok = False; break
                rank = len(dims)
                a = gidx + rank if gidx < 0 else gidx
                if a < 0 or a >= rank:
                    ok = False; break
                d = dims[a]
                if isinstance(d, int):
                    if d <= 0:
                        ok = False; break
                    target.append(d)
                else:
                    dyn += 1; dyn_pos = len(target); dyn_sym = d; dyn_scale = 1
                    target.append(-1)
                continue
            scale = 1
            if uw[0] == "slice_scaled":
                sl, scale = uw[1]
            else:
                sl = uw[1]
            sh = _fsr_shape_of(gr, sl)
            if sh is None or sh.op_type != "Shape" or sh.domain not in ("", "ai.onnx") or (sh.input[0] in tainted and sh.input[0] not in declared and sh.input[0] not in _contract_bound(gr)):
                ok = False; break
            dims = sym.get(sh.input[0])
            if len(sl.input) > 2:
                st, en = gr.value(sl.input[1]), gr.value(sl.input[2])
                axes = gr.value(sl.input[3]) if len(sl.input) > 3 and sl.input[3] else None
                steps = gr.value(sl.input[4]) if len(sl.input) > 4 and sl.input[4] else None
            else:
                _ast, _aen, _aax = attr(sl, "starts"), attr(sl, "ends"), attr(sl, "axes")
                if _ast is None or _aen is None:
                    ok = False; break
                st = np.asarray(list(_ast), dtype=np.int64); en = np.asarray(list(_aen), dtype=np.int64)
                axes = np.asarray(list(_aax), dtype=np.int64) if _aax is not None else None
                steps = None
            if dims is None or st is None or en is None or (axes is not None and list(np.asarray(axes).reshape(-1)) not in ([0], [-1])) \
                    or (steps is not None and list(np.asarray(steps).reshape(-1)) != [1]):
                ok = False; break
            rank = len(dims)
            a = int(np.asarray(st).reshape(-1)[0]); b = int(np.asarray(en).reshape(-1)[0])
            a = min(max(a + rank if a < 0 else a, 0), rank); b = min(max(b + rank if b < 0 else b, 0), rank)
            if scale != 1 and b - a != 1:
                ok = False; break
            for d in dims[a:b]:
                if isinstance(d, int):
                    if d <= 0:
                        ok = False; break
                    target.append(d * scale)
                else:
                    dyn += 1; dyn_pos = len(target); dyn_sym = d; dyn_scale = scale
                    target.append(-1)
            if not ok:
                break
        if not ok or dyn > 1 or 0 in target or any(x < -1 for x in target):
            continue
        if target.count(-1) != dyn:
            # The dynamic dim was written as -1 while a constant part of
            # the target already carries a literal -1 (the exported
            # [batch, -1] idiom): swap roles -- the dynamic dim keeps
            # the -1 and the literal -1 becomes the static quotient of
            # the data input's element count. Exact for every size of
            # the dynamic dim; fail-closed on any mismatch.
            if dyn != 1 or lit_neg1 != 1 or target.count(-1) != 2 \
                    or dyn_pos < 0 or lit_pos < 0 or dyn_scale != 1 \
                    or dyn_sym is None:
                continue
            ddims = sym.get(r.input[0])
            if ddims is None:
                continue
            _syms = [d for d in ddims if not isinstance(d, int)]
            if _syms != [dyn_sym] or any(d <= 0 for d in ddims
                                         if isinstance(d, int)):
                continue
            _stot = 1
            for d in ddims:
                if isinstance(d, int):
                    _stot *= d
            _p = 1
            for x in target:
                if x > 0:
                    _p *= x
            if _stot % _p or _stot // _p <= 0:
                continue
            target[lit_pos] = _stot // _p
        if dyn == 0 and not target:
            continue
        name = r.name + "_shape_fold"
        gr.add_initializer(name, np.asarray(target, dtype=np.int64))
        r.input[1] = name
        sites.append("%s: target %s (dyn %d)" % (_node_label(r), target, dyn))
    if sites:
        gr.reindex()
    return sites


def reshape_dynamic_dim(gr):
    """Reshape(x, Concat(c0, .., d, .., cn)) where every ci is a constant int > 0 and exactly one entry d is computed and
    provably one element long (ONNX inference) -> Reshape(x, [c0, .., -1, .., cn]) with a fresh constant shape. The element
    count fixes d, so a Reshape that is valid keeps its result; only data movement is involved. The computed chain
    (Shape/Gather/Mul/Unsqueeze) goes dead when nothing else reads it (opt-in; --reshape-dynamic-dim).
    Verified bit-exact against the source graph on two seeds (residual-gap study, models 36 and 84). Returns sites."""
    dims = None
    protected = _fold_protected(gr)
    sites = []
    for n in list(gr.nodes):
        if n.op_type != "Reshape" or n.domain or len(n.input) != 2 or len(n.output) != 1 or attr(n, "allowzero"):
            continue
        cc = gr.prod.get(n.input[1])
        if cc is None or cc.op_type != "Concat" or cc.domain or attr(cc, "axis") not in (0, -1) or n.output[0] in protected:
            continue
        parts, dyn = [], []
        ok = True
        for i in cc.input:
            v = gr.value(i)
            if v is None:
                dyn.append(len(parts))
                parts.append(None)
            elif v.dtype == np.int64 and v.ndim == 1 and v.size and (v > 0).all():
                parts.append(v)
            else:
                ok = False
                break
        if not ok or len(dyn) != 1:
            continue
        if dims is None:
            dims = _onnx_dims(gr)
        if dims.get(cc.input[dyn[0]]) != [1]:
            continue
        parts[dyn[0]] = np.array([-1], dtype=np.int64)
        base = gr.unique(n, "_dyn1_shape")
        n.input[1] = gr.add_initializer(base + "_dyn1_shape", np.concatenate(parts))
        sites.append(_node_label(n))
    gr.reindex()
    return sites


def merge_sibling_slices(gr):
    """Sibling Slices of one tensor that cover one axis exactly -> one Split (default on; --no-merge-sibling-slices turns it off). Each Slice
    has constant starts/ends/axes and step 1, all on the same single axis; with the axis size known statically (graph
    annotations plus ONNX inference, or ORT symbolic inference), a chain of those slices that tiles [0, dim) with no gap or
    overlap is merged (the shortest such chain; other slices of the tensor stay). The Split keeps the first Slice's position and writes each Slice's output name, so consumers are unchanged.
    Skipped when an output is a graph output, read in a subgraph or _pinned. Bit-exact: only data is moved. Returns sites."""
    protected = _fold_protected(gr)
    groups = collections.defaultdict(list)
    for n in gr.nodes:
        if n.op_type != "Slice" or n.domain not in ("", "ai.onnx") or len(n.input) < 3 or len(n.output) != 1:
            continue
        st, en = gr.value(n.input[1]), gr.value(n.input[2])
        ax = gr.value(n.input[3]) if len(n.input) > 3 and n.input[3] else None
        stp = gr.value(n.input[4]) if len(n.input) > 4 and n.input[4] else None
        if st is None or en is None or ax is None or np.asarray(ax).size != 1 or (stp is not None and np.any(np.asarray(stp) != 1)):
            continue
        if n.output[0] in protected: continue
        groups[(n.input[0], int(np.asarray(ax).reshape(-1)[0]))].append(n)
    # sym is read only for groups of 2+ slices; with no such group the shape inference is skipped entirely
    sym = _merged_shapes(gr) if any(len(v) >= 2 for v in groups.values()) else {}
    sites = []
    for (src, axis), nodes in groups.items():
        if len(nodes) < 2 or src not in sym: continue
        dims = sym[src]
        if axis < 0: axis += len(dims)
        if axis >= len(dims) or not isinstance(dims[axis], int) or dims[axis] <= 0: continue
        d = dims[axis]
        edges = collections.defaultdict(list)
        for n in nodes:
            s0 = int(np.asarray(gr.value(n.input[1])).reshape(-1)[0]); e0 = int(np.asarray(gr.value(n.input[2])).reshape(-1)[0])
            s0 = min(max(s0 + d if s0 < 0 else s0, 0), d); e0 = min(max(e0 + d if e0 < 0 else e0, 0), d)
            if e0 > s0: edges[s0].append((e0, n))
        # longest chain 0 -> d over the slice ranges (DP in increasing position order: most pieces per Split); overlapping
        # or unrelated slices of the same tensor are left in place, only the chain is merged
        best = {0: (0, None)}
        for pos in sorted(edges):
            if pos not in best: continue
            for e0, n in edges[pos]:
                if e0 > d: continue
                if e0 not in best or best[pos][0] + 1 > best[e0][0]:
                    best[e0] = (best[pos][0] + 1, (pos, n))
        if d not in best: continue
        rng, pos = [], d
        while best[pos][1] is not None:
            prev, n = best[pos][1]
            rng.append((prev, pos, n)); pos = prev
        rng.reverse()
        if len(rng) < 2: continue
        sizes = [e - s for s, e, _ in rng]
        first = rng[0][2]
        if (_layout_opset(gr) or 0) < 13:  # opset < 13: sizes are the `split` attribute (the sizes input is opset 13+)
            node = helper.make_node("Split", [src], [n.output[0] for _, _, n in rng], name=first.name + "_split", axis=axis,
                                    split=[int(v) for v in sizes])
        else:
            split_name = first.name + "_split_sizes"
            sz = gr.add_initializer(split_name, np.asarray(sizes, dtype=np.int64))
            node = helper.make_node("Split", [src, sz], [n.output[0] for _, _, n in rng], name=first.name + "_split", axis=axis)
        drop = {id(n) for _, _, n in rng}
        new = []
        for n in gr.nodes:
            if n is first: new.append(node)
            elif id(n) in drop: continue
            else: new.append(n)
        gr.nodes = new
        gr.reindex()
        sites.append("%s + %d sibling Slices on axis %d -> Split %s" % (_node_label(first), len(rng) - 1, axis, sizes))
    return sites


def fold_transpose_sandwich(gr):
    """Transpose(x, p) -> elementwise op -> Transpose(., inverse(p)) becomes one elementwise op on x. Every other input of the
    op must be a scalar constant (kept) or a full-rank constant (transposed by p once, a new initializer). The op must be in
    TRANSPOSE_SANDWICH_OPS; every intermediate has one reader and is not protected (graph output, subgraph read, _pinned);
    the outer Transpose's output name is kept. Elementwise ops commute with a permutation, so the result is bit-exact.
    Returns sites."""
    protected = _fold_protected(gr)
    sites = []
    drop, new_nodes, replace = set(), {}, {}
    for e in gr.nodes:
        if e.op_type not in TRANSPOSE_SANDWICH_OPS or e.domain not in ("", "ai.onnx") or id(e) in drop or not e.output \
                or e.output[0] in protected or len(gr.cons.get(e.output[0], [])) != 1:
            continue
        t1 = next((x for x in e.input if x and gr.prod.get(x) is not None and gr.prod[x].op_type == "Transpose"), None)
        if t1 is None:
            continue
        t1n = gr.prod[t1]
        if t1n.domain not in ("", "ai.onnx") or id(t1n) in drop or t1 in protected or len(gr.cons.get(t1, [])) != 1 \
                or not attr(t1n, "perm") or len(t1n.input) != 1:
            continue
        perm = list(attr(t1n, "perm"))
        t2n = gr.cons[e.output[0]][0]
        if t2n.op_type != "Transpose" or t2n.domain not in ("", "ai.onnx") or id(t2n) in drop or not attr(t2n, "perm"):
            continue
        p2 = list(attr(t2n, "perm"))
        if p2 != [perm.index(i) for i in range(len(perm))] or [x for x in e.input].count(t1) != 1:
            continue
        rank = len(perm)
        new_in, ok = [], True
        for x in e.input:
            if x == t1:
                new_in.append(t1n.input[0])
                continue
            if not x:
                new_in.append(x)
                continue
            arr = gr.value(x)
            if arr is None:
                ok = False
                break
            if arr.ndim == 0:
                new_in.append(x)
            elif arr.ndim == rank:
                # y = T_p2(elem(T_p(x), c)) = elem(x, T_p2(c)): the constant follows the outer (inverse) permutation
                new_in.append(gr.add_initializer(x + "_t%s" % "".join(map(str, p2)), np.transpose(arr, p2)))
            else:
                ok = False
                break
        if not ok:
            continue
        ne = copy.deepcopy(e)
        del ne.input[:]
        ne.input.extend(new_in)
        ne.output[0] = t2n.output[0]
        ne.name = (e.name or e.op_type) + "_tsw"
        replace[id(e)] = ne
        drop.update({id(t1n), id(e), id(t2n)})
        sites.append("%s: Transpose(%s) -> %s -> Transpose^-1 -> one %s on %s"
                     % (_node_label(e), perm, e.op_type, e.op_type, t1n.input[0]))
    if not sites:
        return []
    gr.nodes = [replace.get(id(n), n) for n in gr.nodes if id(n) not in drop or id(n) in replace]
    gr.reindex()
    return sites


def fold_cast_roundtrip(gr):
    """Cast(Cast(x, to=FLOAT), to=HALF) with x of type HALF -> x: every FP16 value is exact in FP32, so the round trip is
    the identity and the consumers of the second Cast read x directly (only this direction: FLOAT -> HALF -> FLOAT rounds
    and is kept). The second Cast is removed; the first one stays while another node reads it (dead-node removal drops it
    otherwise). Skipped when the second output is a graph output, read in a subgraph or _pinned. Bit-exact. Returns sites."""
    protected = _fold_protected(gr)
    canon, drop, sites = {}, set(), []
    for n2 in gr.nodes:
        if n2.op_type != "Cast" or n2.domain not in ("", "ai.onnx") or len(n2.input) != 1 or len(n2.output) != 1 \
                or not n2.output[0] or n2.output[0] in protected:
            continue
        n1 = gr.prod.get(n2.input[0])
        if n1 is None or n1.op_type != "Cast" or n1.domain not in ("", "ai.onnx") or len(n1.input) != 1:
            continue
        # the intermediate tensor usually has no value_info, so the second Cast's source type is not read from the graph
        if cast_types(gr, n1) != ("HALF", "FLOAT") or ONNX_TYPE.get(attr(n2, "to")) != "HALF" \
                or gr.dtype(n1.input[0]) != "HALF":
            continue
        x = n1.input[0]
        canon[n2.output[0]] = x
        drop.add(id(n2))
        sites.append("%s: Cast(Cast(%s, FLOAT), HALF) -> %s" % (_node_label(n2), x, x))
    _bypass_nodes(gr, canon, drop)
    return sites


def eliminate_dropout(gr):
    """Dropout in inference form is removed and its consumers read the data input. Only when the mask output (if any) has
    no reader and is not a graph output/subgraph read, the training_mode input (opset >= 12) is absent or a constant false,
    and, for opset < 7, is_test = 1. The data output must not be a graph output, read inside a subgraph or _pinned.
    Returns the list of site descriptions."""
    opset = _layout_opset(gr) or 0
    protected = _fold_protected(gr)
    canon, drop, sites = {}, set(), []
    for n in gr.nodes:
        if n.op_type != "Dropout" or n.domain or not n.input or not n.input[0] or not n.output or not n.output[0] \
                or n.output[0] in protected or n.input[0] == n.output[0]:
            continue
        if len(n.output) > 1 and n.output[1] and (n.output[1] in protected or gr.cons.get(n.output[1])):
            continue
        if opset < 7 and attr(n, "is_test") != 1:
            continue
        if len(n.input) > 2 and n.input[2]:
            tm = gr.value(n.input[2])
            if tm is None or tm.size != 1 or bool(tm.reshape(-1)[0]):
                continue
        canon[n.output[0]] = n.input[0]
        drop.add(id(n))
        sites.append(_node_label(n))
    _bypass_nodes(gr, canon, drop)
    return sites


def nop_concat_expand_pad(gr):
    """Remove nodes that provably do nothing, consumers then read the node's input: Concat with a single input; Expand
    whose constant shape leaves the input unchanged (rank <= the input's and every dim 1 or equal to the known input dim,
    the _arith_bcast_ok proof: an Expand that broadcasts anything, such as the ones expand-to-matmul rewrites, never
    matches; an all-ones target always matches when the input rank is known and not smaller); Pad in constant mode whose constant pads are all zero. Skipped when the output is a graph output, read
    inside a subgraph or _pinned. Returns the list of site descriptions."""
    opset = _layout_opset(gr) or 0
    protected = _fold_protected(gr)
    cand = []
    for n in gr.nodes:
        if n.domain or not n.output or not n.output[0] or n.output[0] in protected or not n.input or not n.input[0] \
                or n.input[0] == n.output[0]:
            continue
        if n.op_type == "Concat":
            if len(n.input) == 1:
                cand.append((n, "Concat"))
        elif n.op_type == "Expand" and len(n.input) == 2 and gr.value(n.input[0]) is None:
            s = gr.value(n.input[1])
            if s is not None and s.dtype == np.int64 and s.ndim == 1 and s.size and bool(np.all(s >= 1)):
                cand.append((n, "Expand"))
        elif n.op_type == "Pad":
            mode = attr(n, "mode")
            if (mode.decode() if isinstance(mode, bytes) else (mode or "constant")) != "constant":
                continue
            if opset >= 11:
                pads = gr.value(n.input[1]) if len(n.input) > 1 and n.input[1] else None
            else:
                pads = np.array(attr(n, "pads") or attr(n, "paddings") or [], dtype=np.int64)
            if pads is not None and pads.size and not np.any(pads != 0):
                cand.append((n, "Pad"))
    if not cand:
        return []
    shapes = _arith_shapes(gr) if any(k == "Expand" for _, k in cand) else {}
    # ORT's symbolic inference (auto_merge) merges a dynamic dim with the Expand target, so it can prove a real broadcast
    # to be an identity. It is used only when every graph input has fully static dims: then no input symbol can be merged.
    static_inputs = all(d.HasField("dim_value") for i in gr.g.input if i.name not in gr.init
                        for d in i.type.tensor_type.shape.dim) and all(
                            i.type.tensor_type.HasField("shape") for i in gr.g.input if i.name not in gr.init)
    sym = _symbolic_shapes(gr) if static_inputs and any(k == "Expand" for _, k in cand) else {}
    canon, drop, sites = {}, set(), []
    for n, kind in cand:
        if kind == "Expand":
            tgt = [int(d) for d in gr.value(n.input[1])]
            xs = shapes.get(n.input[0])
            if xs is None or any(not isinstance(d, int) for d in xs):  # ONNX inference lost dims
                alt = sym.get(n.input[0])
                if alt is not None and all(isinstance(d, int) for d in alt) and (xs is None or len(alt) == len(xs)):
                    xs = alt
            # an all-ones target keeps every input dim (broadcast of 1 is the identity), whatever the input shape
            if not (_arith_bcast_ok(tgt, xs) or (all(d == 1 for d in tgt) and xs is not None and len(tgt) <= len(xs))):
                continue
        canon[n.output[0]] = n.input[0]
        drop.add(id(n))
        sites.append("%s: %s" % (_node_label(n), kind))
    _bypass_nodes(gr, canon, drop)
    return sites


def fold_conv_mul(gr):
    """Conv * per-output-channel constant -> Conv with scaled weight and bias (default on; --no-fold-conv-mul keeps the
    Mul: the rounding differs from Conv then Mul, by about 1e-6 relative). The Conv has a constant weight (float or float16, rank >= 3), an optional constant bias
    and one consumer, a Mul, and its output is not a graph output, read in a subgraph or _pinned. The Mul's other
    operand is a constant of the weight's dtype that, left-padded with ones to the output rank, is 1 everywhere except the
    channel axis (1 or M): [1,M,1,1], [M,1,1] or a scalar. W[oc] and b[oc] are scaled into new initializers (shared
    originals are never changed; FP16 is computed in FP32 and rounded once); without a bias none is added. The Mul's output
    name is kept and the Mul removed. Returns the list of site descriptions (conv name -> mul name)."""
    protected = _fold_protected(gr)
    pinned = _pinned(gr)
    sites = []
    for conv in list(gr.nodes):
        if conv.op_type != "Conv" or conv.domain or len(conv.output) != 1 or conv.output[0] in protected \
                or len(conv.input) < 2:
            continue
        cons = gr.cons.get(conv.output[0], [])
        if len(cons) != 1 or cons[0].op_type != "Mul" or cons[0].domain or len(cons[0].input) != 2:
            continue
        mul = cons[0]
        if mul.input[0] == mul.input[1] or mul.output[0] in pinned:
            continue
        other = mul.input[1] if mul.input[0] == conv.output[0] else mul.input[0]
        c, w = gr.value(other), gr.value(conv.input[1])
        if c is None or w is None or w.ndim < 3 or c.dtype != w.dtype or w.dtype not in (np.float16, np.float32) \
                or c.ndim > w.ndim:
            continue
        has_bias = len(conv.input) > 2 and conv.input[2]
        b = gr.value(conv.input[2]) if has_bias else None
        oc = w.shape[0]
        if has_bias and (b is None or b.shape != (oc,) or b.dtype != w.dtype):
            continue
        if c.ndim == 1 and c.size == oc and _legacy_broadcast_ok(mul):
            c = c.reshape((oc,) + (1,) * (w.ndim - 2))
        cs = (1,) * (w.ndim - c.ndim) + tuple(c.shape)
        if cs[0] != 1 or any(d != 1 for d in cs[2:]) or cs[1] not in (1, oc):
            continue
        s = np.broadcast_to(c.reshape(cs[1]).astype(np.float32), (oc,))
        new_w = (w.astype(np.float32) * s.reshape((oc,) + (1,) * (w.ndim - 1))).astype(w.dtype)
        base = gr.unique(conv, "_mulfold_w", "_mulfold_b")
        w_name = gr.add_initializer(base + "_mulfold_w", new_w)
        conv.input[1] = w_name
        if has_bias:
            conv.input[2] = gr.add_initializer(base + "_mulfold_b", (b.astype(np.float32) * s).astype(w.dtype))
        gr.cons[conv.output[0]] = []
        conv.output[0] = mul.output[0]
        gr.prod[mul.output[0]] = conv
        gr.nodes.remove(mul)
        sites.append("%s -> %s" % (_node_label(conv), _node_label(mul)))
    gr.reindex()
    return sites


def collapse_conv_affine_chain(gr):
    """Conv followed by two or more per-output-channel constant Add / Sub / Mul / Div nodes, e.g. a BatchNormalization
    written out in inference form ((z - mean) / sqrt(var + eps) * gamma + beta), becomes one Conv whose weight and bias
    carry the whole affine map y = a * z + b (a, b per output channel). Sub and Div keep their order (z must be the first
    input). Each chain node has one consumer (the next node) and is not a graph output or pinned; its other operand is a
    float32 constant that is a scalar or 1 everywhere except the output channel axis. The Conv needs a float32 constant
    weight of rank >= 3 and an optional float32 constant bias of shape [M]. The chain's last output name is kept.
    Returns the list of collapsed sites (conv name -> last node name)."""
    protected = _fold_protected(gr)
    pinned = _pinned(gr)
    sites = []
    ops = ("Add", "Sub", "Mul", "Div")
    for conv in list(gr.nodes):
        if conv.op_type != "Conv" or conv.domain or len(conv.output) != 1 or conv.output[0] in protected \
                or len(conv.input) < 2:
            continue
        w = gr.value(conv.input[1])
        has_bias = len(conv.input) > 2 and bool(conv.input[2])
        b0 = gr.value(conv.input[2]) if has_bias else None
        if w is None or w.dtype != np.float32 or w.ndim < 3 or (has_bias and (b0 is None or b0.dtype != np.float32)):
            continue
        oc = w.shape[0]
        if has_bias and b0.shape != (oc,):
            continue
        a = np.ones(oc, np.float64)
        bb = np.zeros(oc, np.float64)
        chain, cur = [], conv.output[0]
        while True:
            cons = gr.cons.get(cur, [])
            if len(cons) != 1 or cur in protected or cur in pinned:
                break
            n = cons[0]
            if n.op_type not in ops or n.domain not in ("", "ai.onnx") or len(n.input) != 2 or len(n.output) != 1 \
                    or n.input[0] == n.input[1] or n.output[0] in pinned:
                break
            if n.op_type in ("Sub", "Div") and n.input[0] != cur:
                break
            other = n.input[1] if n.input[0] == cur else n.input[0]
            c = gr.value(other)
            if c is None or c.dtype != np.float32 or c.ndim > w.ndim or c.size not in (1, oc):
                break
            if c.ndim == 1 and c.size == oc and _legacy_broadcast_ok(n):
                c = c.reshape((oc,) + (1,) * (w.ndim - 2))
            cs = (1,) * (w.ndim - c.ndim) + tuple(c.shape)
            if cs[0] != 1 or any(d != 1 for d in cs[2:]) or cs[1] not in (1, oc):
                break
            s = np.broadcast_to(c.reshape(-1).astype(np.float64), (oc,))
            if n.op_type == "Mul":
                a, bb = a * s, bb * s
            elif n.op_type == "Add":
                bb = bb + s
            elif n.op_type == "Sub":
                bb = bb - s
            else:
                if np.any(s == 0):
                    break
                a, bb = a / s, bb / s
            chain.append(n)
            cur = n.output[0]
        if len(chain) < 2:
            continue
        new_w = (w.astype(np.float64) * a.reshape((oc,) + (1,) * (w.ndim - 1))).astype(np.float32)
        b_old = b0.astype(np.float64) if has_bias else np.zeros(oc, np.float64)
        new_b = (b_old * a + bb).astype(np.float32)
        base = gr.unique(conv, "_affine_w", "_affine_b")
        w_name = gr.add_initializer(base + "_affine_w", new_w)
        b_name = gr.add_initializer(base + "_affine_b", new_b)
        conv_out = conv.output[0]
        for o in [conv_out] + [x.output[0] for x in chain[:-1]]:
            gr.cons[o] = []
            gr.prod.pop(o, None)
        conv.input[1] = w_name
        if has_bias:
            conv.input[2] = b_name
        else:
            conv.input.append(b_name)
        conv.output[0] = chain[-1].output[0]
        gr.prod[conv.output[0]] = conv
        for n in chain:
            gr.nodes.remove(n)
        sites.append("%s -> %s" % (_node_label(conv), _node_label(chain[-1])))
    gr.reindex()
    return sites

def _legacy_broadcast_ok(node):
    """License for reading a 1-D constant on `node` as a per-channel
    vector: the node itself declares legacy (pre-opset-7) broadcasting —
    attribute broadcast=1 with axis=1, i.e. the constant's single dim
    aligns to axis 1 (the channel axis) of the data input. Modern graphs
    carry neither attribute (numpy broadcasting has no attributes).
    Fail-closed: both attributes must be present with those values."""
    attrs = {}
    for a in node.attribute:
        try:
            attrs[a.name] = a.i
        except Exception:
            pass
    return attrs.get("broadcast") == 1 and attrs.get("axis") == 1


def _affine_vec(gr, c, node, channels):
    """Per-channel (channels,) float64 reading of an affine constant c on
    `node`, or None. Accepts a scalar, a [C] constant under the node's
    legacy-broadcast license, and modern forms that are 1 everywhere
    except the channel axis of a rank-4 feature map."""
    if c is None:
        return None
    if c.size == 1:
        return np.full(channels, float(c.reshape(-1)[0]), np.float64)
    if c.ndim == 1 and c.size == channels:
        if _legacy_broadcast_ok(node):
            return c.astype(np.float64).reshape(channels)
        return None
    if c.ndim > 4:
        return None
    cs = (1,) * (4 - c.ndim) + tuple(c.shape)
    if cs[0] != 1 or any(d != 1 for d in cs[2:]) or cs[1] not in (1, channels):
        return None
    return np.broadcast_to(c.reshape(cs[1]).astype(np.float64), (channels,)).copy()


def fold_affine_through_relu(gr):
    """Affine chain -> Relu -> Conv penetration. A BatchNormalization with
    constant parameters, followed by a constant Mul and a constant Add
    (the Caffe Scale tail), composes into one per-channel affine
    y = K*x + C. When K is positive on every channel the affine commutes
    through the following Relu (Relu(K*x + C) = K * Relu(x + C/K)
    elementwise), K folds into the Conv's input channels, and the chain's
    Add survives in front of the Relu carrying the constant C/K; the BN
    and the Mul are removed. The producer of the BN input is irrelevant
    (Concat / Pool / Conv). Sites whose K has a non-positive channel,
    whose chain shape differs, or whose Relu / Conv are not
    single-consumer are left alone. Rounding-level, like the other
    affine folds. Returns the list of site descriptions."""
    protected = _fold_protected(gr)
    pinned = _pinned(gr)
    sites = []
    for bn in list(gr.nodes):
        if bn.op_type != "BatchNormalization" or bn.domain or len(bn.input) < 5 or len(bn.output) != 1:
            continue
        if bn.output[0] in protected or bn.output[0] in pinned:
            continue
        if any(a.name == "training_mode" and a.i for a in bn.attribute):
            continue
        raw = [gr.value(bn.input[i]) for i in range(1, 5)]
        if any(v is None for v in raw):
            continue
        scale, shift, mean, var = [v.astype(np.float64).reshape(-1) for v in raw]
        nch = len(scale)
        if any(len(v) != nch for v in (shift, mean, var)):
            continue
        eps = 1e-5
        for a in bn.attribute:
            if a.name == "epsilon":
                eps = float(a.f)
        k = scale / np.sqrt(var + eps)
        K = k.copy()
        C = shift - mean * k
        cur = bn.output[0]
        mul = add = None
        add_shape = add_dtype = None
        ok = True
        for want in ("Mul", "Add"):
            cons = gr.cons.get(cur, [])
            if len(cons) != 1:
                ok = False
                break
            n = cons[0]
            if n.op_type != want or n.domain or len(n.input) != 2 or len(n.output) != 1 \
                    or n.input[0] == n.input[1] or n.output[0] in pinned or n.output[0] in protected:
                ok = False
                break
            other = n.input[1] if n.input[0] == cur else n.input[0]
            craw = gr.value(other)
            vec = _affine_vec(gr, craw, n, nch)
            if vec is None:
                ok = False
                break
            if want == "Mul":
                K = K * vec
                C = C * vec
                mul = n
            else:
                C = C + vec
                add = n
                add_shape = tuple(craw.shape)
                add_dtype = craw.dtype
            cur = n.output[0]
        if not ok or mul is None or add is None:
            continue
        cons = gr.cons.get(cur, [])
        if len(cons) != 1:
            continue
        relu = cons[0]
        if relu.op_type != "Relu" or relu.domain or len(relu.output) != 1 \
                or relu.output[0] in pinned or relu.output[0] in protected:
            continue
        cons = gr.cons.get(relu.output[0], [])
        if len(cons) != 1:
            continue
        conv = cons[0]
        if conv.op_type != "Conv" or conv.domain or len(conv.input) < 2 \
                or conv.input[0] != relu.output[0] or conv.output[0] in pinned:
            continue
        w = gr.value(conv.input[1])
        if w is None or w.dtype not in (np.float16, np.float32) or w.ndim < 3:
            continue
        group = 1
        for a in conv.attribute:
            if a.name == "group":
                group = int(a.i)
        in_per = w.shape[1]
        if in_per * group != nch or w.shape[0] % group != 0:
            continue
        if np.any(K <= 0):
            continue
        w64 = w.astype(np.float64)
        wnew = np.empty_like(w64)
        per_out = w.shape[0] // group
        for o in range(w.shape[0]):
            gidx = o // per_out
            seg = K[gidx * in_per:(gidx + 1) * in_per]
            wnew[o] = w64[o] * seg.reshape((in_per,) + (1,) * (w.ndim - 2))
        base = gr.unique(conv, "_rla_w")
        conv.input[1] = gr.add_initializer(base + "_rla_w", wnew.astype(w.dtype))
        new_c = (C / K).astype(add_dtype).reshape(add_shape)
        cbase = gr.unique(add, "_rla_c")
        cname = gr.add_initializer(cbase + "_rla_c", new_c)
        for idx in range(2):
            if add.input[idx] == mul.output[0]:
                add.input[idx] = bn.input[0]
            elif add.input[idx] != bn.input[0]:
                add.input[idx] = cname
        gr.cons[bn.output[0]] = []
        gr.prod.pop(bn.output[0], None)
        gr.cons[mul.output[0]] = []
        gr.prod.pop(mul.output[0], None)
        gr.nodes.remove(bn)
        gr.nodes.remove(mul)
        sites.append("%s -> %s" % (_node_label(bn), _node_label(conv)))
    gr.reindex()
    return sites


_PAD_NONNEG_PRODUCERS = ("Relu", "Sigmoid", "Abs")


def fold_pad_into_conv(gr):
    """Pad -> Conv / MaxPool / AveragePool: the Pad's amounts are added to the node's pads attribute and the Pad is removed
    (--fold-pad-into-conv, default off). The Pad is in constant mode with constant pads (>= 0, none on the batch and
    channel dims, no axes input) and a constant value; its only consumer is the node, reading it as its data input, and its
    output is not a graph output, read in a subgraph or _pinned. The node has auto_pad NOTSET/absent. Value: Conv needs 0
    or none; AveragePool needs 0 or none, count_include_pad = 1 (the zeros are counted, as the Pad did) and ceil_mode 0;
    MaxPool needs -inf, or 0 or none with the Pad input produced by Relu/Sigmoid/Abs (>= 0, so a zero never wins), and
    no Indices output. Returns the list of site descriptions (pad name -> node name)."""
    opset = _layout_opset(gr) or 0
    protected = _fold_protected(gr)
    sites, drop, canon = [], set(), {}
    for n in gr.nodes:
        if n.op_type not in ("Conv", "MaxPool", "AveragePool") or n.domain or not n.input or not n.input[0]:
            continue
        pad = gr.prod.get(n.input[0])
        if pad is None or pad.op_type != "Pad" or pad.domain or id(pad) in drop or not pad.input or not pad.input[0]:
            continue
        pout = pad.output[0]
        if pout in protected or len(gr.cons.get(pout, [])) != 1 or pout in n.input[1:] or pad.input[0] == pout:
            continue
        auto = attr(n, "auto_pad")
        if (auto.decode() if isinstance(auto, bytes) else auto) not in (None, "", "NOTSET"):
            continue
        mode = attr(pad, "mode")
        if (mode.decode() if isinstance(mode, bytes) else (mode or "constant")) != "constant":
            continue
        if opset >= 11:
            if len(pad.input) > 3 and pad.input[3]:
                continue
            pads = gr.value(pad.input[1]) if len(pad.input) > 1 and pad.input[1] else None
            val = gr.value(pad.input[2]) if len(pad.input) > 2 and pad.input[2] else np.float32(0)
        else:
            pads = np.array(attr(pad, "pads") or [], dtype=np.int64)
            val = np.float32(attr(pad, "value") or 0)
        if pads is None or val is None or np.asarray(val).size != 1 or pads.ndim != 1 or pads.size < 6 or pads.size % 2 \
                or np.any(pads < 0):
            continue
        r = pads.size // 2
        sp = r - 2
        if np.any(pads[[0, 1, r, r + 1]] != 0):
            continue
        val = np.asarray(val).reshape(-1)[0]
        if not np.issubdtype(val.dtype, np.floating):
            continue
        ok = False
        if n.op_type == "Conv":
            ok = val == 0
        elif n.op_type == "AveragePool":
            ok = val == 0 and attr(n, "count_include_pad") == 1 and not attr(n, "ceil_mode")
        else:
            src = gr.prod.get(pad.input[0])
            nonneg = src is not None and src.op_type in _PAD_NONNEG_PRODUCERS and not src.domain
            ok = (np.isneginf(val) or (val == 0 and nonneg)) and not (len(n.output) > 1 and n.output[1])
        if not ok:
            continue
        old = attr(n, "pads")
        old = [0] * (2 * sp) if old is None else [int(v) for v in old]
        if len(old) != 2 * sp or len(attr(n, "kernel_shape") or [0] * sp) != sp:
            continue
        add = [int(v) for v in pads[2:r]] + [int(v) for v in pads[r + 2:]]
        if not any(add):
            continue
        new = [a + b for a, b in zip(old, add)]
        for a in list(n.attribute):
            if a.name == "pads":
                n.attribute.remove(a)
        n.attribute.append(helper.make_attribute("pads", new))
        n.input[0] = pad.input[0]
        drop.add(id(pad))
        sites.append("%s -> %s: pads %s" % (_node_label(pad), _node_label(n), new))
    if drop:
        gr.nodes = [n for n in gr.nodes if id(n) not in drop]
    gr.reindex()
    return sites


def _slice_params(gr, n, opset):
    """(starts, ends, axes or None, steps or None) of a standard Slice with constant parameters, else None."""
    if n.op_type != "Slice" or n.domain or len(n.output) != 1 or not n.input or not n.input[0]:
        return None
    if opset < 10:
        starts, ends, axes = attr(n, "starts"), attr(n, "ends"), attr(n, "axes")
        if starts is None or ends is None:
            return None
        return [int(v) for v in starts], [int(v) for v in ends], None if axes is None else [int(v) for v in axes], None
    vals = []
    for k in range(1, 5):
        if k < len(n.input) and n.input[k]:
            v = gr.value(n.input[k])
            if v is None or v.ndim != 1:
                return None
            vals.append([int(x) for x in v])
        else:
            vals.append(None)
    if vals[0] is None or vals[1] is None:
        return None
    return tuple(vals)


def _slice_ranges(params, shape):
    """{axis: (lo, hi)} the Slice keeps of an input with the static shape (indices resolved and clamped, hi >= lo); None
    when a step is not 1, an axis repeats or is out of range."""
    starts, ends, axes, steps = params
    rank = len(shape)
    if len(starts) != len(ends):
        return None
    axes = list(range(len(starts))) if axes is None else [a + rank if a < 0 else a for a in axes]
    if len(axes) != len(starts) or len(set(axes)) != len(axes) or (steps is not None and (len(steps) != len(starts)
                                                                                         or any(s != 1 for s in steps))):
        return None
    out = {}
    for ax, s, e in zip(axes, starts, ends):
        if not 0 <= ax < rank:
            return None
        dim = shape[ax]
        s = min(max(s + dim if s < 0 else s, 0), dim)
        e = min(max(e + dim if e < 0 else e, 0), dim)
        out[ax] = (s, max(s, e))
    return out


def _make_slice(gr, like, x, out, ranges, opset):
    """A Slice of x -> out with explicit non-negative starts/ends on the axes in `ranges` (steps 1); `like` names the
    new initializers."""
    axes = sorted(ranges)
    starts, ends = [ranges[a][0] for a in axes], [ranges[a][1] for a in axes]
    if opset < 10:
        return helper.make_node("Slice", [x], [out], name=like.name, starts=starts, ends=ends, axes=axes)
    base = gr.unique(like, "_merged_starts", "_merged_ends", "_merged_axes")
    ins = [x] + [gr.add_initializer(base + sfx, np.array(v, dtype=np.int64))
                 for sfx, v in (("_merged_starts", starts), ("_merged_ends", ends), ("_merged_axes", axes))]
    return helper.make_node("Slice", ins, [out], name=like.name)



def _slice_ranges_stepped(params, shape):
    """{axis: (lo, hi, step)} the Slice keeps of an input with the static shape (indices resolved and clamped,
    hi >= lo); None when a step is not positive, an axis repeats or is out of range. Companion to
    _slice_ranges for the stepped composition in merge_slices."""
    starts, ends, axes, steps = params
    rank = len(shape)
    if len(starts) != len(ends):
        return None
    axes = list(range(len(starts))) if axes is None else [a + rank if a < 0 else a for a in axes]
    if len(axes) != len(starts) or len(set(axes)) != len(axes):
        return None
    if steps is None:
        steps = [1] * len(starts)
    if len(steps) != len(starts) or any(s <= 0 for s in steps):
        return None
    out = {}
    for ax, s, e, t in zip(axes, starts, ends, steps):
        if not 0 <= ax < rank:
            return None
        dim = shape[ax]
        s = min(max(s + dim if s < 0 else s, 0), dim)
        e = min(max(e + dim if e < 0 else e, 0), dim)
        out[ax] = (s, max(s, e), t)
    return out


def _make_slice_stepped(gr, like, x, out, ranges, opset):
    """A Slice of x -> out whose ranges carry (lo, hi, step); a steps input is emitted only when some
    step differs from 1. `like` names the new initializers."""
    axes = sorted(ranges)
    starts, ends = [ranges[a][0] for a in axes], [ranges[a][1] for a in axes]
    steps = [ranges[a][2] for a in axes]
    if opset < 10:
        return helper.make_node("Slice", [x], [out], name=like.name, starts=starts, ends=ends, axes=axes, steps=steps)
    base = gr.unique(like, "_merged_starts", "_merged_ends", "_merged_axes", "_merged_steps")
    parts = [("_merged_starts", starts), ("_merged_ends", ends), ("_merged_axes", axes)]
    if any(t != 1 for t in steps):
        parts.append(("_merged_steps", steps))
    ins = [x] + [gr.add_initializer(base + sfx, np.array(v, dtype=np.int64))
                 for sfx, v in parts]
    return helper.make_node("Slice", ins, [out], name=like.name)


def merge_slices(gr):
    """Slice(Slice(x)) -> one Slice(x). Both Slices have constant starts/ends/axes and steps all 1 (absent or 1), the first
    one's output has this one consumer (reading it as data) and is not a graph output, read inside a subgraph or _pinned,
    and the two touch the same axes or disjoint axes. x's shape must be fully static (graph annotations plus ONNX shape
    inference), so every start/end is resolved and clamped to its dim before they are combined; the new Slice carries
    explicit non-negative starts/ends (axes ascending, steps absent) and the second Slice's output name. Bit-exact; only
    data is selected. Returns the list of site descriptions (second node name <- first node name)."""
    sites = []
    while True:
        found = _merge_slices_round(gr)
        if not found:
            return sites
        sites += found


def _merge_slices_round(gr):
    """One round of merge_slices: pairs whose nodes are not part of another pair of the same round."""
    opset = _layout_opset(gr) or 0
    protected = _fold_protected(gr)
    cand, used = [], set()
    for n2 in gr.nodes:
        if n2.op_type != "Slice" or n2.domain or not n2.input or n2.input[0] not in gr.prod:
            continue
        n1 = gr.prod[n2.input[0]]
        mid = n2.input[0]
        if n1 is n2 or n1.op_type != "Slice" or n1.domain or mid in protected or len(gr.cons.get(mid, [])) != 1 \
                or mid in n2.input[1:] or not n1.input or not n1.input[0] or n1.input[0] == n2.output[0]:
            continue
        p1, p2 = _slice_params(gr, n1, opset), _slice_params(gr, n2, opset)
        if p1 is not None and p2 is not None and id(n1) not in used and id(n2) not in used:
            used.update((id(n1), id(n2)))
            cand.append((n1, n2, p1, p2))
    if not cand:
        return []
    shapes = _layout_shapes(gr)
    sites, drop, replace = [], set(), {}
    for n1, n2, p1, p2 in cand:
        shape = shapes.get(n1.input[0])
        if shape is None:
            continue
        r1 = _slice_ranges(p1, shape)
        mid_shape = None if r1 is None else [r1[a][1] - r1[a][0] if a in r1 else d for a, d in enumerate(shape)]
        r2 = None if mid_shape is None else _slice_ranges(p2, mid_shape)
        if r1 is not None and r2 is not None and not (set(r1) & set(r2) and set(r1) != set(r2)):
            merged = {}
            for a in set(r1) | set(r2):
                lo1 = r1[a][0] if a in r1 else 0
                lo2, hi2 = r2[a] if a in r2 else (0, mid_shape[a])
                merged[a] = (lo1 + lo2, lo1 + hi2)
            replace[id(n2)] = _make_slice(gr, n2, n1.input[0], n2.output[0], merged, opset)
            drop.add(id(n1))
            sites.append("%s <- %s: %s" % (_node_label(n2), _node_label(n1), {a: list(v) for a, v in sorted(merged.items())}))
            continue
        s1 = _slice_ranges_stepped(p1, shape)
        if s1 is None:
            continue
        mid2 = [((s1[a][1] - s1[a][0] + s1[a][2] - 1) // s1[a][2]) if a in s1 else d for a, d in enumerate(shape)]
        s2 = _slice_ranges_stepped(p2, mid2)
        if s2 is None or (set(s1) & set(s2) and set(s1) != set(s2)):
            continue
        merged = {}
        for a in set(s1) | set(s2):
            if a in s1 and a in s2:
                lo1, hi1, t1 = s1[a]
                lo2, hi2, t2 = s2[a]
                st = lo1 + lo2 * t1
                merged[a] = (st, max(st, min(hi1, lo1 + hi2 * t1)), t1 * t2)
            elif a in s1:
                merged[a] = s1[a]
            else:
                merged[a] = s2[a]
        replace[id(n2)] = _make_slice_stepped(gr, n2, n1.input[0], n2.output[0], merged, opset)
        drop.add(id(n1))
        sites.append("%s <- %s (stepped): %s" % (_node_label(n2), _node_label(n1), {a: list(v) for a, v in sorted(merged.items())}))
    gr.nodes = [replace.get(id(n), n) for n in gr.nodes if id(n) not in drop]
    gr.reindex()
    return sites


def slices_to_split(gr):
    """>= 3 Slices of one tensor on one axis that exactly tile it become one Split (--slices-to-split, default off). Each
    Slice has constant parameters naming a single axis with step 1, the tensor's shape is fully static, and the distinct
    resolved ranges, sorted, cover [0, dim) with no gap, overlap or empty piece (at least 3 pieces); the Slice outputs are
    none _pinned. Slices that resolve to the same range (e.g. [8:11] and [8:INT_MAX] of a dim of 11) share one Split output:
    the first one's name is the Split output and readers of the others are rewired to it (a duplicate that is a graph
    output or read inside a subgraph keeps its name through an Identity). The Split sits where the first Slice was, and the
    sizes go in the `split` attribute (opset < 13) or a constant int64 second input (opset >= 13). A group that does not
    tile exactly is left alone. Returns the list of site descriptions."""
    opset = _layout_opset(gr) or 0
    pinned = _pinned(gr)
    kept_names = {o.name for o in gr.g.output} | subgraph_refs(gr)
    groups = collections.defaultdict(list)
    for n in gr.nodes:
        p = _slice_params(gr, n, opset)
        if p is not None and n.output[0] not in pinned and len(p[0]) == 1:
            groups[n.input[0]].append((n, p))
    cand = {x: g for x, g in groups.items() if len(g) >= 3}
    if not cand:
        return []
    shapes = _layout_shapes(gr)
    order = {id(n): k for k, n in enumerate(gr.nodes)}
    sites, drop, replace, canon = [], set(), {}, {}
    for x, g in cand.items():
        shape = shapes.get(x)
        if shape is None:
            continue
        by_axis = collections.defaultdict(lambda: collections.defaultdict(list))
        for n, p in g:
            r = _slice_ranges(p, shape)
            if r is not None and len(r) == 1:
                (ax, rng), = r.items()
                by_axis[ax][rng].append(n)
        for ax, pieces in sorted(by_axis.items()):
            ranges = sorted(pieces)
            pos, tiled = 0, True
            for lo, hi in ranges:
                if lo != pos or hi <= lo:
                    tiled = False
                    break
                pos = hi
            if len(ranges) < 3 or not tiled or pos != shape[ax]:
                continue
            members = {r: sorted(pieces[r], key=lambda n: order[id(n)]) for r in ranges}
            allnodes = [n for r in ranges for n in members[r]]
            first = min(allnodes, key=lambda n: order[id(n)])
            sizes = np.array([hi - lo for lo, hi in ranges], dtype=np.int64)
            outs = [members[r][0].output[0] for r in ranges]
            if opset < 13:
                sp = helper.make_node("Split", [x], outs, name=first.name, axis=ax, split=[int(v) for v in sizes])
            else:
                base = gr.unique(first, "_split_sizes")
                sp = helper.make_node("Split", [x, gr.add_initializer(base + "_split_sizes", sizes)], outs,
                                      name=first.name, axis=ax)
            new_nodes = [sp]
            for r in ranges:
                for dup in members[r][1:]:
                    if dup.output[0] in kept_names:
                        new_nodes.append(helper.make_node("Identity", [members[r][0].output[0]], [dup.output[0]],
                                                          name=gr.unique(dup, "_split_dup") + "_split_dup"))
                    else:
                        canon[dup.output[0]] = members[r][0].output[0]
            replace[id(first)] = new_nodes
            drop.update(id(n) for n in allnodes)
            sites.append("%s: axis %d of %s -> %s%s" % (x, ax, shape, [int(v) for v in sizes],
                                                        " (%d duplicate slices merged)" % (len(allnodes) - len(ranges))
                                                        if len(allnodes) > len(ranges) else ""))
    nodes = []
    for n in gr.nodes:
        if id(n) in replace:
            nodes.extend(replace[id(n)])
        elif id(n) not in drop:
            nodes.append(n)
    for n in nodes:
        for k, i in enumerate(n.input):
            if i in canon:
                n.input[k] = canon[i]
    gr.nodes = nodes
    gr.reindex()
    return sites


_ARITH_DTYPES = (np.float16, np.float32, np.float64, np.int32, np.int64)






def _arith_bcast_ok(cshape, xshape):
    """broadcast(init.shape, x.shape) == x.shape, proven: every init dim is 1 or equals a known x dim, rank(init) <= rank(x).
    A scalar initializer is the only proof when x's shape is unknown."""
    if xshape is None:
        return len(cshape) == 0
    if len(cshape) > len(xshape):
        return False
    for k in range(1, len(cshape) + 1):
        if cshape[-k] != 1 and xshape[-k] != cshape[-k]:
            return False
    return True


def _arith_provenance(gr, inits):
    """Output tensors derived from Shape/ConstantOfShape without any runtime input (the P1 shape-gated constant
    subgraphs, fenced out of this pass by the scope's precedence rule)."""
    klass = {i.name: "R" for i in gr.g.input if i.name not in inits}
    klass.update({nm: "C" for nm in inits})
    for n in gr.nodes:
        ins = [i for i in n.input if i]
        has_sub = any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute)
        if n.op_type == "Constant":
            k = "C"
        elif n.op_type in ("Shape", "ConstantOfShape"):
            k = "S"
        elif has_sub or not ins:
            k = "R"
        else:
            cl = [klass.get(i, "R") for i in ins]
            k = "R" if "R" in cl else ("S" if "S" in cl else "C")
        for o in n.output:
            if o:
                klass[o] = k
    return klass


def arith_identities(gr):
    """--arith-identities: Mul(x, ones) / Mul(ones, x) / Div(x, ones) with a constant all-ones operand (initializer or
    Constant node) and a non-constant other operand are bypassed; consumers are rewired to x. Div's ones must be the
    second input. Only when broadcast(ones.shape, x.shape) == x.shape is proven, so the broadcast_concat Muls (which
    change the shape) never match. Graph outputs, pinned tensors, subgraph-referenced tensors, P1 shape-gated nodes
    and the pin's own *_bcast Muls are left alone. Float and int32/int64 only. Returns Counter(op_type)."""
    gr.reindex()
    eliminate_dead(gr)
    shapes = _arith_shapes(gr)
    inits = set(gr.init)
    klass = _arith_provenance(gr, inits)
    protected = {o.name for o in gr.g.output} | _pinned(gr) | subgraph_refs(gr)
    canon, keep, removed = {}, [], collections.Counter()
    for n in gr.nodes:
        for k, x in enumerate(n.input):
            if x in canon:
                n.input[k] = canon[x]
        if n.op_type in ("Mul", "Div") and not n.domain and len(n.input) == 2 and len(n.output) == 1 and n.output[0] \
                and n.output[0] not in protected and not n.name.endswith("_bcast") and klass.get(n.output[0]) != "S":
            vals = [gr.value(i) for i in n.input]
            isconst = [v is not None for v in vals]
            slots = [1] if n.op_type == "Div" else [0, 1]
            for sl in slots:
                if isconst[sl] and not isconst[1 - sl] and n.input[1 - sl] != n.output[0] \
                        and vals[sl].dtype.type in _ARITH_DTYPES and vals[sl].size \
                        and bool(np.all(vals[sl] == 1)) and _arith_bcast_ok(list(vals[sl].shape), shapes.get(n.input[1 - sl])):
                    canon[n.output[0]] = n.input[1 - sl]
                    removed[n.op_type] += 1
                    break
            else:
                keep.append(n)
            continue
        keep.append(n)
    for n in keep:
        for k, x in enumerate(n.input):
            n.input[k] = _chase(canon, x)
    gr.nodes = keep
    gr.reindex()
    return removed


_STD_OPS = None


def _is_std(n):
    """True for an op with an ONNX schema; empty-domain ops without one are plugins."""
    global _STD_OPS
    if _STD_OPS is None:
        import onnx.defs
        _STD_OPS = {s.name for s in onnx.defs.get_all_schemas() if s.domain == ""}
    return n.domain in ("", "ai.onnx") and n.op_type in _STD_OPS



def _unfoldable_external(gr):
    """Lazy path: the external initializers a constant fold must not read. A tensor is usable when it can be fetched
    and is at most LAZY_FOLD_MAX_TENSOR bytes."""
    if not gr.lazy:
        return set()
    return {name for name, t in gr.init.items()
            if _is_ext(t) and (_ext_nbytes(t) > LAZY_FOLD_MAX_TENSOR or gr.tensor_array(t) is None)}


REF_FOLD_MAX_ELEMS = 1 << 16  # reference-evaluator (opset > 15) constant folds: larger outputs are not folded
SF_MAX_ELEMS = 1024        # --shapefold guard: tensor-valued products above this many elements ...
SF_MAX_BYTES = 4096        # ... or this many bytes are not materialised by a fold that A newly enabled
SF_MAX_ROUNDS = 64
RANGE_MAX_ELEMS = 1024     # --rangefold: a Range longer than this many elements or ...
RANGE_MAX_BYTES = 8192     # ... this many bytes is not materialised
_SF_SMALL_OPS = {"Shape", "Gather", "GatherElements", "Unsqueeze", "Squeeze", "Cast", "Identity", "Concat", "Slice",
                 "Add", "Sub", "Mul", "Div", "Neg", "Abs", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual",
                 "Not", "And", "Or", "Where", "Min", "Max", "Mod", "Floor", "Ceil", "Sign", "ReduceProd", "ReduceSum",
                 "ReduceMax", "ReduceMin", "Size", "Flatten"}


def _reference_evaluator():
    """The ONNX reference evaluator (onnx >= 1.13) as run(model_proto, outputs) -> arrays; used by the B3a fallback."""
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        raise RuntimeError("onnx.reference is not available")

    def run(sub, names):
        return ReferenceEvaluator(sub).run(names, {})
    return "onnx.reference", run


def _probe_ort(probe, names):
    """Values of `names` from onnxruntime in a child process. Returns the arrays, None when onnxruntime is not usable (the
    caller falls back to the reference evaluator), or False when the child crashed (a hazard was reached)."""
    import subprocess, tempfile
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return None
    with tempfile.TemporaryDirectory() as td:
        mp, op = os.path.join(td, "probe.onnx"), os.path.join(td, "vals.npz")
        with open(mp, "wb") as f:
            f.write(probe.SerializeToString())
        code = ("import sys, numpy as np, onnxruntime as ort\n"
                "so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL\n"
                "sess = ort.InferenceSession(sys.argv[1], so, providers=['CPUExecutionProvider'])\n"
                "import json; names = json.loads(sys.argv[3])\n"
                "np.savez(sys.argv[2], **{'v%d' % i: v for i, v in enumerate(sess.run(names, {}))})\n")
        try:
            r = subprocess.run([sys.executable, "-c", code, mp, op, json.dumps(names)], capture_output=True, timeout=600)
        except subprocess.TimeoutExpired:
            return False
        if r.returncode != 0 or not os.path.exists(op):
            return False if r.returncode < 0 or b"Fatal" in r.stderr or b"SIGFPE" in r.stderr else None
        with np.load(op) as z:  # close before TemporaryDirectory cleanup: on FUSE an open deleted
            vals = [z["v%d" % i] for i in range(len(names))]  # file becomes .fuse_hidden* and rmdir fails Errno 39
        return vals


def _int_divmod_hazards(sub):
    """Names of the Div/Mod outputs of the fold model `sub` that onnxruntime cannot evaluate: an integer divisor of 0, or
    int32/int64 MIN / -1, raise SIGFPE (x86 idiv) and kill the process. Operand values come from the reference
    evaluator; if they cannot be computed the node counts as a hazard. Empty set when sub has no Div/Mod."""
    targets = [n for n in sub.graph.node if n.op_type in ("Div", "Mod") and not n.domain and len(n.input) == 2]
    if not targets:
        return set()
    names = list(dict.fromkeys(i for n in targets for i in n.input))
    probe = onnx.ModelProto()
    probe.CopyFrom(sub)
    del probe.graph.output[:]
    probe.graph.output.extend(helper.make_empty_tensor_value_info(i) for i in names)
    # the reference evaluator runs every node of the graph (pure-python Resize / Conv are minutes long): keep only the
    # nodes the Div/Mod operands depend on
    prod = {o: n for n in probe.graph.node for o in n.output}
    need, stack, seen = set(), list(names), set()
    while stack:
        n = prod.get(stack.pop())
        if n is not None and id(n) not in seen:
            seen.add(id(n))
            need.add(n.name + "\0" + (n.output[0] if n.output else ""))
            stack.extend(n.input)
    keep = [n for n in probe.graph.node if n.name + "\0" + (n.output[0] if n.output else "") in need]
    ordered = sorted(keep, key=lambda n: n.op_type != "Constant")
    del probe.graph.node[:]
    probe.graph.node.extend(ordered)
    # onnxruntime evaluates the operands much faster than the pure-python reference (Resize on large constants takes
    # minutes there). It runs in a child process: an integer Div by zero inside onnxruntime raises SIGFPE, and a crashed
    # child means every target counts as a hazard (the fold is then skipped, which leaves the graph unchanged).
    fast = _probe_ort(probe, names)
    if fast is False:
        return {o for n in targets for o in n.output}
    try:
        vals = dict(zip(names, (np.asarray(v) for v in (fast if fast is not None
                                                        else _reference_evaluator()[1](probe, names)))))
    except Exception:
        return {o for n in targets for o in n.output}
    bad = set()
    for n in targets:
        a, b = vals[n.input[0]], vals[n.input[1]]
        if not np.issubdtype(b.dtype, np.integer):
            continue
        if np.any(b == 0) or (np.issubdtype(b.dtype, np.signedinteger) and np.any(b == -1)
                              and np.any(a == np.iinfo(a.dtype).min)):
            bad.update(n.output)
    return bad


def _sf_numel(gr, name):
    if name in gr.init:
        return _t_numel(gr.init[name])
    v = gr.const.get(name)
    return None if v is None else int(v.size)


def _sf_out_size(gr, n, ins):
    """(elements, bytes) of the largest output of node n whose inputs are all sources, from ONNX shape inference on a
    one-node model (small sources inline with their values, large ones as typed inputs); None when not inferable."""
    opset = max([o.version for o in gr.model.opset_import if o.domain in ("", "ai.onnx")] or [15])
    m = onnx.ModelProto()
    m.ir_version = min(gr.model.ir_version, 8)
    m.opset_import.add(domain="", version=opset)
    m.graph.name = "size"
    for i in dict.fromkeys(ins):
        numel = _sf_numel(gr, i)
        if numel is None:
            return None
        if i in gr.init:
            dtype, dims = gr.init[i].data_type, list(gr.init[i].dims)
        else:
            arr = gr.const[i]
            dtype, dims = helper.np_dtype_to_tensor_dtype(arr.dtype), list(arr.shape)
        if numel <= SF_MAX_ELEMS:
            arr = gr.value(i)
            if arr is None:
                return None
            m.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), i))
        else:
            m.graph.input.append(helper.make_tensor_value_info(i, dtype, dims))
    m.graph.node.add().CopyFrom(n)
    for o in n.output:
        m.graph.output.append(helper.make_empty_tensor_value_info(o))
    try:
        inf = onnx.shape_inference.infer_shapes(m, data_prop=True)
    except Exception:
        return None
    vis = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.output)}
    worst = (0, 0)
    for o in n.output:
        v = vis.get(o)
        if v is None or not v.type.tensor_type.HasField("shape") or not v.type.tensor_type.elem_type:
            return None
        dims = v.type.tensor_type.shape.dim
        if not all(d.HasField("dim_value") for d in dims):
            return None
        numel = 1
        for d in dims:
            numel *= d.dim_value
        try:
            size = numel * np.dtype(helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type)).itemsize
        except Exception:
            return None
        worst = max(worst, (numel, size))
    return worst


def _sf_guard(gr, n, ins, srcs, fold_out, taint_out):
    """Large-tensor guard for a fold node that depends on an A-created initializer. Returns 'ok', 'skip' (tensor-valued
    product above SF_MAX_ELEMS / SF_MAX_BYTES or of unknown size: not materialised) or 'defer' (an input is a fold
    product of unknown size: decided once that product is an initializer, in a later fold batch)."""
    if any(i in fold_out and i not in taint_out for i in ins):
        return "defer"
    small = all(i in taint_out or ((_sf_numel(gr, i) is not None) and _sf_numel(gr, i) <= SF_MAX_ELEMS) for i in ins)
    if n.op_type in _SF_SMALL_OPS and small:
        return "ok"
    if any(i in fold_out for i in ins):
        return "defer"
    size = _sf_out_size(gr, n, ins)
    if size is None or size[0] > SF_MAX_ELEMS or size[1] > SF_MAX_BYTES:
        return "skip"
    return "ok"


def _range_input_values(gr, ins, srcs, fold, fold_out):
    """Values of a Range's inputs; an input that is a product of the current fold set is computed from its ancestors in
    the fold set on a small model with the reference evaluator (nothing is added to the graph). None when unavailable."""
    need = [i for i in ins if i in fold_out and i not in srcs]
    got = {}
    if need:
        names, anc = set(need), []
        for m in reversed(fold):
            if any(o in names for o in m.output):
                anc.append(m)
                names.update(i for i in m.input if i)
        anc.reverse()
        made = {o for m in anc for o in m.output}
        leaves = {i for m in anc for i in m.input if i and i not in made}
        sub = onnx.ModelProto()
        sub.ir_version = min(gr.model.ir_version, 8)
        sub.opset_import.add(domain="", version=max([o.version for o in gr.model.opset_import
                                                     if o.domain in ("", "ai.onnx")] or [15]))
        sub.graph.name = "rangein"
        for k in leaves:
            if k in gr.init:
                t = gr.init[k]
                sub.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(gr.tensor_array(t)), k)
                                             if _is_ext(t) else t)
        sub.graph.node.extend(n for n in gr.nodes if n.op_type == "Constant" and n.output[0] in leaves)
        sub.graph.node.extend(anc)
        sub.graph.output.extend(helper.make_empty_tensor_value_info(o) for o in need)
        try:
            got = dict(zip(need, _reference_evaluator()[1](sub, need)))
        except Exception:
            return None
    return [got[i] if i in got else gr.value(i) for i in ins]


def _range_fence(gr, n, ins, srcs, fold, fold_out):
    """--rangefold fences for a Range whose inputs are all constant. Returns None (fold) or the skip reason. The length is
    computed by exact integer ceil-div, from the input values, before anything is materialised."""
    if len(ins) != 3 or len(n.output) != 1:
        return "arity"
    vals = _range_input_values(gr, ins, srcs, fold, fold_out)
    if vals is None or any(v is None for v in vals):
        return "input-unreadable"
    arrs = [np.asarray(v) for v in vals]
    if any(a.dtype != arrs[0].dtype or a.dtype not in (np.int32, np.int64) for a in arrs):
        return "dtype"
    if any(a.size != 1 for a in arrs):
        return "non-scalar"
    start, limit, delta = (int(a.reshape(-1)[0]) for a in arrs)
    if delta == 0:
        return "delta-zero"
    cnt = max(-((start - limit) // delta), 0)
    if cnt > RANGE_MAX_ELEMS or cnt * arrs[0].dtype.itemsize > RANGE_MAX_BYTES:
        return "volume-cap"
    o = n.output[0]
    if o in {v.name for v in gr.g.output}:
        return "graph-output"
    if o in gr.init or o in gr.graph_inputs or sum(1 for m in gr.nodes for x in m.output if x == o) > 1:
        return "name-collision"
    return None


def _fold_standard(gr):
    """Lazy path: the fold runs in batches so each onnxruntime session pulls at most LAZY_FOLD_TOTAL external bytes
    into memory; every batch's roots become initializers that later batches read as sources. Eager path: one batch."""
    done, first = [], True
    while True:
        gr.sf_deferred = False
        batch = _fold_standard_batch(gr, first)
        first = False
        if batch is None:
            continue
        if not batch:
            return done
        done += batch
        if not gr.lazy and not gr.sf_deferred:
            return done


def _fold_evaluator():
    """onnxruntime (CPU, no graph optimization) when installed, else the ONNX reference evaluator (onnx >= 1.13), so the
    rewrite also runs on hosts without onnxruntime (e.g. the buildserver). Returns run(model_proto, outputs) -> arrays."""
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
    if ort is not None:
        def run(sub, names):
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sess = ort.InferenceSession(sub.SerializeToString(), so, providers=["CPUExecutionProvider"])
            return sess.run(names, {})
        return "onnxruntime", run
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        raise SystemExit("constant fold needs onnxruntime or onnx >= 1.13 (onnx.reference)")

    def run(sub, names):
        return ReferenceEvaluator(sub).run(names, {})
    return "onnx.reference", run


RANDOM_REFUSE_OPS = {"RandomUniform", "RandomUniformLike", "RandomNormal", "RandomNormalLike", "Multinomial", "Bernoulli"}


def _random_refusal(gr, n):
    """Op type if n draws random numbers and must never be folded (baked draw), else None. Dropout counts only in a
    statically stochastic mode: a constant-True training_mode input, or the opset-1 attribute is_test == 0."""
    if n.domain not in ("", "ai.onnx"):
        return None
    if n.op_type in RANDOM_REFUSE_OPS:
        return n.op_type
    if n.op_type != "Dropout":
        return None
    if any(a.name == "is_test" and a.i == 0 for a in n.attribute):
        return n.op_type
    if len(n.input) > 2 and n.input[2]:
        v = gr.value(n.input[2])
        if v is None and n.input[2] in gr.prod and gr.prod[n.input[2]].op_type == "Constant":
            t, _ = _constant_tensor(gr.prod[n.input[2]])
            v = numpy_helper.to_array(t) if t is not None else None
        if v is not None and np.size(v) == 1 and bool(np.reshape(v, -1)[0]):
            return n.op_type
    return None


_SAME_TYPE_OPS = {"MatMul", "Add", "Sub", "Mul", "Div", "Gemm", "Max", "Min", "Sum", "Mean", "Concat", "Mod"}


def _mixed_dtype_nodes(fold, types):
    """Nodes of a fold set whose inputs (one ONNX type parameter) carry different known element types."""
    out = []
    for n in fold:
        if n.op_type in _SAME_TYPE_OPS and n.domain in ("", "ai.onnx"):
            ts = {types.get(i) for i in n.input if i}
            ts.discard(None)
            ts.discard(0)
            if len(ts) > 1:
                out.append(n)
    return out


def _fold_standard_batch(gr, first=True):
    """Evaluate every maximal all-constant subgraph of standard ops (sources: initializers and Constant outputs) with
    _fold_evaluator() and replace each root by an initializer. Returns the folded node names."""
    import onnx.defs
    opset = max([o.version for o in gr.model.opset_import if o.domain in ("", "ai.onnx")] or [15])

    def stable(n):
        """The installed onnxruntime stops at opset 15. Beyond it, fold an op only if its definition at 15 accepts the
        node as written (same attributes and input count) and no newer attribute value (ScatterND max/min) is used."""
        if opset <= 15:
            return True
        try:
            s15 = onnx.defs.get_schema(n.op_type, 15, "")
        except Exception:
            return True
        if onnx.defs.get_schema(n.op_type, opset, "").since_version == s15.since_version:
            return True
        names = {a.name for a in n.attribute}
        if not names <= set(s15.attributes) or len([i for i in n.input if i]) > s15.max_input:
            return False
        return not any(a.name == "reduction" and a.s in (b"max", b"min") for a in n.attribute)

    all_sources = set(gr.init) | {n.output[0] for n in gr.nodes if n.op_type == "Constant" and _is_std(n)}
    sources = all_sources - _unfoldable_external(gr) - gr.fold_blocked

    def candidates(srcs):
        fold, fold_out, taint_out, ref_ids = [], set(), set(), set()
        changed = True
        while changed:
            changed = False
            for n in gr.nodes:
                if n.op_type == "Constant" or n.op_type in FOLD_DENY or n in fold or not _is_std(n) \
                        or any(o in gr.fold_skipped for o in n.output):
                    continue
                unstable = not stable(n)
                if unstable and not gr.b3a:
                    continue
                ins = [i for i in n.input if i]
                if not ins or any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
                    continue
                rnd = _random_refusal(gr, n)
                if rnd:
                    if not any(o in gr.fold_skipped for o in n.output):
                        gr.stats["skipped: random op " + rnd] += 1
                    gr.fold_skipped.update(o for o in n.output if o)
                    continue
                if all(i in srcs or i in fold_out for i in ins):
                    if gr.rangefold and n.op_type == "Range" and n.domain in ("", "ai.onnx"):
                        verdict = _range_fence(gr, n, ins, srcs, fold, fold_out)
                        if verdict:
                            gr.fold_skipped.update(n.output)
                            gr.rangefold_skips[verdict] += 1
                            continue
                    if gr.sf_guard and any(i in gr.sf_taint or i in taint_out for i in ins):
                        verdict = _sf_guard(gr, n, ins, srcs, fold_out, taint_out)
                        if verdict == "defer":
                            gr.sf_deferred = True
                            continue
                        if verdict == "skip":
                            gr.fold_skipped.update(n.output)
                            gr.stats["shapefold guard: large or unsizable tensor-valued fold skipped"] += 1
                            continue
                        taint_out.update(n.output)
                    if unstable:
                        # reference-evaluator folds run in pure Python: a large output is left in the graph (ORT runs
                        # it at inference; the graph is then exactly the unfolded one)
                        big = [o for o in n.output if (lambda s: s and all(isinstance(d, int) and d > 0 for d in s)
                                                       and int(np.prod(s)) > REF_FOLD_MAX_ELEMS)(gr.shape(o))]
                        if big:
                            gr.fold_skipped.update(n.output)
                            gr.stats["reference fold skipped: output above %d elements" % REF_FOLD_MAX_ELEMS] += 1
                            continue
                        ref_ids.add(id(n))
                    fold.append(n)
                    fold_out.update(n.output)
                    changed = True
        return fold, fold_out, taint_out, ref_ids

    fold, fold_out, taint_out, ref_ids = candidates(sources)
    if gr.lazy and first and sources != all_sources:
        gr.stats["fold candidates skipped (external tensor not fetchable or over the per-tensor fold limit)"] += \
            len(candidates(all_sources)[0]) - len(fold)
    if gr.lazy and fold:
        # fold is in topological order; take the longest prefix within the per-session external byte budget
        batch, made, pulled = [], set(), {}
        for n in fold:
            add = {i: _ext_nbytes(gr.init[i]) for i in n.input
                   if i in gr.init and _is_ext(gr.init[i]) and i not in made and i not in pulled}
            if batch and sum(pulled.values()) + sum(add.values()) > LAZY_FOLD_TOTAL:
                break
            if not batch and sum(add.values()) > LAZY_FOLD_TOTAL:
                gr.fold_blocked.add(max(add, key=lambda k: (add[k], k)))
                gr.stats["fold candidates skipped (external tensor not fetchable or over the per-tensor fold limit)"] += 1
                return None
            batch.append(n)
            made.update(n.output)
            pulled.update(add)
        fold = batch
        fold_out = made
    if not fold:
        return []
    use_ref = False
    while True:
        ids = {id(n) for n in fold}
        outer = subgraph_refs(gr) | {o.name for o in gr.g.output}
        roots = []
        for n in fold:
            for o in n.output:
                if o and (o in outer or any(id(c) not in ids for c in gr.cons.get(o, []))):
                    roots.append(o)
        need = {i for n in fold for i in n.input if i and i not in fold_out}
        sub = onnx.ModelProto()
        sub.ir_version = min(gr.model.ir_version, 8)
        sub.opset_import.add(domain="", version=opset)
        sub.graph.name = "fold"
        sub.graph.initializer.extend(t for k, t in gr.init.items() if k in need)
        ext_in_sub = [t for t in sub.graph.initializer if _is_ext(t)]
        sub.graph.node.extend(n for n in gr.nodes if n.op_type == "Constant" and n.output[0] in need)
        sub.graph.node.extend(fold)
        sub.graph.output.extend(helper.make_empty_tensor_value_info(o) for o in roots)
        typed = onnx.shape_inference.infer_shapes(sub)
        types = {v.name: v.type.tensor_type.elem_type for v in typed.graph.value_info}
        mismatched = _mixed_dtype_nodes(fold, dict(types, **{t.name: t.data_type for t in typed.graph.initializer}))
        if mismatched:
            # the source itself feeds one type parameter two element types (ORT refuses to load it): never fold it
            for n in mismatched:
                print("NOTE constant fold: %s %s has inputs of different element types, skipped" % (n.op_type, n.name))
                gr.fold_skipped.update(o for o in n.output if o)
                gr.stats["constant fold nodes skipped (mixed input element types)"] += 1
            return None if gr.lazy else _fold_standard_batch(gr, first)
        del sub.graph.output[:]
        bad = [o for o in roots if not types.get(o)]
        if (bad or any(id(n) in ref_ids for n in fold)) and \
                any(n.op_type == "Resize" for n in fold):
            # The reference evaluator runs Resize in pure Python and
            # its interpolation is pathologically slow even at moderate
            # sizes (measured: an identity Resize on [1,768,24,24]
            # never returns). Drop Resize nodes and their fold-set
            # descendants; their ancestors become roots, and the rest
            # of the batch still folds.
            dropped = {o for n in fold if n.op_type == "Resize" for o in n.output if o}
            for n in fold:
                if any(i in dropped for i in n.input) or any(o in dropped for o in n.output):
                    dropped.update(n.output)
            gr.fold_skipped.update(o for o in dropped if o)
            gr.stats["reference fold: Resize nodes kept unfolded"] += 1
            fold = [n for n in fold if not any(o in dropped for o in n.output)]
            fold_out = {o for n in fold for o in n.output}
            if not fold:
                return []
            continue
        if not bad:
            break
        # The reference evaluator returns typed results, so no element type is needed up front
        # (2026-12-24: this fallback is unconditional; it was gated on gr.b3a, i.e. --constelim,
        # which left every un-inferable constant subgraph unfolded under the default pipeline).
        use_ref = True
        gr.stats["fold sets with an un-inferable root type sent to the reference evaluator"] += 1
        break
        # A root whose type cannot be inferred stays unfolded together with its fold-set descendants; its fold-set
        # ancestors remain foldable (they become roots, feeding the kept node).
        dropped = set(bad)
        for o in bad:
            print("NOTE constant fold: cannot infer the element type of %s, skipped" % o)
            gr.fold_skipped.add(o)
            gr.stats["constant fold roots skipped (element type cannot be inferred)"] += 1
        for n in fold:
            if any(i in dropped for i in n.input) or any(o in dropped for o in n.output):
                dropped.update(n.output)
        fold = [n for n in fold if not any(o in dropped for o in n.output)]
        fold_out = {o for n in fold for o in n.output}
        if not fold:
            return None if gr.lazy else []
    use_ref = use_ref or any(id(n) in ref_ids for n in fold)
    for o in roots:
        sub.graph.output.append(helper.make_tensor_value_info(o, types[o], None) if types.get(o)
                                else helper.make_empty_tensor_value_info(o))
    sub.opset_import[0].version = opset if use_ref else min(15, opset)
    if ext_in_sub:
        inl = [numpy_helper.from_array(np.ascontiguousarray(gr.tensor_array(t)), t.name) if _is_ext(t) else t
               for t in sub.graph.initializer]
        del sub.graph.initializer[:]
        sub.graph.initializer.extend(inl)
    hazard = _int_divmod_hazards(sub)
    if hazard:
        gr.fold_skipped.update(hazard)
        gr.stats["skipped: integer Div/Mod by zero or MIN/-1"] += len(hazard)
        return _fold_standard_batch(gr, first)
    if use_ref:
        engine, evaluate = _reference_evaluator()
        try:
            values = evaluate(sub, roots)
        except Exception as e:
            blocked = [o for n in fold if id(n) in ref_ids for o in n.output] or \
                [o for o in roots if not types.get(o)] or roots
            print("NOTE constant fold: reference evaluator failed (%s: %s); skipped %s" % (type(e).__name__, str(e)[:80], blocked[:3]))
            gr.fold_skipped.update(blocked)
            gr.stats["B3a reference evaluator failures (roots skipped)"] += 1
            return None
        gr.stats["B3a nodes folded via the reference evaluator"] += len(fold)
    else:
        engine, evaluate = _fold_evaluator()
        values = evaluate(sub, roots)
    gr.stats["constant fold evaluator: " + engine] = 1
    if gr.b3a or gr.sf_guard:
        gr.stats["fold batches evaluated by " + engine] += 1
    # np.ascontiguousarray promotes a 0-d result to shape [1]: kept for every root the baseline would also fold; the
    # products of A-derived or reference-evaluator folds keep their exact rank.
    exact = set(gr.sf_taint) | {o for o in roots if not types.get(o)}
    for n in fold:
        if id(n) in ref_ids or any(i in exact or i in taint_out for i in n.input):
            exact.update(n.output)
    vals = {o: np.asarray(v) for o, v in zip(roots, values)}
    oversized = {o for o in roots if vals[o].nbytes > FOLD_MAX_TENSOR_BYTES}
    keep = set()
    if oversized:
        prod = {}
        for n in fold:
            for oo in n.output:
                prod[oo] = n
        stack = [o for o in oversized if o in prod]
        seen = set(stack)
        while stack:
            t = stack.pop()
            keep.add(id(prod[t]))
            for i in prod[t].input:
                if i in prod and i not in seen:
                    seen.add(i)
                    stack.append(i)
        for o in sorted(oversized):
            print("NOTE constant fold: %s evaluated to %d bytes (budget %d), kept unfolded" % (o, int(vals[o].nbytes), FOLD_MAX_TENSOR_BYTES))
            gr.fold_skipped.add(o)
            gr.stats["constant fold roots skipped (materialised size over budget)"] += 1
    for o, v in zip(roots, values):
        if o in oversized:
            continue
        v = np.asarray(v)
        v = v if v.ndim == 0 else np.ascontiguousarray(v)
        gr.add_initializer(o, v)
        if o in taint_out:
            gr.sf_taint.add(o)
    gr.nodes = [n for n in gr.nodes if id(n) not in ids or id(n) in keep]
    gr.reindex()
    return [n.name for n in fold if id(n) not in keep]


def fold_constants(gr):
    """Constant folding: the standard-op fold over the graph.
    Returns (folded standard node names, [])."""
    std = _fold_standard(gr)
    return std, []


_SF_SKIP_ORDER = ("protected", "through-plugin", "dynamic-dim", "zero-dim", "rank0", "empty-slice", "infer-fail")


def _subgraph_outputs(gr):
    outs, stack = set(), []
    for n in gr.nodes:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                stack.append(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                stack.extend(a.graphs)
    while stack:
        sg = stack.pop()
        outs.update(o.name for o in sg.output)
        for m in sg.node:
            for a in m.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    stack.append(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    stack.extend(a.graphs)
    return outs





# ==== shape-algebra candidate: enrich the concrete-shape map by
# evaluating shape tensors and propagating shapes through
# shape-deterministic ops. Exact integer algebra, fail-closed:
# any doubt leaves the tensor unpinned, exactly as inference did.




























def _declared_static_names(gr):
    """Tensors whose shape the graph itself declares in full (every dim a positive dim_value)
    across value_info / inputs / outputs. For an unknown-op output the declaration is the only
    shape contract there is; inference echoes it verbatim when present."""
    out = set()
    for v in list(gr.g.value_info) + list(gr.g.input) + list(gr.g.output):
        tt = v.type.tensor_type
        if not tt.HasField("shape"):
            continue
        ds = list(tt.shape.dim)
        if ds and all(d.HasField("dim_value") and d.dim_value > 0 for d in ds):
            out.add(v.name)
    return out


def _contract_bound(gr):
    """Tensors with at least one dim bound by a consumer-side proof in the merged shape map
    (see onnx_shape._backward_seed): for an unknown-op output such a dim is a graph contract,
    not an inference guess."""
    return getattr(gr, "_contract_bound", set()) or set()


def _plugin_tainted(gr):
    """Tensors at or downstream of a non-standard (plugin / unknown) op: never inferred across."""
    tainted, work = set(), [o for n in gr.nodes if not _is_std(n) for o in n.output]
    while work:
        t = work.pop()
        if t in tainted:
            continue
        tainted.add(t)
        for c in gr.cons.get(t, []):
            work.extend(o for o in c.output if o not in tainted)
    return tainted


def shapefold(gr):
    """A: replace Shape(x) by an int64 initializer when x has a fully concrete shape, then let the constant fold consume
    the chain downstream of it; repeated (A, fold) until no Shape qualifies, because each fold can make further tensors
    concrete. Only the Shape -> initializer primitive lives here; folding is fold_constants' fixed point, with a
    large-tensor guard (SF_MAX_ELEMS / SF_MAX_BYTES) on every fold that depends on an A-created initializer.
    Statically annotated Shapes take the same path: the annotation is never read, the dims are re-derived on the
    value_info-free copy, and the replaced output's stale value_info entry is deleted. Not touched: graph outputs (also subgraph outputs), pinned inputs, tensors read inside subgraphs, anything
    inside subgraphs / local functions, tensors at or downstream of plugin / unknown ops.
    Returns (shapes replaced, rounds, Counter of the remaining Shape nodes' skip reasons, folded node names)."""
    protected = {o.name for o in gr.g.output} | _subgraph_outputs(gr) | _pinned(gr) | subgraph_refs(gr)
    if not gr.rangefold:
        gr.sf_guard = True
    replaced, rounds, std_all, skips = 0, 0, [], collections.Counter()
    while rounds < SF_MAX_ROUNDS:
        shapes = _concrete_shapes(gr, _inference_copy(gr))
        tainted = _plugin_tainted(gr)
        del gr.g.node[:]
        gr.g.node.extend(gr.nodes)
        todo, skips = [], collections.Counter()
        for n in gr.nodes:
            if n.op_type != "Shape" or n.domain not in ("", "ai.onnx") or len(n.input) != 1 or len(n.output) != 1:
                continue
            x, o = n.input[0], n.output[0]
            if o in protected:
                skips["protected"] += 1
            elif x in tainted:
                skips["through-plugin"] += 1
            else:
                dims = shapes.get(x, "infer-fail")
                if isinstance(dims, str):
                    skips[dims] += 1
                    continue
                rank = len(dims)
                start, end = attr(n, "start"), attr(n, "end")
                start = 0 if start is None else start
                end = rank if end is None else end
                start = min(max(start + rank if start < 0 else start, 0), rank)
                end = min(max(end + rank if end < 0 else end, 0), rank)
                if end <= start:
                    skips["empty-slice"] += 1
                else:
                    todo.append((n, dims[start:end]))
        if not todo:
            break
        drop = {id(n) for n, _ in todo}
        for n, vec in todo:
            gr.add_initializer(n.output[0], np.asarray(vec, dtype=np.int64))
            gr.sf_taint.add(n.output[0])
            gr.vi.pop(n.output[0], None)
        stale = {n.output[0] for n, _ in todo}
        if any(v.name in stale for v in gr.g.value_info):
            keep = [v for v in gr.g.value_info if v.name not in stale]
            del gr.g.value_info[:]
            gr.g.value_info.extend(keep)
        gr.nodes = [n for n in gr.nodes if id(n) not in drop]
        gr.reindex()
        replaced += len(todo)
        rounds += 1
        std_all += _fold_standard(gr)
    return replaced, rounds, skips, std_all




def _canon_key(gr, t):
    """(data_type, dims, nbytes, sha1 of the logical little-endian content) or None when the content is not readable."""
    try:
        arr = gr.tensor_array(t)
        if arr is None:
            return None
        if arr.dtype == object:
            raw = b"\0".join(x if isinstance(x, bytes) else str(x).encode() for x in arr.reshape(-1))
            return t.data_type, tuple(t.dims), len(raw), hashlib.sha1(raw).hexdigest()
        flat = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)
        return t.data_type, tuple(t.dims), flat.size, hashlib.sha1(flat).hexdigest()
    except Exception:
        return None


def constelim(gr):
    """B: Constant elimination, run after the constant fold and before finalize. B2 first: a Constant whose canonical
    content (dtype, dims, logical bytes; not the NodeProto bytes) equals an earlier Constant or an initializer is
    removed and its consumers read the earlier tensor. Then B1: each remaining live Constant becomes an initializer
    (its TensorProto moved directly into graph.initializer under the output name; no add_initializer), a dead one is
    deleted. Never touched: graph outputs, pinned inputs, tensors read inside subgraphs, sparse_value,
    name conflicts, unreadable external data, Constants inside subgraphs. B1 is skipped when ir_version < 4.
    Last step, B2x (initdedup): content dedup of main-graph initializers > 256 logical bytes.
    Returns a Counter of what was done / skipped."""
    st = collections.Counter()
    keep_out = {o.name for o in gr.g.output} | _pinned(gr) | subgraph_refs(gr)

    def candidates():
        out_count = collections.Counter(o for n in gr.nodes for o in n.output)
        res = []
        for n in gr.nodes:
            if n.op_type != "Constant" or n.domain not in ("", "ai.onnx"):
                continue
            t, form = _constant_tensor(n)
            o = n.output[0] if len(n.output) == 1 else None
            if o is None or o in keep_out:
                st["excluded (graph output / pinned / read in a subgraph)"] += 1
            elif form == "sparse_value":
                st["excluded (sparse_value)"] += 1
            elif o in gr.init or o in gr.graph_inputs or out_count[o] > 1:
                st["excluded (name conflict)"] += 1
            elif t is None:
                st["skipped (unhandled Constant attribute form)"] += 1
            elif _is_ext(t) and gr.tensor_array(t) is None:
                st["excluded (external data not manageable)"] += 1
            else:
                res.append((n, t))
        return res

    cand = candidates()
    # --- B2
    by_shape = collections.defaultdict(list)
    for t in gr.g.initializer:
        if t.name not in gr.graph_inputs:
            by_shape[(t.data_type, tuple(t.dims))].append(t)
    init_key, seen, remap, dead = {}, {}, {}, set()
    for n, t in cand:
        key = _canon_key(gr, t)
        if key is None:
            continue
        target, cross = None, False
        for it in by_shape.get(key[:2], []):
            if it.name not in init_key:
                init_key[it.name] = _canon_key(gr, it)
            if init_key[it.name] is not None and init_key[it.name][2:] == key[2:]:
                target, cross = it.name, True
                break
        if target is None:
            target = seen.get(key)
        if target is None:
            seen[key] = n.output[0]
            continue
        remap[n.output[0]] = target
        dead.add(id(n))
        st["B2 shared: (iii) initializer == Constant" if cross else
           "B2 shared: (ii) > 1 MiB duplicate" if key[2] > (1 << 20) else
           "B2 shared: (i) same value, different TensorProto name/encoding"] += 1
    if remap:
        for n in gr.nodes:
            for k, i in enumerate(n.input):
                if i in remap:
                    n.input[k] = remap[i]
        gr.nodes = [n for n in gr.nodes if id(n) not in dead]
        for o in remap:
            gr.vi.pop(o, None)
        gr.reindex()
    # --- B1
    if gr.model.ir_version < 4:
        st["B1 skipped (ir_version < 4)"] = len([1 for n in gr.nodes if n.op_type == "Constant"])
        st["B2x skipped (ir_version < 4: every initializer is also a graph input)"] = len(gr.g.initializer)
        return st
    cand = candidates()
    done = set()
    for n, t in cand:
        o = n.output[0]
        if not gr.cons.get(o):
            st["B1 dead Constant deleted"] += 1
        else:
            moved = onnx.TensorProto()
            moved.CopyFrom(t)
            moved.name = o
            gr.g.initializer.append(moved)
            gr.init[o] = moved
            st["B1 Constant moved to initializer"] += 1
        done.add(id(n))
    if done:
        gr.nodes = [n for n in gr.nodes if id(n) not in done]
        gr.reindex()
    initdedup(gr, st, skip_dead=True)
    return st


B2X_MIN_BYTES = 256     # logical bytes; a tensor merges only when STRICTLY larger
B2X_QDQ_EXEMPT_BYTES = 8192   # Q/DQ-family consumed tensors up to this size are never merged
_ITEMSIZE = {TP.FLOAT: 4, TP.UINT8: 1, TP.INT8: 1, TP.UINT16: 2, TP.INT16: 2, TP.INT32: 4, TP.INT64: 8, TP.BOOL: 1,
             TP.FLOAT16: 2, TP.DOUBLE: 8, TP.UINT32: 4, TP.UINT64: 8, TP.COMPLEX64: 8, TP.COMPLEX128: 16,
             TP.BFLOAT16: 2, TP.FLOAT8E4M3FN: 1, TP.FLOAT8E4M3FNUZ: 1, TP.FLOAT8E5M2: 1, TP.FLOAT8E5M2FNUZ: 1}
_SUBBYTE = {t for t in (getattr(TP, n, None) for n in ("UINT4", "INT4", "FLOAT4E2M1")) if t is not None}


def _string_attr_values(g):
    """Every string-typed attribute value on every node, subgraph bodies included."""
    vals = set()
    for n in g.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.STRING:
                vals.add(a.s.decode("utf-8", "replace"))
            elif a.type == onnx.AttributeProto.STRINGS:
                vals.update(s.decode("utf-8", "replace") for s in a.strings)
            elif a.type == onnx.AttributeProto.GRAPH:
                vals |= _string_attr_values(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for sub in a.graphs:
                    vals |= _string_attr_values(sub)
    return vals


def _b2x_nbytes(gr, t):
    """Logical byte size without reading data, or None when it cannot be told."""
    if _is_ext(t) and t.name not in gr.sidecar:
        info = _ext_info(t)
        return int(info["length"]) if "length" in info else (
            _t_numel(t) * _ITEMSIZE[t.data_type] if t.data_type in _ITEMSIZE else None)
    return _t_numel(t) * _ITEMSIZE[t.data_type] if t.data_type in _ITEMSIZE else None


def _b2x_key(gr, t):
    """_canon_key for the tensor. A pre-existing external tensor is hashed by streaming its byte interval (chunks of
    8 MiB, never the whole tensor); an unreadable interval (missing file, out of range, length mismatch) gives None."""
    if not (_is_ext(t) and t.name not in gr.sidecar):
        return _canon_key(gr, t)
    try:
        info = _ext_info(t)
        n = _ext_nbytes(t)
        if t.data_type not in _ITEMSIZE or n != _t_numel(t) * _ITEMSIZE[t.data_type]:
            return None
        path = os.path.join(gr.base_dir, info["location"])
        off = int(info.get("offset", 0))
        if off < 0 or off + n > os.path.getsize(path):
            return None
        h, left = hashlib.sha1(), n
        buf = bytearray(min(max(n, 1), 8 << 20))
        with open(path, "rb") as f:
            f.seek(off)
            while left > 0:
                k = f.readinto(memoryview(buf)[:min(left, len(buf))])
                if not k:
                    return None
                h.update(memoryview(buf)[:k])
                left -= k
        return t.data_type, tuple(t.dims), n, h.hexdigest()
    except (OSError, ValueError, KeyError):
        return None


def initdedup(gr, st, skip_dead=False):
    """B2x: initializer <-> initializer dedup by canonical content, the last step of constelim (after B1). The main
    graph's initializer list is grouped by _canon_key (dtype, dims, logical nbytes, sha1); a group of > 1 distinct
    names whose tensors are STRICTLY larger than B2X_MIN_BYTES keeps its first eligible member in graph.initializer
    order (eligible = not a graph input; one that still has a consumer is preferred, so no orphan that the final prune
    would drop becomes the survivor) and every other deletable member is deleted: its consumers' input slots are
    rewired to the survivor, its value_info / quantization_annotation entries are removed. Fenced, never deleted: graph
    inputs (also never a rewire target), graph outputs, _pinned names, names read in a subgraph,
    names found in a node's string attribute, names that clash with a sparse initializer or a node output. Excluded
    from grouping: duplicate-name initializers, STRING and sub-byte tensors, tensors whose external bytes cannot be
    read. Subgraph / function initializer lists are out of scope. Single pass; relative order of survivors is kept.
    Exempt from grouping (never merged, killed or chosen as survivor): initializers of <= 8192 logical bytes consumed by
    at least one FOLD_DENY (Q/DQ-family) node -- merging per-layer zero_point/scale vectors makes ORT CPU run the
    QLinearConv/QLinearMatMul kernels measurably slower (values unchanged; the sharing itself is the cost)."""
    g = gr.g
    inits = list(g.initializer)
    qdq_consumed = _qdq_consumer_names(gr)
    name_count = collections.Counter(t.name for t in inits)
    node_outs = {o for n in gr.nodes for o in n.output}
    sparse_names = {s.values.name for s in g.sparse_initializer}
    fence_b = {o.name for o in g.output} | _pinned(gr) | subgraph_refs(gr)
    out_names = {o.name for o in g.output}
    consumed = {i for n in gr.nodes for i in n.input} | out_names | subgraph_refs(gr)
    buckets = collections.defaultdict(list)
    for pos, t in enumerate(inits):
        if name_count[t.name] > 1:
            st["B2x excluded (duplicate-name initializer)"] += 1
        elif t.data_type == TP.STRING:
            st["B2x excluded (STRING dtype)"] += 1
        elif t.data_type in _SUBBYTE:
            st["B2x excluded (sub-byte dtype)"] += 1
        elif t.name in node_outs:
            st["B2x excluded (name is also a node output)"] += 1
        else:
            nb = _b2x_nbytes(gr, t)
            if nb is not None and nb <= B2X_QDQ_EXEMPT_BYTES and t.name in qdq_consumed:
                st["B2x exempt (QDQ-family small tensor)"] += 1
            elif skip_dead and nb is not None and nb > B2X_MIN_BYTES and t.name not in consumed:
                st["B2x excluded (zero-consumer initializer: dead, pruned by finalize)"] += 1
            elif nb is None or nb > B2X_MIN_BYTES:
                buckets[(t.data_type, tuple(t.dims))].append((pos, t))
            else:
                st["B2x not in scope (logical nbytes <= %d)" % B2X_MIN_BYTES] += 1
    groups = collections.defaultdict(list)
    for members in buckets.values():
        if len(members) < 2:
            continue
        for pos, t in members:
            key = _b2x_key(gr, t)
            if key is None:
                st["B2x UNKNOWN (tensor excluded: bytes unreadable)"] += 1
            elif skip_dead and key[2] > B2X_MIN_BYTES and t.name not in consumed:
                st["B2x excluded (zero-consumer initializer: dead, pruned by finalize)"] += 1
            elif key[2] > B2X_MIN_BYTES:
                groups[key].append((pos, t))
            else:
                st["B2x not in scope (logical nbytes <= %d)" % B2X_MIN_BYTES] += 1
    str_attrs = None
    remap, registry, promoted = {}, [], []
    for key, members in sorted(groups.items(), key=lambda kv: kv[1][0][0]):
        if len(members) < 2:
            continue
        members.sort(key=lambda m: m[0])
        elig = [t for _, t in members if t.name not in gr.graph_inputs]
        if not elig:
            st["B2x groups with no eligible survivor (all graph inputs)"] += 1
            continue
        surv = next((t for t in elig if t.name in consumed), elig[0])  # prefer a member the rest of the pipeline will not prune as an orphan
        assert name_count[surv.name] == 1, surv.name
        kill = []
        for _, t in members:
            if t is surv or t.name in gr.graph_inputs:
                continue
            if t.name in sparse_names:
                st["B2x fenced (name also a sparse_initializer)"] += 1
                continue
            if t.name in fence_b:
                continue
            if str_attrs is None:
                str_attrs = _string_attr_values(g)
            if t.name in str_attrs:
                promoted.append(t.name)
                st["B2x fenced (name found in a node string attribute)"] += 1
                continue
            kill.append(t)
        killed = {t.name for t in kill}
        stay = [t.name for _, t in members if t is not surv and t.name not in killed]
        entry = {"nb": key[2], "survivor": surv.name, "deleted": [t.name for t in kill], "stay": stay}
        registry.append(entry)
        if not kill:
            st["B2x groups with nothing deletable (fence residue only)"] += 1
            continue
        for t in kill:
            assert t.name not in gr.graph_inputs and t.name not in out_names
            remap[t.name] = surv.name
        st["B2x groups merged"] += 1
        st["B2x initializers deleted"] += len(kill)
        st["B2x logical bytes reclaimed"] += key[2] * len(kill)
    if promoted:
        print("constelim: B2x fenced by string attribute: %s" % json.dumps(sorted(set(promoted))))
    if not remap:
        if registry:
            print("constelim: B2x registry: %s" % json.dumps(registry))
        return
    for n in gr.nodes:
        for k, i in enumerate(n.input):
            if i in remap:
                n.input[k] = remap[i]
    for idx in sorted((p for p, t in enumerate(g.initializer) if t.name in remap), reverse=True):
        del g.initializer[idx]
    for idx in sorted((p for p, v in enumerate(g.value_info) if v.name in remap), reverse=True):
        del g.value_info[idx]
    have = {q.tensor_name for q in g.quantization_annotation}
    for idx in sorted((p for p, q in enumerate(g.quantization_annotation) if q.tensor_name in remap), reverse=True):
        q = g.quantization_annotation[idx]
        s = remap[q.tensor_name]
        if s in have:
            del g.quantization_annotation[idx]
        else:
            q.tensor_name = s
            have.add(s)
    for name in remap:
        gr.init.pop(name, None)
        gr.vi.pop(name, None)

    def check(gg):
        for n in gg.node:
            hit = [i for i in n.input if i in remap]
            if hit:
                raise SystemExit("B2x fence failure: deleted name %s still referenced inside a subgraph" % hit[0])
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    check(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        check(sub)
        hit = [o.name for o in gg.output if o.name in remap]
        if hit:
            raise SystemExit("B2x fence failure: deleted name %s is a (sub)graph output" % hit[0])

    for n in gr.nodes:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                check(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for sub in a.graphs:
                    check(sub)
    gr.reindex()
    print("constelim: B2x registry: %s" % json.dumps(registry))


def _topo_sort(gr):
    """Reorder gr.nodes so every node comes after the producers of its inputs (stable for already-ordered nodes)."""
    ready = set(gr.init) | gr.graph_inputs | {""}
    pending, order = list(gr.nodes), []
    while pending:
        rest = []
        for n in pending:
            if all(i in ready for i in n.input):
                order.append(n)
                ready.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise RuntimeError("cycle or undefined input near %s" % rest[0].name)
        pending = rest
    gr.nodes[:] = order
    gr.reindex()


def eliminate_dead(gr):
    outputs = {o.name for o in gr.g.output} | subgraph_refs(gr)
    total = 0
    while True:
        used = {i for n in gr.nodes for i in n.input} | outputs
        keep = [n for n in gr.nodes if any(o in used for o in n.output) or not n.output]
        if len(keep) == len(gr.nodes):
            break
        total += len(gr.nodes) - len(keep)
        gr.nodes = keep
    gr.reindex()
    return total


def strip_stale_init_value_info(gr):
    """Remove every value_info entry whose name is an initializer and whose fully static declared shape differs from the
    initializer's dims (the folds install an initializer under the name of the tensor they replaced and leave its old
    value_info behind). Nothing else is touched. Returns the sorted names removed."""
    dims = {t.name: list(t.dims) for t in gr.g.initializer}
    stale = set()
    for v in gr.g.value_info:
        tt = v.type.tensor_type
        if v.name in dims and tt.HasField("shape") and all(d.HasField("dim_value") for d in tt.shape.dim) \
                and [d.dim_value for d in tt.shape.dim] != dims[v.name]:
            stale.add(v.name)
    if stale:
        keep = [v for v in gr.g.value_info if v.name not in stale]
        del gr.g.value_info[:]
        gr.g.value_info.extend(keep)
        for name in stale:
            if name in gr.vi and not any(i.name == name for i in list(gr.g.input) + list(gr.g.output)):
                del gr.vi[name]
    return sorted(stale)


def dedup_fixpoint(gr, max_rounds=16):
    """After shapefold/rangefold folds: repeat the content-addressed CSE (which also merges byte-identical small
    initializers and rewires their consumers), nop elimination and dead-node removal until the graph stops changing, so
    one invocation reaches the state a second invocation would produce. Returns the number of rounds that changed it."""
    stripped = strip_stale_init_value_info(gr)
    print("stale initializer value_info stripped: %d %s" % (len(stripped), stripped), file=sys.stderr)

    def state():
        h = hashlib.sha1()
        for n in gr.nodes:
            h.update(("%s|%s|%s\n" % (n.op_type, ",".join(n.input), ",".join(n.output))).encode())
        return len(gr.nodes), h.hexdigest()

    rounds = 0
    for _ in range(max_rounds):
        before = state()
        cse_layout(gr)
        cse_generic(gr)
        eliminate_nops(gr)
        eliminate_dead(gr)
        if state() == before:
            break
        rounds += 1
    return rounds


def _drop_dangling_legacy_inputs(gr):
    """Graph inputs that duplicated an initializer of the source model, whose initializer and every reader are gone, are
    removed: left in place they would become required engine inputs nothing reads (light_inception: 69 BatchNorm
    parameter sets folded away). Real data inputs are never in legacy_dup."""
    legacy = getattr(gr, "legacy_dup", set())
    if not legacy:
        return 0
    used = {i for n in gr.nodes for i in n.input} | {o.name for o in gr.g.output} | subgraph_refs(gr)
    # an initializer nobody reads is pruned at save time, so only node readers keep a legacy input alive
    keep = [v for v in gr.g.input if not (v.name in legacy and v.name not in used)]
    dropped = len(gr.g.input) - len(keep)
    if dropped:
        del gr.g.input[:]
        gr.g.input.extend(keep)
        gr.graph_inputs = {v.name for v in gr.g.input}
    return dropped


def _materialize_const_outputs(gr):
    """A graph output that folded into an initializer has no producer: some consumers (onnxoptimizer, TRT parsers) treat a
    node-less graph as empty. Only done when no node is left; it is re-attached through an Identity (same value, same
    output name). Returns the number of outputs wrapped."""
    if gr.nodes:
        return 0
    made = set()
    k = 0
    for o in gr.g.output:
        if o.name in gr.init and o.name not in made and o.name not in gr.graph_inputs:
            t = gr.init.pop(o.name)
            new, k2 = o.name + "_const", 0
            while new in gr.init or new in gr.vi or new in gr.cons:
                k2 += 1
                new = "%s_const%d" % (o.name, k2)
            t.name = new
            for i in gr.g.initializer:
                if i.name == o.name:
                    i.name = new
            if o.name in gr.sidecar:
                gr.sidecar[new] = gr.sidecar.pop(o.name)
            gr.init[new] = t
            gr.nodes.append(helper.make_node("Identity", [new], [o.name], name=o.name + "_const_identity"))
            k += 1
    if k:
        gr.reindex()
    return k


def _subgraph_clean(nodes):
    """If/Loop/Scan bodies: Constant(tensor value) -> body initializer, and Cast to the type the operand already has
    (operand type known from body input / initializer / Constant / value_info) is removed. Returns (consts, casts)."""
    cnt = [0, 0]

    def clean(body):
        for n in body.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    clean(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for g in a.graphs:
                        clean(g)
        outs = {o.name for o in body.output}
        keep, ren = [], {}
        for n in body.node:
            if (n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value"
                    and n.attribute[0].t.data_location != onnx.TensorProto.EXTERNAL and n.output[0] not in outs):
                t = body.initializer.add()
                t.CopyFrom(n.attribute[0].t)
                t.name = n.output[0]
                cnt[0] += 1
            else:
                keep.append(n)
        ty = {i.name: i.type.tensor_type.elem_type for i in body.input if i.type.HasField("tensor_type")}
        ty.update({t.name: t.data_type for t in body.initializer})
        ty.update({v.name: v.type.tensor_type.elem_type for v in body.value_info if v.type.HasField("tensor_type")})
        out = []
        for n in keep:
            if n.op_type == "Cast" and n.output[0] not in outs and n.input[0] in ty:
                to = [a.i for a in n.attribute if a.name == "to"]
                if to and ty[n.input[0]] == to[0] and not any(a.name == "saturate" and a.i == 0 for a in n.attribute):
                    ren[n.output[0]] = ren.get(n.input[0], n.input[0])
                    cnt[1] += 1
                    continue
            out.append(n)
            if n.op_type == "Cast":
                for a in n.attribute:
                    if a.name == "to":
                        ty[n.output[0]] = a.i
        if ren:
            def r(x):
                return ren.get(x, x)
            for n in out:
                for i, x in enumerate(n.input):
                    if x in ren:
                        n.input[i] = r(x)
            for o in body.output:
                assert o.name not in ren
        if len(out) != len(body.node):
            del body.node[:]
            body.node.extend(out)

    for n in nodes:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                clean(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for g in a.graphs:
                    clean(g)
    return cnt[0], cnt[1]


def unique_node_names(nodes):
    """ONNX requires node names to be unique within a graph (ORT: "two nodes with same node name"). Rename every
    later node that repeats an earlier name to <name>_dupK, K counting up until the new name is free. Nodes with an
    empty name are left alone. Each If/Loop/Scan body is its own scope and is handled the same way. Returns the
    number of renamed nodes."""
    used = {n.name for n in nodes if n.name}
    seen, renamed = set(), 0
    for n in nodes:
        for a in n.attribute:
            bodies = [a.g] if a.type == onnx.AttributeProto.GRAPH else \
                     list(a.graphs) if a.type == onnx.AttributeProto.GRAPHS else []
            for b in bodies:
                renamed += unique_node_names(list(b.node))  # body nodes are edited in place below
        if not n.name:
            continue
        if n.name in seen:
            k = 1
            while f"{n.name}_dup{k}" in used:
                k += 1
            n.name = f"{n.name}_dup{k}"
            used.add(n.name)
            renamed += 1
        seen.add(n.name)
    return renamed


def drop_identity_split(gr):
    """A Split with a single output returns its whole input: remove the node and feed its consumers from the input.
    Exact. Batch 9 idx 31 had five of these, each feeding a Squeeze (onnxslim removes them)."""
    protected = {o.name for o in gr.g.output} | subgraph_refs(gr)
    removed = 0
    for sp in [n for n in gr.nodes if n.op_type == "Split" and len(n.output) == 1 and not n.domain]:
        if sp.output[0] in protected or not sp.input[0]:
            continue
        gr.replace_uses(sp.output[0], sp.input[0])
        gr.nodes.remove(sp)
        removed += 1
    gr.reindex()
    return removed


def _restore_output_names(gr):
    """0.1.5: the graph's external contract includes its output NAMES.
    A pass that bypasses an alias node feeding a graph output rewires
    the output to the producer tensor, and the saved output then
    carries the producer's name (bertsquad-10: declared 'unique_ids:0'
    came out as 'unique_ids_raw_output___9:0'; values exact, name
    changed). Restore each output's original (load-time) name
    positionally: rename the producer tensor back when the original
    name is free and the tensor is not read inside a subgraph and is
    not a graph input; otherwise bridge with an Identity carrying the
    original name. Returns the number of outputs restored."""
    orig = getattr(gr, "orig_outputs", None)
    if not orig or len(orig) != len(gr.g.output):
        return 0
    restored = 0
    for vi, want in zip(list(gr.g.output), orig):
        cur = vi.name
        if cur == want:
            continue
        taken = ({o for n in gr.nodes for o in n.output}
                 | {i for n in gr.nodes for i in n.input}
                 | set(gr.init) | {v.name for v in gr.g.value_info}
                 | {i.name for i in gr.g.input})
        prod = gr.prod.get(cur)
        if (want not in taken and cur not in subgraph_refs(gr)
                and cur not in gr.graph_inputs
                and (prod is not None or cur in gr.init)):
            if prod is not None:
                prod.output[list(prod.output).index(cur)] = want
            else:
                gr.init[cur].name = want
                gr.init[want] = gr.init.pop(cur)
            for c in gr.cons.get(cur, []):
                for i, inp in enumerate(c.input):
                    if inp == cur:
                        c.input[i] = want
            for v in list(gr.g.value_info) + list(gr.g.input):
                if v.name == cur:
                    v.name = want
        else:
            gr.nodes.append(helper.make_node(
                "Identity", [cur], [want],
                name="restore_output_name_%d" % restored))
        vi.name = want
        restored += 1
        gr.reindex()
    return restored


def finalize(gr):
    dropped = _drop_dangling_legacy_inputs(gr)
    if dropped:
        print("legacy duplicate graph inputs removed: %d" % dropped)
    wrapped = _materialize_const_outputs(gr)
    if wrapped:
        print("const-outputs: %d graph outputs folded to initializers, kept as Identity nodes" % wrapped)
    restored = _restore_output_names(gr)
    if restored:
        print("output names restored: %d" % restored)
    _topo_sort(gr)
    produced = set(gr.graph_inputs) | set(gr.init)
    for n in gr.nodes:
        missing = [i for i in n.input if i and i not in produced]
        if missing:
            raise SystemExit("not topologically valid: %s uses %s before definition" % (n.name, missing[:2]))
        produced.update(n.output)
    live = {i for n in gr.nodes for i in n.input} | {o.name for o in gr.g.output} | subgraph_refs(gr)
    del gr.g.node[:]
    gr.g.node.extend(gr.nodes)
    # drop the dead initializers in place: rebuilding the list with extend() deep-copies every tensor (GBs)
    for i in reversed(range(len(gr.g.initializer))):
        if gr.g.initializer[i].name not in live:
            del gr.g.initializer[i]
    keep_vi = [v for v in gr.g.value_info if v.name in produced and v.name in live]
    del gr.g.value_info[:]
    gr.g.value_info.extend(keep_vi)


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _save_model_streaming(model, dst):
    """onnx.save, byte for byte, without serializing the whole model at once: SerializeToString of a ~2 GB model
    peaks at ~3x its size. Fields are emitted in field-number order (as the serializer does), with the graph's
    initializers (field 5) written one tensor at a time."""
    if sum(len(t.raw_data) for t in model.graph.initializer) < 1 << 28:
        return onnx.save(model, dst)
    onnx.external_data_helper.write_external_data_tensors(model, os.path.dirname(os.path.abspath(dst)))
    g = model.graph
    pre, post = onnx.ModelProto(), onnx.ModelProto()
    for fd, v in model.ListFields():
        if fd.name != "graph":
            tgt = pre if fd.number < 7 else post
            if fd.label == fd.LABEL_REPEATED:
                getattr(tgt, fd.name).extend(v)
            elif fd.type == fd.TYPE_MESSAGE:
                getattr(tgt, fd.name).CopyFrom(v)
            else:
                setattr(tgt, fd.name, v)
    ga, gc_ = onnx.GraphProto(), onnx.GraphProto()
    for fd, v in g.ListFields():
        if fd.name == "initializer":
            continue
        tgt = ga if fd.number < 5 else gc_
        if fd.label == fd.LABEL_REPEATED:
            getattr(tgt, fd.name).extend(v)
        elif fd.type == fd.TYPE_MESSAGE:
            getattr(tgt, fd.name).CopyFrom(v)
        else:
            setattr(tgt, fd.name, v)
    a, c = ga.SerializeToString(), gc_.SerializeToString()
    sizes = [t.ByteSize() for t in g.initializer]
    total = len(a) + len(c) + sum(1 + len(_varint(n)) + n for n in sizes)
    if total + len(pre.SerializeToString()) + len(post.SerializeToString()) + 6 >= (1 << 31) - 1024:
        return onnx.save(model, dst)    # over the 2 GB limit: keep onnx.save's own error
    with open(dst, "wb") as f:
        f.write(pre.SerializeToString())
        f.write(b"\x3a" + _varint(total))
        f.write(a)
        for t, n in zip(g.initializer, sizes):
            f.write(b"\x2a" + _varint(n))
            f.write(t.SerializeToString())
        f.write(c)
        f.write(post.SerializeToString())


def save_lazy(gr, dst):
    """Save with external references intact: pre-existing external tensors keep their location (linked beside the
    product when it lands in another directory), pass-created tensors above SIDECAR_MIN_BYTES are written to one
    sidecar data file, smaller ones stay inline in the proto."""
    model, out_dir = gr.model, os.path.dirname(os.path.abspath(dst))
    live_ext = [t for t in model.graph.initializer if _is_ext(t)]
    created = [t for t in live_ext if t.name in gr.sidecar]
    # Constant-node tensors can be external too: their files must be linked beside the product as well
    old = [t for t in live_ext if t.name not in gr.sidecar] + \
        [t for n in model.graph.node for a in n.attribute if a.HasField("t") and _is_ext(a.t) for t in [a.t]]
    sidecar_bytes = 0
    if created:
        with open(os.path.join(out_dir, gr.sidecar_name), "wb") as f:
            for t in created:
                pad = -sidecar_bytes % 64
                f.write(b"\0" * pad)
                sidecar_bytes += pad
                arr = gr.sidecar[t.name]
                e = t.external_data.add()
                e.key, e.value = "offset", str(sidecar_bytes)
                f.write(arr.tobytes())
                sidecar_bytes += arr.nbytes
    linked = collections.Counter()
    if os.path.realpath(out_dir) != os.path.realpath(gr.base_dir):
        for loc in sorted({_ext_info(t)["location"] for t in old}):
            src_path, dst_path = os.path.join(gr.base_dir, loc), os.path.join(out_dir, loc)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            if os.path.lexists(dst_path):
                os.remove(dst_path)
            try:
                os.link(src_path, dst_path)
                linked["hardlink"] += 1
            except OSError:
                os.symlink(src_path, dst_path)
                linked["symlink"] += 1
    _save_model_streaming(model, dst)
    n_inline = sum(1 for t in model.graph.initializer if not _is_ext(t))
    print("lazy-extdata product: %d external tensors preserved by reference (%s%s); %d pass-created tensors "
          "externalized to sidecar %s (%d bytes); %d initializers inline" % (
              len(old), dict(linked) or "same directory, no links needed",
              "" if not linked else " in " + out_dir, len(created), gr.sidecar_name if created else "-",
              sidecar_bytes, n_inline))
    print("lazy-extdata run: %d external tensors fetched on demand, %d fetch failures%s, %s" % (
        len(gr.fetched), len(gr.fetch_errors),
        "" if not gr.fetch_errors else " " + str(dict(list(gr.fetch_errors.items())[:5])),
        "; ".join("%s: %d" % kv for kv in gr.stats.items()) or "no fold candidates skipped"))


def check_product(path):
    """onnx.checker on the saved product. Plugin / unknown-op nodes have no registered schema, so they are cut out
    first and their outputs become graph inputs; everything else (initializers, Constants, standard nodes, edges)
    is checked as written. External tensors are replaced by typed inputs (their bytes are never read)."""
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    ext = [t for t in g.initializer if _is_ext(t)]
    for t in ext:
        g.initializer.remove(t)
        if t.name not in {i.name for i in g.input}:
            g.input.append(helper.make_tensor_value_info(t.name, t.data_type, list(t.dims)))
    keep = [n for n in g.node if _is_std(n)]
    cut = [n for n in g.node if not _is_std(n)]
    have = {i.name for i in g.input} | {t.name for t in g.initializer} | {o for n in keep for o in n.output}
    del g.node[:]
    g.node.extend(keep)
    for n in cut:
        for o in n.output:
            if o not in have:
                g.input.append(helper.make_tensor_value_info(o, TP.FLOAT, [1]))
                have.add(o)
    onnx.checker.check_model(m, full_check=False)


# --castelim: widened Cast elimination at the drop_noop_casts position (main's first pass). The deletion set is
# LEGACY (what drop_noop_casts deletes, run unmodified, same guards, both flag states) plus NEW (identity Casts that
# only the wide type oracle `dtype_wide` can prove, under the new guard set). Nothing below is reachable without the flag.
CASTELIM_DENY = frozenset({"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul",
                           "DynamicQuantizeLinear", "ConvInteger", "MatMulInteger"})

# The standard constant fold must not evaluate the QDQ family either:
# folding a weight DequantizeLinear into an fp32 constant destroys the
# QDQ pattern and changes the arithmetic model (integer conv +
# requantize becomes float conv + quantize). Measured on
# R101f_seeded_3840x1408_int8qdq_alladd: 108 DQ nodes folded, output
# shifted 0.684 over 98.6% of elements (xyldiff-003, 2026-12-22).
FOLD_DENY = frozenset({"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul",
                       "DynamicQuantizeLinear", "ConvInteger", "MatMulInteger"})
_NONNUMERIC = {TP.BOOL, TP.STRING, TP.UNDEFINED, TP.COMPLEX64, TP.COMPLEX128}


def _elem_of(v):
    if v is None or not v.type.HasField("tensor_type"):
        return None
    return v.type.tensor_type.elem_type or None


def _type_snapshot(gr):
    """One shape-inference run on a value_info-free copy built from gr.nodes; returns ({tensor: elem_type}, timings).
    The copy is discarded; nothing is written back to the graph."""
    import time
    t0 = time.time()
    m = _inference_copy(gr)
    t1 = time.time()
    inf = onnx.shape_inference.infer_shapes(m)
    res = {}
    for v in inf.graph.value_info:
        e = _elem_of(v)
        if e:
            res[v.name] = e
    return res, {"t_copy": t1 - t0, "t_infer": time.time() - t1}


class _WideTypes:
    """dtype_wide: the full TensorProto elem_type map from three sources with provenance -- declared (graph input/output
    entries; intermediate value_info only when untainted and, with inference, not conflicting), initializer headers, and
    inferred (untainted tensors only, snapshot passed in). snapshot None = S1 (graph IO declarations + initializers)."""

    def __init__(self, gr, snapshot, tainted):
        self.init, self.snap, self.tainted = gr.init, snapshot, tainted
        self.io = {}
        for v in list(gr.g.input) + list(gr.g.output):
            self.io[v.name] = v
        self.internal = {v.name: v for v in gr.g.value_info if v.name not in self.io}

    def dtype_wide(self, t):
        """-> (elem_type | None, reason, (declared, initializer, inferred)); reason names why it is unknown."""
        none = (False, False, False)
        io = _elem_of(self.io.get(t))
        internal = _elem_of(self.internal.get(t))
        ini = self.init[t].data_type or None if t in self.init else None
        if self.snap is None:
            if io is not None and ini is not None and io != ini:
                return None, "provenance-conflict", none
            e = io if io is not None else ini
            if e is None:
                return None, ("snapshot-fallback-internal-vi-not-counted" if internal is not None else "no-known-source"), none
            return e, "", (io is not None, ini is not None, False)
        tainted = t in self.tainted
        inf = self.snap.get(t) if not tainted else None
        dec, rejected = io, False
        if dec is None and internal is not None:
            if tainted:
                rejected = True
            else:
                dec = internal
        vals = {x for x in (dec, ini, inf) if x is not None}
        if len(vals) > 1:
            return None, "provenance-conflict", none
        if not vals:
            return None, ("declared-provenance-rejected" if rejected else "tainted" if tainted else "no-known-source"), none
        return vals.pop(), "", (dec is not None, ini is not None, inf is not None)


def _castelim_fold_ids(gr):
    """Ids of nodes the constant fold would evaluate (the class (a) caliber of _fold_standard_batch's candidates())."""
    import onnx.defs
    opset = max([o.version for o in gr.model.opset_import if o.domain in ("", "ai.onnx")] or [15])

    def stable(n):
        if opset <= 15:
            return True
        try:
            s15 = onnx.defs.get_schema(n.op_type, 15, "")
        except Exception:
            return True
        if onnx.defs.get_schema(n.op_type, opset, "").since_version == s15.since_version:
            return True
        names = {a.name for a in n.attribute}
        if not names <= set(s15.attributes) or len([i for i in n.input if i]) > s15.max_input:
            return False
        return not any(a.name == "reduction" and a.s in (b"max", b"min") for a in n.attribute)

    fetched, errors = set(gr.fetched), dict(gr.fetch_errors)
    unfoldable = _unfoldable_external(gr)
    gr.fetched.intersection_update(fetched)
    gr.fetch_errors.clear()
    gr.fetch_errors.update(errors)
    sources = (set(gr.init) | {n.output[0] for n in gr.nodes if n.op_type == "Constant" and _is_std(n)}) \
        - unfoldable - gr.fold_blocked
    fold, fold_out = set(), set()
    changed = True
    while changed:
        changed = False
        for n in gr.nodes:
            if n.op_type == "Constant" or n.op_type in FOLD_DENY or id(n) in fold or not _is_std(n) or not stable(n):
                continue
            ins = [i for i in n.input if i]
            if not ins or any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
                continue
            if _random_refusal(gr, n):
                continue
            if all(i in sources or i in fold_out for i in ins):
                fold.add(id(n))
                fold_out.update(n.output)
                changed = True
    return fold


def _castelim_dump(gr, path):
    """Checkpoint dump (read-only): the graph state right after the castelim pass; large initializers as headers."""
    m = onnx.ModelProto()
    m.ir_version = gr.model.ir_version
    m.opset_import.extend(gr.model.opset_import)
    m.functions.extend(gr.model.functions)
    g = m.graph
    g.name = gr.g.name
    g.node.extend(gr.nodes)
    g.input.extend(gr.g.input)
    g.output.extend(gr.g.output)
    g.value_info.extend(gr.g.value_info)
    for t in gr.g.initializer:
        if _is_ext(t) or t.ByteSize() <= INFER_INLINE_BYTES:
            g.initializer.append(t)
        else:
            h = g.initializer.add()
            h.name, h.data_type, h.doc_string = t.name, t.data_type, t.doc_string
            h.dims.extend(t.dims)
    onnx.save(m, path)


_CASTELIM_FIELDS = ["file", "output_tensor_name", "node_name", "variant", "set", "deleted", "failing_predicate",
                    "judged_class", "input_elem_type", "to", "known_by_declared", "known_by_initializer",
                    "known_by_inferred", "legacy_gap_guard", "unknown_reason", "snapshot_fallback"]


def _tname(i):
    try:
        return TP.DataType.Name(i)
    except ValueError:
        return "ENUM_%s" % i


def castelim_pass(gr, src, dst):
    """--castelim. Returns (legacy_deleted, new_deleted). LEGACY = drop_noop_casts unmodified. NEW = standard Casts whose
    input type dtype_wide proves equal to `to`, numeric, outside the new guards, not class (a), no quantization or
    non-standard-op neighbour (incl. one Cast hop). Judged against the pass-input graph; no fixpoint."""
    import csv
    import time
    t_start = time.time()
    nodes0 = list(gr.nodes)
    cast_like = [n for n in nodes0 if n.op_type == "Cast" and n.domain in ("", "ai.onnx")]
    std_casts = [n for n in cast_like if n.op_type == "Cast"]
    prod0, cons0, orig_in = gr.prod, gr.cons, {id(n): n.input[0] for n in nodes0 if n.op_type == "Cast" and n.input}
    gout = {o.name for o in gr.g.output}
    sub_refs, sub_outs, pinned = subgraph_refs(gr), _subgraph_outputs(gr), _pinned(gr)
    old_guard = gout | sub_refs
    info = {"snapshot": "not-needed", "t_copy": 0.0, "t_infer": 0.0, "err": ""}

    wide, fold = None, set()
    if std_casts:
        tainted = _plugin_tainted(gr)
        snap = None
        try:
            snap, tm = _type_snapshot(gr)
            info.update(tm, snapshot="ok")
        except Exception as e:
            info.update(snapshot="fallback", err="%s: %s" % (type(e).__name__, str(e)[:200]))
        wide = _WideTypes(gr, snap, tainted)
        fold = _castelim_fold_ids(gr)

    def deny(p):
        return p is not None and (not _is_std(p) or p.op_type in CASTELIM_DENY)

    def is_cast(p):
        return p is not None and p.op_type == "Cast" and _is_std(p)

    def protect_reasons(out):
        r = [name for name, hit in (("graph-output", out in gout), ("subgraph-output", out in sub_outs),
                                    ("pinned", out in pinned), ("subgraph-ref", out in sub_refs),
                                    ("plugin-consumer", any(not _is_std(c) for c in cons0.get(out, ())))) if hit]
        return r

    def qhit(n):
        p = prod0.get(n.input[0])
        if deny(p) or (is_cast(p) and p.input and deny(prod0.get(p.input[0]))):
            return True
        for c in cons0.get(n.output[0], ()):
            if deny(c) or (is_cast(c) and any(deny(c2) for c2 in cons0.get(c.output[0], ()))):
                return True
        return False

    legacy_n = drop_noop_casts(gr)
    alive = {o for n in gr.nodes for o in n.output}
    rows, delete, stats = [], [], collections.Counter()
    for n in cast_like:
        out, variant = n.output[0], "standard"
        row = {"file": src, "output_tensor_name": out, "node_name": n.name, "variant": variant, "set": "neither",
               "deleted": "n", "failing_predicate": "", "judged_class": "", "input_elem_type": "", "to": "",
               "known_by_declared": "", "known_by_initializer": "", "known_by_inferred": "", "legacy_gap_guard": "",
               "unknown_reason": "", "snapshot_fallback": "y" if info["snapshot"] == "fallback" else "n"}
        rows.append(row)
        if out not in alive:
            pr, gap = protect_reasons(out), ""
            if "pinned" in pr:
                gap = "pinned"
            elif "plugin-consumer" in pr:
                gap = "plugin-consumer"
            elif variant == "standard" and qhit(n):
                gap = "denylist"
            elif "subgraph-output" in pr:
                gap = "other:subgraph-output"
            row.update(set="LEGACY", deleted="y", judged_class="f_legacy", legacy_gap_guard=gap)
            stats["legacy"] += 1
            if gap:
                stats["legacy_gap:" + gap] += 1
            continue
        to = attr(n, "to")
        row["to"] = _tname(to)
        if id(n) in fold:
            row.update(failing_predicate="6", judged_class="a")
            continue
        pr = protect_reasons(out)
        if pr:
            row.update(failing_predicate="4" if pr == ["plugin-consumer"] else "3", judged_class="c",
                       unknown_reason="+".join(pr))
            continue
        if qhit(n):
            row.update(failing_predicate="5", judged_class="q")
            continue
        e, reason, fl = wide.dtype_wide(orig_in[id(n)])
        row.update(known_by_declared=fl[0], known_by_initializer=fl[1], known_by_inferred=fl[2])
        if e is None:
            row.update(failing_predicate="1", judged_class="d", unknown_reason=reason)
            stats["unknown:" + reason] += 1
        elif e != to:
            row.update(failing_predicate="1", judged_class="e", input_elem_type=_tname(e))
        elif e in _NONNUMERIC:
            row.update(failing_predicate="2", judged_class="g", input_elem_type=_tname(e))
        else:
            row.update(set="NEW", deleted="y", judged_class="f_new", input_elem_type=_tname(e))
            delete.append(n)
            stats["new"] += 1
            for k, f in zip(("declared", "initializer", "inferred"), fl):
                if f:
                    stats["new_source:" + k] += 1
    for n in delete:
        gr.replace_uses(n.output[0], n.input[0])
    gone = {id(n) for n in delete}
    gr.nodes[:] = [n for n in gr.nodes if id(n) not in gone]
    gr.reindex()
    # cleanup: no value_info entry may survive for a deleted Cast's output
    removed_names = {n.output[0] for n in delete}
    keep = [v for v in gr.g.value_info if v.name not in removed_names]
    if len(keep) != len(gr.g.value_info):
        del gr.g.value_info[:]
        gr.g.value_info.extend(keep)
    for nm in removed_names:
        gr.vi.pop(nm, None)
    for nm in removed_names:
        assert nm not in gr.init and nm not in gout
    if info["snapshot"] == "ok":
        stats["snapshot_ok"] += 1
    elif info["snapshot"] == "fallback":
        stats["snapshot_fallback"] += 1
    print("castelim: judged %d casts, deleted %d (LEGACY %d + NEW %d); classes %s; snapshot %s%s (copy %.2fs, "
          "infer %.2fs); wall %.2fs" % (
              len(rows), legacy_n + len(delete), legacy_n, len(delete),
              dict(sorted(collections.Counter(r["judged_class"] for r in rows).items())), info["snapshot"],
              " [" + info["err"] + "]" if info["err"] else "", info["t_copy"], info["t_infer"], time.time() - t_start))
    if legacy_n != stats["legacy"]:
        stats["legacy_deleted_outside_cast_like_rows"] = legacy_n - stats["legacy"]
    print("castelim: %s" % dict(sorted(stats.items())))
    rec = os.environ.get("CASTELIM_RECORD_CSV")
    if rec:
        with open(rec, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_CASTELIM_FIELDS)
            w.writeheader()
            w.writerows(rows)
    dump = os.environ.get("CASTELIM_DUMP_DIR")
    if dump:
        os.makedirs(dump, exist_ok=True)
        _castelim_dump(gr, os.path.join(dump, os.path.basename(dst) + ".ckpt.onnx"))
    return legacy_n, len(delete)




CE_MAX_TENSOR_BYTES = 64 << 20      # --const-eval caps, checked on evaluated values before anything is materialised
CE_MAX_REGION_BYTES = 256 << 20     # distinct frontier bytes in one region
CE_MAX_REGION_TRANSIENT_BYTES = 8 << 30  # distinct evaluated bytes in one region incl. transient internals (session-memory guard)
CE_MAX_ELEMS = 1 << 24
CE_MAX_GRAPH_BYTES = 256 << 20      # distinct admitted frontier bytes per graph
CE_MAX_TRANSIENT_BYTES = 1 << 30    # region-internal (non-frontier) values: evaluated in-session only, never materialised
CE_MAX_TRANSIENT_ELEMS = 1 << 28
CE_RANDOM_OPS = {"RandomUniform", "RandomUniformLike", "RandomNormal", "RandomNormalLike", "Multinomial", "Bernoulli"}
# CONSTPRICE census op types (originals) plus the form-B census comparison/logic/Log ops, minus the float-reducing
# and resampling ops ReduceSum, MatMul, LayerNormalization, CumSum, Resize
CE_OPS = {
    "Add", "And", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape", "Cos", "Div", "Equal", "Exp", "Expand",
    "EyeLike", "Flatten", "Gather", "Greater", "Identity", "Less", "Log", "Max", "Mod", "Mul", "Not", "Pow", "Range", "Relu",
    "Reshape", "Resize", "ScatterND", "Shape", "Sigmoid", "Sin", "Slice", "Split", "Squeeze", "Sub", "Tile", "Transpose",
    "Unsqueeze", "Where",
}


CE_V2_OPS = {"ReduceSum", "ReduceMean", "BatchNormalization", "MatMul", "CumSum", "Conv"}
# Frontier budget for one evaluated region: past this total the
# region gate demotes its largest roots back to runtime instead
# of materializing them (rc10; priced by petrlearn-001).
CE_REGION_FRONTIER_BUDGET = 64 << 20
_CEV2_STATE = {"on": False, "records": None, "subs_dir": None}
# 0.1.4 --debug-log: payloads stashed by the post hooks, written once by _write_debug_log at end of run.
_DEBUG_STATE = {"sites": [], "folds": {"std": [], "ln": []}}


def _write_debug_log(path):
    doc = {"regions": _CEV2_STATE.get("records") or [],
           "sites": list(_DEBUG_STATE["sites"]),
           "folds": {"std": list(_DEBUG_STATE["folds"]["std"]), "ln": list(_DEBUG_STATE["folds"]["ln"])}}
    try:
        with open(path, "w") as f:
            json.dump(doc, f, indent=1)
        print("debug-log: wrote %s" % path)
    except Exception as e:
        print("debug-log: WARNING could not write %s: %s" % (path, e))


def _cev2_cleanup_subs():
    # 0.1.4: remove exactly this run's const-eval temp dir (recorded subs_dir, a.dst-derived by
    # _x_consteval); never glob. No-op if const-eval did not run.
    d = _CEV2_STATE.get("subs_dir")
    if not d:
        return
    import shutil as _shutil
    if os.path.isdir(d):
        try:
            _shutil.rmtree(d)
            print("const-eval: removed temp subs %s" % d)
        except Exception as e:
            print("const-eval: WARNING could not remove temp subs %s: %s" % (d, e))


def _cev2_admit_node(n):
    """Node-local v2 admission (design v2 S2.2/S4): domain guard (F8) and, for BatchNormalization, the
    training_mode attribute guard and the output-form guard. Axes guards are region-level
    (_cev2_region_guard). The caller additionally requires _is_std(n) and no GRAPH attributes."""
    if n.domain not in ("", "ai.onnx") or n.op_type not in CE_V2_OPS:
        return False
    if n.op_type == "BatchNormalization":
        tm = [a.i for a in n.attribute if a.name == "training_mode"]
        if not tm or tm[0] != 1:
            return False
        if len(n.output) != 3 or not all(n.output):
            return False
    return True


def _cev2_tensor_of(gr, name):
    """The TensorProto behind a constant leaf name (initializer or Constant node), else None."""
    if name in gr.init:
        return gr.init[name]
    p = gr.prod.get(name)
    if p is not None and p.op_type == "Constant":
        t, _ = _constant_tensor(p)
        return t
    return None


def _cev2_rank_of(gr, name):
    """Static rank of a tensor name from its initializer / Constant tensor / value_info, else None."""
    t = _cev2_tensor_of(gr, name)
    if t is not None:
        return len(t.dims)
    vi = gr.vi.get(name) if isinstance(gr.vi, dict) else None
    if vi is not None and vi.type.tensor_type.HasField("shape"):
        return len(vi.type.tensor_type.shape.dim)
    for v in gr.g.input:
        if v.name == name and v.type.tensor_type.HasField("shape"):
            return len(v.type.tensor_type.shape.dim)
    return None


_CEV2_DERIVE_BIN = {"Mul", "Add", "Sub", "Div"}
_CEV2_DERIVE_UNARY = {"Identity", "Cast", "Neg", "Abs", "Relu", "LeakyRelu",
                      "Elu", "Sigmoid", "Tanh", "Softplus", "Softsign", "Exp",
                      "Log", "Sqrt", "Reciprocal", "Sin", "Cos", "Floor",
                      "Ceil", "Round", "Sign", "Erf", "Clip"}
_CEV2_DERIVE_DEPTH = 8


def _cev2_static_axes_values(gr, n):
    """Explicit static axes of a Reduce node as a list, else None.

    This is deliberately narrower than target-node axes handling: a
    producer Reduce is rank-determined only when its axes are an
    attribute or a constant int64 tensor input. Absent axes are not
    treated as statically resolved here.
    """
    has_attr = any(a.name == "axes" for a in n.attribute)
    has_input = len(n.input) > 1 and bool(n.input[1])
    if has_attr and has_input:
        return None
    if has_input:
        t = _cev2_tensor_of(gr, n.input[1])
        if t is None or t.data_type != onnx.TensorProto.INT64:
            return None
        return [int(v) for v in numpy_helper.to_array(t).reshape(-1)]
    if has_attr:
        return [int(v) for a in n.attribute if a.name == "axes" for v in a.ints]
    return None


def _cev2_derived_rank_of(gr, name, depth=0, seen=frozenset()):
    """Static rank, extended by the Track A producer-derivation rule.

    Directly declared ranks win. Otherwise a standard-domain producer
    may determine the rank only when every non-empty input resolves
    recursively (depth bound 8). ReduceMean/ReduceSum producers also
    determine rank when their axes are explicit and static; any
    unresolvable input or axes value fails the whole derivation.
    """
    direct = _cev2_rank_of(gr, name)
    if direct is not None:
        return direct
    if depth >= _CEV2_DERIVE_DEPTH:
        return None
    p = gr.prod.get(name)
    if p is None or p.domain not in ("", "ai.onnx") or id(p) in seen:
        return None
    seen = seen | {id(p)}
    if p.op_type in _CEV2_DERIVE_BIN or p.op_type in _CEV2_DERIVE_UNARY:
        ranks = []
        for inp in p.input:
            if not inp:
                continue
            r = _cev2_derived_rank_of(gr, inp, depth + 1, seen)
            if r is None:
                return None
            ranks.append(r)
        return max(ranks) if ranks else None
    if p.op_type in ("ReduceMean", "ReduceSum"):
        if not p.input or not p.input[0]:
            return None
        input_rank = _cev2_derived_rank_of(gr, p.input[0], depth + 1, seen)
        if input_rank is None:
            return None
        vals = _cev2_static_axes_values(gr, p)
        if vals is None:
            return None
        if vals:
            norm = []
            for v in vals:
                a = v + input_rank if v < 0 else v
                if a < 0 or a >= input_rank:
                    return None
                norm.append(a)
            if len(set(norm)) != len(norm):
                return None
            removed = len(norm)
        else:
            noop = [a.i for a in p.attribute if a.name == "noop_with_empty_axes"]
            removed = 0 if noop and noop[0] == 1 else input_rank
        keepdims = [a.i for a in p.attribute if a.name == "keepdims"]
        if keepdims and keepdims[0] == 0:
            return input_rank - removed
        return input_rank
    return None


def _cev2_axes_reason(gr, n, opset):
    """None if the ReduceSum/ReduceMean node's axes pass the S4 guards (F10), else the named skip reason."""
    import onnx.defs
    has_attr = any(a.name == "axes" for a in n.attribute)
    has_input = len(n.input) > 1 and bool(n.input[1])
    try:
        schema = onnx.defs.get_schema(n.op_type, opset, "")
    except Exception:
        schema = None
    if has_attr and has_input:
        return "axes-malformed"
    if has_input and schema is not None and len(schema.inputs) < 2:
        return "axes-malformed"
    if has_attr and schema is not None and "axes" not in schema.attributes:
        return "axes-malformed"
    if has_input:
        t = _cev2_tensor_of(gr, n.input[1])
        if t is None:
            return "axes-nonstatic"
        if t.data_type != onnx.TensorProto.INT64:
            return "axes-dtype"
        vals = [int(v) for v in numpy_helper.to_array(t).reshape(-1)]
    elif has_attr:
        vals = [int(v) for a in n.attribute if a.name == "axes" for v in a.ints]
    else:
        if opset >= 18:
            return "axes-absent"
        return None
    if not vals:
        return "axes-empty"
    rank = _cev2_derived_rank_of(gr, n.input[0]) if n.input else None
    if rank is None:
        return "rank-unknown"
    norm = []
    for v in vals:
        a = v + rank if v < 0 else v
        if a < 0 or a >= rank:
            return "axes-range"
        norm.append(a)
    if len(set(norm)) != len(norm):
        return "axes-duplicate"
    return None


def _cev2_region_guard(gr, region, need, opset, protected):
    """S4 region-level guards for a v2-touched region; returns the named skip reason or None."""
    graph_inputs = {v.name for v in gr.g.input}
    sparse_names = {t.name for t in gr.g.sparse_initializer}
    for name in need:
        if name in gr.init and name in graph_inputs:
            return "leaf-overridable"
        t = gr.init.get(name)
        if t is not None and _is_ext(t):
            return "leaf-external"
        if name in sparse_names:
            return "leaf-sparse"
    for n in region:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.type == onnx.AttributeProto.TENSOR and a.t.data_location == onnx.TensorProto.EXTERNAL:
                    return "leaf-external"
                if a.type == onnx.AttributeProto.SPARSE_TENSOR:
                    return "leaf-sparse"
        elif n.op_type in ("ReduceSum", "ReduceMean"):
            r = _cev2_axes_reason(gr, n, opset)
            if r:
                return r
        elif n.op_type == "BatchNormalization":
            if len(n.output) != 3 or not all(n.output):
                return "bn-output-form"
            for o in n.output[1:]:
                if gr.cons.get(o) or o in protected:
                    return "bn-output-consumed"
    return None


def _ce_digest(v):
    h = hashlib.md5()
    h.update(("%s|%s|" % (v.dtype.str, v.shape)).encode())
    if v.dtype == object:
        h.update(b"\0".join(x if isinstance(x, bytes) else str(x).encode() for x in v.reshape(-1)))
    else:
        h.update(np.ascontiguousarray(v).reshape(-1).view(np.uint8))
    return h.hexdigest()


def _ce_unstable(n, opset):
    """Same test as the fold's stable(): beyond opset 15 the installed onnxruntime cannot run the node as written."""
    if opset <= 15:
        return False
    import onnx.defs
    try:
        s15 = onnx.defs.get_schema(n.op_type, 15, "")
    except Exception:
        return False
    if onnx.defs.get_schema(n.op_type, opset, "").since_version == s15.since_version:
        return False
    names = {a.name for a in n.attribute}
    if not names <= set(s15.attributes) or len([i for i in n.input if i]) > s15.max_input:
        return True
    return any(a.name == "reduction" and a.s in (b"max", b"min") for a in n.attribute)


def _cev2_split_region(gr, region):
    """Split a constant region at the nodes the whitelist check in consteval
    would reject (the _bad_entry test, with the region's own v2_touched for the
    CE_V2_OPS carve-out). Returns None when every region node is admissible.
    Else (subs, dropped, bad_labels): the maximal connected sets of admissible
    nodes whose inputs stay inside the set or on constant leaves (initializers
    and Constant outputs); every other region node is dropped and stays in the
    graph. Sound by construction: a kept node's inputs are leaves or kept
    outputs only, so each sub-region evaluates exactly as a standalone region
    would."""
    vt = any(_cev2_admit_node(n) for n in region)

    def admissible(n):
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
            return False
        if not _is_std(n):
            return False
        return n.op_type in CE_OPS or (vt and _cev2_admit_node(n))

    cand = {id(n): n for n in region if admissible(n)}
    if len(cand) == len(region):
        return None
    leaves = set(gr.init)
    for n in gr.nodes:
        if n.op_type == "Constant":
            leaves.update(o for o in n.output if o)
    changed = True
    while changed:
        changed = False
        avail = leaves | {o for n in cand.values() for o in n.output if o}
        for nid in [k for k, n in cand.items() if any(i and i not in avail for i in n.input)]:
            del cand[nid]
            changed = True
    parent = {k: k for k in cand}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n in cand.values():
        for i in n.input:
            p = gr.prod.get(i) if i else None
            if p is not None and id(p) in cand:
                parent[find(id(n))] = find(id(p))
    groups2 = collections.defaultdict(list)
    for n in cand.values():
        groups2[find(id(n))].append(n)
    subs = [g for g in groups2.values() if g]
    badl = sorted({(n.op_type if (n.op_type not in CE_OPS or n.domain not in ("", "ai.onnx"))
                    else "non-standard " + n.op_type)
                   for n in region if not admissible(n)})
    return subs, len(region) - len(cand), badl


def consteval(gr):
    """--const-eval: terminal evaluation of the constant regions left in the output. A region is a connected component
    (producer -> consumer edges only) of the constant nodes: nodes whose every input is an initializer, a Constant
    output or another constant node. A region is evaluated with the fold's evaluator (onnxruntime, or the reference
    evaluator for nodes beyond onnxruntime's opset) and replaced by initializers for its frontier values. It is
    skipped, producers kept, when it holds an op outside CE_OPS, when a frontier is a graph output, is read in a
    subgraph or is _pinned, when external inputs cannot be read within the lazy-fold budget, or when an evaluated value
    breaks the caps (CE_*; region and graph byte totals count distinct values only). Returns a Counter."""
    import onnx.defs
    st = collections.Counter()
    if _CEV2_STATE["on"]:
        _CEV2_STATE["records"] = []
    opset = max([o.version for o in gr.model.opset_import if o.domain in ("", "ai.onnx")] or [15])
    const, isc = set(gr.init), {}
    changed = True
    while changed:
        changed = False
        for n in gr.nodes:
            if id(n) in isc:
                continue
            ins = [i for i in n.input if i]
            is_const_node = n.op_type == "Constant" and n.domain in ("", "ai.onnx")
            if (is_const_node if not ins else all(i in const for i in ins)):
                isc[id(n)] = n
                const.update(o for o in n.output if o)
                changed = True
    cnodes = [n for n in gr.nodes if id(n) in isc]
    if not cnodes:
        return st
    parent = {id(n): id(n) for n in cnodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n in cnodes:
        for i in n.input:
            p = gr.prod.get(i) if i else None
            if p is not None and id(p) in isc:
                parent[find(id(n))] = find(id(p))
    groups = collections.defaultdict(list)
    for n in cnodes:
        groups[find(id(n))].append(n)
    st["regions"] = len(groups)
    protected = {o.name for o in gr.g.output} | _pinned(gr) | subgraph_refs(gr)
    graph_digests, folded_nodes, removed_names, fold_ids = {}, 0, set(), set()
    work = []
    _demote_budget = [512]
    def _demote(region, overs_roots, sizes):
        # Frontier pruning, downward-closed: demote the producers of
        # oversized roots plus every in-region consumer of their outputs
        # (those consumers keep reading the runtime tensors), and keep
        # retreating while a kept-produced tensor feeding the demoted
        # cone is itself oversized. Returns the kept sub-region or None.
        if _demote_budget[0] <= 0:
            return None
        ids = {id(n) for n in region}
        byid = {id(n): n for n in region}
        D = set()
        for o in overs_roots:
            pn = gr.prod.get(o)
            if pn is not None and id(pn) in ids and pn.op_type != "Constant":
                D.add(id(pn))
        if not D:
            return None
        changed = True
        while changed:
            changed = False
            kept = ids - D
            for d in list(D):
                for oo in byid[d].output:
                    if not oo:
                        continue
                    for c in gr.cons.get(oo, []):
                        if id(c) in kept:
                            D.add(id(c)); kept.discard(id(c)); changed = True
            for d in list(D):
                for i in byid[d].input:
                    if not i:
                        continue
                    pn = gr.prod.get(i)
                    if pn is not None and id(pn) in kept and pn.op_type != "Constant":
                        sz = sizes.get(i)
                        if sz is not None and sz > CE_MAX_TENSOR_BYTES:
                            D.add(id(pn)); kept.discard(id(pn)); changed = True
            if len(D) >= len(region):
                return None
        kept_nodes = [n for n in region if id(n) not in D]
        kept_ids = {id(n) for n in kept_nodes}
        for n in kept_nodes:
            for oo in n.output:
                if not oo:
                    continue
                if any(id(c) not in kept_ids for c in gr.cons.get(oo, [])):
                    sz = sizes.get(oo)
                    if sz is not None and sz > CE_MAX_TENSOR_BYTES:
                        return None
        _demote_budget[0] -= len(D)
        return kept_nodes
    for region in groups.values():
        if any(n.op_type in CE_RANDOM_OPS or _random_refusal(gr, n) for n in region):
            work.append(region)
            continue
        split = _cev2_split_region(gr, region)
        if split is None:
            work.append(region)
            continue
        subs, dropped, badl = split
        if not subs:
            work.append(region)
            continue
        st["skipped: op outside the whitelist [%s]" % ",".join(badl)] += dropped
        st["regions split"] += 1
        st["split sub-regions"] += len(subs)
        work.extend(subs)
    for region in work:
        ids = {id(n) for n in region}
        rec = None
        v2_touched = False
        if _CEV2_STATE["on"]:
            admitted_ops = {}
            for n in region:
                if _cev2_admit_node(n):
                    admitted_ops[n.op_type] = admitted_ops.get(n.op_type, 0) + 1
            v2_touched = bool(admitted_ops)
            node_keys = sorted("%s|%s" % (n.op_type, n.output[0] if n.output else "") for n in region)
            rec = {"graph_idx": None, "graph_name": gr.g.name,
                   "region_id": hashlib.md5("\n".join(node_keys).encode()).hexdigest(),
                   "node_names": sorted(n.name for n in region), "node_keys": node_keys,
                   "node_count": len(region), "admitted_ops": admitted_ops, "v2_touched": v2_touched,
                   "disposition": "pending", "frontier_names": [], "frontier_distinct_bytes": 0,
                   "evaluator_engine": None, "frontier_digests": {}}
            _CEV2_STATE["records"].append(rec)
        outs = [o for n in region for o in n.output if o]
        rnd = sorted({n.op_type for n in region if n.op_type in CE_RANDOM_OPS or _random_refusal(gr, n)})
        if rnd:
            st["skipped: random op " + ",".join(rnd)] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:random-op"
            continue
        def _bad_entry(n):
            if n.op_type not in CE_OPS or n.domain not in ("", "ai.onnx") or not _is_std(n) \
                    or any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
                if v2_touched and _cev2_admit_node(n) and _is_std(n) \
                        and not any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
                    return None
                return n.op_type if n.op_type not in CE_OPS or n.domain not in ("", "ai.onnx") else "non-standard " + n.op_type
            return None
        bad = sorted({e for n in region for e in (_bad_entry(n),) if e})
        if bad:
            form_reason = None
            if _CEV2_STATE["on"]:
                for n in region:
                    if n.op_type == "BatchNormalization" and n.domain in ("", "ai.onnx"):
                        tm = [a.i for a in n.attribute if a.name == "training_mode"]
                        if tm and tm[0] == 1 and (len(n.output) != 3 or not all(n.output)):
                            form_reason = "bn-output-form"
                            break
            if form_reason:
                st["cev2 skipped: " + form_reason] += len(region)
                if rec is not None:
                    rec["disposition"] = "skip:" + form_reason
                continue
            st["skipped: op outside the whitelist [%s]" % ",".join(bad)] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:op-outside-whitelist"
            continue
        roots = [o for o in outs if o in protected or any(id(c) not in ids for c in gr.cons.get(o, []))]
        if any(o in protected for o in outs):
            st["skipped: protected frontier"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:protected-frontier"
            continue
        if not roots:
            if rec is not None:
                rec["disposition"] = "no-frontier"
            continue
        need = {i for n in region for i in n.input if i and i not in set(outs)}
        ext = {i: _ext_nbytes(gr.init[i]) for i in need if i in gr.init and _is_ext(gr.init[i])}
        if any(b > LAZY_FOLD_MAX_TENSOR or gr.tensor_array(gr.init[i]) is None for i, b in ext.items()) \
                or sum(ext.values()) > LAZY_FOLD_TOTAL:
            st["skipped: external input over the lazy-fold budget"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:external-budget"
            continue
        if v2_touched:
            reason = _cev2_region_guard(gr, region, need, opset, protected)
            if reason:
                st["cev2 skipped: " + reason] += len(region)
                if rec is not None:
                    rec["disposition"] = "skip:" + reason
                continue
        sub = onnx.ModelProto()
        sub.ir_version = min(gr.model.ir_version, 8)
        sub.opset_import.add(domain="", version=opset)
        sub.graph.name = "consteval"
        sub.graph.initializer.extend(t for k, t in gr.init.items() if k in need)
        for n in region:
            t, form = _constant_tensor(n) if n.op_type == "Constant" else (None, None)
            if t is not None:
                cp = onnx.TensorProto()
                cp.CopyFrom(t)
                cp.name = n.output[0]
                sub.graph.initializer.append(cp)
            else:
                sub.graph.node.append(n)
        sub.graph.node.extend(n for n in gr.nodes if n.op_type == "Constant" and n.output[0] in need)
        inl = [numpy_helper.from_array(np.ascontiguousarray(gr.tensor_array(t)), t.name) if _is_ext(t) else t
               for t in sub.graph.initializer]
        del sub.graph.initializer[:]
        sub.graph.initializer.extend(inl)
        sub.graph.output.extend(helper.make_empty_tensor_value_info(o) for o in outs)
        too_big = False
        try:
            typed = onnx.shape_inference.infer_shapes(sub)
        except Exception:
            typed = sub
        types = {}
        _rootset = set(roots)
        _overs = []
        _sizes = {}
        for v in typed.graph.value_info:
            tt = v.type.tensor_type
            types[v.name] = tt.elem_type
            if tt.HasField("shape") and all(d.HasField("dim_value") for d in tt.shape.dim) and tt.elem_type in _ITEMSIZE:
                ne = int(np.prod([d.dim_value for d in tt.shape.dim], dtype=np.int64)) if tt.shape.dim else 1
                _sizes[v.name] = ne * _ITEMSIZE[tt.elem_type]
                if v.name in _rootset:
                    if ne > CE_MAX_ELEMS or ne * _ITEMSIZE[tt.elem_type] > CE_MAX_TENSOR_BYTES:
                        _overs.append(v.name)
                elif ne > CE_MAX_TRANSIENT_ELEMS or ne * _ITEMSIZE[tt.elem_type] > CE_MAX_TRANSIENT_BYTES:
                    too_big = True
        if _overs and not too_big:
            _new = _demote(region, _overs, _sizes)
            if _new is not None:
                st["frontier pruned (requeued)"] += len(region) - len(_new)
                if rec is not None:
                    rec["disposition"] = "pruned-requeue"
                work.append(_new)
                continue
        if too_big or _overs:
            st["skipped: cap (inferred size)"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:cap-inferred"
            continue
        del sub.graph.output[:]
        for o in outs:
            sub.graph.output.append(helper.make_tensor_value_info(o, types[o], None) if types.get(o)
                                    else helper.make_empty_tensor_value_info(o))
        if _int_divmod_hazards(sub):
            st["skipped: integer Div/Mod by zero or MIN/-1"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:int-divmod"
            continue
        if v2_touched:
            sub.opset_import[0].version = opset
            try:
                engine, evaluate = _fold_evaluator()
                if engine != "onnxruntime":
                    raise RuntimeError("cev2 requires the onnxruntime fold evaluator, got %s" % engine)
                values = evaluate(sub, outs)
                again = evaluate(sub, outs)
            except Exception as e:
                print("NOTE const-eval-v2: region of %d nodes not evaluable (%s: %s)" % (
                    len(region), type(e).__name__, str(e)[:300].replace("\n", " ")))
                st["cev2 skipped: evaluator"] += len(region)
                if rec is not None:
                    rec["disposition"] = "skip:evaluator"
                continue
            if any(_ce_digest(np.asarray(a)) != _ce_digest(np.asarray(b)) for a, b in zip(values, again)):
                st["cev2 skipped: selfcheck"] += len(region)
                if rec is not None:
                    rec["disposition"] = "skip:selfcheck"
                continue
            if rec is not None:
                rec["evaluator_engine"] = engine
                if _CEV2_STATE["subs_dir"]:
                    os.makedirs(_CEV2_STATE["subs_dir"], exist_ok=True)
                    with open(os.path.join(_CEV2_STATE["subs_dir"], rec["region_id"] + ".onnx"), "wb") as f:
                        f.write(sub.SerializeToString())
        else:
            use_ref = any(_ce_unstable(n, opset) for n in region)
            sub.opset_import[0].version = opset if use_ref else min(15, opset)
            try:
                engine, evaluate = _reference_evaluator() if use_ref else _fold_evaluator()
                try:
                    values = evaluate(sub, outs)
                except Exception:
                    if use_ref:
                        raise
                    sub.opset_import[0].version = opset
                    engine, evaluate = _reference_evaluator()
                    values = evaluate(sub, outs)
            except Exception as e:
                print("NOTE const-eval: region of %d nodes not evaluable (%s: %s) nodes=%s" % (
                    len(region), type(e).__name__, str(e)[:300].replace("\n", " "), [(n.op_type, n.name) for n in region][:6]))
                st["skipped: evaluation failed [%s]" % ",".join(sorted({n.op_type for n in region}))] += len(region)
                if rec is not None:
                    rec["disposition"] = "skip:evaluation-failed"
                continue
        values = [np.asarray(v) for v in values]
        _rootset = set(roots)
        _sizes = {o: int(v.nbytes) for o, v in zip(outs, values)}
        _overs = [o for o, v in zip(outs, values) if o in _rootset and (v.size > CE_MAX_ELEMS or v.nbytes > CE_MAX_TENSOR_BYTES)]
        _trans_bad = any(v.size > CE_MAX_TRANSIENT_ELEMS or v.nbytes > CE_MAX_TRANSIENT_BYTES for o, v in zip(outs, values) if o not in _rootset)
        _new = _demote(region, _overs, _sizes) if _overs and not _trans_bad else None
        if _new is not None:
            st["frontier pruned (requeued)"] += len(region) - len(_new)
            if rec is not None:
                rec["disposition"] = "pruned-requeue"
            work.append(_new)
            continue
        if _overs or _trans_bad:
            st["skipped: cap (evaluated tensor)"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:cap-evaluated-tensor"
            continue
        digest = {o: _ce_digest(v) for o, v in zip(outs, values)}
        by_name = dict(zip(outs, values))
        region_bytes = {digest[o]: by_name[o].nbytes for o in roots}
        if sum(region_bytes.values()) > CE_REGION_FRONTIER_BUDGET:
            _tot = sum(region_bytes.values())
            _seen = set()
            _pick = []
            for _o in sorted(roots, key=lambda o: -by_name[o].nbytes):
                if _tot <= CE_REGION_FRONTIER_BUDGET:
                    break
                if digest[_o] in _seen:
                    continue
                _seen.add(digest[_o])
                _pick.append(_o)
                _tot -= by_name[_o].nbytes
            _new = _demote(region, _pick, _sizes) if _pick else None
            if _new is not None:
                st["frontier pruned (requeued)"] += len(region) - len(_new)
                if rec is not None:
                    rec["disposition"] = "pruned-requeue"
                work.append(_new)
                continue
            st["skipped: cap (region evaluated bytes)"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:cap-region-bytes"
            continue
        if sum({digest[o]: by_name[o].nbytes for o in outs}.values()) > CE_MAX_REGION_TRANSIENT_BYTES:
            st["skipped: cap (region transient bytes)"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:cap-region-transient"
            continue
        new = {digest[o]: by_name[o].nbytes for o in roots if digest[o] not in graph_digests}
        if sum(graph_digests.values()) + sum(new.values()) > CE_MAX_GRAPH_BYTES:
            st["skipped: cap (graph distinct frontier bytes)"] += len(region)
            if rec is not None:
                rec["disposition"] = "skip:cap-graph-bytes"
            continue
        graph_digests.update(new)
        st["frontier bytes (non-distinct)"] += sum(by_name[o].nbytes for o in roots)
        for o in roots:
            v = by_name[o]
            gr.add_initializer(o, v if v.ndim == 0 else np.ascontiguousarray(v))
        fold_ids |= ids
        removed_names.update(outs)
        folded_nodes += len(region)
        st["regions folded"] += 1
        st["engine: " + engine] += 1
        if rec is not None:
            rec["disposition"] = "folded"
            rec["frontier_names"] = list(roots)
            rec["frontier_distinct_bytes"] = int(sum({digest[o]: by_name[o].nbytes for o in roots}.values()))
            rec["evaluator_engine"] = engine
            rec["frontier_digests"] = {o: digest[o] for o in roots}
            if v2_touched:
                st["cev2 regions folded"] += 1
                st["cev2 nodes folded"] += len(region)
    if fold_ids:
        gr.nodes = [n for n in gr.nodes if id(n) not in fold_ids]
        gr.reindex()
        for o in removed_names:
            gr.vi.pop(o, None)
        keep = [v for v in gr.g.value_info if v.name not in removed_names]
        del gr.g.value_info[:]
        gr.g.value_info.extend(keep)
        if gr.model.ir_version >= 4:
            initdedup(gr, st)
    st["nodes folded"] = folded_nodes
    st["distinct frontier bytes"] = sum(graph_digests.values())
    return st



def _const_residue(g):
    """Constant-computable residue of the final graph: nodes whose inputs
    are all constant (initializer-reachable) yet remain in the graph.
    Print-only diagnostic; never mutates the graph."""
    const = set(i.name for i in g.initializer)
    nodes = list(g.node)
    consumers = {}
    remaining = {}
    queue = []
    for idx, n in enumerate(nodes):
        if n.op_type == "Constant":
            const.update(n.output)
            continue
        ins = [i for i in n.input if i]
        remaining[idx] = sum(1 for i in ins if i not in const)
        for i in ins:
            consumers.setdefault(i, []).append(idx)
        if ins and remaining[idx] == 0:
            queue.append(idx)
    seen = set()
    while queue:
        idx = queue.pop()
        if idx in seen:
            continue
        seen.add(idx)
        for o in nodes[idx].output:
            if o not in const:
                const.add(o)
                for c in consumers.get(o, []):
                    if c in remaining:
                        remaining[c] -= 1
                        if remaining[c] == 0:
                            queue.append(c)
    return [n for n in nodes
            if n.input and all(i in const for i in n.input if i)]

def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--version", action="version", version="onnx_lean " + __version__)
    ap.description = "onnx_lean " + __version__ + (" -- " + ap.description if ap.description else "")
    ap.add_argument("src", nargs="?", default=None, help="source model (required unless --list-passes is given)")
    ap.add_argument("dst", nargs="?", default=None, help="output path (default: SRC with .lean inserted before the extension)")
    ap.add_argument("--min-concat-inputs", type=int, default=4)
    ap.add_argument("--min-cast-elems", type=int, default=100_000)
    ap.add_argument("--debug-log", metavar="FILE", dest="debug_log", default=None,
                    help="write ONE JSON debug log to FILE at the end of a successful run: "
                         '{"regions": const-eval region records, "sites": rewritten sites, "folds": {"std": [...], "ln": [...]}}')
    ap.add_argument("--qdq-fpn", metavar="AMAX_JSON",
                    help="explicit INT8 (Q/DQ) for /neck/fpn_convs.*; JSON maps each conv input tensor to its amax")
    ap.add_argument("--qdq-value", metavar="TENSOR=AMAX_NPY",
                    help="fake-quantize TENSOR per channel (last axis) with amax from a .npy (accuracy experiments)")
    ap.add_argument("--reshape-dynamic-dim", action="store_true",
                    help="opt-in: Reshape targets whose one dynamic entry is computed by a Shape chain -> -1 for it (off by default; "
                         "verified bit-exact on two models only)")
    ap.add_argument("--force-lazy-extdata", action="store_true",
                    help="keep external tensor data on disk regardless of size (the default engages it automatically "
                         "when the estimated inlined size exceeds %d bytes)" % LAZY_THRESHOLD_BYTES)
    ap.add_argument("--disable", choices=["all"], default=None, metavar="all",
                    help="'all' switches every pass category off (the only accepted value); per-pass names are retired, "
                         "use the --no-<category> switches")
    ap.add_argument("--only", action="append", default=None, metavar="CAT[,CAT...]",
                    help="enable only the named pass categories (all others off); repeatable; combined with --no-<category> "
                         "the result is the intersection")
    ap.add_argument("--list-passes", action="store_true",
                    help="print the pass registry (order, stage, fn, label, category, kind) and exit; needs no source graph")
    ap.add_argument("--list-passes-json", action="store_true",
                    help="like --list-passes, as JSON")
    for _cat in _registry_categories():
        ap.add_argument("--no-" + _cat, action="store_true")
    for _a in ap._actions:
        if _a.option_strings and _a.option_strings[0].startswith("--no-"):
            _a.help = argparse.SUPPRESS
    ap.epilog = "pass categories (--no-<category>, --only): " + ", ".join(_registry_categories())
    args = ap.parse_args()
    return args


def _normalize_args(args):
    # --const-eval is the single const-eval switch (owner ruling 2026-12-24:
    # --const-eval-v2 removed; it had been a merged alias since 2026-12-19).
    if args.dst is None:
        _root, _ext = os.path.splitext(args.src)
        args.dst = _root + ".lean" + (_ext or ".onnx")
        print("output: %s (default name)" % args.dst)
    # 0.1.4: the 20 category switches (--no-<category>, --only, --disable all) are the only pass on/off mechanism.
    # The per-pass internal fields the guards read (args.no_<single> and the positive fields) are derived from
    # PASS_REGISTRY category membership by _apply_categories().
    _apply_categories(args)
    if args.shape_algebra:
        _SA_STATE["on"] = True



def _load_graph(args):
    base_dir = os.path.dirname(os.path.abspath(args.src))
    model = onnx.load(args.src, load_external_data=False)
    estimate, n_ext = estimate_inlined_size(model, os.path.getsize(args.src))
    lazy = args.force_lazy_extdata or estimate > LAZY_THRESHOLD_BYTES
    print("load-mode: %s (estimated inlined size %d bytes = proto %d + %d external tensors, threshold %d%s)" % (
        "LAZY external data" if lazy else "EAGER", estimate, os.path.getsize(args.src), n_ext, LAZY_THRESHOLD_BYTES,
        ", forced by --force-lazy-extdata" if args.force_lazy_extdata else ""))
    if not lazy and n_ext:  # no external tensors: the proto read above already holds every weight (one read of a 700 MB file)
        model = onnx.load(args.src)
    # a dump whose weights were stripped: initializers with a shape but no data (not external) cannot be folded or run
    _empty = [t.name for t in model.graph.initializer if t.data_location != onnx.TensorProto.EXTERNAL
              and not t.raw_data and not t.float_data and not t.int32_data and not t.int64_data and not t.double_data
              and int(np.prod(list(t.dims) or [1])) > 0]
    if _empty:
        raise SystemExit("source model is truncated: %d initializer(s) have no data, e.g. %s" % (len(_empty), _empty[0]))
    # a node input that no graph input, initializer or node output defines (a broken export, e.g. a node renamed to
    # another node's input name): onnx.checker and ONNX Runtime reject the model, so stop here with the name
    _defined = {i.name for i in model.graph.input} | {t.name for t in model.graph.initializer}
    _defined |= {o for n in model.graph.node for o in n.output if o}
    _undef = [(n, i) for n in model.graph.node for i in n.input if i and i not in _defined]
    if _undef:
        n, i = _undef[0]
        raise SystemExit("source model has undefined input %s (node %s, %s); %d such input(s) in total. The source graph is "
                         "invalid; onnx.checker and ONNX Runtime reject it too." % (i, n.name, n.op_type, len(_undef)))
    gr = Graph(model, base_dir, lazy)
    # legacy IR: a value declared both as a graph input and as an initializer (the input is only the default value)
    gr.legacy_dup = {v.name for v in model.graph.input} & {t.name for t in model.graph.initializer}
    gr.rangefold = args.rangefold
    if lazy:
        taken = {_ext_info(t).get("location") for t in _all_tensors(model.graph) if _is_ext(t)}
        gr.sidecar_name, k = os.path.basename(args.dst) + ".extdata", 0
        while gr.sidecar_name in taken:
            k += 1
            gr.sidecar_name = "%s.extdata%d" % (os.path.basename(args.dst), k)
    gr.cost_in = _cost_census(model)
    before = len(gr.nodes)
    return gr, lazy, before


# ==== 0.1.4 table-driven dispatch: PASS_REGISTRY (from pass_registry.py) + executable dispatch data.
# Per row: when(args) -> bool (None = always); run(gr, args, st, row); post(gr, args, st, row) runs after the
# row whether or not its guard passed (it carries print/IO steps that sit between rows in the 0.1.3 source).
# Functions are resolved from globals() at CALL time so the _install_pass_counters wrappers are honoured.
_E, _F, _L = "early", "fold", "late"
_T, _H = "transform", "housekeeping"


def _G(name):
    return globals()[name]


def _x_sites(gr, a, st, row):
    found = _G(row["fn"])(gr)
    st["site_log"] += ["%s\t%s" % (row["label"], x) for x in found]
    print("%s: rewrote %d sites" % (row["label"], len(found)))


def _x_dead(gr, a, st, row):
    print(row["label"] + ":", _G(row["fn"])(gr))


def _x_rmdict(gr, a, st, row):
    removed = _G(row["fn"])(gr)
    print("%s: removed %d nodes %s" % (row["label"], sum(removed.values()), dict(sorted(removed.items()))))


def _x_castelim(gr, a, st, row):
    legacy_n, new_n = castelim_pass(gr, a.src, a.dst)
    print("no-op casts: removed %d cast nodes" % legacy_n)
    print("castelim: removed %d more cast nodes (NEW)" % new_n)


def _x_bn(gr, a, st, row):
    print("%s: folded %d BatchNormalization nodes" % (row["label"], 0 if a.no_fold_batchnorm else fold_batchnorm(gr)))


def _x_feature_casts(gr, a, st, row):
    removed, skipped = drop_feature_casts(gr, a.min_cast_elems)
    print("drop-feature-casts: removed %d cast nodes, skipped %d" % (removed, len(skipped)))
    for s in skipped:
        print("  skipped (not a single-consumer round trip):", s)


def _x_qdq_fpn(gr, a, st, row):
    with open(a.qdq_fpn) as f:
        amax = {k: (v["amax"] if isinstance(v, dict) else float(v)) for k, v in json.load(f).items()}
    print("qdq-fpn: quantized %d convs" % qdq_convs(gr, amax, "/neck/fpn_convs"))


def _x_qdq_value(gr, a, st, row):
    t, path = a.qdq_value.split("=", 1)
    rank = len(gr.shape(t) or [0])
    print("qdq-value: %d tensor" % qdq_tensor(gr, t, np.load(path), axis=rank - 1))


def _x_shapefold(gr, a, st, row):
    n_rep, n_rounds, sf_skips, st["sf_std"] = shapefold(gr)
    print("shapefold: replaced %d Shape nodes with initializers in %d rounds, folded %d standard nodes; remaining "
          "Shape skips %s" % (n_rep, n_rounds, len(st["sf_std"]), dict(sorted(sf_skips.items()))))
    if not a.rangefold:
        gr.sf_guard = True


def _x_fold_constants(gr, a, st, row):
    st["std_folded"], st["ln_folded"] = fold_constants(gr)


def _x_altloop(gr, a, st, row):
    # ALTERNATION_LOOP: members are the rows named in row["members"] (fold_static_gather, fold_constants)
    sg_row, fc_row = [r for r in PASS_REGISTRY if r["order"] in row["members"]]
    for rnd in range(row["rounds"]):
        # governed by the same internal field as the mid-table site (row 27, category constelim): disabled == no sites
        sg = [] if a.no_static_gather else _G(sg_row["fn"])(gr)
        if rnd == 0 or sg:
            print(sg_row["fmt"] % (rnd + 1, len(sg)))
        if not sg:
            break
        std_more = _G(fc_row["fn"])(gr)[0] if fc_row["when"](a) else []  # const-eval off: no folds, break logic intact
        st["std_folded"] = st["std_folded"] + std_more
        if not std_more:
            break


def _x_consteval(gr, a, st, row):
    _CEV2_STATE["on"] = True
    _CEV2_STATE["subs_dir"] = a.dst + ".cev2subs"
    print("const-eval whitelist:", sorted(CE_OPS))
    ce = consteval(gr)
    print("const-eval:", dict(sorted(ce.items())))
    print("const-eval-v2: %d region records" % len(_CEV2_STATE["records"] or []))


def _x_constelim(gr, a, st, row):
    ce = constelim(gr)
    print("constelim:", dict(sorted(ce.items())))


def _x_constelim_dead(gr, a, st, row):
    print(row["label"] + ":", eliminate_dead(gr))
    for k in sorted(gr.stats):
        if k.startswith("B3a") or k.startswith("fold batches evaluated by"):
            print("constelim: %s: %s" % (k, gr.stats[k]))


def _x_arith(gr, a, st, row):
    removed = arith_identities(gr)
    print("arith-identities: removed %d nodes %s" % (sum(removed.values()), dict(sorted(removed.items()))))


def _x_unique_names(gr, a, st, row):
    ren = unique_node_names(gr.nodes)
    if ren:
        print("unique-node-names: renamed %d duplicate node names" % ren)


def _x_initdedup(gr, a, st, row):
    _dst = collections.Counter()
    initdedup(gr, _dst, skip_dead=True)
    print("dedup-initializers: %s" % dict(_dst))


def _p_site_list(gr, a, st, row):
    _DEBUG_STATE["sites"] = list(st["site_log"])


def _p_constant_fold(gr, a, st, row):
    print("constant-fold: folded %d standard nodes" % len(st["std_folded"]))


def _p_refusals(gr, a, st, row):
    print("constant-fold: random-op refusals %s" % dict(sorted((k, v) for k, v in gr.stats.items() if k.startswith("skipped: random op "))))
    if a.rangefold:
        print("rangefold: skipped %s" % dict(sorted(gr.rangefold_skips.items())))


def _p_fold_list(gr, a, st, row):
    _DEBUG_STATE["folds"] = {"std": list(st["sf_std"] + st["std_folded"]), "ln": list(st["ln_folded"])}


def _p_finalize(gr, a, st, row):
    print("nodes: %d -> %d" % (st["before"], len(gr.g.node)))
    ops = collections.Counter(n.op_type for n in gr.g.node)


def _x_residue(gr, a, st, row):
    _res = _const_residue(gr.g)
    _rh = collections.Counter(n.op_type for n in _res)
    print("const-residue: %d %s" % (len(_res), dict(_rh.most_common(8))))


def _r(order, stage, fn, label, category, kind, guard, notes="", when=None, run=None, post=None, **extra):
    d = dict(stage=stage, order=order, fn=fn, label=label, category=category,
             kind=kind, guard=guard, notes=notes, when=when, run=run, post=post)
    d.update(extra)
    return d


PASS_REGISTRY = [
    # ---------------------------------------------------------------- early
    _r(1, _E, "castelim_pass", "castelim", "castelim", _T, "args.castelim",
       when=lambda a: a.castelim, run=_x_castelim),
    _r(2, _E, "drop_noop_casts", "no-op casts", None, _H, "not args.castelim",
       when=lambda a: not a.castelim,
       run=lambda gr, a, st, row: print("no-op casts: removed %d cast nodes" % drop_noop_casts(gr))),
    _r(3, _E, "fold_batchnorm", "fold-batchnorm", "fold-batchnorm", _T, "ternary args.no_fold_batchnorm",
       run=_x_bn),
    _r(4, _E, "drop_feature_casts", "drop-feature-casts", "castelim", _T, "args.drop_feature_casts",
       when=lambda a: a.drop_feature_casts, run=_x_feature_casts),
    _r(5, _E, "fold_attn_mask", "fold-attn-mask", "fold-attn-mask", _T, "args.fold_attn_mask",
       when=lambda a: a.fold_attn_mask,
       run=lambda gr, a, st, row: print("fold-attn-mask: folded %d attention blocks" % fold_attn_mask(gr))),
    _r(7, _E, "transpose_through_unary", "transpose-through-unary", "collapse-transposes", _T,
       "not args.no_transpose_through_unary",
       when=lambda a: not a.no_transpose_through_unary,
       run=lambda gr, a, st, row: print("transpose-through-unary: removed %d Transpose pairs" % transpose_through_unary(gr))),
    _r(8, _E, "concat_through_unsqueeze", "concat-through-unsqueeze", "broadcast-concat", _T,
       "not args.no_broadcast_concat and not args.no_concat_through_unsqueeze",
       when=lambda a: not a.no_broadcast_concat and not a.no_concat_through_unsqueeze,
       run=lambda gr, a, st, row: print("concat-through-unsqueeze: rewrote %d Concat nodes" % concat_through_unsqueeze(gr))),
    _r(9, _E, "broadcast_concat", "broadcast-concat", "broadcast-concat", _T, "not args.no_broadcast_concat",
       when=lambda a: not a.no_broadcast_concat,
       run=lambda gr, a, st, row: print("broadcast-concat: rewrote %d Concat nodes" % broadcast_concat(gr, a.min_concat_inputs))),
    _r(10, _E, "affine_before_transpose", "affine-before-transpose", "collapse-layout-chains", _T,
       "args.affine_before_transpose",
       when=lambda a: a.affine_before_transpose,
       run=lambda gr, a, st, row: print("affine-before-transpose: moved %d affines" % affine_before_transpose(gr))),
    _r(11, _E, "project_points_direct", "project-points-direct", "project-points-direct", _T,
       "not args.no_project_points_direct",
       when=lambda a: not a.no_project_points_direct,
       run=lambda gr, a, st, row: print("project-points-direct: rewrote %d projections" % project_points_direct(gr))),
    _r(12, _E, "rescale_projection_gemms", "rescale-projection-gemms", "project-points-direct", _T, "always",
       run=lambda gr, a, st, row: print("rescale-projection-gemms: scaled %d GEMM inputs by 0.25" % rescale_projection_gemms(gr))),
    _r(13, _E, "drop_identity", "drop-identity", "drop-identity", _T, "not args.no_drop_identity",
       when=lambda a: not a.no_drop_identity,
       run=lambda gr, a, st, row: print("drop-identity: removed %d Identity nodes" % drop_identity(gr))),
    _r(14, _E, "expand_to_matmul", "expand-to-matmul", "merge-parallel-matmul", _T, "not args.no_expand_to_matmul",
       when=lambda a: not a.no_expand_to_matmul,
       run=lambda gr, a, st, row: print("expand-to-matmul: rewrote %d Expand nodes" % expand_to_matmul(gr))),
    _r(15, _E, "split_osa_concat", "split-osa-concat", "broadcast-concat", _T, "args.split_osa_concat",
       when=lambda a: a.split_osa_concat,
       run=lambda gr, a, st, row: print("split-osa-concat: split %d concats" % split_osa_concat(gr))),
    _r(16, _E, "qdq_convs", "qdq-fpn", None, _T, "args.qdq_fpn",
       when=lambda a: a.qdq_fpn, run=_x_qdq_fpn),
    _r(17, _E, "qdq_tensor", "qdq-value", None, _T, "args.qdq_value",
       when=lambda a: a.qdq_value, run=_x_qdq_value),
    _r(18, _E, "cse_layout", "cse-before-merge", "cse-before-merge", _T, "not args.no_cse_before_merge",
       when=lambda a: not a.no_cse_before_merge,
       run=lambda gr, a, st, row: print("cse-before-merge: removed %s" % dict(cse_layout(gr)))),
    # mid-table (skip-flag semantics: the row runs when `when` -- the negated skip expression -- holds)
    _r(19, _E, "eliminate_dropout", "eliminate-dropout", "drop-identity", _T, "table args.no_eliminate_dropout",
       when=lambda a: not a.no_eliminate_dropout, run=_x_sites),
    _r(20, _E, "add_sub_zero", "add-sub-zero", "arith-identities", _T, "table args.no_add_sub_zero",
       when=lambda a: not a.no_add_sub_zero, run=_x_sites),
    _r(21, _E, "fold_cast_roundtrip", "fold-cast-roundtrip", "castelim", _T, "table args.no_fold_cast_roundtrip",
       when=lambda a: not a.no_fold_cast_roundtrip, run=_x_sites),
    _r(22, _E, "fold_transpose_sandwich", "fold-transpose-sandwich", "collapse-transposes", _T,
       "table args.no_fold_transpose_sandwich",
       when=lambda a: not a.no_fold_transpose_sandwich, run=_x_sites),
    _r(23, _E, "softmax_last_axis", "softmax-last-axis", "fold-softmax-consumer", _T,
       "table args.no_softmax_last_axis",
       when=lambda a: not a.no_softmax_last_axis, run=_x_sites),
    _r(24, _E, "fold_shape_reshape", "fold-shape-reshape", "fold-shape-reshape", _T,
       "table args.no_fold_shape_reshape",
       when=lambda a: not a.no_fold_shape_reshape, run=_x_sites),
    _r(25, _E, "merge_sibling_slices", "merge-sibling-slices", "merge-slices", _T,
       "table args.no_merge_sibling_slices",
       when=lambda a: not a.no_merge_sibling_slices, run=_x_sites),
    _r(26, _E, "fold_softmax_consumer", "fold-softmax-consumer", "fold-softmax-consumer", _T,
       "table args.no_fold_softmax_consumer",
       when=lambda a: not a.no_fold_softmax_consumer, run=_x_sites),
    _r(27, _E, "fold_static_gather", "fold-static-gather", "constelim", _T, "table args.no_static_gather",
       when=lambda a: not a.no_static_gather, run=_x_sites),
    _r(28, _E, "drop_relu_before_clip", "drop-relu-before-clip", "drop-identity", _T,
       "table args.no_drop_relu_before_clip",
       when=lambda a: not a.no_drop_relu_before_clip, run=_x_sites),
    _r(29, _E, "constants_to_initializers", "constants-to-initializers", "constelim", _T,
       "table args.no_constants_to_initializers",
       when=lambda a: not a.no_constants_to_initializers, run=_x_sites),
    _r(30, _E, "merge_parallel_matmul", "merge-parallel-matmul", "merge-parallel-matmul", _T,
       "table args.no_merge_parallel_matmul",
       when=lambda a: not a.no_merge_parallel_matmul, run=_x_sites),
    _r(31, _E, "matmul_add_to_gemm", "matmul-add-gemm", "merge-parallel-matmul", _T, "table args.no_matmul_add_gemm",
       when=lambda a: not a.no_matmul_add_gemm, run=_x_sites),
    _r(32, _E, "fold_reshape_zero_copy", "fold-reshape-zero-copy", "collapse-reshapes", _T,
       "table args.no_reshape_zero_copy",
       when=lambda a: not a.no_reshape_zero_copy, run=_x_sites),
    _r(33, _E, "nop_concat_expand_pad", "nop-concat-expand-pad", "broadcast-concat", _T,
       "table args.no_nop_concat_expand_pad",
       when=lambda a: not a.no_nop_concat_expand_pad, run=_x_sites),
    _r(34, _E, "merge_slices", "merge-slices", "merge-slices", _T, "table args.no_merge_slices",
       when=lambda a: not a.no_merge_slices, run=_x_sites),
    _r(35, _E, "slices_to_split", "slices-to-split", "merge-slices", _T, "table not args.slices_to_split",
       when=lambda a: not (not a.slices_to_split), run=_x_sites),
    _r(36, _E, "fold_pad_into_conv", "fold-pad-into-conv", "fold-conv-mul", _T, "table not args.fold_pad_into_conv",
       when=lambda a: not (not a.fold_pad_into_conv), run=_x_sites),
    _r(37, _E, "transpose_to_reshape", "transpose-to-reshape", "collapse-reshapes", _T,
       "table args.no_transpose_to_reshape",
       when=lambda a: not a.no_transpose_to_reshape, run=_x_sites),
    _r(38, _E, "collapse_layout_chains", "collapse-layout-chains", "collapse-layout-chains", _T,
       "table args.no_collapse_layout_chains",
       when=lambda a: not a.no_collapse_layout_chains, run=_x_sites),
    _r(39, _E, "collapse_unsqueeze_chains", "collapse-unsqueeze-chains", "broadcast-concat", _T,
       "table args.no_collapse_unsqueeze",
       when=lambda a: not a.no_collapse_unsqueeze, run=_x_sites),
    _r(40, _E, "collapse_reshapes", "collapse-reshapes", "collapse-reshapes", _T, "table args.no_collapse_reshapes",
       when=lambda a: not a.no_collapse_reshapes, run=_x_sites),
    _r(41, _E, "collapse_transposes", "collapse-transposes", "collapse-transposes", _T,
       "table args.no_collapse_transposes",
       when=lambda a: not a.no_collapse_transposes, run=_x_sites),
    _r(42, _E, "fold_conv_mul", "fold-conv-mul", "fold-conv-mul", _T, "table args.no_fold_conv_mul",
       when=lambda a: not a.no_fold_conv_mul, run=_x_sites),
    _r(43, _E, "fold_conv_add", "fold-conv-add", "fold-conv-mul", _T, "table args.no_fold_conv_add",
       when=lambda a: not a.no_fold_conv_add, run=_x_sites, post=_p_site_list),
    _r(44, _E, "eliminate_dead", "dead nodes removed", None, _H, "always", run=_x_dead),
    _r(45, _E, "cse_layout", "cse-layout", None, _H, "always", run=_x_rmdict),
    _r(46, _E, "cse_generic", "cse-generic", None, _H, "always", run=_x_rmdict),
    _r(47, _E, "eliminate_nops", "nop-elimination", None, _H, "always", run=_x_rmdict),
    _r(48, _E, "eliminate_dead", "dead nodes removed after nop-elimination", None, _H, "always", run=_x_dead),
    # ---------------------------------------------------------------- fold
    _r(49, _F, "shapefold", "shapefold", "shape-algebra", _T, "args.shapefold or args.rangefold",
       when=lambda a: a.shapefold or a.rangefold, run=_x_shapefold),
    _r(50, _F, "fold_scalar_mul_into_weight", "fold-scalar-mul", "fold-conv-mul", _T,
       "not args.no_fold_scalar_mul",
       when=lambda a: not a.no_fold_scalar_mul,
       run=lambda gr, a, st, row: print("fold-scalar-mul: folded %d scalar Mul nodes into linear-layer weights" % len(fold_scalar_mul_into_weight(gr)))),
    _r(51, _F, "upsample_to_resize", "upsample-resize", "safety-rewrites", _T, "not args.no_safety_rewrites",
       when=lambda a: not a.no_safety_rewrites,
       run=lambda gr, a, st, row: print("upsample-resize: rewrote %d Upsample nodes to Resize" % upsample_to_resize(gr))),
    _r(52, _F, "pow_to_square", "pow-square", "safety-rewrites", _T, "not args.no_safety_rewrites",
       when=lambda a: not a.no_safety_rewrites,
       run=lambda gr, a, st, row: print("pow-square: rewrote %d Pow(x,2) nodes to Mul(x,x)" % pow_to_square(gr))),
    _r(86, _F, "pow_const_int", "pow-const-int", "safety-rewrites", _T, "not args.no_safety_rewrites",
       when=lambda a: not a.no_safety_rewrites,
       run=lambda gr, a, st, row: print("pow-const-int: rewrote %d Pow(x,n) nodes to Mul chains" % pow_const_int(gr))),
    _r(84, _F, "materialize_auto_pad", "materialize-auto-pad", "safety-rewrites", _T, "always",
       run=_x_auto_pad),
    _r(53, _F, "fold_training_batchnorm", "fold-training-batchnorm", "fold-batchnorm", _T,
       "not args.no_fold_training_batchnorm",
       when=lambda a: not a.no_fold_training_batchnorm,
       run=lambda gr, a, st, row: print("fold-training-batchnorm: folded %d constant-input training-mode BatchNormalization nodes" % len(fold_training_batchnorm(gr)))),
    _r(54, _F, "fold_constants", "constant-fold", "const-eval", _T, "always", run=_x_fold_constants),
    _r(55, _F, "fold_static_if", "fold-static-if", "const-eval", _T, "always",
       run=lambda gr, a, st, row: print("fold-static-if: resolved %d If nodes" % fold_static_if(gr))),
    _r(56, _F, "compose_reshapes", "compose-reshapes", "collapse-reshapes", _T, "always",
       run=lambda gr, a, st, row: compose_reshapes(gr), post=_p_constant_fold),
    _r(57, _F, "fold_batchnorm", "fold-batchnorm (after constant folding)", "fold-batchnorm", _T,
       "ternary args.no_fold_batchnorm", run=_x_bn),
    _r(58, _F, "ALTERNATION_LOOP", "fold-static-gather/constant-fold alternation", None, _H, "always",
       run=_x_altloop, members=(59, 60), rounds=4),
    _r(59, _F, "fold_static_gather", "fold-static-gather (round N after constant folding)", "constelim", _T,
       "always", loop_member=58,
       fmt="fold-static-gather (round %d after constant folding): rewrote %d sites"),
    _r(60, _F, "fold_constants", "constant-fold", "const-eval", _T, "always", loop_member=58),
    _r(61, _F, "reshape_dynamic_dim", "reshape-dynamic-dim", None, _T, "args.reshape_dynamic_dim",
       when=lambda a: a.reshape_dynamic_dim,
       run=lambda gr, a, st, row: print("reshape-dynamic-dim: rewrote %d Reshapes" % len(reshape_dynamic_dim(gr)))),
    _r(62, _F, "canonicalize_reshape_spec", "canonicalize-reshape-spec", "fold-shape-reshape", _T,
       "not args.no_canonicalize_reshape_spec",
       when=lambda a: not a.no_canonicalize_reshape_spec,
       run=lambda gr, a, st, row: print("canonicalize-reshape-spec: rewrote %d Reshapes" % len(canonicalize_reshape_spec(gr)))),
    _r(63, _F, "eliminate_identity_reshape_flatten", "identity-reshape-flatten", "collapse-reshapes", _T,
       'not getattr(args, "no_identity_reshape_flatten", False)',
       when=lambda a: not getattr(a, "no_identity_reshape_flatten", False),
       run=lambda gr, a, st, row: print("identity-reshape-flatten: removed %d identity Reshape/Flatten nodes" % len(eliminate_identity_reshape_flatten(gr)))),
    _r(64, _F, "drop_output_noops", "drop-output-noops", "drop-identity", _T,
       'not getattr(args, "no_drop_output_noops", False)',
       when=lambda a: not getattr(a, "no_drop_output_noops", False),
       run=lambda gr, a, st, row: print("drop-output-noops: removed %d output-bound no-op nodes" % drop_output_noops(gr)),
       post=_p_refusals),
    _r(65, _F, "arith_identities", "arith-identities", "arith-identities", _T, "not args.no_arith_identities",
       when=lambda a: not a.no_arith_identities, run=_x_arith),
    _r(66, _F, "eliminate_dead", "dead nodes removed after constant-fold", None, _H, "always", run=_x_dead),
    _r(67, _F, "dedup_fixpoint", "fold dedup fixpoint", "shape-algebra", _T, "args.shapefold or args.rangefold",
       when=lambda a: a.shapefold or a.rangefold,
       run=lambda gr, a, st, row: print("fold dedup fixpoint: %d changing rounds" % dedup_fixpoint(gr))),
    _r(68, _F, "constelim", "constelim", "constelim", _T, "args.constelim",
       when=lambda a: a.constelim, run=_x_constelim),
    _r(69, _F, "eliminate_dead", "dead nodes removed after constelim", None, _H, "args.constelim",
       when=lambda a: a.constelim, run=_x_constelim_dead),
    _r(70, _F, "consteval", "const-eval", "const-eval", _T, "args.const_eval",
       when=lambda a: a.const_eval, run=_x_consteval),
    _r(71, _F, "eliminate_dead", "dead nodes removed after const-eval", None, _H, "args.const_eval",
       when=lambda a: a.const_eval, run=_x_dead),
    # ---------------------------------------------------------------- late
    _r(72, _L, "collapse_conv_affine_chain", "collapse-conv-affine", "fold-batchnorm", _T,
       "not args.no_collapse_conv_affine",
       when=lambda a: not a.no_collapse_conv_affine,
       run=lambda gr, a, st, row: print("collapse-conv-affine: collapsed %d Conv -> per-channel affine chains into one Conv" % len(collapse_conv_affine_chain(gr)))),
    _r(73, _L, "fold_conv_mul", "fold-conv-mul (late)", "fold-conv-mul", _T, "not args.no_fold_conv_mul",
       when=lambda a: not a.no_fold_conv_mul,
       run=lambda gr, a, st, row: print("fold-conv-mul (late): folded %d Mul nodes" % len(fold_conv_mul(gr)))),
    _r(74, _L, "fold_affine_through_relu", "fold-affine-through-relu", "fold-batchnorm", _T,
       "not args.no_fold_affine_through_relu",
       when=lambda a: not a.no_fold_affine_through_relu,
       run=lambda gr, a, st, row: print("fold-affine-through-relu: rewrote %d sites" % len(fold_affine_through_relu(gr)))),
    _r(75, _L, "fold_conv_add", "fold-conv-add (late)", "fold-conv-mul", _T, "ternary args.no_fold_conv_add",
       run=lambda gr, a, st, row: print("fold-conv-add (late): folded %d Add nodes" % len([] if a.no_fold_conv_add else fold_conv_add(gr)))),
    _r(76, _L, "_subgraph_clean", "subgraph-clean", "cse-before-merge", _T, "not args.no_subgraph_clean",
       when=lambda a: not a.no_subgraph_clean,
       run=lambda gr, a, st, row: print("subgraph-clean: %d body Constants -> initializers, %d no-op body Casts removed" % _subgraph_clean(gr.nodes)),
       post=_p_fold_list),
    _r(77, _L, "drop_identity_split", "drop-identity-split", "drop-identity", _T,
       "not args.no_drop_identity_split",
       when=lambda a: not a.no_drop_identity_split,
       run=lambda gr, a, st, row: print("drop-identity-split: removed %d single-output Split nodes" % drop_identity_split(gr))),
    _r(78, _L, "transpose_to_reshape", "transpose-to-reshape (late)", "collapse-reshapes", _T,
       "not args.no_transpose_to_reshape",
       when=lambda a: not a.no_transpose_to_reshape,
       run=lambda gr, a, st, row: print("transpose-to-reshape (late): rewrote %d sites" % len(transpose_to_reshape(gr)))),
    _r(79, _L, "unique_node_names", "unique-node-names", "cse-before-merge", _T, "not args.no_unique_node_names",
       when=lambda a: not a.no_unique_node_names, run=_x_unique_names),
    _r(80, _L, "initdedup", "dedup-initializers", "cse-before-merge", _T, "not args.no_dedup_initializers",
       when=lambda a: not a.no_dedup_initializers, run=_x_initdedup),
    _r(81, _L, "finalize", "finalize", None, _H, "always",
       run=lambda gr, a, st, row: finalize(gr), post=_p_finalize),
    _r(82, _L, "_const_residue", "const-residue", None, _H, "always", run=_x_residue),
    _r(83, _L, "_identity_pass", "identity", None, _H, "always",
       run=lambda gr, a, st, row: print("identity: mul-one %d, reducesum-unsqueeze %d" % _identity_pass(gr))),
]


# ---- 0.1.4 CLI layer: pass categories derived from PASS_REGISTRY ----
# A row's category is its registry "category". The internal per-pass fields a category governs are NOT listed by
# hand: they are read off the rows' guard text (args.no_<single> skip-flags -> True when the category is off;
# positive fields such as args.castelim / args.shapefold -> False when it is off).
# The one supplement: fields read outside any registry guard (shape_algebra, read by _normalize_args/_save_and_check).
_CATEGORY_EXTRA_POS_FIELDS = {"shape-algebra": ("shape_algebra",)}


def _registry_categories():
    seen = []
    for r in PASS_REGISTRY:
        if r["category"] and r["category"] not in seen:
            seen.append(r["category"])
    return seen


def _gate_always_rows():
    # Rows with guard "always" and a category have no per-pass field for _apply_categories to clear; give them a
    # `when` that consults the derived set args.cats_off (written by _apply_categories). Derived from each row's own
    # registry category -- no member list. Default arguments: cats_off is empty, so the row runs as before.
    for r in PASS_REGISTRY:
        if r["guard"] == "always" and r["category"] and r["when"] is None:
            r["when"] = (lambda c: lambda a: c not in getattr(a, "cats_off", ()))(r["category"])
            r["guard"] = "category %s on" % r["category"]


_gate_always_rows()


def _category_fields():
    import re as _re
    pat = _re.compile(r'(?:\bargs\.|getattr\(args, ")([A-Za-z_]\w*)')
    out = {c: ([], []) for c in _registry_categories()}
    owner = {}
    for r in PASS_REGISTRY:
        c = r["category"]
        if not c:
            continue
        for f in pat.findall(r["guard"]):
            if owner.setdefault(f, c) != c:
                raise SystemExit("registry: field %s governed by two categories (%s, %s)" % (f, owner[f], c))
            lst = out[c][0] if f.startswith("no_") else out[c][1]
            if f not in lst:
                lst.append(f)
    for c, extra in _CATEGORY_EXTRA_POS_FIELDS.items():
        for f in extra:
            if f not in out[c][1]:
                out[c][1].append(f)
    return out


def _apply_categories(args):
    cats = _registry_categories()
    fields = _category_fields()
    off = {c for c in cats if getattr(args, "no_" + c.replace("-", "_"))}
    if args.only is not None:
        only = set()
        for v in args.only:
            for nm in v.split(","):
                nm = nm.strip()
                if not nm:
                    continue
                if nm not in cats:
                    raise SystemExit("--only: no such category: %s (categories: %s)" % (nm, ", ".join(cats)))
                only.add(nm)
        if not only:
            raise SystemExit("--only: no category named")
        off |= set(cats) - only
    if args.disable == "all":
        off = set(cats)
    if args.only is not None or args.disable:
        print("categories enabled: %s" % (", ".join(c for c in cats if c not in off) or "(none)"))
        print("categories disabled: %s" % (", ".join(c for c in cats if c in off) or "(none)"))
    args.cats_off = frozenset(off)
    for c in cats:
        setattr(args, "no_" + c.replace("-", "_"), c in off)
        for f in fields[c][0]:
            setattr(args, f, c in off)
        for f in fields[c][1]:
            setattr(args, f, c not in off)


def _registry_listing():
    return [dict(order=r["order"], stage=r["stage"], fn=r["fn"], label=r["label"], category=r["category"],
                 kind=r["kind"]) for r in PASS_REGISTRY]


def _print_registry(as_json):
    rows = _registry_listing()
    if as_json:
        print(json.dumps(rows, indent=1))
        return
    print("\t".join(("order", "stage", "fn", "label", "category", "kind")))
    for d in rows:
        print("\t".join(str(d[k]) if d[k] is not None else "-" for k in ("order", "stage", "fn", "label", "category", "kind")))


def _dispatch_stage(stage, gr, args, st):
    for row in PASS_REGISTRY:
        if row["stage"] != stage or "loop_member" in row:
            continue
        if row["when"] is None or row["when"](args):
            row["run"](gr, args, st, row)
        if row["post"] is not None:
            row["post"](gr, args, st, row)



def _run_early_passes(gr, args):
    st = {"site_log": []}
    _dispatch_stage(_E, gr, args, st)


def _run_fold_passes(gr, args):
    if args.constelim:
        gr.b3a = True
    st = {"sf_std": [], "std_folded": [], "ln_folded": []}
    _dispatch_stage(_F, gr, args, st)
    return st["sf_std"], st["std_folded"], st["ln_folded"]


def _run_late_passes(gr, args, before, sf_std, std_folded, ln_folded):
    st = {"before": before, "sf_std": sf_std, "std_folded": std_folded, "ln_folded": ln_folded}
    _dispatch_stage(_L, gr, args, st)


def _save_and_check(gr, args, lazy):
    model = gr.model
    if args.shape_algebra:
        print("sa-probe: materialised %d Reshape targets" % _sa_probe_pass(gr))
        model = gr.model
    # Save the shapes lean inferred into the output as value_info
    # (owner ruling 2026-12-27): downstream tools (the FLOPs census,
    # the safety checker, viewers) otherwise have to re-derive them,
    # and onnx.shape_inference cannot always propagate through a
    # rewritten graph. The writer is onnx_shape.infer_shapes, the same
    # one the standalone tool uses. Its entries carry an elem_type
    # only where the tensor was already declared; lean graphs declare
    # no intermediate types, so the types are merged in from an
    # onnx.shape_inference pass (its types are reliable even where
    # its shapes do not propagate) and any entry still UNDEFINED is
    # dropped -- ORT refuses a model whose value_info carries
    # type 0 (drill lean015drill-006). Additive only: on any failure
    # the un-annotated model is saved instead.
    try:
        annotated = _write_shapes(
            model, os.path.dirname(os.path.abspath(args.src)))
        if annotated.graph.value_info:
            types = {t.name: t.data_type for t in model.graph.initializer}
            try:
                inf = onnx.shape_inference.infer_shapes(model)
                for coll in (inf.graph.value_info, inf.graph.input,
                             inf.graph.output):
                    for v in coll:
                        et = v.type.tensor_type.elem_type
                        if et:
                            types[v.name] = et
            except Exception:
                pass
            kept = []
            for v in annotated.graph.value_info:
                if not v.type.tensor_type.elem_type:
                    et = types.get(v.name, 0)
                    if et:
                        v.type.tensor_type.elem_type = et
                if v.type.tensor_type.elem_type:
                    kept.append(v)
            del annotated.graph.value_info[:]
            annotated.graph.value_info.extend(kept)
        n_vi = len(annotated.graph.value_info)
        if n_vi:
            model = annotated
            gr.model = annotated
            print("output shapes written: %d value_info entries" % n_vi)
    except Exception:
        pass
    if lazy:
        save_lazy(gr, args.dst)
    else:
        onnx.save(model, args.dst)
    if args.constelim and model.ir_version < 4:
        print("constelim: onnx.checker skipped (ir_version < 4: B1 not run; initializers keep the baseline's input list)")
    elif args.constelim:
        try:
            check_product(args.dst)
        except Exception as e:
            try:
                check_product(args.src)
            except Exception:
                print("constelim: onnx.checker fails on the source model too (not introduced by constelim): %s" % e)
            else:
                print("FAIL: onnx.checker after constelim: %s" % e)
                return 1
        else:
            print("constelim: onnx.checker passed")
    print("wrote", args.dst)
    _cev2_cleanup_subs()
    if args.debug_log:
        _write_debug_log(args.debug_log)



_PASS_ROWS = {}
_PASS_WRAP_NAMES = ("castelim_pass", "drop_noop_casts", "fold_batchnorm", "drop_feature_casts",
                    "fold_attn_mask", "transpose_through_unary", "concat_through_unsqueeze",
                    "broadcast_concat", "affine_before_transpose", "project_points_direct",
                    "rescale_projection_gemms", "drop_identity", "expand_to_matmul", "split_osa_concat",
                    "cse_layout", "cse_generic", "eliminate_nops", "eliminate_dead", "eliminate_dropout",
                    "add_sub_zero", "fold_cast_roundtrip", "fold_transpose_sandwich", "softmax_last_axis",
                    "fold_shape_reshape", "merge_sibling_slices", "fold_softmax_consumer", "fold_static_gather",
                    "drop_relu_before_clip", "constants_to_initializers", "merge_parallel_matmul",
                    "matmul_add_to_gemm", "fold_reshape_zero_copy", "nop_concat_expand_pad", "merge_slices",
                    "slices_to_split", "fold_pad_into_conv", "transpose_to_reshape", "collapse_layout_chains",
                    "collapse_unsqueeze_chains", "collapse_reshapes", "collapse_transposes", "fold_conv_mul",
                    "fold_conv_add", "shapefold", "fold_scalar_mul_into_weight", "upsample_to_resize",
                    "pow_to_square", "pow_const_int", "fold_training_batchnorm", "fold_constants", "fold_static_if",
                    "compose_reshapes", "arith_identities", "fold_static_slice", "fold_conv_bn",
                    "dedup_initializers", "unique_node_names")

def _install_pass_counters():
    g = globals()
    for name in _PASS_WRAP_NAMES:
        fn = g.get(name)
        if not callable(fn):
            continue
        def make(fn, name):
            def wrapped(*a, **kw):
                try:
                    n_in = len(a[0].nodes)
                except Exception:
                    return fn(*a, **kw)
                r = fn(*a, **kw)
                try:
                    n_out = len(a[0].nodes)
                except Exception:
                    n_out = n_in
                row = _PASS_ROWS.setdefault(name, [n_in, n_out, 0])
                row[1] = n_out
                row[2] += 1
                return r
            return wrapped
        g[name] = make(fn, name)

def _fmt_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return "%s %s" % (("%.1f" % n) if unit != "B" else str(n), unit)
        n = n / 1024.0

def _file_total(path):
    total = os.path.getsize(path)
    for extra in (path + ".data",):
        if os.path.exists(extra):
            total += os.path.getsize(extra)
    import glob as _glob
    for extra in _glob.glob(path + ".extdata*"):
        total += os.path.getsize(extra)
    return total

# ==== 0.1.5 cost census: static FLOPs + recursive node counts for the
# closing summary (owner ruling 2026-12-27, replacing the cancelled
# bottleneck analysis). Counting rules, fixed and cited by the paper:
# 1 MAC = 2 FLOPs; Conv/ConvTranspose/Gemm/MatMul by the standard
# formulas over resolved shapes; pooling = kernel window per output
# element; elementwise/binary/activation = 1 per output element
# (Softmax, BatchNormalization, PRelu = 2); reductions = 1 per input
# element; data-movement ops = 0 and count as covered. An op whose
# shape is not resolved is UNKNOWN: excluded from the FLOPs total and
# surfaced through the coverage line, never guessed. Subgraph nodes
# are counted once (static census; same convention as the recursive
# node count in bench.py). Both sides are measured with the same
# instrument (onnx.shape_inference, falling back to the graph's own
# value_info where inference fails). The out side is censused on the
# saved output file (see main()): the in-memory model's initializers
# may lack dims until materialization, which starves inference.
_COST_ZERO = frozenset({
    "Reshape", "Transpose", "Concat", "Slice", "Gather", "GatherElements",
    "GatherND", "Unsqueeze", "Squeeze", "Flatten", "Expand", "Tile", "Pad",
    "Cast", "Identity", "Shape", "Constant", "ConstantOfShape", "Split",
    "Dropout", "EyeLike", "Where"})
_COST_BIN = frozenset({
    "Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "And", "Or", "Xor",
    "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual"})
_COST_UNARY = frozenset({
    "Relu", "LeakyRelu", "Elu", "Selu", "Sigmoid", "Tanh", "HardSigmoid",
    "HardSwish", "Exp", "Log", "Sqrt", "Abs", "Neg", "Ceil", "Floor",
    "Round", "Sign", "Clip", "Softplus", "Mish", "Gelu", "Erf", "Sin",
    "Cos", "Reciprocal", "QuantizeLinear", "DequantizeLinear",
    "DynamicQuantizeLinear", "Resize"})


def _vi_dims(vi):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        return None
    out = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            out.append(d.dim_value)
        elif d.HasField("dim_param") and d.dim_param:
            out.append(1)  # symbolic dim counts as 1 (per-sample FLOPs)
        else:
            out.append(None)
    return out


def _graph_dims(g):
    dims = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        d = _vi_dims(v)
        if d is not None:
            dims[v.name] = d
    for t in g.initializer:
        dims[t.name] = list(t.dims)
    return dims


def _elems(dims):
    if dims is None:
        return None
    n = 1
    for d in dims:
        if d is None:
            return None
        n *= d
    return n


def _node_flops(n, dims, attrs):
    """Static FLOPs for one node, or None when not countable."""
    op = n.op_type
    if op in _COST_ZERO:
        return 0
    out = dims.get(n.output[0]) if n.output else None
    oe = _elems(out)
    if op in ("Conv", "QLinearConv"):
        w = dims.get(n.input[1]) if len(n.input) > 1 else None
        if oe is None or w is None or len(w) < 4:
            return None
        return 2 * oe * w[1] * w[2] * w[3]
    if op == "ConvTranspose":
        w = dims.get(n.input[1]) if len(n.input) > 1 else None
        ie = _elems(dims.get(n.input[0])) if n.input else None
        if ie is None or w is None or len(w) < 4:
            return None
        return 2 * ie * w[1] * w[2] * w[3]
    if op == "Gemm":
        a = dims.get(n.input[0]) if len(n.input) > 0 else None
        b = dims.get(n.input[1]) if len(n.input) > 1 else None
        if a is None or b is None or len(a) not in (2, 3) or len(b) != 2:
            return None
        if None in a or None in b:
            return None
        m = a[-1] if attrs.get("transA", 0) else a[-2]
        k = a[-2] if attrs.get("transA", 0) else a[-1]
        nn = b[-2] if attrs.get("transB", 0) else b[-1]
        batch = a[0] if len(a) == 3 else 1
        return 2 * batch * m * nn * k
    if op == "MatMul":
        a = dims.get(n.input[0]) if len(n.input) > 0 else None
        b = dims.get(n.input[1]) if len(n.input) > 1 else None
        if oe is None or a is None or b is None or len(a) < 2 or len(b) < 2:
            return None
        k = a[-1] if a[-1] is not None else b[-2]
        if k is None:
            return None
        return 2 * oe * k
    if op in ("MaxPool", "AveragePool", "GlobalMaxPool", "GlobalAveragePool"):
        if oe is None:
            return None
        ks = attrs.get("kernel_shape")
        if ks:
            win = 1
            for v in ks:
                win *= v
        else:
            ind = dims.get(n.input[0]) if n.input else None
            if ind is None or len(ind) < 4 or None in ind[2:]:
                return None
            win = 1
            for v in ind[2:]:
                win *= v
        return oe * win
    if op in ("Softmax", "LogSoftmax", "BatchNormalization", "PRelu"):
        return None if oe is None else 2 * oe
    if op in _COST_BIN or op in _COST_UNARY:
        return None if oe is None else oe
    if op.startswith("Reduce"):
        ie = _elems(dims.get(n.input[0])) if n.input else None
        return ie
    return None


def _census_graph(g, dims, acc):
    for n in g.node:
        acc["nodes"] += 1
        attrs = {}
        subs = []
        for a in n.attribute:
            if a.HasField("g"):
                subs.append(a.g)
            elif a.graphs:
                subs.extend(list(a.graphs))
            elif a.HasField("t"):
                continue
            else:
                try:
                    attrs[a.name] = helper.get_attribute_value(a)
                except Exception:
                    pass
        f = _node_flops(n, dims, attrs)
        if f is None:
            acc["unknown"][n.op_type] += 1
        else:
            acc["flops"] += f
            acc["covered"] += 1
        for sg in subs:
            sd = dict(dims)
            sd.update(_graph_dims(sg))
            _census_graph(sg, sd, acc)


def _cost_census(model):
    try:
        import onnx.shape_inference
        m = onnx.shape_inference.infer_shapes(model)
    except Exception:
        m = model
    acc = {"nodes": 0, "flops": 0, "covered": 0,
           "unknown": collections.Counter()}
    _census_graph(m.graph, _graph_dims(m.graph), acc)
    return acc


def _print_summary(args, before, after, cost_in=None, cost_out=None):
    print("== lean summary ==")
    print("%-28s %10s %10s %8s %6s" % ("pass", "nodes_in", "nodes_out", "delta", "calls"))
    for name, (n_in, n_out, calls) in _PASS_ROWS.items():
        print("%-28s %10d %10d %+8d %6d" % (name, n_in, n_out, n_out - n_in, calls))
    print("%-28s %10d %10d %+8d" % ("TOTAL", before, after, after - before))
    print("input : %s (%s)" % (args.src, _fmt_bytes(_file_total(args.src))))
    print("output: %s (%s)" % (args.dst, _fmt_bytes(_file_total(args.dst))))
    if cost_in and cost_out:
        def _pct(a, b):
            return ("%+.1f%%" % ((b - a) * 100.0 / a)) if a else "n/a"
        print("== cost (recursive, static; symbolic dims count as 1) ==")
        print("nodes: %d -> %d (%s)" % (cost_in["nodes"], cost_out["nodes"],
                                        _pct(cost_in["nodes"], cost_out["nodes"])))
        print("flops: %.4g GFLOP -> %.4g GFLOP (%s)" % (
            cost_in["flops"] / 1e9, cost_out["flops"] / 1e9,
            _pct(cost_in["flops"], cost_out["flops"])))
        ci = cost_in["covered"] * 100.0 / max(1, cost_in["nodes"])
        co = cost_out["covered"] * 100.0 / max(1, cost_out["nodes"])
        unk = ", ".join("%s x%d" % kv for kv in cost_out["unknown"].most_common(4))
        print("flops coverage: in %.1f%% / out %.1f%% of nodes%s" % (
            ci, co, ("; unknown (out): " + unk) if unk else ""))

def main():
    args = _parse_args()
    if args.list_passes or args.list_passes_json:
        _print_registry(args.list_passes_json)
        return 0
    if args.src is None:
        sys.stderr.write("onnx_lean: error: the following arguments are required: src (unless --list-passes is given)\n")
        return 2
    _normalize_args(args)
    _install_pass_counters()
    gr, lazy, before = _load_graph(args)
    _run_early_passes(gr, args)
    sf_std, std_folded, ln_folded = _run_fold_passes(gr, args)
    _run_late_passes(gr, args, before, sf_std, std_folded, ln_folded)
    rc = _save_and_check(gr, args, lazy)
    # The out-side cost census runs on the saved output file, not the
    # in-memory model: in memory, initializers may not carry their dims
    # until materialization, so shape inference cannot propagate and
    # the census would under-report (measured on resnet50-v2-7:
    # 3/141 node outputs resolvable in memory vs 140 value_info after
    # reload). The shipped artifact is the thing being measured.
    try:
        out_model = onnx.load(args.dst)
    except Exception:
        out_model = gr.model
    _print_summary(args, before, len(gr.g.node),
                   getattr(gr, "cost_in", None), _cost_census(out_model))
    return rc


# ==== sa_patch8: symbolic partial evaluation for Reshape
# targets. A Shape value may carry the _SA_SYM sentinel for a
# symbolic dim; the sentinel propagates through the small-op
# family. When a Reshape's shape input evaluates to a flat
# vector with exactly one symbolic entry (all others positive
# ints), the target is materialized as an initializer with -1
# at the symbolic slot -- sound for every runtime value of the
# symbolic entry, because the original target was a valid
# reshape target -- and the producing chain is dead-code
# eliminated. Active only under --shape-algebra.









# ==== sa_patch9: dual-probe Reshape-target materialization
# (owner-ruled 2026-12-20). Bind every symbolic dim to probe
# value 911 and evaluate the target with the symbolic
# evaluator (now fully concrete); repeat with 2027. Entries
# equal under both probes are constants; if exactly one
# entry differs it is the dynamic slot and the target is
# materialized with -1 there. The pass iterates to a
# fixpoint so the treatment propagates downstream.
_SA_PROBE1 = 911
_SA_PROBE2 = 2027

def _sa_probe_map(sym, probe):
    return {k: [probe if isinstance(d, str) else d for d in v]
            for k, v in sym.items()}

def _id_const_map(g):
    cmap = {}
    for init in g.initializer:
        cmap[init.name] = init
    for n in g.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value":
                    cmap[n.output[0]] = a.t
    return cmap


def _identity_pass(gr):
    import numpy as _np
    from onnx import numpy_helper as _nh
    g = gr.model.graph
    cmap = _id_const_map(g)
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            shapes[vi.name] = [d.dim_value if d.HasField("dim_value") else None
                               for d in vi.type.tensor_type.shape.dim]
    _inferred = [False]

    def _infer_shapes_once():
        if _inferred[0]:
            return
        _inferred[0] = True
        try:
            import onnx as _onnx
            _inf = _onnx.shape_inference.infer_shapes(gr.model)
            for vi in _inf.graph.value_info:
                if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                    shapes[vi.name] = [d.dim_value if d.HasField("dim_value") else None
                                       for d in vi.type.tensor_type.shape.dim]
        except Exception:
            pass

    prod = {}
    cons = {}
    for n in g.node:
        for o in n.output:
            prod[o] = n
        for i in n.input:
            cons.setdefault(i, []).append(n)

    def rewire(old, new):
        for n in g.node:
            for idx, i in enumerate(n.input):
                if i == old:
                    n.input[idx] = new
        for o in g.output:
            if o.name == old:
                o.name = new

    removed = []
    n_mul = 0
    for n in list(g.node):
        if n.op_type != "Mul" or len(n.input) != 2 or not n.output:
            continue
        keep = None
        for ci, oi in ((0, 1), (1, 0)):
            cname, oname = n.input[ci], n.input[oi]
            if cname not in cmap:
                continue
            try:
                arr = _nh.to_array(cmap[cname])
            except Exception:
                continue
            if arr.size == 0 or not bool(_np.all(arr == 1)):
                continue
            if arr.size == 1:
                keep = oname
                break
            cs, os_ = shapes.get(cname), shapes.get(oname)
            if cs is not None and os_ is not None and len(cs) == len(os_) and all(
                    c == o or c == 1 for c, o in zip(cs, os_)):
                keep = oname
                break
        if keep is not None:
            rewire(n.output[0], keep)
            removed.append(n)
            n_mul += 1
    n_rs = 0
    for n in list(g.node):
        if n.op_type != "Unsqueeze" or not n.input or not n.output:
            continue
        p = prod.get(n.input[0])
        if p is None or p.op_type != "ReduceSum":
            continue
        if len(cons.get(n.input[0], [])) != 1:
            continue
        kd = None
        red_axes = None
        for a in p.attribute:
            if a.name == "keepdims":
                kd = a.i
            elif a.name == "axes":
                red_axes = list(a.ints)
        if kd != 0:
            continue
        in_shape = shapes.get(p.input[0])
        if in_shape is None:
            _infer_shapes_once()
            in_shape = shapes.get(p.input[0])
        if in_shape is None:
            continue
        rank = len(in_shape)
        if red_axes is None:
            red_axes = list(range(rank))
        red_norm = sorted(a + rank if a < 0 else a for a in red_axes)
        u_axes = None
        for a in n.attribute:
            if a.name == "axes":
                u_axes = list(a.ints)
        if u_axes is None and len(n.input) > 1 and n.input[1] in cmap:
            try:
                u_axes = [int(v) for v in _nh.to_array(cmap[n.input[1]]).tolist()]
            except Exception:
                u_axes = None
        if u_axes is None:
            continue
        out_rank = rank - len(red_norm) + len(u_axes)
        u_norm = sorted(a + out_rank if a < 0 else a for a in u_axes)
        if u_norm != red_norm:
            continue
        for a in p.attribute:
            if a.name == "keepdims":
                a.i = 1
        rewire(n.output[0], n.input[0])
        removed.append(n)
        n_rs += 1
    if removed:
        ids = {id(x) for x in removed}
        keep_nodes = [x for x in g.node if id(x) not in ids]
        del g.node[:]
        g.node.extend(keep_nodes)
    return (n_mul, n_rs)



def _sa_probe_pass(gr):
    if not _SA_STATE.get("on"):
        return 0
    total = 0
    try:
        _mc0 = _inference_copy(gr)
        _concrete_shapes(gr, _mc0)
    except Exception:
        pass
    for _round in range(8):
        mc = _inference_copy(gr)
        res = _concrete_shapes(gr, mc)
        sym = _sa_sym_map(gr, mc)
        sp1 = _sa_probe_map(sym, _SA_PROBE1)
        sp2 = _sa_probe_map(sym, _SA_PROBE2)
        prod = {}
        for n in gr.nodes:
            for o in n.output:
                prod[o] = n
        changed = 0
        closure = set()
        for n in list(gr.nodes):
            if n.op_type != "Reshape" or n.domain not in ("", "ai.onnx") \
                    or len(n.input) != 2:
                continue
            tgt = n.input[1]
            if not tgt or tgt in gr.init:
                continue
            pn = prod.get(tgt)
            if pn is not None and pn.op_type == "Constant":
                continue
            v1 = _sa_eval_sym(gr, prod, tgt, res, sp1, 0, {})
            if not isinstance(v1, list) or len(v1) < 2:
                continue
            if any(isinstance(x, str) for x in v1):
                continue
            v2 = _sa_eval_sym(gr, prod, tgt, res, sp2, 0, {})
            if not isinstance(v2, list) or len(v2) != len(v1):
                continue
            if any(isinstance(x, str) for x in v2):
                continue
            diffs = [i for i in range(len(v1)) if v1[i] != v2[i]]
            if len(diffs) != 1:
                continue
            d = diffs[0]
            if any(v1[i] <= 0 for i in range(len(v1)) if i != d):
                continue
            vec = [(-1 if i == d else int(v1[i]))
                   for i in range(len(v1))]
            nm = gr.add_initializer(gr.unique(n, "_probe1"),
                                    np.asarray(vec, dtype=np.int64))
            n.input[1] = nm
            changed += 1
            stack = [tgt]
            seen = set()
            while stack:
                t = stack.pop()
                if t in seen:
                    continue
                seen.add(t)
                p = prod.get(t)
                if p is not None:
                    closure.add(id(p))
                    stack.extend(i for i in p.input if i)
        if changed and closure:
            gout = {o.name for o in gr.g.output}
            for _ in range(64):
                used = set(gout)
                for n in gr.nodes:
                    used.update(i for i in n.input if i)
                kept = []
                removed = 0
                for n in gr.nodes:
                    if id(n) in closure and n.output and all(
                            o not in used for o in n.output):
                        removed += 1
                        continue
                    kept.append(n)
                gr.nodes = kept
                if not removed:
                    break
            del gr.g.node[:]
            gr.g.node.extend(gr.nodes)
            gr.reindex()
        total += changed
        if not changed and _round >= 1:
            break
    if total:
        print("sa_patch9: materialized %d symbolic Reshape targets"
              % total)
    return total




def _static_if_value(gr, t, shapes, depth):
    """Evaluate a tensor from constants/initializers and static shapes only
    (Shape of a statically-shaped tensor is a compile-time constant).
    Returns a numpy array or None."""
    if depth > 24 or not t:
        return None
    v = gr.value(t)
    if v is not None:
        return np.asarray(v)
    n = gr.prod.get(t)
    if n is None:
        return None
    op = n.op_type
    if op == "Shape":
        sh = shapes.get(n.input[0]) if n.input else None
        return None if sh is None else np.array(sh, dtype=np.int64)
    if op in ("Gather", "Equal", "Not", "Greater", "Less", "GreaterOrEqual",
              "LessOrEqual", "Cast", "Reshape", "Squeeze", "Unsqueeze",
              "Concat", "Slice", "Add", "Sub", "Mul", "Div"):
        vals = []
        for i in n.input:
            if not i:
                vals.append(None)
                continue
            x = _static_if_value(gr, i, shapes, depth + 1)
            if x is None:
                return None
            vals.append(x)
        try:
            if op == "Gather":
                axis = 0
                for a in n.attribute:
                    if a.name == "axis":
                        axis = int(a.i)
                return np.take(vals[0], vals[1], axis=axis)
            if op == "Equal":
                return vals[0] == vals[1]
            if op == "Not":
                return np.logical_not(vals[0])
            if op == "Greater":
                return vals[0] > vals[1]
            if op == "Less":
                return vals[0] < vals[1]
            if op == "GreaterOrEqual":
                return vals[0] >= vals[1]
            if op == "LessOrEqual":
                return vals[0] <= vals[1]
            if op == "Cast":
                to = None
                for a in n.attribute:
                    if a.name == "to":
                        to = int(a.i)
                dt = onnx.helper.tensor_dtype_to_np_dtype(to)
                return vals[0].astype(dt)
            if op == "Reshape":
                return np.reshape(vals[0], [int(x) for x in np.asarray(vals[1]).tolist()])
            if op == "Squeeze":
                axes = None
                if len(vals) > 1 and vals[1] is not None:
                    axes = tuple(int(x) for x in np.asarray(vals[1]).tolist())
                return np.squeeze(vals[0], axis=axes)
            if op == "Unsqueeze":
                axes = tuple(int(x) for x in np.asarray(vals[1]).tolist())
                return np.expand_dims(vals[0], axis=axes)
            if op == "Concat":
                axis = 0
                for a in n.attribute:
                    if a.name == "axis":
                        axis = int(a.i)
                return np.concatenate(vals, axis=axis)
            if op == "Slice":
                data = vals[0]
                starts = [int(x) for x in np.asarray(vals[1]).tolist()]
                ends = [int(x) for x in np.asarray(vals[2]).tolist()]
                axes = list(range(len(starts)))
                if len(vals) > 3 and vals[3] is not None:
                    axes = [int(x) for x in np.asarray(vals[3]).tolist()]
                steps = [1] * len(starts)
                if len(vals) > 4 and vals[4] is not None:
                    steps = [int(x) for x in np.asarray(vals[4]).tolist()]
                sl = [slice(None)] * data.ndim
                for st, en, ax, sp in zip(starts, ends, axes, steps):
                    sl[ax] = slice(st, en, sp)
                return data[tuple(sl)]
            if op == "Add":
                return vals[0] + vals[1]
            if op == "Sub":
                return vals[0] - vals[1]
            if op == "Mul":
                return vals[0] * vals[1]
            if op == "Div":
                return vals[0] / vals[1]
        except Exception:
            return None
    return None


def fold_static_if(gr):
    """Resolve If nodes whose condition is decidable from constants and
    static shapes (e.g. Shape(x)[0] == 1 on a static-batch graph): inline
    the taken branch into the main graph and drop the If. Branches with
    nested control flow are left alone."""
    shapes = _static_shapes(gr.model)
    resolved = 0
    for n in [x for x in gr.nodes if x.op_type == "If"]:
        if not n.input or not n.input[0]:
            continue
        v = _static_if_value(gr, n.input[0], shapes, 0)
        if v is None:
            continue
        v = np.asarray(v)
        if v.size != 1:
            continue
        attrs = {a.name: a for a in n.attribute}
        key = "then_branch" if bool(v.reshape(-1)[0]) else "else_branch"
        if key not in attrs:
            continue
        branch = attrs[key].g
        if any(bn.op_type in ("If", "Loop", "Scan") for bn in branch.node):
            continue
        ok = True
        for t in branch.initializer:
            if t.name in gr.init:
                cur = gr.tensor_array(gr.init[t.name])
                new = gr.tensor_array(t)
                if cur is None or new is None or cur.shape != new.shape or not np.array_equal(cur, new):
                    ok = False
        if not ok:
            continue
        existing = set(gr.init)
        existing.update(o for x in gr.nodes for o in x.output if o)
        existing.update(i for x in gr.nodes for i in x.input if i)
        internal = {o for bn in branch.node for o in bn.output if o}
        ren = {}
        for t in sorted(internal):
            if t in existing:
                cand = t + "__ifb"
                k = 0
                while cand in existing:
                    k += 1
                    cand = t + "__ifb" + str(k)
                ren[t] = cand
        for t in branch.initializer:
            if t.name not in gr.init:
                gr.g.initializer.append(t)
                gr.init[t.name] = t
        new_nodes = []
        for bn in branch.node:
            cn = onnx.NodeProto()
            cn.CopyFrom(bn)
            for k in range(len(cn.input)):
                if cn.input[k] in ren:
                    cn.input[k] = ren[cn.input[k]]
            for k in range(len(cn.output)):
                if cn.output[k] in ren:
                    cn.output[k] = ren[cn.output[k]]
            new_nodes.append(cn)
        produced = {o for cn in new_nodes for o in cn.output if o}
        out_map = {}
        passthrough = {}
        for j, bo in enumerate(branch.output):
            src = ren.get(bo.name, bo.name)
            dst = n.output[j]
            if src == dst:
                continue
            if src in produced:
                out_map[src] = dst
            else:
                passthrough[dst] = src
        for cn in new_nodes:
            for k in range(len(cn.output)):
                if cn.output[k] in out_map:
                    cn.output[k] = out_map[cn.output[k]]
            for k in range(len(cn.input)):
                if cn.input[k] in out_map:
                    cn.input[k] = out_map[cn.input[k]]
        idx = gr.nodes.index(n)
        gr.nodes.pop(idx)
        for k, cn in enumerate(new_nodes):
            gr.nodes.insert(idx + k, cn)
        for dst, src in passthrough.items():
            gr.replace_uses(dst, src)
        resolved += 1
    if resolved:
        gr.reindex()
    return resolved


def compose_reshapes(gr):
    """Reshape(Reshape(x, s1), s2) -> Reshape(x, s2): the inner
    Reshape is a pure relabeling (same element count, row-major),
    so rewiring the outer node's data input to the inner node's
    data input is exact. Skipped when the outer node sets
    allowzero or its constant shape contains a 0 (the
    copy-input-dim convention would bind to the intermediate's
    dims, not x's). The inner node is removed only when its
    output is left without consumers and is not protected."""
    done = 0
    for _round in range(64):
        cons = {}
        for c in gr.nodes:
            for i in c.input:
                if i:
                    cons.setdefault(i, []).append(c)
        hit = False
        for n in list(gr.nodes):
            if n.op_type != "Reshape" or not n.input:
                continue
            if any(a.name == "allowzero" and a.i for a in n.attribute):
                continue
            inner = gr.prod.get(n.input[0])
            if inner is None or inner.op_type != "Reshape" or not inner.input:
                continue
            if len(n.input) >= 2 and n.input[1]:
                sv = gr.value(n.input[1])
                if sv is None or bool((np.asarray(sv) == 0).any()):
                    continue
            n.input[0] = inner.input[0]
            done += 1
            hit = True
            out = inner.output[0]
            rest = [c for c in cons.get(out, []) if c is not n]
            if not rest and out not in _fold_protected(gr):
                gr.nodes.remove(inner)
        gr.reindex()
        if not hit:
            break
    if done:
        print("compose_reshapes: %d" % done)
    return done



def canonicalize_reshape_spec(gr):
    """Reshape(x, Concat(entries)) where every entry is a constant, an Unsqueeze(Gather(Shape(y), j))
    at spec position j whose value is proven equal to x's dim j (y == x, or _dim_walk proves the
    cross-tensor equality), or a computed one-element tensor: proven entries become 0 (the ONNX
    copy placeholder), constants keep their values, and if exactly one computed entry remains it
    becomes -1 and the whole target is materialised as a constant initializer. Bit-exact: 0 copies
    the input dim it was proven equal to, and -1 is fixed by the element count, which the original
    computed entry had to match for the Reshape to be valid. Default on
    (--no-canonicalize-reshape-spec disables). Returns sites."""
    dims = _onnx_dims(gr)
    protected = _fold_protected(gr)
    tainted = _plugin_tainted(gr)
    sites = []
    for r in list(gr.nodes):
        if r.op_type != "Reshape" or r.domain not in ("", "ai.onnx") or len(r.input) != 2 or not r.input[1] \
                or r.output[0] in protected or attr(r, "allowzero"):
            continue
        c = gr.prod.get(r.input[1])
        if c is None or c.op_type != "Concat" or c.domain not in ("", "ai.onnx") or attr(c, "axis") not in (0, -1) \
                or c.output[0] in protected or len(gr.cons.get(r.input[1], [])) != 1:
            continue
        target, dyn, rewrote, ok = [], 0, False, True
        for e in c.input:
            pos = len(target)
            v = gr.value(e)
            if v is not None:
                a = np.asarray(v)
                if a.dtype not in (np.int64, np.int32) or a.ndim != 1 or not a.size or bool((a < 0).any()):
                    ok = False; break
                target.extend(int(x) for x in a.reshape(-1)); continue
            u = gr.prod.get(e)
            g = gr.prod.get(u.input[0]) if u is not None and u.op_type == "Unsqueeze" and u.input else None
            s = gr.prod.get(g.input[0]) if g is not None and g.op_type == "Gather" and g.input else None
            k = gr.value(g.input[1]) if g is not None and g.op_type == "Gather" and len(g.input) == 2 else None
            if s is not None and s.op_type == "Shape" and s.input[0] not in tainted and k is not None \
                    and np.asarray(k).size == 1 and int(np.asarray(k).reshape(-1)[0]) == pos \
                    and attr(g, "axis") in (None, 0) \
                    and (s.input[0] == r.input[0] or _dim_walk(gr, r.input[0], pos, s.input[0], pos, dims)):
                target.append(0); rewrote = True; continue
            if dims.get(e) == [1]:
                dyn += 1; target.append(-1); continue
            ok = False; break
        if not ok or dyn > 1 or (dyn == 0 and not rewrote):
            continue
        name = (r.name or r.output[0]) + "_canon_spec"
        r.input[1] = gr.add_initializer(name, np.asarray(target, dtype=np.int64))
        sites.append("%s: target %s" % (_node_label(r), target))
    if sites:
        gr.reindex()
    return sites



def eliminate_identity_reshape_flatten(gr):
    """Reshape / Flatten whose statically known output shape equals its input
    shape is an identity: drop the node and rewire its consumers to the input
    tensor; a graph-output binding is renamed to the input tensor (the
    producer-rename trick sim uses on expanded LayerNorm graphs). Skipped
    when the output is fold-protected, referenced from a subgraph, or when
    either shape is not fully static. Bit-exact (no values change). Default
    on (--no-identity-reshape-flatten disables). Returns sites."""
    protected = _fold_protected(gr)
    subrefs = subgraph_refs(gr)
    out_names = {o.name for o in gr.g.output}
    dims = _onnx_dims(gr)
    sites = []
    changed = True
    while changed:
        changed = False
        for n in list(gr.nodes):
            if n.domain not in ("", "ai.onnx") or len(n.input) < 1 or not n.input[0] \
                    or len(n.output) != 1 or not n.output[0]:
                continue
            out, inp = n.output[0], n.input[0]
            raw = dims.get(inp)
            if raw is None:
                raw = gr.shape(inp)
            if raw is None:
                continue
            ish, ok_dims = [], True
            for d in raw:
                if not isinstance(d, (int, np.integer)) or int(d) <= 0:
                    ok_dims = False; break
                ish.append(int(d))
            if not ok_dims:
                continue
            if n.op_type == "Reshape":
                if len(n.input) != 2 or attr(n, "allowzero"):
                    continue
                spec = gr.value(n.input[1])
                if spec is None:
                    continue
                spec = [int(x) for x in np.asarray(spec).reshape(-1)]
                tgt, neg, ok = [], -1, True
                for j, v in enumerate(spec):
                    if v == 0:
                        if j >= len(ish):
                            ok = False; break
                        tgt.append(ish[j])
                    elif v == -1:
                        if neg >= 0:
                            ok = False; break
                        neg = j; tgt.append(-1)
                    elif v > 0:
                        tgt.append(v)
                    else:
                        ok = False; break
                if not ok:
                    continue
                if neg >= 0:
                    tot = 1
                    for d in ish: tot *= d
                    known = 1
                    for d in tgt:
                        if d > 0: known *= d
                    if not known or tot % known:
                        continue
                    tgt[neg] = tot // known
                if tgt != ish:
                    continue
            elif n.op_type == "Flatten":
                axis = attr(n, "axis")
                axis = 1 if axis is None else int(axis)
                if axis < 0:
                    axis += len(ish)
                if axis < 0 or axis > len(ish):
                    continue
                d1 = 1
                for d in ish[:axis]: d1 *= d
                d2 = 1
                for d in ish[axis:]: d2 *= d
                if [d1, d2] != ish:
                    continue
            else:
                continue
            if out == inp:
                pass
            elif out in out_names:
                # graph-output binding: rename the producer side inp -> out
                # (external output name preserved); skip when the input side
                # is itself protected, a graph input, or subgraph-produced.
                if inp in protected or inp in gr.graph_inputs:
                    continue
                prod = gr.prod.get(inp)
                if prod is not None:
                    for k2, o2 in enumerate(prod.output):
                        if o2 == inp:
                            prod.output[k2] = out
                elif inp in gr.init:
                    t = gr.init.pop(inp)
                    t.name = out
                    gr.init[out] = t
                else:
                    continue
                for m in gr.nodes:
                    for k, i in enumerate(m.input):
                        if i == inp:
                            m.input[k] = out
                has_out_vi = any(v.name == out for v in gr.g.value_info)
                for v in list(gr.g.value_info):
                    if v.name == inp:
                        if has_out_vi:
                            gr.g.value_info.remove(v)
                        else:
                            v.name = out
                vi = gr.vi.pop(inp, None)
                if vi is not None and out not in gr.vi:
                    vi.name = out
                    gr.vi[out] = vi
            else:
                if out in protected or out in subrefs:
                    continue
                for m in gr.nodes:
                    for k, i in enumerate(m.input):
                        if i == out:
                            m.input[k] = inp
            gr.nodes.remove(n)
            sites.append("%s: %s %s -> %s" % (_node_label(n), n.op_type, ish, inp))
            changed = True
    if sites:
        gr.reindex()
    return sites


if __name__ == "__main__":
    sys.exit(main())
