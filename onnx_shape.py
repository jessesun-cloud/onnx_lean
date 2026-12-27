#!/usr/bin/env python3
"""Standalone shape inference for ONNX: resolve every tensor's shape and write
the results back into the model as value_info, in the manner of
onnx.shape_inference -- but with the stronger resolution developed for
onnx_lean: declared shapes, onnx shape inference and ORT symbolic shape
inference merged per dimension, plus a symbolic-dim algebra pass, under a
subprocess time limit so a hung inference degrades instead of blocking.
Unknown (plugin / non-standard) ops are shape barriers: nothing is inferred
across them.

Usage: onnx_shape.py in.onnx out.onnx
Library: from onnx_shape import infer_shapes; model = infer_shapes(model)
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

__version__ = "0.1.0"

SSI_TIME_LIMIT = 150
SSI_SLOW_FAIL = 20
INFER_INLINE_BYTES = 1 << 16
_SA_STATE = {"on": False}
_SA_MAX_ELEMS = 4096
_SA_SYM = "\x00SYM"

class ShapeGraph:
    """Snapshot view of one model carrying exactly the state the shape core
    reads. The graph is never mutated, so the generation-keyed memos of the
    original pipeline collapse to plain caches."""

    def __init__(self, model, base_dir=None):
        self.model = model
        self.base_dir = base_dir
        self.sidecar = {}
        self.fetched = set()
        self.fetch_errors = {}
        self.g = model.graph
        self.nodes = list(self.g.node)
        self.init = {i.name: i for i in self.g.initializer}
        self.vi = {v.name: v for v in list(self.g.value_info) + list(self.g.input) + list(self.g.output)}
        self.graph_inputs = {i.name for i in self.g.input}
        self._gen = 0
        self._ssi_cache = None
        self._onnx_cache = None
        self._merged_cache = None
        self.ssi_dead = 0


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

def shape(self, t):
        if t in self.init:
            return list(self.init[t].dims)
        v = self.vi.get(t)
        return None if v is None else [d.dim_value for d in v.type.tensor_type.shape.dim]

def _is_ext(t):
    return t.data_location == TP.EXTERNAL

def _ext_info(t):
    return {e.key: e.value for e in t.external_data}

def _ext_nbytes(t):
    """Byte size of an external tensor: its declared length, else elements x element size."""
    info = _ext_info(t)
    if "length" in info:
        return int(info["length"])
    try:
        return _t_numel(t) * np.dtype(helper.tensor_dtype_to_np_dtype(t.data_type)).itemsize
    except Exception:
        return 0

def attr(n, key):
    for a in n.attribute:
        if a.name == key:
            return helper.get_attribute_value(a)
    return None

def _infer_shapes_light(model):
    """infer_shapes on a copy whose large initializers keep name/type/dims but no data: shape inference never reads
    them, and inferring on the full model serializes it several times (peak RSS of several x the model size)."""
    m = onnx.ModelProto()
    g = m.graph
    big = [t for t in model.graph.initializer if t.ByteSize() > INFER_INLINE_BYTES]
    if not big:
        return onnx.shape_inference.infer_shapes(model)
    bigset = {id(t) for t in big}
    m.ir_version = model.ir_version
    m.opset_import.extend(model.opset_import)
    m.functions.extend(model.functions)
    g.name = model.graph.name
    g.node.extend(model.graph.node)
    g.input.extend(model.graph.input)
    g.output.extend(model.graph.output)
    g.value_info.extend(model.graph.value_info)
    g.sparse_initializer.extend(model.graph.sparse_initializer)
    for t in model.graph.initializer:
        if id(t) in bigset:
            e = g.initializer.add()
            e.name, e.data_type = t.name, t.data_type
            e.dims.extend(t.dims)
        else:
            g.initializer.append(t)
    return onnx.shape_inference.infer_shapes(m)

def _static_shapes(model):
    """name -> fully static shape (every dim a positive dim_value) from graph inputs/outputs/initializers and from
    ONNX shape inference run on a copy of the model; a tensor whose declared and inferred shapes disagree is dropped."""
    def static(vi):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            return None
        if not all(d.HasField("dim_value") and d.dim_value > 0 for d in tt.shape.dim):
            return None
        return [d.dim_value for d in tt.shape.dim]

    def collect(m):
        out = {}
        for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
            s = static(v)
            if s is not None:
                out[v.name] = s
        return out

    declared = collect(model)
    try:
        inferred = collect(_infer_shapes_light(model))
    except Exception:  # inconsistent annotations: the declared shapes alone are used
        inferred = {}
    shapes = dict(declared)
    for k, s in inferred.items():
        if k in declared and declared[k] != s:
            shapes.pop(k)
        else:
            shapes[k] = s
    for t in model.graph.initializer:
        shapes[t.name] = list(t.dims)
    return shapes

def _with_time_limit(seconds, fn):
    """fn() with a wall-clock limit (TimeoutError). The limit is skipped off the main thread / without SIGALRM."""
    import signal
    try:
        old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("time limit")))
    except (ValueError, AttributeError):
        return fn()
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)

def _ssi_in_tempdir(fn):
    """Run ORT's symbolic shape inference in a throwaway directory. When inference fails, ORT writes a dump
    (sym_shape_infer_temp.onnx plus a UUID-named data file) into the current directory and never removes it; run in the
    temporary directory, the dump is removed with it. The working directory is restored afterwards."""
    import tempfile
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="ppfs_ssi_") as td:
        os.chdir(td)
        try:
            return fn()
        finally:
            os.chdir(cwd)

def _symbolic_shapes(gr):
    """name -> dims (int, or a symbol string for a dynamic dim) from ONNX Runtime's symbolic shape inference on a copy of
    the graph. Symbolic inference knows the shapes that plain ONNX inference loses behind computed Reshape targets, so it
    finds the static dims of Shape(x) in ViT/DETR-style graphs. Empty dict when onnxruntime's tools are not importable."""
    dead_at = getattr(gr, "ssi_dead", 0)
    if dead_at and len(gr.nodes) > 0.8 * dead_at:
        return {}  # a slow failure is not retried until constant folding has shrunk the graph by 20%
    cache = getattr(gr, "_ssi_cache", None)
    if cache is not None and cache[0] == getattr(gr, "_gen", 0):
        return cache[1]  # the graph has not changed since this inference ran (reindex/add_initializer bump _gen)
    t0 = time.time()
    try:
        from onnxruntime.tools import symbolic_shape_infer as ssi
        m = _with_time_limit(SSI_TIME_LIMIT, lambda: _ssi_in_tempdir(
            lambda: ssi.SymbolicShapeInference.infer_shapes(_inference_copy(gr), auto_merge=True, guess_output_rank=True)))
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        # sympy can run for many minutes on data-dependent graphs (maskrcnn: 333 s, then an assertion): a slow failure
        # or a timeout is not repeated on a graph of about the same size, so the passes that call this again do not pay for it again
        if isinstance(e, TimeoutError) or time.time() - t0 > SSI_SLOW_FAIL:  # noqa
            gr.ssi_dead = len(gr.nodes)
            print("NOTE symbolic shape inference gave up after %.0f s (%s); ONNX shape inference until the graph shrinks" % (
                time.time() - t0, type(e).__name__))
        return {}
    if m is None:  # ORT returns None for models it does not support (opset < 7)
        gr._ssi_cache = (getattr(gr, "_gen", 0), {})
        return {}
    out = {}
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        tt = v.type.tensor_type
        if tt.HasField("shape"):
            out[v.name] = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else (d.dim_param or None)
                           for d in tt.shape.dim]
    gr._ssi_cache = (getattr(gr, "_gen", 0), out)
    return out

def _merged_shapes(gr):
    """Union of ORT symbolic dims and ONNX dims for the shape-consuming passes (see _merge_dims),
    memoized per graph generation like the two inferences it combines. The graph's own declared
    dims bind the slots inference is blind to (see _overlay_declared); with shape algebra on, the
    merged map is then strengthened by the forward shape rules and by consumer-side constraints
    (see _propagate_merged and _backward_seed)."""
    cache = getattr(gr, "_merged_cache", None)
    if cache is not None and cache[0] == getattr(gr, "_gen", 0):
        return cache[1]
    a = _symbolic_shapes(gr)
    b = _onnx_dims(gr)
    sym = _merge_dims(a, b)
    _overlay_declared(gr, sym, a, b)
    bound = set()
    if _SA_STATE.get("on"):
        for _ in range(4):
            n0 = _int_count(sym)
            _propagate_merged(gr, sym)
            _backward_seed(gr, sym, bound)
            if _int_count(sym) == n0:
                break
    gr._contract_bound = bound
    gr._merged_cache = (getattr(gr, "_gen", 0), sym)
    return sym


def _int_count(sym):
    return sum(1 for d in sym.values() if d for x in d if isinstance(x, int))


def _declared_dims(gr):
    """name -> dims from the graph's own declarations (value_info, inputs, outputs): an int for a
    dim_value, the dim_param string for a symbolic dim, None for an undeclared dim."""
    out = {}
    g = getattr(gr, "g", None)
    if g is None:
        return out
    for v in list(g.value_info) + list(g.input) + list(g.output):
        tt = v.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims = []
        for d in tt.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(int(d.dim_value))
            elif d.dim_param:
                dims.append(d.dim_param)
            else:
                dims.append(None)
        if dims and v.name not in out:
            out[v.name] = dims
    return out


def _overlay_declared(gr, sym, a, b):
    """Bind declared dims into the merged map, per dim, only where both inference sources are
    blind (neither holds an int for that dim): a declaration is the graph's contract for exactly
    the tensors inference cannot see (unknown-op outputs above all). Where inference does
    resolve a dim it stays authoritative, so a stale annotation cannot override a resolved
    shape. A tensor no source knows at all enters with its declared dims whole."""
    dec = _declared_dims(gr)
    for name, dd in dec.items():
        cur = sym.get(name)
        if cur is None:
            if name not in a and name not in b:
                sym[name] = list(dd)
            continue
        if len(cur) != len(dd):
            continue
        da = a.get(name) or []
        db = b.get(name) or []
        merged = list(cur)
        for i in range(len(dd)):
            if isinstance(merged[i], int):
                continue
            ia = da[i] if i < len(da) else None
            ib = db[i] if i < len(db) else None
            if isinstance(ia, int) or isinstance(ib, int):
                continue
            if dd[i] is not None:
                merged[i] = dd[i]
        sym[name] = merged
    return sym


def _propagate_merged(gr, sym):
    """Run the shape-algebra forward rules over the merged map's concrete core: seed from every
    all-int entry plus the initializers, pin what the rules derive, and write the pins back. A
    pin that contradicts a merged int drops the tensor, as in _merge_dims."""
    res = {}
    for name, dims in sym.items():
        if dims and all(isinstance(d, int) for d in dims):
            res[name] = list(dims)
    for name, t in getattr(gr, "init", {}).items():
        ds = [int(d) for d in t.dims]
        if ds and all(d > 0 for d in ds):
            res.setdefault(name, ds)
    if not res:
        return
    for _ in range(32):
        if _sa_propagate(gr, res) == 0:
            break
    for name, dims in res.items():
        if name in getattr(gr, "init", {}):
            continue
        cur = sym.get(name)
        if cur is None:
            sym[name] = list(dims)
            continue
        if len(cur) != len(dims):
            continue
        merged, ok = [], True
        for x, y in zip(cur, dims):
            if isinstance(x, int) and x != y:
                ok = False
                break
            merged.append(x if isinstance(x, int) else y)
        if ok:
            sym[name] = merged
        else:
            sym.pop(name, None)


def _bind_dim(sym, bound, name, i, val):
    """Bind sym[name][i] to the positive int val. True when the map changed. A contradiction
    drops the tensor (fail-closed, the _merge_dims discipline); a fresh bind records the tensor
    in bound (its dim is consumer-proven, a graph contract)."""
    cur = sym.get(name)
    if cur is None or i < 0 or i >= len(cur):
        return False
    x = cur[i]
    if isinstance(x, int):
        if x != val:
            sym.pop(name, None)
            return True
        return False
    cur[i] = val
    bound.add(name)
    return True


def _backward_seed(gr, sym, bound):
    """Consumer-side constraints, unique solutions only, one sweep (the caller iterates to a
    fixed point): a Conv/Gemm/MatMul weight fixes its input's channel dim; a Concat fixes a
    lone unknown input from its output and its siblings; a broadcast join fixes the unknown
    operand exactly where the known operand is 1; a Reshape fixes a lone unknown dim by
    element count. Nothing is ever bound past an existing int except by dropping the tensor
    on contradiction."""
    init_dims = {}
    for name, t in getattr(gr, "init", {}).items():
        ds = [int(d) for d in t.dims]
        if ds and all(d > 0 for d in ds):
            init_dims[name] = ds

    def dims_of(name):
        d = sym.get(name)
        return d if d is not None else init_dims.get(name)

    changed = False
    for n in gr.nodes:
        if n.domain not in ("", "ai.onnx"):
            continue
        op = n.op_type
        if op == "Conv" and len(n.input) >= 2:
            w = dims_of(n.input[1])
            cur = sym.get(n.input[0])
            if w is not None and cur is not None and len(w) == len(cur) and len(w) >= 2:
                groups = attr(n, "groups")
                groups = 1 if groups is None else int(groups)
                if groups > 0:
                    changed |= _bind_dim(sym, bound, n.input[0], 1, int(w[1]) * groups)
        elif op == "Gemm" and len(n.input) >= 2:
            b = dims_of(n.input[1])
            cur = sym.get(n.input[0])
            if b is not None and cur is not None and len(cur) == 2 and len(b) == 2:
                k = int(b[1]) if attr(n, "transB") else int(b[0])
                changed |= _bind_dim(sym, bound, n.input[0], 1, k)
        elif op == "MatMul" and len(n.input) == 2:
            a, b = dims_of(n.input[0]), dims_of(n.input[1])
            if a is not None and b is not None and len(a) == len(b) and len(a) >= 2:
                if isinstance(b[-2], int):
                    changed |= _bind_dim(sym, bound, n.input[0], len(a) - 1, int(b[-2]))
                if isinstance(a[-1], int):
                    changed |= _bind_dim(sym, bound, n.input[1], len(b) - 2, int(a[-1]))
        elif op in ("Add", "Sub", "Mul", "Div") and len(n.input) == 2 and n.output:
            out = sym.get(n.output[0])
            a, b = dims_of(n.input[0]), dims_of(n.input[1])
            if out is not None and a is not None and b is not None:
                r = len(out)
                for name, mine, other in ((n.input[0], a, b), (n.input[1], b, a)):
                    cur = sym.get(name)
                    if cur is None or len(cur) > r:
                        continue
                    off = r - len(cur)
                    ooff = r - len(other)
                    for i in range(len(cur)):
                        if isinstance(cur[i], int):
                            continue
                        oi = out[off + i]
                        oj = other[off + i - ooff] if off + i >= ooff else 1
                        if isinstance(oi, int) and oj == 1:
                            changed |= _bind_dim(sym, bound, name, i, int(oi))
        elif op == "Concat" and len(n.input) >= 2 and n.output:
            out = sym.get(n.output[0])
            axis = attr(n, "axis")
            if out is not None and axis is not None:
                r = len(out)
                ax = int(axis) + r if axis < 0 else int(axis)
                if 0 <= ax < r:
                    ins = [dims_of(i) for i in n.input]
                    if all(d is not None and len(d) == r for d in ins):
                        unknown = [k for k, d in enumerate(ins)
                                   if not all(isinstance(x, int) for x in d)]
                        if len(unknown) == 1:
                            k = unknown[0]
                            name = n.input[k]
                            if sym.get(name) is not None:
                                for i in range(r):
                                    if i == ax or isinstance(ins[k][i], int):
                                        continue
                                    if isinstance(out[i], int) and all(
                                            ins[j][i] == out[i]
                                            for j in range(len(ins)) if j != k):
                                        changed |= _bind_dim(sym, bound, name, i, int(out[i]))
                                if isinstance(out[ax], int) and all(
                                        isinstance(ins[j][ax], int)
                                        for j in range(len(ins)) if j != k):
                                    v = int(out[ax]) - sum(int(ins[j][ax])
                                                           for j in range(len(ins)) if j != k)
                                    if v > 0:
                                        changed |= _bind_dim(sym, bound, name, ax, v)
        elif op == "Reshape" and len(n.input) == 2 and n.output:
            a = dims_of(n.input[0])
            o = sym.get(n.output[0])
            for src_name, other in ((n.input[0], o), (n.output[0], a)):
                cur = sym.get(src_name)
                if cur is None or other is None:
                    continue
                if not all(isinstance(x, int) and x > 0 for x in other):
                    continue
                holes = [i for i, x in enumerate(cur) if not isinstance(x, int)]
                if len(holes) != 1:
                    continue
                total = 1
                for x in other:
                    total *= x
                known = 1
                for x in cur:
                    if isinstance(x, int):
                        known *= x
                if known > 0 and total % known == 0 and total // known > 0:
                    changed |= _bind_dim(sym, bound, src_name, holes[0], total // known)
    return changed

def _onnx_dims(gr):
    """tensor name -> dims from ONNX type inference (int for a concrete dim, None for a dynamic one).
    Memoized per graph generation, like _symbolic_shapes."""
    cache = getattr(gr, "_onnx_cache", None)
    if cache is not None and cache[0] == getattr(gr, "_gen", 0):
        return cache[1]
    try:
        inf = onnx.shape_inference.infer_shapes(_inference_copy(gr), data_prop=True)
    except Exception:
        return {}
    out = {}
    for v in list(inf.graph.input) + list(inf.graph.output) + list(inf.graph.value_info):
        tt = v.type.tensor_type
        if tt.HasField("shape"):
            out[v.name] = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None for d in tt.shape.dim]
    gr._onnx_cache = (getattr(gr, "_gen", 0), out)
    return out

def _merge_dims(a, b):
    """Union of two dim sources. Where both give an int for the same dim the ints must agree; a disagreement makes that
    tensor unknown (dropped). Ranks must match."""
    out = dict(a)
    for name, db in b.items():
        da = a.get(name)
        if da is None:
            out[name] = [d if isinstance(d, int) else None for d in db]
            continue
        if len(da) != len(db):
            continue
        merged, ok = [], True
        for x, y in zip(da, db):
            if isinstance(x, int) and isinstance(y, int) and x != y:
                ok = False
                break
            merged.append(x if isinstance(x, int) else (y if isinstance(y, int) else x))
        if ok:
            out[name] = merged
        else:
            out.pop(name, None)
    return out

def _arith_dims(vi):
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    return [int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or None) for d in tt.shape.dim]

def _arith_shapes(gr):
    """name -> dims (int, symbolic name or None) from the graph's annotations plus ONNX shape inference on a copy;
    initializers use their own dims. None means unknown rank."""
    del gr.g.node[:]
    gr.g.node.extend(gr.nodes)
    try:
        m = onnx.shape_inference.infer_shapes(gr.model) if gr.model.ByteSize() < (1 << 31) - 1024 else gr.model
    except Exception:
        m = gr.model
    shp = {}
    for coll in (m.graph.value_info, m.graph.input, m.graph.output):
        for vi in coll:
            if vi.type.HasField("tensor_type"):
                d = _arith_dims(vi)
                if d is not None or vi.name not in shp:
                    shp[vi.name] = d
    for nm, t in gr.init.items():
        shp[nm] = list(t.dims)
    return shp

def _inference_copy(gr):
    """Model for shape inference: current nodes, graph inputs/outputs, small initializers with values; large or
    external initializers as typed inputs (their values never matter for shapes). value_info is not carried over."""
    m = onnx.ModelProto()
    m.ir_version = gr.model.ir_version
    m.opset_import.extend(gr.model.opset_import)
    m.functions.extend(gr.model.functions)
    g = m.graph
    g.name = gr.g.name
    g.node.extend(gr.nodes)
    g.input.extend(gr.g.input)
    g.output.extend(gr.g.output)
    for t in gr.g.initializer:
        if _is_ext(t) or t.ByteSize() > INFER_INLINE_BYTES:
            if t.name not in gr.graph_inputs:
                g.input.append(helper.make_tensor_value_info(t.name, t.data_type, list(t.dims)))
        else:
            g.initializer.append(t)
    return m

def _sa_eval(gr, prod, name, res, depth, memo):
    """Value of a small integer tensor, or None. Sources: initializers,
    Constant nodes, Shape resolved through the concrete map `res`,
    and the small-op family over those."""
    if depth > 24 or name is None:
        return None
    if name in memo:
        return memo[name]
    memo[name] = None
    out = None
    try:
        if name in gr.init:
            arr = gr.tensor_array(gr.init[name])
            if arr is not None and arr.size <= _SA_MAX_ELEMS:
                out = np.asarray(arr)
        elif name in prod:
            n = prod[name]
            if n.domain in ("", "ai.onnx"):
                if n.op_type == "Constant":
                    t, _f = _constant_tensor(n)
                    if t is not None:
                        arr = gr.tensor_array(t)
                        if arr is not None and arr.size <= _SA_MAX_ELEMS:
                            out = np.asarray(arr)
                elif n.op_type == "Shape" and len(n.input) == 1:
                    dims = res.get(n.input[0])
                    if isinstance(dims, list):
                        r = len(dims)
                        s, e = attr(n, "start"), attr(n, "end")
                        s = 0 if s is None else s
                        e = r if e is None else e
                        s = min(max(s + r if s < 0 else s, 0), r)
                        e = min(max(e + r if e < 0 else e, 0), r)
                        if e > s:
                            out = np.asarray(dims[s:e], dtype=np.int64)
                elif n.op_type in ("Gather", "Concat", "Unsqueeze",
                                   "Squeeze", "Slice", "Cast", "Identity",
                                   "Add", "Sub", "Mul", "Div", "Mod",
                                   "Neg", "ConstantOfShape", "Reshape", "Transpose", "Ceil", "Clip",
                                   "Flatten"):
                    out = _sa_eval_node(gr, prod, n, res, depth + 1, memo)
    except Exception:
        out = None
    if out is not None:
        out = np.asarray(out)
        if out.size > _SA_MAX_ELEMS:
            out = None
    memo[name] = out
    return out

def _sa_inputs(gr, prod, n, res, depth, memo, count=None):
    names = list(n.input) if count is None else list(n.input[:count])
    vals = []
    for nm in names:
        if nm == "":
            vals.append(None)
            continue
        v = _sa_eval(gr, prod, nm, res, depth, memo)
        if v is None:
            return None
        vals.append(v)
    return vals

def _sa_axes(n, vals, idx=1):
    """Axes as a list of ints: from input `idx` when present, else attr."""
    if len(n.input) > idx and n.input[idx] != "":
        if vals is None or len(vals) <= idx or vals[idx] is None:
            return None
        return [int(v) for v in np.asarray(vals[idx]).reshape(-1)]
    a = attr(n, "axes")
    return None if a is None else [int(v) for v in a]

def _sa_eval_node(gr, prod, n, res, depth, memo):
    op = n.op_type
    if op == "Identity":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        return None if v is None else v[0]
    if op in ("Add", "Sub", "Mul", "Div", "Mod"):
        v = _sa_inputs(gr, prod, n, res, depth, memo, 2)
        if v is None:
            return None
        if np.asarray(v[0]).dtype.kind == "f" or \
                np.asarray(v[1]).dtype.kind == "f":
            # Float chain (e.g. a pad_same formula through a float
            # Cast): ONNX arithmetic is true arithmetic there. An
            # int64 coercion would floor the Div and lose the
            # fraction a later Ceil/Floor depends on, so evaluate in
            # float64 and let the graph's own Casts truncate.
            a = np.asarray(v[0], dtype=np.float64)
            b = np.asarray(v[1], dtype=np.float64)
            if op in ("Div", "Mod") and np.any(b == 0):
                return None
            if op == "Add":
                r = a + b
            elif op == "Sub":
                r = a - b
            elif op == "Mul":
                r = a * b
            elif op == "Div":
                r = a / b
            else:
                r = np.mod(a, b)
            return r if np.all(np.abs(r) < (1 << 62)) else None
        a = np.asarray(v[0], dtype=np.int64)
        b = np.asarray(v[1], dtype=np.int64)
        if op in ("Div", "Mod") and (np.any(b == 0) or np.any(a < 0)
                                     or np.any(b < 0)):
            return None
        if op == "Add":
            r = a + b
        elif op == "Sub":
            r = a - b
        elif op == "Mul":
            r = a * b
        elif op == "Div":
            r = a // b
        else:
            r = a % b
        return r if np.all(np.abs(r) < (1 << 62)) else None
    if op == "Neg":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        a = np.asarray(v[0])
        return -a.astype(np.float64) if a.dtype.kind == "f" \
            else -a.astype(np.int64)
    if op == "Ceil":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        return np.ceil(np.asarray(v[0], dtype=np.float64))
    if op == "Clip":
        if not n.input:
            return None
        a = _sa_eval(gr, prod, n.input[0], res, depth + 1, memo)
        if a is None:
            return None
        a = np.asarray(a, dtype=np.float64)
        lo, hi = attr(n, "min"), attr(n, "max")
        for idx in (1, 2):
            if len(n.input) > idx and n.input[idx]:
                bv = _sa_eval(gr, prod, n.input[idx], res,
                              depth + 1, memo)
                if bv is None:
                    return None
                b = np.asarray(bv, dtype=np.float64).reshape(-1)
                if b.size != 1:
                    return None
                if idx == 1:
                    lo = float(b[0])
                else:
                    hi = float(b[0])
        if lo is not None:
            a = np.maximum(a, float(lo))
        if hi is not None:
            a = np.minimum(a, float(hi))
        return a
    if op == "Cast":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        to = attr(n, "to")
        if to is None:
            return None
        try:
            from onnx.helper import tensor_dtype_to_np_dtype
            return np.asarray(v[0]).astype(tensor_dtype_to_np_dtype(to))
        except Exception:
            return None
    if op == "Gather":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 2)
        if v is None:
            return None
        axis = attr(n, "axis")
        axis = 0 if axis is None else int(axis)
        try:
            return np.take(np.asarray(v[0]), np.asarray(v[1]), axis=axis)
        except Exception:
            return None
    if op == "Concat":
        v = _sa_inputs(gr, prod, n, res, depth, memo)
        if v is None:
            return None
        axis = attr(n, "axis")
        if axis is None:
            return None
        try:
            return np.concatenate([np.asarray(x) for x in v], axis=int(axis))
        except Exception:
            return None
    if op == "Unsqueeze":
        v = _sa_inputs(gr, prod, n, res, depth, memo)
        axes = _sa_axes(n, v)
        if v is None or axes is None:
            return None
        try:
            return np.expand_dims(np.asarray(v[0]), axis=tuple(axes))
        except Exception:
            return None
    if op == "Squeeze":
        v = _sa_inputs(gr, prod, n, res, depth, memo)
        axes = _sa_axes(n, v) if len(n.input) > 1 else (
            attr(n, "axes") if attr(n, "axes") is not None else [])
        if v is None or axes is None:
            return None
        try:
            return np.squeeze(np.asarray(v[0]),
                              axis=tuple(axes) if axes else None)
        except Exception:
            return None
    if op == "Slice":
        v = _sa_inputs(gr, prod, n, res, depth, memo)
        if v is None:
            return None
        data = np.asarray(v[0])
        starts = [int(x) for x in np.asarray(v[1]).reshape(-1)]
        ends = [int(x) for x in np.asarray(v[2]).reshape(-1)]
        axes = ([int(x) for x in np.asarray(v[3]).reshape(-1)]
                if len(v) > 3 and v[3] is not None
                else list(range(len(starts))))
        steps = ([int(x) for x in np.asarray(v[4]).reshape(-1)]
                 if len(v) > 4 and v[4] is not None
                 else [1] * len(starts))
        if any(s == 0 for s in steps):
            return None
        idx = [slice(None)] * data.ndim
        for st, en, ax, sp in zip(starts, ends, axes, steps):
            ax = ax + data.ndim if ax < 0 else ax
            if ax < 0 or ax >= data.ndim:
                return None
            idx[ax] = slice(st, en, sp)
        try:
            return data[tuple(idx)]
        except Exception:
            return None
    if op == "ConstantOfShape":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        shape = [int(x) for x in np.asarray(v[0]).reshape(-1)]
        if any(s < 0 for s in shape):
            return None
        fill = 0.0
        for a in n.attribute:
            if a.name == "value" and a.t is not None:
                arr = gr.tensor_array(a.t)
                if arr is not None and arr.size >= 1:
                    fill = arr.reshape(-1)[0]
        try:
            return np.full(shape, fill)
        except Exception:
            return None
    if op == "Reshape":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 2)
        if v is None:
            return None
        shape = [int(x) for x in np.asarray(v[1]).reshape(-1)]
        data = np.asarray(v[0])
        if any(s < -1 for s in shape) or shape.count(-1) > 1:
            return None
        fixed = []
        for i, s in enumerate(shape):
            if s == 0:
                if i >= data.ndim:
                    return None
                fixed.append(int(data.shape[i]))
            else:
                fixed.append(s)
        try:
            return np.reshape(data, fixed)
        except Exception:
            return None
    if op == "Transpose":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        a = np.asarray(v[0])
        perm = attr(n, "perm")
        perm = (list(reversed(range(a.ndim))) if perm is None
                else [int(p) for p in perm])
        if sorted(perm) != list(range(a.ndim)):
            return None
        return np.transpose(a, perm)
    if op == "Flatten":
        v = _sa_inputs(gr, prod, n, res, depth, memo, 1)
        if v is None:
            return None
        a = np.asarray(v[0])
        axis = attr(n, "axis")
        axis = 1 if axis is None else int(axis)
        if axis < 0:
            axis += a.ndim
        if axis < 0 or axis > a.ndim:
            return None
        d1 = int(np.prod(a.shape[:axis])) if axis > 0 else 1
        d2 = int(np.prod(a.shape[axis:])) if axis < a.ndim else 1
        return a.reshape(d1, d2)
    return None

def _sa_reshape_dims(src, target):
    if not target or target.count(-1) > 1:
        return None
    numel = 1
    for d in src:
        numel *= d
    out, neg = [], None
    for i, t in enumerate(target):
        if t == 0:
            if i >= len(src):
                return None
            out.append(src[i])
        elif t == -1:
            neg = len(out)
            out.append(None)
        elif t > 0:
            out.append(t)
        else:
            return None
    known = 1
    for d in out:
        if d is not None:
            known *= d
    if neg is not None:
        if known <= 0 or numel % known != 0:
            return None
        out[neg] = numel // known
    prod_all = 1
    for d in out:
        prod_all *= d
    if prod_all != numel or any(d <= 0 for d in out):
        return None
    return out

def _sa_broadcast(a, b):
    n = max(len(a), len(b))
    a = [1] * (n - len(a)) + list(a)
    b = [1] * (n - len(b)) + list(b)
    out = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        elif x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        else:
            return None
    return out

def _sa_matmul_dims(a, b):
    if not a or not b or (len(a) == 1 and len(b) == 1):
        return None
    aa = [1] + list(a) if len(a) == 1 else list(a)
    bb = list(b) + [1] if len(b) == 1 else list(b)
    if aa[-1] != bb[-2]:
        return None
    batch = _sa_broadcast(aa[:-2], bb[:-2])
    if batch is None:
        return None
    out = batch + [aa[-2], bb[-1]]
    if len(a) == 1:
        i = len(batch)
        out = out[:i] + out[i + 1:]
    if len(b) == 1:
        out = out[:-1]
    return out

def _sa_spatial_out(ins, k, strides, pads, dils, auto_pad,
                    ceil_mode=False):
    outs = []
    for i in range(len(ins)):
        s = strides[i] if i < len(strides) else 1
        d = dils[i] if i < len(dils) else 1
        pb = pads[i] if i < len(pads) else 0
        pe = pads[i + len(ins)] if i + len(ins) < len(pads) else 0
        eff = d * (k[i] - 1) + 1
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            o = -(-ins[i] // s)
        elif ceil_mode:
            o = -((-(ins[i] + pb + pe - eff)) // s) + 1
            if (o - 1) * s >= ins[i] + pb:
                o -= 1
        else:
            o = (ins[i] + pb + pe - eff) // s + 1
        if o <= 0:
            return None
        outs.append(o)
    return outs

def _sa_propagate(gr, res):
    """One pass: pin outputs of shape-deterministic ops whose inputs
    are concrete in `res`. Returns the number of newly pinned tensors."""
    prod = {}
    for n in gr.nodes:
        for o in n.output:
            prod[o] = n
    memo = {}
    pinned = 0
    for n in gr.nodes:
        if n.op_type != "Split" or n.domain not in ("", "ai.onnx"):
            continue
        src = res.get(n.input[0]) if n.input else None
        if not isinstance(src, list) or len(n.output) < 2:
            continue
        axis = attr(n, "axis")
        axis = 0 if axis is None else int(axis)
        ax = axis + len(src) if axis < 0 else axis
        if ax < 0 or ax >= len(src):
            continue
        sizes = None
        if len(n.input) > 1 and n.input[1]:
            sv = _sa_eval(gr, prod, n.input[1], res, 0, memo)
            if sv is not None:
                sizes = [int(x) for x in sv.reshape(-1)]
        if sizes is None:
            if src[ax] % len(n.output) != 0:
                continue
            sizes = [src[ax] // len(n.output)] * len(n.output)
        if len(sizes) != len(n.output) or sum(sizes) != src[ax] \
                or any(s <= 0 for s in sizes):
            continue
        for o, s in zip(n.output, sizes):
            if not isinstance(res.get(o), list):
                d = list(src)
                d[ax] = s
                res[o] = d
                pinned += 1
    for n in gr.nodes:
        if n.domain not in ("", "ai.onnx") or len(n.output) != 1:
            continue
        o = n.output[0]
        if isinstance(res.get(o), list):
            continue
        op, dims = n.op_type, None
        try:
            if op == "Reshape" and len(n.input) == 2:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    vec = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                    if (vec is not None and vec.ndim == 1
                            and np.issubdtype(vec.dtype, np.integer)):
                        dims = _sa_reshape_dims(
                            src, [int(x) for x in vec])
            elif op == "Transpose" and len(n.input) == 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    perm = attr(n, "perm")
                    perm = (list(range(len(src)))[::-1] if perm is None
                            else [int(p) for p in perm])
                    if sorted(perm) == list(range(len(src))):
                        dims = [src[p] for p in perm]
            elif op == "Squeeze" and len(n.input) >= 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    if len(n.input) > 1:
                        av = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                        axes = (None if av is None else
                                [int(x) for x in av.reshape(-1)])
                    else:
                        a = attr(n, "axes")
                        axes = (None if a is None
                                else [int(x) for x in a])
                    if axes is None and len(n.input) == 1 \
                            and attr(n, "axes") is None:
                        dims = [d for d in src if d != 1]
                    elif axes is not None:
                        ax = {a + len(src) if a < 0 else a for a in axes}
                        if all(0 <= a < len(src) and src[a] == 1
                               for a in ax):
                            dims = [d for i, d in enumerate(src)
                                    if i not in ax]
            elif op == "Unsqueeze" and len(n.input) >= 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    if len(n.input) > 1:
                        av = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                        axes = (None if av is None else
                                [int(x) for x in av.reshape(-1)])
                    else:
                        a = attr(n, "axes")
                        axes = (None if a is None
                                else [int(x) for x in a])
                    if axes is not None:
                        r = len(src) + len(axes)
                        ax = sorted({a + r if a < 0 else a for a in axes})
                        if (len(ax) == len(axes)
                                and all(0 <= a < r for a in ax)):
                            dims, it = [], iter(src)
                            for i in range(r):
                                dims.append(1 if i in ax else next(it))
            elif op == "Concat" and len(n.input) >= 1:
                srcs = [res.get(i) for i in n.input]
                axis = attr(n, "axis")
                if (axis is not None
                        and all(isinstance(s, list) for s in srcs)
                        and len({len(s) for s in srcs}) == 1):
                    r = len(srcs[0])
                    ax = int(axis) + r if axis < 0 else int(axis)
                    if 0 <= ax < r and all(
                            s[:ax] == srcs[0][:ax]
                            and s[ax + 1:] == srcs[0][ax + 1:]
                            for s in srcs):
                        dims = list(srcs[0])
                        dims[ax] = sum(s[ax] for s in srcs)
            elif op == "Slice" and len(n.input) >= 3:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    vals = _sa_inputs(gr, prod, n, res, 0, memo)
                    if vals is not None:
                        starts = [int(x) for x in
                                  np.asarray(vals[1]).reshape(-1)]
                        ends = [int(x) for x in
                                np.asarray(vals[2]).reshape(-1)]
                        axes = ([int(x) for x in
                                 np.asarray(vals[3]).reshape(-1)]
                                if len(vals) > 3 and vals[3] is not None
                                else list(range(len(starts))))
                        steps = ([int(x) for x in
                                  np.asarray(vals[4]).reshape(-1)]
                                 if len(vals) > 4 and vals[4] is not None
                                 else [1] * len(starts))
                        if all(s > 0 for s in steps):
                            dims = list(src)
                            ok = True
                            for st, en, ax, sp in zip(starts, ends,
                                                      axes, steps):
                                ax = ax + len(src) if ax < 0 else ax
                                if ax < 0 or ax >= len(src):
                                    ok = False
                                    break
                                d = src[ax]
                                lo = st + d if st < 0 else st
                                hi = en + d if en < 0 else en
                                lo = min(max(lo, 0), d)
                                hi = min(max(hi, 0), d)
                                cnt = (hi - lo + sp - 1) // sp if hi > lo \
                                    else 0
                                if cnt <= 0:
                                    ok = False
                                    break
                                dims[ax] = cnt
                            if not ok:
                                dims = None
            elif op == "Pad" and len(n.input) >= 2:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    pv = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                    if pv is not None and pv.size == 2 * len(src):
                        pads = [int(x) for x in pv.reshape(-1)]
                        cand = [src[i] + pads[i] + pads[i + len(src)]
                                for i in range(len(src))]
                        if all(d > 0 for d in cand):
                            dims = cand
            elif op == "Gather" and len(n.input) == 2:
                data = res.get(n.input[0])
                idx = res.get(n.input[1])
                if isinstance(data, list) and isinstance(idx, list):
                    axis = attr(n, "axis")
                    axis = 0 if axis is None else int(axis)
                    ax = axis + len(data) if axis < 0 else axis
                    if 0 <= ax < len(data):
                        dims = data[:ax] + list(idx) + data[ax + 1:]
            elif op == "Flatten" and len(n.input) == 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    axis = attr(n, "axis")
                    axis = 1 if axis is None else int(axis)
                    if axis < 0:
                        axis += len(src)
                    if 0 <= axis <= len(src):
                        d1 = 1
                        for d in src[:axis]:
                            d1 *= d
                        d2 = 1
                        for d in src[axis:]:
                            d2 *= d
                        dims = [d1, d2]
            elif op in ("ReduceMean", "ReduceSum", "ReduceMax",
                        "ReduceMin", "ReduceProd", "ReduceL1",
                        "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
                        "ReduceSumSquare") and len(n.input) >= 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    axes = None
                    have_axes = False
                    if len(n.input) > 1 and n.input[1]:
                        av = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                        if av is not None:
                            axes = [int(x) for x in av.reshape(-1)]
                            have_axes = True
                    else:
                        a = attr(n, "axes")
                        if a is not None:
                            axes = [int(x) for x in a]
                            have_axes = True
                    noop = attr(n, "noop_with_empty_axes")
                    noop = 0 if noop is None else int(noop)
                    if not have_axes:
                        axes = list(range(len(src)))
                    elif have_axes and not axes and not noop:
                        axes = list(range(len(src)))
                    keep = attr(n, "keepdims")
                    keep = 1 if keep is None else int(keep)
                    ax = {x + len(src) if x < 0 else x for x in axes}
                    if all(0 <= x < len(src) for x in ax):
                        if keep:
                            dims = [1 if i in ax else d
                                    for i, d in enumerate(src)]
                        else:
                            dims = [d for i, d in enumerate(src)
                                    if i not in ax]
            elif op == "Conv" and len(n.input) >= 2:
                src = res.get(n.input[0])
                w = res.get(n.input[1])
                if isinstance(src, list) and isinstance(w, list) \
                        and len(src) >= 3 and len(w) == len(src):
                    ap = attr(n, "auto_pad")
                    if isinstance(ap, bytes):
                        ap = ap.decode()
                    nsp = len(src) - 2
                    strides = attr(n, "strides")
                    strides = ([1] * nsp if strides is None
                               else [int(x) for x in strides])
                    pads = attr(n, "pads")
                    pads = ([0] * (2 * nsp) if pads is None
                            else [int(x) for x in pads])
                    dils = attr(n, "dilations")
                    dils = ([1] * nsp if dils is None
                            else [int(x) for x in dils])
                    sp = _sa_spatial_out(src[2:], w[2:], strides, pads,
                                         dils, ap)
                    if sp is not None and w[0] > 0:
                        dims = [src[0], w[0]] + sp
            elif op in ("MaxPool", "AveragePool") \
                    and len(n.input) == 1:
                src = res.get(n.input[0])
                ks = attr(n, "kernel_shape")
                if isinstance(src, list) and len(src) >= 3 and ks:
                    ks = [int(x) for x in ks]
                    nsp = len(src) - 2
                    if len(ks) == nsp:
                        ap = attr(n, "auto_pad")
                        if isinstance(ap, bytes):
                            ap = ap.decode()
                        strides = attr(n, "strides")
                        strides = ([1] * nsp if strides is None
                                   else [int(x) for x in strides])
                        pads = attr(n, "pads")
                        pads = ([0] * (2 * nsp) if pads is None
                                else [int(x) for x in pads])
                        dils = attr(n, "dilations")
                        dils = ([1] * nsp if dils is None
                                else [int(x) for x in dils])
                        cm = attr(n, "ceil_mode")
                        cm = 0 if cm is None else int(cm)
                        sp = _sa_spatial_out(src[2:], ks, strides,
                                             pads, dils, ap,
                                             ceil_mode=bool(cm))
                        if sp is not None:
                            dims = [src[0], src[1]] + sp
            elif op in ("GlobalAveragePool", "GlobalMaxPool",
                        "GlobalLpPool") and len(n.input) == 1:
                src = res.get(n.input[0])
                if isinstance(src, list) and len(src) >= 2:
                    dims = list(src[:2]) + [1] * (len(src) - 2)
            elif op == "MatMul" and len(n.input) == 2:
                a = res.get(n.input[0])
                b = res.get(n.input[1])
                if isinstance(a, list) and isinstance(b, list):
                    dims = _sa_matmul_dims(a, b)
            elif op in ("Add", "Sub", "Mul", "Div", "Pow", "Max",
                        "Min") and len(n.input) == 2:
                a = res.get(n.input[0])
                b = res.get(n.input[1])
                if a == "rank0":
                    a = []
                if b == "rank0":
                    b = []
                if isinstance(a, list) and isinstance(b, list):
                    dims = _sa_broadcast(a, b)
            elif op == "Where" and len(n.input) == 3:
                ss = [res.get(i) for i in n.input]
                ss = [([] if s == "rank0" else s) for s in ss]
                if all(isinstance(s, list) for s in ss):
                    d = _sa_broadcast(ss[1], ss[2])
                    if d is not None:
                        dims = _sa_broadcast(ss[0], d)
            elif op in ("Relu", "Sigmoid", "Tanh", "Exp", "Log",
                        "Sqrt", "Abs", "Neg", "Erf", "Gelu", "Softmax",
                        "LogSoftmax", "LayerNormalization",
                        "InstanceNormalization", "BatchNormalization",
                        "LeakyRelu", "Elu", "Selu", "HardSigmoid",
                        "Mish", "Sin", "Cos", "Floor", "Ceil", "Round",
                        "Clip", "Reciprocal", "Sign", "Cast",
                        "Dropout") and len(n.input) >= 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    dims = list(src)
            elif op == "Expand" and len(n.input) == 2:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    tv = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                    if tv is not None:
                        tgt = [int(x) for x in tv.reshape(-1)]
                        if len(tgt) >= len(src) and all(t > 0 for t in tgt):
                            pad = [1] * (len(tgt) - len(src)) + list(src)
                            if all(p == t or p == 1
                                   for p, t in zip(pad, tgt)):
                                dims = tgt
            elif op == "Tile" and len(n.input) == 2:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    rv = _sa_eval(gr, prod, n.input[1], res, 0, memo)
                    if rv is not None:
                        reps = [int(x) for x in rv.reshape(-1)]
                        if len(reps) == len(src) \
                                and all(r >= 1 for r in reps):
                            dims = [d * r for d, r in zip(src, reps)]
            elif op == "Identity" and len(n.input) == 1:
                src = res.get(n.input[0])
                if isinstance(src, list):
                    dims = list(src)
        except Exception:
            dims = None
        if (dims is not None and len(dims) >= 1
                and all(isinstance(d, int) and d > 0 for d in dims)):
            res[o] = dims
            pinned += 1
    return pinned

def _sa_enrich(gr, res):
    if not _SA_STATE.get("on"):
        return res
    for n in gr.nodes:
        if (n.op_type == "Constant" and n.domain in ("", "ai.onnx")
                and len(n.output) == 1):
            o = n.output[0]
            if not isinstance(res.get(o), list):
                t, _f = _constant_tensor(n)
                if t is not None:
                    ds = [int(d) for d in t.dims]
                    if ds and all(d > 0 for d in ds):
                        res[o] = ds
    for _ in range(32):
        if _sa_propagate(gr, res) == 0:
            break
    return res

def _concrete_shapes(gr, m):
    """name -> dims for tensors whose inferred shape is fully concrete (every dim > 0, rank >= 1), else name -> reason.
    Inference runs on the value_info-free copy m; a graph input is judged by its declared shape only."""
    def static(vi):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            return "infer-fail"
        ds = list(tt.shape.dim)
        if not all(d.HasField("dim_value") for d in ds):
            return "dynamic-dim"
        if any(d.dim_value <= 0 for d in ds):
            return "zero-dim"
        if not ds:
            return "rank0"
        return [d.dim_value for d in ds]

    res = {}
    try:
        inf = onnx.shape_inference.infer_shapes(m, data_prop=True)
        for v in list(inf.graph.value_info) + list(inf.graph.output):
            if not isinstance(res.get(v.name), list):
                res[v.name] = static(v)
    except Exception:
        pass
    for v in list(gr.g.input) + list(gr.g.output):
        if v.name in gr.graph_inputs or v.name not in res:
            res[v.name] = static(v)
    for t in gr.g.initializer:
        if t.name not in gr.graph_inputs:
            ds = list(t.dims)
            res[t.name] = ds if ds and all(d > 0 for d in ds) else ("rank0" if not ds else "zero-dim")
    return _sa_enrich(gr, res)

def _constant_tensor(n):
    """(TensorProto, form) carried by a Constant node; (None, form) for sparse_value or an unhandled form."""
    if len(n.attribute) != 1 or len(n.output) != 1:
        return None, "unhandled"
    a, nm = n.attribute[0], n.output[0]
    if a.name == "value":
        return a.t, a.name
    forms = {"value_float": (TP.FLOAT, lambda: [], lambda: [a.f]),
             "value_floats": (TP.FLOAT, lambda: [len(a.floats)], lambda: list(a.floats)),
             "value_int": (TP.INT64, lambda: [], lambda: [a.i]),
             "value_ints": (TP.INT64, lambda: [len(a.ints)], lambda: list(a.ints)),
             "value_string": (TP.STRING, lambda: [], lambda: [a.s]),
             "value_strings": (TP.STRING, lambda: [len(a.strings)], lambda: list(a.strings))}
    if a.name in forms:
        dt, dims, vals = forms[a.name]
        return helper.make_tensor(nm, dt, dims(), vals()), a.name
    return None, a.name if a.name == "sparse_value" else "unhandled"

def _sa_sym_map(gr, mc):
    out = {}
    g0 = getattr(gr, "g", None)
    if g0 is not None:
        _sa_sym_map_from(g0, out)
    g = getattr(mc, "graph", None)
    if g is None:
        g = getattr(mc, "g", None)
    if g is not None and g is not g0:
        _sa_sym_map_from(g, out)
    return out

def _sa_sym_map_from(g, out):
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        t = vi.type.tensor_type
        if not t.HasField("shape"):
            continue
        dims = []
        for d in t.shape.dim:
            if d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            else:
                dims.append(_SA_SYM)
        if dims and vi.name not in out:
            out[vi.name] = dims

def _sa_concrete_list(gr, prod, name, res):
    v = _sa_eval(gr, prod, name, res, 0, {})
    if v is None:
        return None
    a = np.asarray(v)
    if a.size > 4096 or a.ndim > 1:
        return None
    if a.ndim == 0:
        return int(a.reshape(-1)[0])
    return [int(x) for x in a.reshape(-1)]

def _sa_sym_inputs(gr, prod, n, res, sym, depth, memo):
    vals = []
    for i in n.input:
        if not i:
            vals.append(None)
            continue
        v = _sa_eval_sym(gr, prod, i, res, sym, depth, memo)
        if v is None:
            return None
        vals.append(v)
    return vals

def _sa_sym_scalar(op, a, b):
    if isinstance(a, int) and isinstance(b, int):
        if op == "Add":
            return a + b
        if op == "Sub":
            return a - b
        if op == "Mul":
            return a * b
        if op in ("Div", "Mod"):
            if b == 0 or a < 0 or b < 0:
                return None
            return a // b if op == "Div" else a % b
        return None
    if op == "Mul" and (a == 0 or b == 0):
        return 0
    return _SA_SYM

def _sa_eval_sym(gr, prod, name, res, sym, depth, memo):
    if depth > 24 or name is None:
        return None
    if name in memo:
        return memo[name]
    memo[name] = None
    out = None
    try:
        c = _sa_concrete_list(gr, prod, name, res)
        if c is not None:
            out = c
        elif name in prod:
            n = prod[name]
            if n.domain in ("", "ai.onnx"):
                out = _sa_sym_node(gr, prod, n, res, sym,
                                   depth + 1, memo)
    except Exception:
        out = None
    memo[name] = out
    return out

def _sa_sym_node(gr, prod, n, res, sym, depth, memo):
    op = n.op_type
    if op == "Shape" and len(n.input) == 1:
        dims = sym.get(n.input[0])
        if dims is None:
            r0 = res.get(n.input[0])
            dims = list(r0) if isinstance(r0, list) else None
        if dims is None:
            return None
        r = len(dims)
        s, e = attr(n, "start"), attr(n, "end")
        s = 0 if s is None else s
        e = r if e is None else e
        s = min(max(s + r if s < 0 else s, 0), r)
        e = min(max(e + r if e < 0 else e, 0), r)
        return list(dims[s:e]) if e > s else None
    if op == "Identity":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        return None if v is None else v[0]
    if op == "Cast":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        return None if v is None else v[0]
    if op in ("Add", "Sub", "Mul", "Div", "Mod"):
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        if v is None or len(v) != 2:
            return None
        a, b = v
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return None
            r = [_sa_sym_scalar(op, x, y) for x, y in zip(a, b)]
            return None if any(x is None for x in r) else r
        if isinstance(a, list) or isinstance(b, list):
            lst = a if isinstance(b, int) or isinstance(b, str) else b
            sc = b if lst is a else a
            if not isinstance(lst, list):
                return None
            r = [_sa_sym_scalar(op, x, sc) if lst is a
                 else _sa_sym_scalar(op, sc, x) for x in lst]
            return None if any(x is None for x in r) else r
        return _sa_sym_scalar(op, a, b)
    if op == "Neg":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        if v is None:
            return None
        a = v[0]
        if isinstance(a, list):
            return [-x if isinstance(x, int) else _SA_SYM for x in a]
        return -a if isinstance(a, int) else _SA_SYM
    if op == "Gather":
        if len(n.input) != 2:
            return None
        data = _sa_eval_sym(gr, prod, n.input[0], res, sym,
                            depth, memo)
        idx = _sa_concrete_list(gr, prod, n.input[1], res)
        axis = attr(n, "axis")
        axis = 0 if axis is None else int(axis)
        if not isinstance(data, list) or idx is None:
            return None
        if axis not in (0, -1):
            return None
        def pick(i):
            j = i + len(data) if i < 0 else i
            return data[j] if 0 <= j < len(data) else None
        if isinstance(idx, int):
            return pick(idx)
        r = [pick(i) for i in idx]
        return None if any(x is None for x in r) else r
    if op == "Concat":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        if v is None:
            return None
        axis = attr(n, "axis")
        if axis is None or int(axis) not in (0, -1):
            return None
        out = []
        for x in v:
            if not isinstance(x, list):
                return None
            out.extend(x)
        return out
    if op == "Unsqueeze":
        if not n.input:
            return None
        data = _sa_eval_sym(gr, prod, n.input[0], res, sym,
                            depth, memo)
        if data is None:
            return None
        axes = None
        if len(n.input) > 1 and n.input[1]:
            axes = _sa_concrete_list(gr, prod, n.input[1], res)
        if axes is None:
            a = attr(n, "axes")
            axes = None if a is None else [int(x) for x in a]
        if axes is None:
            return None
        if isinstance(axes, int):
            axes = [axes]
        # DATA semantics: in this evaluator a value is the
        # flattened element list of the tensor; Unsqueeze
        # changes only the shape, never the elements, so the
        # value list passes through unchanged. (The old code
        # inserted literal 1s, treating the value list as a
        # shape -- that corrupted every Reshape target routed
        # through an Unsqueeze, e.g. dsvt Reshape_5.)
        return list(data) if isinstance(data, list) else [data]
    if op == "Squeeze":
        if not n.input:
            return None
        data = _sa_eval_sym(gr, prod, n.input[0], res, sym,
                            depth, memo)
        if not isinstance(data, list):
            return None
        axes = None
        if len(n.input) > 1 and n.input[1]:
            axes = _sa_concrete_list(gr, prod, n.input[1], res)
        if axes is None and len(n.input) == 1:
            a = attr(n, "axes")
            axes = None if a is None else [int(x) for x in a]
        if axes is None:
            if len(n.input) == 1 and attr(n, "axes") is None:
                return [x for x in data
                        if not (isinstance(x, int) and x == 1)]
            return None
        if isinstance(axes, int):
            axes = [axes]
        ax = {a + len(data) if a < 0 else a for a in axes}
        if any(a < 0 or a >= len(data) for a in ax):
            return None
        if any(isinstance(data[a], str) for a in ax):
            return None
        if any(isinstance(data[a], int) and data[a] != 1 for a in ax):
            return None
        return [x for i, x in enumerate(data) if i not in ax]
    if op == "Slice":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        if v is None or not isinstance(v[0], list):
            return None
        if len(v) < 3 or not isinstance(v[1], list) \
                or not isinstance(v[2], list):
            return None
        if len(v[1]) != 1 or len(v[2]) != 1:
            return None
        st, en = v[1][0], v[2][0]
        if not isinstance(st, int) or not isinstance(en, int):
            return None
        if len(v) > 3 and v[3] is not None:
            if v[3] != [0]:
                return None
        if len(v) > 4 and v[4] is not None:
            if v[4] != [1]:
                return None
        return v[0][st:en]
    if op == "Reshape":
        if len(n.input) != 2:
            return None
        data = _sa_eval_sym(gr, prod, n.input[0], res, sym,
                            depth, memo)
        tgt = _sa_concrete_list(gr, prod, n.input[1], res)
        if not isinstance(data, list) or not isinstance(tgt, list):
            return None
        if any(t < -1 for t in tgt) or tgt.count(-1) > 1:
            return None
        prod_known = 1
        for t in tgt:
            if t > 0:
                prod_known *= t
        if -1 in tgt:
            if prod_known == 0 or len(data) % prod_known != 0:
                return None
        elif prod_known != len(data) and not (
                0 in tgt):
            return None
        return data
    if op == "Transpose":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        if v is None:
            return None
        perm = attr(n, "perm")
        if perm is not None and list(perm) != [0]:
            return None
        return v[0]
    if op == "Flatten":
        v = _sa_sym_inputs(gr, prod, n, res, sym, depth, memo)
        return None if v is None else v[0]
    return None



def _write_shape(tt, dims):
    tt.shape.Clear()
    for d in dims:
        nd = tt.shape.dim.add()
        if isinstance(d, bool):
            continue
        if isinstance(d, int):
            nd.dim_value = d
        elif isinstance(d, str) and d:
            nd.dim_param = d
        elif d is not None:
            nd.dim_param = str(d)


def infer_shapes(model, base_dir=None):
    """Return a copy of model with value_info written for every tensor whose
    shape the merged inference resolves (fully or partly)."""
    gr = ShapeGraph(model, base_dir)
    merged = _merged_shapes(gr)
    out = onnx.ModelProto()
    out.CopyFrom(model)
    g = out.graph
    declared = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
    keep = {}
    for v in list(g.value_info):
        keep[v.name] = v
    new_vi = []
    for name, dims in merged.items():
        if dims is None or name in gr.init:
            continue
        base = declared.get(name)
        et = onnx.TensorProto.UNDEFINED
        if base is not None and base.type.HasField("tensor_type"):
            et = base.type.tensor_type.elem_type
        if base is not None and name not in keep:
            # graph input/output: refine its declared shape in place
            _write_shape(base.type.tensor_type, dims)
        else:
            vi = onnx.ValueInfoProto()
            vi.name = name
            vi.type.tensor_type.elem_type = et
            _write_shape(vi.type.tensor_type, dims)
            new_vi.append(vi)
    del g.value_info[:]
    g.value_info.extend(new_vi)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    import os
    model = onnx.load(args.src)
    base = os.path.dirname(os.path.abspath(args.src))
    out = infer_shapes(model, base)
    n_vi = len(out.graph.value_info)
    n_static = 0
    for v in out.graph.value_info:
        dims = [d.dim_value if d.HasField("dim_value") else None
                for d in v.type.tensor_type.shape.dim]
        if dims and all(d is not None and d > 0 for d in dims):
            n_static += 1
    print("onnx_shape: wrote %d value_info entries (%d fully static)" % (n_vi, n_static))
    onnx.save(out, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
