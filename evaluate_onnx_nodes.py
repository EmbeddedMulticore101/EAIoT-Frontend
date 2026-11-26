"""ONNX-node-level evaluation: ONNX Runtime vs onnx2c-generated C, with
PyTorch as the final reference (and as a per-module reference wherever a
PyTorch module output can be matched to an ONNX tensor).

Why this exists
---------------
evaluate_layers.py is MODULE-based: it replays a model's top-level
children in order. That only works when forward() is a plain chain of
those children. Models with residual branches, concatenations,
functional ops (x.view, F.relu, torch.cat, ...), wrappers or tuple
outputs (YOLO, CIFAR CNN, ...) fall back to comparing only the final
output.

This tool is ONNX-GRAPH-based. It does not care how the PyTorch model is
structured:

  1. EXPORT   the model once (legacy exporter, opset 14, onnxsim) to a
              single-output ONNX graph.
  2. ENUMERATE every float node-output tensor in the graph (shapes from
              ONNX shape inference).
  3. REFERENCE run ONE diagnostic copy of the graph in ONNX Runtime in
              which every selected tensor is a graph output. These are
              the per-node reference values.
  4. TORCH    (a) final output: torch vs ONNX Runtime.
              (b) per node, where meaningful: forward hooks capture the
              output of every leaf module (every CALL of a module that
              is reused, labelled name#0, name#1, ...); an ONNX tensor
              with the same shape and (within 1e-4) the same values is
              labelled with that module and the exact difference shown.
  5. C        for each selected tensor, EXTRACT the sub-graph that
              computes it (onnx.utils.extract_model), run onnx2c, build
              a tiny gcc harness, execute it on the same input bytes and
              diff against the ONNX Runtime value.
  6. WEIGHTS  each float initializer of the last extracted graph is
              compared with the const array baked into the generated C.
              This is ONNX vs C, so fused Conv+BatchNorm weights are
              compared in their FUSED form (no false alarms).

The first node whose C output diverges from ONNX Runtime is reported as
the "first divergence": everything after it is downstream of the fault.

Non-finite values: tensors may legitimately contain -inf (e.g. a causal
attention mask added to the scores). Equal infinities (and matching NaNs)
count as agreement; the tolerance scale uses finite values only.

Handles: residual branches, Concat, functional ops, fused Conv+BN,
wrapper modules, tuple outputs (--output-index), unused extra outputs,
integer token inputs, and tensors that have no PyTorch module at all.

Outputs (under --output-dir, default build/)
--------------------------------------------
<stem>_nodes.onnx                 the exported single-output graph
<stem>_nodes_input.bin            input bytes used by every C harness
eval_nodes/report.csv             one row per node tensor
eval_nodes/values/*.npy           ORT and C arrays of compiled nodes
eval_nodes/c/                     per-node .onnx, .c, harness, binaries

Flags
-----
--list-nodes     export, print the node table and exit
--evaluate-c     also run the C phase (onnx2c + gcc) and weight check
--ops A,B        only nodes whose op_type is in the list (e.g. Conv,Gemm)
--nodes a,b      only nodes whose node name or output tensor name matches
--max-c-nodes N  C phase compiles at most N nodes, evenly spaced and
                 always including the last one (default 40; 0 = all)
--output-index K if the model returns a tuple/list, export element K
--verbose        entry signatures and the full weight table
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import os
import re
import shutil
import subprocess

import numpy as np
import torch
import torch.nn as nn

# Ops whose outputs are shape plumbing / constants, not activations.
_SKIP_OPS = {"Constant", "ConstantOfShape", "Shape", "Size"}
_ONNX_FLOAT = 1  # TensorProto.FLOAT

# ---------------------------------------------------------- plumbing


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call_supported(function, **candidate_kwargs):
    signature = inspect.signature(function)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return function(**candidate_kwargs)
    supported = {k: v for k, v in candidate_kwargs.items() if k in signature.parameters}
    return function(**supported)


def _first_input_batch(loader) -> torch.Tensor:
    batch = next(iter(loader))
    inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
    if isinstance(inputs, dict):
        for key in ("input", "inputs", "x", "data"):
            if key in inputs:
                inputs = inputs[key]
                break
    if not isinstance(inputs, torch.Tensor):
        inputs = torch.as_tensor(inputs)
    return inputs[:1].detach().cpu()


def _resolve_checkpoint(args, stem: str) -> str:
    wp = getattr(args, "weights_path", None)
    skip = {"", "none", "auto", "true", "yes", "1", "false", "no", "0"}
    if wp is not None and str(wp).strip().lower() not in skip:
        p = str(wp)
        if not p.endswith(".pt"):
            p = f"{p}.pt"
        if not os.path.isabs(p) and os.path.dirname(p) == "":
            p = os.path.join(getattr(args, "output_dir", "build"), p)
        return p
    return os.path.join(getattr(args, "output_dir", "build"), f"{stem}.pt")


def _get_eval_input(args, model_module) -> torch.Tensor:
    dataset_file = getattr(args, "dataset_file", None)
    if dataset_file:
        ds = load_module(dataset_file, "evaluate_nodes_dataset")
        _train, test_loader = _call_supported(
            ds.get_dataloaders,
            train_batch_size=1,
            test_batch_size=1,
            seq_len=getattr(args, "seq_len", 12),
        )
        return _first_input_batch(test_loader)
    torch.manual_seed(getattr(args, "seed", 0))
    seq_len = getattr(args, "seq_len", 12)
    if hasattr(model_module, "get_dummy_input"):
        return _call_supported(model_module.get_dummy_input, seq_len=seq_len, batch_size=1)
    return torch.randint(0, 256, (1, seq_len), dtype=torch.long)


# ---------------------------------------------------------- export


def _simplify(path: str) -> None:
    """Constant-fold dynamic shape computations via onnxsim (onnx2c only
    compiles const-bounded Slices). Also removes dead nodes such as an
    unused Softmax output."""
    try:
        import onnx
        import onnxsim
    except ImportError:
        print(f"[warn] onnxsim not installed; {path} left unsimplified")
        return
    model, ok = onnxsim.simplify(path)
    if ok:
        onnx.save(model, path)
        print(f"[sim] {os.path.basename(path)} simplified (shape ops folded)")
    else:
        print(f"[warn] onnxsim check failed for {path}; left unsimplified")


def _export_graph(wrapper: nn.Module, x: torch.Tensor, path: str,
                  input_names: list[str], output_names: list[str],
                  opset: int = 14) -> None:
    wrapper.eval()
    try:
        torch.onnx.export(
            wrapper, x, path,
            input_names=input_names, output_names=output_names,
            opset_version=opset, dynamo=False,
        )
    except TypeError:  # older torch without the dynamo kwarg
        torch.onnx.export(
            wrapper, x, path,
            input_names=input_names, output_names=output_names,
            opset_version=opset,
        )
    _simplify(path)


class _SingleOutput(nn.Module):
    """Expose exactly one tensor of the model's output. Tuple/list
    outputs (e.g. ultralytics (probs, logits)) are indexed."""

    def __init__(self, model: nn.Module, index: int = 0):
        super().__init__()
        self.model = model
        self.index = index

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[self.index]
        return out


# ------------------------------------------------- numeric helpers


def _max_abs_diff(a, b) -> float:
    """max|a-b| that treats equal infinities and matching NaNs as
    agreement (inf - inf would otherwise give NaN). A NaN/inf mismatch
    counts as an infinite difference."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0:
        return 0.0
    equal = (a == b) | (np.isnan(a) & np.isnan(b))
    d = np.where(equal, 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max())


def _finite_absmax(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    f = np.abs(a[np.isfinite(a)])
    return float(f.max()) if f.size else 0.0


# ------------------------------------------------- graph enumeration


def _vinfo_shape(v) -> list[int] | None:
    if v is None or not v.type.HasField("tensor_type"):
        return None
    tt = v.type.tensor_type
    if not tt.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else -1 for d in tt.shape.dim]


def _vinfo_elem(v) -> int | None:
    if v is None or not v.type.HasField("tensor_type"):
        return None
    return v.type.tensor_type.elem_type or None


def _collect_nodes(proto, vinfo: dict, ops: set[str] | None,
                   names: set[str] | None) -> list[dict]:
    """One entry per float node-output tensor, in topological order."""
    rows = []
    for node_idx, node in enumerate(proto.graph.node):
        if node.op_type in _SKIP_OPS:
            continue
        for out in node.output:
            if not out:
                continue
            v = vinfo.get(out)
            elem = _vinfo_elem(v)
            if elem is not None and elem != _ONNX_FLOAT:
                continue  # int64 / bool plumbing
            if ops and node.op_type not in ops:
                continue
            if names and node.name not in names and out not in names:
                continue
            rows.append({
                "idx": len(rows), "node_idx": node_idx, "op": node.op_type,
                "node": node.name, "tensor": out, "shape": _vinfo_shape(v),
                "module": "", "d_to": None, "d_oc": None, "status": "-",
                "error": "",
            })
    return rows


def _run_all_tensors(proto, vinfo: dict, tensors: list[str], x: torch.Tensor,
                     input_name: str) -> dict[str, np.ndarray]:
    """Run ONE ONNX Runtime session in which every requested tensor is a
    graph output. Graph optimisation is disabled so ORT cannot fuse
    intermediate tensors away."""
    import onnx
    import onnxruntime as ort

    m = onnx.ModelProto()
    m.CopyFrom(proto)
    existing = {o.name for o in m.graph.output}
    for t in tensors:
        if t in existing:
            continue
        if t in vinfo:
            m.graph.output.append(vinfo[t])
        else:
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
        existing.add(t)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    vals = sess.run(None, {input_name: x.numpy()})
    return dict(zip(out_names, vals))


def _torch_module_outputs(model: nn.Module, x: torch.Tensor) -> dict[str, list[np.ndarray]]:
    """Output of every CALL of every leaf module for one forward pass.
    A module reused several times (e.g. one nn.ReLU used after each
    layer) yields one entry per call."""
    caps: dict[str, list[np.ndarray]] = {}
    hooks = []

    def make_hook(name: str):
        def hook(_m, _i, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                # clone: an in-place ReLU would otherwise overwrite it
                caps.setdefault(name, []).append(t.detach().clone().cpu().numpy())
        return hook

    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return caps


def _match_modules(caps: dict[str, list[np.ndarray]],
                   ort_vals: dict[str, np.ndarray]) -> dict[str, tuple[str, np.ndarray]]:
    """ONNX tensor name -> (module label, torch array) where a leaf-module
    call has the same shape and values (within 1e-4). Reused modules are
    labelled name#call. Tensors of fused / functional / plumbing nodes
    stay unlabelled."""
    matches: dict[str, tuple[str, np.ndarray]] = {}
    for mname, outs in caps.items():
        for k, t in enumerate(outs):
            label = f"{mname}#{k}" if len(outs) > 1 else mname
            for tname, arr in ort_vals.items():
                if tname in matches or arr.shape != t.shape:
                    continue
                if np.allclose(arr, t, atol=1e-4, rtol=1e-4):
                    matches[tname] = (label, t)
                    break
    return matches


# --------------------------------------------------- C toolchain


def _run_onnx2c(onnx_path: str, c_path: str, executable: str) -> None:
    proc = subprocess.run([executable, "-f", "entry", onnx_path],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"onnx2c failed on {onnx_path} (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
    if not proc.stdout.strip():
        raise RuntimeError(f"onnx2c wrote no C code to stdout for {onnx_path}")
    os.makedirs(os.path.dirname(c_path) or ".", exist_ok=True)
    with open(c_path, "w") as f:
        f.write(proc.stdout)


def _parse_entry(c_path: str, func: str = "entry"):
    with open(c_path) as fh:
        src = fh.read()
    pattern = re.compile(
        r"^[ \t]*(?:static[ \t]+)?(\w+)[ \t]+" + re.escape(func) + r"[ \t]*\(([^)]*)\)",
        re.M,
    )
    for m in pattern.finditer(src):
        ret = m.group(1)
        if ret not in ("void", "int"):
            continue
        tail = src[m.end(): m.end() + 8].lstrip()
        if not tail.startswith("{"):
            continue
        params_str = m.group(2).strip()
        params = []
        if params_str and params_str != "void":
            for p in (s.strip() for s in params_str.split(",")):
                pm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[\s*\d+\s*\])*)\s*$", p)
                if not pm:
                    raise RuntimeError(f"Cannot parse entry parameter '{p}' in {c_path}")
                dims = [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", pm.group(2) or "")]
                base = "int64_t" if "int64" in p else "float"
                params.append({"decl": p, "name": pm.group(1), "base": base, "dims": dims})
        return ret, params_str, params
    raise RuntimeError(f"Could not locate entry function '{func}' in {c_path}")


def _param_total(prm, fallback: int) -> int:
    return int(np.prod(prm["dims"])) if prm["dims"] else fallback


def _pick_output_index(params, out_count: int) -> int:
    """params = [input, output, (extras...)]; pick the non-input
    parameter whose element count matches the reference."""
    for i in range(1, len(params)):
        if _param_total(params[i], -1) == out_count:
            return i
    return 1


_EXTRA_PTR_ELEMS = 1 << 20


def _gen_harness(path: str, ret: str, params_str: str, params,
                 in_count: int, out_count: int) -> int:
    out_idx = _pick_output_index(params, out_count)
    decls, call_args = [], []
    for i, prm in enumerate(params):
        if prm["dims"]:
            dims_txt = "".join(f"[{d}]" for d in prm["dims"])
            decls.append(f'static {prm["base"]} {prm["name"]}{dims_txt};')
        else:
            count = in_count if i == 0 else (out_count if i == out_idx else _EXTRA_PTR_ELEMS)
            decls.append(f'static {prm["base"]} {prm["name"]}[{count}];')
        call_args.append(prm["name"])

    inprm, outprm = params[0], params[out_idx]
    in_total = _param_total(inprm, in_count)
    out_total = _param_total(outprm, out_count)
    decl_block = "\n".join(decls)
    call_block = ", ".join(call_args)

    code = f"""/* Auto-generated evaluation harness (evaluate_onnx_nodes.py) */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

{ret} entry({params_str});

{decl_block}

int main(int argc, char **argv) {{
    if (argc < 2) {{ fprintf(stderr, "usage: %s input.bin\\n", argv[0]); return 2; }}
    FILE *f = fopen(argv[1], "rb");
    if (!f) {{ perror("open input"); return 2; }}
    size_t n = fread({inprm["name"]}, sizeof({inprm["base"]}), {in_total}, f);
    fclose(f);
    if (n != {in_total}) {{ fprintf(stderr, "short read: %zu of {in_total}\\n", n); return 2; }}
    entry({call_block});
    for (int i = 0; i < {out_total}; i++)
        printf("%.9g\\n", (double)(({outprm["base"]} *){outprm["name"]})[i]);
    return 0;
}}
"""
    with open(path, "w") as f:
        f.write(code)
    return out_total


def _compile_and_run(cc: str, c_path: str, harness_path: str,
                     bin_path: str, exe_path: str) -> np.ndarray:
    proc = subprocess.run([cc, "-O1", c_path, harness_path, "-lm", "-o", exe_path],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"gcc failed:\n{proc.stderr[-1500:]}")
    run = subprocess.run([exe_path, bin_path], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"harness failed (rc={run.returncode}):\n{run.stderr[-1500:]}")
    values = [float(line) for line in run.stdout.split() if line.strip()]
    if not values:
        raise RuntimeError("harness produced no output values")
    return np.array(values, dtype=np.float64)


# ------------------------------------------- initializer vs C arrays

_C_TYPES = ("float", "double", "int64_t", "uint64_t", "int32_t",
            "uint32_t", "int16_t", "uint16_t", "int8_t", "uint8_t")


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _parse_c_arrays(c_path: str) -> dict:
    """Parse initialized global arrays from generated C. Nested {...}
    rows are handled by tracking brace depth, then flattened row-major."""
    with open(c_path) as fh:
        src = fh.read()
    decl_pattern = re.compile(
        r"(?:static\s+)?(?:const\s+)?(" + "|".join(_C_TYPES) + r")\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[\s*\d+\s*\])*)\s*=\s*"
    )
    arrays = {}
    for m in decl_pattern.finditer(src):
        base, name, dims_str = m.group(1), m.group(2), m.group(3)
        start = m.end()
        brace_start = src.find("{", start)
        if brace_start == -1 or src[start:brace_start].strip():
            continue
        depth, end = 0, None
        for i in range(brace_start, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        body = src[brace_start + 1:end]
        dims = [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", dims_str)]
        body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
        body = re.sub(r"//[^\n]*", " ", body)
        body = body.replace("{", " ").replace("}", " ")
        tokens = [t.strip() for t in body.split(",") if t.strip()]
        try:
            values = np.array([float(t.rstrip("fFlL")) for t in tokens], dtype=np.float64)
        except ValueError:
            continue
        if values.size:
            arrays[name] = (base, dims, values)
    return arrays


def _compare_initializers(onnx_path: str, c_path: str, verbose: bool) -> int:
    """ONNX float initializers vs const arrays baked into the C.
    FAIL only when the array with the exact expected name exists and
    differs; unmatched initializers (inlined / renamed / folded by
    onnx2c) are informational."""
    import onnx
    from onnx import numpy_helper

    proto = onnx.load(onnx_path)
    c_arrays = _parse_c_arrays(c_path)
    inits = [(i.name, numpy_helper.to_array(i)) for i in proto.graph.initializer]
    inits = [(n, a) for n, a in inits if a.dtype.kind == "f" and a.size >= 2]

    print(f"\nWeight comparison (ONNX initializers vs C arrays; "
          f"{len(inits)} float initializers, {len(c_arrays)} C arrays, "
          f"graph {os.path.basename(onnx_path)}):")
    failures, passed, unmatched = 0, 0, 0
    for name, arr in inits:
        flat = arr.astype(np.float64).ravel()
        flat_t = arr.astype(np.float64).T.ravel() if arr.ndim == 2 else None
        cname = "tensor_" + _sanitize(name)
        if cname in c_arrays and c_arrays[cname][2].size == flat.size:
            vals = c_arrays[cname][2]
            diff = _max_abs_diff(vals, flat)
            transposed = False
            if flat_t is not None:
                dt = _max_abs_diff(vals, flat_t)
                if dt < diff:
                    diff, transposed = dt, True
            if diff < 1e-5:
                status = "PASS" + (" (transposed)" if transposed else "")
                passed += 1
            else:
                status = f"FAIL (diff {diff:.2e})"
                failures += 1
        else:
            status = "not found by name (inlined/renamed/folded by onnx2c)"
            unmatched += 1
        if verbose or status.startswith("FAIL"):
            print(f"  {name[:56]:<56} {str(arr.shape):<18} {status}")
    print(f"  weights: {passed} PASS, {failures} FAIL, {unmatched} not found (informational)")
    return failures


# --------------------------------------------------- reporting


def _classify(diff: float, scale: float) -> str:
    """Tolerance scales with the tensor magnitude (min scale 1)."""
    s = max(1.0, scale)
    if diff <= 1e-4 * s:
        return "PASS"
    if diff <= 1e-2 * s:
        return "PASS (loose)"
    return "FAIL"


_RANK = {"-": 0, "PASS": 1, "PASS (loose)": 2, "FAIL": 3, "ERROR": 4}


def _worse(a: str, b: str) -> str:
    return a if _RANK.get(a, 0) >= _RANK.get(b, 0) else b


def _fmt(d) -> str:
    return "-" if d is None else f"{d:.2e}"


def _print_table(rows: list[dict]) -> None:
    print(f"{'#':>4} {'op':<18} {'tensor':<28} {'shape':<18} {'torch module':<24} "
          f"{'|T-O|':>9} {'|O-C|':>9}  status")
    print("-" * 128)
    for r in rows:
        shape = "?" if r["shape"] is None else str(tuple(r["shape"]))
        print(f"{r['idx']:>4} {r['op']:<18} {r['tensor'][-28:]:<28} {shape[:18]:<18} "
              f"{r['module'][-24:]:<24} {_fmt(r['d_to']):>9} {_fmt(r['d_oc']):>9}  {r['status']}")
    print("-" * 128)


def _select_for_c(rows: list[dict], max_nodes: int) -> list[dict]:
    if max_nodes <= 0 or len(rows) <= max_nodes:
        return list(rows)
    if max_nodes == 1:
        return [rows[-1]]
    picks = sorted({round(i * (len(rows) - 1) / (max_nodes - 1)) for i in range(max_nodes)})
    return [rows[i] for i in picks]


# --------------------------------------------------- main flow


def evaluate(args) -> int:
    import onnx
    import onnx.shape_inference
    import onnx.utils

    model_file = getattr(args, "model_file", None)
    if not model_file:
        raise SystemExit("--model-file is required.")
    stem = os.path.splitext(os.path.basename(model_file))[0]
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    nodes_dir = os.path.join(output_dir, "eval_nodes")
    vdir = os.path.join(nodes_dir, "values")
    cdir = os.path.join(nodes_dir, "c")
    for d in (vdir, cdir):
        os.makedirs(d, exist_ok=True)

    mod = load_module(model_file, "evaluate_nodes_model")
    model = _call_supported(mod.get_model, seq_len=args.seq_len)
    model.eval()

    ckpt = _resolve_checkpoint(args, stem)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        print(f"Loaded weights from {ckpt}")
    elif args.list_nodes:
        print(f"[note] checkpoint {ckpt} not found; listing nodes with initial weights")
    else:
        raise SystemExit(f"Checkpoint not found: {ckpt} (train first or pass --checkpoint)")

    x = _get_eval_input(args, mod)
    try:
        with torch.no_grad():
            model(x)
    except Exception:  # noqa: BLE001
        if x.dtype != torch.int64:
            x = x.long()
            with torch.no_grad():
                model(x)
            print("[note] eval input converted to int64")
        else:
            raise
    if x.dim() == 1:
        x = x.view(1, -1)
    print(f"Eval input: shape {tuple(x.shape)} dtype {x.dtype}")

    wrapper = _SingleOutput(model, args.output_index)
    with torch.no_grad():
        torch_final = wrapper(x).detach().cpu().numpy()

    onnx_path = os.path.join(output_dir, f"{stem}_nodes.onnx")
    _export_graph(wrapper, x, onnx_path, ["input"], ["output"])
    proto = onnx.load(onnx_path)
    inferred = onnx.shape_inference.infer_shapes(proto)
    vinfo = {v.name: v for v in list(inferred.graph.value_info)
             + list(inferred.graph.output) + list(inferred.graph.input)}
    init_names = {i.name for i in proto.graph.initializer}
    graph_inputs = [i.name for i in proto.graph.input if i.name not in init_names]
    if len(graph_inputs) != 1:
        print(f"[warn] expected 1 graph input, found {graph_inputs}; using the first")
    input_name = graph_inputs[0]
    final_tensor = proto.graph.output[0].name

    ops = {s.strip() for s in args.ops.split(",") if s.strip()} if args.ops else None
    names = {s.strip() for s in args.nodes.split(",") if s.strip()} if args.nodes else None
    rows = _collect_nodes(proto, vinfo, ops, names)
    op_hist: dict[str, int] = {}
    for n in proto.graph.node:
        op_hist[n.op_type] = op_hist.get(n.op_type, 0) + 1
    print(f"Graph: {len(proto.graph.node)} nodes, {len(rows)} selected float tensors. "
          "Ops: " + ", ".join(f"{k}x{v}" for k, v in sorted(op_hist.items())))
    if not rows:
        raise SystemExit("No nodes selected (check --ops / --nodes).")

    if args.list_nodes:
        _print_table(rows)
        return 0

    # ---- ONNX Runtime reference for every selected tensor ----
    tensors = [r["tensor"] for r in rows]
    if final_tensor not in tensors:
        tensors.append(final_tensor)
    ort_vals = _run_all_tensors(proto, vinfo, tensors, x, input_name)

    failures = 0
    ort_final = ort_vals[final_tensor]
    if ort_final.shape != torch_final.shape:
        print(f"[FAIL] final output shape torch {torch_final.shape} vs ONNX {ort_final.shape}")
        failures += 1
    else:
        d = _max_abs_diff(ort_final, torch_final)
        st = _classify(d, _finite_absmax(torch_final))
        print(f"Final output, torch vs ONNX Runtime: max|diff| = {d:.3e}  {st}")
        if st == "FAIL":
            failures += 1

    # ---- per-node torch reference where a module output matches ----
    caps = _torch_module_outputs(model, x)
    matches = _match_modules(caps, ort_vals)
    print(f"Matched {len(matches)} ONNX tensors to PyTorch leaf-module outputs; "
          "unlabelled tensors belong to fused, functional or plumbing nodes.")
    for r in rows:
        hit = matches.get(r["tensor"])
        if not hit:
            continue
        label, tarr = hit
        ref = ort_vals[r["tensor"]]
        r["module"] = label
        r["d_to"] = _max_abs_diff(tarr, ref)
        r["status"] = _classify(r["d_to"], _finite_absmax(ref))

    # ---- C phase ----
    compiled: list[dict] = []
    last_c = (None, None)
    if args.evaluate_c:
        onnx2c_exe = args.onnx2c_executable
        cc = shutil.which("gcc") or shutil.which("cc") or "cc"
        bin_path = os.path.join(output_dir, f"{stem}_nodes_input.bin")
        x.numpy().tofile(bin_path)
        in_count = int(np.prod(x.shape))
        chosen = _select_for_c(rows, args.max_c_nodes)
        print(f"\nC phase: onnx2c='{onnx2c_exe}' compiler='{cc}' "
              f"nodes={len(chosen)} of {len(rows)}")
        for r in chosen:
            tag = f"n{r['idx']:04d}"
            ref = ort_vals[r["tensor"]]
            out_count = int(ref.size)
            try:
                gpath = os.path.join(cdir, f"{stem}_{tag}.onnx")
                try:
                    onnx.utils.extract_model(onnx_path, gpath, [input_name],
                                             [r["tensor"]], check_model=False)
                except TypeError:  # older onnx without check_model kwarg
                    onnx.utils.extract_model(onnx_path, gpath, [input_name], [r["tensor"]])
                cpath = os.path.join(cdir, f"{stem}_{tag}.c")
                _run_onnx2c(gpath, cpath, onnx2c_exe)
                last_c = (gpath, cpath)
                ret, params_str, params = _parse_entry(cpath)
                if len(params) < 2:
                    raise RuntimeError(f"expected >= 2 entry parameters, got "
                                       f"{len(params)}: entry({params_str})")
                if args.verbose:
                    print(f"  [{tag}] {r['op']} -> {r['tensor']}: {ret} entry({params_str})")
                hpath = os.path.join(cdir, f"{stem}_{tag}_harness.c")
                total = _gen_harness(hpath, ret, params_str, params, in_count, out_count)
                if total != out_count:
                    raise RuntimeError(f"entry output has {total} elements, "
                                       f"reference has {out_count}")
                exe = os.path.join(cdir, f"{stem}_{tag}_run")
                got = _compile_and_run(cc, cpath, hpath, bin_path, exe).reshape(ref.shape)
                d = _max_abs_diff(got, ref)
                r["d_oc"] = d
                r["status"] = _worse(r["status"], _classify(d, _finite_absmax(ref)))
                np.save(os.path.join(vdir, f"{tag}_ort.npy"), ref)
                np.save(os.path.join(vdir, f"{tag}_c.npy"), got)
            except Exception as exc:  # noqa: BLE001 - keep going per node
                r["status"] = "ERROR"
                r["error"] = str(exc)
            compiled.append(r)

    # ---- report ----
    print()
    _print_table(rows)
    for r in rows:
        if r["error"]:
            print(f"ERROR at #{r['idx']} {r['op']} ({r['tensor']}): {r['error']}")

    if args.evaluate_c:
        bad = [r for r in compiled if r["status"] in ("FAIL", "ERROR")]
        failures += len(bad)
        if bad:
            f0 = bad[0]
            print(f"\nFIRST DIVERGENCE (C vs ONNX Runtime): node #{f0['idx']} "
                  f"{f0['op']} -> {f0['tensor']}"
                  + (f"  [torch module {f0['module']}]" if f0["module"] else ""))
            print("Every later node is downstream of this one; compile the "
                  "neighbouring nodes (--nodes / --max-c-nodes 0) to isolate it.")
        else:
            print(f"\nC vs ONNX Runtime: all {len(compiled)} compiled nodes agree.")
        if last_c[0] is not None:
            failures += _compare_initializers(last_c[0], last_c[1], args.verbose)
    else:
        failures += sum(1 for r in rows if r["status"] == "FAIL")

    csv_path = os.path.join(nodes_dir, "report.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "op", "node", "tensor", "shape", "torch_module",
                    "diff_torch_onnx", "diff_onnx_c", "status"])
        for r in rows:
            w.writerow([r["idx"], r["op"], r["node"], r["tensor"], r["shape"],
                        r["module"], r["d_to"], r["d_oc"], r["status"]])
    print(f"\nReport: {csv_path}")
    print(f"TOTAL: {failures} failing check(s)")
    return 0 if failures == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser(
        description="ONNX-node-level evaluation: ONNX Runtime vs C, torch as final reference.")
    ap.add_argument("--model-file", default="tinyllama.py")
    ap.add_argument("--checkpoint", default=None,
                    help="Defaults to <output-dir>/<model-stem>.pt")
    ap.add_argument("--dataset-file", default=None)
    ap.add_argument("--seq-len", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="build")
    ap.add_argument("--output-index", type=int, default=0,
                    help="Which element to export if the model returns a tuple/list.")
    ap.add_argument("--list-nodes", action="store_true",
                    help="Export, print the node table and exit.")
    ap.add_argument("--evaluate-c", action="store_true",
                    help="Run the C phase (onnx2c + gcc) and the weight check.")
    ap.add_argument("--ops", default=None, help="Comma-separated op_types to include.")
    ap.add_argument("--nodes", default=None,
                    help="Comma-separated node names or tensor names to include.")
    ap.add_argument("--max-c-nodes", type=int, default=40,
                    help="Max nodes compiled in C (evenly spaced, last always "
                         "included). 0 = all.")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--onnx2c-executable", default="./onnx2c/build/onnx2c")
    args = ap.parse_args()
    if args.checkpoint:
        args.weights_path = args.checkpoint
    raise SystemExit(evaluate(args))


if __name__ == "__main__":
    main()