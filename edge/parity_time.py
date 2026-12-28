"""PyTorch vs OpenVINO FP32 parity and latency for smolvla_base, 4 threads.

    python edge/parity_time.py <out_dir>/smolvla.xml 30                               (~4 min)
    python edge/parity_time.py <out_dir>/smolvla.xml 0 runs/edge_parity.json 2        parity only, 2 threads

Exit 1, before any timing, when an output differs by more than LIMIT, is NaN, is empty or has another shape.
"""
import json, sys, time
import numpy as np, torch, openvino as ov
LIMIT = 1e-4   # action units, the limit of cpp/bench.py
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
torch.set_num_threads(THREADS)
from physicalai.policies.smolvla.policy import SmolVLA
xml, N = sys.argv[1], int(sys.argv[2])
p = SmolVLA(pretrained_name_or_path="lerobot/smolvla_base", dtype="float32").eval()
torch.manual_seed(0)   # the sample input is random: without a seed every run compares other inputs
base = p._get_default_export_input_sample()
print("inputs:", {k: (tuple(v.shape), str(v.dtype)) for k, v in base.items()}, flush=True)
cm = ov.Core().compile_model(xml, "CPU", {"INFERENCE_NUM_THREADS": THREADS, "INFERENCE_PRECISION_HINT": "f32"})
print("ov inputs:", [i.get_any_name() for i in cm.inputs], "outputs:", [o.get_any_name() for o in cm.outputs], flush=True)
g = torch.Generator().manual_seed(0)
def variant(k):
    if k == 0: return base
    return {n: (v + 0.1 * torch.randn(v.shape, generator=g) if v.dtype == torch.float32 else v) for n, v in base.items()}
def run_t(x):
    with torch.no_grad():
        o = p.model(x)
    o = o[0] if isinstance(o, (tuple, list)) else (next(iter(o.values())) if isinstance(o, dict) else o)
    return o.float().numpy()
def run_o(x):
    return cm([v.numpy() for v in x.values()])[cm.outputs[0]]
a0, diffs, moved = run_t(base), [], []
for k in range(3):
    x = variant(k); a, b = run_t(x), run_o(x)
    if a.shape != b.shape or not a.size:
        sys.exit(f"parity FAILED: input {k}: shape {a.shape} vs {b.shape}")
    diffs.append(float(np.abs(a - b).max())); moved.append(float(np.abs(a - a0).max()))
    print(f"parity input {k}: shape {a.shape} vs {b.shape} max|torch-ov| {np.abs(a - b).max():.3e} torch min/mean/max {a.min():.3f}/{a.mean():.3f}/{a.max():.3f} frac|a|>=0.999 {(np.abs(a)>=0.999).mean():.2f} max|a(k)-a(0)| {np.abs(a-a0).max():.3e} repeat-torch {np.abs(a - run_t(x)).max():.1e}", flush=True)
if not all(d <= LIMIT for d in diffs):   # a NaN fails too
    sys.exit(f"parity FAILED: max |torch - ov| {diffs}, limit {LIMIT}")
print(f"parity ok: max |torch - ov| {max(diffs):.1e} (limit {LIMIT})", flush=True)
if len(sys.argv) > 3:
    with open(sys.argv[3], "w") as fh:
        json.dump({"checkpoint": "lerobot/smolvla_base", "chunk": list(a0.shape), "threads": THREADS, "torch": torch.__version__,
                   "openvino": ov.__version__, "max_abs_diff": diffs, "max_change_from_input_0": moved, "limit": LIMIT}, fh, indent=1)
for name, f in (("torch", run_t), ("openvino", run_o)) if N else ():
    for _ in range(3): f(base)
    ts = []
    for _ in range(N):
        t0 = time.perf_counter(); f(base); ts.append(time.perf_counter() - t0)
    print(f"{name} {THREADS} threads n {N}: p50 {np.percentile(ts,50)*1e3:.0f} ms p99 {np.percentile(ts,99)*1e3:.0f} ms", flush=True)
