"""Fast standalone checkpoint -> TorchScript / ONNX exporter (no Isaac Sim boot, ~23-200x faster than play.py).

Examples:
    python scripts/rsl_rl/export_fast.py model_2001.pt out_dir --exact-symmetry --onnx policy.onnx
    python scripts/rsl_rl/export_fast.py model_2001.pt out_dir --jit policy.pt --onnx policy.onnx --verify-ort
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (_PROJECT_ROOT / "source", _PROJECT_ROOT / "source" / "rsl_rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from thunder_lab3.tasks.handstand.config import (  # noqa: E402
    HANDSTAND_ACTION_PERM_16,
    HANDSTAND_FRAME_PERM_54,
    HANDSTAND_FRAME_SIGN_54,
)
from thunder_lab3.training.exporter import export_checkpoint_fast  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to RSL-RL MoE-CTS model_*.pt checkpoint")
    parser.add_argument("out_dir", type=Path, help="Output directory for exported policy files")
    parser.add_argument("--jit", default="policy.pt", help="Output TorchScript filename (default: policy.pt)")
    parser.add_argument("--onnx", default="policy.onnx", help="Output ONNX filename (pass '' to skip ONNX)")
    parser.add_argument(
        "--exact-symmetry",
        action="store_true",
        help="Bake exact sagittal equivariance 0.5*(pi(x) + M*pi(M*x)) into exported JIT and ONNX graphs (54-D handstand)",
    )
    parser.add_argument(
        "--verify-ort",
        action="store_true",
        help="Verify exported ONNX against TorchScript with onnxruntime (parity, exact symmetry, 1-thread CPU latency)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    onnx_name = args.onnx or None
    outputs = export_checkpoint_fast(
        args.checkpoint,
        args.out_dir,
        jit_filename=args.jit,
        onnx_filename=onnx_name,
        exact_symmetry=args.exact_symmetry,
    )
    dt = time.perf_counter() - t0
    jit_path = outputs["jit"]
    print(f"[OK] Exported in {dt:.3f}s -> JIT: {jit_path} ({jit_path.stat().st_size // 1024} KB)")
    if "onnx" in outputs:
        onnx_path = outputs["onnx"]
        sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        print(f"[OK] ONNX: {onnx_path} ({onnx_path.stat().st_size // 1024} KB) | sha256={sha}")

    if args.verify_ort and "onnx" in outputs:
        import onnxruntime as ort

        torch.set_num_threads(1)
        pol = torch.jit.load(str(jit_path), map_location="cpu").eval()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(outputs["onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
        obs_dim = sess.get_inputs()[0].shape[-1]
        in_name = sess.get_inputs()[0].name

        rng = np.random.default_rng(42)
        x = rng.standard_normal((1, obs_dim)).astype(np.float32)
        with torch.no_grad():
            y_jit = pol(torch.from_numpy(x)).numpy()
        y_ort = sess.run(None, {in_name: x})[0]
        parity = float(np.max(np.abs(y_jit - y_ort)))

        msg = f"[VERIFY] ORT vs JIT max_abs_diff={parity:.2e}"
        if args.exact_symmetry and obs_dim == 540:
            perm54 = np.asarray(HANDSTAND_FRAME_PERM_54, dtype=np.int64)
            sign54 = np.asarray(HANDSTAND_FRAME_SIGN_54, dtype=np.float32)
            perm16 = np.asarray(HANDSTAND_ACTION_PERM_16, dtype=np.int64)
            x_mir = (x.reshape(1, 10, 54)[:, :, perm54] * sign54).reshape(1, 540)
            y_mir = sess.run(None, {in_name: x_mir})[0]
            sym_err = float(np.max(np.abs(y_mir - (-y_ort[:, perm16]))))
            msg += f" | exact_sym_err={sym_err:.2e}"
            if sym_err >= 1e-5:
                raise RuntimeError(f"Exact symmetry verification failed: {sym_err}")

        for _ in range(20):
            sess.run(None, {in_name: x})
        t_bench = time.perf_counter()
        for _ in range(500):
            sess.run(None, {in_name: x})
        latency_ms = (time.perf_counter() - t_bench) * 2.0
        print(f"{msg} | 1-thread CPU latency={latency_ms:.3f} ms/step")
        if parity >= 1e-4:
            raise RuntimeError(f"ORT vs JIT parity failed: {parity}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
