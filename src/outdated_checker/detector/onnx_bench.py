"""Compare PyTorch vs ONNX fp32 vs ONNX int8: agreement, startup time and per-file latency.

    uv run --extra ml --extra onnx python -m outdated_checker.detector.onnx_bench \
        --torch-dir outputs/codebert --onnx-dir outputs/codebert-onnx

Files are the hand-written hard cases plus the sample fixture (each one is "a file" as the
extension would send it). Startup is timed in a fresh process (imports + model load), because
that is what each `checker.py` call pays today.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..config import PROJECT_ROOT
from .hard_cases import HARD_CASES, unpack

_STARTUP = {
    "torch": "from outdated_checker.detector.codebert import CodeBertDetector as D; "
    "d = D({dir!r}); d.predict('import pandas as pd\\ndf.append(x)')",
    "onnx-fp32": "from outdated_checker.detector.onnx_detector import OnnxCodeBertDetector as D; "
    "d = D({dir!r}, quantized=False); d.predict('import pandas as pd\\ndf.append(x)')",
    "onnx-int8": "from outdated_checker.detector.onnx_detector import OnnxCodeBertDetector as D; "
    "d = D({dir!r}); d.predict('import pandas as pd\\ndf.append(x)')",
}


def files() -> list[str]:
    out = [unpack(c)[0] for c in HARD_CASES]
    out.append((PROJECT_ROOT / "tests" / "fixtures" / "sample_old.py").read_text())
    return out


def startup_seconds(kind: str, model_dir: Path, runs: int) -> float:
    code = _STARTUP[kind].format(dir=str(model_dir))
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def latency_ms(detector, codes: list[str], repeats: int) -> tuple[float, float]:
    for c in codes[:3]:  # warm up
        detector.predict(c)
    times = []
    for _ in range(repeats):
        for c in codes:
            t = time.perf_counter()
            detector.predict(c)
            times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return statistics.median(times), times[int(0.95 * (len(times) - 1))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--torch-dir", type=Path, default=PROJECT_ROOT / "outputs" / "codebert")
    p.add_argument("--onnx-dir", type=Path, default=PROJECT_ROOT / "outputs" / "codebert-onnx")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--startup-runs", type=int, default=3)
    p.add_argument("--threads", type=int, default=None)
    a = p.parse_args()

    from .candidates import context_window, find_candidates
    from .codebert import CodeBertDetector
    from .modeling import encode, predict_proba
    from .onnx_detector import OnnxCodeBertDetector, encode_np

    codes = files()
    torch_det = CodeBertDetector(a.torch_dir)
    fp32 = OnnxCodeBertDetector(a.onnx_dir, quantized=False, threads=a.threads)
    int8 = OnnxCodeBertDetector(a.onnx_dir, quantized=True, threads=a.threads)

    # 1. Same model inputs: the fast tokenizer must match the transformers one exactly.
    apis, ctxs = [], []
    for code in codes:
        for c in find_candidates(code, torch_det.names):
            apis.append(c.api)
            ctxs.append(context_window(code, c.line))
    hf = encode(torch_det.tokenizer, apis, ctxs)
    fast = encode_np(fp32.tokenizer, apis, ctxs)
    same_ids = (hf["input_ids"].numpy() == fast["input_ids"]).all()
    print(f"candidates: {len(apis)} in {len(codes)} files; tokenizer ids identical: {same_ids}")

    # 2. Same probabilities, and how often the decision flips at the threshold.
    p_t = predict_proba(torch_det.model, torch_det.tokenizer, apis, ctxs)
    th = torch_det.threshold
    for name, det in (("onnx-fp32", fp32), ("onnx-int8", int8)):
        p_o = det.predict_proba(apis, ctxs)
        diff = max(abs(x - y) for x, y in zip(p_t, p_o, strict=True))
        flips = sum((x >= th) != (y >= th) for x, y in zip(p_t, p_o, strict=True))
        print(f"{name}: max |p - p_torch| = {diff:.2e}, decisions flipped: {flips}/{len(apis)}")

    # 3. Speed.
    print(f"\n{'backend':10} {'median ms/file':>15} {'p95 ms/file':>12} {'startup s':>10}")
    for name, det in (("torch", torch_det), ("onnx-fp32", fp32), ("onnx-int8", int8)):
        med, p95 = latency_ms(det, codes, a.repeats)
        model_dir = a.torch_dir if name == "torch" else a.onnx_dir
        start = startup_seconds(name, model_dir, a.startup_runs)
        print(f"{name:10} {med:15.1f} {p95:12.1f} {start:10.1f}")


if __name__ == "__main__":
    main()
