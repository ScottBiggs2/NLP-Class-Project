"""CodeBERT detector served with ONNX Runtime: same findings as CodeBertDetector, faster on CPU.

Needs only `onnxruntime` + `tokenizers` at run time (no torch or transformers import), which is
what makes startup fast. Build the model folder with onnx_export.py first.

    from outdated_checker.detector.onnx_detector import OnnxCodeBertDetector
    detector = OnnxCodeBertDetector("outputs/codebert-onnx")          # fp32 by default
    findings = detector.predict(code)

For the VS Code extension's `outdatedChecker.detectorFactory` setting:
    outdated_checker.detector.onnx_detector:default_detector
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ..baseline.rules import RuleTable
from ..config import PROJECT_ROOT
from ..schemas import ApiMapping, Finding
from ..weights import HF_BERT_REPO, resolve_weights
from .candidates import Candidate, context_window, deprecated_names, find_candidates
from .dataset import WANG_RULES

DEFAULT_ONNX_DIR = PROJECT_ROOT / "outputs" / "codebert-onnx"
MAX_LENGTH = 256  # must match modeling.MAX_LENGTH (not imported: that module loads torch)


def load_fast_tokenizer(model_dir: Path, max_length: int = MAX_LENGTH) -> Tokenizer:
    """Same settings as modeling.encode: truncate only the context, from the left, and pad to
    the longest pair in the batch."""
    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length, strategy="only_second", direction="left")
    pad_id = tok.token_to_id("<pad>")
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")
    return tok


def encode_np(tok: Tokenizer, apis: list[str], contexts: list[str]) -> dict[str, np.ndarray]:
    encs = tok.encode_batch(list(zip(apis, contexts, strict=True)))
    return {
        "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
    }


def _softmax_pos(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


class OnnxCodeBertDetector:
    """Implements the `Detector` protocol. The finding logic mirrors CodeBertDetector."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_ONNX_DIR,
        quantized: bool = False,  # int8 flipped 4/29 decisions on the trained model
        table: RuleTable | None = None,
        threshold: float | None = None,
        threads: int | None = None,
    ):
        model_name = "model.int8.onnx" if quantized else "model.onnx"
        # local folder if built by onnx_export.py, else the published HF weights
        model_dir = resolve_weights(
            model_dir,
            HF_BERT_REPO,
            model_name,
            hint="Or build it locally with onnx_export.py.",
            allow_patterns=[model_name, "detector.json", "tokenizer*.json"],
        )
        model_file = model_dir / model_name
        settings = json.loads((model_dir / "detector.json").read_text(encoding="utf-8"))
        self.threshold = settings["threshold"] if threshold is None else threshold
        self.tokenizer = load_fast_tokenizer(model_dir)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads or min(8, os.cpu_count() or 1)
        self.session = ort.InferenceSession(
            str(model_file), opts, providers=["CPUExecutionProvider"]
        )

        self.table = table or RuleTable.load(WANG_RULES)
        self.names = deprecated_names(self.table)
        self.by_name: dict[str, ApiMapping] = {}
        for old_api, mapping in sorted(self.table.by_old_api.items()):
            self.by_name.setdefault(old_api.rsplit(".", 1)[-1], mapping)

    def predict_proba(self, apis: list[str], contexts: list[str], batch_size: int = 64):
        probs: list[float] = []
        for start in range(0, len(apis), batch_size):
            feed = encode_np(
                self.tokenizer,
                apis[start : start + batch_size],
                contexts[start : start + batch_size],
            )
            (logits,) = self.session.run(["logits"], feed)
            probs.extend(_softmax_pos(logits).tolist())
        return probs

    def _mapping(self, c: Candidate) -> ApiMapping | None:
        return self.table.by_old_api.get(c.api) or self.by_name.get(c.name)

    def predict(self, code: str) -> list[Finding]:
        candidates = find_candidates(code, self.names)
        if not candidates:
            return []
        probs = self.predict_proba(
            [c.api for c in candidates], [context_window(code, c.line) for c in candidates]
        )
        findings = []
        for c, prob in zip(candidates, probs, strict=True):
            if prob < self.threshold:
                continue
            mapping = self._mapping(c)
            if mapping:
                message = mapping.note or f"{mapping.old_api} is outdated."
                if mapping.new_api:
                    message += f" Use {mapping.new_api}."
            else:
                message = f"{c.api} looks outdated."
            findings.append(
                Finding(
                    old_api=mapping.old_api if mapping else c.api,
                    new_api=mapping.new_api if mapping else None,
                    line=c.line,
                    col=c.col,
                    end_line=c.end_line,
                    end_col=c.end_col,
                    message=message,
                    score=round(prob, 4),
                )
            )
        return findings


def default_detector() -> OnnxCodeBertDetector:
    """Zero-argument factory for the extension's detectorFactory setting."""
    return OnnxCodeBertDetector()
