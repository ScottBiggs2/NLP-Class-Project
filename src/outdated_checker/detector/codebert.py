"""CodeBERT detector: the candidate finder picks the spots, the fine-tuned model judges each one."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification

from ..baseline.rules import RuleTable
from ..config import PROJECT_ROOT
from ..schemas import ApiMapping, Finding
from ..weights import HF_BERT_REPO, resolve_weights
from .candidates import Candidate, context_window, deprecated_names, find_candidates
from .dataset import WANG_RULES
from .modeling import load_tokenizer, predict_proba

DEFAULT_MODEL_DIR = PROJECT_ROOT / "outputs" / "codebert"


class CodeBertDetector:
    """Implements the `Detector` protocol. Loads the model once, then reuses it for every file."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        table: RuleTable | None = None,
        threshold: float | None = None,
    ):
        model_dir = resolve_weights(
            model_dir,
            HF_BERT_REPO,
            "config.json",
            allow_patterns=["config.json", "model.safetensors", "detector.json", "tokenizer*"],
        )
        settings = json.loads((model_dir / "detector.json").read_text(encoding="utf-8"))
        self.threshold = settings["threshold"] if threshold is None else threshold
        self.tokenizer = load_tokenizer(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.table = table or RuleTable.load(WANG_RULES)
        self.names = deprecated_names(self.table)
        # for unresolved spots like "?.svd" we only know the last name, so look the mapping up by it
        self.by_name: dict[str, ApiMapping] = {}
        for old_api, mapping in sorted(self.table.by_old_api.items()):
            self.by_name.setdefault(old_api.rsplit(".", 1)[-1], mapping)

    def _mapping(self, c: Candidate) -> ApiMapping | None:
        return self.table.by_old_api.get(c.api) or self.by_name.get(c.name)

    def predict(self, code: str) -> list[Finding]:
        candidates = find_candidates(code, self.names)
        if not candidates:
            return []
        apis = [c.api for c in candidates]
        contexts = [context_window(code, c.line) for c in candidates]
        # all spots of one file go through the model in a single batch
        probs = predict_proba(self.model, self.tokenizer, apis, contexts)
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
