"""Export the fine-tuned CodeBERT detector to ONNX (fp32 + int8) for fast CPU inference.

    uv run --extra ml --extra onnx python -m outdated_checker.detector.onnx_export \
        --model-dir outputs/codebert --out outputs/codebert-onnx

Writes to --out:
    model.onnx        fp32 graph (same numbers as PyTorch, ~500 MB)
    model.int8.onnx   dynamically quantized weights (~4x smaller, faster on CPU). Not the default:
                      on the trained model it moved probabilities by up to 0.83 and flipped
                      4 of 29 decisions on the benchmark files.
    tokenizer.json    fast tokenizer, loaded with the `tokenizers` library (no transformers)
    detector.json     copied from --model-dir (decision threshold)

The editor side only needs onnxruntime + tokenizers at run time; see onnx_detector.py.
`--model-dir microsoft/codebert-base` exports the untrained base model, which is useful to
measure speed before the trained weights are available (its predictions are meaningless).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

from .modeling import MAX_LENGTH, encode, load_tokenizer

INPUT_NAMES = ["input_ids", "attention_mask"]
OPSET = 17


class _LogitsOnly(torch.nn.Module):
    """Wrap the HF model so the graph takes plain tensors and returns only the logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model_dir: str, out: Path, quantize: bool = True) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2)
    model.eval()

    # Example input with a realistic shape; batch and sequence length stay dynamic.
    example = encode(tokenizer, ["pandas.DataFrame.append"] * 2, ["df = df.append(row)"] * 2)
    args = (example["input_ids"], example["attention_mask"])
    fp32 = out / "model.onnx"
    batch, seq = torch.export.Dim("batch", max=1024), torch.export.Dim("seq", max=MAX_LENGTH)
    torch.onnx.export(
        _LogitsOnly(model),
        args,
        str(fp32),
        input_names=INPUT_NAMES,
        output_names=["logits"],
        opset_version=OPSET,
        dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        external_data=False,
    )
    paths = {"fp32": fp32}

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8 = out / "model.int8.onnx"
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        paths["int8"] = int8

    tokenizer.save_pretrained(str(out))  # writes tokenizer.json among others
    settings = Path(model_dir) / "detector.json"
    if settings.exists():
        shutil.copy(settings, out / "detector.json")
    else:  # base model: no tuned threshold yet
        (out / "detector.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model-dir", default="outputs/codebert")
    p.add_argument("--out", type=Path, default=Path("outputs/codebert-onnx"))
    p.add_argument("--no-quantize", action="store_true")
    a = p.parse_args()
    for kind, path in export(a.model_dir, a.out, quantize=not a.no_quantize).items():
        print(f"{kind}: {path} ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
