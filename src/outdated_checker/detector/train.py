"""Fine-tune CodeBERT on the detector dataset. Runs the same on Colab, Explorer or a laptop."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from ..eval.metrics import macro_f1, per_class
from ..io import read_jsonl
from .dataset import DetectorExample
from .modeling import MAX_LENGTH, MODEL_NAME, encode, load_tokenizer, predict_proba


def read_split(data_dir: Path, name: str, limit: int | None) -> list[DetectorExample]:
    rows = list(read_jsonl(data_dir / f"{name}.jsonl", DetectorExample))
    return rows[:limit] if limit else rows


def class_weights(rows: list[DetectorExample]) -> torch.Tensor:
    """Weight each class by n / (2 * count), so the rarer class counts more in the loss."""
    counts = Counter(r.label for r in rows)
    return torch.tensor([len(rows) / (2 * max(counts[c], 1)) for c in (0, 1)], dtype=torch.float)


def score(labels: list[int], probs: list[float], threshold: float) -> dict:
    preds = [int(p >= threshold) for p in probs]
    classes = per_class(labels, preds)
    return {
        "macro_f1": round(macro_f1(labels, preds), 4),
        "per_class": {str(c): asdict(m) for c, m in classes.items()},
        "n": len(labels),
    }


def best_threshold(labels: list[int], probs: list[float]) -> float:
    """Try thresholds 0.05 to 0.95 on the validation set and keep the one with the best macro-F1."""
    candidates = [t / 100 for t in range(5, 96, 5)]
    return max(candidates, key=lambda t: score(labels, probs, t)["macro_f1"])


def breakdown(rows: list[DetectorExample], probs: list[float], threshold: float, field: str):
    """Macro-F1 per value of `field` (for example per library or per kind of case)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[getattr(r, field)].append(i)
    out = {}
    for value, idx in sorted(groups.items()):
        s = score([rows[i].label for i in idx], [probs[i] for i in idx], threshold)
        out[value] = {"macro_f1": s["macro_f1"], "n": s["n"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CodeBERT as an outdated-API detector.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/detector/by_function"))
    parser.add_argument("--out", type=Path, default=Path("outputs/codebert"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=None, help="use only N rows per split (smoke test)"
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    train_rows = read_split(args.data, "train", args.limit)
    val_rows = read_split(args.data, "val", args.limit)
    test_rows = read_split(args.data, "test", args.limit)
    print(f"rows: train {len(train_rows)}, val {len(val_rows)}, test {len(test_rows)}")

    tokenizer = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    def collate(batch: list[DetectorExample]):
        inputs = encode(tokenizer, [r.api for r in batch], [r.context for r in batch])
        return inputs, torch.tensor([r.label for r in batch])

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        train_rows,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    weights = class_weights(train_rows)
    print(f"class weights (current, outdated): {weights.tolist()}")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    # mixed precision: the GPU does most math in 16-bit, which is about 2x faster on a T4
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    val_labels = [r.label for r in val_rows]
    history, best_f1, start = [], -1.0, time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (inputs, labels) in enumerate(loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 50 == 0 or step == len(loader):
                print(f"epoch {epoch} step {step}/{len(loader)} loss {running / step:.4f}")

        val_probs = predict_proba(
            model,
            tokenizer,
            [r.api for r in val_rows],
            [r.context for r in val_rows],
            device=device,
        )
        val_f1 = score(val_labels, val_probs, 0.5)["macro_f1"]
        history.append(
            {"epoch": epoch, "train_loss": round(running / len(loader), 4), "val_f1": val_f1}
        )
        print(f"epoch {epoch} done: val macro-F1 {val_f1} ({time.time() - start:.0f} s so far)")
        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)
            print(f"  saved as best so far to {args.out}")

    # reload the best epoch, pick the threshold on val, and only then look at test
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(device)
    val_probs = predict_proba(
        model, tokenizer, [r.api for r in val_rows], [r.context for r in val_rows], device=device
    )
    threshold = best_threshold(val_labels, val_probs)
    test_probs = predict_proba(
        model, tokenizer, [r.api for r in test_rows], [r.context for r in test_rows], device=device
    )
    test_labels = [r.label for r in test_rows]
    metrics = {
        "data": str(args.data),
        "base_model": args.model,
        "epochs": history,
        "train_seconds": round(time.time() - start),
        "threshold": threshold,
        "val": score(val_labels, val_probs, threshold),
        "test": score(test_labels, test_probs, threshold),
        "test_at_0.5": score(test_labels, test_probs, 0.5),
        "test_by_library": breakdown(test_rows, test_probs, threshold, "library"),
        "test_by_kind": breakdown(test_rows, test_probs, threshold, "kind"),
    }
    settings = {"threshold": threshold, "max_length": MAX_LENGTH, "base_model": args.model}
    (args.out / "detector.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.out / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(test_rows, test_probs, strict=True):
            f.write(json.dumps({"id": r.id, "label": r.label, "prob": round(p, 4)}) + "\n")
    print(json.dumps({k: metrics[k] for k in ("threshold", "test", "test_by_kind")}, indent=2))


if __name__ == "__main__":
    main()
