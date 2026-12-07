"""Command line entry point: `outdated-checker --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from .baseline.rules import RuleDetector, RuleTable
from .config import DATA_DIR, DEFAULT_RULES
from .data.extract import extract_code_blocks
from .verifier.harness import run_sample
from .verifier.label import label_run
from .verifier.runner import ApptainerSandbox, DockerSandbox, Sandbox, SubprocessSandbox

app = typer.Typer(no_args_is_help=True, help="Flag outdated library calls in Python code.")


@app.command()
def extract(file: Path, all_langs: Annotated[bool, typer.Option("--all-langs")] = False) -> None:
    """Print the code blocks found in an LLM answer (markdown file)."""
    for b in extract_code_blocks(file.read_text(), python_only=not all_langs):
        typer.echo(f"--- block {b.index} ({b.lang or 'untagged'}) ---\n{b.code}")


@app.command()
def check(
    file: Path, rules: Annotated[Path, typer.Option(help="Rule table JSON")] = DEFAULT_RULES
) -> None:
    """Run the rule-based baseline on a Python file."""
    findings = RuleDetector(RuleTable.load(rules)).predict(file.read_text())
    for f in findings:
        typer.echo(f"{file}:{f.line}:{f.col}: {f.old_api} -> {f.new_api or '?'}  {f.message}")
    raise typer.Exit(1 if findings else 0)


@app.command()
def verify(
    file: Path,
    backend: Annotated[str, typer.Option(help="docker | apptainer | local (UNSAFE)")] = "docker",
    image: Annotated[str, typer.Option(help="Docker image tag or path to .sif")] = "verifier:new",
    timeout: float = 30.0,
) -> None:
    """Run a file in the sandbox against the newest library and print its label."""
    sandbox: Sandbox
    if backend == "docker":
        sandbox = DockerSandbox(image)
    elif backend == "apptainer":
        sandbox = ApptainerSandbox(Path(image))
    elif backend == "local":
        sandbox = SubprocessSandbox()
    else:
        raise typer.BadParameter(f"unknown backend {backend!r}")
    result = run_sample(file.read_text(), sandbox, timeout)
    typer.echo(
        f"label={label_run(result).value} exit={result.exit_code} "
        f"error={result.error_type} warnings={len(result.warnings)}"
    )
    for w in result.warnings:
        typer.echo(f"  {w}")


@app.command("build-rules")
def build_rules() -> None:
    """Build the rule table from changelogs (not implemented yet)."""
    from .baseline.build_table import scrape_changelog

    scrape_changelog("pandas")


@app.command()
def download(source: str) -> None:
    """Download a dataset into data/raw/<source>/ (e.g. `acecode`, ~1 GB)."""
    from .data.sources import SOURCES

    if source not in SOURCES:
        raise typer.BadParameter(f"unknown source {source!r}; choose from {sorted(SOURCES)}")
    SOURCES[source]().download()


@app.command("prepare-questions")
def prepare_questions(
    n: Annotated[int, typer.Option(help="Questions to keep")] = 8000,
    seed: int = 0,
    out: Path = DATA_DIR / "interim" / "questions.jsonl",
) -> None:
    """Filter AceCode, find each question's entry point, sample n, write JSONL."""
    from .data.questions import sample_questions
    from .data.sources import AceCode
    from .io import write_jsonl

    qs = sample_questions(AceCode().load(), n=n, seed=seed)
    typer.echo(f"wrote {write_jsonl(out, qs)} questions to {out}")


@app.command("make-prompts")
def make_prompts(
    questions: Path = DATA_DIR / "interim" / "questions.jsonl",
    out: Path = DATA_DIR / "interim" / "prompts.jsonl",
    seed: int = 0,
) -> None:
    """Write plain + nudged prompts (two per question) for the generator."""
    from .config import load_nudges
    from .data.prompts import build_all
    from .io import read_jsonl, write_jsonl
    from .schemas import Question

    prompts = build_all(read_jsonl(questions, Question), load_nudges(), seed)
    typer.echo(f"wrote {write_jsonl(out, prompts)} prompts to {out}")


@app.command()
def generate(
    prompts: Path = DATA_DIR / "interim" / "prompts.jsonl",
    out: Path = DATA_DIR / "raw" / "generations" / "llama31_8b.jsonl",
    model: str = "meta-llama/Llama-3.1-8B-Instruct",
    samples: int = 2,
    temperature: float = 0.8,
    limit: Annotated[int, typer.Option(help="Only the first N prompts (smoke test); 0 = all")] = 0,
    dtype: Annotated[str, typer.Option(help="'auto' for quantized (AWQ/GPTQ) models")] = "bfloat16",
    max_model_len: Annotated[
        int | None, typer.Option(help="Cap context length to save GPU memory, e.g. 4096")
    ] = None,
    gpu_memory_utilization: float = 0.9,
) -> None:
    """Sample answers with vLLM (GPU node). Resumes from `out` if it already exists.

    Laptop GPU example (24 GB):
      --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --dtype auto --max-model-len 4096
    """
    from .data.generate import generate as run_generate
    from .io import read_jsonl
    from .schemas import PromptRecord

    ps = list(read_jsonl(prompts, PromptRecord))
    if limit:
        ps = ps[:limit]
    n = run_generate(
        ps,
        out,
        model=model,
        samples=samples,
        temperature=temperature,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    typer.echo(f"wrote {n} new generations to {out}")


@app.command("build-dataset")
def build_dataset(
    generations: Path = DATA_DIR / "raw" / "generations" / "llama31_8b.jsonl",
    questions: Path = DATA_DIR / "interim" / "questions.jsonl",
    prompts: Path = DATA_DIR / "interim" / "prompts.jsonl",
    out: Path = DATA_DIR / "processed" / "labeled.jsonl",
    backend: Annotated[str, typer.Option(help="docker | apptainer")] = "docker",
    image: str = "verifier:new",
    workers: int = 8,
    timeout: float = 30.0,
) -> None:
    """Extract code, dedupe, verify in the sandbox and write labeled samples."""
    from collections import Counter

    from .data.build import label_samples, to_samples
    from .io import read_jsonl, write_jsonl
    from .schemas import Generation, PromptRecord, Question

    sandbox: Sandbox = (
        DockerSandbox(image) if backend == "docker" else ApptainerSandbox(Path(image))
    )
    pmap = {p.prompt_id: p for p in read_jsonl(prompts, PromptRecord)}
    qmap = {q.id: q for q in read_jsonl(questions, Question)}
    samples = to_samples(read_jsonl(generations, Generation), pmap)
    labeled = label_samples(samples, qmap, sandbox, workers, timeout)
    write_jsonl(out, labeled)
    counts = Counter((s.variant, s.label.value if s.label else None) for s in labeled)
    typer.echo(f"wrote {len(labeled)} labeled samples to {out}\n{dict(counts)}")


@app.command("build-pairs")
def build_pairs(
    labeled: Path = DATA_DIR / "processed" / "labeled.jsonl",
    prompts: Path = DATA_DIR / "interim" / "prompts.jsonl",
    out_dir: Path = DATA_DIR / "processed",
    max_per_question: int = 2,
    seed: int = 0,
) -> None:
    """Pair CURRENT vs OUTDATED answers per question; write group-split train/val/test JSONL."""
    from .data.build import make_pairs, split_pairs
    from .io import read_jsonl, write_jsonl
    from .schemas import CodeSample, PromptRecord

    pmap = {p.prompt_id: p for p in read_jsonl(prompts, PromptRecord)}
    pairs = make_pairs(read_jsonl(labeled, CodeSample), pmap, max_per_question, seed)
    for name, part in zip(("train", "val", "test"), split_pairs(pairs, seed=seed), strict=True):
        typer.echo(f"{name}: {write_jsonl(out_dir / f'pairs_{name}.jsonl', part)} pairs")
