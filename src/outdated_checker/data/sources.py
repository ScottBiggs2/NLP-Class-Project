"""Dataset source adapters. Each normalizes one source into schemas records.

AceCode is implemented. The benchmark loaders (Wang, EDAPIBench, ApiEvolution, harvested outputs)
are stubs and are no longer on the critical path (see README: self-generated dataset plan).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from ..config import DATA_DIR
from ..schemas import Question


class Source(ABC):
    key: str  # matches CodeSample.source and the data/raw/<key>/ directory

    @property
    def raw_dir(self) -> Path:
        return DATA_DIR / "raw" / self.key

    @abstractmethod
    def download(self) -> None:
        """Fetch raw files into `raw_dir`."""

    @abstractmethod
    def load(self) -> Iterator[BaseModel]:
        """Yield normalized records from `raw_dir`."""


class AceCode(Source):
    """TIGER-Lab/AceCode-87K (MIT): 87,149 questions with LLM-written assert test cases.

    The parquet files also hold 64-80 model completions per row (`inferences`, ~5 GB expanded).
    We never read that column.
    """

    key = "acecode"
    repo_id = "TIGER-Lab/AceCode-87K"
    columns = ("id", "source", "question", "test_cases")

    def download(self) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=["data/*.parquet", "README.md"],
            local_dir=self.raw_dir,
        )

    def load(self) -> Iterator[Question]:
        import pyarrow.parquet as pq

        files = sorted((self.raw_dir / "data").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files in {self.raw_dir}/data; run download first")
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(
                batch_size=1000, columns=list(self.columns)
            ):
                for row in batch.to_pylist():
                    yield Question(
                        id=row["id"],
                        source=row["source"],
                        text=row["question"],
                        tests=list(row["test_cases"] or []),
                    )


class WangICSE25(Source):
    key = "wang_icse25"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[BaseModel]:
        raise NotImplementedError


class EDAPIBench(Source):
    key = "edapibench"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[BaseModel]:
        raise NotImplementedError


class ApiEvolution(Source):
    key = "api_evolution"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[BaseModel]:
        raise NotImplementedError


class HarvestedModelOutputs(Source):
    """Answers sampled from older open code models (e.g. CodeLlama) as outdated 'rejected' data."""

    key = "harvested"

    def download(self) -> None:
        """Run the generation script over the prompts. Needs GPU; not for the laptop."""
        raise NotImplementedError

    def load(self) -> Iterator[BaseModel]:
        raise NotImplementedError


SOURCES: dict[str, type[Source]] = {
    s.key: s for s in (AceCode, WangICSE25, EDAPIBench, ApiEvolution, HarvestedModelOutputs)
}
