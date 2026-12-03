"""Dataset source adapters. Each normalizes one source into schemas.CodeSample / ApiMapping.

All loaders are stubs: fill in once the datasets are located (see data/sources.md).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from ..config import DATA_DIR
from ..schemas import ApiMapping, CodeSample


class Source(ABC):
    key: str  # matches CodeSample.source and the data/raw/<key>/ directory

    @property
    def raw_dir(self) -> Path:
        return DATA_DIR / "raw" / self.key

    @abstractmethod
    def download(self) -> None:
        """Fetch raw files into `raw_dir`."""

    @abstractmethod
    def load(self) -> Iterator[CodeSample | ApiMapping]:
        """Yield normalized records from `raw_dir`."""


class WangICSE25(Source):
    key = "wang_icse25"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[CodeSample | ApiMapping]:
        raise NotImplementedError


class EDAPIBench(Source):
    key = "edapibench"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[CodeSample | ApiMapping]:
        raise NotImplementedError


class ApiEvolution(Source):
    key = "api_evolution"

    def download(self) -> None:
        raise NotImplementedError

    def load(self) -> Iterator[CodeSample | ApiMapping]:
        raise NotImplementedError


class HarvestedModelOutputs(Source):
    """Answers sampled from older open code models (e.g. CodeLlama) as outdated 'rejected' data."""

    key = "harvested"

    def download(self) -> None:
        """Run the generation script over the prompts. Needs GPU; not for the laptop."""
        raise NotImplementedError

    def load(self) -> Iterator[CodeSample | ApiMapping]:
        raise NotImplementedError


SOURCES: dict[str, type[Source]] = {
    s.key: s for s in (WangICSE25, EDAPIBench, ApiEvolution, HarvestedModelOutputs)
}
