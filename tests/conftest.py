from __future__ import annotations

from collections.abc import Iterable
from fnmatch import fnmatch
import os
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

DOMAIN_RULES = {
    "trainer": ("tests/test_trainer_*.py",),
    "recommendation": ("tests/test_recommender_*.py",),
    "curator": (
        "pipeline/curator_science/tests/test_*.py",
        "tests/test_curator_*.py",
        "tests/test_accession_*.py",
    ),
}


def pytest_collection_modifyitems(config, items) -> None:
    del config
    root = Path(__file__).resolve().parents[1]
    unclassified: set[str] = set()
    for item in items:
        path = item.path.resolve().relative_to(root).as_posix()
        domains = [
            domain
            for domain, patterns in DOMAIN_RULES.items()
            if any(fnmatch(path, pattern) for pattern in patterns)
        ]
        if not domains:
            unclassified.add(path)
            continue
        for domain in domains:
            item.add_marker(getattr(pytest.mark, domain))
    if unclassified:
        files = "\n".join(f"  {path}" for path in sorted(unclassified))
        raise pytest.UsageError(f"test files missing a domain marker:\n{files}")


class FakeHttpResponse:
    def __init__(
        self,
        *,
        body: bytes = b"ok",
        chunks: Iterable[bytes] | None = None,
        status: int = 200,
        content_type: str = "application/zip",
        error: Exception | None = None,
    ) -> None:
        self._buffer = bytearray(body)
        self._chunks = list(chunks) if chunks is not None else None
        self._error = error
        self.status = status
        self.url = "https://example.org/x.zip"
        self.headers = {"Content-Type": content_type}
        self.closed = False

    def read(self, limit: int) -> bytes:
        if self._error is not None:
            raise self._error
        if self._chunks is not None:
            if not self._chunks:
                return b""
            chunk = self._chunks.pop(0)
            if len(chunk) > limit:
                self._chunks.insert(0, chunk[limit:])
                chunk = chunk[:limit]
            return chunk
        if not self._buffer:
            return b""
        chunk = bytes(self._buffer[:limit])
        del self._buffer[:limit]
        return chunk

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def http_response_factory():
    return FakeHttpResponse
