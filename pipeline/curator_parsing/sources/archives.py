"""Bounded, streaming readers for supported archive containers."""

from __future__ import annotations

import contextlib
import hashlib
import stat
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MAX_ARCHIVE_MEMBERS = 10_000
MAX_ARCHIVE_DEPTH = 3
MAX_ARCHIVE_BYTES = 2_000_000_000
MAX_ARCHIVE_MEMBER_BYTES = 2_000_000_000
MAX_ARCHIVE_EXPANDED_BYTES = 2_000_000_000
MAX_ARCHIVE_EXPANSION_RATIO = 200
_RATIO_FLOOR_BYTES = 64 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ArchiveMember:
    name: str
    size: int
    compressed_size: int | None
    is_directory: bool
    is_link: bool
    is_regular: bool


def safe_member_path(value: str) -> PurePosixPath:
    if "::" in value:
        raise ValueError(f"archive member uses reserved nesting separator: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe archive member path: {value!r}")
    return path


def member_chain(value: str) -> list[PurePosixPath]:
    return [safe_member_path(part) for part in value.split("::")]


def detect_archive_format(path: Path) -> str | None:
    """Detect a container from its bytes, not its filename."""

    with path.open("rb") as handle:
        head = handle.read(560)
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return "zip" if zipfile.is_zipfile(path) else "unsupported_zip"
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if head.startswith(b"Rar!\x1a\x07"):
        return "rar"
    if head.startswith(b"\x1f\x8b"):
        try:
            with tarfile.open(path, mode="r:gz"):
                return "tar.gz"
        except tarfile.TarError:
            return "gzip"
    if len(head) >= 265 and head[257:265] in {b"ustar\x0000", b"ustar  \x00"}:
        return "tar"
    try:
        if tarfile.is_tarfile(path):
            return "tar"
    except OSError:
        pass
    return None


def is_supported_archive(format_name: str | None) -> bool:
    return format_name in {"zip", "tar", "tar.gz"}


def unsupported_archive_reason(format_name: str | None) -> str | None:
    if format_name == "7z":
        return "7z_dependency_unavailable"
    if format_name == "rar":
        return "rar_not_supported"
    if format_name == "gzip":
        return "gzip_stream_is_not_tar"
    if format_name == "unsupported_zip":
        return "invalid_zip_container"
    return None


@contextlib.contextmanager
def _opened(path: Path, format_name: str):
    if format_name == "zip":
        with zipfile.ZipFile(path) as archive:
            yield archive
        return
    if format_name in {"tar", "tar.gz"}:
        with tarfile.open(path, mode="r:*") as archive:
            yield archive
        return
    raise ValueError(f"unsupported archive format: {format_name}")


def iter_members(path: Path, format_name: str) -> list[ArchiveMember]:
    with _opened(path, format_name) as archive:
        if isinstance(archive, zipfile.ZipFile):
            result = [
                ArchiveMember(
                    name=info.filename,
                    size=int(info.file_size),
                    compressed_size=int(info.compress_size),
                    is_directory=info.is_dir(),
                    is_link=stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF),
                    is_regular=not info.is_dir(),
                )
                for info in archive.infolist()
            ]
        else:
            result = [
                ArchiveMember(
                    name=info.name,
                    size=int(info.size),
                    compressed_size=None,
                    is_directory=info.isdir(),
                    is_link=info.issym() or info.islnk(),
                    is_regular=info.isfile(),
                )
                for info in archive.getmembers()
            ]
    if len(result) > MAX_ARCHIVE_MEMBERS:
        raise ValueError(f"archive has {len(result)} members; limit is {MAX_ARCHIVE_MEMBERS}")
    return result


def validate_expansion(path: Path, members: list[ArchiveMember]) -> None:
    expanded = sum(member.size for member in members if member.is_regular)
    if expanded > MAX_ARCHIVE_EXPANDED_BYTES:
        raise ValueError(
            f"archive expands to {expanded} bytes; limit is {MAX_ARCHIVE_EXPANDED_BYTES}"
        )
    source_size = max(1, path.stat().st_size)
    if expanded > _RATIO_FLOOR_BYTES and expanded > source_size * MAX_ARCHIVE_EXPANSION_RATIO:
        raise ValueError(f"archive expansion ratio exceeds {MAX_ARCHIVE_EXPANSION_RATIO}:1")


def _stream_member(path: Path, format_name: str, member: PurePosixPath):
    archive = _opened(path, format_name)
    opened = archive.__enter__()
    try:
        if isinstance(opened, zipfile.ZipFile):
            info = opened.getinfo(member.as_posix())
            meta = ArchiveMember(
                name=info.filename,
                size=int(info.file_size),
                compressed_size=int(info.compress_size),
                is_directory=info.is_dir(),
                is_link=stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF),
                is_regular=not info.is_dir(),
            )
            stream = opened.open(info)
        else:
            info = opened.getmember(member.as_posix())
            meta = ArchiveMember(
                name=info.name,
                size=int(info.size),
                compressed_size=None,
                is_directory=info.isdir(),
                is_link=info.issym() or info.islnk(),
                is_regular=info.isfile(),
            )
            stream = opened.extractfile(info)
            if stream is None:
                raise ValueError(f"archive member is not readable: {member}")
        if meta.is_link:
            raise ValueError("archive symlink/hardlink members are not allowed")
        if not meta.is_regular:
            raise ValueError(f"archive member is not a regular file: {member}")
        if meta.size > MAX_ARCHIVE_MEMBER_BYTES:
            raise ValueError(f"archive member exceeds {MAX_ARCHIVE_MEMBER_BYTES} bytes")
        return archive, stream, meta
    except Exception:
        archive.__exit__(*__import__("sys").exc_info())
        raise


def extract_member(
    archive_path: Path,
    format_name: str,
    member: PurePosixPath,
    target: Path,
) -> ArchiveMember:
    context, stream, meta = _stream_member(archive_path, format_name, member)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with stream, target.open("wb") as output:
            while True:
                chunk = stream.read(_COPY_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_ARCHIVE_MEMBER_BYTES or written > meta.size:
                    raise ValueError("archive member exceeded its declared bounded size")
                output.write(chunk)
        if written != meta.size:
            raise ValueError(f"archive member size mismatch: declared={meta.size} actual={written}")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        context.__exit__(None, None, None)
    return meta


def read_member_sample(
    archive_path: Path,
    format_name: str,
    member: PurePosixPath,
    *,
    limit: int = 65_536,
) -> bytes:
    context, stream, _meta = _stream_member(archive_path, format_name, member)
    try:
        with stream:
            return stream.read(limit)
    finally:
        context.__exit__(None, None, None)


def extract_member_chain(
    source: Path,
    chain: str,
    *,
    scratch_root: Path,
    label: str,
) -> Path:
    """Stream a nested ``a.tar::b.zip::file`` chain into scratch."""

    current = source
    for index, member in enumerate(member_chain(chain), 1):
        format_name = detect_archive_format(current)
        if not is_supported_archive(format_name):
            raise ValueError(f"member parent is not a supported archive: {format_name or 'none'}")
        suffix = "".join(member.suffixes)[-32:]
        token = hashlib.sha1(f"{label}:{index}:{member.as_posix()}".encode("utf-8")).hexdigest()[
            :16
        ]
        target = scratch_root / "members" / f"{token}{suffix}"
        extract_member(current, str(format_name), member, target)
        current = target
    return current


__all__ = [
    "ArchiveMember",
    "MAX_ARCHIVE_BYTES",
    "MAX_ARCHIVE_DEPTH",
    "MAX_ARCHIVE_MEMBER_BYTES",
    "detect_archive_format",
    "extract_member",
    "extract_member_chain",
    "is_supported_archive",
    "iter_members",
    "member_chain",
    "read_member_sample",
    "safe_member_path",
    "unsupported_archive_reason",
    "validate_expansion",
]
