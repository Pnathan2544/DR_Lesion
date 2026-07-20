from __future__ import annotations

import bisect
from contextlib import suppress
import io
import json
from pathlib import Path
import re
import shutil
from typing import BinaryIO, Sequence
import zipfile

from .io_utils import sha256_file


PART_RE = re.compile(r"^(?P<base>.+\.zip)\.(?P<number>\d{3})$")


def discover_parts(root: Path, prefix: str = "DDR-dataset.zip") -> list[Path]:
    parts = sorted(root.glob(f"{prefix}.*"))
    if not parts:
        raise FileNotFoundError(f"No multipart archive found at {root / (prefix + '.*')}")
    numbers: list[int] = []
    for part in parts:
        match = PART_RE.match(part.name)
        if not match or match.group("base") != prefix:
            continue
        numbers.append(int(match.group("number")))
    if len(numbers) != len(parts):
        raise ValueError("archive part names must end in a three-digit sequence")
    expected = list(range(1, len(parts) + 1))
    if numbers != expected:
        raise ValueError(f"archive parts are missing or reordered: got {numbers}, expected {expected}")
    return parts


class MultipartReader(io.RawIOBase):
    """Read-only seekable view over consecutively split binary files."""

    def __init__(self, parts: Sequence[Path]):
        super().__init__()
        if not parts:
            raise ValueError("at least one part is required")
        self.parts = list(parts)
        self.sizes = [part.stat().st_size for part in self.parts]
        self.starts: list[int] = []
        offset = 0
        for size in self.sizes:
            self.starts.append(offset)
            offset += size
        self.total_size = offset
        self.position = 0
        self._handles: dict[int, BinaryIO] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.total_size
        elif whence != io.SEEK_SET:
            raise ValueError(f"unsupported whence: {whence}")
        if offset < 0:
            raise ValueError("negative seek position")
        self.position = min(offset, self.total_size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.total_size - self.position
        size = min(size, self.total_size - self.position)
        chunks: list[bytes] = []
        while size > 0:
            index = bisect.bisect_right(self.starts, self.position) - 1
            relative = self.position - self.starts[index]
            amount = min(size, self.sizes[index] - relative)
            handle = self._handles.get(index)
            if handle is None:
                handle = self.parts[index].open("rb")
                self._handles[index] = handle
            handle.seek(relative)
            block = handle.read(amount)
            if not block:
                break
            chunks.append(block)
            self.position += len(block)
            size -= len(block)
        return b"".join(chunks)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        super().close()


def inspect_archive(parts: Sequence[Path]) -> dict[str, object]:
    with MultipartReader(parts) as reader, zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
        bad_paths = unsafe_members(names)
        if bad_paths:
            raise ValueError(f"unsafe paths in ZIP: {bad_paths[:3]}")
        return {
            "parts": len(parts),
            "bytes": sum(part.stat().st_size for part in parts),
            "entries": len(names),
            "grading_images": sum(
                name.lower().endswith(".jpg") and "/DR_grading/" in name for name in names
            ),
            "lesion_images": sum(
                name.lower().endswith(".jpg") and "/lesion_segmentation/" in name for name in names
            ),
            "lesion_masks": sum(name.lower().endswith(".tif") for name in names),
            "lesion_xml": sum(name.lower().endswith(".xml") for name in names),
        }


def unsafe_members(names: Sequence[str]) -> list[str]:
    bad: list[str] = []
    for name in names:
        normalized = name.replace("\\", "/")
        if normalized.startswith("/") or ".." in Path(normalized).parts:
            bad.append(name)
    return bad


def assemble_archive(parts: Sequence[Path], output: Path) -> Path:
    expected_size = sum(part.stat().st_size for part in parts)
    if output.exists():
        if output.stat().st_size != expected_size:
            raise FileExistsError(
                f"existing assembled archive has wrong size: {output.stat().st_size} != {expected_size}"
            )
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"partial archive already exists: {temporary}")
    try:
        with temporary.open("wb") as destination:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
        if temporary.stat().st_size != expected_size:
            raise IOError("assembled archive size mismatch")
        temporary.replace(output)
    except BaseException:
        with suppress(FileNotFoundError):
            temporary.unlink()
        raise
    return output


def validate_archive(archive_path: Path, full_crc: bool = True) -> dict[str, object]:
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        bad_paths = unsafe_members(names)
        if bad_paths:
            raise ValueError(f"unsafe paths in ZIP: {bad_paths[:3]}")
        bad_member = archive.testzip() if full_crc else None
        if bad_member:
            raise zipfile.BadZipFile(f"CRC failure: {bad_member}")
        report = {
            "archive": str(archive_path),
            "size": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path) if full_crc else None,
            "entries": len(names),
            "full_crc": full_crc,
        }
    return report


def extract_archive(archive_path: Path, raw_root: Path) -> Path:
    final_root = raw_root / "DDR-dataset"
    if final_root.exists():
        return final_root
    staging_root = raw_root / ".extracting"
    if staging_root.exists():
        raise FileExistsError(f"stale extraction directory exists: {staging_root}")
    staging_root.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            bad_paths = unsafe_members(archive.namelist())
            if bad_paths:
                raise ValueError(f"unsafe paths in ZIP: {bad_paths[:3]}")
            archive.extractall(staging_root)
        extracted = staging_root / "DDR-dataset"
        if not extracted.is_dir():
            raise ValueError("ZIP did not contain the expected DDR-dataset root")
        extracted.replace(final_root)
        staging_root.rmdir()
    except BaseException:
        # Preserve a failed staging directory for diagnosis; never delete user data.
        raise
    return final_root


def write_archive_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
