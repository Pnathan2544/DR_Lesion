from pathlib import Path
import zipfile

import pytest

from dr_synthesis.archive import (
    MultipartReader,
    assemble_archive,
    discover_parts,
    inspect_archive,
    validate_archive,
)


def make_split_zip(tmp_path: Path, chunk_size: int = 17) -> tuple[bytes, list[Path]]:
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        handle.writestr("DDR-dataset/DR_grading/train/a.jpg", b"image-a")
        handle.writestr("DDR-dataset/lesion_detection/train/a.xml", b"<annotation/>")
    payload = archive.read_bytes()
    archive.unlink()
    parts = []
    for index, start in enumerate(range(0, len(payload), chunk_size), start=1):
        part = tmp_path / f"DDR-dataset.zip.{index:03d}"
        part.write_bytes(payload[start : start + chunk_size])
        parts.append(part)
    return payload, parts


def test_multipart_reader_and_assembly(tmp_path: Path) -> None:
    payload, parts = make_split_zip(tmp_path)
    discovered = discover_parts(tmp_path)
    assert discovered == parts
    with MultipartReader(discovered) as reader:
        assert reader.read(4) == payload[:4]
        reader.seek(-22, 2)
        assert reader.read() == payload[-22:]
    report = inspect_archive(discovered)
    assert report["entries"] == 2
    output = tmp_path / "assembled.zip"
    assemble_archive(discovered, output)
    assert output.read_bytes() == payload
    assert validate_archive(output, full_crc=True)["entries"] == 2


def test_missing_part_is_rejected(tmp_path: Path) -> None:
    _, parts = make_split_zip(tmp_path)
    if len(parts) < 3:
        pytest.skip("fixture unexpectedly small")
    parts[1].rename(tmp_path / "removed")
    with pytest.raises(ValueError, match="missing or reordered"):
        discover_parts(tmp_path)

