import importlib.util
import io
import lzma
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("non_neural_review", SCRIPTS / "review_non_neural_release.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_checked_path_requires_unchanged_file_inside_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    file = root / "LICENSE"
    file.write_text("retained notice")
    checksum = review.digest(file)
    assert review.checked_path(root, "LICENSE", checksum) == file
    with pytest.raises(ValueError):
        review.checked_path(root, "LICENSE", "0" * 64)
    outside = tmp_path / "outside"
    outside.write_text("retained notice")
    with pytest.raises(ValueError):
        review.checked_path(root, "../outside", checksum)


def archive(name):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as stream:
        info = tarfile.TarInfo(name)
        info.size = 3
        stream.addfile(info, io.BytesIO(b"abc"))
    return output.getvalue()


def test_empty_vendor_xz_is_recorded_as_missing_sources():
    assert review.archive_files(lzma.compress(b"")) == {}


@pytest.mark.parametrize("name", ["../escape", "/absolute"])
def test_unsafe_source_members_rejected(name):
    with pytest.raises(ValueError, match="Unsafe"):
        review.archive_files(archive(name))


def test_source_member_hashes_are_reproducible():
    assert review.archive_files(archive("source/LICENSE")) == {
        "source/LICENSE": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }


def test_qt_source_map_includes_distinct_gpl_only_modules():
    assert review.QT_SOURCE["DataVisualization"][0] == "qtdatavis3d"
    assert review.QT_SOURCE["VirtualKeyboard"][0] == "qtvirtualkeyboard"
    assert review.QT_SOURCE["Pdf"][0] == "qtwebengine"
