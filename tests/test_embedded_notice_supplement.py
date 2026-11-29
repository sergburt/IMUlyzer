import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_embedded_notice_supplement import markers, preserve


def test_mpl_header_split_by_comment_prefix_is_recognized():
    assert markers("// Mozilla\n// Public License v. 2.0") == ["MPL-2.0 wording"]
    assert markers("/* Mozilla\n * Public License v. 2.0 */") == ["MPL-2.0 wording"]


def test_multiple_markers_are_not_treated_as_one_license_choice():
    assert markers("Mozilla Public License and Redistribution and use") == [
        "MPL-2.0 wording",
        "BSD-family wording",
    ]
    assert markers("No license statement here") == []
    assert markers("Historically LGPL; now permission was granted") == []


def test_archive_paths_cannot_escape_output(tmp_path):
    row = preserve(tmp_path, "notices", "../../../outside/LICENSE", b"retained notice")
    assert (tmp_path / row["path"]).read_bytes() == b"retained notice"
    assert len(list(tmp_path.rglob("*"))) == 2
