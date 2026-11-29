import importlib.util
import sys
from pathlib import Path

import pefile
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("vtk_sdk_review", SCRIPTS / "review_vtk_sdk.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_exact_identity_needs_no_normalization():
    assert review.compare(b"fixture", b"fixture", {})["status"] == "byte-identical"


def test_length_change_is_not_accepted_without_reproducing_packager():
    assert review.compare(b"fixture", b"fixture plus", {})["status"] == "unexplained"


@pytest.mark.skipif(sys.platform != "win32", reason="uses the running Windows Python launcher as PE fixture")
def test_arbitrary_code_change_is_not_normalized_away():
    original = Path(sys.executable).read_bytes()
    with pefile.PE(data=original, fast_load=True) as image:
        section = next(s for s in image.sections if s.Name.rstrip(b"\0") == b".text")
        offset = section.PointerToRawData
    changed = bytearray(original)
    changed[offset] ^= 1
    result = review.compare(original, bytes(changed), {})
    assert result["status"] == "unexplained"
    assert result["remaining_different_bytes"] == 1
