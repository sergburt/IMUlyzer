import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("vtk_source_review", SCRIPTS / "review_vtk_sources.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_declarations_distinguish_runtime_from_test_dependencies():
    value = review.fields(
        "NAME\n  VTK::sample\nTHIRD_PARTY\nDEPENDS\n  VTK::zlib\nTEST_DEPENDS\n  VTK::TestingCore\n"
    )
    assert value["NAME"] == ["VTK::sample"]
    assert value["THIRD_PARTY"] == []
    assert value["DEPENDS"] == ["VTK::zlib"]
    assert value["TEST_DEPENDS"] == ["VTK::TestingCore"]


def test_nonstandard_notices_are_preserved_but_source_headers_are_not_mislabelled():
    assert review.notice_member("VTK-9.6.1/ThirdParty/freetype/vtkfreetype/docs/FTL.TXT")
    assert review.notice_member("VTK-9.6.1/ThirdParty/freetype/vtkfreetype/src/pcf/README")
    assert review.notice_member("VTK-9.6.1/ThirdParty/jpeg/vtkjpeg/README.ijg")
    assert not review.notice_member("VTK-9.6.1/ThirdParty/freetype/vtkfreetype/include/freetype/ftlist.h")
    assert not review.notice_member("VTK-9.6.1/Testing/Data/authors.csv.sha512")
