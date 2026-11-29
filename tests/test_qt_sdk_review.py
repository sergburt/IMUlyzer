import struct
import sys
from pathlib import Path

import pefile
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from render_qt_sdk_notices import verify_license_texts
from review_qt_sdk import unsigned_image


@pytest.fixture
def sample():
    if sys.platform != "win32":
        pytest.skip("Windows PE fixture")
    raw = bytearray(unsigned_image(Path(sys.executable).read_bytes()))
    raw += bytes((-len(raw)) % 8)
    pe = pefile.PE(data=raw, fast_load=True)
    cert_offset = pe.OPTIONAL_HEADER.DATA_DIRECTORY[4].get_file_offset()
    checksum_offset = pe.OPTIONAL_HEADER.get_field_absolute_offset("CheckSum")
    code_offset = pe.sections[0].PointerToRawData
    pe.close()
    return raw, cert_offset, checksum_offset, code_offset


def signed_copy(sample, value):
    raw, cert, checksum, _ = sample
    result = bytearray(raw)
    struct.pack_into("<II", result, cert, len(raw), 40)
    struct.pack_into("<I", result, checksum, value)
    result += struct.pack("<IHH", 40, 0x200, 2) + bytes([value]) * 32
    return result


def test_only_signature_and_checksum_differences_are_accepted(sample):
    assert unsigned_image(signed_copy(sample, 1)) == unsigned_image(signed_copy(sample, 2))


def test_code_difference_is_not_hidden(sample):
    changed = signed_copy(sample, 1)
    changed[sample[3]] ^= 1
    assert unsigned_image(changed) != unsigned_image(signed_copy(sample, 1))


def test_extra_trailing_data_is_rejected(sample):
    with pytest.raises(ValueError, match="trailing table"):
        unsigned_image(signed_copy(sample, 1) + b"unexpected data")


def test_certificate_cannot_hide_code_section(sample):
    changed = signed_copy(sample, 1)
    struct.pack_into("<II", changed, sample[1], sample[3], len(changed) - sample[3])
    with pytest.raises(ValueError, match="trailing table"):
        unsigned_image(changed)


def test_companion_license_serializations_must_agree():
    tag = "LicenseID: LicenseRef-example\nExtractedText: <text>Full\nnotice</text>"
    data = {
        "hasExtractedLicensingInfos": [{"licenseId": "LicenseRef-example", "extractedText": "Full\nnotice"}]
    }
    verify_license_texts(tag, data)
    data["hasExtractedLicensingInfos"][0]["extractedText"] = "Changed"
    with pytest.raises(ValueError, match="licence text differ"):
        verify_license_texts(tag, data)
