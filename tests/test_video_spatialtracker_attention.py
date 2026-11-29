"""No-torch guards; real numerical CPU/CUDA checks are recorded separately."""
from types import SimpleNamespace

import pytest

from cervical_imu_lab.video.backends._spatialtracker_attention import native_tensor_attention


def test_attention_source_drift_rejected_before_import_or_class_mutation(tmp_path):
    path = tmp_path / "utils.py"
    path.write_text("changed upstream source", encoding="utf-8")
    original = object()
    module = SimpleNamespace(__file__=str(path), Attention=SimpleNamespace(forward=original))
    with pytest.raises(ValueError, match="exact pinned"):
        with native_tensor_attention(module):
            pytest.fail("source drift reached context")
    assert module.Attention.forward is original
