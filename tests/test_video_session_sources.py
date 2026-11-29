from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication, QComboBox

from cervical_imu_lab.ui.video_session_sources import sync_session_sources
from cervical_imu_lab.video.io import CorpusVideoSource


def test_session_link_replaces_selector_without_changing_other_session(tmp_path):
    app = QApplication.instance() or QApplication([])
    old, new = tmp_path / "E1.mp4", tmp_path / "Public" / "E1.MOV"
    original = CorpusVideoSource("E1", old, "manifest", None, "old", "abc")
    links = {"E1": str(new)}
    combo = QComboBox()
    combo.addItem("E1", str(old))
    emitted = []
    combo.currentIndexChanged.connect(emitted.append)
    tab = SimpleNamespace(source_combo=combo, _corpus_sources={"E1": original},
                          _indexed_source_ids={"E1"}, session_video_sources_provider=lambda: links)
    sync_session_sources(tab)
    assert combo.count() == 1
    assert Path(combo.currentData()) == new.resolve()
    assert tab._corpus_sources["E1"].manifest_sha256 is None
    assert original.path == old and original.manifest_sha256 == "abc"
    assert not emitted and "E1" not in tab._indexed_source_ids
    # Opening the duplicate restores its own old link, not the previous session's.
    links["E1"] = str(old)
    sync_session_sources(tab)
    assert Path(combo.currentData()) == old.resolve()
    assert combo.count() == 1
    combo.close()


def test_late_processing_restore_collapses_temporary_duplicate(tmp_path):
    app = QApplication.instance() or QApplication([])
    old, new = tmp_path / "E1.mp4", tmp_path / "Public" / "E1.MOV"
    combo = QComboBox()
    combo.addItem("E1", str(old))
    combo.addItem("E2", str(tmp_path / "E2.mp4"))
    combo.addItem("E1", str(new))
    combo.setCurrentIndex(2)
    tab = SimpleNamespace(source_combo=combo, _corpus_sources={}, _indexed_source_ids=set(),
                          session_video_sources_provider=lambda: {"E1": str(new)})
    sync_session_sources(tab)
    assert combo.count() == 2
    assert combo.currentIndex() == 0 and Path(combo.currentData()) == new.resolve()
    combo.close()
