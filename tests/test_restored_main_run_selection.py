"""An unselected saved owner must still offer an explicit Methods parent."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from test_analysis_workspace import source  # noqa: F401
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services import RunMode
from cervical_imu_lab.ui.run_selector import RunSelector, RunSelectorProxy


@pytest.mark.parametrize("state", ["unloaded", "failed", "loading"])
def test_deferred_selector_respects_loading_and_explicit_disable(
    window, monkeypatch, state  # noqa: F811
):
    w = window
    owner = w.analysis_workspace
    source_combo = owner.source_selector
    with monkeypatch.context() as patch:
        patch.setattr(w, "_deferred_workspace", SimpleNamespace(states={"analysis": state}))
        owner.setEnabled(False)
        source_combo.setEnabled(True)
        assert w.chrome._run_selection_enabled(source_combo) == (state != "loading")
        source_combo.setEnabled(False)
        assert not w.chrome._run_selection_enabled(source_combo)


def test_filtered_preview_has_visible_prompt_without_selecting_another_run(qtbot):
    source_combo, proxy = RunSelector(), RunSelectorProxy()
    qtbot.addWidget(source_combo)
    qtbot.addWidget(proxy)
    source_combo.addItem("Temporary preview", "preview")
    source_combo.addItem("Saved committed run", "committed")
    proxy.row_filter = lambda value: value != "preview"
    proxy.bind(source_combo)
    assert proxy.currentIndex() == -1
    assert proxy.placeholderText() == "Select a saved RUN…"
    assert proxy.itemData(0) == "committed"
    assert source_combo.currentData() == "preview"


def test_restored_unselected_analysis_offers_committed_run_to_methods(
    window, source, monkeypatch  # noqa: F811
):
    w = window
    analysis = w.analysis_workspace
    saved_unselected = analysis.capture_state()
    preview = replace(source, run_id="transient-preview", mode=RunMode.PREVIEW)
    analysis.register_result(preview, select=True)
    w.current_result = source
    w.ledger.commit(source)
    monkeypatch.setattr(w.adapter, "compute", lambda *_: pytest.fail("Selection computed a new RUN"))

    analysis.restore_state(saved_unselected, {source.run_id: source})
    w.tabs.setCurrentWidget(w.methods_workspace)
    w.chrome.sync()
    selector = w.chrome.selector
    assert selector.currentData() is None
    assert selector.currentText() == "Select an exact saved result…"
    assert analysis.result is None
    with pytest.raises(ValueError, match="Select a committed main RUN"):
        w.imu_comparison_tab.validate_parent_run()

    row = next(i for i in range(selector.count())
               if (selector.itemData(i) or {}).get("id") == source.run_id)
    selector.activated.emit(row)
    assert selector.currentData()["id"] == source.run_id
    assert analysis.result is source
    assert w.imu_comparison_tab.current_parent_run().name == source.run_id
    w.imu_comparison_tab.validate_parent_run()
    # Choosing the parent never authorizes execution without Check setup.
    assert w.imu_comparison_tab._manifest is None


def test_saved_unselected_run_can_be_chosen_and_remains_selected_after_reopen(
    window, source, qtbot, monkeypatch  # noqa: F811
):
    w = window
    w.current_result = source
    w.ledger.commit(source)
    assert w.sessions.save()
    identity = w.sessions.record["session_id"]
    assert w.sessions.open(identity)
    monkeypatch.setattr(w.adapter, "compute", lambda *_: pytest.fail("Selection recomputed a RUN"))
    selector = w.chrome.selector
    assert selector.currentData() is None
    w.resize(1536, 900)
    w.show()
    qtbot.wait(30)
    assert not w.analysis_workspace.isEnabled()
    assert selector.isEnabled()
    row = next(i for i in range(selector.count())
               if (selector.itemData(i) or {}).get("id") == source.run_id)
    qtbot.mouseClick(selector, Qt.MouseButton.LeftButton)
    assert selector.view().isVisible()
    qtbot.wait(30)
    rect = selector.view().visualRect(selector.model().index(row, 0))
    qtbot.mouseMove(selector.view().viewport(), pos=rect.center())
    qtbot.mouseClick(selector.view().viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    lazy = w._deferred_workspace
    qtbot.waitUntil(lambda: not lazy.busy, timeout=30000)
    assert lazy.ready("analysis"), lazy.errors
    assert w.analysis_workspace.result.run_id == source.run_id
    w.imu_comparison_tab.validate_parent_run()
    assert w.sessions.save()
    assert w.sessions.open(identity)
    assert w.chrome.selector.currentData()["id"] == source.run_id
    # Reopening only lists the exact identity; it must not load all numerical owners.
    assert w.analysis_workspace.result is None
    assert all(value == "unloaded" for value in w._deferred_workspace.states.values())
