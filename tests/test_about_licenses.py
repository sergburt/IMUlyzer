from pathlib import Path

from PySide6.QtCore import QUrl

from cervical_imu_lab.ui.about_licenses import AboutLicensesDialog, license_root


def test_missing_licenses_explain_package_repair(qtbot, tmp_path):
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    assert not dialog.isModal()
    assert dialog.property("sessionTransient")
    assert [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())] == [
        "About",
        "Licenses",
        "Source obligations",
    ]
    assert "License files are missing" in dialog.text.toPlainText()
    assert not dialog.text.openLinks()
    assert not dialog.text.openExternalLinks()
    about = dialog.tabs.widget(0).text()
    assert "Apache License 2.0" in about
    assert "Sergejs Burtovojs" in about
    assert "licensor and distributor: Sergejs Burtovojs" in about


def test_offline_license_navigation_and_external_path_rejection(qtbot, tmp_path):
    notices = tmp_path / "THIRD_PARTY_NOTICES.md"
    notices.write_text("# NOT CLEARED\n\n[License](licenses/MIT.txt)")
    licenses = tmp_path / "licenses"
    licenses.mkdir()
    (licenses / "MIT.txt").write_text("Copyright Example\nComplete license fixture")
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    assert "NOT CLEARED" in dialog.text.toPlainText()
    dialog._follow_link(QUrl("licenses/MIT.txt"))
    assert "Copyright Example" in dialog.text.toPlainText()
    for url in ["https://example.org", "../private.txt", "file:///private.txt"]:
        dialog._follow_link(QUrl(url))
        assert "Copyright Example" in dialog.text.toPlainText()


def test_source_and_frozen_paths(monkeypatch):
    import sys

    assert license_root() == Path(__file__).resolve().parents[1] / "licensing"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert license_root() == Path(sys.executable).resolve().parent / "licensing"


def test_extended_notices_use_document_relative_links_and_skip_binaries(qtbot, tmp_path):
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text("[Review](release-review/README.md)")
    review = tmp_path / "release-review"
    review.mkdir()
    (review / "README.md").write_text("# Review\n\n[License](licenses/NOTICE.txt)")
    (review / "licenses").mkdir()
    (review / "licenses" / "NOTICE.txt").write_text("Native library attribution")
    (review / "source.tar.xz").write_bytes(b"not text")
    (review / "oversized.json").write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    dialog._follow_link(QUrl("release-review/README.md"))
    assert "Review" in dialog.text.toPlainText()
    dialog._follow_link(QUrl("licenses/NOTICE.txt"))
    assert "Native library attribution" in dialog.text.toPlainText()
    assert review / "source.tar.xz" not in dialog.paths
    assert review / "oversized.json" not in dialog.paths
    dialog._follow_link(QUrl("../../../outside.txt"))
    assert "Native library attribution" in dialog.text.toPlainText()
    # Source-obligations links have their own base even after another file opens.
    dialog.sources.anchorClicked.emit(QUrl("release-review/README.md"))
    assert dialog._current_directory == review


def test_help_action_and_lazy_dialog_method_exist():
    # Menu setup is expensive; assert the integration alongside direct Qt tests.
    import inspect

    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    assert "About IMUlyzer" in inspect.getsource(WorkbenchWindow._build_menus)
    assert "AboutLicensesDialog(self)" in inspect.getsource(WorkbenchWindow._show_about_licenses)


def test_nonstandard_retained_license_suffixes_are_readable(qtbot, tmp_path):
    notices = tmp_path / "licenses"
    notices.mkdir()
    names = ["COPYING.BSD", "COPYING.MPL2", "README.ijg", "LICENSE.nanorange"]
    for name in names:
        (notices / name).write_text("Complete notice: " + name)
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    for name in names:
        dialog._follow_link(QUrl("licenses/" + name), base=tmp_path)
        assert "Complete notice: " + name in dialog.text.toPlainText()


def test_release_index_shows_complete_notices_without_internal_worklists(qtbot, tmp_path):
    import json

    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text("# Third-party software")
    (tmp_path / "licenses").mkdir()
    (tmp_path / "licenses/NOTICE.txt").write_text("Original third-party attribution")
    (tmp_path / "licenses/internal-review.md").write_text("Internal worklist")
    (tmp_path / "license-index.json").write_text(json.dumps({"files": ["licenses/NOTICE.txt"]}))
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    assert tmp_path / "licenses/NOTICE.txt" in dialog.paths
    assert tmp_path / "licenses/internal-review.md" not in dialog.paths
    dialog._follow_link(QUrl("licenses/NOTICE.txt"))
    assert "Original third-party attribution" in dialog.text.toPlainText()
    assert not dialog.index_error


def test_release_index_rejects_paths_outside_license_directory(qtbot, tmp_path):
    import json

    root = tmp_path / "licensing"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("Private data")
    (root / "license-index.json").write_text(json.dumps({"files": ["../outside.txt"]}))
    dialog = AboutLicensesDialog(root=root)
    qtbot.addWidget(dialog)
    assert dialog.index_error
    assert tmp_path / "outside.txt" not in dialog.paths


def test_help_menu_opens_and_reuses_dialog_without_mutating_session(qtbot, tmp_path):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.session_widget_state import control_inventory
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    qtbot.addWidget(window)
    assert "Evidence boundaries" not in [action.text() for action in window.help_menu.actions()]
    window.show()
    qtbot.wait(50)
    signature, dirty = window.sessions.signature(), window.sessions.dirty
    window.about_licenses_action.trigger()
    dialog = window._about_licenses_dialog
    assert dialog.isVisible()
    assert dialog not in control_inventory(window).values()
    dialog.reject()
    window.about_licenses_action.trigger()
    assert window._about_licenses_dialog is dialog
    assert window.sessions.signature() == signature
    assert window.sessions.dirty == dirty
    dialog.reject()
    window.close()
