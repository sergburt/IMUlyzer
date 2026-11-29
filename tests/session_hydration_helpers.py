"""Exercise explicit saved-view loading without scientific recomputation."""


def hydrate_saved_views(window, qtbot, *groups):
    loader = window._deferred_workspace
    assert loader is not None
    for group in groups:
        loader.request(group)
        qtbot.waitUntil(lambda: not loader.busy, timeout=30000)
        assert loader.ready(group), loader.errors
