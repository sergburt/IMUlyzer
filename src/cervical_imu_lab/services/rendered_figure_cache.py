"""Bounded in-memory artwork sharing; source validation stays with each caller.

Only figures just produced by our headless renderers are serialized here. These
bytes are never loaded from disk or accepted from external input. Deserialization
gives each viewer its own figure, so exploratory edits cannot change cached art.
"""

import pickle
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from threading import RLock

from .figure_presentation import figure_footnotes_enabled, figure_metadata_enabled
from .figure_typography import apply_figure_typography, typography_identity

_force = ContextVar("force_figure_rendering", default=False)
_entries = OrderedDict()
_lock = RLock()
_MAX_BYTES = 64 * 1024 * 1024
_MAX_ENTRIES = 64


@contextmanager
def force_figure_rendering(enabled=True):
    token = _force.set(enabled)
    try:
        yield
    finally:
        _force.reset(token)


def _trim():
    while (len(_entries) > _MAX_ENTRIES
           or sum(len(a) + len(b or b"") for a, b in _entries.values()) > _MAX_BYTES):
        _entries.popitem(last=False)


def render_cached(key, build):
    """Call only after validating source contents and the requested specification."""
    from matplotlib import rcParams

    style = sha256(repr(sorted(rcParams.items())).encode("utf-8")).hexdigest()
    key = (*key, figure_metadata_enabled(), figure_footnotes_enabled(), style, typography_identity())
    with _lock:
        if not _force.get() and key in _entries:
            _entries.move_to_end(key)
            figure = pickle.loads(_entries[key][0])
            figure._shared_render_key = key
            figure._shared_render_reused = True
            return figure
        figure = apply_figure_typography(build())
        # Store before attaching a Qt canvas or allowing interactive mutations.
        try:
            payload = pickle.dumps(figure, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError):
            # An unfamiliar Matplotlib artist can still be displayed/exported;
            # being uncacheable must not make an otherwise valid figure fail.
            figure._shared_render_key = None
            figure._shared_render_reused = False
            return figure
        _entries[key] = (payload, None)
        _entries.move_to_end(key)
        _trim()
        figure._shared_render_key = key
        figure._shared_render_reused = False
        return figure
