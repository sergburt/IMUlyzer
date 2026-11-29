"""Explicit UI boundary between historical descriptors and numerical RUNs."""

from cervical_imu_lab.persistence.session_history import RunHistoryDescriptor


def history_entries(window, results=()):
    """List metadata without materialising a historical numerical graph."""
    catalogue = getattr(window, "_session_run_catalogue", None)
    identities = getattr(window, "_session_history_bindings", {}).get("ledger_ids", ())
    values = ({key: catalogue.descriptor(key) for key in identities}
              if catalogue is not None else {})
    values.update((value.run_id, value) for value in results)
    return tuple(values.values())


def resolve_entry(owner, value):
    """Return a real verified RUN; descriptors never enter scientific engines.

    Historical selections are user-initiated IO, with a cancellable worker. A
    failed/cancelled read does not register or substitute another RUN.
    """
    if not isinstance(value, RunHistoryDescriptor):
        return value
    window = owner.window() if callable(getattr(owner, "window", None)) else owner
    catalogue = getattr(window, "_session_run_catalogue", None)
    if catalogue is None or value.run_id not in catalogue:
        raise ValueError(f"Historical RUN is unavailable: {value.run_id}")
    from .session_load_io import SessionLoadIO, _current, load_data

    label = f"Load and verify historical RUN {value.run_id}"
    if _current.get() is not None:
        return load_data(label, catalogue.resolve, value.run_id)
    restoring = getattr(window, "_session_restoring", False)
    controller = getattr(window, "sessions", None)
    loading = getattr(controller, "_loading", False)
    window._session_restoring = True
    if controller is not None:
        controller._loading = True
    try:
        with SessionLoadIO(window) as operation:
            from cervical_imu_lab.services.session_verification import session_verification_scope
            with session_verification_scope(cancel=operation.cancel, dispatch=operation.verify):
                result = operation.run(label, catalogue.resolve, value.run_id)
                cache = getattr(owner, "_source_cache", None)
                if cache is not None:
                    cache.retain_verification()
                return result
    finally:
        window._session_restoring = restoring
        if controller is not None:
            controller._loading = loading


def publication_digest(value):
    """Declared identity for a selector, not verification of numerical data."""
    if isinstance(value, RunHistoryDescriptor):
        return value.publication_sha256
    from cervical_imu_lab.services.scientific_identity import _result_sha256
    return _result_sha256(value)
